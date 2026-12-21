"""Fit a frozen-Engram reader on independent code documents using Julietta CUDA.

Only the four gated branches change. Each branch receives two source heads of
each n-gram order from both layers. The sidecar compiles the resulting first
proposal per train suffix; a full Muse forward pass still decides every ID.
"""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import struct
import time

import numpy as np

from muse_engram_cache import DIM, HEADS, require, small_digest
from muse_julietta_draft import VOCAB, fingerprint, split_corpus

MAGIC = b"MGENGR01"
HEADER = struct.Struct("<8s4I")
ENTRY = struct.Struct("<3if")
BRANCHES = 4


def design(features, mode, seed):
    """The negative controls keep the branch shapes, optimizer and sample order."""
    rng = np.random.default_rng(seed + 1000)
    require(features.ndim == 4 and features.shape[1:] == (2, HEADS, DIM), "unexpected feature shape")
    count = len(features)
    if mode == "permuted":
        order = rng.permutation(count)
        perm = np.empty_like(order)
        perm[order] = np.roll(order, 1)
        features = features[perm]
    elif mode == "random":
        features = rng.standard_normal(features.shape, dtype=np.float32)
    else:
        require(mode == "engram", "unknown memory mode")
    result = []
    for k in range(BRANCHES):
        x = np.ascontiguousarray(features[:, :, k::BRANCHES], dtype=np.float32)
        x /= np.sqrt((x*x).mean(axis=-1, keepdims=True) + 1e-6)
        result.append(x.reshape(count, -1))
    return result


def examples(documents, index, labels):
    xx, yy = [], []
    for d in documents:
        for a, b, tok in zip(d, d[1:], d[2:]):
            j = index.get((a, b))
            if j is not None:
                xx.append(j)
                yy.append(labels.get(tok, 0))
    return np.array(xx, dtype=np.int64), np.array(yy, dtype=np.int64)


def stats(probs, xs, ys):
    # Class 0 means "not in the short list", never a correct token.
    if not len(xs):
        return dict(count=0)
    pick = probs.argmax(axis=1)[xs]
    good = (pick == ys) & (pick != 0)
    conf = probs.max(axis=1)[xs]
    high = (pick != 0) & (conf >= 0.80)
    return dict(count=len(xs), token_hits=int(good.sum()), token_accuracy=float(good.mean()),
                covered=int((ys != 0).sum()), class_accuracy=float((pick == ys).mean()),
                high=int(high.sum()), high_hits=int((good & high).sum()),
                cross_entropy=float(-np.log(np.maximum(probs[xs, ys], 1e-32)).mean()))


def modal_targets(xs, ys, n, classes):
    freq = np.zeros((n, classes), dtype=np.int32)
    np.add.at(freq, (xs, ys), 1)
    require((freq.sum(1) > 0).all(), "unused train key")
    return freq, freq.argmax(1)


def encode(keys, tokens, probs, freq, floor):
    """Emit only keys and predictions from the training domain, never test rows."""
    require(0.0 <= floor <= 1.0 and len(freq) <= len(keys) and probs.shape[1] == len(tokens), "bad export")
    records = []
    for i in range(len(freq)):
        a, b = keys[i]
        k = int(probs[i].argmax())
        confidence = float(probs[i, k])
        require(np.isfinite(probs[i]).all(), "invalid prediction")
        if k == 0 or confidence < floor or freq[i, k] < 2:
            continue
        # Do not trust an overconfident fit on contradictory examples.
        p = min(confidence, float(freq[i, k] / freq[i].sum()))
        if p >= floor:
            records.append((a, b, tokens[k], p))
    require(0 < len(records) <= 16384, "no compatible predictions")
    raw = bytearray(HEADER.pack(MAGIC, VOCAB, len(records), 2, 0))
    for a, b, token, p in sorted(records):
        require(all(0 <= j < VOCAB for j in (a, b, token)) and 0 < p <= 1, "invalid proposal")
        raw += ENTRY.pack(a, b, token, p)
    return bytes(raw) + struct.pack("<I", fingerprint(raw))


def probabilities(logits):
    require(np.isfinite(logits).all(), "non-finite reader output")
    p = np.exp(logits - logits.max(1, keepdims=True))
    return p / p.sum(1, keepdims=True)


def train(args):
    import julietta as jt

    require(jt.cuda_available(), "Julietta CUDA unavailable")
    require(0 < args.steps <= 1000000 and args.interval > 0 and 0 < args.width <= 256
            and 1 <= args.classes <= 4096 and 0 < args.batch <= 2048, "bad network configuration")
    require(not args.output.exists(), "choose a new output")
    started = time.monotonic()
    train_docs, hold_docs = split_corpus(args.corpus)
    with np.load(args.cache, allow_pickle=False) as cache:
        meta = json.loads(str(cache["metadata"]))
        features, keys = cache["features"], list(map(tuple, cache["keys"].tolist()))
    require(meta["corpus_sha256"] == small_digest(args.corpus), "wrong corpus")
    require(meta["feature_sha256"] == hashlib.sha256(memoryview(features).cast("B")).hexdigest(),
            "cache changed")
    n, novel = meta["accepted"]
    require(n + novel == len(keys) == len(features) and len(set(keys)) == len(keys), "invalid key list")
    index = {key: i for i, key in enumerate(keys)}
    frequencies = Counter(t for doc in train_docs for t in doc[2:])
    tokens = [-1] + sorted(frequencies, key=lambda t: (-frequencies[t], t))[:args.classes]
    labels = {t: i for i, t in enumerate(tokens)}
    x, y = examples(train_docs, index, labels)
    vx, vy = examples(hold_docs, index, labels)
    require(len(x) and x.max() < n and len(vx) and (vx < n).any(), "invalid training split")
    freq, modal = modal_targets(x, y, n, len(tokens))
    seen = vx < n
    raw = design(features, args.mode, args.seed)
    del features

    def gpu(a, grad=False):
        return jt.from_numpy(np.ascontiguousarray(a), "cuda", grad)

    tables = [gpu(a) for a in raw]
    dims = [a.shape[1] for a in raw]
    del raw
    rng = np.random.default_rng(args.seed)
    weights = []

    def weight(out, size):
        return gpu(rng.normal(0, 0.6/math.sqrt(size), (out, size)).astype("f"), True)

    for dim in dims:
        weights.append((weight(args.width, dim), weight(args.width, dim), weight(len(tokens), args.width)))
    params = [w for group in weights for w in group]
    opt = jt.AdamW(params, lr=args.lr, weight_decay=args.decay)
    train_x, train_y = (np.arange(n, dtype=np.int64), modal) if args.modal else (x, y)
    total_params = sum(args.width*(2*d + len(tokens)) for d in dims)
    args.output.mkdir(parents=True)
    config = dict(mode=args.mode, steps=args.steps, seed=args.seed, layers=meta["layers"], branches=BRANCHES,
                  hidden=args.width, labels=len(tokens), fit_modal=args.modal, parameters=total_params,
                  gpu=jt.cuda_device_name(0), julietta=jt.__version__, train_keys=n, novel_keys=novel,
                  train_examples=len(x), batch=args.batch, lr=args.lr, decay=args.decay,
                  train_rows=len(train_x), data=meta)
    print("reader", args.mode, config["gpu"], "keys", n, "examples", len(x), "held out", len(vx), flush=True)
    (args.output / "config.json").write_text(json.dumps(config, indent=2), encoding="utf8")

    def forward(ids):
        ix = gpu(ids)
        logits = None
        for table, (a, g, b) in zip(tables, weights):
            rows = jt.embedding(ix, table)
            v = jt.relu(jt.linear(rows, a, None))
            gate = jt.sigmoid(jt.linear(rows, g, None))
            part = jt.linear(v * gate, b, None)
            logits = part if logits is None else logits + part
        return logits

    def evaluate(step):
        with jt.no_grad():
            scores = np.concatenate([forward(np.arange(i, min(i+256, len(keys)), dtype=np.int64)).cpu().numpy().copy()
                                     for i in range(0, len(keys), 256)])
        probs = probabilities(scores)
        stat = dict(step=step, elapsed_s=round(time.monotonic()-started, 3),
                    modal=stats(probs, np.arange(n), modal), train=stats(probs, x, y),
                    holdout_seen=stats(probs, vx[seen], vy[seen]), holdout_novel=stats(probs, vx[~seen], vy[~seen]),
                    holdout=stats(probs, vx, vy))
        print(step, "fit", round(stat["modal"]["class_accuracy"], 5), "heldout",
              stat["holdout"]["token_hits"], "novel", stat["holdout_novel"].get("token_hits", 0),
              "CE", round(stat["holdout"]["cross_entropy"], 5), flush=True)
        with (args.output / "curve.jsonl").open("a", encoding="utf8") as stream:
            print(json.dumps(stat, allow_nan=False), file=stream)
        return probs, stat

    prior = np.zeros((len(keys), len(tokens)), dtype=np.float32)
    prior[:n] = (freq + 0.01) / (freq.sum(1, keepdims=True) + 0.01 * len(tokens))
    prior[n:] = (freq.sum(0) + 0.01) / (freq.sum() + 0.01 * len(tokens))
    baseline = dict(holdout=stats(prior, vx, vy), seen=stats(prior, vx[seen], vy[seen]),
                    novel=stats(prior, vx[~seen], vy[~seen]))
    evaluate(0)
    for step in range(1, args.steps+1):
        batch = rng.integers(0, len(train_x), args.batch)
        opt.zero_grad()
        pred = forward(train_x[batch])
        loss = jt.cross_entropy(pred, gpu(train_y[batch]))
        loss.backward()
        opt.step()
        if step in (1, 16, 64, 128, args.steps) or step % args.interval == 0:
            require(math.isfinite(float(loss.cpu().numpy().item())), "non-finite loss")
            final, report = evaluate(step)
        del pred, loss
    # The final checkpoint, not the best holdout point, is used for all comparisons.
    with (args.output / "reader.npz").open("xb") as f:
        np.savez(f, tokens=np.asarray(tokens, dtype="<i4"), **{f"w{i}": w.cpu().numpy() for i, w in enumerate(params)})
    if args.mode == "engram":
        raw = encode(keys, tokens, final, freq, args.floor)
        report["compiled"] = dict(rows=(len(raw)-HEADER.size-4)//ENTRY.size,
                                  sha256=hashlib.sha256(raw).hexdigest(), threshold=args.floor)
        with (args.output / "reader.mge").open("xb") as f:
            f.write(raw)
    report["frequency_reference"] = baseline
    report["backbone_changed"] = False
    report["target_kl_measured"] = False
    (args.output / "result.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf8")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for field in ("corpus", "cache", "output"):
        ap.add_argument(field, type=Path)
    ap.add_argument("--mode", choices=("engram", "permuted", "random"), default="engram")
    ap.add_argument("--steps", type=int, default=8192)
    ap.add_argument("--interval", type=int, default=256)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--width", type=int, default=32)
    ap.add_argument("--classes", type=int, default=512)
    ap.add_argument("--seed", type=int, default=31214)
    ap.add_argument("--lr", type=float, default=0.001)
    ap.add_argument("--decay", type=float, default=0.1)
    ap.add_argument("--modal", action="store_true")
    ap.add_argument("--floor", type=float, default=0.8)
    train(ap.parse_args())
