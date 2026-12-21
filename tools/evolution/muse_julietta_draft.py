"""Train a Muse next-token proposal network with Julietta 0.2.0 on CUDA.

Use independent documents with a train/holdout split. Features inspect at
most 2048 visible IDs, never a continuation. The release model and tokenizer
are not dependencies of this trainer once the records have been encoded.
"""
import argparse
from collections import Counter, defaultdict, deque
import hashlib
import json
import logging
import math
from pathlib import Path
import struct
import time

import numpy as np

logger = logging.getLogger(__name__)

VOCAB, WINDOW, SLOTS, F, H, N = 202048, 2048, 16, 24, 32, 4096
MAGIC = b"MGDRAFT1"
RECORD = struct.Struct("<4i4f")


def bucket(t):
    return ((int(t) * 2654435761) & 0xffffffff) >> 20


def build_priors(documents):
    freq = defaultdict(Counter)
    for ids in documents:
        for a, b in zip(ids, ids[1:]):
            freq[a][b] += 1
    table = {}
    for a in sorted(freq):
        counts, key = freq[a], bucket(a)
        n = sum(counts.values())
        if n < 3 or (key in table and n <= table[key][1]):
            continue
        table[key] = (a, n, sorted(counts.items(), key=lambda v: (-v[1], v[0]))[:3])
    return table


def priors(table, t):
    record = table.get(bucket(t))
    if record is None or record[0] != t:
        return 0.0, []
    return min(record[1], 64)/64, [(k, n/record[1]) for k, n in record[2]]


def features(ids, stop, previous, table):
    """Slot zero asks the target to take a scalar step. All other slots predict IDs."""
    last = ids[stop - 1]
    support, static = priors(table, last)
    info = {k: [0, 0, 0, p, 0, 0] for k, p in static}
    first = max(0, stop-WINDOW)
    seen = longest = 0
    for j in reversed(previous):
        if j < first or seen == 48:
            break
        if j >= stop-1:
            raise ValueError("a training feature saw a future token")
        seen += 1
        v, length = ids[j+1], 1
        while length < 16 and j-length >= first and ids[j-length] == ids[stop-1-length]:
            length += 1
        if v not in info and len(info) == SLOTS-1:
            if length <= longest:
                continue
            # Preserve a distant, uniquely longer continuation.
            del info[next(reversed(info))]
        longest = max(longest, length)
        entry = info.setdefault(v, [0, 0, 0, 0., 0, 0])
        entry[0] += 1
        entry[1] = max(entry[1], length)
        if not entry[2]:
            entry[2] = stop-1-j
            entry[5] = int(seen == 1)
        if length >= 2:
            entry[4] += 1
    values = [-1] + list(info)
    x = np.zeros((SLOTS, F), dtype=np.float32)
    for i, tok in enumerate(values):
        count, length, lag, prob, pairs, nearest = info.get(tok, (0, 0, 0, 0., 0, 0))
        x[i] = (1, i == 0, count/48, length/16, length >= 2, length >= 3,
                length >= 4, length >= 6, length >= 10, length == 16,
                0 < lag <= 16, 0 < lag <= 64, 0 < lag <= 256, tok == last,
                prob, support, pairs/48, length > 0 and length == longest, lag == 1,
                count/max(1, seen), nearest, longest/16, len(info)/15, seen/48)
    return values, x


def examples(docs, table, stride=1):
    previous = defaultdict(lambda: deque(maxlen=48))
    for ids in docs:
        previous.clear()
        for stop in range(1, len(ids)):
            last = ids[stop-1]
            if stop >= 4 and stop % stride == 0:
                values, x = features(ids, stop, previous[last], table)
                y = values.index(ids[stop]) if ids[stop] in values else 0
                yield x, y
            previous[last].append(stop-1)


def arrays(docs, table, stride):
    count = sum(max(0, (len(ids)-1)//stride - 3//stride) for ids in docs)
    x = np.empty((count, SLOTS, F), dtype=np.float32)
    y = np.empty(count, dtype=np.int64)
    used = 0
    for a, b in examples(docs, table, stride):
        x[used], y[used] = a, b
        used += 1
    if used != count or not count:
        raise ValueError("invalid example count")
    return x, y


def fingerprint(data):
    value = 2166136261
    for v in data:
        value = ((value ^ v) * 16777619) & 0xffffffff
    return value


def encode(a, b, table):
    raw = bytearray(MAGIC)
    for w, shape in ((a, (H, F)), (b, (1, H))):
        if w.shape != shape or not np.isfinite(w).all() or np.max(abs(w)) > 16:
            raise ValueError("invalid neural weights")
        raw.extend(w.astype("<f4", copy=False).tobytes())
    for i in range(N):
        if i in table:
            key = table[i][0]
            support, pairs = priors(table, key)
        else:
            key, support, pairs = -1, 0., []
        pairs += [(-1, 0.)] * (3-len(pairs))
        raw.extend(RECORD.pack(key, *(k for k, _ in pairs), *(p for _, p in pairs), support))
    return bytes(raw) + struct.pack("<I", fingerprint(raw))


def infer(x, a, b):
    # Keep identical feature rows tied, including slots at a BLAS tile edge.
    hidden = np.maximum(np.einsum("...f,hf->...h", x, a, optimize=False), 0)
    y = np.einsum("...h,oh->...o", hidden, b, optimize=False)
    return np.where(x[..., 0] > 0, y[..., 0], -1e9)


def metrics(x, y, a, b):
    scores = np.concatenate([infer(x[j:j+512], a, b) for j in range(0, len(y), 512)])
    p = scores.argmax(-1)
    top = np.where(x[..., 0] > 0, x[..., 3] + x[..., 20]/64, -1.)
    baseline = top.argmax(-1)
    rates = np.exp(scores - scores.max(-1, keepdims=True))
    prob = rates / rates.sum(-1, keepdims=True)
    correct = (p == y) & (p > 0)
    # Equal coverage comparisons. A less selective baseline can have
    # more raw hits even with poorer precision on the same decisions.
    proposals = int((p > 0).sum())
    hist_rank = top[np.arange(len(y)), baseline]
    first = np.argsort(-hist_rank, kind="stable")[:proposals]
    hist_hit = (baseline == y) & (y > 0)
    same = hist_hit & (p > 0)
    forced = scores[:, 1:].argmax(-1) + 1
    any_choice = x[:, 1:, 0].sum(-1) > 0
    return dict(total=len(y), covered=int((y > 0).sum()), proposed=proposals,
                correct=int(correct.sum()), history_correct=int(hist_hit.sum()),
                history_on_proposed=int(same.sum()), history_at_equal_count=int(hist_hit[first].sum()),
                all_candidates=int(any_choice.sum()),
                forced_correct=int(((forced == y) & any_choice).sum()),
                precision=float(correct.sum()/max(1, (p > 0).sum())),
                loss=float(-np.log(np.maximum(prob[np.arange(len(y)), y], 1e-25)).mean()))


def split_corpus(path):
    docs = {"train": [], "holdout": []}
    seen = set()
    for line in path.read_text(encoding="utf8").splitlines():
        record = json.loads(line)
        ids = record["ids"]
        if not 4 <= len(ids) <= 100000 or any(type(v) is not int or not 0 <= v < VOCAB for v in ids):
            raise ValueError("invalid document")
        digest = hashlib.sha256(np.asarray(ids, dtype="<i4").tobytes()).digest()
        if digest in seen:
            raise ValueError("duplicate document")
        seen.add(digest)
        docs[record["split"]].append(ids)
    if not all(docs.values()):
        raise ValueError("train and holdout are both required")
    return docs["train"], docs["holdout"]


def calibrate_floor(x, y, a, b, min_precision=0.55):
    """Find a margin floor on holdout that balances precision and accepted proposals."""
    scores = np.concatenate([infer(x[j:j+512], a, b) for j in range(0, len(y), 512)])
    best_slot = scores[:, 1:].argmax(-1) + 1
    margins = scores[np.arange(len(y)), best_slot] - scores[:, 0]
    hit = best_slot == y
    best_floor, best_obj = 0.0, -1e9
    for floor in np.linspace(-0.5, 2.5, 61):
        offered = margins > floor
        n_off = int(offered.sum())
        if n_off == 0:
            continue
        n_hit = int((offered & hit).sum())
        prec = n_hit / n_off
        # Expected net gain proxy: reward hits, penalize wasted verification blocks.
        obj = n_hit - 0.35 * (n_off - n_hit)
        if prec >= min_precision and obj > best_obj:
            best_obj = obj
            best_floor = float(round(floor, 4))
    return best_floor


def train(args):
    import julietta as jt

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    start = time.monotonic()
    if args.output.exists():
        raise FileExistsError(args.output)
    if not jt.cuda_available():
        raise RuntimeError("Julietta CUDA required")
    train_docs, valid_docs = split_corpus(args.corpus)
    table = build_priors(train_docs)
    args.output.mkdir(parents=True)
    logger.info("Julietta %s on %s", jt.__version__, jt.cuda_device_name(0))
    x, y = arrays(train_docs, table, args.stride)
    vx, vy = arrays(valid_docs, table, 1)
    rng = np.random.default_rng(args.seed)
    logger.info("examples train=%d holdout=%d prior_keys=%d", len(y), len(vy), len(table))

    def gpu(a, grad=False):
        return jt.from_numpy(np.ascontiguousarray(a), "cuda", grad)

    # He/Kaiming initialization for ReLU hidden layer and Xavier-like output head.
    a = gpu(rng.normal(0, math.sqrt(2.0 / F), (H, F)).astype("f"), True)
    b = gpu(rng.normal(0, math.sqrt(1.0 / H), (1, H)).astype("f"), True)
    lr_max = float(args.lr)
    lr_min = lr_max * 0.05
    opt = jt.AdamW([a, b], lr=lr_max, weight_decay=0.001)
    first = metrics(vx, vy, a.cpu().numpy().copy(), b.cpu().numpy().copy())
    best_w, best_v = a.cpu().numpy().copy(), b.cpu().numpy().copy()
    best_metrics = first
    best_step = 0
    batch_size = min(int(args.batch_size), len(y))
    for step in range(args.steps):
        if args.steps > 1:
            progress = step / (args.steps - 1)
            opt.lr = lr_min + 0.5 * (lr_max - lr_min) * (1.0 + math.cos(math.pi * progress))
        batch = rng.integers(0, len(y), batch_size)
        inputs = x[batch]
        mask = np.where(inputs[..., 0] > 0, 0., -1e9).astype("f")
        opt.zero_grad()
        hidden = jt.relu(jt.linear(gpu(inputs.reshape(-1, F)), a, None))
        logits = jt.linear(hidden, b, None).reshape([len(batch), SLOTS]) + gpu(mask)
        loss = jt.cross_entropy(logits, gpu(y[batch]))
        loss.backward()
        opt.step()
        if step % args.eval_every == 0 or step == args.steps - 1:
            value = float(loss.cpu().numpy().item())
            if not math.isfinite(value):
                raise ValueError("nonfinite training result")
            cur_w, cur_v = a.cpu().numpy().copy(), b.cpu().numpy().copy()
            cur_m = metrics(vx, vy, cur_w, cur_v)
            if cur_m["loss"] < best_metrics["loss"]:
                best_w, best_v = cur_w, cur_v
                best_metrics = cur_m
                best_step = step
            logger.info("step=%d lr=%.5f batch_ce=%.4f holdout_loss=%.4f holdout_prec=%.4f",
                        step, opt.lr, value, cur_m["loss"], cur_m["precision"])
        del hidden, logits, loss
    w, v = best_w, best_v
    final = best_metrics
    if not final["loss"] < first["loss"]:
        raise ValueError("holdout loss did not improve")
    recommended_floor = calibrate_floor(vx, vy, w, v)
    raw = encode(w, v, table)
    with (args.output/"proposal.mgd").open("xb") as f:
        f.write(raw)
    info = dict(version=jt.__version__, gpu=jt.cuda_device_name(0), steps=args.steps,
                best_step=best_step, batch_size=batch_size, lr=lr_max,
                recommended_floor=recommended_floor,
                neural_parameters=w.size + v.size, priors=len(table), history=WINDOW,
                train_examples=len(y), initial=first, holdout=final,
                sha256=hashlib.sha256(raw).hexdigest(), bytes=len(raw),
                corpus_sha256=hashlib.sha256(args.corpus.read_bytes()).hexdigest(),
                elapsed_seconds=round(time.monotonic()-start, 3))
    logger.info("summary=%s", json.dumps(info, allow_nan=False))
    (args.output/"training.json").write_text(json.dumps(info, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("corpus", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("--steps", type=int, default=1024)
    ap.add_argument("--stride", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--lr", type=float, default=0.009)
    ap.add_argument("--eval-every", type=int, default=128)
    ap.add_argument("--seed", type=int, default=8117)
    args = ap.parse_args()
    if args.steps < 1 or args.stride < 1 or args.batch_size < 1 or args.eval_every < 1 or args.lr <= 0:
        ap.error("positive steps, stride, batch-size, eval-every and lr required")
    train(args)
