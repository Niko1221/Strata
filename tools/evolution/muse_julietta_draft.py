"""Train a Muse next-token proposal network with Julietta 0.2.0 on CUDA.

Use independent documents with a train/holdout split. Features inspect at
most 2048 visible IDs, never a continuation. The release model and tokenizer
are not dependencies of this trainer once the records have been encoded.
"""
import argparse
from collections import Counter, defaultdict, deque
import hashlib
import json
import math
from pathlib import Path
import struct
import time

import numpy as np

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


def train(args):
    import julietta as jt

    start = time.monotonic()
    if args.output.exists():
        raise FileExistsError(args.output)
    if not jt.cuda_available():
        raise RuntimeError("Julietta CUDA required")
    train_docs, valid_docs = split_corpus(args.corpus)
    table = build_priors(train_docs)
    args.output.mkdir(parents=True)
    print("Julietta", jt.__version__, jt.cuda_device_name(0), flush=True)
    x, y = arrays(train_docs, table, args.stride)
    vx, vy = arrays(valid_docs, table, 1)
    rng = np.random.default_rng(8117)
    print("examples", len(y), len(vy), "prior keys", len(table), flush=True)

    def gpu(a, grad=False):
        return jt.from_numpy(np.ascontiguousarray(a), "cuda", grad)

    a, b = [gpu(rng.normal(0, 0.18, shape).astype("f"), True)
            for shape in ((H, F), (1, H))]
    opt = jt.AdamW([a, b], lr=0.009, weight_decay=0.001)
    first = metrics(vx, vy, a.cpu().numpy().copy(), b.cpu().numpy().copy())
    for step in range(args.steps):
        batch = rng.integers(0, len(y), 256)
        inputs = x[batch]
        mask = np.where(inputs[..., 0] > 0, 0., -1e9).astype("f")
        opt.zero_grad()
        hidden = jt.relu(jt.linear(gpu(inputs.reshape(-1, F)), a, None))
        logits = jt.linear(hidden, b, None).reshape([len(batch), SLOTS]) + gpu(mask)
        loss = jt.cross_entropy(logits, gpu(y[batch]))
        loss.backward()
        opt.step()
        if step % 128 == 0 or step == args.steps-1:
            value = float(loss.cpu().numpy().item())
            print(step, "batch CE", value, flush=True)
            if not math.isfinite(value):
                raise ValueError("nonfinite training result")
        del hidden, logits, loss
    w, v = a.cpu().numpy().copy(), b.cpu().numpy().copy()
    final = metrics(vx, vy, w, v)
    if not final["loss"] < first["loss"]:
        raise ValueError("holdout loss did not improve")
    raw = encode(w, v, table)
    with (args.output/"proposal.mgd").open("xb") as f:
        f.write(raw)
    info = dict(version=jt.__version__, gpu=jt.cuda_device_name(0), steps=args.steps,
                neural_parameters=w.size + v.size, priors=len(table), history=WINDOW,
                train_examples=len(y), initial=first, holdout=final,
                sha256=hashlib.sha256(raw).hexdigest(), bytes=len(raw),
                corpus_sha256=hashlib.sha256(args.corpus.read_bytes()).hexdigest(),
                elapsed_seconds=round(time.monotonic()-start, 3))
    print(json.dumps(info, allow_nan=False), flush=True)
    (args.output/"training.json").write_text(json.dumps(info, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("corpus", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("--steps", type=int, default=1024)
    ap.add_argument("--stride", type=int, default=3)
    args = ap.parse_args()
    if args.steps < 1 or args.stride < 1:
        ap.error("positive steps and stride required")
    train(args)
