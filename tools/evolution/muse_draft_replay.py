"""Replay Julietta proposal weights without a model or a training framework.

The GPU test consumes a bounded sample of these predictions. Replay counts
target verification calls on a fixed stream of target IDs, never throughput.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import struct

import numpy as np
from muse_julietta_draft import (
    F, H, MAGIC, N, RECORD, VOCAB, WINDOW, arrays, build_priors,
    encode, features, infer, metrics, split_corpus,
)

ROWS = 8


def weights(path, train):
    """Recover network arrays and prove the priors came only from train."""
    size = len(MAGIC) + 4 * H * (F+1) + N * RECORD.size + 4
    if path.stat().st_size != size:
        raise ValueError("invalid checkpoint length")
    with path.open("rb") as f:
        data = f.read(size+1)
    w = np.frombuffer(data, "<f4", H*(F+1), len(MAGIC))
    a, b = w[:H*F].reshape(H, F), w[H*F:].reshape(1, H)
    table = build_priors(train)
    if encode(a, b, table) != data:
        raise ValueError("checkpoint or its training priors differ")
    return a, b, table


def predict(tokens, net, floor=0., vocab=VOCAB):
    a, b, table = net
    prefix = list(tokens[-WINDOW:])
    if not prefix or not np.isfinite(floor) or not 2 <= vocab <= VOCAB:
        raise ValueError("invalid prefix or vocabulary")
    if any(x < 0 or x >= vocab for x in prefix):
        raise ValueError("ID outside vocabulary")
    prop = [prefix[-1]]
    for step in range(1, ROWS):
        at = len(prefix)-1
        previous = [j for j in range(max(0, at+1-WINDOW), at) if prefix[j] == prefix[at]]
        values, x = features(prefix, at+1, previous, table if vocab == VOCAB else {})
        scores = infer(x, a, b)
        best = scores[1:].argmax()+1
        if step == 1:
            margin = float(scores[best]-scores[0]) if len(values)>1 else -1e9
            if len(values) == 1 or margin <= floor:
                return None, margin
        prop.append(values[best] if len(values)>1 else prefix[at])
        prefix.append(prop[-1])
    return prop, margin


def suffix_proposal(history):
    """Independent scalar oracle for MuseNgramCache. No generated guesses are inserted."""
    n = len(history)
    best, period = 2, 0
    for lag in range(1, min(n, 8193)):
        if n - lag <= best:
            break
        if history[n - lag - 1] != history[-1]:
            continue
        match = 1
        while match < min(32, n - lag) and history[n-lag-1-match] == history[n-1-match]:
            match += 1
        if match > best:
            best, period = match, lag
            if best == 32:
                break
    if not period:
        return None
    return [history[-1], *(history[n-period+i % period] for i in range(ROWS-1))]


def replay(prompt, answer, net, floor, *, qsa=True, fallback=False):
    """Inputs include EOS. Consume the mismatch correction once, then rescore."""
    if not prompt or not answer:
        raise ValueError("missing target IDs")
    history = prompt + answer
    i, attempts, first = 1, 0, 0
    suffix_calls = suffix_first = 0
    hist = [0] * (ROWS+1)
    while i < len(answer):
        pos = len(prompt)+i-1
        offered = None
        if len(answer)-i >= 2 and not (qsa and pos <= 2051 < pos+ROWS):
            attempts += 1
            offered, _ = predict(history[max(0, pos+1-WINDOW):pos+1], net, floor)
            if fallback and offered is None:
                offered = suffix_proposal(history[max(0, pos+1-8224):pos+1])
                if offered:
                    suffix_calls += 1
                    suffix_first += int(offered[1] == answer[i])
        if offered is None:
            hist[0] += 1
            i += 1
            continue
        accepted = 1
        while (accepted < ROWS and i+accepted < len(answer)
               and offered[accepted] == answer[i+accepted-1]):
            accepted += 1
        first += int(accepted > 1)
        hist[accepted] += 1
        i += accepted
    delivered = sum(k*v for k, v in enumerate(hist))
    assert delivered+hist[0] == len(answer)-1
    return dict(output=len(answer), attempts=attempts, verified=sum(hist[1:]), first_match=first,
                scalar=hist[0], delivered_by_batch=delivered,
                ngram_proposals=suffix_calls, ngram_first_correct=suffix_first,
                target_calls=sum(hist), histogram=hist,
                tokens_per_target_call=(len(answer)-1)/max(1, sum(hist)))


def make_cases(path, docs, net, count, seed=816):
    rng = np.random.default_rng(seed)
    offered = 0
    with path.open("xb") as f:
        f.write(struct.pack("<8sI", b"MGDTEST1", count))
        for j in range(count):
            doc = docs[j % len(docs)]
            stop = int(rng.integers(1, len(doc)+1))
            ids = doc[max(0, stop-WINDOW):stop]
            if j < 8:
                ids = ([5, 4, 7]*WINDOW)[:(1, 2, 3, 31, 32, 33, WINDOW-1, WINDOW)[j]]
            if j == 8:
                ids = [1]*WINDOW
            if j == 9:
                ids = sum(([2, i] for i in range(1, 70)), []) + [2]
            p, margin = predict(ids, net)
            offered += int(p is not None)
            f.write(struct.pack("<i", len(ids)))
            f.write(np.asarray(ids, dtype="<i4").tobytes())
            f.write(struct.pack("<8ifi", *(p or [ids[-1]]+[0]*7), margin, int(p is not None)))
    if not 0 < offered < count:
        raise RuntimeError("need examples of both decisions")
    return {"examples": count, "offered": offered}


def run(args):
    train, docs = split_corpus(args.corpus)
    net = weights(args.proposal, train)
    val = arrays(docs, net[2], 1)
    result = dict(sha256=hashlib.sha256(args.proposal.read_bytes()).hexdigest(),
                  held_out=metrics(*val, *net[:2]))
    del val
    args.dest.mkdir(parents=True, exist_ok=False)
    if args.stream:
        src = json.loads(args.stream.read_text(encoding="utf8"))
        result["replay"] = {}
        result["with_ngram"] = {}
        for name, row in src.items():
            ids, answer = row["prompt"], row["tokens"]
            if any(type(x) is not int or not 0 <= x < VOCAB for x in ids+answer):
                raise ValueError("invalid target sequence")
            result["replay"][name] = {str(f): replay(ids, answer, net, f) for f in args.floors}
            result["with_ngram"][name] = replay(ids, answer, net, 0., fallback=True)
            docs.append(ids+answer)
    result["gpu_test"] = make_cases(args.dest/"cases.bin", docs, net, args.count)
    text = json.dumps(result, indent=2, allow_nan=False)
    (args.dest/"result.json").write_text(text+"\n", encoding="utf8")
    print(text)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("corpus", "proposal", "dest"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--count", type=int, default=1024)
    parser.add_argument("--stream", type=Path)
    parser.add_argument("--floors", type=float, nargs="+", default=[0., 1., 2.])
    args = parser.parse_args()
    if not 16 <= args.count <= 4096:
        parser.error("supply 16 to 4,096 test cases")
    run(args)
