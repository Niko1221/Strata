"""Compare matched teacher-forced prompt rows over the entire Muse vocabulary."""
import argparse
import json
from pathlib import Path

import numpy as np


def compare(dense, candidate, vocab=202048, *, row_names=None):
    if vocab < 2 or dense.stat().st_size != candidate.stat().st_size:
        raise ValueError("unequal logit sizes or invalid vocabulary")
    size = dense.stat().st_size
    if not size or size % (4 * vocab):
        raise ValueError("empty or partial logit rows")
    a = np.memmap(dense, dtype="<f4", mode="r").reshape(-1, vocab)
    b = np.memmap(candidate, dtype="<f4", mode="r").reshape(-1, vocab)
    equal = top = 0
    divergence = []
    delta = 0.0
    for x, y in zip(a, b):
        if not np.isfinite(x).all() or not np.isfinite(y).all():
            raise ValueError("non-finite logits")
        top += int(x.argmax() == y.argmax())
        if np.array_equal(x.view("<u4"), y.view("<u4")):
            equal += 1
            divergence.append(0.0)
            continue
        x, y = x.astype(np.float64), y.astype(np.float64)
        delta = max(delta, float(np.max(np.abs(x-y))))
        x -= x.max()
        y -= y.max()
        x -= np.log(np.exp(x).sum())
        y -= np.log(np.exp(y).sum())
        # Sum p * (q/p - 1 - log(q/p)) to avoid cancellation near zero.
        d = y - x
        near = np.abs(d) < 0.5
        term = np.exp(y) - np.exp(x) * (1 + d)
        term[near] = np.exp(x[near]) * (np.expm1(d[near]) - d[near])
        divergence.append(float(term.sum()))
    result = dict(rows=len(a), vocab=vocab, exact_rows=equal, top1_equal=top,
                max_abs=delta, mean_kl=float(np.mean(divergence)), max_kl=max(divergence),
                passed=equal == len(a))
    if row_names is not None:
        names = list(row_names)
        if len(names) != len(a) or len(set(names)) != len(a):
            raise ValueError("expected a unique label for each logit row")
        result["kl_by_prompt"] = dict(zip(names, divergence))
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("dense", type=Path)
    ap.add_argument("candidate", type=Path)
    args = ap.parse_args()
    result = compare(args.dense, args.candidate)
    print(json.dumps(result, allow_nan=False))
    raise SystemExit(0 if result["passed"] else 1)
