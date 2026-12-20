"""Measure best subset reconstruction before FFN post-normalization."""
from itertools import combinations
from pathlib import Path
import argparse
import json
import numpy as np


def best_independent(g, k):
    """Best nonnegative gates on at most k experts. Enumerate boundary faces too."""
    best = 1.0
    for size in range(1, k + 1):
        for subset in combinations(range(4), size):
            idx = list(subset)
            block = g[np.ix_(idx, idx)]
            weights = np.linalg.lstsq(block, g[idx].sum(axis=1), rcond=None)[0]
            if np.any(weights < 0):
                continue
            residual = np.ones(4)
            residual[idx] -= weights
            best = min(best, np.sqrt(max(0, residual @ g @ residual / g.sum())))
    return best


def analyze(log, independent=False):
    grams = {}
    for line in log.read_text(encoding="utf-8").splitlines():
        if not line.startswith("MUSE_GRAM "):
            continue
        _, step, layer, *values = line.split()
        gram = np.asarray(values, dtype=float).reshape((4, 4))
        if not np.isfinite(gram).all() or not np.allclose(gram, gram.T) or gram.sum() <= 0:
            raise ValueError("invalid Gram matrix")
        grams[int(step), int(layer)] = gram
    if set(grams) != {(s, l) for s in range(2) for l in range(52)}:
        raise ValueError("need two full steps across all 52 layers")
    result = {}
    for k in (1, 2, 3, 4):
        errors = []
        for g in grams.values():
            if independent:
                errors.append(best_independent(g, k))
                continue
            best = 1.0
            for subset in combinations(range(4), k):
                v = np.zeros(4)
                v[list(subset)] = 1
                # Optimal nonnegative common scale, even allowing an oracle
                # access to all four expert contributions for this token.
                norm = v @ g @ v
                if norm > 0:
                    scale = max(0, (v @ g).sum() / norm)
                    residual = 1 - scale * v
                    best = min(best, np.sqrt(max(0, residual @ g @ residual / g.sum())))
            errors.append(float(best))
        result[k] = dict(median=float(np.median(errors)), maximum=max(errors), minimum=min(errors))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("--independent", action="store_true")
    args = parser.parse_args()
    print(json.dumps(analyze(args.log, args.independent), indent=2))
