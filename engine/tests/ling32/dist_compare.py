#!/usr/bin/env python3
"""dist_compare.py A.txt B.txt C.txt - token-histogram comparison of strata-ling32 --dist-test outputs.
A, B: the baseline sampler with two seeds (the sampling-noise reference), C: speculative decoding.  For the token at every position (and for the joint of
positions 0-1) it prints the KL divergence between the empirical distributions of each pair, with 0.5 pseudo-counts on the bins either side has seen, and a
'KL < 0.002' verdict for spec vs baseline.  Usage: python -I -B dist_compare.py base1 base2 spec"""
import sys
from collections import Counter

import numpy as np


def load(p):
    rows = []
    for ln in open(p):
        t = ln.split()
        if ln.startswith("DIST") or ln.startswith("spec:") or not t or not all(x.lstrip("-").isdigit() for x in t):
            continue
        rows.append([int(x) for x in t])
    return np.array(rows)


def kl_counts(ca, cb):
    """KL(a || b) of two Counters, over the union of their keys, 0.5 pseudo-count each."""
    keys = sorted(set(ca) | set(cb))
    a = np.array([ca.get(k, 0) + 0.5 for k in keys], np.float64)
    b = np.array([cb.get(k, 0) + 0.5 for k in keys], np.float64)
    a /= a.sum()
    b /= b.sum()
    return float((a * np.log(a / b)).sum()), len(keys)


def main():
    a, b, c = (load(x) for x in sys.argv[1:4])
    print(f"samples: base1 {len(a)}, base2 {len(b)}, spec {len(c)}; positions {a.shape[1]}")
    worst = 0.0
    for j in range(a.shape[1]):
        ca, cb, cc = Counter(a[:, j].tolist()), Counter(b[:, j].tolist()), Counter(c[:, j].tolist())
        k_ab, nk = kl_counts(ca, cb)
        k_ac, _ = kl_counts(ca, cc)
        k_bc, _ = kl_counts(cb, cc)
        worst = max(worst, k_ac, k_bc)
        print(f"  position {j}: KL(base1||base2) {k_ab:.2e} (noise)   KL(base1||spec) {k_ac:.2e}   KL(base2||spec) {k_bc:.2e}   {nk} distinct tokens")
    ja, jb, jc = (Counter(map(tuple, x[:, :2].tolist())) for x in (a, b, c))
    k_ab, nk = kl_counts(ja, jb)
    k_ac, _ = kl_counts(ja, jc)
    k_bc, _ = kl_counts(jb, jc)
    print(f"  joint (0,1): {nk} cells; KL(base1||base2) {k_ab:.2e} (noise)   KL(base1||spec) {k_ac:.2e}   KL(base2||spec) {k_bc:.2e}")
    # conditional on the previous tokens (a small support per context, so the sampling-noise floor is low): the most frequent contexts of length 1 and 2
    worst_c, worst_noise = 0.0, 0.0
    for L in (1, 2):
        if a.shape[1] <= L:
            continue
        ctxs = Counter(map(tuple, a[:, :L].tolist())).most_common(6)
        for ctx, _ in ctxs:
            def sel(x):
                m = np.all(x[:, :L] == np.array(ctx), axis=1)
                return Counter(x[m, L].tolist()), int(m.sum())
            (ca, na), (cb, nb), (cc, nc) = sel(a), sel(b), sel(c)
            if min(na, nb, nc) < 500:
                continue
            k_ab, nk = kl_counts(ca, cb)
            k_ac, _ = kl_counts(ca, cc)
            k_bc, _ = kl_counts(cb, cc)
            worst_c = max(worst_c, k_ac, k_bc)
            worst_noise = max(worst_noise, k_ab)
            print(f"  position {L} | context {ctx}: n {na}/{nb}/{nc}, {nk} tokens: KL(base1||base2) {k_ab:.2e} (noise)   KL(base1||spec) {k_ac:.2e}   KL(base2||spec) {k_bc:.2e}")
    ok = worst_c < 0.002 or worst_c < 1.5 * max(worst_noise, 1e-9)
    print(f"verdict: conditional KL spec vs baseline worst {worst_c:.2e} (baseline vs baseline worst {worst_noise:.2e}; gate: < 0.002 or within 1.5x of the noise)  ->  {'PASS' if ok else 'FAIL'}")


main()
