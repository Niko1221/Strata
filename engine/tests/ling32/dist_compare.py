#!/usr/bin/env python3
"""dist_compare.py A.txt B.txt C.txt - token-histogram comparison of strata-ling32 --dist-test outputs.
A, B: the baseline sampler with two seeds (the sampling-noise reference), C: speculative decoding.  Prints the KL divergence of the
empirical distribution of the token at every position (and of the joint of positions 0-1) between each pair, and a 'KL < 0.002' verdict
for spec vs baseline.  Usage: python -I -B dist_compare.py base1 base2 spec"""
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


def hist(col, vocab):
    c = np.bincount(col, minlength=vocab).astype(np.float64)
    return c / c.sum()


def kl(p, q, eps_mass):
    # KL(p || q) with a smoothed q so unseen-in-q bins do not blow up (the bins are populated by ~N samples)
    q = (q + eps_mass) / (q + eps_mass).sum()
    m = p > 0
    return float((p[m] * np.log(p[m] / q[m])).sum())


def main():
    a, b, c = (load(x) for x in sys.argv[1:4])
    V = int(max(a.max(), b.max(), c.max())) + 1
    print(f"samples: base1 {len(a)}, base2 {len(b)}, spec {len(c)}; positions {a.shape[1]}")
    worst = 0.0
    for j in range(a.shape[1]):
        pa, pb, pc = hist(a[:, j], V), hist(b[:, j], V), hist(c[:, j], V)
        eps = 0.5 / len(a)
        k_ab, k_ac, k_bc = kl(pa, pb, eps), kl(pa, pc, eps), kl(pb, pc, eps)
        worst = max(worst, k_ac, k_bc)
        print(f"  position {j}: KL(base1||base2) {k_ab:.2e} (noise)   KL(base1||spec) {k_ac:.2e}   KL(base2||spec) {k_bc:.2e}   distinct tokens {len(set(a[:, j]))} / {len(set(c[:, j]))}")
    # joint of the first two positions
    def joint(x):
        cnt = Counter(map(tuple, x[:, :2]))
        return cnt
    ja, jb, jc = joint(a), joint(b), joint(c)
    keys = sorted(set(ja) | set(jb) | set(jc))
    def vec(cnt):
        v = np.array([cnt.get(k, 0) for k in keys], np.float64)
        return v / v.sum()
    va, vb, vc = vec(ja), vec(jb), vec(jc)
    eps = 0.5 / len(a)
    print(f"  joint (0,1): {len(keys)} cells; KL(base1||base2) {kl(va, vb, eps):.2e}   KL(base1||spec) {kl(va, vc, eps):.2e}   KL(base2||spec) {kl(vb, vc, eps):.2e}")
    print(f"verdict: worst per-position KL spec vs baseline {worst:.2e}  ->  {'PASS (< 0.002)' if worst < 0.002 else 'FAIL'}")


main()
