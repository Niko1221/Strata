#!/usr/bin/env python3
"""dfly_cachecheck.py FILE.strata CACHEDIR TAPSDIR - the drafter's prefix cache after a speculative run against the rows that a plain pass over the same tokens gives.
CACHEDIR: strata-ling32 --spec dfly --dump-cache (cache0.f32, cache4.f32, ids.i32); TAPSDIR: --dump-taps over the same ids.  Row i of the cache is the target position i."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ling32_dflyref as R


def main():
    path, cd, td = sys.argv[1:4]
    r = R.DflyRef(path)
    ids = np.fromfile(f"{cd}/ids.i32", np.int32)
    ids2 = np.fromfile(f"{td}/ids.i32", np.int32)
    assert (ids == ids2).all(), "the two dumps are over different token sequences"
    T = len(ids)
    taps = np.fromfile(f"{td}/taps.f32", np.float32).reshape(T, r.nt, r.D).astype(np.float64)
    g = r.conditioning(taps)
    ok = True
    for li in (0, 4):
        w = r.L[li]
        kva = g[li] @ w["kva"].T
        lat = np.concatenate([R.rms(kva[:, :r.KL], w["kvln"]), kva[:, r.KL:]], 1)
        c = np.fromfile(f"{cd}/cache{li}.f32", np.float32).reshape(-1, r.KL + r.ROPE)
        n = len(c)
        err = np.abs(c - lat[:n]).max(1) / np.abs(lat[:n]).max(1)
        print(f"layer {li}: cache rows {n} of {T} tokens; max relative error per row: worst {err.max():.2e} (row {int(err.argmax())}), median {np.median(err):.2e}, rows above 1e-3: {int((err > 1e-3).sum())}")
        ok = ok and err.max() < 5e-3
    print("PASS" if ok else "FAIL")


main()
