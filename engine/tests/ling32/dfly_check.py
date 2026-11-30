#!/usr/bin/env python3
"""dfly_check.py FILE.strata OUTDIR - compares the dumps of ling32_dfly_test with the float64 NumPy reference (ling32_dflyref.py).
Usage: python -I -B dfly_check.py FILE.strata OUTDIR"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ling32_dflyref as R


def rel(a, b):
    return float(np.abs(a - b).max() / max(1e-12, np.abs(b).max()))


def main():
    path, out = sys.argv[1], sys.argv[2]
    r = R.DflyRef(path)
    D, B = r.D, r.B
    taps = np.fromfile(f"{out}/taps.f32", np.float32).reshape(-1, r.nt, D)
    hfin = np.fromfile(f"{out}/hfin.f32", np.float32)
    ids = np.fromfile(f"{out}/ids.i32", np.int32)
    embed = r.f.tensor("model.word_embeddings.weight")
    head = r.f.tensor("lm_head.weight")
    z_c = np.fromfile(f"{out}/z.f32", np.float32).reshape(B, D)
    h_c = np.fromfile(f"{out}/hout.f32", np.float32).reshape(B, D)
    conf_c = np.fromfile(f"{out}/conf.f32", np.float32)
    scr_c = np.fromfile(f"{out}/screen.f32", np.float32).reshape(B, -1)
    anchor = int(ids[0])
    z = r.backbone(taps, hfin, embed[anchor])
    ok = True

    def rep(name, e, tol):
        nonlocal ok
        good = e < tol
        ok = ok and good
        print(f"  {name:<40} max rel err {e:.2e}   {'ok' if good else 'FAIL'}")

    rep("z after the 5 layers", rel(z_c, z), 2e-3)
    # the latent cache rows of layers 0 and 4
    g = r.conditioning(taps.astype(np.float64))
    for li in (0, 4):
        w = r.L[li]
        kva = g[li] @ w["kva"].T
        lat = np.concatenate([R.rms(kva[:, :r.KL], w["kvln"]), kva[:, r.KL:]], 1)
        c_c = np.fromfile(f"{out}/cache{li}.f32", np.float32).reshape(-1, r.KL + r.ROPE)
        rep(f"cache rows of draft layer {li}", rel(c_c, lat), 2e-3)
    # hidden correction with the drafted tokens as predecessors, confidence, screen logits, the pick
    prev = np.array([ids[k] for k in range(B)])
    h, conf = r.correct(z_c.astype(np.float64), embed[prev])
    rep("corrected hidden (given C++ z)", rel(h_c, h), 2e-3)
    rep("confidence", rel(conf_c, conf), 2e-3)
    scr = r.screen_logits(h_c.astype(np.float64))
    rep("screen logits", rel(scr_c, scr), 2e-3)
    picks = []
    for k in range(B):
        cand = np.argsort(-scr[k], kind="stable")[:64]
        gid = r.screen_ids[cand]
        ex = head[gid].astype(np.float64) @ h_c[k].astype(np.float64)
        picks.append(int(gid[np.argsort(-ex, kind="stable")[0]]))
    same = [int(ids[k + 1]) == picks[k] for k in range(B)]
    print(f"  greedy picks (top-64 screen candidates rescored with lm_head): C++ {list(map(int, ids[1:B+1]))} ref {picks}  {'ok' if all(same) else 'FAIL'}")
    ok = ok and all(same)
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


main()
