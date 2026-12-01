#!/usr/bin/env python3
"""dfly_sim.py FILE.strata DUMPDIR ID [ID...] [--k 1,3] [--cut 0.45] [--ctx 96] - the speculative loop SIMULATED offline on the target's own greedy text, with the float64 NumPy
port of the pack's drafter (ling32_dflyref.py, checked against the pack's torch module and the engine) on the real taps of the engine (strata-ling32 --spec dfly --dump-taps-jobs).

The target's greedy text is exactly what a greedy speculative run commits, so the cycles the simulation visits are the cycles of the engine: cycle at position p (the last committed
token's predecessor): draft from taps[p - ctx + 1 .. p], h_final[p], anchor x_{p+1}; the K draft slots are rolled out left to right (D-cut as the engine / the guide: slot 0 always,
slot k >= 1 while the cumulative confidence stays >= cut); accepted a = leading drafts equal to x_{p+2}, ...; the next cycle starts at p + 1 + a.  Reports alpha_0 (a >= 1) and
tokens per verify per prompt and in total, for each K, for comparison with the engine's `acceptance` / `tokens_per_verify` of the same prompts (the *.gen.json of --genjobs runs).
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ling32_dflyref as R
from dfly_offline import Row


def main():
    args = sys.argv[1:]
    path, d = args[0], args[1]
    ks, cut, ctx = [1, 3], 0.45, 96
    ids_list = []
    i = 2
    while i < len(args):
        if args[i] == "--k":
            ks = [int(x) for x in args[i + 1].split(",")]; i += 2
        elif args[i] == "--cut":
            cut = float(args[i + 1]); i += 2
        elif args[i] == "--ctx":
            ctx = int(args[i + 1]); i += 2
        else:
            ids_list.append(args[i]); i += 1
    r = R.DflyRef(path)
    rows = Row(path)
    D, B = r.D, r.B
    emb, head = {}, {}

    def E(t):
        t = int(t)
        if t not in emb:
            emb[t] = rows.row("model.word_embeddings.weight", t)
        return emb[t]

    def Hd(t):
        t = int(t)
        if t not in head:
            head[t] = rows.row("lm_head.weight", t)
        return head[t]
    tot = {k: [0, 0, 0] for k in ks}      # cycles, accepted drafts, cycles with a >= 1
    for pid in ids_list:
        ids = np.fromfile(f"{d}/{pid}.ids.i32", np.int32)
        T = len(ids)
        taps = np.fromfile(f"{d}/{pid}.taps.f32", np.float32).reshape(T, r.nt, D).astype(np.float64)
        hfin = np.fromfile(f"{d}/{pid}.hfin.f32", np.float32).reshape(T, D).astype(np.float64)
        plen = int(open(f"{d}/{pid}.plen").read()) if os.path.exists(f"{d}/{pid}.plen") else None
        if plen is None:
            raise SystemExit(f"{d}/{pid}.plen missing (the prompt length)")
        res = {}
        for K in ks:
            p = plen - 1
            cyc = acc = a0 = 0
            while p + 2 + K < T:
                lo = max(0, p + 1 - ctx)
                z = R.DflyRef.backbone(r, taps[lo:p + 1], hfin[p], E(ids[p + 1]))
                prev = int(ids[p + 1])
                cum, drafts = 1.0, []
                for k in range(K):
                    h, conf = r.correct(z[k:k + 1], E(prev)[None])
                    cum *= float(conf[0])
                    if k >= 1 and cum < cut:
                        break
                    scr = r.screen_w @ h[0]
                    cand = np.argsort(-scr, kind="stable")[:64]
                    gid = r.screen_ids[cand]
                    ex = np.array([Hd(g) @ h[0] for g in gid])
                    prev = int(gid[int(np.argsort(-ex, kind="stable")[0])])
                    drafts.append(prev)
                a = 0
                while a < len(drafts) and drafts[a] == int(ids[p + 2 + a]):
                    a += 1
                cyc += 1
                acc += a
                a0 += 1 if a >= 1 else 0
                p += 1 + a
            res[K] = (cyc, acc, a0)
            tot[K][0] += cyc; tot[K][1] += acc; tot[K][2] += a0
            print(f"{pid:<8} K_max {K}: {cyc} cycles, alpha_0 {a0 / max(cyc, 1):.3f}, tokens / verify {1 + acc / max(cyc, 1):.3f}", flush=True)
    for K in ks:
        c, a, a0 = tot[K]
        print(f"TOTAL    K_max {K}: {c} cycles, alpha_0 {a0 / max(c, 1):.3f}, tokens / verify {1 + a / max(c, 1):.3f}")


if __name__ == "__main__":
    main()
