"""Median (min-max) of the long prompt per arm, from the ab_engine.py logs in this folder: python summarize.py"""
import json, statistics, sys, glob, os
for m in ("ud", "ornith"):
    for w in (14000, 42000, 84000, 120000):
        f = f"{m}-{w}.jsonl"
        if not os.path.exists(f): continue
        rows = [json.loads(x) for x in open(f) if x.strip()]
        rows = [r for r in rows if r.get("req") == "long"]
        out = []
        for arm in ("GEMM", "FA"):
            rr = [r for r in rows if r.get("arm") == arm]
            p = [r["prompt"] for r in rr if r.get("prompt")]; d = [r["decode"] for r in rr if r.get("decode")]
            n = rr[0].get("prompt_n") if rr else None
            out.append((arm, n, len(p), statistics.median(p), min(p), max(p), statistics.median(d), min(d), max(d)))
        g, a = out
        print(f"{m:6s} {g[1]:>7} tok | GEMM prompt {g[3]:7.0f} ({g[4]:.0f}-{g[5]:.0f}) decode {g[6]:.1f} ({g[7]:.1f}-{g[8]:.1f}) n={g[2]} "
              f"| FA prompt {a[3]:7.0f} ({a[4]:.0f}-{a[5]:.0f}) decode {a[6]:.1f} ({a[7]:.1f}-{a[8]:.1f}) n={a[2]} | x{a[3]/g[3]:.2f}")
