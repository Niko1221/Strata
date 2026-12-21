#!/usr/bin/env python3
"""golden_compare.py - compare `strata-ling32 --jobs` output with L32-ART's golden set (phaseA-tests/ling32/golden, see its README.md).

    python golden_compare.py make-jobs GOLDEN_DIR OUT.jsonl [--gen 128] [--tf 64]       prompts + continuations of the golden .npz files -> the engine's jobs file
    python golden_compare.py compare   GOLDEN_DIR ENGINE_OUT_DIR [--json OUT.json]       the gate numbers

Per golden prompt <id>.npz: prompt_ids, cont_ids, tf_top_ids [P,64], tf_top_logits [P,64], tf_lse [P].  The engine writes <id>.tf.bin (int32 P, K; ids [P,K];
logits [P,K]; lse [P]) for the SAME teacher-forced sequence (prompt, then the first `tf` golden continuation tokens fed one decode step at a time) and
<id>.gen.json with its own greedy continuation.  Gates (P1): teacher-forced top-1 >= 99.8 %, mean KL < 5e-4 (over all positions of all prompts), no NaN,
greedy continuation identical to the golden one for the first >= 32 tokens on most prompts.

KL is taken over the golden top-64 support: sum_i p_g(i) (log p_g(i) - log p_e(i)), p_g = exp(logit - lse) of the golden, p_e = the engine's softmax at the same
token id (its logit if the id is in the engine's own top-K, else the engine's K-th logit, an upper bound: the estimate can only be too small by the tail).
"""
from __future__ import annotations

import argparse
import json
import struct
import sys
from pathlib import Path

import numpy as np


def load_golden(gdir: Path):
    out = {}
    for p in sorted(gdir.glob("*.npz")):
        if p.name.endswith(".routes.npz"):
            continue
        z = np.load(p)
        if "prompt_ids" not in z:
            continue
        out[p.stem] = {k: z[k] for k in z.files if k in ("prompt_ids", "cont_ids", "tf_top_ids", "tf_top_logits", "tf_lse")}
    return out


def read_tf(path: Path):
    b = path.read_bytes()
    P, K = struct.unpack_from("<ii", b, 0)
    off = 8
    ids = np.frombuffer(b, np.int32, P * K, off).reshape(P, K)
    off += P * K * 4
    vals = np.frombuffer(b, np.float32, P * K, off).reshape(P, K)
    off += P * K * 4
    lse = np.frombuffer(b, np.float32, P, off)
    return ids, vals, lse


def make_jobs(gdir: Path, out: Path, gen: int, tf: int):
    g = load_golden(gdir)
    with open(out, "w") as f:
        for pid, z in g.items():
            f.write(json.dumps({"id": pid, "prompt_ids": z["prompt_ids"].tolist(), "cont_ids": z["cont_ids"].tolist(), "gen": (gen if gen > 0 else len(z["cont_ids"])), "tf": tf}) + "\n")
    print(f"{len(g)} jobs -> {out}")


def compare(gdir: Path, edir: Path, js: Path | None):
    g = load_golden(gdir)
    rows = []
    tot_pos = tot_top1 = 0
    kl_sum = 0.0
    nan = False
    for pid, z in g.items():
        tfp, genp = edir / f"{pid}.tf.bin", edir / f"{pid}.gen.json"
        if not tfp.exists():
            rows.append({"id": pid, "missing": True})
            continue
        eid, evl, els = read_tf(tfp)
        gid, glg, gls = z["tf_top_ids"], z["tf_top_logits"], z["tf_lse"]
        P = min(len(eid), len(gid))
        top1 = int((eid[:P, 0] == gid[:P, 0]).sum())
        kls = np.zeros(P)
        for p in range(P):
            emap = dict(zip(eid[p].tolist(), evl[p].tolist()))
            floor = float(evl[p, -1])
            pg = np.exp(glg[p].astype(np.float64) - float(gls[p]))
            le = np.array([emap.get(int(t), floor) for t in gid[p]], dtype=np.float64) - float(els[p])
            kls[p] = float((pg * (np.log(pg + 1e-300) - le)).sum())
        gj = json.loads(genp.read_text()) if genp.exists() else {}
        eg, gc = gj.get("gen_ids", []), z["cont_ids"].tolist()
        n_same = 0
        for a, b in zip(eg, gc):
            if a != b:
                break
            n_same += 1
        full = n_same == min(len(eg), len(gc)) and len(eg) == len(gc)
        nan = nan or bool(gj.get("nan", False))
        rows.append({"id": pid, "positions": P, "top1": top1, "top1_pct": 100.0 * top1 / P, "kl_mean": float(kls.mean()), "kl_max": float(kls.max()),
                     "greedy_same_prefix": n_same, "greedy_len_engine": len(eg), "greedy_len_golden": len(gc), "greedy_identical": bool(full), "nan": bool(gj.get("nan", False)),
                     "decode_tok_s": gj.get("decode_tok_s")})
        tot_pos += P
        tot_top1 += top1
        kl_sum += float(kls.sum())
    done = [r for r in rows if not r.get("missing")]
    summ = {"prompts": len(g), "compared": len(done), "positions": tot_pos, "top1_pct": 100.0 * tot_top1 / max(1, tot_pos), "kl_mean": kl_sum / max(1, tot_pos), "nan": nan,
            "greedy_ge32": sum(1 for r in done if r["greedy_same_prefix"] >= min(32, r["greedy_len_golden"])), "greedy_identical": sum(1 for r in done if r["greedy_identical"])}
    summ["gate_top1"] = summ["top1_pct"] >= 99.8
    summ["gate_kl"] = summ["kl_mean"] < 5e-4
    summ["gate_greedy"] = summ["greedy_ge32"] > len(done) / 2
    print(f"{'id':<14}{'pos':>6}{'top1 %':>9}{'KL mean':>11}{'KL max':>10}{'greedy same prefix / golden / engine':>40}")
    for r in rows:
        if r.get("missing"):
            print(f"{r['id']:<14}  missing")
            continue
        print(f"{r['id']:<14}{r['positions']:>6}{r['top1_pct']:>9.2f}{r['kl_mean']:>11.2e}{r['kl_max']:>10.2e}{r['greedy_same_prefix']:>14} / {r['greedy_len_golden']} / {r['greedy_len_engine']}"
              f"{'  identical' if r['greedy_identical'] else ''}{'  NaN' if r['nan'] else ''}")
    print(f"ALL: {summ['compared']}/{summ['prompts']} prompts, {summ['positions']} positions: top-1 {summ['top1_pct']:.3f} % ({'PASS' if summ['gate_top1'] else 'FAIL'} >= 99.8), "
          f"mean KL {summ['kl_mean']:.2e} ({'PASS' if summ['gate_kl'] else 'FAIL'} < 5e-4), greedy >= 32 identical on {summ['greedy_ge32']}/{summ['compared']} "
          f"({'PASS' if summ['gate_greedy'] else 'FAIL'}), NaN: {'YES' if nan else 'none'}")
    if js:
        js.write_text(json.dumps({"summary": summ, "prompts": rows}, indent=1))
    return 0 if (summ["gate_top1"] and summ["gate_kl"] and summ["gate_greedy"] and not nan) else 1


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    a = sp.add_parser("make-jobs"); a.add_argument("golden"); a.add_argument("out"); a.add_argument("--gen", type=int, default=0, help="greedy tokens per prompt; 0 = as many as the golden continuation"); a.add_argument("--tf", type=int, default=64)
    b = sp.add_parser("compare"); b.add_argument("golden"); b.add_argument("engine_out"); b.add_argument("--json")
    args = ap.parse_args()
    if args.cmd == "make-jobs":
        make_jobs(Path(args.golden), Path(args.out), args.gen, args.tf)
        return 0
    return compare(Path(args.golden), Path(args.engine_out), Path(args.json) if args.json else None)


if __name__ == "__main__":
    sys.exit(main())
