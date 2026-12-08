#!/usr/bin/env python3
"""Phase 2/3 Trace Analyzer: Oracle Gap Decomposition & Amdahl's Law Estimation."""

import argparse
import glob
import json
import os
import sys
from collections import defaultdict


def load_policy_trace(path: str):
    records = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            records.append(json.loads(line))
    return records


def summarize_records(records):
    steps = defaultdict(lambda: {
        "wall_us": 0.0, "gpu_us": 0.0, "cpu_us": 0.0, "pcie_us": 0.0,
        "swap_us": 0.0, "solver_us": 0.0, "imbalance_us": 0.0
    })
    routed = vram = pcie = cpu = swaps = prefetched = 0
    for r in records:
        s = steps[r["step"]]
        s["wall_us"] += r["wall_us"]
        s["gpu_us"] += r["gpu_us"]
        s["cpu_us"] += r["cpu_us"]
        s["pcie_us"] += r["pcie_us"]
        s["swap_us"] += r["swap_us"]
        s["solver_us"] += r["solver_us"]
        gp = r["gpu_us"] + r["pcie_us"]
        c = r["cpu_us"]
        s["imbalance_us"] += max(gp, c) - 0.5 * (gp + c)

        routed += r["routed"]
        vram += r["vram_hits"]
        pcie += r["pcie"]
        cpu += r["cpu"]
        swaps += r["swaps"]
        prefetched += r.get("prefetched", 0)

    n_steps = max(1, len(steps))
    wall_list = sorted(v["wall_us"] for v in steps.values())
    avg_step_ms = sum(wall_list) / n_steps / 1000.0
    p95_ms = wall_list[min(len(wall_list) - 1, int(0.95 * len(wall_list)))] / 1000.0
    return {
        "policy": records[0]["policy"] if records else "unknown",
        "steps": n_steps,
        "avg_step_ms": avg_step_ms,
        "p95_ms": p95_ms,
        "tok_s": 1000.0 / avg_step_ms if avg_step_ms > 0 else 0.0,
        "hit_pct": (vram / routed * 100.0) if routed else 0.0,
        "pcie_pct": (pcie / routed * 100.0) if routed else 0.0,
        "cpu_pct": (cpu / routed * 100.0) if routed else 0.0,
        "swaps": swaps,
        "prefetched": prefetched,
        "avg_solver_us": sum(v["solver_us"] for v in steps.values()) / max(1, len(records)),
        "avg_gpu_ms": sum(v["gpu_us"] for v in steps.values()) / n_steps / 1000.0,
        "avg_swap_ms": sum(v["swap_us"] for v in steps.values()) / n_steps / 1000.0,
        "avg_solver_step_ms": sum(v["solver_us"] for v in steps.values()) / n_steps / 1000.0,
        "avg_imbalance_ms": sum(v["imbalance_us"] for v in steps.values()) / n_steps / 1000.0,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trace-dir", help="Directory containing <policy>.jsonl files")
    ap.add_argument("--out", help="Output Markdown file path (default: stdout)")
    ap.add_argument("files", nargs="*")
    args = ap.parse_args()

    paths = list(args.files)
    if args.trace_dir:
        paths.extend(sorted(glob.glob(os.path.join(args.trace_dir, "*.jsonl"))))
    if not paths:
        sys.exit("No JSONL trace files provided.")

    summaries = {}
    for p in paths:
        recs = load_policy_trace(p)
        if recs:
            sm = summarize_records(recs)
            summaries[sm["policy"]] = sm

    order = ["strata_original", "greedy", "milp", "mpc", "hybrid", "oracle"]
    ordered = [summaries[k] for k in order if k in summaries] + [
        v for k, v in summaries.items() if k not in order
    ]
    base = summaries.get("strata_original", ordered[0])
    oracle = summaries.get("oracle", min(ordered, key=lambda x: x["avg_step_ms"]))

    lines = [
        "# Strata Optimization Runtime Trace Analysis",
        "",
        f"- **Baseline**: `{base['policy']}` ({base['avg_step_ms']:.3f} ms/step)",
        f"- **Oracle Reference**: `{oracle['policy']}` ({oracle['avg_step_ms']:.3f} ms/step)",
        "",
        "## 1. Policy Performance Summary",
        "",
        "| Policy | Avg Step [ms] | P95 [ms] | Est. tok/s | VRAM Hit [%] | Swaps | Prefetch | Solver [us] | vs Baseline | Oracle Gap |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for sm in ordered:
        sp = base["avg_step_ms"] / sm["avg_step_ms"] if sm["avg_step_ms"] > 0 else 1.0
        gap = (sm["avg_step_ms"] - oracle["avg_step_ms"]) / oracle["avg_step_ms"] * 100.0
        lines.append(
            f"| `{sm['policy']}` | {sm['avg_step_ms']:.3f} | {sm['p95_ms']:.3f} | {sm['tok_s']:.2f} | "
            f"{sm['hit_pct']:.2f} | {sm['swaps']} | {sm['prefetched']} | {sm['avg_solver_us']:.2f} | "
            f"{sp:.2f}x | {gap:+.2f}% |"
        )

    # Amdahl's Law estimation
    # Irreducible floor ~ all-hit GPU resident compute floor estimated from oracle GPU time scaled to 100% hit
    oracle_hit = max(0.05, oracle["hit_pct"] / 100.0)
    est_gpu_floor_ms = oracle["avg_gpu_ms"] / oracle_hit
    f_opt = max(0.05, min(0.95, 1.0 - est_gpu_floor_ms / base["avg_step_ms"]))
    s_max = 1.0 / (1.0 - f_opt)

    lines.extend([
        "",
        "## 2. Amdahl's Law Estimation",
        "",
        f"- Estimated optimizable fraction ($f$): **{f_opt*100:.2f}%**",
        f"- Irreducible compute floor ($1-f$): **{(1.0-f_opt)*100:.2f}%** ({est_gpu_floor_ms:.3f} ms/step)",
        f"- Theoretical speedup ceiling ($S_\\max$): **{s_max:.2f}x**",
    ])

    report = "\n".join(lines) + "\n"
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(report)
    else:
        print(report)


if __name__ == "__main__":
    main()
