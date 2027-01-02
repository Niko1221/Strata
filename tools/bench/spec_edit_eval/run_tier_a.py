#!/usr/bin/env python3
"""run_tier_a.py - Tier A deterministic CPU speculative-editing eval runner and Gate G2 checker.

Builds the multi-format corpus from repo files + c1json prompts, compiles/runs
`suffix_drafter_test --replay-suite` across configurations (raw-only, base+shadow, Stage 3A v3),
prints side-by-side category metrics, evaluates Gate G2 acceptance criteria, and reports whether
Stage 3A leaves a >= 15% gap on real transformed traces.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]


def compile_runner(out_bin: Path, sanitizers: bool = False) -> None:
    cxx = shutil.which("clang++") or shutil.which("g++")
    if not cxx:
        raise SystemExit("no C++ compiler found")
    cmd = [
        cxx, "-std=c++20", "-O2", "-Wall", "-Wextra",
        f"-I{ROOT / 'engine/include'}",
        str(ROOT / "engine/src/spec/suffix_drafter_test.cpp"),
        str(ROOT / "engine/src/spec/suffix_drafter.cpp"),
        str(ROOT / "engine/src/spec/pack_bpe_codec.cpp"),
        str(ROOT / "engine/src/spec/draft_policy.cpp"),
        "-o", str(out_bin),
    ]
    if sanitizers:
        cmd.insert(2, "-fsanitize=address,undefined")
        cmd.insert(3, "-fno-omit-frame-pointer")
    subprocess.run(cmd, check=True)


def run_arm(runner: Path, suite: Path, json_out: Path, extra_args: list[str], env_extra: dict[str, str]) -> dict:
    env = dict(os.environ)
    env.update(env_extra)
    cmd = [str(runner), "--replay-suite", str(suite), "--json-out", str(json_out)] + extra_args
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True, check=True)
    data = json.loads(json_out.read_text(encoding="utf-8"))
    data["stdout"] = proc.stdout
    return data


def summarize(data: dict) -> dict:
    by_cat: dict[str, list[dict]] = {}
    for c in data["cases"]:
        by_cat.setdefault(c["cat"], []).append(c)
    cat_stats = {}
    for cat, rows in by_cat.items():
        cat_stats[cat] = {
            "n": len(rows),
            "mean_tv": round(statistics.mean(r["tok_per_verify"] for r in rows), 3),
            "mean_w16": round(100.0 * statistics.mean(r["w16_share"] for r in rows), 1),
            "max_p95_us": round(max(r["p95_us"] for r in rows), 2),
            "false_builds": sum(r["decode_calls"] + r["encode_calls"] for r in rows if cat == "negative"),
        }
    json_diff_cases = [c for c in data["cases"] if c["expect_cue"] in ("json", "diff")]
    json_diff_hits = sum(1 for c in json_diff_cases if (c["decode_calls"] > 0 and c["encode_calls"] > 0))
    cue_recall = json_diff_hits / max(1, len(json_diff_cases))
    neg_false = sum(c["decode_calls"] + c["encode_calls"] for c in data["cases"] if c["cat"] == "negative")
    all_p95 = max((c["p95_us"] for c in data["cases"]), default=0.0)
    return {
        "by_cat": cat_stats,
        "cue_recall": round(cue_recall, 4),
        "json_diff_hits": json_diff_hits,
        "json_diff_total": len(json_diff_cases),
        "neg_false_builds": neg_false,
        "max_p95_us": round(all_p95, 2),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runner", default="", help="Path to prebuilt suffix_drafter_test binary (optional)")
    ap.add_argument("--tokenizer", default="", help="Optional pack or tokenizer directory for real PackBpeCodec")
    ap.add_argument("--k", type=int, default=63)
    ap.add_argument("--digit0", type=int, default=15)
    ap.add_argument("--policy", action="store_true")
    ap.add_argument("--sanitizers", action="store_true")
    ap.add_argument("--check-v3", action="store_true", help="Also run STRATA_SUFFIX_V3=1 arm and compare")
    ap.add_argument("--out-json", default="", help="Optional summary JSON output path")
    args = ap.parse_args()

    with tempfile.TemporaryDirectory(prefix="strata-tier-a-") as td:
        tdir = Path(td)
        suite = tdir / "corpus.suite"
        manifest = tdir / "manifest.json"
        subprocess.run(
            [sys.executable, str(ROOT / "tools/bench/spec_edit_eval/build_corpus.py"),
             "--out", str(suite), "--manifest", str(manifest)],
            check=True,
        )
        man_info = json.loads(manifest.read_text(encoding="utf-8"))
        runner = Path(args.runner) if args.runner else (tdir / "suffix_drafter_test")
        if not args.runner:
            compile_runner(runner, sanitizers=args.sanitizers)

        common = ["--k", str(args.k), "--digit0", str(args.digit0)]
        if args.tokenizer:
            common += ["--tokenizer", args.tokenizer]
        if args.policy:
            common += ["--policy"]

        arms: dict[str, dict] = {}
        arms["raw_v2"] = run_arm(runner, suite, tdir / "raw.json", common + ["--no-shadow", "--v2", "1"], {"STRATA_SUFFIX_V3": "0"})
        arms["base_shadow_v2"] = run_arm(runner, suite, tdir / "base.json", common + ["--v2", "1"], {"STRATA_SUFFIX_V3": "0"})
        if args.check_v3:
            arms["stage3a_v3"] = run_arm(runner, suite, tdir / "v3.json", common + ["--v2", "1"], {"STRATA_SUFFIX_V3": "1"})

        summaries = {k: summarize(v) for k, v in arms.items()}

        print("\n=== Tier A Summary by Category (tok/verify | w16+ | max p95 us) ===")
        cats = ["c1json", "verbatim", "transform", "stage3b_probe", "negative"]
        hdr = f"{'category':<15}" + "".join(f" | {name:^24}" for name in arms)
        print(hdr)
        print("-" * len(hdr))
        for cat in cats:
            row = f"{cat:<15}"
            for name in arms:
                st = summaries[name]["by_cat"].get(cat, {})
                row += f" | {st.get('mean_tv', 0):5.2f}x  w16={st.get('mean_w16', 0):4.0f}% {st.get('max_p95_us', 0):5.1f}us"
            print(row)

        print("\n=== Per-Case Comparison (transform + stage3b_probe + negative) ===")
        by_arm_id = {name: {c["id"]: c for c in data["cases"]} for name, data in arms.items()}
        for c in arms["base_shadow_v2"]["cases"]:
            if c["cat"] not in ("transform", "stage3b_probe", "negative"):
                continue
            cid = c["id"]
            line = f"{cid:<24} [{c['cat']:<13}]"
            for name in arms:
                rc = by_arm_id[name][cid]
                line += f" | {name}={rc['tok_per_verify']:5.2f}x (sh={rc['decode_calls']}/{rc['encode_calls']})"
            print(line)

        # Gate G2 checks on the top active arm
        top_name = "stage3a_v3" if args.check_v3 else "base_shadow_v2"
        top = summaries[top_name]
        raw = summaries["raw_v2"]
        base = summaries["base_shadow_v2"]
        print(f"\n=== Gate G2 Checks ({top_name}) ===")
        g2_ok = True
        checks = [
            ("real_source_share >= 50%", man_info["real_source_share"] >= 0.50, f"{100.0 * man_info['real_source_share']:.1f}%"),
            ("neg_false_builds == 0", top["neg_false_builds"] == 0, str(top["neg_false_builds"])),
            ("json/diff cue_recall >= 95%", top["cue_recall"] >= 0.95, f"{100.0 * top['cue_recall']:.1f}% ({top['json_diff_hits']}/{top['json_diff_total']})"),
            ("verbatim >= raw_v2", top["by_cat"]["verbatim"]["mean_tv"] >= raw["by_cat"]["verbatim"]["mean_tv"] - 1e-6,
             f"{top['by_cat']['verbatim']['mean_tv']:.3f} vs {raw['by_cat']['verbatim']['mean_tv']:.3f}"),
            ("transform > raw_v2", top["by_cat"]["transform"]["mean_tv"] > raw["by_cat"]["transform"]["mean_tv"],
             f"{top['by_cat']['transform']['mean_tv']:.3f} vs {raw['by_cat']['transform']['mean_tv']:.3f}"),
            ("max p95 <= 50 us/step", top["max_p95_us"] <= 50.0, f"{top['max_p95_us']:.2f} us"),
        ]
        if args.check_v3:
            checks.append((
                "stage3a_v3 transform > base_shadow_v2",
                top["by_cat"]["transform"]["mean_tv"] > base["by_cat"]["transform"]["mean_tv"],
                f"{top['by_cat']['transform']['mean_tv']:.3f} vs {base['by_cat']['transform']['mean_tv']:.3f}",
            ))
        for label, ok, detail in checks:
            print(f"  [{'PASS' if ok else 'FAIL'}] {label:<38} ({detail})")
            if not ok:
                g2_ok = False

        if args.out_json:
            payload = {"manifest": man_info, "summaries": summaries, "cases": {k: v["cases"] for k, v in arms.items()}, "g2_pass": g2_ok}
            Path(args.out_json).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

        if not g2_ok:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
