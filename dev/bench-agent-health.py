#!/usr/bin/env python3
"""Case health / flakiness detection for agent benchmaxing results.

Analyzes results across runs to identify cases that are unstable (high
variance in tok/s), consistently held, or have quality drift. Helps you
decide which cases need more runs (STRATA_RUNS) and which are safe to run
with fewer.

Usage:

    # health check on a single results directory
    python3 dev/bench-agent-health.py dev/agent-bench-dev-0177-19184-quick/

    # compare health across two runs (before/after)
    python3 dev/bench-agent-health.py \
        dev/agent-bench-run-a/ dev/agent-bench-run-b/

    # flag cases with CV > 15% as flaky
    python3 dev/bench-agent-health.py --cv-threshold 15.0 dev/agent-bench-run-a/

    # machine-readable CSV output
    python3 dev/bench-agent-health.py --csv dev/agent-bench-run-a/

Output per (case_id, mode):
  * n = completed runs, held = held runs
  * mean tok/s, std tok/s, CV% (coefficient of variation)
  * held rate %
  * health flag: OK / FLAKY (high CV) / UNSTABLE (high hold rate) / BOTH
  * recommendation: runs needed or "stable"
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any


def load_records(path: Path) -> list[dict[str, Any]]:
    records = []
    if not path.is_file():
        return records
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except ValueError:
                continue
    return records


def expand_paths(paths: list[Path]) -> list[Path]:
    expanded: list[Path] = []
    for path in paths:
        if path.is_dir():
            expanded.extend(sorted(path.glob("results_*.jsonl")))
            expanded.extend(sorted(path.glob("results.jsonl")))
        elif path.is_file():
            expanded.append(path)
    return expanded


def extract_tok_s(records: list[dict[str, Any]]) -> list[float]:
    values: list[float] = []
    for rec in records:
        result = rec.get("result") or {}
        status = result.get("status") or rec.get("status")
        if status != "completed":
            continue
        usage = result.get("usage") or {}
        ct = usage.get("completion_tokens", 0) or 0
        model_ms = sum(
            float(rnd.get("latency_ms", 0) or 0)
            for rnd in result.get("model_rounds") or []
        )
        if model_ms > 0 and ct > 0:
            values.append(ct / (model_ms / 1000.0))
    return values


def mean_std(values: list[float]) -> tuple[float | None, float | None]:
    n = len(values)
    if n == 0:
        return None, None
    m = sum(values) / n
    if n < 2:
        return m, None
    var = sum((x - m) ** 2 for x in values) / (n - 1)
    return m, math.sqrt(var)


def runs_needed_for_cv(target_cv: float, current_cv: float, current_n: int) -> int:
    """Estimate runs needed to achieve target CV.

    CV scales as 1/sqrt(n), so: n_needed = current_n * (current_cv / target_cv)^2
    """
    if current_cv <= 0 or current_n <= 0:
        return current_n
    needed = current_n * (current_cv / target_cv) ** 2
    return max(current_n, math.ceil(needed))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="+", type=Path,
                        help="one or two results directories or files")
    parser.add_argument(
        "--cv-threshold", type=float, default=10.0,
        help="CV%% above which a case is flagged FLAKY (default: 10.0)",
    )
    parser.add_argument(
        "--hold-threshold", type=float, default=20.0,
        help="hold rate%% above which a case is flagged UNSTABLE (default: 20.0)",
    )
    parser.add_argument(
        "--target-cv", type=float, default=5.0,
        help="target CV%% for run-count recommendation (default: 5.0)",
    )
    parser.add_argument(
        "--csv", action="store_true",
        help="print as CSV (machine-readable)",
    )
    parser.add_argument(
        "--json", action="store_true",
        help="print as JSON (machine-readable)",
    )
    args = parser.parse_args(argv)

    if len(args.paths) not in (1, 2):
        print("error: provide one or two result directories/files", file=sys.stderr)
        return 1

    groups = []
    for path in args.paths:
        records = []
        for p in expand_paths([path]):
            records.extend(load_records(p))
        groups.append(records)

    # Group records by (case_id, mode).
    def group_by_case(records: list[dict[str, Any]]) -> dict[tuple[str, str], dict[str, Any]]:
        from collections import defaultdict
        buckets: dict[tuple[str, str], dict[str, Any]] = defaultdict(
            lambda: {"tok_s": [], "completed": 0, "held": 0, "total": 0}
        )
        for rec in records:
            case_id = rec.get("case_id")
            mode = rec.get("mode")
            if not case_id or not mode:
                continue
            key = (case_id, mode)
            result = rec.get("result") or {}
            status = result.get("status") or rec.get("status")
            buckets[key]["total"] += 1
            if status == "completed":
                buckets[key]["completed"] += 1
                usage = result.get("usage") or {}
                ct = usage.get("completion_tokens", 0) or 0
                model_ms = sum(
                    float(rnd.get("latency_ms", 0) or 0)
                    for rnd in result.get("model_rounds") or []
                )
                if model_ms > 0 and ct > 0:
                    buckets[key]["tok_s"].append(ct / (model_ms / 1000.0))
            else:
                buckets[key]["held"] += 1
        return dict(buckets)

    grouped = [group_by_case(r) for r in groups]

    if len(grouped) == 1:
        # Single group: health check.
        buckets = grouped[0]
        if not buckets:
            print("no records found", file=sys.stderr)
            return 1

        header = ["case_id", "mode", "n", "held", "hold_rate%", "mean_tok_s",
                  "std_tok_s", "CV%", "health", "recommended_runs"]
        rows = []
        flaky_count = 0
        unstable_count = 0

        for (case_id, mode) in sorted(buckets):
            b = buckets[(case_id, mode)]
            n = b["completed"]
            held = b["held"]
            total = b["total"]
            hold_rate = round(held / total * 100, 1) if total > 0 else 0.0
            tok_mean, tok_std = mean_std(b["tok_s"])
            cv = None
            if tok_mean and tok_mean > 0 and tok_std is not None:
                cv = round(tok_std / tok_mean * 100, 1)

            health_flags = []
            recommended = n
            if cv is not None and cv > args.cv_threshold:
                health_flags.append("FLAKY")
                flaky_count += 1
                recommended = runs_needed_for_cv(args.target_cv, cv, n)
            if hold_rate > args.hold_threshold:
                health_flags.append("UNSTABLE")
                unstable_count += 1

            health = " & ".join(health_flags) if health_flags else "OK"
            if health == "OK":
                recommended = n  # no change needed

            rows.append({
                "case_id": case_id, "mode": mode, "n": n, "held": held,
                "hold_rate": hold_rate,
                "mean_tok_s": round(tok_mean, 4) if tok_mean is not None else None,
                "std_tok_s": round(tok_std, 4) if tok_std is not None else None,
                "cv": cv,
                "health": health,
                "recommended_runs": recommended,
            })

        if args.json:
            print(json.dumps({
                "mode": "single",
                "cv_threshold": args.cv_threshold,
                "hold_threshold": args.hold_threshold,
                "target_cv": args.target_cv,
                "total_cases": len(rows),
                "flaky_count": flaky_count,
                "unstable_count": unstable_count,
                "rows": rows,
            }, indent=2))
        elif args.csv:
            print(",".join(header))
            for row in rows:
                print(f"{row['case_id']},{row['mode']},{row['n']},{row['held']},"
                      f"{row['hold_rate']},{row['mean_tok_s']},{row['std_tok_s']},"
                      f"{row['cv']},{row['health']},{row['recommended_runs']}")
        else:
            print(f"Case health check (single group)")
            print(f"CV threshold: {args.cv_threshold}% | hold threshold: {args.hold_threshold}%")
            print(f"Target CV for recommendation: {args.target_cv}%")
            print(f"Total cases: {len(rows)} | FLAKY: {flaky_count} | UNSTABLE: {unstable_count}")
            print()
            # Convert dict rows to ordered lists for table display.
            display_rows = [[
                r["case_id"], r["mode"], str(r["n"]), str(r["held"]),
                f"{r['hold_rate']}%",
                str(r["mean_tok_s"]) if r["mean_tok_s"] is not None else "—",
                str(r["std_tok_s"]) if r["std_tok_s"] is not None else "—",
                f"{r['cv']}%" if r["cv"] is not None else "—",
                r["health"], str(r["recommended_runs"]),
            ] for r in rows]
            widths = [max(len(str(x[i])) for x in [header] + display_rows) for i in range(len(header))]
            def fmt(row):
                return " | ".join(str(v).ljust(w) for v, w in zip(row, widths))
            print(fmt(header))
            print("-+-".join("-" * w for w in widths))
            for row in display_rows:
                print(fmt(row))
            print()
            print("Legend: CV = coefficient of variation (std/mean × 100);")
            print("  FLAKY = CV above threshold (high run-to-run variance);")
            print("  UNSTABLE = hold rate above threshold;")
            print("  recommended_runs = runs needed to reach target CV.")

    else:
        # Two groups: compare health.
        buckets_a, buckets_b = grouped
        keys_a = set(buckets_a)
        keys_b = set(buckets_b)
        common = sorted(keys_a & keys_b)

        header = ["case_id", "mode", "cv_a", "cv_b", "cv_delta", "hold_a", "hold_b",
                  "health_a", "health_b", "changed"]
        rows = []

        for (case_id, mode) in common:
            a = buckets_a[(case_id, mode)]
            b = buckets_b[(case_id, mode)]
            a_mean, a_std = mean_std(a["tok_s"])
            b_mean, b_std = mean_std(b["tok_s"])
            a_cv = round(a_std / a_mean * 100, 1) if a_mean and a_mean > 0 and a_std is not None else None
            b_cv = round(b_std / b_mean * 100, 1) if b_mean and b_mean > 0 and b_std is not None else None
            cv_delta = round(b_cv - a_cv, 1) if a_cv is not None and b_cv is not None else None

            a_held_rate = round(a["held"] / a["total"] * 100, 1) if a["total"] > 0 else 0.0
            b_held_rate = round(b["held"] / b["total"] * 100, 1) if b["total"] > 0 else 0.0

            def health_label(cv, hold_rate):
                flags = []
                if cv is not None and cv > args.cv_threshold:
                    flags.append("FLAKY")
                if hold_rate > args.hold_threshold:
                    flags.append("UNSTABLE")
                return " & ".join(flags) if flags else "OK"

            h_a = health_label(a_cv, a_held_rate)
            h_b = health_label(b_cv, b_held_rate)
            changed = h_a != h_b or (cv_delta is not None and abs(cv_delta) > args.cv_threshold)

            rows.append({
                "case_id": case_id, "mode": mode,
                "cv_a": a_cv, "cv_b": b_cv, "cv_delta": cv_delta,
                "hold_a": a_held_rate, "hold_b": b_held_rate,
                "health_a": h_a, "health_b": h_b, "changed": changed,
            })

        changed_count = sum(1 for r in rows if r["changed"])

        if args.json:
            print(json.dumps({
                "mode": "compare",
                "cv_threshold": args.cv_threshold,
                "hold_threshold": args.hold_threshold,
                "common_cases": len(rows),
                "changed_count": changed_count,
                "rows": rows,
            }, indent=2))
        elif args.csv:
            print(",".join(header))
            for row in rows:
                print(f"{row['case_id']},{row['mode']},"
                      f"{row['cv_a']},{row['cv_b']},{row['cv_delta']},"
                      f"{row['hold_a']},{row['hold_b']},"
                      f"{row['health_a']},{row['health_b']},{row['changed']}")
        else:
            print(f"Case health comparison: {args.paths[0]} vs {args.paths[1]}")
            print(f"CV threshold: {args.cv_threshold}% | hold threshold: {args.hold_threshold}%")
            print(f"Common cases: {len(rows)} | health changed: {changed_count}")
            print()
            # Convert dict rows to ordered lists for table display.
            display_rows = []
            for idx, r in enumerate(rows):
                mark = " ★" if r["changed"] else ""
                display_rows.append(([
                    r["case_id"], r["mode"],
                    f"{r['cv_a']}%" if r["cv_a"] is not None else "—",
                    f"{r['cv_b']}%" if r["cv_b"] is not None else "—",
                    f"{r['cv_delta']}%" if r["cv_delta"] is not None else "—",
                    f"{r['hold_a']}%", f"{r['hold_b']}%",
                    r["health_a"], r["health_b"],
                    str(r["changed"]),
                ], mark))
            widths = [max(len(str(x[i])) for x in [header] + [d[0] for d in display_rows]) for i in range(len(header))]
            def fmt(row):
                return " | ".join(str(v).ljust(w) for v, w in zip(row, widths))
            print(fmt(header))
            print("-+-".join("-" * w for w in widths))
            for drow, mark in display_rows:
                print(fmt(drow) + mark)
            print()
            print("Legend: CV = coefficient of variation; ★ = health changed between runs.")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
