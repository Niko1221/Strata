#!/usr/bin/env python3
"""Compare two agent benchmark result directories case-by-case.

Reads results_*.jsonl (or results.jsonl) from two directories and prints a
side-by-side comparison of decode tok/s and total model latency for each
(case_id, mode) pair that appears in both. This is useful for:

  * Comparing run 1 vs run 2 (run-to-run variance)
  * Comparing different engine configurations (A/B testing)
  * Before/after a change

Usage:

    python3 dev/bench-agent-compare.py \
        dev/agent-bench-run-a/ dev/agent-bench-run-b/

    # label the sides
    python3 dev/bench-agent-compare.py \
        --label-a "baseline" --label-b "fast" \
        dev/agent-bench-run-a/ dev/agent-bench-run-b/

    # machine-readable CSV output
    python3 dev/bench-agent-compare.py --csv \
        dev/agent-bench-run-a/ dev/agent-bench-run-b/

Each results file is JSONL with one record per case/run. Records have:

    {
      "case_id": "...",
      "mode": "no_context|fixed_context|adaptive",
      "status": "completed|held",
      "result": {
        "status": "completed|held",
        "model": "...",
        "usage": {...},
        "model_rounds": [{"latency_ms": ..., "usage": {...}}],
        ...
      }
    }
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any


def load_records(path: Path) -> list[dict[str, Any]]:
    records = []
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
        else:
            print(f"warning: not found, skipping: {path}", file=sys.stderr)
    return expanded


def aggregate_by_case(records: list[dict[str, Any]]) -> dict[tuple[str, str], dict[str, Any]]:
    """Aggregate records by (case_id, mode).

    Returns {(case_id, mode): {completed, held, completion_tokens, model_ms, tok_s, latency_s}}
    """
    buckets: dict[tuple[str, str], dict[str, Any]] = defaultdict(
        lambda: {"completed": 0, "held": 0, "completion_tokens": 0, "model_ms": 0.0, "cases": 0}
    )
    for rec in records:
        case_id = rec.get("case_id")
        mode = rec.get("mode")
        result = rec.get("result") or {}
        status = result.get("status") or rec.get("status")
        if not case_id or not mode:
            continue
        key = (case_id, mode)
        buckets[key]["cases"] += 1
        if status == "completed":
            buckets[key]["completed"] += 1
            usage = result.get("usage") or {}
            ct = usage.get("completion_tokens", 0) or 0
            buckets[key]["completion_tokens"] += int(ct)
            for rnd in result.get("model_rounds") or []:
                buckets[key]["model_ms"] += float(rnd.get("latency_ms", 0) or 0)
        else:
            buckets[key]["held"] += 1
    # Derive rates.
    for key, b in buckets.items():
        if b["completed"] > 0 and b["model_ms"] > 0:
            b["tok_s"] = round(b["completion_tokens"] / (b["model_ms"] / 1000.0), 2)
            b["latency_s"] = round(b["model_ms"] / 1000.0, 2)
        else:
            b["tok_s"] = None
            b["latency_s"] = None
    return dict(buckets)


def compute_delta(a_val: float | None, b_val: float | None) -> float | None:
    if a_val is None or b_val is None or a_val == 0:
        return None
    return round((b_val - a_val) / a_val * 100, 1)


def print_table(rows: list[list[str]], header: list[str]) -> None:
    widths = [max(len(str(x[i])) for x in [header] + rows) for i in range(len(header))]

    def fmt(row):
        return " | ".join(str(v).ljust(w) for v, w in zip(row, widths))

    print(fmt(header))
    print("-+-".join("-" * w for w in widths))
    for row in rows:
        print(fmt(row))


def print_csv(rows: list[list[str]], header: list[str]) -> None:
    print(",".join(header))
    for row in rows:
        print(",".join(str(v) for v in row))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dir_a", type=Path, help="first results directory or file")
    parser.add_argument("dir_b", type=Path, help="second results directory or file")
    parser.add_argument(
        "--label-a", default="A",
        help="label for the first directory (default: A)",
    )
    parser.add_argument(
        "--label-b", default="B",
        help="label for the second directory (default: B)",
    )
    parser.add_argument(
        "--csv", action="store_true",
        help="print as CSV (machine-readable)",
    )
    parser.add_argument(
        "--sort-delta", action="store_true",
        help="sort rows by tok/s delta magnitude (largest change first)",
    )
    args = parser.parse_args(argv)

    records_a = []
    for path in expand_paths([args.dir_a]):
        records_a.extend(load_records(path))
    records_b = []
    for path in expand_paths([args.dir_b]):
        records_b.extend(load_records(path))

    if not records_a:
        print(f"error: no records found in {args.dir_a}", file=sys.stderr)
        return 1
    if not records_b:
        print(f"error: no records found in {args.dir_b}", file=sys.stderr)
        return 1

    agg_a = aggregate_by_case(records_a)
    agg_b = aggregate_by_case(records_b)

    # Find common (case_id, mode) pairs.
    keys_a = set(agg_a)
    keys_b = set(agg_b)
    common = sorted(keys_a & keys_b)
    only_a = sorted(keys_a - keys_b)
    only_b = sorted(keys_b - keys_a)

    if not common:
        print("error: no common (case_id, mode) pairs between the two directories", file=sys.stderr)
        return 1

    header = ["case_id", "mode",
              f"{args.label_a}_tok/s", f"{args.label_b}_tok/s", "tok/s Δ%",
              f"{args.label_a}_lat_s", f"{args.label_b}_lat_s", "lat/s Δ%",
              f"{args.label_a}_c/h", f"{args.label_b}_c/h"]

    row_list = []
    for case_id, mode in common:
        a = agg_a[(case_id, mode)]
        b = agg_b[(case_id, mode)]
        a_tok = a["tok_s"]
        b_tok = b["tok_s"]
        a_lat = a["latency_s"]
        b_lat = b["latency_s"]
        tok_delta = compute_delta(a_tok, b_tok)
        lat_delta = compute_delta(a_lat, b_lat)
        row_list.append({
            "case_id": case_id,
            "mode": mode,
            "a_tok_s": a_tok if a_tok is not None else "—",
            "b_tok_s": b_tok if b_tok is not None else "—",
            "tok_delta": f"{tok_delta}%" if tok_delta is not None else "—",
            "a_lat_s": a_lat if a_lat is not None else "—",
            "b_lat_s": b_lat if b_lat is not None else "—",
            "lat_delta": f"{lat_delta}%" if lat_delta is not None else "—",
            "a_ch": f"{a['completed']}/{a['held']}",
            "b_ch": f"{b['completed']}/{b['held']}",
            # For sorting.
            "abs_tok_delta": abs(tok_delta) if tok_delta is not None else -1,
        })

    if args.sort_delta:
        row_list.sort(key=lambda r: r["abs_tok_delta"], reverse=True)

    table_rows = []
    for r in row_list:
        table_rows.append([
            r["case_id"], r["mode"],
            str(r["a_tok_s"]), str(r["b_tok_s"]), r["tok_delta"],
            str(r["a_lat_s"]), str(r["b_lat_s"]), r["lat_delta"],
            r["a_ch"], r["b_ch"],
        ])

    if args.csv:
        print_csv(table_rows, header)
    else:
        print(f"Comparison: {args.label_a} vs {args.label_b}")
        print(f"Common cases: {len(common)} | only in A: {len(only_a)} | only in B: {len(only_b)}")
        print()
        print_table(table_rows, header)
        print()
        print("Legend: c/h = completed/held; tok/s Δ% = (B − A) / A × 100;")
        print("  lat/s Δ% = (B − A) / A × 100; positive = B is slower.")

    if only_a:
        print()
        print(f"Only in {args.label_a}:")
        for case_id, mode in only_a[:10]:
            print(f"  {case_id} / {mode}")
        if len(only_a) > 10:
            print(f"  ... and {len(only_a) - 10} more")

    if only_b:
        print()
        print(f"Only in {args.label_b}:")
        for case_id, mode in only_b[:10]:
            print(f"  {case_id} / {mode}")
        if len(only_b) > 10:
            print(f"  ... and {len(only_b) - 10} more")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
