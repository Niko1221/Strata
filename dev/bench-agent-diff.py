#!/usr/bin/env python3
"""Answer text diff between two agent benchmark result sets.

Compares results_*.jsonl from two directories case-by-case and shows the
actual answer text differences side by side, along with quality score changes.
This helps you understand *why* a regression (or improvement) happened — not
just that it happened.

Usage:

    # compare run A vs run B (default labels A/B)
    python3 dev/bench-agent-diff.py \
        dev/agent-bench-run-a/ dev/agent-bench-run-b/

    # label the sides
    python3 dev/bench-agent-diff.py \
        --label-a "baseline" --label-b "dev-abliterated" \
        dev/agent-bench-baseline/ dev/agent-bench-dev/

    # only show cases where quality changed
    python3 dev/bench-agent-diff.py \
        --quality-changed-only \
        dev/agent-bench-run-a/ dev/agent-bench-run-b/

    # machine-readable CSV output
    python3 dev/bench-agent-diff.py --csv \
        dev/agent-bench-run-a/ dev/agent-bench-run-b/

    # use a different rubric dataset for quality scoring
    python3 dev/bench-agent-diff.py \
        --dataset benchmarks/strata_graph_eval_v1.jsonl \
        dev/agent-bench-run-a/ dev/agent-bench-run-b/

Output shows, for each common (case_id, mode):
  * quality_pct for A and B (with delta)
  * a unified diff of the answer text (added/removed lines)
  * the first N characters of each answer for quick scanning
"""

from __future__ import annotations

import argparse
import difflib
import json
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


def load_quality_module():
    import importlib.util
    mod_path = Path(__file__).resolve().parent / "bench-agent-quality.py"
    spec = importlib.util.spec_from_file_location("bench_agent_quality", mod_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_dataset(path: Path) -> dict[str, dict[str, Any]]:
    dataset: dict[str, dict[str, Any]] = {}
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except ValueError:
                continue
            case_id = row.get("id")
            if case_id:
                dataset[case_id] = row
    return dataset


def score_records(records: list[dict[str, Any]],
                  dataset: dict[str, dict[str, Any]]) -> dict[tuple[str, str], list[dict[str, Any]]]:
    from collections import defaultdict
    qa_mod = load_quality_module()
    score_records_fn = qa_mod.score_records
    return score_records_fn(records, dataset)


def answer_text(rec: dict[str, Any]) -> str:
    result = rec.get("result") or {}
    return result.get("answer") or ""


def diff_lines(a_text: str, b_text: str, context: int = 2) -> list[str]:
    """Unified diff of two answer texts."""
    a_lines = a_text.splitlines() or [""]
    b_lines = b_text.splitlines() or [""]
    diff = list(difflib.unified_diff(
        a_lines, b_lines, lineterm="", n=context,
    ))
    return diff


def fmt_quality(q) -> str:
    if q is None:
        return "—"
    return f"{q}%"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dir_a", type=Path, help="first results directory or file")
    parser.add_argument("dir_b", type=Path, help="second results directory or file")
    parser.add_argument(
        "--label-a", default="A", help="label for the first directory (default: A)",
    )
    parser.add_argument(
        "--label-b", default="B", help="label for the second directory (default: B)",
    )
    parser.add_argument(
        "--dataset", type=Path,
        default=Path("benchmarks/strata_graph_eval_v1.jsonl"),
        help="benchmark dataset with rubrics (for quality scoring)",
    )
    parser.add_argument(
        "--quality-changed-only", action="store_true",
        help="only show cases where quality_pct changed between A and B",
    )
    parser.add_argument(
        "--max-diff-lines", type=int, default=30,
        help="max unified diff lines to show per case (default: 30)",
    )
    parser.add_argument(
        "--answer-preview", type=int, default=200,
        help="chars of each answer to show in preview (default: 200)",
    )
    parser.add_argument(
        "--csv", action="store_true",
        help="print summary as CSV (machine-readable)",
    )
    args = parser.parse_args(argv)

    dataset = load_dataset(args.dataset)
    if not dataset:
        print(f"error: no rubrics found in dataset {args.dataset}", file=sys.stderr)
        return 1

    records_a = []
    for p in expand_paths([args.dir_a]):
        records_a.extend(load_records(p))
    records_b = []
    for p in expand_paths([args.dir_b]):
        records_b.extend(load_records(p))

    if not records_a:
        print(f"error: no records found in {args.dir_a}", file=sys.stderr)
        return 1
    if not records_b:
        print(f"error: no records found in {args.dir_b}", file=sys.stderr)
        return 1

    scored_a = score_records(records_a, dataset)
    scored_b = score_records(records_b, dataset)

    keys_a = set(scored_a)
    keys_b = set(scored_b)
    common = sorted(keys_a & keys_b)
    only_a = sorted(keys_a - keys_b)
    only_b = sorted(keys_b - keys_a)

    if not common:
        print("error: no common (case_id, mode) pairs between the two directories",
              file=sys.stderr)
        return 1

    # Build lookup: (case_id, mode) -> latest run record text for each side.
    def latest_texts(records, scored):
        text_by_key: dict[tuple[str, str], str] = {}
        for rec in records:
            key = (rec.get("case_id"), rec.get("mode"))
            if key in scored:
                text_by_key[key] = answer_text(rec)
        return text_by_key

    texts_a = latest_texts(records_a, scored_a)
    texts_b = latest_texts(records_b, scored_b)

    # Quality summary rows.
    csv_rows = []
    quality_changed_count = 0

    print(f"Answer diff: {args.label_a} vs {args.label_b}")
    print(f"Rubric dataset: {args.dataset}")
    print(f"Common cases: {len(common)} | only in A: {len(only_a)} | only in B: {len(only_b)}")
    print()

    if only_a:
        print(f"Only in {args.label_a}:")
        for case_id, mode in only_a[:10]:
            print(f"  {case_id} / {mode}")
        if len(only_a) > 10:
            print(f"  ... and {len(only_a) - 10} more")
        print()
    if only_b:
        print(f"Only in {args.label_b}:")
        for case_id, mode in only_b[:10]:
            print(f"  {case_id} / {mode}")
        if len(only_b) > 10:
            print(f"  ... and {len(only_b) - 10} more")
        print()

    for case_id, mode in common:
        runs_a = scored_a[(case_id, mode)]
        runs_b = scored_b[(case_id, mode)]
        q_a_list = [r["quality_pct"] for r in runs_a if r["quality_pct"] is not None]
        q_b_list = [r["quality_pct"] for r in runs_b if r["quality_pct"] is not None]
        q_a = round(sum(q_a_list) / len(q_a_list), 1) if q_a_list else None
        q_b = round(sum(q_b_list) / len(q_b_list), 1) if q_b_list else None

        delta = None
        if q_a is not None and q_b is not None and q_a != 0:
            delta = round((q_b - q_a) / q_a * 100, 1)

        quality_changed = (
            q_a is not None and q_b is not None and q_a != q_b
        ) or (q_a is None) != (q_b is None)

        if args.quality_changed_only and not quality_changed:
            continue

        if quality_changed:
            quality_changed_count += 1

        csv_rows.append({
            "case_id": case_id, "mode": mode,
            f"{args.label_a}_quality": fmt_quality(q_a),
            f"{args.label_b}_quality": fmt_quality(q_b),
            "delta_pct": f"{delta}%" if delta is not None else "—",
            "quality_changed": quality_changed,
        })

        delta_str = f"{delta}%" if delta is not None else "—"
        marker = " ★" if quality_changed else ""
        print(f"### {case_id} / {mode}  [{args.label_a}={fmt_quality(q_a)} "
              f"{args.label_b}={fmt_quality(q_b)} Δ={delta_str}]{marker}")
        print()

        # Answer previews.
        t_a = texts_a.get((case_id, mode), "")
        t_b = texts_b.get((case_id, mode), "")

        preview_a = t_a[: args.answer_preview]
        preview_b = t_b[: args.answer_preview]
        if len(t_a) > args.answer_preview:
            preview_a += "..."
        if len(t_b) > args.answer_preview:
            preview_b += "..."

        print(f"**{args.label_a} answer:**")
        print(f"> {preview_a.replace(chr(10), chr(10) + '> ')}")
        print()
        print(f"**{args.label_b} answer:**")
        print(f"> {preview_b.replace(chr(10), chr(10) + '> ')}")
        print()

        # Unified diff.
        d = diff_lines(t_a, t_b)
        if d:
            shown = d[: args.max_diff_lines]
            truncated = len(d) > args.max_diff_lines
            print("**Answer diff:**")
            print("```diff")
            for line in shown:
                print(line)
            if truncated:
                print(f"... ({len(d) - args.max_diff_lines} more diff lines)")
            print("```")
        else:
            print("_Answers are identical._")
        print()
        print("---")
        print()

    if args.csv:
        print()
        print("Summary CSV:")
        header = ["case_id", "mode",
                  f"{args.label_a}_quality", f"{args.label_b}_quality",
                  "delta_pct", "quality_changed"]
        print(",".join(header))
        for row in csv_rows:
            print(f"{row['case_id']},{row['mode']},"
                  f"{row[f'{args.label_a}_quality']},{row[f'{args.label_b}_quality']},"
                  f"{row['delta_pct']},{row['quality_changed']}")

    print()
    print(f"Cases with quality changes: {quality_changed_count} of {len(common)}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
