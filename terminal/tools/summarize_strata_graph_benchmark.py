#!/usr/bin/env python3
"""Summarize Strata graph benchmark JSONL without judging answer quality."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import statistics
import sys

import strata_graph_verifier as verifier


def load_results(path: Path) -> list[dict]:
    rows = []
    for line_no, line in enumerate(path.read_text().splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except ValueError as exc:
            raise ValueError(f"invalid JSONL at line {line_no}") from exc
        if not isinstance(row, dict) or row.get("mode") not in ("no_context", "fixed_context", "adaptive"):
            raise ValueError(f"invalid benchmark record at line {line_no}")
        if not isinstance(row.get("result"), dict):
            raise ValueError(f"missing result at line {line_no}")
        rows.append(row)
    return rows


def _stats(values: list[float | int]) -> dict | None:
    if not values:
        return None
    return {
        "n": len(values),
        "mean": round(statistics.mean(values), 2),
        "median": round(statistics.median(values), 2),
        "min": min(values),
        "max": max(values),
    }


def summarize(rows: list[dict], *, include_by_case: bool = True) -> dict:
    grouped = {}
    case_modes = {}
    for row in rows:
        mode = row["mode"]
        result = row["result"]
        group = grouped.setdefault(mode, {
            "runs": 0, "completed_runs": 0, "held_runs": 0, "cases": set(), "prompt_tokens": [], "completion_tokens": [],
            "total_tokens": [], "model_latency_ms": [], "retrieval_latency_ms": [],
            "pages": [], "nodes": [], "trace_anchors": [], "tool_rounds": [],
            "literal_status_counts": {}, "literal_resolution_rows": 0,
            "verification_flag_counts": {}, "flagged_runs": 0, "unaccepted_runs": 0,
        })
        group["runs"] += 1
        status = row.get("status", "completed")
        if status == "held":
            group["held_runs"] += 1
        else:
            group["completed_runs"] += 1
        case_id = row.get("case_id")
        if isinstance(case_id, str):
            group["cases"].add(case_id)
            case_modes.setdefault(case_id, set()).add(mode)
        if status == "held":
            continue
        verification = result.get("verification")
        if not isinstance(verification, dict):
            verification = verifier.audit_answer(
                result.get("answer"), row.get("literals") or [], result.get("tool_events") or []
            )
        flags = verification.get("flags") or []
        if flags:
            group["flagged_runs"] += 1
        if result.get("answer_accepted") is False or verification.get("status") == "flagged":
            group["unaccepted_runs"] += 1
        for flag in flags:
            if isinstance(flag, dict) and isinstance(flag.get("code"), str):
                counts = group["verification_flag_counts"]
                counts[flag["code"]] = counts.get(flag["code"], 0) + 1
        usage = result.get("usage") or {}
        for key, target in (
            ("prompt_tokens", "prompt_tokens"),
            ("completion_tokens", "completion_tokens"),
            ("total_tokens", "total_tokens"),
        ):
            value = usage.get(key)
            if type(value) is int and value >= 0:
                group[target].append(value)
        rounds = result.get("model_rounds") or []
        if all(isinstance(item, dict) and isinstance(item.get("latency_ms"), (int, float)) for item in rounds):
            group["model_latency_ms"].append(round(sum(item["latency_ms"] for item in rounds), 2))
        events = result.get("tool_events") or []
        retrieval_events = [item for item in events if item.get("tool") == "repository_context"]
        if retrieval_events:
            latencies = [item.get("latency_ms") for item in retrieval_events if isinstance(item.get("latency_ms"), (int, float))]
            if latencies:
                group["retrieval_latency_ms"].append(round(sum(latencies), 2))
            for event in retrieval_events:
                for key, target in (("pages", "pages"), ("nodes", "nodes"), ("trace_anchors", "trace_anchors")):
                    value = event.get(key)
                    if isinstance(value, (int, float)):
                        group[target].append(value)
                for literal_row in event.get("literal_resolution") or []:
                    if not isinstance(literal_row, dict):
                        continue
                    status = literal_row.get("status")
                    if isinstance(status, str):
                        counts = group["literal_status_counts"]
                        counts[status] = counts.get(status, 0) + 1
                        group["literal_resolution_rows"] += 1
        tool_rounds = result.get("tool_rounds")
        if isinstance(tool_rounds, int):
            group["tool_rounds"].append(tool_rounds)

    output = {"runs": len(rows), "modes": {}, "case_coverage": {}}
    for mode, group in grouped.items():
        output["modes"][mode] = {
            "runs": group["runs"],
            "completed_runs": group["completed_runs"],
            "held_runs": group["held_runs"],
            "cases": sorted(group["cases"]),
            "prompt_tokens": _stats(group["prompt_tokens"]),
            "completion_tokens": _stats(group["completion_tokens"]),
            "total_tokens": _stats(group["total_tokens"]),
            "model_latency_ms": _stats(group["model_latency_ms"]),
            "retrieval_latency_ms": _stats(group["retrieval_latency_ms"]),
            "retrieval_pages": _stats(group["pages"]),
            "retrieval_nodes": _stats(group["nodes"]),
            "trace_anchors": _stats(group["trace_anchors"]),
            "tool_rounds": _stats(group["tool_rounds"]),
            "literal_resolution_rows": group["literal_resolution_rows"],
            "literal_status_counts": dict(sorted(group["literal_status_counts"].items())),
            "flagged_runs": group["flagged_runs"],
            "unaccepted_runs": group["unaccepted_runs"],
            "verification_flag_counts": dict(sorted(group["verification_flag_counts"].items())),
        }
    for case_id, modes in sorted(case_modes.items()):
        output["case_coverage"][case_id] = sorted(modes)
    if include_by_case:
        output["by_case"] = {}
        for case_id in sorted(case_modes):
            case_rows = [row for row in rows if row.get("case_id") == case_id]
            case_summary = summarize(case_rows, include_by_case=False)
            output["by_case"][case_id] = case_summary["modes"]
    output["quality_note"] = (
        "This report summarizes measured cost and retrieval volume only. "
        "It does not score correctness, evidence precision or answer quality."
    )
    return output


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    args = parser.parse_args(argv)
    try:
        rows = load_results(args.results)
        print(json.dumps(summarize(rows), indent=2, sort_keys=True))
    except (OSError, ValueError) as exc:
        parser.exit(1, f"summary unavailable: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
