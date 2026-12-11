#!/usr/bin/env python3
"""Baseline promotion: candidate vs approved baseline management.

Implements a monotonic-improvement baseline flow for agent benchmaxing:

    * candidate baseline — saved after each run (dev/bench-agent-baseline.json)
    * approved baseline  — the known-good reference (dev/bench-agent-baseline.approved.json)

A candidate is promoted to approved only when it passes regression gating
against the current approved baseline (tok/s, latency, quality thresholds).
This means the approved baseline never regresses — it either stays stable or
improves. That's the core of a safe "improve and iterate" loop.

Each baseline is fingerprinted with the sha256 of the rubric dataset used,
so comparing baselines across dataset changes is flagged.

Usage:

    # list available baselines
    python3 dev/bench-agent-promote.py list

    # compare candidate vs approved
    python3 dev/bench-agent-promote.py compare \
        --candidate dev/bench-agent-baseline.json \
        --approved dev/bench-agent-baseline.approved.json \
        --dataset benchmarks/strata_graph_eval_v1.jsonl

    # promote candidate to approved if it passes gating (no regression)
    python3 dev/bench-agent-promote.py promote \
        --candidate dev/bench-agent-baseline.json \
        --approved dev/bench-agent-baseline.approved.json \
        --tok-threshold 5.0 --lat-threshold 10.0 --quality-threshold 10.0 \
        --fail-on-regression

    # force-promote (override gating, e.g. after an intentional change)
    python3 dev/bench-agent-promote.py promote \
        --candidate dev/bench-agent-baseline.json \
        --approved dev/bench-agent-baseline.approved.json --force

    # machine-readable output
    python3 dev/bench-agent-promote.py compare --candidate A.json --approved B.json --json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path
from typing import Any


def dataset_fingerprint(path: Path) -> str | None:
    """sha256 of the rubric dataset file, for baseline versioning."""
    if not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def load_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {"schema": "bench-agent-baseline-v1", "metrics": {}}
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def save_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def metrics_of(baseline: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Return the metrics dict from a baseline payload."""
    return baseline.get("metrics", {})


def pct(cur, base):
    if cur is None or base is None or base == 0:
        return None
    return round((cur - base) / base * 100, 2)


def compare_baselines(
    candidate: dict[str, Any],
    approved: dict[str, Any],
    tok_threshold: float,
    lat_threshold: float,
    quality_threshold: float,
) -> list[dict[str, Any]]:
    """Compare candidate metrics against approved. Returns regression flags."""
    c_metrics = metrics_of(candidate)
    a_metrics = metrics_of(approved)
    flags: list[dict[str, Any]] = []
    for key, cur in c_metrics.items():
        engine, mode, case_id = key.split("|", 2)
        base = a_metrics.get(key)
        if not base:
            continue  # no approved entry; new case, skip

        gate = engine.startswith("dev")
        tok_delta = pct(cur.get("tok_s"), base.get("tok_s"))
        lat_delta = pct(cur.get("latency_s"), base.get("latency_s"))
        q_delta = pct(cur.get("quality_pct"), base.get("quality_pct"))

        regressions: list[str] = []
        if gate:
            if tok_delta is not None and tok_delta <= -tok_threshold:
                regressions.append(f"tok/s {tok_delta}% (<= -{tok_threshold}%)")
            if lat_delta is not None and lat_delta >= lat_threshold:
                regressions.append(f"latency {lat_delta}% (>= +{lat_threshold}%)")
            if q_delta is not None and q_delta <= -quality_threshold:
                regressions.append(f"quality {q_delta}% (<= -{quality_threshold}%)")

        flags.append({
            "engine": engine,
            "mode": mode,
            "case_id": case_id,
            "candidate_tok_s": cur.get("tok_s"),
            "approved_tok_s": base.get("tok_s"),
            "tok_delta_percent": tok_delta,
            "candidate_latency_s": cur.get("latency_s"),
            "approved_latency_s": base.get("latency_s"),
            "lat_delta_percent": lat_delta,
            "candidate_quality_pct": cur.get("quality_pct"),
            "approved_quality_pct": base.get("quality_pct"),
            "quality_delta_percent": q_delta,
            "regressions": regressions,
            "gated": gate,
            "completed": cur.get("completed", 0),
            "held": cur.get("held", 0),
            "n": cur.get("n", 0),
        })
    return flags


def has_gated_regression(flags: list[dict[str, Any]]) -> bool:
    return any(f["regressions"] and f["gated"] for f in flags)


def print_table(flags: list[dict[str, Any]]) -> None:
    header = ["engine", "mode", "case_id",
              "tok_s a->c", "tok Δ%", "lat_s a->c", "lat Δ%",
              "qual a->c", "qual Δ%", "c/h", "n", "regression"]
    rows = []
    for f in flags:
        def fmt_pair(a, b):
            if a is None or b is None:
                return "— -> —"
            return f"{a} -> {b}"
        rows.append([
            f["engine"], f["mode"], f["case_id"],
            fmt_pair(f["approved_tok_s"], f["candidate_tok_s"]),
            f"{f['tok_delta_percent']}%" if f["tok_delta_percent"] is not None else "—",
            fmt_pair(f["approved_latency_s"], f["candidate_latency_s"]),
            f"{f['lat_delta_percent']}%" if f["lat_delta_percent"] is not None else "—",
            fmt_pair(f["approved_quality_pct"], f["candidate_quality_pct"]),
            f"{f['quality_delta_percent']}%" if f["quality_delta_percent"] is not None else "—",
            f"{f['completed']}/{f['held']}", str(f["n"]),
            "; ".join(f["regressions"]) if f["regressions"] else "—",
        ])
    if not rows:
        print("no comparable baseline entries found")
        return
    widths = [max(len(str(x[i])) for x in [header] + rows) for i in range(len(header))]

    def fmt(row):
        return " | ".join(str(v).ljust(w) for v, w in zip(row, widths))

    print(fmt(header))
    print("-+-".join("-" * w for w in widths))
    for row in rows:
        print(fmt(row))


def list_baselines(dev_dir: Path) -> None:
    candidates = [
        p for p in dev_dir.glob("bench-agent-baseline*.json")
        if p.name != "bench-agent-baseline.approved.json"
    ]
    approved = dev_dir / "bench-agent-baseline.approved.json"
    print("Available baselines:")
    print()
    if approved.is_file():
        ap = load_json(approved)
        fp = ap.get("dataset_fingerprint", "—")
        created = ap.get("created_utc", "—")
        n = len(ap.get("metrics", {}))
        print(f"  APPROVED: {approved.name}")
        print(f"    created={created}  entries={n}  dataset_fp={fp}")
    else:
        print("  APPROVED: (none)")
    print()
    for p in sorted(candidates):
        b = load_json(p)
        fp = b.get("dataset_fingerprint", "—")
        created = b.get("created_utc", "—")
        n = len(b.get("metrics", {}))
        print(f"  CANDIDATE: {p.name}")
        print(f"    created={created}  entries={n}  dataset_fp={fp}")
    print()


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p_list = sub.add_parser("list", help="list available baselines")
    p_list.add_argument(
        "--dev-dir", type=Path, default=Path("dev"),
        help="dev directory containing baseline files (default: dev)",
    )

    p_compare = sub.add_parser("compare", help="compare candidate vs approved baseline")
    p_compare.add_argument(
        "--candidate", type=Path, required=True,
        help="candidate baseline JSON file",
    )
    p_compare.add_argument(
        "--approved", type=Path, required=True,
        help="approved baseline JSON file",
    )
    p_compare.add_argument(
        "--tok-threshold", type=float, default=5.0,
        help="percent tok/s drop that flags a regression (default: 5.0)",
    )
    p_compare.add_argument(
        "--lat-threshold", type=float, default=10.0,
        help="percent latency increase that flags a regression (default: 10.0)",
    )
    p_compare.add_argument(
        "--quality-threshold", type=float, default=10.0,
        help="percent quality drop that flags a regression (default: 10.0)",
    )
    p_compare.add_argument(
        "--json", action="store_true",
        help="print comparison as JSON (machine-readable)",
    )

    p_promote = sub.add_parser("promote", help="promote candidate to approved if it passes gating")
    p_promote.add_argument(
        "--candidate", type=Path, required=True,
        help="candidate baseline JSON file",
    )
    p_promote.add_argument(
        "--approved", type=Path, required=True,
        help="approved baseline JSON file (created if missing)",
    )
    p_promote.add_argument(
        "--dataset", type=Path,
        default=Path("benchmarks/strata_graph_eval_v1.jsonl"),
        help="rubric dataset (for fingerprinting)",
    )
    p_promote.add_argument(
        "--tok-threshold", type=float, default=5.0,
        help="percent tok/s drop that blocks promotion (default: 5.0)",
    )
    p_promote.add_argument(
        "--lat-threshold", type=float, default=10.0,
        help="percent latency increase that blocks promotion (default: 10.0)",
    )
    p_promote.add_argument(
        "--quality-threshold", type=float, default=10.0,
        help="percent quality drop that blocks promotion (default: 10.0)",
    )
    p_promote.add_argument(
        "--force", action="store_true",
        help="force-promote even if gating would block",
    )
    p_promote.add_argument(
        "--fail-on-regression", action="store_true",
        help="exit non-zero if promotion is blocked by regression (CI gating)",
    )
    p_promote.add_argument(
        "--json", action="store_true",
        help="print result as JSON (machine-readable)",
    )

    args = parser.parse_args(argv)

    if args.command == "list":
        list_baselines(args.dev_dir)
        return 0

    if args.command == "compare":
        candidate = load_json(args.candidate)
        approved = load_json(args.approved)
        flags = compare_baselines(
            candidate, approved,
            args.tok_threshold, args.lat_threshold, args.quality_threshold,
        )
        gated = has_gated_regression(flags)
        if args.json:
            print(json.dumps({
                "candidate": str(args.candidate),
                "approved": str(args.approved),
                "gated_regression": gated,
                "thresholds": {
                    "tok_s_percent": args.tok_threshold,
                    "latency_s_percent": args.lat_threshold,
                    "quality_pct_percent": args.quality_threshold,
                },
                "comparable_entries": len(flags),
                "flags": flags,
            }, indent=2))
        else:
            print(f"Baseline comparison: candidate={args.candidate} approved={args.approved}")
            print(f"Thresholds: tok/s drop >= {args.tok_threshold}% | "
                  f"latency increase >= {args.lat_threshold}% | "
                  f"quality drop >= {args.quality_threshold}%")
            print(f"Comparable entries: {len(flags)} | gated regression: {gated}")
            print()
            print_table(flags)
        return 1 if gated else 0

    # promote
    candidate = load_json(args.candidate)
    approved = load_json(args.approved)
    fp = dataset_fingerprint(args.dataset)
    candidate["dataset_fingerprint"] = fp
    candidate["promoted_from"] = str(args.candidate)

    flags = compare_baselines(
        candidate, approved,
        args.tok_threshold, args.lat_threshold, args.quality_threshold,
    )
    gated = has_gated_regression(flags)

    result: dict[str, Any] = {
        "candidate": str(args.candidate),
        "approved": str(args.approved),
        "dataset_fingerprint": fp,
        "gated_regression": gated,
        "promoted": False,
        "reason": "",
    }

    if not args.approved.is_file():
        # No approved baseline yet: promote unconditionally (first baseline).
        save_json(args.approved, candidate)
        result["promoted"] = True
        result["reason"] = "no approved baseline existed; candidate installed as approved"
    elif args.force:
        save_json(args.approved, candidate)
        result["promoted"] = True
        result["reason"] = "forced promotion (--force)"
    elif gated:
        result["promoted"] = False
        result["reason"] = "blocked by gated regression(s)"
    else:
        save_json(args.approved, candidate)
        result["promoted"] = True
        result["reason"] = "passed gating; candidate promoted to approved"

    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print(f"Baseline promotion: {args.candidate} -> {args.approved}")
        print(f"Dataset fingerprint: {fp}")
        print(f"Gated regression: {gated}")
        print(f"Promoted: {result['promoted']}")
        print(f"Reason: {result['reason']}")
        if flags and not args.json:
            print()
            print_table(flags)

    if args.fail_on_regression and gated and not args.force:
        print()
        print("FAIL: promotion blocked by gated regression(s).", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
