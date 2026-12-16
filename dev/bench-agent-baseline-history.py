#!/usr/bin/env python3
"""Baseline versioning history for agent benchmaxing.

Tracks the evolution of approved baselines over time, so you can see how
performance changed across iterations — not just the current snapshot.

Each promotion event is recorded with:
  * timestamp_utc
  * dataset_fingerprint (sha256 of rubric dataset)
  * candidate metrics vs previous approved metrics (delta per case/mode/engine)
  * whether the promotion was gated or forced
  * regression count at promotion time

Usage:

    # record a promotion event from candidate vs approved baselines
    python3 dev/bench-agent-baseline-history.py record \
        --candidate dev/bench-agent-baseline.json \
        --approved dev/bench-agent-baseline.approved.json \
        --history-file dev/bench-agent-baseline-history.json

    # list the promotion history
    python3 dev/bench-agent-baseline-history.py list \
        --history-file dev/bench-agent-baseline-history.json

    # show deltas between consecutive approved baselines
    python3 dev/bench-agent-baseline-history.py delta \
        --history-file dev/bench-agent-baseline-history.json

    # machine-readable JSON output
    python3 dev/bench-agent-baseline-history.py list --json

    # fail CI if history shows a regression trend (multiple consecutive regressions)
    python3 dev/bench-agent-baseline-history.py check \
        --history-file dev/bench-agent-baseline-history.json \
        --regression-trend-threshold 2
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def load_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {"schema": "bench-agent-baseline-v1", "metrics": {}}
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def metrics_of(baseline: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Return the metrics dict from a baseline payload."""
    return baseline.get("metrics", {})


def pct(cur, base):
    if cur is None or base is None or base == 0:
        return None
    return round((cur - base) / base * 100, 2)


def compare_candidate_vs_approved(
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


def record_promotion(
    candidate: dict[str, Any],
    approved: dict[str, Any],
    history_file: Path,
    tok_threshold: float = 5.0,
    lat_threshold: float = 10.0,
    quality_threshold: float = 10.0,
) -> None:
    """Record a promotion event in the baseline history file."""
    flags = compare_candidate_vs_approved(
        candidate, approved, tok_threshold, lat_threshold, quality_threshold,
    )
    gated = has_gated_regression(flags)
    regression_count = sum(1 for f in flags if f["regressions"])

    event: dict[str, Any] = {
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "candidate": str(candidate),
        "approved": str(approved),
        "dataset_fingerprint": candidate.get("dataset_fingerprint", ""),
        "gated_regression": gated,
        "regression_count": regression_count,
        "flags": flags,
    }

    # Append to history file (JSONL format).
    with history_file.open("a", encoding="utf-8") as f:
        f.write(json.dumps(event) + "\n")


def load_history(history_file: Path) -> list[dict[str, Any]]:
    """Load promotion events from the history JSONL file."""
    if not history_file.is_file():
        return []
    events = []
    with history_file.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                events.append(json.loads(line))
            except ValueError:
                continue
    return events


def list_history(history_file: Path) -> None:
    """Print the promotion history."""
    events = load_history(history_file)
    if not events:
        print("no promotion history found")
        return

    print(f"Baseline promotion history ({len(events)} events):")
    print()
    for i, e in enumerate(events):
        ts = e.get("timestamp_utc", "")
        gated = e.get("gated_regression", False)
        reg_count = e.get("regression_count", 0)
        fp = e.get("dataset_fingerprint", "")
        print(f"  Event {i+1}: {ts}")
        print(f"    dataset_fp={fp} | gated={gated} | regressions={reg_count}")
        flags = e.get("flags", [])
        if flags:
            print(f"    comparable entries: {len(flags)}")
            for f in flags[:5]:  # show first 5
                reg = "; ".join(f.get("regressions", [])) or "—"
                print(f"      {f.get('engine', '')} / {f.get('mode', '')} / {f.get('case_id', '')}: {reg}")
            if len(flags) > 5:
                print(f"      ... and {len(flags) - 5} more")
        print()


def delta_history(history_file: Path) -> None:
    """Show deltas between consecutive approved baselines in the history."""
    events = load_history(history_file)
    if len(events) < 2:
        print("need at least 2 promotion events for delta comparison")
        return

    print(f"Baseline delta history (consecutive promotions):")
    print()
    header = ["event", "engine", "mode", "case_id", "prev_tok_s", "latest_tok_s", "delta%", "status"]
    rows = []
    for i in range(len(events) - 1):
        prev = events[i]
        latest = events[i + 1]
        prev_flags = prev.get("flags", [])
        latest_flags = latest.get("flags", [])

        # Build lookup: (engine, mode, case_id) -> metrics from each event.
        def metrics_by_key(flags):
            out = {}
            for f in flags:
                key = (f.get("engine", ""), f.get("mode", ""), f.get("case_id", ""))
                out[key] = {
                    "tok_s": f.get("candidate_tok_s"),
                    "latency_s": f.get("candidate_latency_s"),
                    "quality_pct": f.get("candidate_quality_pct"),
                }
            return out

        prev_metrics = metrics_by_key(prev_flags)
        latest_metrics = metrics_by_key(latest_flags)
        common = sorted(set(prev_metrics) & set(latest_metrics))

        for key in common:
            engine, mode, case_id = key
            prev_tok = prev_metrics[key]["tok_s"]
            latest_tok = latest_metrics[key]["tok_s"]
            delta = pct(latest_tok, prev_tok)
            status = "stable"
            if engine.startswith("dev"):
                if delta is not None and delta <= -5.0:
                    status = f"REGRESSION (≤-5%)"
                elif delta is not None and delta >= 5.0:
                    status = f"IMPROVEMENT (≥+5%)"
            rows.append([
                f"Event {i+1}→{i+2}", engine, mode, case_id,
                str(prev_tok) if prev_tok is not None else "—",
                str(latest_tok) if latest_tok is not None else "—",
                f"{delta}%" if delta is not None else "—",
                status,
            ])

    if not rows:
        print("no comparable entries between consecutive events")
        return

    widths = [max(len(str(x[i])) for x in [header] + rows) for i in range(len(header))]
    def fmt(row):
        return " | ".join(str(v).ljust(w) for v, w in zip(row, widths))
    print(fmt(header))
    print("-+-".join("-" * w for w in widths))
    for row in rows:
        print(fmt(row))
    print()
    print("Legend: delta% = (latest − previous) / previous × 100 on tok/s;")
    print("  REGRESSION = dev tok/s dropped ≥5% vs previous promotion;")
    print("  IMPROVEMENT = dev tok/s improved ≥5% vs previous promotion.")


def check_regression_trend(
    history_file: Path,
    regression_threshold: int = 2,
) -> bool:
    """Check if the history shows a regression trend (multiple consecutive regressions).

    Returns True if there are `regression_threshold` or more consecutive gated
    regressions in the history.
    """
    events = load_history(history_file)
    if not events:
        return False

    # Count consecutive gated regressions.
    consecutive = 0
    max_consecutive = 0
    for e in events:
        if e.get("gated_regression", False):
            consecutive += 1
            max_consecutive = max(max_consecutive, consecutive)
        else:
            consecutive = 0

    if max_consecutive >= regression_threshold:
        print(f"FAIL: {max_consecutive} consecutive gated regression(s) in baseline history.",
              file=sys.stderr)
        return True
    return False


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p_record = sub.add_parser("record", help="record a promotion event")
    p_record.add_argument("--candidate", type=Path, required=True,
                          help="candidate baseline JSON file")
    p_record.add_argument("--approved", type=Path, required=True,
                          help="approved baseline JSON file")
    p_record.add_argument("--history-file", type=Path,
                          default=Path("dev/bench-agent-baseline-history.json"),
                          help="history JSONL file (default: dev/bench-agent-baseline-history.json)")
    p_record.add_argument("--tok-threshold", type=float, default=5.0,
                          help="percent tok/s drop that flags a regression")
    p_record.add_argument("--lat-threshold", type=float, default=10.0,
                          help="percent latency increase that flags a regression")
    p_record.add_argument("--quality-threshold", type=float, default=10.0,
                          help="percent quality drop that flags a regression")

    p_list = sub.add_parser("list", help="list promotion history")
    p_list.add_argument("--history-file", type=Path,
                         default=Path("dev/bench-agent-baseline-history.json"),
                         help="history JSONL file")
    p_list.add_argument("--json", action="store_true",
                         help="print as JSON (machine-readable)")

    p_delta = sub.add_parser("delta", help="show deltas between consecutive promotions")
    p_delta.add_argument("--history-file", type=Path,
                         default=Path("dev/bench-agent-baseline-history.json"),
                         help="history JSONL file")

    p_check = sub.add_parser("check", help="check for regression trend in history")
    p_check.add_argument("--history-file", type=Path,
                         default=Path("dev/bench-agent-baseline-history.json"),
                         help="history JSONL file")
    p_check.add_argument("--regression-trend-threshold", type=int, default=2,
                         help="minimum consecutive gated regressions to flag")

    args = parser.parse_args(argv)

    if args.command == "record":
        candidate = load_json(args.candidate)
        approved = load_json(args.approved)
        record_promotion(
            candidate, approved, args.history_file,
            args.tok_threshold, args.lat_threshold, args.quality_threshold,
        )
        print(f"Promotion event recorded to {args.history_file}")
        return 0

    if args.command == "list":
        events = load_history(args.history_file)
        if args.json:
            print(json.dumps({"events": len(events), "history": events}, indent=2))
        else:
            list_history(args.history_file)
        return 0

    if args.command == "delta":
        delta_history(args.history_file)
        return 0

    if args.command == "check":
        flagged = check_regression_trend(
            args.history_file, args.regression_trend_threshold,
        )
        if flagged:
            return 1
        print("no regression trend detected")
        return 0

    return 0


if __name__ == "__main__":
    raise SystemExit(main())