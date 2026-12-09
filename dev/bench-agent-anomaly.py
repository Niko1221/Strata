#!/usr/bin/env python3
"""Trend anomaly detection for agent benchmaxing.

Reads the trend JSONL file (dev/bench-agent-trend.jsonl) and, for each
(engine, mode) pair, flags the latest run as an anomaly if its tok/s or
latency deviates from the recent historical mean by more than a configurable
number of standard deviations (z-score).

This complements baseline comparison:

  * Baseline regression gating: "is this run worse than the known-good reference?"
  * Trend anomaly detection:  "is this run an outlier vs recent history?"

Anomaly detection catches gradual drift that a static baseline might miss
(e.g. tok/s slowly degrading over weeks as the baseline stays fixed).

Usage:

    # flag latest run per (engine, mode) if |z-score| > 2.0
    python3 dev/bench-agent-anomaly.py --trend-file dev/bench-agent-trend.jsonl --z-threshold 2.0

    # require at least 5 historical points before flagging
    python3 dev/bench-agent-anomaly.py \
        --trend-file dev/bench-agent-trend.jsonl --min-history 5 --z-threshold 2.5

    # machine-readable JSON output
    python3 dev/bench-agent-anomaly.py \
        --trend-file dev/bench-agent-trend.jsonl --json

    # fail CI on any anomaly
    python3 dev/bench-agent-anomaly.py \
        --trend-file dev/bench-agent-trend.jsonl --fail-on-anomaly
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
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


def mean_std(values: list[float]) -> tuple[float | None, float | None]:
    n = len(values)
    if n == 0:
        return None, None
    m = sum(values) / n
    if n < 2:
        return m, None
    var = sum((x - m) ** 2 for x in values) / (n - 1)
    return m, math.sqrt(var)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--trend-file", type=Path, default=Path("dev/bench-agent-trend.jsonl"),
        help="trend JSONL file (default: dev/bench-agent-trend.jsonl)",
    )
    parser.add_argument(
        "--z-threshold", type=float, default=2.0,
        help="z-score threshold for anomaly flagging (default: 2.0)",
    )
    parser.add_argument(
        "--min-history", type=int, default=3,
        help="minimum historical points before flagging an anomaly (default: 3)",
    )
    parser.add_argument(
        "--metric", choices=("tok_s", "latency_s", "both"), default="both",
        help="metric to check for anomalies (default: both)",
    )
    parser.add_argument(
        "--json", action="store_true",
        help="print as JSON (machine-readable)",
    )
    parser.add_argument(
        "--fail-on-anomaly", action="store_true",
        help="exit non-zero if any anomaly is detected (for CI gating)",
    )
    args = parser.parse_args(argv)

    trend_file = args.trend_file
    if not trend_file.is_file():
        print(f"no trend file: {trend_file}", file=sys.stderr)
        return 0

    records = load_records(trend_file)
    if not records:
        print("no trend records found", file=sys.stderr)
        return 0

    # Sort by timestamp ascending.
    records.sort(key=lambda r: r.get("timestamp_utc", ""))

    # Group by (engine, mode).
    by_em: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        key = (r.get("engine", ""), r.get("mode", ""))
        by_em[key].append(r)

    anomalies: list[dict[str, Any]] = []

    for key in sorted(by_em):
        entries = by_em[key]
        engine, mode = key
        if len(entries) < args.min_history + 1:
            # Not enough history: latest point can't be compared.
            continue

        # Split: all but last = history, last = candidate.
        history = entries[:-1]
        latest = entries[-1]

        metrics_to_check = []
        if args.metric in ("tok_s", "both"):
            metrics_to_check.append("tok_s")
        if args.metric in ("latency_s", "both"):
            metrics_to_check.append("latency_s")

        for metric in metrics_to_check:
            hist_values = [e.get(metric) for e in history if e.get(metric) is not None]
            if len(hist_values) < args.min_history:
                continue
            hist_mean, hist_std = mean_std(hist_values)
            if hist_mean is None or hist_std is None or hist_std == 0:
                continue
            latest_val = latest.get(metric)
            if latest_val is None:
                continue
            z_score = (latest_val - hist_mean) / hist_std
            abs_z = abs(z_score)
            if abs_z > args.z_threshold:
                direction = "increase" if z_score > 0 else "decrease"
                anomalies.append({
                    "engine": engine,
                    "mode": mode,
                    "metric": metric,
                    "latest": round(latest_val, 4),
                    "history_mean": round(hist_mean, 4),
                    "history_std": round(hist_std, 4),
                    "z_score": round(z_score, 4),
                    "direction": direction,
                    "latest_timestamp": latest.get("timestamp_utc", ""),
                    "history_count": len(hist_values),
                })

    if args.json:
        print(json.dumps({
            "trend_file": str(trend_file),
            "z_threshold": args.z_threshold,
            "min_history": args.min_history,
            "total_anomalies": len(anomalies),
            "anomalies": anomalies,
        }, indent=2))
    else:
        print(f"Trend anomaly detection (z-score > {args.z_threshold})")
        print(f"Trend file: {trend_file}")
        print(f"Total anomalies: {len(anomalies)}")
        print()
        if anomalies:
            header = ["engine", "mode", "metric", "latest", "mean", "z_score", "direction", "ts"]
            rows = []
            for a in anomalies:
                rows.append([
                    a["engine"], a["mode"], a["metric"],
                    f"{a['latest']}", f"{a['history_mean']}",
                    f"{a['z_score']}", a["direction"], a["latest_timestamp"],
                ])
            widths = [max(len(str(x[i])) for x in [header] + rows) for i in range(len(header))]

            def fmt(row):
                return " | ".join(str(v).ljust(w) for v, w in zip(row, widths))

            print(fmt(header))
            print("-+-".join("-" * w for w in widths))
            for row in rows:
                print(fmt(row))
            print()
            print("Legend: z_score = (latest − history_mean) / history_std;")
            print("  direction = increase/decrease vs history.")
        else:
            print("No anomalies detected.")

    if args.fail_on_anomaly and anomalies:
        print()
        print(f"FAIL: {len(anomalies)} anomaly(ies) detected in trend data.", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
