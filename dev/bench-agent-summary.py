#!/usr/bin/env python3
"""Aggregate agent benchmark results and print a live-vs-dev comparison table.

Reads one or more results_*.jsonl files produced by strata_graph_benchmark.py
(or by dev/bench-agent-all.sh) and prints a markdown comparison table of
aggregate decode tok/s and total model latency across engines and modes, with
% delta of the dev engine (abliterated) vs the live qualified engine.

Usage:

    python3 dev/bench-agent-summary.py \
        dev/agent-bench-live-1234-final/results_*.jsonl \
        dev/agent-bench-dev-0177-19184-final/results_*.jsonl

    # directories are auto-expanded (matches results_*.jsonl and results.jsonl)
    python3 dev/bench-agent-summary.py \
        dev/agent-bench-live-1234/ dev/agent-bench-dev-0177-19184/

    # machine-readable JSON output
    python3 dev/bench-agent-summary.py --format json \
        dev/agent-bench-live-1234/ dev/agent-bench-dev-0177-19184/

    # per-case completed/held comparison across engines
    python3 dev/bench-agent-summary.py --per-case \
        dev/agent-bench-live-1234/ dev/agent-bench-dev-0177-19184/

    # per-case as CSV, sorted by delta magnitude
    python3 dev/bench-agent-summary.py --per-case --csv --sort-delta \
        dev/agent-bench-live-1234/ dev/agent-bench-dev-0177-19184/

    # trend delta between consecutive runs (regression detection)
    python3 dev/bench-agent-summary.py --trend-delta \
        --trend-file dev/bench-agent-trend.jsonl

    # trend delta with custom regression threshold
    python3 dev/bench-agent-summary.py --trend-delta \
        --trend-file dev/bench-agent-trend.jsonl --regression-threshold 3.0

Each results file is JSONL with one record per case/run. Records have:

    {
      "case_id": "...",
      "mode": "no_context|fixed_context|adaptive",
      "status": "completed|held",
      "result": {
        "status": "completed|held",
        "model": "...",
        "answer": "...",
        "model_rounds": [{"latency_ms": ..., "usage": {...}}],
        ...
      }
    }

Aggregate decode tok/s is computed as total completion tokens / total model
seconds across all completed runs of a given (engine, mode). Engine is inferred
from the model field: if the model name contains "abliterated" it is the dev
engine's abliterated Compact; otherwise the live qualified Compact.
"""

from __future__ import annotations

import argparse
import json
import sys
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


def engine_of(model: str | None) -> str:
    if not isinstance(model, str):
        return "unknown"
    if "abliterated" in model.lower():
        return "dev-0.1.77-abliterated"
    if "compact" in model.lower():
        return "live-0.1.75.1"
    return "unknown"


def aggregate(records: list[dict[str, Any]]) -> dict[str, dict[str, dict[str, Any]]]:
    """Return {engine: {mode: {cases, completed, held, tok_s, latency_s}}}."""
    out: dict[str, dict[str, dict[str, Any]]] = {}
    for rec in records:
        mode = rec.get("mode")
        result = rec.get("result") or {}
        status = result.get("status") or rec.get("status")
        model = result.get("model")
        engine = engine_of(model)
        if engine == "unknown":
            continue
        mode_bucket = out.setdefault(engine, {}).setdefault(
            mode, {"cases": 0, "completed": 0, "held": 0,
                   "completion_tokens": 0, "model_ms": 0.0}
        )
        mode_bucket["cases"] += 1
        if status == "completed":
            mode_bucket["completed"] += 1
            usage = result.get("usage") or {}
            ct = usage.get("completion_tokens", 0) or 0
            mode_bucket["completion_tokens"] += int(ct)
            for rnd in result.get("model_rounds") or []:
                mode_bucket["model_ms"] += float(rnd.get("latency_ms", 0) or 0)
        else:
            mode_bucket["held"] += 1
    # Derive rates.
    for engine, modes in out.items():
        for mode, bucket in modes.items():
            if bucket["completed"] > 0 and bucket["model_ms"] > 0:
                bucket["tok_s"] = round(
                    bucket["completion_tokens"] / (bucket["model_ms"] / 1000.0), 2
                )
                bucket["latency_s"] = round(bucket["model_ms"] / 1000.0, 2)
            else:
                bucket["tok_s"] = None
                bucket["latency_s"] = None
    return out


def compute_delta(dev_val: float | None, live_val: float | None) -> str | None:
    """Percent delta of dev vs live. Positive = dev faster/better for tok/s,
    negative = dev slower/worse. For latency, negative delta = dev faster."""
    if dev_val is None or live_val is None or live_val == 0:
        return None
    return round((dev_val - live_val) / live_val * 100, 1)


def print_table(agg: dict[str, dict[str, dict[str, Any]]]) -> None:
    engines = sorted(agg)
    modes = sorted({m for e in engines for m in agg[e]})
    live_engine = "live-0.1.75.1"
    dev_engine = "dev-0.1.77-abliterated"

    # Build rows per mode: mode | live tok/s | dev tok/s | delta % | live lat | dev lat | delta %
    header = [
        "mode",
        "live tok/s",
        "dev tok/s",
        "dev Δ%",
        "live lat_s",
        "dev lat_s",
        "dev Δ%",
    ]
    rows = []
    for mode in modes:
        live_b = agg.get(live_engine, {}).get(mode, {})
        dev_b = agg.get(dev_engine, {}).get(mode, {})
        l_tok = live_b.get("tok_s")
        d_tok = dev_b.get("tok_s")
        l_lat = live_b.get("latency_s")
        d_lat = dev_b.get("latency_s")
        l_c = live_b.get("completed", 0)
        l_h = live_b.get("held", 0)
        d_c = dev_b.get("completed", 0)
        d_h = dev_b.get("held", 0)
        row = [
            f"{mode} ({l_c}/{l_h}|{d_c}/{d_h})",
            str(l_tok) if l_tok is not None else "—",
            str(d_tok) if d_tok is not None else "—",
            str(compute_delta(d_tok, l_tok)) + "%" if compute_delta(d_tok, l_tok) is not None else "—",
            str(l_lat) if l_lat is not None else "—",
            str(d_lat) if d_lat is not None else "—",
            str(compute_delta(d_lat, l_lat)) + "%" if compute_delta(d_lat, l_lat) is not None else "—",
        ]
        rows.append(row)

    widths = [max(len(str(r[i])) for r in [header] + rows) for i in range(len(header))]
    def fmt(row):
        return " | ".join(str(v).ljust(w) for v, w in zip(row, widths))
    print(fmt(header))
    print("-+-".join("-" * w for w in widths))
    for row in rows:
        print(fmt(row))
    print()
    print("Legend: mode (live completed/held|dev completed/held) | decode tok/s | "
          "total model latency s | dev Δ% = (dev − live) / live × 100")
    print("Positive Δ% on tok/s = dev faster; negative Δ% on latency = dev faster.")


def print_json(agg: dict[str, dict[str, dict[str, Any]]]) -> None:
    engines = sorted(agg)
    modes = sorted({m for e in engines for m in agg[e]})
    live_engine = "live-0.1.75.1"
    dev_engine = "dev-0.1.77-abliterated"
    out = {"modes": {}}
    for mode in modes:
        live_b = agg.get(live_engine, {}).get(mode, {})
        dev_b = agg.get(dev_engine, {}).get(mode, {})
        l_tok = live_b.get("tok_s")
        d_tok = dev_b.get("tok_s")
        l_lat = live_b.get("latency_s")
        d_lat = dev_b.get("latency_s")
        out["modes"][mode] = {
            "live": {
                "completed": live_b.get("completed", 0),
                "held": live_b.get("held", 0),
                "tok_s": l_tok,
                "latency_s": l_lat,
            },
            "dev_0.1.77_abliterated": {
                "completed": dev_b.get("completed", 0),
                "held": dev_b.get("held", 0),
                "tok_s": d_tok,
                "latency_s": d_lat,
            },
            "delta_percent_tok_s": compute_delta(d_tok, l_tok),
            "delta_percent_latency_s": compute_delta(d_lat, l_lat),
        }
    print(json.dumps(out, indent=2))


def print_trend_delta(trend_file: Path, threshold: float = 5.0) -> None:
    """Print trend delta between consecutive runs for each (engine, mode).

    Compares the latest trend run against the previous one for each
    (engine, mode) pair and flags regressions where dev tok/s drops
    more than threshold percent vs the previous run.
    """
    if not trend_file.is_file():
        print(f"no trend file: {trend_file}")
        return
    rows = []
    with trend_file.open("r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except ValueError:
                continue
    if len(rows) < 2:
        print("need at least 2 trend runs for delta comparison")
        return
    from collections import defaultdict

    # Group by (engine, mode), sorted by timestamp
    by_em: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for r in rows:
        key = (r.get("engine", ""), r.get("mode", ""))
        by_em[key].append(r)
    for key in by_em:
        by_em[key].sort(key=lambda r: r.get("timestamp_utc", ""))

    print("Trend delta (latest vs previous run):")
    header = ["engine", "mode", "prev_tok/s", "latest_tok/s", "delta %", "status"]
    row_list = []
    for key in sorted(by_em):
        entries = by_em[key]
        if len(entries) < 2:
            continue
        prev = entries[-2]
        latest = entries[-1]
        prev_tok = prev.get("tok_s")
        latest_tok = latest.get("tok_s")
        if prev_tok is None or latest_tok is None or prev_tok == 0:
            delta_pct = None
            status = "n/a"
        else:
            delta_pct = round((latest_tok - prev_tok) / prev_tok * 100, 1)
            # Regression: dev tok/s dropped more than threshold
            if key[0].startswith("dev") and delta_pct <= -threshold:
                status = f"REGRESSION (≤-{threshold}%)"
            elif key[0].startswith("dev") and delta_pct >= threshold:
                status = f"IMPROVEMENT (≥+{threshold}%)"
            else:
                status = "stable"
        row_list.append([
            key[0], key[1],
            str(prev_tok) if prev_tok is not None else "—",
            str(latest_tok) if latest_tok is not None else "—",
            f"{delta_pct}%" if delta_pct is not None else "—",
            status,
        ])
    if not row_list:
        print("not enough consecutive runs for delta comparison")
        return
    widths = [max(len(str(x[i])) for x in [header] + row_list) for i in range(len(header))]
    def fmt(row):
        return " | ".join(str(v).ljust(w) for v, w in zip(row, widths))
    print(fmt(header))
    print("-+-".join("-" * w for w in widths))
    for row in row_list:
        print(fmt(row))
    print()
    print("Legend: delta % = (latest − previous) / previous × 100 on tok/s;")
    print(f"  REGRESSION = dev tok/s dropped ≥{threshold}% vs previous run;")
    print(f"  IMPROVEMENT = dev tok/s improved ≥{threshold}% vs previous run.")


def print_per_case(records: list[dict[str, Any]], csv: bool = False,
                   sort_delta: bool = False) -> None:
    """Print a per-case completed/held comparison across engines.

    Groups records by (case_id, mode) and shows status, decode tok/s,
    and total model latency for live vs dev.
    """
    from collections import defaultdict

    # key: (case_id, mode) -> {engine: {status, completion_tokens, model_ms}}
    by_case: dict[tuple[str, str], dict[str, dict[str, Any]]] = defaultdict(dict)
    for rec in records:
        case_id = rec.get("case_id")
        mode = rec.get("mode")
        result = rec.get("result") or {}
        status = result.get("status") or rec.get("status")
        model = result.get("model")
        engine = engine_of(model)
        if engine == "unknown" or not case_id or not mode:
            continue
        entry = by_case[(case_id, mode)].setdefault(
            engine, {"status": status, "completion_tokens": 0, "model_ms": 0.0}
        )
        if status == "completed":
            usage = result.get("usage") or {}
            ct = usage.get("completion_tokens", 0) or 0
            entry["completion_tokens"] += int(ct)
            for rnd in result.get("model_rounds") or []:
                entry["model_ms"] += float(rnd.get("latency_ms", 0) or 0)
        entry["status"] = status

    if not by_case:
        print("no per-case data available")
        return

    live_engine = "live-0.1.75.1"
    dev_engine = "dev-0.1.77-abliterated"
    pairs = sorted(by_case.keys())
    rows = []
    for case_id, mode in pairs:
        statuses = by_case[(case_id, mode)]
        l = statuses.get(live_engine, {})
        d = statuses.get(dev_engine, {})
        l_status = l.get("status", "—")
        d_status = d.get("status", "—")
        match = "✓" if l_status == d_status and l_status != "—" else "✗"

        l_tok = None
        d_tok = None
        l_lat = None
        d_lat = None
        if l_status == "completed" and l.get("model_ms", 0) > 0:
            l_tok = round(l["completion_tokens"] / (l["model_ms"] / 1000.0), 2)
            l_lat = round(l["model_ms"] / 1000.0, 2)
        if d_status == "completed" and d.get("model_ms", 0) > 0:
            d_tok = round(d["completion_tokens"] / (d["model_ms"] / 1000.0), 2)
            d_lat = round(d["model_ms"] / 1000.0, 2)

        delta_val = None
        delta = ""
        if l_tok is not None and d_tok is not None and l_tok > 0:
            delta_val = round((d_tok - l_tok) / l_tok * 100, 1)
            delta = f"{delta_val}%"

        rows.append({
            "case_id": case_id,
            "mode": mode,
            "live_tok_s": l_tok,
            "dev_tok_s": d_tok,
            "delta": delta_val if delta_val is not None else "",
            "live_lat_s": l_lat,
            "dev_lat_s": d_lat,
            "match": match,
        })

    if sort_delta:
        rows.sort(key=lambda r: abs(r["delta"]) if r["delta"] != "" else -1, reverse=True)

    if csv:
        print("case_id,mode,live_tok_s,dev_tok_s,dev_delta_percent,live_lat_s,dev_lat_s,match")
        for r in rows:
            print(f"{r['case_id']},{r['mode']},{r['live_tok_s']},{r['dev_tok_s']},"
                  f"{r['delta']},{r['live_lat_s']},{r['dev_lat_s']},{r['match']}")
        return

    header = ["case_id", "mode", "live_tok/s", "dev_tok/s", "dev Δ%", "live_lat_s", "dev_lat_s", "match"]
    row_list = []
    for r in rows:
        row_list.append([
            r["case_id"], r["mode"],
            str(r["live_tok_s"]) if r["live_tok_s"] is not None else "—",
            str(r["dev_tok_s"]) if r["dev_tok_s"] is not None else "—",
            f"{r['delta']}%" if r["delta"] != "" else "—",
            str(r["live_lat_s"]) if r["live_lat_s"] is not None else "—",
            str(r["dev_lat_s"]) if r["dev_lat_s"] is not None else "—",
            r["match"],
        ])

    widths = [max(len(str(x[i])) for x in [header] + row_list) for i in range(len(header))]
    def fmt(row):
        return " | ".join(str(v).ljust(w) for v, w in zip(row, widths))
    print("Per-case comparison (live vs dev abliterated):")
    print(fmt(header))
    print("-+-".join("-" * w for w in widths))
    for row in row_list:
        print(fmt(row))
    print()
    print("Legend: tok/s = decode tokens per second; lat_s = total model latency s;")
    print("  dev Δ% = (dev − live) / live × 100 on tok/s; ✓ = same status on both engines; ✗ = differ")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", nargs="*", type=Path,
                        help="results_*.jsonl files or directories containing them")
    parser.add_argument(
        "--format", choices=("table", "json"), default="table",
        help="output format (default: table)",
    )
    parser.add_argument(
        "--per-case", action="store_true",
        help="also print a per-case completed/held comparison across engines",
    )
    parser.add_argument(
        "--csv", action="store_true",
        help="print per-case table as CSV (machine-readable)",
    )
    parser.add_argument(
        "--sort-delta", action="store_true",
        help="sort per-case rows by dev delta magnitude (most improved first)",
    )
    parser.add_argument(
        "--trend-file", type=Path,
        help="trend JSONL file (e.g. dev/bench-agent-trend.jsonl) for delta comparison",
    )
    parser.add_argument(
        "--trend-delta", action="store_true",
        help="compare consecutive trend runs for each engine/mode and flag regressions",
    )
    parser.add_argument(
        "--regression-threshold", type=float, default=5.0,
        help="percent tok/s drop that triggers a REGRESSION flag (default: 5.0)",
    )
    args = parser.parse_args(argv)
    # Expand directories into their results_*.jsonl files.
    expanded: list[Path] = []
    for path in args.results:
        if path.is_dir():
            # Match both results_*.jsonl (per-mode) and results.jsonl (legacy).
            expanded.extend(sorted(path.glob("results_*.jsonl")))
            expanded.extend(sorted(path.glob("results.jsonl")))
        elif path.is_file():
            expanded.append(path)
        else:
            print(f"warning: not found, skipping: {path}", file=sys.stderr)
    all_records = []
    for path in expanded:
        all_records.extend(load_records(path))
    if not all_records and not args.trend_delta:
        if not args.results:
            print("error: provide results files/directories or use --trend-delta", file=sys.stderr)
            return 1
        print("no records found", file=sys.stderr)
        return 1
    agg = aggregate(all_records)
    if args.format == "json":
        print_json(agg)
    else:
        print_table(agg)
        if args.per_case:
            print()
            print_per_case(all_records, csv=args.csv, sort_delta=args.sort_delta)
    if args.trend_delta:
        print()
        print_trend_delta(args.trend_file, threshold=args.regression_threshold)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
