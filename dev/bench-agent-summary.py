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

    # machine-readable JSON output
    python3 dev/bench-agent-summary.py --format json \
        dev/agent-bench-live-1234-final/results_*.jsonl \
        dev/agent-bench-dev-0177-19184-final/results_*.jsonl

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


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", nargs="+", type=Path,
                        help="results_*.jsonl files to aggregate")
    parser.add_argument(
        "--format", choices=("table", "json"), default="table",
        help="output format (default: table)",
    )
    args = parser.parse_args(argv)
    all_records = []
    for path in args.results:
        if not path.is_file():
            print(f"warning: not a file, skipping: {path}", file=sys.stderr)
            continue
        all_records.extend(load_records(path))
    if not all_records:
        print("no records found", file=sys.stderr)
        return 1
    agg = aggregate(all_records)
    if args.format == "json":
        print_json(agg)
    else:
        print_table(agg)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
