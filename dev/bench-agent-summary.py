#!/usr/bin/env python3
"""Aggregate agent benchmark results and print a live-vs-dev comparison table.

Reads one or more results_*.jsonl files produced by strata_graph_benchmark.py
(or by dev/bench-agent-all.sh) and prints a markdown table comparing aggregate
decode tok/s and total model latency across engines and modes.

Usage:

    python3 dev/bench-agent-summary.py \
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
from statistics import mean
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
    """Return {engine: {mode: {cases, tok_s, latency_s, held}}}."""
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
            if bucket["completed"] > 0:
                bucket["tok_s"] = round(
                    bucket["completion_tokens"] / (bucket["model_ms"] / 1000.0), 2
                ) if bucket["model_ms"] > 0 else None
                bucket["latency_s"] = round(bucket["model_ms"] / 1000.0, 2)
            else:
                bucket["tok_s"] = None
                bucket["latency_s"] = None
    return out


def print_table(agg: dict[str, dict[str, dict[str, Any]]]) -> None:
    engines = sorted(agg)
    modes = sorted({m for e in engines for m in agg[e]})
    header = ["engine"] + [f"{m} (cases/tok_s/lat_s)" for m in modes]
    rows = []
    for engine in engines:
        row = [engine]
        for mode in modes:
            b = agg[engine].get(mode, {})
            c = b.get("completed", 0)
            h = b.get("held", 0)
            tok = b.get("tok_s")
            lat = b.get("latency_s")
            row.append(
                f"{c}/{h} / {tok if tok is not None else '—'} / "
                f"{lat if lat is not None else '—'}s"
            )
        rows.append(row)
    widths = [max(len(str(r[i])) for r in [header] + rows) for i in range(len(header))]
    def fmt(row):
        return " | ".join(str(v).ljust(w) for v, w in zip(row, widths))
    print(fmt(header))
    print("-+-".join("-" * w for w in widths))
    for row in rows:
        print(fmt(row))
    print()
    print("Legend: completed/held / decode tok/s / total model latency s")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", nargs="+", type=Path,
                        help="results_*.jsonl files to aggregate")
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
    print_table(agg)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
