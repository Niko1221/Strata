#!/usr/bin/env python3
"""Baseline management for agent benchmaxing.

Saves a known-good snapshot of aggregate metrics (tok/s, latency, quality per
case/mode/engine) to a JSON baseline file, and compares current results against
it, flagging regressions beyond configurable thresholds. Designed for CI
regression gating: pass --fail-on-regression to exit non-zero when a regression
is detected.

A baseline captures, per (engine, mode, case_id):

    * mean decode tok/s and total model latency (across runs)
    * completed / held counts
    * mean answer quality % (if rubric dataset supplied)

Usage:

    # save a baseline from current results
    python3 dev/bench-agent-baseline.py --save \
        --baseline dev/bench-agent-baseline.json \
        dev/agent-bench-live-1234-final/ dev/agent-bench-dev-0177-19184-final/

    # compare current results against baseline, fail CI on regression
    python3 dev/bench-agent-baseline.py --compare \
        --baseline dev/bench-agent-baseline.json \
        --tok-threshold 5.0 --lat-threshold 10.0 --quality-threshold 10.0 \
        --fail-on-regression \
        dev/agent-bench-live-1234-final/ dev/agent-bench-dev-0177-19184-final/

    # include quality scoring in baseline/comparison
    python3 dev/bench-agent-baseline.py --save --baseline dev/bench-agent-baseline.json \
        --quality dev/agent-bench-dev-0177-19184-final/ \
        --dataset benchmarks/strata_graph_eval_v1.jsonl \
        dev/agent-bench-live-1234-final/ dev/agent-bench-dev-0177-19184-final/

    # machine-readable output
    python3 dev/bench-agent-baseline.py --compare --baseline dev/bench-agent-baseline.json \
        --csv dev/agent-bench-live-1234-final/ dev/agent-bench-dev-0177-19184-final/

A regression is flagged when:

    * dev tok/s drops more than tok-threshold percent vs baseline
    * dev latency increases more than lat-threshold percent vs baseline
    * dev quality drops more than quality-threshold percent vs baseline

Thresholds apply to the dev (abliterated) engine vs the baseline snapshot of
the same engine/mode/case. Live engine changes are reported but not gated.
"""

from __future__ import annotations

import argparse
import hashlib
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
        else:
            print(f"warning: not found, skipping: {path}", file=sys.stderr)
    return expanded


def engine_of(model: str | None) -> str:
    if not isinstance(model, str):
        return "unknown"
    if "abliterated" in model.lower():
        return "dev-0.1.77-abliterated"
    if "compact" in model.lower():
        return "live-0.1.75.1"
    return "unknown"


def mean(values: list[float]) -> float | None:
    if not values:
        return None
    return sum(values) / len(values)


def extract_metrics(records: list[dict[str, Any]]) -> dict[tuple[str, str, str], dict[str, Any]]:
    """Extract per-case metrics: {(engine, mode, case_id): {...}}."""
    out: dict[tuple[str, str, str], dict[str, list[float]]] = {}
    for rec in records:
        case_id = rec.get("case_id")
        mode = rec.get("mode")
        result = rec.get("result") or {}
        status = result.get("status") or rec.get("status")
        model = result.get("model")
        engine = engine_of(model)
        if engine == "unknown" or not case_id or not mode:
            continue
        key = (engine, mode, case_id)
        if key not in out:
            out[key] = {"tok_s": [], "latency_s": [], "completed": 0, "held": 0}
        if status == "completed":
            out[key]["completed"] += 1
            usage = result.get("usage") or {}
            ct = usage.get("completion_tokens", 0) or 0
            model_ms = sum(
                float(rnd.get("latency_ms", 0) or 0)
                for rnd in result.get("model_rounds") or []
            )
            if model_ms > 0 and ct > 0:
                out[key]["tok_s"].append(ct / (model_ms / 1000.0))
                out[key]["latency_s"].append(model_ms / 1000.0)
        else:
            out[key]["held"] += 1

    # Derive means.
    derived: dict[tuple[str, str, str], dict[str, Any]] = {}
    for key, m in out.items():
        tok_mean = mean(m["tok_s"])
        lat_mean = mean(m["latency_s"])
        derived[key] = {
            "completed": m["completed"],
            "held": m["held"],
            "tok_s": round(tok_mean, 4) if tok_mean is not None else None,
            "latency_s": round(lat_mean, 4) if lat_mean is not None else None,
            "n": len(m["tok_s"]),
        }
    return derived


def load_quality_module():
    import importlib.util
    mod_path = Path(__file__).resolve().parent / "bench-agent-quality.py"
    spec = importlib.util.spec_from_file_location("bench_agent_quality", mod_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def add_quality(metrics: dict[tuple[str, str, str], dict[str, Any]],
                records: list[dict[str, Any]],
                dataset: dict[str, dict[str, Any]]) -> None:
    """Annotate metrics with mean quality_pct per (engine, mode, case_id)."""
    qa_mod = load_quality_module()
    score_records = qa_mod.score_records
    scored: dict[tuple[str, str], list[dict[str, Any]]] = score_records(records, dataset)
    for (engine, mode, case_id), m in metrics.items():
        key = (case_id, mode)
        runs = scored.get(key, [])
        qualities = [r["quality_pct"] for r in runs if r["quality_pct"] is not None]
        m["quality_pct"] = round(mean(qualities), 1) if qualities else None


def load_dataset(path: Path | None) -> dict[str, dict[str, Any]] | None:
    if not path:
        return None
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
    return dataset or None


def dataset_fingerprint(path: Path | None) -> str | None:
    """sha256 (first 16 hex chars) of the rubric dataset file, for versioning."""
    if path is None or not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def save_baseline(metrics: dict[tuple[str, str, str], dict[str, Any]],
                  baseline_path: Path,
                  dataset_path: Path | None = None) -> None:
    serializable: dict[str, Any] = {}
    for key, m in metrics.items():
        engine, mode, case_id = key
        serializable[f"{engine}|{mode}|{case_id}"] = m
    payload = {
        "schema": "bench-agent-baseline-v1",
        "created_utc": __import__("datetime").datetime.now(
            __import__("datetime").timezone.utc
        ).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "dataset_fingerprint": dataset_fingerprint(dataset_path),
        "metrics": serializable,
    }
    baseline_path.parent.mkdir(parents=True, exist_ok=True)
    baseline_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    fp = payload["dataset_fingerprint"]
    print(f"Baseline saved to {baseline_path} ({len(metrics)} entries, dataset_fp={fp})",
          file=sys.stderr)


def load_baseline(baseline_path: Path) -> dict[str, Any]:
    if not baseline_path.is_file():
        print(f"[baseline] no existing baseline at {baseline_path}; first run, saving only",
              file=sys.stderr)
        return {"schema": "bench-agent-baseline-v1", "metrics": {}}
    with baseline_path.open("r", encoding="utf-8") as f:
        return json.load(f)


def compare(baseline: dict[str, Any],
            current: dict[tuple[str, str, str], dict[str, Any]],
            tok_threshold: float,
            lat_threshold: float,
            quality_threshold: float,
            baseline_fingerprint: str | None = None,
            current_fingerprint: str | None = None,
    ) -> dict[str, Any]:
    """Compare current metrics against baseline. Returns dict with flags + fingerprint info."""
    baseline_metrics = baseline.get("metrics", {})
    flags: list[dict[str, Any]] = []
    for key, cur in current.items():
        engine, mode, case_id = key
        b_key = f"{engine}|{mode}|{case_id}"
        b = baseline_metrics.get(b_key)
        if not b:
            continue  # no baseline entry for this case; skip

        # Only gate regressions on the dev (abliterated) engine.
        gate = engine.startswith("dev")

        def pct(cur_val, base_val):
            if cur_val is None or base_val is None or base_val == 0:
                return None
            return round((cur_val - base_val) / base_val * 100, 2)

        tok_delta = pct(cur["tok_s"], b.get("tok_s"))
        lat_delta = pct(cur["latency_s"], b.get("latency_s"))
        q_delta = pct(cur.get("quality_pct"), b.get("quality_pct"))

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
            "baseline_tok_s": b.get("tok_s"),
            "current_tok_s": cur["tok_s"],
            "tok_delta_percent": tok_delta,
            "baseline_latency_s": b.get("latency_s"),
            "current_latency_s": cur["latency_s"],
            "lat_delta_percent": lat_delta,
            "baseline_quality_pct": b.get("quality_pct"),
            "current_quality_pct": cur.get("quality_pct"),
            "quality_delta_percent": q_delta,
            "regressions": regressions,
            "completed": cur["completed"],
            "held": cur["held"],
            "n": cur["n"],
            "gated": gate,
        })
    fingerprint_match = (baseline_fingerprint is None or current_fingerprint is None or
                         baseline_fingerprint == current_fingerprint)
    return {
        "flags": flags,
        "baseline_fingerprint": baseline_fingerprint,
        "current_fingerprint": current_fingerprint,
        "fingerprint_match": fingerprint_match,
    }


def print_csv(flags: list[dict[str, Any]]) -> None:
    header = [
        "engine", "mode", "case_id",
        "baseline_tok_s", "current_tok_s", "tok_delta_percent",
        "baseline_latency_s", "current_latency_s", "lat_delta_percent",
        "baseline_quality_pct", "current_quality_pct", "quality_delta_percent",
        "completed", "held", "n", "regression", "gated",
    ]
    print(",".join(header))
    for f in flags:
        print(",".join(str(f.get(h, "")) for h in header))


def print_table(flags: list[dict[str, Any]]) -> None:
    header = [
        "engine", "mode", "case_id",
        "tok_s b->c", "tok Δ%", "lat_s b->c", "lat Δ%",
        "qual b->c", "qual Δ%", "c/h", "n", "regression",
    ]
    rows = []
    for f in flags:
        def fmt_pair(a, b):
            if a is None or b is None:
                return "— -> —"
            return f"{a} -> {b}"
        rows.append([
            f["engine"], f["mode"], f["case_id"],
            fmt_pair(f["baseline_tok_s"], f["current_tok_s"]),
            f"{f['tok_delta_percent']}%" if f["tok_delta_percent"] is not None else "—",
            fmt_pair(f["baseline_latency_s"], f["current_latency_s"]),
            f"{f['lat_delta_percent']}%" if f["lat_delta_percent"] is not None else "—",
            fmt_pair(f["baseline_quality_pct"], f["current_quality_pct"]),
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


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--save", action="store_true",
        help="save current results as a baseline (requires --baseline)",
    )
    parser.add_argument(
        "--compare", action="store_true",
        help="compare current results against baseline (requires --baseline)",
    )
    parser.add_argument(
        "--baseline", type=Path,
        help="baseline JSON file path (for --save or --compare)",
    )
    parser.add_argument(
        "--tok-threshold", type=float, default=5.0,
        help="percent tok/s drop that flags a regression (default: 5.0)",
    )
    parser.add_argument(
        "--lat-threshold", type=float, default=10.0,
        help="percent latency increase that flags a regression (default: 10.0)",
    )
    parser.add_argument(
        "--quality-threshold", type=float, default=10.0,
        help="percent quality drop that flags a regression (default: 10.0)",
    )
    parser.add_argument(
        "--fail-on-regression", action="store_true",
        help="exit non-zero if any regression is flagged (for CI gating)",
    )
    parser.add_argument(
        "--quality", type=Path,
        help="dev engine results directory/file for quality scoring",
    )
    parser.add_argument(
        "--dataset", type=Path,
        default=Path("benchmarks/strata_graph_eval_v1.jsonl"),
        help="benchmark dataset with rubrics (for quality scoring)",
    )
    parser.add_argument(
        "--csv", action="store_true",
        help="print comparison as CSV (machine-readable)",
    )
    parser.add_argument(
        "--json", action="store_true",
        help="print comparison flags as JSON (machine-readable)",
    )
    parser.add_argument(
        "results", nargs="*", type=Path,
        help="results_*.jsonl files or directories containing them",
    )
    args = parser.parse_args(argv)

    if not args.save and not args.compare:
        print("error: specify --save or --compare", file=sys.stderr)
        return 1
    if not args.baseline:
        print("error: --baseline is required", file=sys.stderr)
        return 1

    # Load current results.
    records = []
    for p in expand_paths(args.results):
        records.extend(load_records(p))
    if not records:
        print("error: no records found", file=sys.stderr)
        return 1

    metrics = extract_metrics(records)

    # Quality scoring if requested.
    dataset = None
    if args.quality:
        dataset = load_dataset(args.dataset)
        if not dataset:
            print(f"error: no rubrics found in dataset {args.dataset}", file=sys.stderr)
            return 1
        add_quality(metrics, records, dataset)

    # --compare: compare current metrics against existing baseline.
    flags = []
    regression_count = 0
    gated_regressions = 0
    fingerprint_match = True
    if args.compare:
        baseline = load_baseline(args.baseline)
        baseline_fp = baseline.get("dataset_fingerprint")
        current_fp = dataset_fingerprint(args.dataset)
        result = compare(baseline, metrics,
                         args.tok_threshold, args.lat_threshold, args.quality_threshold,
                         baseline_fingerprint=baseline_fp,
                         current_fingerprint=current_fp)
        flags = result["flags"]
        fingerprint_match = result["fingerprint_match"]

        regression_count = sum(1 for f in flags if f["regressions"])
        gated_regressions = sum(1 for f in flags if f["regressions"] and f["gated"])

        if not fingerprint_match and baseline_fp and current_fp:
            print(f"[warn] dataset fingerprint mismatch: baseline={baseline_fp} "
                  f"current={current_fp} — rubric dataset changed since baseline",
                  file=sys.stderr)

        if args.json:
            print(json.dumps({
                "baseline": str(args.baseline),
                "thresholds": {
                    "tok_s_percent": args.tok_threshold,
                    "latency_s_percent": args.lat_threshold,
                    "quality_pct_percent": args.quality_threshold,
                },
                "dataset_fingerprint_match": fingerprint_match,
                "baseline_dataset_fingerprint": baseline_fp,
                "current_dataset_fingerprint": current_fp,
                "comparable_entries": len(flags),
                "regressions": regression_count,
                "gated_regressions": gated_regressions,
                "flags": flags,
            }, indent=2))
        elif args.csv:
            print_csv(flags)
        else:
            print(f"Baseline comparison: {args.baseline}")
            print(f"Thresholds: tok/s drop >= {args.tok_threshold}% | "
                  f"latency increase >= {args.lat_threshold}% | "
                  f"quality drop >= {args.quality_threshold}%")
            if not fingerprint_match and baseline_fp and current_fp:
                print(f"[warn] dataset fingerprint changed: {baseline_fp} -> {current_fp}")
            print(f"Comparable entries: {len(flags)} | regressions: {regression_count} "
                  f"(gated on dev: {gated_regressions})")
            print()
            print_table(flags)

        if args.fail_on_regression and gated_regressions > 0:
            print()
            print(f"FAIL: {gated_regressions} gated regression(s) detected on dev engine.",
                  file=sys.stderr)
            return 1  # do not fall through to --save; keep the old baseline

    # --save: save current metrics as the new baseline.
    if args.save:
        save_baseline(metrics, args.baseline, dataset_path=args.dataset)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
