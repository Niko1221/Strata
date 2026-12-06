"""ShinkaEvolve evaluator for the RoPE kernel task.

The framework runs:  python evaluate.py --program_path <candidate.py> --results_dir <dir>

Contract: write metrics.json / correct.json into the results dir; `combined_score` is the
score to maximise and correctness is the bit-exact parity gate against the shipped kernel.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--program_path", required=True, help="the candidate program to evaluate")
    ap.add_argument("--results_dir", required=True, help="where metrics.json / correct.json go")
    args = ap.parse_args()

    from shinka.core.wrap_eval import run_shinka_eval

    def validate(result):
        if not isinstance(result, dict):
            return False, "no result dict"
        if not result.get("all_bit_exact"):
            bad = [k for k, v in result.get("bit_exact", {}).items() if not v]
            return False, "not bit-identical to the shipped kernel on: " + ", ".join(bad)
        if not result.get("speedups"):
            return False, "no speedups measured"
        return True, None

    def aggregate(runs):
        geos = [r["geomean_speedup"] for r in runs if isinstance(r, dict) and "geomean_speedup" in r]
        score = sum(geos) / len(geos) if geos else 0.0
        return {
            "combined_score": round(score, 6),
            "best_geomean_speedup": round(max(geos), 6) if geos else 0.0,
            "num_runs": len(runs),
        }

    metrics, correct, error = run_shinka_eval(
        program_path=args.program_path,
        results_dir=args.results_dir,
        experiment_fn_name="run_experiment",
        num_runs=1,
        validate_fn=validate,
        aggregate_metrics_fn=aggregate,
    )
    print(f"evaluate: score={metrics.get('combined_score')} correct={correct} error={error}")
    return 0 if correct else 1


if __name__ == "__main__":
    raise SystemExit(main())