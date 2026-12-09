#!/usr/bin/env python3
"""Statistical power analysis for agent benchmaxing run planning.

Tells you how many runs per case you need to detect a meaningful difference
between two engine configurations (e.g. before/after a change, or A vs B).

Uses the two-sample Welch's t-test sample-size formula:

    n = 2 * ((z_{alpha/2} + z_{beta}) * sigma / delta)^2

where:
  * alpha = significance level (default 0.05, two-tailed)
  * beta  = 1 - power (default 0.20 → power 0.80)
  * sigma = pooled standard deviation of tok/s (estimated from pilot data)
  * delta = minimum detectable difference in tok/s (absolute, not percent)

Usage:

    # plan runs: detect a 5% tok/s change with 80% power, alpha 0.05
    # estimate sigma from a pilot run directory
    python3 dev/bench-agent-power.py \
        --pilot dev/agent-bench-dev-0177-19184-quick/ \
        --effect-size 5.0 --alpha 0.05 --power 0.80

    # or supply sigma directly (tok/s std dev)
    python3 dev/bench-agent-power.py \
        --sigma 2.5 --effect-size 5.0 --alpha 0.05 --power 0.80

    # given a fixed run budget, compute the minimum detectable effect size
    python3 dev/bench-agent-power.py \
        --sigma 2.5 --runs 3 --alpha 0.05 --power 0.80 --solve-effect

Output:
  * required runs per case/group
  * total case-runs (runs × cases × modes × engines)
  * estimated wall time (if --secs-per-run given)
  * achieved power for a given run count (--runs)
"""

from __future__ import annotations

import argparse
import json
import math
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


def extract_tok_s(records: list[dict[str, Any]]) -> list[float]:
    """Extract per-run tok/s values from completed records."""
    values: list[float] = []
    for rec in records:
        result = rec.get("result") or {}
        status = result.get("status") or rec.get("status")
        if status != "completed":
            continue
        usage = result.get("usage") or {}
        ct = usage.get("completion_tokens", 0) or 0
        model_ms = sum(
            float(rnd.get("latency_ms", 0) or 0)
            for rnd in result.get("model_rounds") or []
        )
        if model_ms > 0 and ct > 0:
            values.append(ct / (model_ms / 1000.0))
    return values


def sample_std(values: list[float]) -> float | None:
    n = len(values)
    if n < 2:
        return None
    mean = sum(values) / n
    var = sum((x - mean) ** 2 for x in values) / (n - 1)
    return math.sqrt(var)


# --- normal distribution critical values ------------------------------------

# z_{p} for common probabilities (standard normal quantiles).
# Two-tailed alpha splits alpha/2 in each tail.
_Z_TABLE = {
    0.9000: 1.2816, 0.9500: 1.6449, 0.9750: 1.9600,
    0.9900: 2.3263, 0.9950: 2.5758, 0.9990: 3.0902,
}


def _z(p: float) -> float:
    """Standard normal quantile z_p (inverse CDF) via Acklam's approximation."""
    if p <= 0 or p >= 1:
        raise ValueError("probability must be in (0, 1)")
    # Acklam (2003) rational approximation for the normal quantile function.
    a = [
        -3.969683028665376e+01, 2.209460984245205e+02,
        -2.759285104469687e+02, 1.383577518672690e+02,
        -3.066479806614716e+01, 2.506628277459239e+00,
    ]
    b = [
        -5.447609879822406e+01, 1.615858368580409e+02,
        -1.556989798598866e+02, 6.680131188771972e+01,
        -1.328068155288572e+01,
    ]
    c = [
        -7.784894002430293e-03, -3.223964580411365e-01,
        -2.400758277161838e+00, -2.549732539343734e+00,
        4.374664141464968e+00, 2.938163982698783e+00,
    ]
    d = [
        7.784695709041462e-03, 3.224671290700398e-01,
        2.445134137142996e+00, 3.754408661907416e+00,
    ]
    p_low = 0.02425
    p_high = 1 - p_low
    if p < p_low:
        q = math.sqrt(-2 * math.log(p))
        return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / \
               (((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1))
    if p <= p_high:
        q = p - 0.5
        r = q * q
        return (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q / \
               (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1)
    q = math.sqrt(-2 * math.log(1 - p))
    num = c[0]
    for ck in (c[1], c[2], c[3], c[4], c[5]):
        num = num * q + ck
    den = d[0]
    for dk in (d[1], d[2], d[3], 1):
        den = den * q + dk
    return -num / den


def _z_table_lookup(p: float) -> float | None:
    return _Z_TABLE.get(round(p, 4))


def z_critical(p: float) -> float:
    tbl = _z_table_lookup(p)
    if tbl is not None:
        return tbl
    return _z(p)


# --- power / sample size ----------------------------------------------------

def required_runs_per_group(
    sigma: float, delta: float, alpha: float = 0.05, power: float = 0.80
) -> dict[str, Any]:
    """Required n per group for two-sample Welch's t-test.

    Approximates with normal critical values (conservative for small n).
    """
    z_alpha = z_critical(1 - alpha / 2)   # two-tailed
    z_beta = z_critical(power)             # z_{1-beta} = z_{power}
    n = 2 * ((z_alpha + z_beta) * sigma / delta) ** 2
    n_ceil = math.ceil(n)
    return {
        "n_exact": round(n, 2),
        "n_per_group": n_ceil,
        "z_alpha": round(z_alpha, 4),
        "z_beta": round(z_beta, 4),
        "sigma": sigma,
        "delta": delta,
        "alpha": alpha,
        "power": power,
    }


def achieved_power(
    sigma: float, delta: float, n: int, alpha: float = 0.05
) -> dict[str, Any]:
    """Power achieved with n per group."""
    z_alpha = z_critical(1 - alpha / 2)
    # Non-centrality parameter: delta / (sigma * sqrt(2/n))
    se = sigma * math.sqrt(2.0 / n)
    ncp = delta / se if se > 0 else 0.0
    # Power ≈ P(Z > z_alpha - ncp) + P(Z < -z_alpha - ncp)
    # Using normal CDF approximation
    def phi(x: float) -> float:
        return 0.5 * (1 + math.erf(x / math.sqrt(2)))

    power = (1 - phi(z_alpha - ncp)) + phi(-z_alpha - ncp)
    return {
        "power": round(min(max(power, 0.0), 1.0), 4),
        "n_per_group": n,
        "sigma": sigma,
        "delta": delta,
        "alpha": alpha,
        "z_alpha": round(z_alpha, 4),
        "ncp": round(ncp, 4),
    }


def min_detectable_effect(
    sigma: float, n: int, alpha: float = 0.05, power: float = 0.80
) -> dict[str, Any]:
    """Minimum detectable delta (absolute tok/s) with n per group."""
    z_alpha = z_critical(1 - alpha / 2)
    z_beta = z_critical(power)
    delta = (z_alpha + z_beta) * sigma * math.sqrt(2.0 / n)
    return {
        "delta": round(delta, 4),
        "n_per_group": n,
        "sigma": sigma,
        "alpha": alpha,
        "power": power,
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--pilot", type=Path,
        help="pilot results directory to estimate sigma (tok/s std dev)",
    )
    parser.add_argument(
        "--sigma", type=float,
        help="estimated tok/s standard deviation (if not using --pilot)",
    )
    parser.add_argument(
        "--effect-size", type=float,
        help="minimum detectable tok/s change as percent of mean (e.g. 5.0)",
    )
    parser.add_argument(
        "--delta", type=float,
        help="minimum detectable tok/s change as absolute value (overrides --effect-size)",
    )
    parser.add_argument(
        "--alpha", type=float, default=0.05,
        help="significance level, two-tailed (default: 0.05)",
    )
    parser.add_argument(
        "--power", type=float, default=0.80,
        help="statistical power (default: 0.80)",
    )
    parser.add_argument(
        "--runs", type=int,
        help="fixed run count per group (for --solve-effect or --achieved-power)",
    )
    parser.add_argument(
        "--solve-effect", action="store_true",
        help="given --runs, compute minimum detectable effect size",
    )
    parser.add_argument(
        "--achieved-power", action="store_true",
        help="given --runs, compute achieved power",
    )
    parser.add_argument(
        "--baseline-mean", type=float,
        help="baseline mean tok/s (for converting --effect-size percent to absolute delta)",
    )
    parser.add_argument(
        "--secs-per-run", type=float, default=60.0,
        help="estimated seconds per case-run for wall-time estimate (default: 60)",
    )
    parser.add_argument(
        "--cases", type=int, default=7,
        help="number of benchmark cases (default: 7)",
    )
    parser.add_argument(
        "--modes", type=int, default=3,
        help="number of modes (default: 3)",
    )
    parser.add_argument(
        "--engines", type=int, default=2,
        help="number of engines (default: 2)",
    )
    parser.add_argument(
        "--json", action="store_true",
        help="print as JSON (machine-readable)",
    )
    args = parser.parse_args(argv)

    # Determine sigma.
    sigma = args.sigma
    pilot_mean = None
    if args.pilot:
        records = []
        for p in expand_paths([args.pilot]):
            records.extend(load_records(p))
        tok_values = extract_tok_s(records)
        if len(tok_values) < 2:
            print("error: pilot data has fewer than 2 completed tok/s values; cannot estimate sigma",
                  file=sys.stderr)
            return 1
        sigma = sample_std(tok_values)
        pilot_mean = sum(tok_values) / len(tok_values)
        if sigma is None:
            print("error: could not estimate sigma from pilot data", file=sys.stderr)
            return 1

    if sigma is None:
        print("error: provide --sigma or --pilot to estimate variability", file=sys.stderr)
        return 1

    # Determine delta (absolute tok/s).
    delta = args.delta
    if delta is None and args.effect_size is not None:
        mean_tok = args.baseline_mean if args.baseline_mean is not None else pilot_mean
        if mean_tok is None or mean_tok == 0:
            print("error: --effect-size requires --baseline-mean or --pilot data",
                  file=sys.stderr)
            return 1
        delta = mean_tok * args.effect_size / 100.0

    if delta is None and not args.solve_effect:
        print("error: provide --delta, --effect-size, or use --solve-effect", file=sys.stderr)
        return 1

    result: dict[str, Any] = {
        "sigma": round(sigma, 4),
        "delta": round(delta, 4) if delta is not None else None,
        "alpha": args.alpha,
        "power": args.power,
    }

    if args.solve_effect:
        if not args.runs:
            print("error: --solve-effect requires --runs", file=sys.stderr)
            return 1
        mde = min_detectable_effect(sigma, args.runs, args.alpha, args.power)
        result["mode"] = "solve_effect"
        result.update(mde)
        # Also express MDE as percent of baseline mean
        mean_tok = args.baseline_mean if args.baseline_mean is not None else pilot_mean
        if mean_tok and mean_tok != 0:
            result["delta_percent_of_mean"] = round(mde["delta"] / mean_tok * 100, 2)

    elif args.achieved_power:
        if not args.runs:
            print("error: --achieved-power requires --runs", file=sys.stderr)
            return 1
        ap = achieved_power(sigma, delta, args.runs, args.alpha)
        result["mode"] = "achieved_power"
        result.update(ap)

    else:
        sizing = required_runs_per_group(sigma, delta, args.alpha, args.power)
        result["mode"] = "required_runs"
        result.update(sizing)
        n = sizing["n_per_group"]
        total_case_runs = n * args.cases * args.modes * args.engines
        result["total_case_runs"] = total_case_runs
        result["estimated_seconds"] = round(total_case_runs * args.secs_per_run, 0)
        result["estimated_minutes"] = round(total_case_runs * args.secs_per_run / 60, 1)

    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print("Statistical power analysis (two-sample Welch's t-test)")
        print(f"  sigma (tok/s std dev): {result['sigma']}")
        if result["delta"] is not None:
            print(f"  delta (min detectable tok/s): {result['delta']}")
        print(f"  alpha: {result['alpha']} | power: {result['power']}")
        print()
        if result["mode"] == "required_runs":
            print(f"Required runs per case/group: {result['n_per_group']}")
            print(f"  (exact n = {result['n_exact']})")
            print(f"Total case-runs: {result['total_case_runs']}")
            print(f"  (cases={args.cases} × modes={args.modes} × engines={args.engines} × runs={n})")
            print(f"Estimated wall time: {result['estimated_minutes']} min "
                  f"({result['estimated_seconds']} s at {args.secs_per_run}s/run)")
        elif result["mode"] == "solve_effect":
            print(f"Minimum detectable effect with n={result['n_per_group']} per group:")
            print(f"  delta = {result['delta']} tok/s")
            if "delta_percent_of_mean" in result:
                print(f"  = {result['delta_percent_of_mean']}% of baseline mean")
        elif result["mode"] == "achieved_power":
            print(f"Achieved power with n={result['n_per_group']} per group:")
            print(f"  power = {result['power']}")
            print(f"  detectable delta = {result['delta']} tok/s")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
