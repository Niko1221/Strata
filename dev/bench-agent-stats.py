#!/usr/bin/env python3
"""Statistical significance testing for agent benchmark results.

Reads results_*.jsonl (or results.jsonl) from one or more directories and
computes per-case statistics (mean, std, confidence interval) for decode
tok/s and total model latency. When two directories are given, performs a
Welch's t-test between them and flags differences that are statistically
significant (p < alpha, default 0.05).

Usage:

    # single directory: per-case stats with confidence intervals
    python3 dev/bench-agent-stats.py dev/agent-bench-run-a/

    # two directories: Welch's t-test for statistical significance
    python3 dev/bench-agent-stats.py \
        dev/agent-bench-run-a/ dev/agent-bench-run-b/

    # custom alpha level
    python3 dev/bench-agent-stats.py \
        --alpha 0.01 dev/agent-bench-run-a/ dev/agent-bench-run-b/

    # machine-readable CSV output
    python3 dev/bench-agent-stats.py --csv dev/agent-bench-run-a/ dev/agent-bench-run-b/

Each results file is JSONL with one record per case/run. Records have:

    {
      "case_id": "...",
      "mode": "no_context|fixed_context|adaptive",
      "status": "completed|held",
      "result": {
        "status": "completed|held",
        "usage": {...},
        "model_rounds": [{"latency_ms": ..., "usage": {...}}],
        ...
      }
    }

Statistical methods:

  * Mean and sample standard deviation computed across completed runs.
  * 95% confidence interval = mean ± t(alpha/2, df) * s / sqrt(n).
  * Welch's t-test (unequal variances) for two-group comparison.
  * Significance threshold: p < alpha (default 0.05).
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


def _t_cdf(x: float, df: float) -> float:
    """Approximate CDF of Student's t-distribution (two-tailed p-value helper).

    Uses the regularized incomplete beta function approximation.
    Accurate enough for significance testing at alpha=0.05/0.01.
    """
    if df <= 0:
        return 0.5
    if x == 0:
        return 0.5
    # Transformation: if T ~ t(df), then x = T^2 / (T^2 + df) ~ Beta(df/2, 1/2)
    # two-tailed p = 2 * min(F(|t|), 1 - F(|t|))
    a = df / 2.0
    b = 0.5
    t2 = x * x
    y = df / (df + t2)
    # Regularized incomplete beta I_y(a, b) via continued fraction (Lentz)
    # I_x(a,b) = x^a * (1-x)^b / (a * B(a,b)) * 1 / (1 + ...)
    # Use numerical integration fallback for simplicity and accuracy.
    # Simple approach: use the relationship to the F distribution is complex;
    # instead compute two-tailed p via the incomplete beta directly.

    def betacf(a: float, b: float, x: float) -> float:
        # Continued fraction for incomplete beta (Numerical Recipes)
        MAXIT = 200
        EPS = 3.0e-14
        FPMIN = 1.0e-30
        qab = a + b
        qap = a + 1.0
        qam = a - 1.0
        c = 1.0
        d = 1.0 - qab * x / qap
        if abs(d) < FPMIN:
            d = FPMIN
        d = 1.0 / d
        h = d
        for m in range(1, MAXIT + 1):
            m2 = 2 * m
            aa = m * (b - m) * x / ((qam + m2) * (a + m2))
            d = 1.0 + aa * d
            if abs(d) < FPMIN:
                d = FPMIN
            c = 1.0 + aa / c
            if abs(c) < FPMIN:
                c = FPMIN
            d = 1.0 / d
            h *= d * c
            aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
            d = 1.0 + aa * d
            if abs(d) < FPMIN:
                d = FPMIN
            c = 1.0 + aa / c
            if abs(c) < FPMIN:
                c = FPMIN
            d = 1.0 / d
            delta = d * c
            h *= delta
            if abs(delta - 1.0) < EPS:
                break
        return h

    def betai(a: float, b: float, x: float) -> float:
        # Regularized incomplete beta function I_x(a, b)
        if x <= 0:
            return 0.0
        if x >= 1:
            return 1.0
        # lbeta = ln Gamma(a) + ln Gamma(b) - ln Gamma(a+b)
        lbeta = math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b)
        if x < (a + 1.0) / (a + b + 2.0):
            # Use continued fraction directly
            return math.exp(math.log(x) * a + math.log(1.0 - x) * b - lbeta) * betacf(a, b, x) / a
        else:
            # Use symmetry: I_x(a,b) = 1 - I_{1-x}(b,a)
            return 1.0 - math.exp(math.log(1.0 - x) * b + math.log(x) * a - lbeta) * betacf(b, a, x) / b

    # For t-distribution: two-tailed p = I_{df/(df+t^2)}(df/2, 1/2)
    y = df / (df + t2)
    ib = betai(a, b, y)
    return ib


def t_test_welch(
    a: list[float], b: list[float]
) -> dict[str, Any]:
    """Welch's t-test for two samples with unequal variances.

    Returns dict with t_statistic, df, p_value (two-tailed), mean_a, mean_b.
    """
    n_a = len(a)
    n_b = len(b)
    if n_a < 2 or n_b < 2:
        return {
            "t_statistic": None,
            "df": None,
            "p_value": None,
            "mean_a": sum(a) / n_a if n_a else None,
            "mean_b": sum(b) / n_b if n_b else None,
            "significant": False,
            "error": "need at least 2 samples per group",
        }
    mean_a = sum(a) / n_a
    mean_b = sum(b) / n_b
    var_a = sum((x - mean_a) ** 2 for x in a) / (n_a - 1)
    var_b = sum((x - mean_b) ** 2 for x in b) / (n_b - 1)
    se = math.sqrt(var_a / n_a + var_b / n_b)
    if se == 0:
        return {
            "t_statistic": 0.0,
            "df": float("inf"),
            "p_value": 1.0 if mean_a == mean_b else 0.0,
            "mean_a": mean_a,
            "mean_b": mean_b,
            "significant": False,
            "error": None,
        }
    t_stat = (mean_a - mean_b) / se
    # Welch-Satterthwaite degrees of freedom
    num = (var_a / n_a + var_b / n_b) ** 2
    den = (var_a / n_a) ** 2 / (n_a - 1) + (var_b / n_b) ** 2 / (n_b - 1)
    df = num / den if den > 0 else float("inf")
    # Two-tailed p-value
    p = _t_cdf(abs(t_stat), df)
    return {
        "t_statistic": round(t_stat, 4),
        "df": round(df, 2),
        "p_value": round(p, 6),
        "mean_a": round(mean_a, 4),
        "mean_b": round(mean_b, 4),
        "significant": p < 0.05,  # placeholder, overwritten by caller
        "error": None,
    }


def extract_metrics(records: list[dict[str, Any]]) -> dict[tuple[str, str], dict[str, list[float]]]:
    """Extract per-case metrics: {(case_id, mode): {tok_s: [...], latency_s: [...]}}."""
    out: dict[tuple[str, str], dict[str, list[float]]] = defaultdict(
        lambda: {"tok_s": [], "latency_s": []}
    )
    for rec in records:
        case_id = rec.get("case_id")
        mode = rec.get("mode")
        result = rec.get("result") or {}
        status = result.get("status") or rec.get("status")
        if not case_id or not mode or status != "completed":
            continue
        usage = result.get("usage") or {}
        ct = usage.get("completion_tokens", 0) or 0
        model_ms = sum(
            float(rnd.get("latency_ms", 0) or 0) for rnd in result.get("model_rounds") or []
        )
        if model_ms > 0 and ct > 0:
            out[(case_id, mode)]["tok_s"].append(ct / (model_ms / 1000.0))
            out[(case_id, mode)]["latency_s"].append(model_ms / 1000.0)
    return dict(out)


def mean_std(values: list[float]) -> tuple[float | None, float | None]:
    n = len(values)
    if n == 0:
        return None, None
    mean = sum(values) / n
    if n < 2:
        return mean, None
    var = sum((x - mean) ** 2 for x in values) / (n - 1)
    return mean, math.sqrt(var)


# t(0.975, df) critical values for 95% CI (two-tailed), df = n - 1.
# Source: standard t-distribution table.
_T_CRIT_975 = {
    1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447,
    7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228, 11: 2.201, 12: 2.179,
    13: 2.160, 14: 2.145, 15: 2.131, 16: 2.120, 17: 2.110, 18: 2.101,
    19: 2.093, 20: 2.086, 21: 2.080, 22: 2.074, 23: 2.069, 24: 2.064,
    25: 2.060, 26: 2.056, 27: 2.052, 28: 2.048, 29: 2.045, 30: 2.042,
    40: 2.021, 50: 2.009, 60: 2.000, 80: 1.990, 100: 1.984,
    200: 1.972, 500: 1.965, 1000: 1.962,
}


def _t_crit_975(df: float) -> float:
    """Approximate t(0.975, df) critical value via table lookup + linear interpolation."""
    if df <= 1:
        return 12.706
    if df >= 1000:
        return 1.962
    # Find surrounding table entries
    keys = sorted(_T_CRIT_975.keys())
    if df in _T_CRIT_975:
        return _T_CRIT_975[df]
    for i in range(len(keys) - 1):
        k0, k1 = keys[i], keys[i + 1]
        if k0 < df < k1:
            t0, t1 = _T_CRIT_975[k0], _T_CRIT_975[k1]
            frac = (df - k0) / (k1 - k0)
            return t0 + frac * (t1 - t0)
    # df > largest table entry: use normal approximation
    return 1.96


def mean_std_ci(values: list[float]) -> tuple[float | None, float | None, float | None]:
    """Return (mean, std, ci95_half_width) for a list of values."""
    n = len(values)
    if n == 0:
        return None, None, None
    mean = sum(values) / n
    if n < 2:
        return mean, None, None
    var = sum((x - mean) ** 2 for x in values) / (n - 1)
    std = math.sqrt(var)
    if n < 3:
        return mean, std, None
    t_val = _t_crit_975(n - 1)
    ci = t_val * std / math.sqrt(n)
    return mean, std, ci


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="+", type=Path,
                        help="one or two results directories or files")
    parser.add_argument(
        "--alpha", type=float, default=0.05,
        help="significance threshold for p-value (default: 0.05)",
    )
    parser.add_argument(
        "--csv", action="store_true",
        help="print as CSV (machine-readable)",
    )
    parser.add_argument(
        "--json", action="store_true",
        help="print as JSON (machine-readable)",
    )
    args = parser.parse_args(argv)

    if len(args.paths) not in (1, 2):
        print("error: provide one or two result directories/files", file=sys.stderr)
        return 1

    groups = []
    for path in args.paths:
        records = []
        for p in expand_paths([path]):
            records.extend(load_records(p))
        groups.append(extract_metrics(records))

    if len(groups) == 1:
        # Single group: per-case stats with confidence intervals.
        metrics = groups[0]
        if not metrics:
            print("no completed records found", file=sys.stderr)
            return 1
        header = ["case_id", "mode", "n", "mean_tok_s", "std_tok_s", "ci95_tok_s",
                  "mean_lat_s", "std_lat_s", "ci95_lat_s"]
        rows = []
        for (case_id, mode) in sorted(metrics):
            m = metrics[(case_id, mode)]
            n = len(m["tok_s"])
            tok_mean, tok_std, tok_ci = mean_std_ci(m["tok_s"])
            lat_mean, lat_std, lat_ci = mean_std_ci(m["latency_s"])
            rows.append({
                "case_id": case_id,
                "mode": mode,
                "n": n,
                "mean_tok_s": round(tok_mean, 4) if tok_mean is not None else None,
                "std_tok_s": round(tok_std, 4) if tok_std is not None else None,
                "ci95_tok_s": round(tok_ci, 4) if tok_ci is not None else None,
                "mean_lat_s": round(lat_mean, 4) if lat_mean is not None else None,
                "std_lat_s": round(lat_std, 4) if lat_std is not None else None,
                "ci95_lat_s": round(lat_ci, 4) if lat_ci is not None else None,
            })
        if args.json:
            print(json.dumps({"groups": 1, "alpha": args.alpha, "rows": rows}, indent=2))
        elif args.csv:
            print(",".join(header))
            for row in rows:
                print(f"{row['case_id']},{row['mode']},{row['n']},"
                      f"{row['mean_tok_s']},{row['std_tok_s']},{row['ci95_tok_s']},"
                      f"{row['mean_lat_s']},{row['std_lat_s']},{row['ci95_lat_s']}")
        else:
            print_table([[r[k] for k in ["case_id","mode","n","mean_tok_s","std_tok_s","ci95_tok_s","mean_lat_s","std_lat_s","ci95_lat_s"]] for r in rows], header)
            print()
            print("Legend: n = number of completed runs; CI95 = 95% confidence interval.")
        return 0

    # Two groups: Welch's t-test per case.
    metrics_a, metrics_b = groups
    keys_a = set(metrics_a)
    keys_b = set(metrics_b)
    common = sorted(keys_a & keys_b)

    if not common:
        print("error: no common (case_id, mode) pairs between the two groups", file=sys.stderr)
        return 1

    header = ["case_id", "mode", "n_a", "n_b",
              f"mean_tok_s_a", f"mean_tok_s_b", "delta_tok_s %", "p_value", "significant"]
    rows = []
    json_rows = []
    significant_count = 0
    for case_id, mode in common:
        m_a = metrics_a[(case_id, mode)]
        m_b = metrics_b[(case_id, mode)]
        n_a = len(m_a["tok_s"])
        n_b = len(m_b["tok_s"])
        if n_a < 2 or n_b < 2:
            rows.append([
                case_id, mode, str(n_a), str(n_b),
                "—", "—", "—", "—", "insufficient data",
            ])
            json_rows.append({
                "case_id": case_id, "mode": mode, "n_a": n_a, "n_b": n_b,
                "mean_tok_s_a": None, "mean_tok_s_b": None,
                "delta_tok_s_percent": None, "p_value": None,
                "significant": False, "significant_reason": "insufficient data",
            })
            continue
        result = t_test_welch(m_a["tok_s"], m_b["tok_s"])
        mean_a = result["mean_a"]
        mean_b = result["mean_b"]
        p_val = result["p_value"]
        sig = result["significant"] and (p_val is not None and p_val < args.alpha)
        if sig:
            significant_count += 1
        delta_pct = None
        if mean_a and mean_b and mean_a != 0:
            delta_pct = round((mean_b - mean_a) / mean_a * 100, 2)
        rows.append([
            case_id, mode, str(n_a), str(n_b),
            str(mean_a) if mean_a is not None else "—",
            str(mean_b) if mean_b is not None else "—",
            f"{delta_pct}%" if delta_pct is not None else "—",
            str(p_val) if p_val is not None else "—",
            "YES" if sig else "no",
        ])
        json_rows.append({
            "case_id": case_id, "mode": mode, "n_a": n_a, "n_b": n_b,
            "mean_tok_s_a": mean_a, "mean_tok_s_b": mean_b,
            "delta_tok_s_percent": delta_pct,
            "p_value": p_val, "significant": sig,
        })

    if args.json:
        print(json.dumps({
            "groups": 2,
            "alpha": args.alpha,
            "common_cases": len(common),
            "significant_count": significant_count,
            "rows": json_rows,
        }, indent=2))
    elif args.csv:
        print(",".join(header))
        for row in rows:
            print(",".join(str(v) for v in row))
    else:
        print(f"Statistical significance (Welch's t-test, alpha={args.alpha}):")
        print(f"Common cases: {len(common)} | significant: {significant_count}")
        print()
        print_table(rows, header)
        print()
        print("Legend: n = completed runs per group; delta % = (B − A) / A × 100 on tok/s;")
        print("  significant = p < alpha (Welch's t-test, unequal variances).")

    return 0


def print_table(rows: list[list[str]], header: list[str]) -> None:
    widths = [max(len(str(x[i])) for x in [header] + rows) for i in range(len(header))]

    def fmt(row):
        return " | ".join(str(v).ljust(w) for v, w in zip(row, widths))

    print(fmt(header))
    print("-+-".join("-" * w for w in widths))
    for row in rows:
        print(fmt(row))


if __name__ == "__main__":
    raise SystemExit(main())
