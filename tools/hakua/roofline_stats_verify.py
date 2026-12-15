"""SciPy statistical analysis + Lean 4 empirical certificate verifier for Roofline A/B runs.

Computes:
  - Single-arm descriptive stats (mean, median, std, IQR, 95% t-CI, eta_roof CI)
  - Paired A/B tests (paired t-test, Wilcoxon signed-rank, Hedges' g, speedup CI)
  - Automatic Lean 4 empirical certificate generation + machine verification via lean.exe
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
import logging
import math
import os
from pathlib import Path
import shutil
import subprocess
from typing import Any

import numpy as np
from scipy import stats

LOGGER = logging.getLogger("roofline_stats_verify")


@dataclass(frozen=True)
class ArmSummary:
    """Descriptive statistics and 95% confidence interval for one benchmark arm."""

    name: str
    n: int
    mean_ms: float
    median_ms: float
    std_ms: float
    iqr_ms: float
    ci95_low_ms: float
    ci95_high_ms: float
    mean_tok_s: float
    t_min_ms: float
    eta_roof_mean: float
    eta_roof_ci95_low: float
    eta_roof_ci95_high: float


@dataclass(frozen=True)
class PairedABResult:
    """Paired statistical comparison between baseline and optimized arms."""

    n: int
    delta_mean_ms: float
    delta_median_ms: float
    speedup_mean: float
    speedup_ci95_low: float
    speedup_ci95_high: float
    paired_t_stat: float
    paired_t_pvalue: float
    wilcoxon_stat: float | None
    wilcoxon_pvalue: float | None
    hedges_g: float
    all_runs_improved: bool


def summarize_arm(name: str, latencies_ms: list[float], t_min_ms: float) -> ArmSummary:
    """Compute SciPy descriptive statistics and 95% t-CI for per-token latencies."""
    arr = np.asarray(latencies_ms, dtype=np.float64)
    n = int(arr.size)
    if n < 2:
        raise ValueError("At least 2 runs are required for confidence intervals.")
    if t_min_ms <= 0.0 or np.any(arr <= 0.0):
        raise ValueError("Latencies and t_min_ms must be strictly positive.")

    mean_ms = float(np.mean(arr))
    median_ms = float(np.median(arr))
    std_ms = float(np.std(arr, ddof=1))
    q75, q25 = np.percentile(arr, [75, 25])
    iqr_ms = float(q75 - q25)
    se = std_ms / math.sqrt(n)
    if se > 0.0:
        ci_lo, ci_hi = stats.t.interval(0.95, df=n - 1, loc=mean_ms, scale=se)
        ci_lo_f, ci_hi_f = float(ci_lo), float(ci_hi)
    else:
        ci_lo_f, ci_hi_f = mean_ms, mean_ms

    # Higher latency => lower eta_roof, so CI bounds invert cleanly
    eta_mean = t_min_ms / mean_ms
    eta_lo = t_min_ms / ci_hi_f if ci_hi_f > 0.0 else eta_mean
    eta_hi = t_min_ms / ci_lo_f if ci_lo_f > 0.0 else eta_mean

    return ArmSummary(
        name=name,
        n=n,
        mean_ms=round(mean_ms, 4),
        median_ms=round(median_ms, 4),
        std_ms=round(std_ms, 4),
        iqr_ms=round(iqr_ms, 4),
        ci95_low_ms=round(ci_lo_f, 4),
        ci95_high_ms=round(ci_hi_f, 4),
        mean_tok_s=round(1000.0 / mean_ms, 2),
        t_min_ms=round(t_min_ms, 4),
        eta_roof_mean=round(eta_mean, 4),
        eta_roof_ci95_low=round(eta_lo, 4),
        eta_roof_ci95_high=round(eta_hi, 4),
    )


def compare_paired_ab(base_ms: list[float], opt_ms: list[float]) -> PairedABResult:
    """Run SciPy paired t-test, Wilcoxon signed-rank, Hedges' g, and speedup CI."""
    b = np.asarray(base_ms, dtype=np.float64)
    o = np.asarray(opt_ms, dtype=np.float64)
    if b.size != o.size or b.size < 2:
        raise ValueError("Paired A/B arms must have equal length >= 2.")
    n = int(b.size)
    diff = b - o  # positive => opt is faster (lower latency)
    delta_mean = float(np.mean(diff))
    delta_med = float(np.median(diff))

    t_res = stats.ttest_rel(b, o)
    t_stat = float(t_res.statistic) if np.isfinite(t_res.statistic) else 0.0
    t_p = float(t_res.pvalue) if np.isfinite(t_res.pvalue) else 1.0

    w_stat: float | None = None
    w_p: float | None = None
    if np.any(diff != 0.0):
        w_res = stats.wilcoxon(b, o, zero_method="wilcox")
        w_stat = float(w_res.statistic)
        w_p = float(w_res.pvalue)

    sd_diff = float(np.std(diff, ddof=1))
    # Small-sample bias-corrected Hedges' g (paired)
    j_corr = 1.0 - (3.0 / (4.0 * (n - 1) - 1.0)) if n > 2 else 1.0
    hedges_g = (delta_mean / sd_diff) * j_corr if sd_diff > 0.0 else 0.0

    ratios = b / o
    sp_mean = float(np.mean(ratios))
    sp_se = float(np.std(ratios, ddof=1)) / math.sqrt(n)
    if sp_se > 0.0:
        sp_lo, sp_hi = stats.t.interval(0.95, df=n - 1, loc=sp_mean, scale=sp_se)
        sp_lo_f, sp_hi_f = float(sp_lo), float(sp_hi)
    else:
        sp_lo_f, sp_hi_f = sp_mean, sp_mean

    return PairedABResult(
        n=n,
        delta_mean_ms=round(delta_mean, 4),
        delta_median_ms=round(delta_med, 4),
        speedup_mean=round(sp_mean, 4),
        speedup_ci95_low=round(sp_lo_f, 4),
        speedup_ci95_high=round(sp_hi_f, 4),
        paired_t_stat=round(t_stat, 4),
        paired_t_pvalue=round(t_p, 6),
        wilcoxon_stat=round(w_stat, 4) if w_stat is not None else None,
        wilcoxon_pvalue=round(w_p, 6) if w_p is not None else None,
        hedges_g=round(hedges_g, 4),
        all_runs_improved=bool(np.all(o < b)),
    )


def find_lean_exe() -> str | None:
    """Locate lean.exe from PATH or ~/.elan/bin."""
    in_path = shutil.which("lean")
    if in_path:
        return in_path
    elan = Path(os.environ.get("USERPROFILE", "")) / ".elan" / "bin" / "lean.exe"
    return str(elan) if elan.is_file() else None


def emit_lean_empirical_certificate(
    out_lean: Path,
    t_min_us: int,
    base_us: list[int],
    opt_us: list[int] | None = None,
) -> Path:
    """Emit a self-contained Lean 4 empirical certificate for the observed runs."""
    base_lit = "[" + ", ".join(str(x) for x in base_us) + "]"
    lines = [
        "/-! Auto-generated Lean 4 empirical Roofline & A/B certificate (zero sorry). -/",
        "namespace EmpiricalCertificate",
        "",
        "def listSum : List Nat → Nat",
        "  | [] => 0",
        "  | x :: xs => x + listSum xs",
        "",
        f"def tMinUs : Nat := {t_min_us}",
        f"def baseRunsUs : List Nat := {base_lit}",
        "",
        "theorem base_all_runs_ge_roofline_floor :",
        "    ∀ x ∈ baseRunsUs, tMinUs ≤ x := by",
        "  decide",
        "",
        "theorem base_mean_ge_roofline_floor :",
        "    baseRunsUs.length * tMinUs ≤ listSum baseRunsUs := by",
        "  decide",
        "",
    ]
    if opt_us is not None:
        opt_lit = "[" + ", ".join(str(x) for x in opt_us) + "]"
        lines.extend(
            [
                f"def optRunsUs : List Nat := {opt_lit}",
                "",
                "theorem opt_all_runs_ge_roofline_floor :",
                "    ∀ x ∈ optRunsUs, tMinUs ≤ x := by",
                "  decide",
                "",
                "theorem opt_strictly_faster_mean_than_base :",
                "    listSum optRunsUs < listSum baseRunsUs := by",
                "  decide",
                "",
            ]
        )
    lines.extend(
        [
            "end EmpiricalCertificate",
            "#print axioms EmpiricalCertificate.base_all_runs_ge_roofline_floor",
            "#print axioms EmpiricalCertificate.base_mean_ge_roofline_floor",
        ]
    )
    if opt_us is not None:
        lines.extend(
            [
                "#print axioms EmpiricalCertificate.opt_all_runs_ge_roofline_floor",
                "#print axioms EmpiricalCertificate.opt_strictly_faster_mean_than_base",
            ]
        )
    out_lean.parent.mkdir(parents=True, exist_ok=True)
    out_lean.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_lean


def verify_lean_file(lean_path: Path) -> tuple[bool, str]:
    """Run lean.exe on a .lean file and return (ok, output)."""
    lean_bin = find_lean_exe()
    if not lean_bin:
        return False, "lean executable not found"
    proc = subprocess.run(
        [lean_bin, str(lean_path)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=60,
    )
    output = f"{proc.stdout}\n{proc.stderr}".strip()
    return proc.returncode == 0, output


def _extract_latencies_ms(summary_json: Path) -> list[float]:
    data = json.loads(summary_json.read_text(encoding="utf-8"))
    runs = data.get("runs") or []
    lats: list[float] = []
    for r in runs:
        tps = r.get("decode_tok_s")
        if isinstance(tps, (int, float)) and tps > 0:
            lats.append(1000.0 / float(tps))
    return lats


def main() -> int:
    """CLI entry point."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-json", type=Path, required=True)
    parser.add_argument("--opt-json", type=Path, default=None)
    parser.add_argument("--t-min-ms", type=float, default=3.390)
    parser.add_argument("--out-json", type=Path, required=True)
    parser.add_argument("--emit-lean", type=Path, default=None)
    args = parser.parse_args()

    base_lats = _extract_latencies_ms(args.base_json)
    base_summary = summarize_arm("baseline", base_lats, args.t_min_ms)
    report: dict[str, Any] = {"baseline": asdict(base_summary)}

    opt_lats: list[float] | None = None
    if args.opt_json:
        opt_lats = _extract_latencies_ms(args.opt_json)
        opt_summary = summarize_arm("optimized", opt_lats, args.t_min_ms)
        ab = compare_paired_ab(base_lats, opt_lats)
        report["optimized"] = asdict(opt_summary)
        report["paired_ab"] = asdict(ab)

    if args.emit_lean:
        t_min_us = max(1, int(round(args.t_min_ms * 1000.0)))
        base_us = [max(1, int(round(x * 1000.0))) for x in base_lats]
        opt_us = [max(1, int(round(x * 1000.0))) for x in opt_lats] if opt_lats else None
        emit_lean_empirical_certificate(args.emit_lean, t_min_us, base_us, opt_us)
        ok, out = verify_lean_file(args.emit_lean)
        report["lean_certificate"] = {"path": str(args.emit_lean), "verified": ok, "output": out}
        if not ok:
            LOGGER.error("Lean verification failed:\n%s", out)
            args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
            return 1
        LOGGER.info("Lean empirical certificate verified: %s", args.emit_lean)

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    LOGGER.info("Statistical verification report written to %s", args.out_json)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
