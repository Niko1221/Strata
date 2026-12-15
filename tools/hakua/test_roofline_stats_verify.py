"""Unit tests for roofline_stats_verify.py (SciPy stats + Lean 4 certificate)."""
from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from roofline_stats_verify import (
    compare_paired_ab,
    emit_lean_empirical_certificate,
    find_lean_exe,
    summarize_arm,
    verify_lean_file,
)


class RooflineStatsVerifyTests(unittest.TestCase):
    """Verify SciPy statistical calculations and Lean 4 certificate emission."""

    def test_summarize_arm_and_eta_ci(self) -> None:
        lats = [6.65, 6.68, 6.70, 6.64, 6.67]
        s = summarize_arm("baseline", lats, t_min_ms=3.390)
        self.assertEqual(s.n, 5)
        self.assertGreater(s.mean_tok_s, 148.0)
        self.assertLess(s.mean_tok_s, 152.0)
        self.assertLessEqual(s.eta_roof_ci95_low, s.eta_roof_mean)
        self.assertLessEqual(s.eta_roof_mean, s.eta_roof_ci95_high)
        self.assertLessEqual(s.eta_roof_ci95_high, 1.0)

    def test_paired_ab_significance_and_lean_certificate(self) -> None:
        base = [6.66, 6.68, 6.70, 6.65, 6.67]
        opt = [5.02, 5.05, 5.01, 4.99, 5.03]
        ab = compare_paired_ab(base, opt)
        self.assertTrue(ab.all_runs_improved)
        self.assertGreater(ab.speedup_mean, 1.30)
        self.assertLess(ab.paired_t_pvalue, 0.001)
        self.assertGreater(ab.hedges_g, 5.0)

        with tempfile.TemporaryDirectory() as tmp:
            lean_file = Path(tmp) / "EmpiricalCertificate.lean"
            emit_lean_empirical_certificate(
                lean_file,
                t_min_us=3390,
                base_us=[int(round(x * 1000)) for x in base],
                opt_us=[int(round(x * 1000)) for x in opt],
            )
            if find_lean_exe():
                ok, out = verify_lean_file(lean_file)
                self.assertTrue(ok, f"Lean verification failed: {out}")


if __name__ == "__main__":
    unittest.main()
