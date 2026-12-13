"""Independent, CPU-only checks of the RecGen bounds."""
from decimal import Decimal
from fractions import Fraction
import json
from pathlib import Path
import subprocess
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import photon_recgen as recgen  # noqa: E402


class RecGenTests(unittest.TestCase):
    def test_scaled_residuals_and_partial_window(self):
        report = recgen.audit([".01", ".02", ".01"], period=2, sensitivity=2, eta=".01", epsilon=".09")
        self.assertEqual(report["trace_peak_bound"], "0.07")
        self.assertEqual(report["uniform_peak_bound"], "0.09")
        self.assertEqual(report["allowed_period_under_cap"], 2)
        self.assertTrue(report["period_within_budget"])
        self.assertEqual(report["cap_source"], "sample_maximum")

    def test_invalid_inputs(self):
        for k in (0, -1, 1.5, True):
            with self.subTest(period=k), self.assertRaises(ValueError):
                recgen.audit([0], period=k, epsilon=1)
        with self.assertRaises(ValueError):
            recgen.audit([], period=1, epsilon=1)
        with self.assertRaisesRegex(ValueError, "below"):
            recgen.audit([".4"], period=1, epsilon=1, residual_cap=".3")
        for key in ("epsilon", "eta", "gain", "sensitivity", "residual_cap", "residuals"):
            for raw in ("-0.0001", "Infinity", float("inf"), "NaN", True):
                args = {"epsilon": "1", "period": 2, "residuals": [0]}
                args[key] = [raw] if key == "residuals" else raw
                with self.subTest(key=key, raw=raw), self.assertRaises(ValueError):
                    recgen.audit(**args)

    def test_initial_error_counts_even_for_contracting_steps(self):
        result = recgen.audit([0, 0], period=1, gain=0, eta="1.01", epsilon="1")
        self.assertEqual(result["allowed_period_under_cap"], 0)
        self.assertFalse(result["period_within_budget"])
        self.assertEqual(result["trace_peak_bound"], "1.01")

    def test_zero_residual_still_propagates_initial_error(self):
        for gain, eta, expected in [(1, "1", "unbounded"), (2, "0", "unbounded"), (2, ".25", 2)]:
            with self.subTest(gain=gain, eta=eta):
                r = recgen.audit([0], period=2, gain=gain, eta=eta, epsilon=1)
                self.assertEqual(r["allowed_period_under_cap"], expected)

    def test_expanding_gain(self):
        r = recgen.audit([".01"] * 4, period=3, gain=2, eta=".01", epsilon=".07")
        self.assertEqual(r["trace_peak_bound"], "0.15")
        self.assertEqual(r["uniform_peak_bound"], "0.15")
        self.assertEqual(r["allowed_period_under_cap"], 2)
        self.assertFalse(r["period_within_budget"])

    def test_contracting_gain(self):
        for epsilon, expected in [(".2", "unbounded"), (".175", 3), (".09", 0)]:
            with self.subTest(epsilon=epsilon):
                r = recgen.audit([".1"], gain=".5", period=4, epsilon=epsilon)
                self.assertEqual(r["allowed_period_under_cap"], expected)

    def test_decimal_threshold(self):
        r = recgen.audit([".1"], period=3, epsilon=".299999999999999999999999999999999")
        self.assertEqual(r["allowed_period_under_cap"], 2)
        self.assertFalse(r["period_within_budget"])

    def test_rounding_never_understates_rational_reference(self):
        gain = "1.000000000000000003"
        sample = "0.1000000000000000001"
        exact = Fraction(0)
        for _ in range(131):
            exact = Fraction(gain) * exact + Fraction(sample)
        report = recgen.audit([sample] * 131, period=131, gain=gain, epsilon=100)
        for field in ("trace_peak_bound", "uniform_peak_bound"):
            self.assertGreaterEqual(Fraction(report[field]), exact)

    def test_cli(self):
        proc = subprocess.run(
            [sys.executable, "-B", recgen.__file__, "-K", "3", "--epsilon", ".12",
             "--residual-cap", ".04", ".01", ".02", ".01", ".02"],
            check=True, capture_output=True, text=True, timeout=30,
        )
        report = json.loads(proc.stdout)
        self.assertEqual(report["cap_source"], "supplied")
        self.assertEqual(Decimal(report["trace_peak_bound"]), Decimal(".04"))
        self.assertEqual(report["allowed_period_under_cap"], 3)


if __name__ == "__main__":
    unittest.main()
