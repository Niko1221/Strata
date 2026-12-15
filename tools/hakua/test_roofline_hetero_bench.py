"""Unit tests for roofline_hetero_bench.py."""
from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from roofline_hetero_bench import (
    DEFAULT_RIG,
    build_nsight_commands,
    compute_hetero_roofline,
)


class RooflineHeteroBenchTests(unittest.TestCase):
    """Verify heterogeneous Roofline equations and invariants."""

    def test_sequential_bound_exceeds_naive_parallel_sum(self) -> None:
        res = compute_hetero_roofline(DEFAULT_RIG, bits_per_weight=4.5, r_observed_tok_s=150.0)
        self.assertGreater(res.t_min_ms, res.t_naive_parallel_ms)
        self.assertLess(res.r_upper_tok_s, res.r_naive_tok_s)
        self.assertIsNotNone(res.eta_roof)
        assert res.eta_roof is not None
        self.assertGreater(res.eta_roof, 0.0)
        self.assertLessEqual(res.eta_roof, 1.0)

    def test_speculative_decoding_monotone_in_alpha(self) -> None:
        base = compute_hetero_roofline(DEFAULT_RIG, bits_per_weight=3.3, expected_accepted_tokens=1.0)
        spec = compute_hetero_roofline(DEFAULT_RIG, bits_per_weight=3.3, expected_accepted_tokens=2.85)
        self.assertAlmostEqual(base.t_min_ms, spec.t_min_ms, places=9)
        self.assertGreater(spec.r_upper_tok_s, base.r_upper_tok_s)
        self.assertAlmostEqual(
            spec.effective_bytes_per_token_gb * 2.85,
            base.effective_bytes_per_token_gb,
            places=9,
        )

    def test_ple_and_comm_increase_lower_bound(self) -> None:
        no_io = compute_hetero_roofline(DEFAULT_RIG, t_comm_ms=0.0, t_ple_ms=0.0)
        with_io = compute_hetero_roofline(DEFAULT_RIG, t_comm_ms=0.069, t_ple_ms=1.25)
        self.assertAlmostEqual(with_io.t_min_ms - no_io.t_min_ms, 1.319, places=6)

    def test_nsight_commands_generated(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cmds = build_nsight_commands("strata.exe", ["--gpu", "0,1"], Path(tmp))
            self.assertIn("nsys_timeline", cmds)
            self.assertIn("ncu_roofline", cmds)
            self.assertIn("--set", cmds["ncu_roofline"])


if __name__ == "__main__":
    unittest.main()
