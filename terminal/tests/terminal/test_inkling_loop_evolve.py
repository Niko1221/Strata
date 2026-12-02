"""Unit tests for Inkling-2-Mini Cyber/Unbound catalog support and ShinkaEvolve loop entropy optimizer."""

from __future__ import annotations

from pathlib import Path
import sys
import unittest

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT / "terminal"))
sys.path.insert(0, str(REPO_ROOT))

from strata_control import inkling_family, inkling_fit, models  # noqa: E402
from tools.evolution.inkling_loop_evolve import (  # noqa: E402
    InklingLoopGenome,
    build_trajectory_suite,
    evaluate_genome,
    run_inkling_loop_evolution,
)


class TestInklingCyberAndUnboundCatalog(unittest.TestCase):
    def test_cyber_and_unbound_builds_in_order(self) -> None:
        for build in (
            "Unbound-v3.1-IQ3_S",
            "Unbound-v3.1-IQ3_XXS",
            "Unbound-v3.1-Q2_K_XL",
            "Unbound-v3.1-IQ2_S",
            "Cyber-AP-Q3_K_XL",
            "Cyber-IQ4_NL",
            "Cyber-Q6_K",
            "Cyber-Q8_0",
        ):
            self.assertIn(build, inkling_fit.BUILDS)
            self.assertIn(build, inkling_fit.ORDER)
            fname = inkling_fit.BUILDS[build]["file"]
            self.assertIn(fname, inkling_family.FILES)
            size, sha = inkling_family.FILES[fname]
            self.assertGreater(size, 9_000_000_000)
            self.assertEqual(len(sha), 64)

    def test_cyber_sources_and_local_import_mapping(self) -> None:
        for fname, build in (
            ("Inkling-2-Mini-Cyber-AP-Q3_K_XL.gguf", "Cyber-AP-Q3_K_XL"),
            ("Inkling-2-Mini-Cyber-IQ4_NL.gguf", "Cyber-IQ4_NL"),
            ("Inkling-2-Mini-Cyber-Q6_K.gguf", "Cyber-Q6_K"),
            ("Inkling-2-Mini-Cyber-Q8_0.gguf", "Cyber-Q8_0"),
        ):
            self.assertEqual(inkling_family.cyber_build_for_file(fname), build)
            srcs = inkling_family.sources_for(fname)
            self.assertTrue(any(inkling_family.CYBER_REPO in s.get("base", "") for s in srcs))
            size, _sha = inkling_family.CYBER_FILES[fname]
            self.assertEqual(models._inkling_build_for_bytes(size, fname), build)


class TestInklingLoopEvolution(unittest.TestCase):
    def test_baseline_zero_normal_false_interventions(self) -> None:
        suite = build_trajectory_suite(seed=7, n_per_kind=8)
        metrics = evaluate_genome(InklingLoopGenome(), suite)
        self.assertEqual(metrics.false_intervention_rate, 0.0)
        self.assertEqual(metrics.prefill_overhead_pct, 0.0)
        self.assertTrue(metrics.hard_gates_passed)
        self.assertGreater(metrics.collapse_recovery_rate, 0.9)

    def test_shinka_inspired_evolution_holdout_certified(self) -> None:
        result = run_inkling_loop_evolution(generations=12, num_islands=2, seed=12345)
        self.assertEqual(result["engine_kind"], "shinka_inspired_builtin")
        self.assertFalse(result["auto_adopted_into_default_inference"])
        self.assertTrue(result["holdout_certified"])
        holdout = result["winner"]["holdout"]
        self.assertEqual(holdout["false_intervention_rate"], 0.0)
        self.assertEqual(holdout["prefill_overhead_pct"], 0.0)
        self.assertGreater(holdout["effective_toks_gain_pct"], 0.0)
        self.assertIn("h_floor=", result["winner"]["loop_guard_spec"])


if __name__ == "__main__":
    unittest.main()
