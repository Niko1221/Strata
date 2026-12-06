"""The tier picker: arithmetic that has to agree with the measured logs."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

TERMINAL = Path(__file__).resolve().parents[2]
if str(TERMINAL) not in sys.path:
    sys.path.insert(0, str(TERMINAL))

from strata_control import model_tiers as mt  # noqa: E402


class CalibrationTest(unittest.TestCase):
    def test_the_measured_run_is_reproduced(self):
        # 37.6 GB MoE, 0.8 GB arena -> the log's 5.5-6.7 tok/s
        tps = mt.predict_tps(0.8, mt.CATALOG[0])
        self.assertGreaterEqual(tps, 5.5)
        self.assertLessEqual(tps, 6.7)

    def test_a_resident_model_is_gpu_bound(self):
        m = mt.ModelSpec("x", 10.0, 9.0, 0.35)
        self.assertAlmostEqual(mt.predict_tps(9.0, m), 1 / mt.GPU_FLOOR_S, places=6)

    def test_more_arena_is_never_slower(self):
        m = mt.CATALOG[3]
        speeds = [mt.predict_tps(a, m) for a in (0.0, 1.0, 3.0, 6.0, 9.0)]
        self.assertEqual(speeds, sorted(speeds))


class ArenaTest(unittest.TestCase):
    def test_context_is_paid_for_out_of_the_cap(self):
        small = mt.arena_for(17.18, 7.9, 32768, base_gb=2.5)
        large = mt.arena_for(17.18, 7.9, 131072, base_gb=2.5)
        self.assertGreater(small, large)
        self.assertAlmostEqual(small - large, (131072 - 32768) / 1000 * 0.0164, places=3)

    def test_no_cap_keeps_the_macos_floor(self):
        self.assertAlmostEqual(mt.arena_for(17.18, None, 0, base_gb=2.5), 17.18 - 7.0 - 2.5, places=2)

    def test_arena_never_goes_negative(self):
        self.assertEqual(mt.arena_for(16.0, 4.0, 131072, base_gb=2.5), 0.0)


class RankTest(unittest.TestCase):
    def test_a_smaller_moe_is_faster_under_the_same_cap(self):
        tiers = mt.rank(17.18, 7.9, 131072)
        self.assertEqual(tiers[0].model.name, "Qwen3-30B-A3B UD-IQ2_M")
        self.assertEqual(tiers[-1].model.name, "Qwen3.8-Flash-Next Q2_0")

    def test_the_small_model_clears_seven_tps_at_128k_inside_7_9(self):
        t = next(t for t in mt.rank(17.18, 7.9, 131072) if t.model.name.startswith("Qwen3-30B"))
        self.assertGreaterEqual(t.expected_tps, 7.0)

    def test_best_prefers_the_strongest_that_clears_the_bar(self):
        t = mt.best(17.18, 7.9, 131072, min_tps=7.0)
        self.assertIsNotNone(t)
        self.assertGreaterEqual(t.expected_tps, 7.0)
        # the 37.6 GB model is strongest but misses the bar at this cap
        self.assertNotEqual(t.model.name, "Qwen3.8-Flash-Next Q2_0")

    def test_best_falls_back_to_the_fastest(self):
        t = mt.best(8.0, 1.0, 131072, min_tps=99.0)
        self.assertIsNotNone(t)
        self.assertEqual(t.model.name, "Qwen3-30B-A3B UD-IQ2_M")


if __name__ == "__main__":
    unittest.main()
