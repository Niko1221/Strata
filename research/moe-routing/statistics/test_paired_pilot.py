"""CPU-only regression tests for the fixed pilot and synthetic checks."""
from fractions import Fraction as F
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paired_pilot as a  # noqa: E402


class Limits(unittest.TestCase):
    def test_synthetic_probes_are_not_paired_model_observations(self):
        r = a.evidence()
        checks = r["synthetic_checks"]
        self.assertEqual((checks["router_processes"], checks["combine_processes"]), (6, 8))
        self.assertEqual(checks["paired_model_tasks_contributed"], 0)
        self.assertEqual(r["pilot"]["planned_trials"], 54)
        ci = F(r["pilot"]["unadjusted_continuous_median_interval_coverage"])
        self.assertEqual(ci, 1 - F(8096, 2**18))

    def test_ties_and_small_samples(self):
        self.assertEqual(a.exact_p(0, 0), 1)
        self.assertEqual(a.exact_p(4, 4), 1)
        self.assertEqual(a.exact_p(5, 0), F(1, 16))
        self.assertEqual(a.exact_p(0, 6), F(1, 32))
        self.assertIsNone(a.min_wins(5, 9))
        self.assertEqual(a.min_wins(6, 9), 6)
        self.assertIsNone(a.min_wins(8, 1))
        self.assertEqual(a.min_wins(9, 1), 9)

    def test_first_cutoff_and_direction(self):
        self.assertEqual(a.exact_p(15, 3), F(1976, 2**18))
        self.assertEqual(a.exact_p(16, 2), F(344, 2**18))
        self.assertEqual(a.min_wins(18, 1), 16)
        self.assertEqual(a.min_wins(18, 4), 15)
        self.assertEqual(a.chance(18, F(1, 2)), F(172, 2**18))

    def test_holm_requires_all_contrasts_and_prefix_max(self):
        with self.assertRaises(ValueError):
            a.adjust({"one": F(1, 10)})
        p = {i: F(1, 1000) if i < 5 else F(1, 5) for i in range(9)}
        adjusted = a.adjust(p)
        self.assertEqual(list(adjusted.values()), [F(9, 1000)] * 5 + [F(4, 5)] * 4)

    def test_pair_by_task_reject_partial_or_failed_results(self):
        tasks = {str(i): {"expected": "ok"} for i in range(18)}
        # Pure fixtures. Reverse task order in one arm and make only six
        # answers discordant. Identical step times are all ties.
        rows = [dict(task=i, arm=arm, status="ok", wall_ns=60 - j, decode_ns=20, decode_steps=2,
                     output="ok" if arm != "k8" or int(i) < 12 else "bad")
                for j, arm in enumerate(a.ARMS) for i in (reversed(tasks) if j == 1 else tasks)]
        report = a.compare(tasks, rows)
        self.assertEqual(report["k16_vs_k8.success"]["wins"], 6)
        self.assertEqual(report["k16_vs_k8.success"]["p_exact"], "1/32")
        self.assertEqual(report["k16_vs_k8.step_ns"]["ties"], 18)
        self.assertEqual(report["k16_alpha_vs_k8.wall_ns"]["median_delta_ns"], "-2")
        for malformed in (rows[:-1], rows[:-1] + [rows[0]], [dict(rows[0], status="timeout"), *rows[1:]]):
            with self.assertRaises(ValueError):
                a.compare(tasks, malformed)

    def test_ok_without_visible_output_is_not_a_timing_observation(self):
        tasks = {str(i): {"expected": "ok"} for i in range(18)}
        rows = [dict(task=i, arm=arm, status="ok", wall_ns=60, decode_ns=20, decode_steps=2, output="ok")
                for arm in a.ARMS for i in tasks]
        for empty in ("", " ", "\t\r\n", "\u3000"):
            with self.subTest(output=repr(empty)), self.assertRaises(ValueError):
                a.compare(tasks, [dict(rows[0], output=empty), *rows[1:]])


if __name__ == "__main__":
    unittest.main()
