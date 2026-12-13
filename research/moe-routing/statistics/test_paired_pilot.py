"""CPU-only regression tests for the fixed pilot and synthetic checks."""
from fractions import Fraction as F
from itertools import permutations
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

    def test_fwer_when_family_size_follows_availability(self):
        audit = a.family_size_example()
        self.assertEqual(audit["points"], 180)
        self.assertEqual(audit["all_marginals_superuniform"], True)
        self.assertEqual(audit["fixed_9"], {"any_rejection": 6, "fwer": "1/30"})
        self.assertEqual(audit["shrink_on_failure"], {"any_rejection": 15, "fwer": "1/12"})
        self.assertGreater(F(audit["shrink_on_failure"]["fwer"]), a.ALPHA)
        self.assertEqual(audit["two_families_at_5_percent"]["fwer"], "1/12")

    def test_pair_by_task_reject_missing_duplicate_or_unknown_status(self):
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
        for malformed in (rows[:-1], rows[:-1] + [rows[0]], [dict(rows[0], status="skipped"), *rows[1:]]):
            with self.assertRaises(ValueError):
                a.compare(tasks, malformed)

    def test_failure_scores_incorrect_without_timing_or_reducing_holm_family(self):
        tasks = {str(i): {"expected": "ok"} for i in range(18)}
        rows = [dict(task=i, arm=arm, status="ok", wall_ns=60, decode_ns=20, decode_steps=2,
                     output="bad" if arm == "k8" and 1 <= int(i) <= 8 else "ok")
                for arm in a.ARMS for i in tasks]
        failures = [dict(task="0", arm="k8", status=s) for s in ("error", "timeout", "truncated")]
        failures += [dict(rows[0], status="truncated")]  # even a matching prefix is a failure
        failures += [dict(rows[0], output=s) for s in ("", " ", "\t\r\n", "\u3000")]
        for failed in failures:
            with self.subTest(failed=failed):
                trials = [failed, *rows[1:]]
                report = a.compare(tasks, trials)
                self.assertEqual(len(report), 9)
                self.assertEqual(report["k16_vs_k8.success"]["wins"], 9)
                self.assertEqual(report["k16_vs_k8.success"]["p_holm"], "9/256")
                for key, data in report.items():
                    if not key.endswith(".success"):
                        self.assertEqual(data, {"tested": False, "p_exact": None, "p_for_holm": "1", "p_holm": "1"})
                plan = {"spec": {"repeats": 1, "synthetic": False}, "plan_sha256": "fixture"}
                original = a.moe_eval.score(plan, tasks, trials, [])
                self.assertEqual(original["failed_attempts"], 1)
                a.cross_check(report, original)
                report["k16_vs_k8.success"]["wins"] = 10
                with self.assertRaises(ValueError):
                    a.cross_check(report, original)

    def test_signs_and_median_can_disagree(self):
        tasks = {str(i): {"expected": "ok"} for i in range(18)}
        rows = [dict(task=i, arm=arm, status="ok", output="ok", decode_ns=10, decode_steps=1,
                     wall_ns=200 if arm == "k8" else (100 if int(i) < 9 else 201))
                for arm in a.ARMS for i in tasks]
        result = a.compare(tasks, rows)["k16_vs_k8.wall_ns"]
        self.assertEqual((result["median_delta_ns"], result["p_exact"]), ("-99/2", "1"))

    def test_conditional_assignments_preserve_all_six_orders(self):
        # With a pure period effect a faster second slot is equally often an
        # advantage for each arm in every position of the third treatment.
        tasks, rows = {}, []
        for i, order in enumerate(list(permutations(a.ARMS)) * 3):
            tasks[i] = {"expected": "ok"}
            for j, arm in enumerate(order):
                rows.append(dict(task=i, arm=arm, status="ok", wall_ns=100 - j, decode_ns=10,
                                 decode_steps=1, output="bad" if arm == "k8" else "ok"))
        report = a.conditional_tests(tasks, rows, a.compare(tasks, rows))
        self.assertEqual(report["k16_vs_k8.wall_ns"]["p_conditional"], "1")
        self.assertEqual(report["k16_vs_k8.success"]["assignments"], 8000)
        self.assertEqual(report["k16_vs_k8.success"]["p_conditional"], "1/4000")
        self.assertEqual(report["k16_vs_k8.success"]["extreme"], 2)
        self.assertEqual(report["k16_vs_k8.success"]["p_holm"], "9/4000")
        blocks = {i: i // 6 for i in tasks}
        fixed = a.conditional_tests(tasks, rows, a.compare(tasks, rows), blocks=blocks)
        self.assertEqual(fixed["k16_vs_k8.success"]["assignments"], 512)
        self.assertEqual(fixed["k16_vs_k8.success"]["extreme"], 2)
        self.assertEqual(fixed["k16_vs_k8.success"]["p_conditional"], "1/256")
        self.assertEqual(fixed["k16_vs_k8.success"]["p_holm"], "9/256")
        self.assertEqual(fixed["k16_vs_k8.wall_ns"]["extreme"], 512)
        bad = blocks.copy()
        bad[0], bad[7] = bad[7], bad[0]
        with self.assertRaises(ValueError):
            a.conditional_tests(tasks, rows, a.compare(tasks, rows), blocks=bad)
        rows[0]["status"] = "truncated"
        report = a.conditional_tests(tasks, rows, a.compare(tasks, rows))
        self.assertFalse(report["k16_vs_k8.wall_ns"]["tested"])
        self.assertIsNone(report["k16_vs_k8.wall_ns"]["p_conditional"])
        rows[0], rows[1] = rows[1], rows[0]
        with self.assertRaises(ValueError):
            a.conditional_tests(tasks, rows, a.compare(tasks, rows))

    def test_block_assignment_uses_initial_shuffle_not_execution_order(self):
        spec = dict(synthetic=True, engine_sha256={arm: str(j) * 64 for j, arm in enumerate(a.ARMS)},
                    gguf_sha256={"trunk": "4" * 64, "ple": "5" * 64}, alpha="fixed", hardware="synthetic",
                    shared_settings="fixture", cap=96, repeats=1, timeout_ns=120_000_000_000,
                    seed=2026121308, tasks=a.pinned(a.ROOT / "tasks.json", a.TASK_SHA))
        tasks = {t["id"]: t for t in spec["tasks"]}
        plan = a.moe_eval.plan(spec)
        rows = [dict(t, status="ok", output=tasks[t["task"]]["expected"],
                     wall_ns=15, decode_ns=10, decode_steps=1) for t in plan["trials"]]
        block_map = a.initial_blocks(spec)
        fixed = a.conditional_tests(tasks, rows, a.compare(tasks, rows), blocks=block_map)
        self.assertTrue(all(r["extreme"] == r["assignments"] == 512 for r in fixed.values()))
        self.assertNotEqual(block_map, {row["task"]: j // 18 for j, row in enumerate(rows)})


if __name__ == "__main__":
    unittest.main()
