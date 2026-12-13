"""Offline contract checks. Temporary files stay in this directory."""
import itertools
import json
from pathlib import Path
from contextlib import chdir, redirect_stderr
from io import StringIO
import tempfile
import unittest

if __package__:
    from . import dummy, moe_eval
    from .dummy import ANSWER, ARMS, fixture, observations
else:
    import dummy
    import moe_eval
    from dummy import ANSWER, ARMS, fixture, observations

HERE = Path(__file__).resolve().parent


class Contract(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(dir=HERE)
        self.addCleanup(tmp.cleanup)
        self.directory = Path(tmp.name)

    def write(self, name, obj):
        text = json.dumps(obj, ensure_ascii=False) if not name.endswith(".jsonl") else "".join(
            json.dumps(row, ensure_ascii=False) + "\n" for row in obj)
        (self.directory / name).write_text(text, encoding="utf-8")

    def cli(self, *args, fail=False):
        errors = StringIO()
        with chdir(self.directory), redirect_stderr(errors):
            if fail:
                with self.assertRaises(SystemExit) as caught:
                    moe_eval.main(args)
                self.assertEqual(caught.exception.code, 2)
                return errors.getvalue()
            try:
                moe_eval.main(args)
            except SystemExit:
                self.fail(errors.getvalue())
        return json.loads((self.directory / args[-1]).read_text(encoding="utf-8"))

    def plan(self, spec=None):
        self.write("spec.json", spec or fixture())
        return self.cli("plan", "spec.json", "plan.json")

    def test_preassignment_is_repeatable_balanced_and_exclusive(self):
        p = self.plan()
        self.assertEqual(self.cli("plan", "spec.json", "copy.json"), p)
        self.assertIn("exists", self.cli("plan", "spec.json", "plan.json", fail=True))
        self.assertEqual(len(p["trials"]), 12 * 3 * 3)
        self.assertEqual([r["seq"] for r in p["trials"]], list(range(1, 109)))
        orders = {}
        for i in range(0, len(p["trials"]), 3):
            group = p["trials"][i:i+3]
            self.assertEqual(len({(r["task"], r["rep"], r["decode_seed"]) for r in group}), 1)
            order = tuple(r["arm"] for r in group)
            self.assertCountEqual(order, ARMS)
            orders[group[0]["task"], group[0]["rep"]] = order
        for rep in range(1, 4):
            self.assertCountEqual([orders[str(i), rep] for i in range(12)],
                                  list(itertools.permutations(ARMS)) * 2)
        for i in range(12):
            for position in range(3):
                self.assertCountEqual([orders[str(i), rep][position] for rep in range(1, 4)], ARMS)

    def test_cannot_inflate_independent_sample_size(self):
        for field, value in [("id", "0"), ("cluster", "c0"), ("prompt", "　架空の設問０ ")]:
            spec = fixture(2)
            spec["tasks"][1][field] = value
            self.write("spec.json", spec)
            self.assertIn(field, self.cli("plan", "spec.json", "plan.json", fail=True))

    def score(self, rows, *, fail=False):
        self.write("runs.jsonl", rows)
        return self.cli("score", "plan.json", "runs.jsonl", "report.json", fail=fail)

    def test_short_answer_is_not_a_faster_step_or_correct_by_substring(self):
        out = self.score(observations(self.plan()))
        self.assertEqual(out["official_pr_condition"], "not_met")
        self.assertEqual(out["tasks"], 12)
        self.assertEqual(out["arms"]["k16"]["passed_tasks"], 0)
        self.assertEqual(out["arms"]["k8"]["passed_tasks"], 12)
        self.assertEqual(out["family_size"], 9)
        self.assertEqual(len(out["contrasts"]), 3)
        pair = out["contrasts"]["k16_vs_k8"]
        self.assertEqual(pair["success"]["losses"], 12)
        self.assertEqual(pair["success"]["p"], "1/2048")
        self.assertEqual(pair["success"]["p_holm"], "9/2048")
        self.assertEqual(pair["wall_ns"]["wins"], 12)
        self.assertEqual(pair["wall_ns"]["median_delta"], -50)
        self.assertTrue(pair["wall_ns"]["improvement"])
        self.assertEqual(pair["step_ns"]["ties"], 12)
        self.assertEqual(pair["step_ns"]["p"], "1")
        self.assertFalse(pair["step_ns"]["improvement"])
        self.assertEqual(pair["mean_wall_delta_ns"], dict(
            overhead=0, count=-50, step_cost=0, total=-50))
        self.assertEqual(pair["descriptive_median_delta"]["visible_tokens"], -5)

    def test_within_task_medians_robust_repeats_are_not_units(self):
        rows = observations(self.plan(fixture(1, 15)))
        for r in rows:
            if r["arm"] == "k16_alpha":
                r["decode_ns"] = 9000 if r["rep"] == 1 else 20
                r["wall_ns"] = 40 + r["decode_ns"]
        rows[0]["output"] = "incorrect"
        out = self.score(rows)
        self.assertEqual(out["arms"][rows[0]["arm"]]["passed_tasks"], 0)
        pair = out["contrasts"]["k16_alpha_vs_k8"]
        self.assertEqual(pair["wall_ns"]["median_delta"], -90)
        self.assertEqual(pair["wall_ns"]["wins"], 1)
        self.assertEqual(pair["step_ns"]["p"], "1")
        self.assertEqual(pair["step_ns"]["median_delta"], -6)
        self.assertEqual(pair["mean_wall_delta_ns"]["overhead"], -10)

    def test_exact_sign_and_step_down_correction(self):
        rows = observations(self.plan(fixture(10, 1)))
        for r in rows:
            if r["arm"] == "k16":
                r["wall_ns"] = 151 if r["task"] == "0" else 149
                r["output"] = ANSWER
            elif r["arm"] == "k16_alpha":
                r["wall_ns"] = 150
        pair = self.score(rows)["contrasts"]["k16_vs_k8"]
        self.assertEqual(pair["wall_ns"]["p"], "11/512")
        self.assertEqual(pair["wall_ns"]["p_holm"], "99/512")
        self.assertFalse(pair["wall_ns"]["improvement"])

    def test_missing_tail_duplicate_order_seed_and_invalid_counters_rejected(self):
        ok = observations(self.plan(fixture(2, 1)))
        for bad in [ok[:-1], ok+[ok[0]], ok[::-1], [ok[0], *ok[:-1]]]:
            self.assertIn("schedule", self.score(bad, fail=True))
        for key, value in [("decode_seed", 0), ("plan_sha256", "other"), ("decode_steps", 0),
                           ("wall_ns", 2), ("visible_tokens", 500), ("generated_tokens", True)]:
            bad = [dict(ok[0], **{key: value}), *ok[1:]]
            self.assertIn(key, self.score(bad, fail=True))
        p = json.loads((self.directory / "plan.json").read_text(encoding="utf-8"))
        p["spec"]["tasks"][0]["expected"] = "tampered"
        self.write("plan.json", p)
        self.assertIn("plan", self.score(ok, fail=True))

    def test_recorded_failures_do_not_disappear_from_the_quality_or_timing_gate(self):
        p = self.plan()
        rows = observations(p)
        for i, status in enumerate(["timeout", "truncated", "error"]):
            rows[i] = dict(rows[i], status=status)
        out = self.score(rows)
        self.assertEqual(out["official_pr_condition"], "not_met")
        self.assertEqual(out["arms"]["k8"]["passed_tasks"], 11)
        self.assertEqual(out["failed_attempts"], 3)
        pair = out["contrasts"]["k16_vs_k8"]
        self.assertEqual(pair["success"]["losses"], 11)
        self.assertIsNone(pair["wall_ns"])
        self.assertIsNone(pair["step_ns"])
        self.assertIsNone(pair["mean_wall_delta_ns"])

    def test_blind_judgments_must_be_complete_content_specific_and_bound_to_text(self):
        spec = fixture(1, 1)
        del spec["tasks"][0]["expected"]
        spec["tasks"][0]["rubric"] = "Give the calculation and justify it."
        p = self.plan(spec)
        rows = observations(p)
        self.assertIn("grades", self.score(rows, fail=True))
        blind = self.cli("blind", "plan.json", "runs.jsonl", "blind.json")
        self.assertEqual(len(blind), 3)
        self.assertTrue(all(set(b) == {"key", "prompt", "rubric", "language", "output"} for b in blind))
        grades = [dict(key=b["key"], content_ok=b["output"] == ANSWER,
                       format_ok=True, language_ok=True, reviewer="r1",
                       note="Checked the whole response.") for b in blind]
        def review(data, fail=True):
            self.write("grades.json", data)
            return self.cli("score", "--grades", "grades.json", "plan.json",
                            "runs.jsonl", "report.json", fail=fail)
        self.assertIn("grades", review(grades[:-1]))
        self.assertIn("grades", review(grades + [grades[0]]))
        self.assertIn("grades", review([dict(grades[0], content_ok="yes"), *grades[1:]]))
        self.write("runs.jsonl", [dict(rows[0], output="edited"), *rows[1:]])
        self.assertIn("grades", review(grades))
        self.write("runs.jsonl", rows)
        out = review(grades, fail=False)
        self.assertEqual(out["arms"]["k16"]["passed_tasks"], 0)
        self.assertEqual(out["arms"]["k16_alpha"]["passed_tasks"], 1)

    def test_each_binary_and_both_ggufs_are_bound_to_the_assignment(self):
        rows = observations(self.plan(fixture(1, 1)))
        for k, v in [("engine_sha256", rows[1]["engine_sha256"]),
                     ("gguf_sha256", dict(rows[0]["gguf_sha256"], ple="9" * 64)),
                     ("gguf_sha256", dict(rows[0]["gguf_sha256"], trunk="9" * 64))]:
            self.assertIn(k, self.score([dict(rows[0], **{k: v}), *rows[1:]], fail=True))

    def test_synthetic_cannot_trigger_candidate_even_when_both_effects_detected(self):
        rows = observations(self.plan())
        for row in rows:
            if row["arm"] == "k8":
                row["output"] = "Wrong"
        out = self.score(rows)
        self.assertTrue(out["alpha_vs_k8_both"])
        self.assertFalse(out["alpha_vs_k16_both"])
        self.assertEqual(out["official_pr_condition"], "not_met")

    def test_gate_requires_quality_and_time_for_the_same_candidate(self):
        def pair(success, wall):
            return dict(success=dict(improvement=success), wall_ns=dict(improvement=wall, median_delta=-2))
        # Decision logic only, no model observations.
        for quality, speed in itertools.product((True, False), repeat=2):
            contrasts = {"k16_vs_k8": pair(True, True),
                         "k16_alpha_vs_k8": pair(quality, speed),
                         "k16_alpha_vs_k16": pair(True, True)}
            got = moe_eval.decision(contrasts, synthetic=False)
            self.assertTrue(got["alpha_vs_k16_both"])
            want = "requires_review" if quality and speed else "not_met"
            self.assertEqual(got["official_pr_condition"], want)

    def test_empty_response_is_an_observed_failure_and_blocks_time_claims(self):
        rows = observations(self.plan(fixture(1, 1)))
        rows[0]["output"] = " \n"
        out = self.score(rows)
        self.assertEqual(out["failed_attempts"], 1)
        self.assertEqual(out["arms"][rows[0]["arm"]]["statuses"], {"empty": 1})
        self.assertIsNone(out["contrasts"]["k16_alpha_vs_k8"]["wall_ns"])

    def test_many_ties_cannot_support_typical_wall_shortening(self):
        rows = observations(self.plan(fixture(21, 1)))
        for r in rows:
            if r["arm"] == "k8":
                r["output"] = "No solution"
                if int(r["task"]) >= 10:
                    r["wall_ns"] = 100
        out = self.score(rows)
        pair = out["contrasts"]["k16_alpha_vs_k8"]
        self.assertTrue(pair["success"]["improvement"])
        self.assertTrue(pair["wall_ns"]["improvement"])
        self.assertEqual(pair["wall_ns"]["median_delta"], 0)
        self.assertFalse(out["alpha_vs_k8_both"])

    def test_holm_is_monotone_across_ranks_and_preserves_ties(self):
        tests = [{"p": p} for p in ("1/10", "1", "1/32", "1/10", "1/40", "1/8")]
        moe_eval.holm(tests, 6)
        self.assertEqual([t["p_holm"] for t in tests], ["2/5", "1", "5/32", "2/5", "3/20", "2/5"])

    def test_reproducible_cli_example_requires_no_saved_inputs(self):
        with chdir(self.directory):
            dummy.main(["synthetic.json"])
        self.cli("plan", "synthetic.json", "plan.json")
        with chdir(self.directory):
            dummy.main(["runs.jsonl", "--simulate-plan", "plan.json"])
        out = self.cli("score", "plan.json", "runs.jsonl", "report.json")
        self.assertEqual((out["tasks"], out["attempts"]), (12, 108))
        self.assertEqual(out["official_pr_condition"], "not_met")
        self.assertEqual(out["contrasts"]["k16_alpha_vs_k8"]["step_ns"]["p"], "1")
