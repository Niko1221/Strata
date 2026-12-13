"""Exercise the wire protocol using a real local Python child only."""
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

if __package__:
    from . import stream_driver
else:
    import stream_driver

HERE = Path(__file__).resolve().parent
TRIAL = dict(seq=1, rep=1, arm="k8", task="arithmetic", decode_seed=777)
HASH = dict(plan_sha256="a"*64, engine_sha256="b"*64, gguf_sha256=dict(trunk="c"*64, ple="d"*64))


def sibling_module(name):
    spec = importlib.util.spec_from_file_location(name, HERE.parent / (name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def decode(ids):
    return ",".join(map(str, ids))


class Wire(unittest.TestCase):
    def evaluate(self, case="normal", **overrides):
        opts = dict(HASH,
                    exe=[sys.executable, "-I", "-B", "-S", "-u", str(HERE/"fixture_engine.py")],
                    args=["--fixture"], cwd=HERE, env=dict(SCENARIO=case),
                    token_ids={"arithmetic": [7, 8, 9]}, warmup_ids=[1, 2], max_new=8,
                    decode=decode, timeout_ns=3_000_000_000, ready_timeout_s=10)
        opts.update(overrides)
        # Record the real child handles to check that no timeout left one running.
        start = subprocess.Popen
        children = []
        def launch(*args, **kwargs):
            proc = start(*args, **kwargs)
            children.append(proc)
            return proc
        with patch.object(subprocess, "Popen", launch):
            result = stream_driver.run_trial(opts.pop("trial", TRIAL), **opts)
        self.assertEqual(len(children), 1)
        self.assertIsNotNone(children[0].poll(), case)
        self.assertTrue(children[0].stdin.closed and children[0].stdout.closed)
        self.assertNotIn("private", json.dumps(result))
        return result

    def test_greedy_wire_discards_warmup_and_both_terminal_ids(self):
        for case, end in [("normal", 248046), ("other_eos", 248044)]:
            r = self.evaluate(case)
            self.assertEqual(r["status"], "ok", r)
            for key, value in {**TRIAL, **HASH}.items():
                self.assertEqual(r[key], value)
            self.assertEqual(r["generated_tokens"], 3)
            self.assertEqual(r["decode_steps"], 3)
            self.assertEqual(r["step_basis"], "emitted_tokens_including_eos")
            self.assertEqual(r["produced_toks"], [11, 22, end])
            self.assertEqual(r["visible_tokens"], 2)
            self.assertEqual(r["output"], "11,22")
            self.assertEqual(r["prompt_tokens"], 3)
            self.assertEqual(r["decode_ns"], 2_345_679)
            self.assertGreaterEqual(r["wall_ns"], 6_000_000)
            self.assertEqual(r["finish"], "stop")
            self.assertEqual(r["draft_accepted"] + r["draft_offered"] + r["resume"], 0)

    def test_censor_or_reject_inconsistent_wire_and_ensure_reaping(self):
        for case in ("accepted", "offered", "resume", "resume_signal", "warm_reuse", "short",
                     "reused_signal", "reused_extra", "count", "prompt", "cancelled", "early_exit", "err", "eof", "after_eos",
                     "missing_eos", "nan", "bad_exit", "invalid_ms", "invalid_decode"):
            with self.subTest(case=case):
                result = self.evaluate(case)
                self.assertEqual(result["status"], "error", result)
                self.assertTrue(result["reason"])
        limited = self.evaluate("truncate")
        self.assertEqual(limited["status"], "truncated")
        self.assertEqual(limited["generated_tokens"], 8)
        self.assertEqual(limited["output"], "0,1,2,3,4,5,6,7")

    def test_ready_write_warm_gen_and_quit_have_independent_deadlines(self):
        for case, stage, options in [
            ("before_ready", "ready", dict(ready_timeout_s=0.15)),
            ("blocked_write", "warmup", dict(timeout_ns=300_000_000, warmup_ids=[1]*100000)),
            ("warm_timeout", "warmup", dict(timeout_ns=300_000_000)),
            ("gen_timeout", "gen", dict(timeout_ns=300_000_000)),
            ("hang_quit", "quit", dict(quit_timeout_s=0.15)),
        ]:
            with self.subTest(case=case):
                result = self.evaluate(case, **options)
                self.assertEqual(result["status"], "timeout", result)
                self.assertEqual(result["reason"], stage + "_timeout")

    def test_invalid_inputs_fail_before_start(self):
        for options in [dict(max_new=0), dict(timeout_ns=False), dict(ready_timeout_s=-1),
                        dict(token_ids={"arithmetic": [False]}), dict(warmup_ids=[]),
                        dict(token_ids={"arithmetic": [1, -3]}), dict(quit_timeout_s=float("inf")),
                        dict(args=["--temperature", "1"]), dict(args=["--serve"]),
                        dict(args=["--seed=12"]), dict(decode=None)]:
            with self.subTest(options=options), self.assertRaises(ValueError):
                self.evaluate(**options)

    def test_decode_failure_never_repeats_the_trial_or_leaks_exception_text(self):
        def broken(ids):
            raise RuntimeError("private tokenizer failure")
        got = self.evaluate(decode=broken)
        self.assertEqual((got["status"], got["reason"]), ("error", "decode_error"))

    def test_driver_rows_feed_the_offline_evaluator_without_rewriting(self):
        evaluator = sibling_module("moe_eval")
        cfg = sibling_module("dummy").fixture(1, 1)
        cfg.update(repeats=1, timeout_ns=3_000_000_000,
                   tasks=[dict(id="arithmetic", cluster="c", prompt="fixture",
                               language="digits", expected="11,22")])
        plan = evaluator.plan(cfg)
        rows = [self.evaluate(trial=t, plan_sha256=plan["plan_sha256"],
                              engine_sha256=cfg["engine_sha256"][t["arm"]],
                              gguf_sha256=cfg["gguf_sha256"]) for t in plan["trials"]]
        with tempfile.TemporaryDirectory(dir=HERE) as temp:
            path = Path(temp)/"rows.jsonl"
            path.write_text("".join(json.dumps(r)+"\n" for r in rows), encoding="utf-8")
            replay = evaluator.read_runs(plan, path)
        got = evaluator.score(plan, {"arithmetic": cfg["tasks"][0]}, replay, [])
        self.assertEqual(got["official_pr_condition"], "not_met")
        self.assertEqual(got["failed_attempts"], 0)
        self.assertEqual([arm["passed_tasks"] for arm in got["arms"].values()], [1, 1, 1])
