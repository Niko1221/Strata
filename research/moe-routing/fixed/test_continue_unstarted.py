"""Synthetic files and a mock trial function only. No GPU, processes or downloads."""

from contextlib import ExitStack
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import continue_unstarted as runner

pilot = runner.pilot
CARD = dict(name="Simulated", cc="9.1", index=0)


def banner(arm):
    lines = (
        "strata generate: GPU 0: Simulated, compute capability 9.1\n"
        "strata generate: expert cache 6944 slots, 8.10 GiB of VRAM; policy is\n"
        "strata generate: pre-filled 6944 of 6944 slots from the profile in 99.5 s (87 MB/s); slot 0 verified\n"
    )
    if arm != "k8":
        lines += f"K16 trial: trained=8 selected=16 normalization_prefix={16 if arm == 'k16' else 8}\n"
    return lines.encode()


class Tokenizer:
    @staticmethod
    def decode(tokens):
        return "x" * len(tokens)


class ContinuationTests(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        base = Path(stack.enter_context(tempfile.TemporaryDirectory())).resolve()
        self.previous = base / "previous"
        self.results = base / "new"
        self.config = base / "fixture.json"
        cfg = pilot.moe_eval.load(pilot.HERE / "example.json")
        cfg.update(device=CARD, cuda_bin=str(base), pack=str(base), hardware="fixture")
        for name in ("trunk", "ple", "profile", *pilot.ARMS):
            file = base / name
            file.write_text(name)
            cfg[name] = str(file)
        for name in ("index.txt", "native_experts.txt", "dense.bin"):
            (base / name).write_text(name)
        pilot.save(self.config, cfg)
        tasks = pilot.moe_eval.load(pilot.TASKS)
        ids = {task["id"]: [11, 12] for task in tasks}
        ids["warmup"] = [1, 2]
        self.calls = []
        self.failure = None
        self.cfg = cfg
        self.spec = dict(
            cfg=cfg,
            tok=Tokenizer(),
            ids=ids,
            tasks=tasks,
            run_trial=self.trial,
            pins={**pilot.PROTOCOL["sha256"], **runner.FROZEN},
        )
        stack.enter_context(patch.dict(os.environ))
        stack.enter_context(patch("builtins.print"))
        self.sleep = stack.enter_context(patch.object(pilot.time, "sleep"))
        self.available = stack.enter_context(
            patch.object(pilot.placement, "available", return_value="fixture")
        )
        stack.enter_context(patch.object(pilot, "prepare", side_effect=self.prepare))
        # Generate the prefix using the actual frozen collector, stopped before launch 8.
        self.available.side_effect = ["fixture"] * 8 + [RuntimeError("busy or insufficient RAM/VRAM")]
        with self.assertRaisesRegex(RuntimeError, "busy"):
            pilot.collect(self.previous, preflight=False, **self.spec)
        self.available.side_effect = None
        self.assertEqual(self.calls, list(range(1, 8)))
        self.calls.clear()
        self.sleep.reset_mock()
        self.rows = self.previous / "runs.jsonl"
        self.logs = self.previous / "private-stderr"
        self.plan = self.previous / "plan.json"
        self.before = self.snapshot()

    def snapshot(self):
        return {p.relative_to(self.previous): pilot.sha(p) for p in self.previous.rglob("*") if p.is_file()}

    def prepare(self, cfg):
        return dict(self.spec, cfg=cfg)

    def trial(self, trial, **kw):
        self.calls.append(trial["seq"])
        self.assertEqual(kw["ready_timeout_s"], 300)
        self.assertEqual(kw["timeout_ns"], 120_000_000_000)
        self.assertEqual(kw["max_new"], 96)
        self.assertEqual(kw["warmup_tokens"], 2)
        self.assertEqual(kw["args"], pilot.arguments(self.cfg, "fixture"))
        kw["stderr"].write(banner(trial["arm"]))
        kw["ready_hook"]()
        row = dict(
            trial,
            plan_sha256=kw["plan_sha256"],
            engine_sha256=kw["engine_sha256"],
            gguf_sha256=kw["gguf_sha256"],
        )
        if self.failure and trial["seq"] == 9:
            return dict(row, status=self.failure, reason="gen")
        truncated = trial["seq"] == 3
        tokens = [10] * 96 if truncated else [10, 248044]
        visible = 96 if truncated else 1
        row.update(
            prompt_tokens=2,
            prompt_ms=1.0,
            decode_ms=2.0,
            wall_ns=4_000_000,
            decode_ns=2_000_000,
            produced_toks=tokens,
            generated_tokens=len(tokens),
            visible_tokens=visible,
            decode_steps=len(tokens),
            output=kw["decode"](tokens[:visible]),
            step_basis="emitted_tokens_including_eos",
            draft_accepted=0,
            draft_offered=0,
            resume=0,
            cache_counters=dict(hits=609, lookups=640, ram_reads=22, file_reads=9),
        )
        if truncated:
            return dict(row, status="truncated", finish="length", reason="length")
        return dict(row, status="ok", finish="stop")

    def run_study(self, target=None):
        runner.resume(self.previous, self.config, target or self.results)

    def test_exact_prefix_once_with_idle_pauses(self):
        busy = RuntimeError("busy or insufficient RAM/VRAM")
        self.available.side_effect = [busy, "fixture", busy, "fixture", busy, busy] + ["fixture"] * 46
        self.run_study()
        self.assertEqual(self.calls, list(range(8, 55)))
        self.assertEqual(self.snapshot(), self.before)
        self.assertEqual(sum(call.args == (10,) for call in self.sleep.call_args_list), 4)
        self.assertEqual(self.plan.read_bytes(), (self.results / "plan.json").read_bytes())
        self.assertTrue((self.results / "runs.jsonl").read_bytes().startswith(self.rows.read_bytes()))
        receipt = pilot.moe_eval.load(self.results / "continuation.json")
        self.assertEqual(receipt["previous_sha256"], {p.as_posix(): h for p, h in self.before.items()})
        self.assertEqual(receipt["first_new_seq"], 8)
        report = pilot.moe_eval.load(self.results / "matched.json")
        self.assertEqual(report["scope"], "exploratory_only")
        self.assertEqual((report["attempts"], report["failed_attempts"]), (54, 1))
        self.assertEqual(len(list((self.results / "private-stderr").iterdir())), 54)
        with self.assertRaises(FileExistsError):
            self.run_study(self.results.with_name("duplicate"))
        self.assertEqual(self.calls, list(range(8, 55)))

    def test_bad_previous_structure(self):
        raw = self.rows.read_bytes()
        for bad in (
            raw[:-1],
            raw + b"\n",
            b"\n".join(raw.split(b"\n")[1:]),
            raw + raw.split(b"\n")[0] + b"\n",
        ):
            self.rows.write_bytes(bad)
            with self.assertRaises(ValueError):
                self.run_study()
        self.rows.write_bytes(raw)
        for place in (self.previous / "extra.log", self.logs / "08-k8.log", self.logs / "unknown"):
            place.touch()
            with self.assertRaises(ValueError):
                self.run_study()
            place.unlink()
        log = next(self.logs.iterdir())
        log.write_bytes(b"changed")
        with self.assertRaises(ValueError):
            self.run_study()
        log.unlink()
        with self.assertRaises(ValueError):
            self.run_study()
        self.assertFalse(self.calls)
        self.assertFalse(self.results.exists())

    def test_reject_failed_reordered_or_mismatched_rows(self):
        lines = self.rows.read_bytes().splitlines(keepends=True)
        self.rows.write_bytes(b"".join([lines[1], lines[0], *lines[2:]]))
        with self.assertRaises(ValueError):
            self.run_study()
        for change in (
            dict(seq=True),
            dict(status="error"),
            dict(status="timeout"),
            dict(reason="gen_failed"),
            dict(arm="wrong"),
            dict(plan_sha256="a" * 64),
            dict(engine_sha256="b" * 64),
            dict(gguf_sha256={}),
            dict(startup={}),
            dict(stderr_sha256="c" * 64),
            dict(draft_offered=1),
            dict(resume=1),
            dict(output="changed"),
            dict(prompt_tokens=3),
            dict(wall_ns=121_000_000_000),
            dict(produced_toks=[11, 12]),
            dict(visible_tokens=3),
        ):
            row = dict(json.loads(lines[0]), **change)
            self.rows.write_bytes((json.dumps(row) + "\n").encode() + b"".join(lines[1:]))
            with self.subTest(change=next(iter(change))), self.assertRaises(ValueError):
                self.run_study()
        self.assertFalse(self.calls)
        self.assertFalse(self.results.exists())

    def test_reject_even_a_self_consistent_replacement_plan(self):
        original = self.plan.read_bytes()
        p = json.loads(original)
        p["spec"]["seed"] += 1
        self.plan.write_bytes(pilot.encoded(pilot.moe_eval.plan(p["spec"])))
        with self.assertRaises(ValueError):
            self.run_study()
        self.plan.write_bytes(original)
        for label in ("trunk", "ple", "profile", *pilot.ARMS, "dense.bin", "index.txt", "native_experts.txt"):
            path = self.previous.parent / label
            data = path.read_bytes()
            path.write_bytes(b"new")
            with self.subTest(label=label), self.assertRaises(ValueError):
                self.run_study()
            path.write_bytes(data)
        for name in ("driver", "placement.py", "prompt_ids.json"):
            with patch.dict(self.spec["pins"], {name: "b" * 64}), self.assertRaises(ValueError):
                self.run_study()
        self.assertFalse(self.calls)
        self.assertFalse(self.results.exists())

    def test_prelaunch_failure_does_not_claim(self):
        self.available.side_effect = ["fixture", RuntimeError("physical GPU changed")]
        with self.assertRaisesRegex(RuntimeError, "physical GPU changed"):
            self.run_study()
        self.assertFalse(self.calls)
        self.assertFalse(list(self.previous.parent.glob("*.claimed")))
        self.available.side_effect = None
        self.failure = "timeout"
        with self.assertRaisesRegex(RuntimeError, "trial failed"):
            self.run_study(self.results.with_name("ready"))
        self.assertEqual(self.calls, [8, 9])

    def test_second_launcher_loses_the_claim_before_either_can_duplicate_a_trial(self):
        def concurrent_claim(cfg, uid):
            if uid:
                receipt = pilot.moe_eval.load(self.results / "continuation.json")
                pilot.save(self.previous.parent / receipt["claim"], receipt)
            return "fixture"

        self.available.side_effect = concurrent_claim
        with self.assertRaises(FileExistsError):
            self.run_study()
        self.assertFalse(self.calls)
        self.assertEqual(self.snapshot(), self.before)

    def test_guard_rechecks_artifacts_after_waiting(self):
        def replace_after_wait(seconds):
            if seconds == 10:
                (self.previous.parent / "ple").write_bytes(b"changed")

        self.available.side_effect = ["fixture", RuntimeError("busy or insufficient RAM/VRAM"), "fixture"]
        self.sleep.side_effect = replace_after_wait
        with self.assertRaisesRegex(RuntimeError, "artifact changed"):
            self.run_study()
        self.assertFalse(self.calls)
        self.assertFalse(list(self.previous.parent.glob("*.claimed")))

    def test_idle_exception_inside_driver_is_never_retried(self):
        def fail_after_start(*args, **kw):
            self.calls.append(args[0]["seq"])
            raise RuntimeError("busy or insufficient RAM/VRAM")

        self.spec["run_trial"] = fail_after_start
        with self.assertRaisesRegex(RuntimeError, "busy"):
            self.run_study()
        self.assertEqual(self.calls, [8])
        self.sleep.assert_not_called()
        with self.assertRaises(FileExistsError):
            self.run_study(self.results.with_name("duplicate"))
        self.assertEqual(self.calls, [8])

    def test_failed_attempt_is_retained_and_cannot_be_reissued(self):
        self.failure = "error"
        with self.assertRaisesRegex(RuntimeError, "trial failed"):
            self.run_study()
        self.assertEqual(self.calls, [8, 9])
        self.assertEqual(len((self.results / "runs.jsonl").read_bytes().splitlines()), 9)
        self.assertFalse((self.results / "matched.json").exists())
        with self.assertRaises(FileExistsError):
            self.run_study(self.results.with_name("retry"))
        self.assertEqual(self.calls, [8, 9])
        self.assertEqual(self.snapshot(), self.before)

    def test_existing_or_nested_output_is_rejected(self):
        self.results.mkdir()
        with self.assertRaises(FileExistsError):
            self.run_study()
        with self.assertRaises(ValueError):
            self.run_study(self.previous / "nested")
        self.assertEqual(self.snapshot(), self.before)
        self.assertFalse(self.calls)


if __name__ == "__main__":
    unittest.main()
