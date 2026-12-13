"""Offline regression tests. No GPU, model, download or resident server."""
from pathlib import Path
import hashlib
import json
import os
import struct
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run as pilot
import placement

CARD = {"name": "Fixture", "cc": "9.1", "index": 0}
SAMPLE = """strata generate: GPU 0: Fixture, compute capability 9.1
strata generate: expert cache 6944 slots, 8.10 GiB of VRAM; policy is
strata generate: pre-filled 6944 of 6944 slots from the profile in 99.5 s (87 MB/s); slot 0 verified
"""


def banner(arm):
    if arm == "k8":
        return SAMPLE
    prefix = 16 if arm == "k16" else 8
    return SAMPLE + f"K16 trial: trained=8 selected=16 normalization_prefix={prefix}\n"


class Checks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.driver = pilot.load_driver()

    def test_capacity(self):
        # Alternate a small and large layer. 3 uniform slots pay for 4 real slots.
        header = struct.pack("<4s5I", b"STRP", 1, 40, 256, 10240, 10240)
        entries = b"".join(struct.pack("<HH", i, j) for j in range(256) for i in range(40))
        sizes = [256, 512] * 20
        self.assertEqual(placement.capacity(header + entries, sizes, 3), 4)
        for bad in [b"", header + entries[4:], header + entries[4:8] + entries[4:]]:
            with self.assertRaises(ValueError):
                placement.capacity(bad, sizes, 3)

    def test_startup(self):
        for arm in pilot.ARMS:
            r = placement.verify(banner(arm), arm, CARD)
            self.assertEqual(r["expert_slots"], 6944)
            self.assertEqual(r["normalization_prefix"], 16 if arm == "k16" else 8)
            for other in pilot.ARMS:
                if arm != other:
                    with self.assertRaises(ValueError):
                        placement.verify(banner(other), arm, CARD)
        for bad in (SAMPLE.replace("Fixture", "Other"), SAMPLE.replace("9.1", "8.0"),
                    SAMPLE.replace("6944", "6943", 1), SAMPLE.replace("filled 6944", "filled 0"),
                    SAMPLE + SAMPLE, SAMPLE.replace("9.1", "9.1 (emulated)")):
            with self.assertRaises(ValueError):
                placement.verify(bad, "k8", CARD)

    def test_device(self):
        uid = "GPU-" + "0" * 8 + "-0000-0000-0000-" + "0" * 12
        line = f"0, Fixture, {uid}, 14070"
        with patch.object(placement.subprocess, "check_output", return_value=line):
            self.assertEqual(placement.device(CARD), (uid, 14070))
        for text in (line.replace("Fixture", "Other"), line.replace(uid, "fake"), "1" + line[1:]):
            with patch.object(placement.subprocess, "check_output", return_value=text):
                with self.assertRaises(RuntimeError):
                    placement.device(CARD)

    def test_startup_rejected_before_warmup(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "stderr"
            seen = []

            def callback():
                seen.append(True)
                raise ValueError("wrong device")

            exe = [sys.executable, "-I", "-B", "-u", "-c",
                   'import sys; print("private",file=sys.stderr); print("READY"); input()']
            with path.open("xb") as sink:
                row = self.driver.run_trial(
                    dict(task="x"), plan_sha256="a"*64, engine_sha256="b"*64, gguf_sha256={},
                    exe=exe, args=["--fixture"], env={}, token_ids={"x": [1, 2]}, warmup_ids=[2, 3],
                    decode=str, max_new=8, timeout_ns=5_000_000_000, ready_hook=callback, stderr=sink)
            self.assertEqual(seen, [True])
            self.assertEqual(row["reason"], "startup_failed")
            self.assertEqual(path.read_text().strip(), "private")
            self.assertNotIn("private", str(row))

    def test_wire(self):
        exe = [sys.executable, "-I", "-B", "-S", "-u",
               str(pilot.ASSESS / "driver" / "fixture_engine.py")]
        for case, status in [("normal", "ok"), ("truncate", "truncated"), ("missing_eos", "error")]:
            row = self.driver.run_trial(
                dict(task="x"), plan_sha256="a"*64, engine_sha256="b"*64, gguf_sha256={},
                exe=exe, args=["--fixture"], env={"SCENARIO": case}, token_ids={"x": [7, 8, 9]},
                warmup_ids=[1, 2], decode=str, max_new=8, timeout_ns=5_000_000_000)
            self.assertEqual(row["status"], status)
            if status == "ok":
                self.assertEqual(row["decode_steps"], 3)
                self.assertEqual(row["visible_tokens"], 2)
            if status == "truncated":
                self.assertEqual(row["visible_tokens"], 8)
        fields = b"DONE 2 3 1.0 0.1 stop 0 0 0 609 640 22 9 9.0 3 0 chunk=256".split()
        self.assertEqual(self.driver.counters(fields), dict(hits=609, lookups=640, ram_reads=22, file_reads=9))

    def test_unscored_probe_and_measured_schedule(self):
        cfg = pilot.moe_eval.load(pilot.HERE / "example.json")
        cfg["device"] = CARD
        calls = []
        tasks = pilot.moe_eval.load(pilot.TASKS)
        ids = {t["id"]: [11, 12] for t in tasks}
        ids["warmup"] = [1, 2]

        class Tokenizer:
            @staticmethod
            def encode(text, parse_special):
                return [21, 22]

            @staticmethod
            def decode(tokens):
                return "fixture"

        def simulated(trial, **kw):
            calls.append(trial)
            self.assertEqual(kw["ready_timeout_s"], 300)
            self.assertEqual(kw["timeout_ns"], 120_000_000_000)
            self.assertEqual(kw["args"], pilot.arguments(cfg, "fixture-id"))
            self.assertEqual(kw["env"]["CUDA_VISIBLE_DEVICES"], "fixture-id")
            cap = 1 if trial["task"] == "compatibility" else 96
            self.assertEqual(kw["max_new"], cap)
            kw["stderr"].write(banner(trial["arm"]).encode())
            kw["ready_hook"]()
            return dict(trial, engine_sha256=kw["engine_sha256"], plan_sha256=kw["plan_sha256"],
                        gguf_sha256=kw["gguf_sha256"], status="truncated", finish="length",
                        generated_tokens=cap)

        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ), \
                patch.object(placement, "available", return_value="fixture-id"), \
                patch.object(pilot.time, "sleep"), patch("builtins.print"):
            root = Path(tmp)
            for key in ("trunk", "ple", "profile", *pilot.ARMS):
                p = root / key
                p.write_text(key)
                cfg[key] = str(p)
            for filename in ("index.txt", "native_experts.txt", "dense.bin"):
                (root / filename).touch()
            cfg["pack"] = str(root)
            cfg["cuda_bin"] = str(root)
            probe, study = root / "probe", root / "study"
            opts = dict(cfg=cfg, tok=Tokenizer(), ids=ids, tasks=tasks, run_trial=simulated, pins={})
            pilot.collect(probe, preflight=True, **opts)
            self.assertFalse((probe / "plan.json").exists())
            self.assertEqual(len(calls), 3)
            with self.assertRaises(FileExistsError):
                pilot.collect(probe, preflight=True, **opts)
            pilot.collect(study, preflight=False, **opts)
            self.assertEqual(len(calls), 57)
            p = pilot.moe_eval.load(study / "plan.json")
            self.assertEqual(len(list((study / "private-stderr").glob("*.log"))), 54)
            self.assertEqual(pilot.moe_eval.load(study / "matched.json")["failed_attempts"], 54)
            self.assertEqual(p["trials"], calls[3:])
            self.assertEqual(len(pilot.moe_eval.read_runs(p, study / "runs.jsonl")), 54)


if __name__ == "__main__":
    unittest.main()
