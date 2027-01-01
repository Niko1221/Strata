"""Unit tests for v0.2.45 Round-4 Lane Q4-E surgical fixes:
Q4-13 (Arc L0 error 44 auto-retry + doctor runtime check), Q4-47 (no-CUDA fast abort),
Q4-02 (calibrate STRATA_SH_STREAM=0), Q4-14 (Arc A750E 0x56be), #11090/#11499 (PLE alias dedup & single-shard pickup),
#10001/#9197 (300-word chain detector + Qwen4 no presence_penalty bump), #8991 (heterogeneous replica affinity + unclaim),
#8003 (credit running Strata server VRAM), #8408 (GGUF write progress + progress_words), #11305 (PLE reuse in own-dir fetch).
"""
from __future__ import annotations

import argparse
import io
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

TERMINAL = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(TERMINAL))
sys.path.insert(0, str(TERMINAL / "tools"))

import setup  # noqa: E402
from serve import replicas, server, telemetry  # noqa: E402
from serve.server_parts import base as server_base  # noqa: E402
from strata_control import doctor, drafting, models, progress_words, qwen4_family  # noqa: E402
from tools import calibrate, strata_gguf  # noqa: E402


class TestQ413ArcL0AndDoctor(unittest.TestCase):
    def test_doctor_flags_old_intel_level_zero_and_compute_runtime(self):
        old_ze = doctor._intel_runtime_issue("sycl", versions={"libze1": "1.28.2", "intel-opencl-icd": "26.44.36795"})
        self.assertIsNotNone(old_ze)
        self.assertIn("libze1", str(old_ze))
        old_oc = doctor._intel_runtime_issue("sycl", versions={"libze1": "1.34.1", "intel-opencl-icd": "25.48.36300"})
        self.assertIsNotNone(old_oc)
        self.assertIn("26.44", str(old_oc))
        good = doctor._intel_runtime_issue("sycl", versions={"libze1": "1.34.1", "intel-opencl-icd": "26.44.36795"})
        self.assertIsNone(good)
        self.assertIsNone(doctor._intel_runtime_issue("cuda", versions={"libze1": "1.20.0"}))

    def test_sycl_level_zero_error_44_retries_once_with_v2_disabled(self):
        with tempfile.TemporaryDirectory() as td:
            log = Path(td) / "eng.log"
            envs: list[dict] = []

            class FakeProc:
                def __init__(self, cmd, *, stdout=None, stderr=None, env=None, **kw):
                    envs.append(dict(env or {}))
                    self.stdin = io.StringIO()
                    self.pid = 12345
                    if len(envs) == 1:
                        if stderr is not None:
                            stderr.write("urInit failed: level_zero error: 44\n")
                            stderr.flush()
                        self.stdout = io.StringIO("")
                        self.returncode = 1
                    else:
                        self.stdout = io.StringIO("READY 32768 stop\n")
                        self.returncode = None

                def poll(self):
                    return self.returncode

                def wait(self, timeout=None):
                    return self.returncode or 0

                def kill(self):
                    self.returncode = -9

            with mock.patch.object(server.subprocess, "Popen", side_effect=FakeProc), \
                 mock.patch.object(server, "transient_start_failure", return_value=False):
                eng = server.StrataEngine("strata", ["--native", "m.gguf"], None, str(log), env={})
                eng.closing = True
            self.assertEqual(len(envs), 2)
            self.assertEqual(eng.max_context, 32768)
            self.assertEqual(envs[1].get("SYCL_UR_USE_LEVEL_ZERO_V2"), "0")
            self.assertEqual(envs[1].get("UR_LOADER_USE_LEVEL_ZERO_V2"), "0")

            # Does not retry when user already pinned either Level Zero V2 variable
            envs.clear()
            with mock.patch.object(server.subprocess, "Popen", side_effect=FakeProc), \
                 mock.patch.object(server, "transient_start_failure", return_value=False):
                with self.assertRaises(RuntimeError):
                    server.StrataEngine("strata", ["--native", "m.gguf"], None, str(log),
                                        env={"SYCL_UR_USE_LEVEL_ZERO_V2": "1"})
            self.assertEqual(len(envs), 1)


class TestQ447NoCudaFastAbort(unittest.TestCase):
    def test_restart_aborts_immediately_on_no_cuda_device(self):
        eng = object.__new__(server.StrataEngine)
        eng.info = {}
        eng.proc = None
        eng.spawn = ("strata", [], None, None, None, False, None, 0, None, None)
        eng.closing = False
        eng.starting = False
        eng.ended = False
        eng.RESTART_RETRY_S = 0.0
        eng.close = mock.MagicMock()
        init_calls = []

        def fail_init(*a):
            init_calls.append(a)
            raise RuntimeError("engine exited: no CUDA-capable device is detected")

        buf = io.StringIO()
        with mock.patch.object(eng, "__init__", side_effect=fail_init), \
             mock.patch("sys.stdout", buf):
            with self.assertRaises(RuntimeError) as cm:
                eng.restart(tries=3)
        self.assertEqual(len(init_calls), 1)
        self.assertIn("no CUDA-capable device is detected", str(cm.exception))
        self.assertIn("restart the PC", buf.getvalue())


class TestQ402CalibrateAndQ414A750E(unittest.TestCase):
    def test_arc_a750e_0x56be_recognized_in_telemetry_and_drafting(self):
        self.assertEqual(telemetry.ARC_NAMES.get("56be"), "Arc A750E")
        self.assertEqual(drafting.sycl_arch_of_pci("i915", "0x56be"), "arc_a")

    def test_calibrate_writes_sh_stream_zero_when_zero_wins(self):
        src = Path(calibrate.__file__).read_text(encoding="utf-8")
        self.assertIn('env[SH_STREAM] = "0"', src)
        self.assertNotIn("the AMD default is off", src)


class TestModelsPleAliasAndSingleShard(unittest.TestCase):
    def test_hardlinked_ple_alias_deduplicates_without_hashing(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            s1 = d / "Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"
            ple = d / "Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf"
            alias = d / "Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf"
            s1.write_bytes(b"GGUF" + b"\x00" * 60)
            ple.write_bytes(b"GGUF" + b"\x00" * 60)
            try:
                os.link(ple, alias)
            except OSError:
                self.skipTest("hardlinks unavailable")
            sz = ple.stat().st_size
            fake_files = {
                "shard1": (s1.name, sz, "sha1"),
                "shard2": (ple.name, sz, "sha2"),
            }
            with mock.patch.object(models, "_is_ple_table", side_effect=lambda p: p.name != s1.name), \
                 mock.patch.object(qwen4_family, "gguf_files", return_value=fake_files), \
                 mock.patch.object(qwen4_family, "gguf_ple_files_of", return_value=[(ple.name, sz, "sha2")]):
                kept, notes = models._shared_shard2_alias([s1, ple, alias])
            self.assertEqual(len(kept), 2)
            self.assertIn(s1, kept)
            self.assertIn(alias, kept)
            self.assertNotIn(ple, kept)
            self.assertTrue(notes)

    def test_single_shard_pick_finds_numbered_ple_shard_in_folder(self):
        from tests.terminal.test_own_files import gguf_bytes
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            s1 = d / "Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"
            s2 = d / "Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf"
            s1.write_bytes(gguf_bytes(["IQ4_XS"]))
            s2.write_bytes(gguf_bytes(["IQ4_NL"], metadata=False))
            with mock.patch.object(models, "_is_ple_table", side_effect=lambda p: p.name == s2.name):
                plan = models.plan_import(str(s1))
            names = [f["name"] for f in plan["files"]]
            self.assertIn(s1.name, names)
            self.assertIn(s2.name, names)
            self.assertEqual(plan["missing_shards"], [])


class TestLoopDetectorAndPenalty(unittest.TestCase):
    def test_300_word_no_punctuation_chain_detected(self):
        short = " ".join(f"word{i}" for i in range(120))
        self.assertFalse(server_base.reasoning_word_chain(short))
        punctuated = " ".join(("word." if i % 25 == 0 else f"word{i}") for i in range(400))
        self.assertFalse(server_base.reasoning_word_chain(punctuated))
        chain = " ".join(f"token{i}" for i in range(320))
        self.assertTrue(server_base.reasoning_word_chain(chain))

    def test_distinct_identifiers_break_at_chinese_sentence_punctuation(self):
        for count in (299, 300):
            for separator in ("。", "！", "？", "；", "：", ".", "。\n"):
                with self.subTest(count=count, separator=separator):
                    text = separator.join(f"编号{i}" for i in range(count))
                    self.assertFalse(server_base.reasoning_word_chain(text))
                    self.assertEqual(server_base.reasoning_repeat_coverage(text), 0.0)

    def test_chinese_sentence_boundary_keeps_loop_detection(self):
        first = " ".join(f"编号{i}" for i in range(150))
        second = " ".join(f"编号{i}" for i in range(150, 300))
        self.assertFalse(server_base.reasoning_word_chain(first + "。" + second))
        self.assertTrue(server_base.reasoning_word_chain("说明。" + first + " " + second))
        self.assertEqual(server_base.reasoning_repeat_coverage("。".join(["编号1234"] * 400)), 1.0)

    def test_qwen4_does_not_raise_presence_penalty_on_loop_recovery(self):
        src = Path(server.__file__).read_text(encoding="utf-8")
        self.assertIn('want_pres = cur_pres if getattr(self, "family", None) == "qwen4" else max(1.5, cur_pres)', src)
        self.assertIn("reasoning_word_chain", src)


class _FakeReplicaEngine:
    def __init__(self, batch: int = 1):
        self.batch = batch

    def alive(self) -> bool:
        return True


class TestReplicasHeterogeneousAndUnclaim(unittest.TestCase):
    def test_busy_replica_with_large_prefix_kept_on_heterogeneous_pool(self):
        e = replicas.ReplicaEngine([_FakeReplicaEngine(1), _FakeReplicaEngine(1)], load_tokens=1000)
        ids = list(range(replicas.BLOCK * 80))   # 5120 tokens (> 3000)
        e.router.note(0, ids)
        e.inflight = [1, 0]
        e.decode_ewma = [100.0, 20.0]            # >5% skew (heterogeneous)
        self.assertEqual(e.route(ids), 0)

    def test_unclaim_removes_evicted_suffix_from_replica_prefix(self):
        router = replicas.Router(2)
        ids = list(range(replicas.BLOCK * 16))   # 1024 tokens
        router.note(0, ids)
        self.assertEqual(router.matched(ids)[0], 1024)
        cleared = router.unclaim(0, ids, reused_tokens=256)
        self.assertGreater(cleared, 0)
        self.assertEqual(router.matched(ids)[0], 256)


class TestSetup8003And11305And8408(unittest.TestCase):
    def test_credit_running_strata_vram_credits_only_strata_and_prints_note(self):
        found = [{"index": 0, "name": "Tesla V100", "vram_gb": 32.0, "free_gb": 1.0}]
        uuid_out = "0, GPU-aaaa\n"
        apps_out = (
            "GPU-aaaa, 1001, /opt/strata/strata, 28672\n"
            "GPU-aaaa, 2002, /usr/bin/firefox, 1024\n"
        )
        said: list[str] = []

        def fake_out(cmd):
            if any("uuid" in str(x) and "index" in str(x) for x in cmd):
                return uuid_out
            if any("compute-apps" in str(x) for x in cmd):
                return apps_out
            return ""

        with mock.patch.object(setup, "out", side_effect=fake_out), \
             mock.patch.object(setup, "say", side_effect=said.append):
            credited = setup.credit_running_strata_vram(found, running_models=["qwen4-35b-a3b-ud-q4_k_xl"])
        self.assertAlmostEqual(credited[0], 28.0, places=2)
        self.assertAlmostEqual(found[0]["free_gb"], 29.0, places=2)
        self.assertTrue(any("The running model qwen4-35b-a3b-ud-q4_k_xl is not counted" in s for s in said), said)

    def test_own_folder_fetch_reuses_pinned_ple_table_under_another_quant_name(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            own_dir = root / "own"
            home_dir = root / "strata_qwen4"
            own_dir.mkdir()
            home_dir.mkdir()
            existing = home_dir / "Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf"
            existing.write_bytes(b"PLE-TABLE-BYTES")
            pin_size = existing.stat().st_size
            target_name = "Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf"
            args = argparse.Namespace(gguf_dir=str(own_dir), gguf_file=[])
            with mock.patch.object(qwen4_family, "gguf_files", return_value={"shard2": (target_name, pin_size, None)}), \
                 mock.patch.object(qwen4_family, "find_reusable_ple_table", return_value=existing), \
                 mock.patch.object(setup, "qwen4_strata_folder", return_value=home_dir), \
                 mock.patch.object(setup, "download", side_effect=AssertionError("must not download duplicate PLE")), \
                 mock.patch.object(setup, "ok"), mock.patch.object(setup, "say"):
                got = setup.qwen4_gguf_fetch(args, "shard2", own_dir, True, "UD-IQ4_XS")
            self.assertTrue(got.is_file())
            self.assertEqual(got.stat().st_size, pin_size)
            self.assertEqual(list(own_dir.iterdir()), [])

    def test_progress_words_and_strata_gguf_write_progress(self):
        words = progress_words.describe(6, ["running qwen4_split_gguf.py --gguf a.gguf"])
        self.assertEqual(words.label, "Preparing the model for the engine (one time)")
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "mini.gguf"
            w = strata_gguf.GGUFWriter(str(out), arch="qwen4exp")
            w.add_tensor("t0", np.zeros((4, 4), dtype=np.float32))
            w.write_header_to_file()
            w.write_kv_data_to_file()
            buf = io.StringIO()
            with mock.patch("sys.stdout", buf):
                w.write_tensors_to_file(progress=True)
            w.close()
            self.assertIn("writing model:", buf.getvalue())
            self.assertIn("GB", buf.getvalue())


if __name__ == "__main__":
    unittest.main()
