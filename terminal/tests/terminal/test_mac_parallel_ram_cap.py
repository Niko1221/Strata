"""A Mac's parallel chats are capped by its RAM (owner 2026-12-17; QA-MAC measured on m1002, W=64 engine, int8 K/V):
Compact 128K: 9.5 GB at one chat, 44 / 61 / 78 GB at 8 / 12 / 16 slots; Compact 32K: 6.2 GB, 16 / 25 / 34 GB at 8 / 16 / 24; Ultra 128K: 12 GB, 46 / 64 GB at 8 / 12; Ultra 32K: 8.9 GB, 28 GB at 16.
- the slot price (qwen4_fit.mac_slot_gb) and the rule (mac_slots_max: clamp(1 + floor((0.70 * RAM - footprint at one slot) / slot price), 1, 64)) never price a measured point below the measurement;
- every Qwen4 start on Metal gets the cap in `--batch N` whatever the engine package (a W=64 and a W=8 package alike), and a cap of 1 leaves out `--batch`;
- nothing changes off a Mac, for another model, or where the memory or the model's size is not known.

    python -m pytest tests/terminal/test_mac_parallel_ram_cap.py
"""
from __future__ import annotations

import io
import json
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[2]))
from serve.server_parts import engines                    # noqa: E402
from strata_control import qwen4_family as F, qwen4_fit   # noqa: E402

GSQ_BYTES = 20_437_597_504            # GSQ-RCO-Q4_K_S trunk view (GGUF_QUANTS["GSQ-RCO-Q4_K_S"]["trunk_view"])


def mac_cfg(**over) -> dict:
    cfg = {"exe": "component:strata-q4-lite", "arch": F.ARCH, "backend": "metal", "model_name": "qwen4-35b-a3b-gsq-rco-q4_k_s",
           "args": ["--pack", "/p", "--native", "/nonexistent/trunk40-GSQ-RCO-Q4_K_S.gguf", "--kv", "int8", "--max-context", "8192"], "env": dict(F.METAL_ENV)}
    cfg.update(over)
    return cfg


class Package:
    """An installed q4_lite engine package of `version` whose BUILD.json says `verify` (None: no key): the cap must not care."""

    def __init__(self, version="0.1.84", verify=64):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        if verify is not None:
            (root / "BUILD.json").write_text(json.dumps({"version": version, "verify_max_t": verify}), encoding="utf-8")
        self.have = [SimpleNamespace(version=version, raw={"version": version}, root=root)]

    def __enter__(self):
        self.patch = mock.patch("strata_control.shape_engine.installed", lambda shape, components=None: self.have)
        self.patch.start()
        return self

    def __exit__(self, *exc):
        self.patch.stop()
        self.tmp.cleanup()


#: the RAM rule: clamp(1 + floor((0.70 * RAM - footprint at one slot) / price of a slot), 1, 64); footprint at one slot = the model's size + 1.5 GiB work + one slot; a slot = 0.41 GB at 8K x 1.15 scaled with kv_gib(ctx) / kv_gib(8K) (4.76 GB at 128K int8; QA-MAC measured Compact at 4.57)
ULTRA_GB = (qwen4_fit.BUILD_BYTES["Ultra"] - qwen4_fit.STRATA_TRUNK_BYTES + qwen4_fit.METAL_DENSE_BYTES["Ultra"]) / 1e9
RAMS = (16, 24, 36, 48, 64, 96, 128)


class TestRamCap(unittest.TestCase):
    def table(self, model_gb, ctx, kv="int8"):
        return {ram: qwen4_fit.mac_slots_max(ram, model_gb, ctx, kv) for ram in RAMS}

    def test_the_measured_machine_and_its_footprint(self):
        self.assertAlmostEqual(qwen4_fit.mac_footprint_gb(20.924, 8, 8192), 26.0, delta=0.6)    # KQP-MAC measured 26 GB at 8 slots (GSQ-RCO-Q4_K_S, 8K)
        self.assertAlmostEqual(qwen4_fit.mac_slot_gb(8192), 0.41 * 1.15)
        # 64 slots: 26 + 56 * 0.41 = 49 GB measured; the rule puts 64 slots at 49 GB / 0.70 = 70 GB of memory
        self.assertEqual(qwen4_fit.mac_slots_max(76.0, 20.924, 8192), 64)
        self.assertLess(qwen4_fit.mac_slots_max(74.0, 20.924, 8192), 64)

    def test_gsq_like_slots_0_4_gb(self):                             # GSQ-RCO-Q4_K_S (the trunk view the engine maps) at 8K
        self.assertEqual(self.table(GSQ_BYTES / 1e9, 8192), {16: 1, 24: 1, 36: 6, 48: 24, 64: 48, 96: 64, 128: 64})

    def test_gsq_at_32k_and_128k_costs_more_a_slot(self):
        self.assertAlmostEqual(qwen4_fit.mac_slot_gb(32768, "int8"), 1.33, delta=0.01)
        self.assertEqual(self.table(GSQ_BYTES / 1e9, 32768), {16: 1, 24: 1, 36: 2, 48: 8, 64: 17, 96: 33, 128: 50})
        self.assertAlmostEqual(qwen4_fit.mac_slot_gb(131072, "int8"), 4.76, delta=0.02)
        self.assertEqual(self.table(GSQ_BYTES / 1e9, 131072), {16: 1, 24: 1, 36: 1, 48: 2, 64: 4, 96: 9, 128: 14})

    def test_ultra_like_slots_1_8_gb(self):                           # Ultra (31 GB on a Mac) at a long context: about 1.8 GB a slot (QA-MAC)
        self.assertAlmostEqual(ULTRA_GB, 31.0, delta=0.1)
        self.assertEqual(self.table(ULTRA_GB, 131072), {16: 1, 24: 1, 36: 1, 48: 1, 64: 2, 96: 7, 128: 11})
        self.assertEqual(self.table(ULTRA_GB, 32768), {16: 1, 24: 1, 36: 1, 48: 1, 64: 9, 96: 26, 128: 42})
        self.assertEqual(self.table(ULTRA_GB, 8192), {16: 1, 24: 1, 36: 1, 48: 2, 64: 25, 96: 64, 128: 64})

    def test_compact_at_128k_stays_inside_the_measured_footprint(self):
        # QA-MAC, m1002, Compact, 128K, int8, W=64 engine: 9.5 GB at one chat, peak 78.0 GB at --batch 16 under 16 chats = 4.6 GB a slot; 64 slots passed 105 GB.
        compact_gb = (qwen4_fit.BUILD_BYTES["Compact"] - qwen4_fit.STRATA_TRUNK_BYTES + qwen4_fit.METAL_DENSE_BYTES["Compact"]) / 1e9
        self.assertEqual(self.table(compact_gb, 131072), {16: 1, 24: 1, 36: 1, 48: 3, 64: 5, 96: 10, 128: 15})
        for ram, held in self.table(compact_gb, 131072).items():
            self.assertLessEqual(9.5 + held * 4.6, 0.70 * ram + 4.6, ram)            # the measured price at the held count stays within the 70 % (one slot of rounding)
        self.assertLess(qwen4_fit.mac_slots_max(128, compact_gb, 131072, "int8"), 20)     # 64 slots at 128K were never inside a 128 GB Mac
        # the rule must not price the measured point below the measurement: 16 slots = 78 GB, one chat 9.5 GB
        self.assertGreaterEqual(qwen4_fit.mac_footprint_gb(compact_gb, 16, 131072, "int8"), 78.0)
        self.assertGreaterEqual(9.5 + 15 * qwen4_fit.mac_slot_gb(131072, "int8"), 78.0)
        self.assertGreaterEqual(qwen4_fit.mac_slot_gb(131072, "int8"), (78.0 - 9.5) / 15)

    def test_every_measured_tier_point_is_priced_at_or_above_the_measurement(self):
        # QA-MAC, m1002, W=64 engine, int8: (model, context, [(slots, footprint GB)]); the rule's footprint at N slots must not be below the measured one, its slot price not below the measured slope
        compact_gb = (qwen4_fit.BUILD_BYTES["Compact"] - qwen4_fit.STRATA_TRUNK_BYTES + qwen4_fit.METAL_DENSE_BYTES["Compact"]) / 1e9
        points = (("Compact", compact_gb, 131072, ((1, 9.5), (8, 44.0), (12, 61.0), (16, 78.0))),
                  ("Compact", compact_gb, 32768, ((1, 6.2), (8, 16.0), (16, 25.0), (24, 34.0))),
                  ("Ultra", ULTRA_GB, 131072, ((1, 12.0), (8, 46.0), (12, 64.0))),
                  ("Ultra", ULTRA_GB, 32768, ((1, 8.9), (16, 28.0))))
        for name, model_gb, ctx, rows in points:
            for n, measured in rows:
                self.assertGreaterEqual(qwen4_fit.mac_footprint_gb(model_gb, n, ctx, "int8"), measured, (name, ctx, n))
            (n0, f0), (n1, f1) = rows[0], rows[-1]
            self.assertGreaterEqual(qwen4_fit.mac_slot_gb(ctx, "int8"), (f1 - f0) / (n1 - n0), (name, ctx))
            held =qwen4_fit.mac_slots_max(128, model_gb, ctx, "int8")
            self.assertLessEqual(f0 + (held - 1) * (f1 - f0) / (n1 - n0), 0.70 * 128, (name, ctx))      # at the held count the measured slope stays inside 70 % of 128 GB

    def test_a_small_mac_is_never_offered_many(self):
        for model_gb in (8.0, 14.4, 20.9, 40.0, ULTRA_GB):
            for ctx in (8192, 32768, 131072):
                self.assertLessEqual(qwen4_fit.mac_slots_max(16, model_gb, ctx, "int8"), 3, (model_gb, ctx))

    def test_bounds_and_unknowns(self):
        self.assertEqual(qwen4_fit.mac_slots_max(512, 1.0, 8192), 64)
        self.assertEqual(qwen4_fit.mac_slots_max(8, 40.0, 8192), 1)
        for bad in (0, None, "x"):
            self.assertIsNone(qwen4_fit.mac_slots_max(bad, 20.9))
        self.assertIsNone(qwen4_fit.mac_slots_max(128, None))
        prev = 0
        for ram in range(16, 200, 4):                                   # never fewer with more memory
            n = qwen4_fit.mac_slots_max(ram, 20.9, 8192)
            self.assertGreaterEqual(n, prev)
            prev = n

    def test_the_model_size_comes_from_the_file_then_the_pins(self):
        cfg = mac_cfg()
        self.assertAlmostEqual(F.mac_model_gb(cfg), GSQ_BYTES / 1e9, places=6)         # no file on this machine: the build's pinned trunk view
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp) / "trunk40-GSQ-RCO-Q4_K_S.gguf"
            f.write_bytes(b"\0" * 4096)
            args = ["--pack", tmp, "--native", str(f)]
            self.assertAlmostEqual(F.mac_model_gb(cfg, args), 4096 / 1e9)
            self.assertAlmostEqual(F.mac_model_gb(cfg, args + ["--mtp", "x"]), 4096 / 1e9 + qwen4_fit.MTP_BYTES / 1e9)
        ultra = mac_cfg(model_name="qwen4-35b-a3b-ultra", args=["--model", "/x/Qwen4-35B-A3B-Ultra.strata"])
        self.assertAlmostEqual(F.mac_model_gb(ultra), ULTRA_GB, places=6)
        self.assertIsNone(F.mac_model_gb(mac_cfg(model_name="other", args=[])))

    def test_slots_max_of_a_start_reads_ram_context_and_kv(self):
        cfg = mac_cfg()                                                 # 8K, int8
        for ram, want in ((16, 1), (24, 1), (36, 6), (48, 24), (64, 48), (96, 64), (128, 64)):
            self.assertEqual(F.mac_slots_max(cfg, ram_gb=ram), want, ram)
        wide = mac_cfg(args=[*mac_cfg()["args"][:-1], "131072"])
        self.assertEqual(F.mac_slots_max(wide, ram_gb=128), 14)
        fp16 = mac_cfg(args=[*mac_cfg()["args"][:3], "--kv", "fp16", "--max-context", "32768"])
        self.assertLess(F.mac_slots_max(fp16, ram_gb=64), F.mac_slots_max(mac_cfg(args=[*mac_cfg()["args"][:3], "--max-context", "32768"]), ram_gb=64))
        ultra = mac_cfg(model_name="qwen4-35b-a3b-ultra", args=["--model", "/x/Qwen4-35B-A3B-Ultra.strata", "--max-context", "131072", "--kv", "int8"])
        self.assertEqual({r: F.mac_slots_max(ultra, ram_gb=r) for r in (36, 64, 96, 128)}, {36: 1, 64: 2, 96: 7, 128: 11})

    def test_unknown_memory_is_none(self):
        with mock.patch("strata_control.mac_fit.mac_info", return_value={"ram_gb": 0}):
            self.assertIsNone(F.mac_slots_max(mac_cfg()))


class TestParallelArgs(unittest.TestCase):
    def setUp(self):
        patcher = mock.patch("sys.platform", "darwin")
        patcher.start()
        self.addCleanup(patcher.stop)
        patcher = mock.patch.dict(os.environ, {}, clear=False)
        patcher.start()
        self.addCleanup(patcher.stop)
        os.environ.pop("STRATA_BATCH_MTP", None)

    def run_args(self, cfg, ram, **kw):
        buf = io.StringIO()
        with redirect_stdout(buf):
            out = engines.parallel_args(cfg, list(cfg["args"]), ram_gb=ram, **kw)
        return out, buf.getvalue()

    COMPACT_128K = dict(model_name="qwen4-35b-a3b-compact", args=["--model", "/x/Qwen4-35B-A3B-Compact.strata", "--max-context", "131072", "--kv", "int8"])
    GSQ_128K = dict(args=["--pack", "/p", "--native", "/nonexistent/trunk40-GSQ-RCO-Q4_K_S.gguf", "--kv", "int8", "--max-context", "131072"])

    def test_cap_table_for_64_asked(self):
        # the cap alone never lifts the engine's own 8 rows: the count passed is min(cap, 8), one line naming the lower of the two
        for ram, held in ((16, 1), (24, 1), (36, 6), (48, 24), (64, 48), (96, 64), (128, 64)):             # GSQ at 8K
            used = min(held, 8)
            out, said = self.run_args(mac_cfg(parallel=64), ram)
            self.assertEqual(out, ["--batch", str(used)] if used > 1 else [], ram)                   # no floor of 8; one slot = no --batch
            self.assertEqual(said.count("it will use"), 1, said)                                     # ONE line
            self.assertIn(f"holds about {held} requests" if held < 8 else "engine runs at most 8 requests", said)
            self.assertIn(f"it will use {used}", said)

    def test_36_and_48_gb_at_compact_128k(self):
        # 8 slots at 128K are 44 GB (QA-MAC): they do not fit a 36 or 48 GB Mac inside 70 %
        for extra, held48 in ((self.COMPACT_128K, 3), (self.GSQ_128K, 2)):
            for ram, want in ((36, 1), (48, held48)):
                for asked in (8, 16, 64):
                    out, said = self.run_args(mac_cfg(parallel=asked, **extra), ram)
                    self.assertEqual(out, ["--batch", str(want)] if want > 1 else [], (ram, asked))
                    self.assertIn(f"holds about {want} requests", said)
                    self.assertLessEqual(9.5 + (want - 1) * 4.57, 0.70 * ram)                         # QA-MAC's measured Compact price at the count the Control passes

    def test_the_cap_does_not_depend_on_the_engine_package(self):
        # a W=64 package, a W=8 package (no verify_max_t), an older one and none installed: the same count
        for version, verify in (("0.1.84", 64), ("0.1.84", 8), ("0.1.84", None), ("0.1.83", 64)):
            with Package(version, verify):
                for ram, want in ((36, 1), (48, 3), (64, 5)):
                    out, _said = self.run_args(mac_cfg(parallel=8, **self.COMPACT_128K), ram)
                    self.assertEqual(out, ["--batch", str(want)] if want > 1 else [], (version, verify, ram))
        with mock.patch("strata_control.shape_engine.installed", side_effect=AssertionError("the cap read the engine")):
            self.assertEqual(self.run_args(mac_cfg(parallel=8, **self.COMPACT_128K), 48)[0], ["--batch", "3"])

    def test_it_only_lowers_the_count(self):
        out, said = self.run_args(mac_cfg(parallel=4), 128)                                       # 8K GSQ holds 64 on 128 GB: 4 asked, 4 passed, nothing said
        self.assertEqual((out, said), (["--batch", "4"], ""))
        self.assertEqual(self.run_args(mac_cfg(parallel=1), 128), ([], ""))
        out, said = self.run_args(mac_cfg(parallel=8, **self.COMPACT_128K), 128)                  # 15 held at 128K: 8 asked, 8 passed
        self.assertEqual((out, said), (["--batch", "8"], ""))

    def test_a_cap_of_one_says_so_once(self):
        out, said = self.run_args(mac_cfg(parallel=8), 16)
        self.assertEqual(out, [])
        self.assertEqual(said.count("[strata]"), 1)
        self.assertIn("it will use 1", said)

    def test_above_the_caps_the_old_line_and_count(self):
        out, said = self.run_args(mac_cfg(parallel=64), 128)                                      # 64 held at 8K on 128 GB: the cap does not bind, the engine's own 8 does
        self.assertEqual(out, ["--batch", "8"])
        self.assertEqual(said.count("it will use"), 1)
        self.assertIn("at most 8 requests", said)

    def test_ultra_on_the_same_macs(self):
        ultra = dict(model_name="qwen4-35b-a3b-ultra", args=["--model", "/x/Qwen4-35B-A3B-Ultra.strata", "--max-context", "131072", "--kv", "int8"])
        got = {ram: self.run_args(mac_cfg(parallel=64, **ultra), ram)[0] for ram in (36, 64, 96, 128)}
        self.assertEqual(got, {36: [], 64: ["--batch", "2"], 96: ["--batch", "7"], 128: ["--batch", "8"]})

    def test_unknown_memory_keeps_the_old_path(self):
        with mock.patch("strata_control.mac_fit.mac_info", return_value={"ram_gb": 0}):
            out, said = self.run_args(mac_cfg(parallel=64), None)
            self.assertEqual(out, ["--batch", "64"])
            self.assertIn("at most 8 requests", said)

    def test_not_a_mac_not_qwen4(self):
        out, said = self.run_args(mac_cfg(parallel=12, backend="cuda"), 16)
        self.assertEqual(out, ["--batch", "12"])
        self.assertIn("at most 8 requests", said)
        out, said = self.run_args(mac_cfg(parallel=12, arch="flash_next", exe="component:strata"), 16)
        self.assertEqual(out, ["--batch", "12"])
        self.assertIn("at most 8 requests", said)
        with mock.patch("sys.platform", "linux"):
            out, said = self.run_args(mac_cfg(parallel=12), 16)
            self.assertEqual(out, ["--batch", "12"])
            self.assertIn("at most 8 requests", said)

    def test_a_tier_is_priced_by_its_pins_not_by_the_small_gguf_it_names(self):
        # QA-MAC, m1002 2026-12-17: a Mac's run config for a .strata tier names `--native <Tier>.gguf`, only the converted dense half (a few GB); the file's size priced Compact at 5 GB and the cap picked 4 / 5 / 8 / 17 slots
        # at 36 / 48 / 64 / 128 GB for Compact 128K (the measured Compact: 9.5 GB at one chat, 4.57 GB a slot: 4 slots = 27 GB, over 70 % of 36).  The pinned size (16.1 GB) gives 1 / 3 / 5 / 15.
        with tempfile.TemporaryDirectory() as tmp:
            dense = Path(tmp) / "Compact.gguf"
            dense.write_bytes(b"\0" * 5000)
            cfg = mac_cfg(model_name="qwen4-35b-a3b-compact", args=["--pack", tmp, "--native", str(dense), "--kv", "int8", "--max-context", "131072"])
            self.assertGreater(F.mac_model_gb(cfg), 16.0)
            self.assertEqual({r: F.mac_slots_max(cfg, ram_gb=r) for r in (36, 48, 64, 128)}, {36: 1, 48: 3, 64: 5, 128: 15})
            for ram, want in ((36, 1), (48, 3), (64, 5), (128, 8)):                                  # the count passed: min(cap, the engine's 8)
                out, _said = self.run_args({**cfg, "parallel": 64}, ram)
                self.assertEqual(out, ["--batch", str(want)] if want > 1 else [], ram)
            # Compact 32K at 36 GB: 5 slots; Ultra 128K at 64 GB: 2 slots
            c32 = {**cfg, "args": ["--pack", tmp, "--native", str(dense), "--kv", "int8", "--max-context", "32768"]}
            self.assertEqual(F.mac_slots_max(c32, ram_gb=36), 5)
            (Path(tmp) / "Ultra.gguf").write_bytes(b"\0" * 7000)
            ultra = mac_cfg(model_name="qwen4-35b-a3b-ultra", args=["--pack", tmp, "--native", str(Path(tmp) / "Ultra.gguf"), "--kv", "int8", "--max-context", "131072"])
            self.assertEqual(F.mac_slots_max(ultra, ram_gb=64), 2)

    def test_another_backend_never_reaches_the_mac_rule(self):
        # CUDA, HIP, SYCL (and a platform that is not a Mac): mac_parallel_cap answers None before it reads the Mac's memory or prices anything
        class Reached(BaseException):                                                                # not an Exception: mac_parallel_cap's own `except Exception` cannot hide it
            pass
        boom = Reached("the Mac rule ran for a start that is not a Qwen4 start on Metal")
        with mock.patch("strata_control.mac_fit.mac_info", side_effect=boom), mock.patch.object(F, "mac_slots_max", side_effect=boom), mock.patch.object(qwen4_fit, "mac_slots_max", side_effect=boom):
            for backend in ("cuda", "hip", "sycl", None, ""):
                cfg = mac_cfg(parallel=64, backend=backend)
                self.assertIsNone(engines.mac_parallel_cap(cfg, cfg["args"], ram_gb=16), backend)
                out, said = self.run_args(cfg, None)
                self.assertEqual(out, ["--batch", "64"], backend)                                   # the old path: the engine's own 8 and its line
                self.assertIn("at most 8 requests", said)
            with mock.patch("sys.platform", "linux"):
                cfg = mac_cfg(parallel=64)
                self.assertIsNone(engines.mac_parallel_cap(cfg, cfg["args"], ram_gb=16))
            cfg = mac_cfg(parallel=64, arch="flash_next", exe="component:strata")                    # a Mac, another model
            self.assertIsNone(engines.mac_parallel_cap(cfg, cfg["args"], ram_gb=16))

    def test_the_args_own_batch_still_wins(self):
        cfg = mac_cfg(parallel=64)
        self.assertEqual(engines.parallel_args(cfg, [*cfg["args"], "--batch", "3"], ram_gb=128), [])


if __name__ == "__main__":
    unittest.main()
