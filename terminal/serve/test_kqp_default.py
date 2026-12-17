"""0.2.34 X4: the KQP switches are on by default for parallel chats (serve/kqp_default.py).

On: NVIDIA + a W=128 package (STRATA_KQP_PARALLEL=1 + STRATA_KQP_CUDA=1), Intel Arc Pro B70 + a W=128 SYCL package (STRATA_KQP_B70=1), Radeon AI PRO R9700 + a
K-quant GGUF tier + "parallel" 2 or more (STRATA_KQP_R9700=1 + _EXACT=1).  Off: a W=8 package, a package without the key, an engine too old, a name of the person's
(any value, 0 too), another card, another backend, a .strata tier on the R9700.  The VRAM guard: 24 GB -> at most 32 requests (with one line), 48 GB -> 64.
"""
from __future__ import annotations

import contextlib
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from serve import kqp_default as kd
from serve import qwen4_kind, server
from serve.server_parts import engines
from strata_control import qwen4_family

REAL_ENGINE_HAS = qwen4_family.engine_has
REAL_ON_WINDOWS = kd.on_windows


def engine_has_only_kqp(engine):
    """qwen4_family.engine_has with the KQP features answered `engine` and every other feature as it is."""
    def has(feature, components=None):
        return engine if str(feature).startswith("kqp_") else REAL_ENGINE_HAS(feature, components)
    return mock.patch.object(qwen4_family, "engine_has", has)


RTX3090 = {"arch": "sm_86", "mib": 24576, "name": "NVIDIA GeForce RTX 3090"}
A6000 = {"arch": "sm_86", "mib": 49140, "name": "NVIDIA RTX A6000"}
RTX5090 = {"arch": "sm_120", "mib": 32607, "name": "NVIDIA GeForce RTX 5090"}
B70 = {"arch": "bmg-g31", "mib": 32000, "name": "Intel Arc Pro B70"}
R9700 = {"arch": "gfx1201", "mib": 32624}
RX9070 = {"arch": "gfx1201", "mib": 16304}


def cfg_cuda(**kw) -> dict:
    return {"exe": "component:strata-q4-lite", "arch": "qwen4exp_q4_lite", "model_name": "qwen4-35b-a3b-gsq-rco-q4_k_s", "backend": "cuda", "parallel": 8,
            "args": ["--kv", "int8", "--max-context", "131072"], **kw}


def cfg_for(backend: str, model: str = "qwen4-35b-a3b-gsq-rco-q4_k_s", **kw) -> dict:
    return cfg_cuda(backend=backend, model_name=model, **kw)


def decide(cfg, env=None, *, cards, window=128, engine=True, args=None, vram=kd._READ):
    """kd.decide with the PC and the package replaced: `cards`, the package's verify_max_t (`window`, None = no key) and whether the engine version has the feature."""
    with engine_has_only_kqp(engine):
        return kd.decide(cfg, {} if env is None else env, args=args, cards=cards, window=window, vram_mib=vram)


@contextlib.contextmanager
def pc(cards, window=128, engine=True):
    """The whole PC for code that reaches decide() through the server (engines.parallel_args, qwen4_kind, child_env)."""
    real = kd._decide

    def fake(cfg, env, args, c, v, w):
        return real(cfg, env, args, cards, v, window)
    with engine_has_only_kqp(engine), mock.patch.object(kd, "_decide", fake):
        yield


class CleanEnv(unittest.TestCase):
    def setUp(self):
        patcher = mock.patch.dict(os.environ, {}, clear=False)
        patcher.start()
        self.addCleanup(patcher.stop)
        for name in sum((list(v) for v in kd.FAMILY_NAMES.values()), []) + ["STRATA_BATCH_MTP", "STRATA_KQP_B70_BURST_ADMIT"]:
            os.environ.pop(name, None)


class TestNvidia(CleanEnv):
    def test_on_with_a_wide_package(self):
        d = decide(cfg_cuda(), cards=[RTX3090])
        self.assertIsNotNone(d)
        self.assertEqual(d.family, "nvidia")
        self.assertEqual(d.env, {"STRATA_KQP_PARALLEL": "1", "STRATA_KQP_CUDA": "1"})
        self.assertEqual(decide(cfg_cuda(), cards=[RTX5090]).family, "nvidia")
        self.assertIsNotNone(decide(cfg_cuda(), cards=[{"arch": "sm_89", "mib": 24564, "name": "RTX 4090"}], window=256))

    def test_an_nv8211_default_in_force_keeps_kqp_off(self):
        # the FASTSET default (STRATA_SM120_PERF=1, main-route Compact on a 5080 / 5090 / PRO 6000) and the other #8211 names: no unmeasured combination
        for name in kd.NV8211_NAMES:
            self.assertIsNone(decide(cfg_cuda(), {name: "1"}, cards=[RTX5090]), name)
            self.assertIsNotNone(decide(cfg_cuda(), {name: "0"}, cards=[RTX5090]), name)       # =0 is the released path
        self.assertEqual(set(kd.NV8211_NAMES), {"STRATA_NV8211", "STRATA_SM120_PERF", "STRATA_SM120_5070", "STRATA_SM120_UNMEASURED", "STRATA_SM121_PERF", "STRATA_SM89_PERF",
                                                "STRATA_SM86_PERF"})
        with engine_has_only_kqp(True):
            self.assertIsNone(kd.decide(cfg_cuda(env={"STRATA_SM120_PERF": "1"}), None, cards=[RTX5090], window=128))
        env = {"STRATA_SM120_PERF": "1"}
        with pc([RTX5090]), contextlib.redirect_stdout(io.StringIO()):
            kd.with_kqp_default_env(cfg_cuda(), cfg_cuda()["args"], env)
        self.assertEqual(env, {"STRATA_SM120_PERF": "1"})
        with mock.patch.object(kd, "on_windows", return_value=True):
            self.assertIsNotNone(decide(cfg_for("sycl"), {"STRATA_SM120_PERF": "1"}, cards=[B70]))       # only the NVIDIA family looks at them
        self.assertIsNotNone(decide(cfg_cuda(), {}, cards=[RTX5090]))

    def test_main_route_compact_on_a_w8_engine_never_gets_kqp(self):
        compact = cfg_cuda(model_name="qwen4-35b-a3b-compact", args=["--model", "Qwen4-35B-A3B-Compact.strata", "--kv", "int8"], parallel=16)
        for window in (8, None):
            for env in ({}, {"STRATA_SM120_PERF": "1"}):
                for card in (RTX5090, RTX3090):
                    self.assertIsNone(decide(compact, env, cards=[card], window=window), (window, env, card["arch"]))

    def test_a_single_chat_is_on_with_the_wide_package(self):
        # 5070 / 3090 controls: W=128 + KQP on + --lookup-max-t 12 is bit-identical to 0.2.33 and KQP on is not slower at C1: every W=128 start, any parallel count
        for cfg in (cfg_cuda(parallel=1), cfg_cuda(parallel=None), cfg_cuda(parallel=1, args=["--batch", "1"]), cfg_cuda(parallel=2), cfg_cuda(parallel=1, args=["--batch", "4"])):
            self.assertEqual(decide(cfg, cards=[RTX3090]).env, {"STRATA_KQP_PARALLEL": "1", "STRATA_KQP_CUDA": "1"})
        self.assertFalse(kd.NEEDS_PARALLEL["nvidia"])
        self.assertFalse(kd.NEEDS_PARALLEL["b70"])
        self.assertTrue(kd.NEEDS_PARALLEL["r9700"])

    def test_off_without_a_wide_package(self):
        self.assertIsNone(decide(cfg_cuda(), cards=[RTX3090], window=8))          # the X2 package (W=8)
        self.assertIsNone(decide(cfg_cuda(), cards=[RTX3090], window=64))
        self.assertIsNone(decide(cfg_cuda(), cards=[RTX3090], window=None))      # a default build writes no key

    def test_off_with_an_engine_too_old(self):
        self.assertIsNone(decide(cfg_cuda(), cards=[RTX3090], engine=False))
        with mock.patch.object(qwen4_family, "installed_engine_version", return_value="0.1.83"):
            self.assertFalse(qwen4_family.engine_has("kqp_default"))
        with mock.patch.object(qwen4_family, "installed_engine_version", return_value="0.1.84"):
            self.assertTrue(qwen4_family.engine_has("kqp_default"))
        with mock.patch.object(qwen4_family, "installed_engine_version", return_value=None):
            self.assertFalse(qwen4_family.engine_has("kqp_default"))

    def test_the_persons_value_wins(self):
        for env in ({"STRATA_KQP_PARALLEL": "0"}, {"STRATA_KQP_PARALLEL": "1"}, {"STRATA_KQP_PARALLEL": ""}, {"STRATA_KQP_CUDA": "0"}, {"STRATA_KQP_CUDA": "1"},
                    {"STRATA_KQP_PARALLEL_EXACT": "0"}, {"STRATA_KQP_CUDA_FAST": "1"}):
            self.assertIsNone(decide(cfg_cuda(), env, cards=[RTX3090]), env)
        # the run config's env counts the same (the process environment under it)
        with engine_has_only_kqp(True):
            self.assertIsNone(kd.decide(cfg_cuda(env={"STRATA_KQP_PARALLEL": "0"}), None, cards=[RTX3090], window=128))
        os.environ["STRATA_KQP_CUDA"] = "0"
        with engine_has_only_kqp(True):
            self.assertIsNone(kd.decide(cfg_cuda(), None, cards=[RTX3090], window=128))

    def test_other_cards_and_backends_get_nothing(self):
        self.assertIsNone(decide(cfg_cuda(), cards=[{"arch": "sm_75", "mib": 11264, "name": "RTX 2080 Ti"}]))
        self.assertIsNone(decide(cfg_cuda(), cards=[{"arch": "sm_80", "mib": 40960, "name": "A100"}]))
        self.assertIsNone(decide(cfg_cuda(), cards=[{"arch": "sm_86", "mib": 0, "name": "memory unknown"}]))
        self.assertIsNone(decide(cfg_cuda(), cards=[]))
        self.assertIsNone(decide(cfg_cuda(), cards=[RTX3090, RTX3090]))                   # several cards and none named: which one is not known
        self.assertIsNone(decide(cfg_cuda(gpu=[0, 1]), cards=[RTX3090, RTX3090]))        # a layer split: not measured
        self.assertIsNotNone(decide(cfg_cuda(gpu=1), cards=[RTX3090, A6000]))
        self.assertEqual(decide(cfg_cuda(gpu=1), cards=[RTX3090, A6000]).slot_cap, 64)
        for backend in ("metal", "cpu", "vulkan"):
            self.assertIsNone(decide(cfg_for(backend), cards=[RTX3090]), backend)
        self.assertIsNone(decide({**cfg_cuda(), "arch": "other", "exe": "strata", "model_name": "qwen3-8b"}, cards=[RTX3090]))          # not a Qwen4 config

    def test_the_vram_guard(self):
        self.assertEqual(kd.slot_cap(24576), 32)
        self.assertEqual(kd.slot_cap(16384), 32)
        self.assertEqual(kd.slot_cap(49140), 64)
        self.assertEqual(kd.slot_cap(32607), 64)
        self.assertEqual(kd.slot_cap(None), 32)
        self.assertEqual(decide(cfg_cuda(), cards=[RTX3090]).slot_cap, 32)
        self.assertEqual(decide(cfg_cuda(), cards=[A6000]).slot_cap, 64)
        self.assertEqual(decide(cfg_cuda(), cards=[RTX5090]).slot_cap, 64)


class TestParallelArgs(CleanEnv):
    def run_parallel(self, cfg, args=None):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            got = engines.parallel_args(cfg, list(args if args is not None else cfg.get("args") or []))
        return got, out.getvalue()

    def test_24gb_card_is_capped_at_32_with_one_line(self):
        with pc([RTX3090]):
            got, said = self.run_parallel(cfg_cuda(parallel=48))
            self.assertEqual(got, ["--batch", "32"])
            self.assertEqual(said.count("\n"), 1)
            self.assertIn('"parallel": 48', said)
            self.assertIn("24 GB", said)
            self.assertIn("at most 32", said)
            self.assertIn("STRATA_KQP_PARALLEL", said)
            got, said = self.run_parallel(cfg_cuda(parallel=100))
            self.assertEqual(got, ["--batch", "32"])
            got, said = self.run_parallel(cfg_cuda(parallel=32))
            self.assertEqual((got, said), (["--batch", "32"], ""))
            got, said = self.run_parallel(cfg_cuda(parallel=16))
            self.assertEqual((got, said), (["--batch", "16"], ""))

    def test_48gb_card_gets_64(self):
        with pc([A6000]):
            got, said = self.run_parallel(cfg_cuda(parallel=48))
            self.assertEqual((got, said), (["--batch", "48"], ""))
            got, said = self.run_parallel(cfg_cuda(parallel=64))
            self.assertEqual((got, said), (["--batch", "64"], ""))
            got, said = self.run_parallel(cfg_cuda(parallel=90))
            self.assertEqual(got, ["--batch", "64"])
            self.assertIn("at most 64", said)

    def test_the_persons_switch_is_not_capped(self):
        os.environ["STRATA_KQP_PARALLEL"] = "1"
        with pc([RTX3090]):
            got, said = self.run_parallel(cfg_cuda(parallel=48))
        self.assertEqual((got, said), (["--batch", "48"], ""))
        with pc([RTX3090]):
            got, said = self.run_parallel(cfg_cuda(parallel=48, env={"STRATA_KQP_PARALLEL": "1"}))
        self.assertEqual((got, said), (["--batch", "48"], ""))

    def test_nothing_changes_without_the_default(self):
        with pc([RTX3090], window=8):
            got, said = self.run_parallel(cfg_cuda(parallel=48))
        self.assertEqual(got, ["--batch", "48"])
        self.assertIn("at most 8", said)                              # the 0.2.33 line
        self.assertEqual(engines.parallel_args({"parallel": 4}, []), ["--batch", "4"])
        self.assertEqual(engines.parallel_args({"parallel": 1}, []), [])

    def test_a_wide_package_with_kqp_off_says_16_not_8(self):
        with tempfile.TemporaryDirectory() as tmp:
            exe = Path(tmp) / "strata"
            exe.write_bytes(b"x")
            (Path(tmp) / "BUILD.json").write_text(json.dumps({"verify_max_t": 128}), encoding="utf-8")
            cfg = cfg_cuda(parallel=20, exe=str(exe), env={"STRATA_KQP_PARALLEL": "0"})          # the person's opt-out: the Control's default is not in force
            got, said = self.run_parallel(cfg)
            self.assertEqual(got, ["--batch", "20"])
            self.assertIn("at most 16", said)
            self.assertNotIn("at most 8", said)
            got, said = self.run_parallel({**cfg, "parallel": 16})
            self.assertEqual((got, said), (["--batch", "16"], ""))
            (Path(tmp) / "BUILD.json").write_text(json.dumps({"verify_max_t": 8}), encoding="utf-8")
            got, said = self.run_parallel(cfg)
            self.assertIn("at most 8", said)                                                 # an X2 package: the 0.2.33 line
        os.environ["STRATA_KQP_PARALLEL"] = "1"
        got, said = self.run_parallel(cfg_cuda(parallel=48))
        self.assertEqual((got, said), (["--batch", "48"], ""))                                # the person's switch: 64


class TestChildEnv(CleanEnv):
    def apply(self, cfg, cards, window=128, env=None, engine=True):
        out = io.StringIO()
        env = {} if env is None else env
        with pc(cards, window, engine), contextlib.redirect_stdout(out):
            kd.with_kqp_default_env(cfg, cfg["args"], env)
        return env, out.getvalue()

    def test_nvidia_on_says_so_once(self):
        env, said = self.apply(cfg_cuda(), [RTX3090])
        self.assertEqual(env, {"STRATA_KQP_PARALLEL": "1", "STRATA_KQP_CUDA": "1"})
        self.assertEqual(said.count("\n"), 1)
        self.assertIn("STRATA_KQP_PARALLEL=1", said)

    def test_the_persons_value_is_kept(self):
        env, said = self.apply(cfg_cuda(), [RTX3090], env={"STRATA_KQP_PARALLEL": "0"})
        self.assertEqual(env, {"STRATA_KQP_PARALLEL": "0"})
        self.assertEqual(said, "")

    def test_w8_package_gets_no_switch(self):
        env, said = self.apply(cfg_cuda(), [RTX3090], window=8)
        self.assertEqual((env, said), ({}, ""))

    def test_server_child_env_has_the_switches(self):
        cfg = cfg_cuda()
        with pc([RTX3090]), contextlib.redirect_stdout(io.StringIO()):
            env = server.child_env(cfg)
        self.assertEqual(env.get("STRATA_KQP_PARALLEL"), "1")
        self.assertEqual(env.get("STRATA_KQP_CUDA"), "1")
        with pc([RTX3090], window=8), contextlib.redirect_stdout(io.StringIO()):
            env = server.child_env(cfg_cuda())
        self.assertNotIn("STRATA_KQP_PARALLEL", env)
        self.assertNotIn("STRATA_KQP_CUDA", env)
        with pc([RTX3090]), contextlib.redirect_stdout(io.StringIO()):
            env = server.child_env(cfg_cuda(env={"STRATA_KQP_PARALLEL": "0"}))
        self.assertEqual(env.get("STRATA_KQP_PARALLEL"), "0")
        self.assertNotIn("STRATA_KQP_CUDA", env)


class TestIntelB70(CleanEnv):
    """Windows only (0.2.34: no Linux Arc card to test on; Linux Intel keeps the W=8 SYCL packages and the switch off)."""

    def setUp(self):
        super().setUp()
        patcher = mock.patch.object(kd, "on_windows", return_value=True)
        patcher.start()
        self.addCleanup(patcher.stop)

    def cfg(self, **kw):
        return cfg_for("sycl", **kw)

    def test_linux_is_off_with_or_without_the_key(self):
        with mock.patch.object(kd, "on_windows", return_value=False):
            self.assertIsNone(decide(self.cfg(), cards=[B70], window=None))      # Linux SYCL, no verify_max_t
            self.assertIsNone(decide(self.cfg(), cards=[B70], window=128))       # Linux SYCL, verify_max_t 128: still off
            env = {}
            with pc([B70], 128), contextlib.redirect_stdout(io.StringIO()):
                kd.with_kqp_default_env(self.cfg(), self.cfg()["args"], env)
            self.assertEqual(env, {})
            self.assertFalse(kd.parallel_on(self.cfg()))

    def test_a_single_chat_is_on_too(self):
        self.assertIsNotNone(decide(self.cfg(parallel=1), cards=[B70]))           # its C1 was measured faster (prefill +8.9%, decode +4.2%)
        self.assertIsNotNone(decide(self.cfg(parallel=None), cards=[B70]))

    def test_windows_needs_the_key(self):
        self.assertIsNotNone(decide(self.cfg(), cards=[B70], window=128))        # Windows SYCL, 128: on
        self.assertIsNone(decide(self.cfg(), cards=[B70], window=None))          # Windows SYCL, key missing: off

    def test_the_platform_helper(self):
        for plat, want in (("win32", True), ("linux", False), ("darwin", False)):
            with mock.patch.object(kd.sys, "platform", plat):
                self.assertEqual(REAL_ON_WINDOWS(), want, plat)         # the real helper (setUp patches kd.on_windows)
        self.assertTrue(kd.B70_WINDOWS_ONLY)

    def test_windows_only_does_not_touch_the_other_families(self):
        with mock.patch.object(kd, "on_windows", return_value=False):
            self.assertIsNotNone(decide(cfg_cuda(), cards=[RTX3090]))
            self.assertIsNotNone(decide(cfg_for("hip", parallel=8), cards=[R9700], window=64))

    def test_on_with_a_wide_sycl_package(self):
        d = decide(self.cfg(), cards=[B70])
        self.assertEqual(d.family, "b70")
        self.assertEqual(d.env, {"STRATA_KQP_B70": "1"})
        self.assertNotIn("STRATA_KQP_B70_BURST_ADMIT", d.env)             # the burst admission is never set here
        self.assertEqual(d.slot_cap, 64)
        env = {}
        with pc([B70]), contextlib.redirect_stdout(io.StringIO()):
            kd.with_kqp_default_env(self.cfg(), self.cfg()["args"], env)
        self.assertEqual(env, {"STRATA_KQP_B70": "1"})

    def test_off(self):
        self.assertIsNone(decide(self.cfg(), cards=[B70], window=8))
        self.assertIsNone(decide(self.cfg(), cards=[B70], window=None))
        self.assertIsNone(decide(self.cfg(), cards=[B70], engine=False))
        self.assertIsNone(decide(self.cfg(), cards=[{"arch": "bmg-g21", "mib": 12288, "name": "Arc B580"}]))
        self.assertIsNone(decide(self.cfg(), cards=[{"arch": "acm-g10", "mib": 8192, "name": "Arc A750"}]))
        self.assertIsNone(decide(self.cfg(), cards=[B70, B70]))
        for env in ({"STRATA_KQP_B70": "0"}, {"STRATA_KQP_B70": "1"}, {"STRATA_KQP_B70_EXACT": "0"}):
            self.assertIsNone(decide(self.cfg(), env, cards=[B70]), env)

    def test_a_person_with_the_burst_admission_keeps_it_theirs(self):
        d = decide(self.cfg(), {"STRATA_KQP_B70_BURST_ADMIT": "1"}, cards=[B70])
        self.assertEqual(d.env, {"STRATA_KQP_B70": "1"})                  # not touched either way


class TestR9700(CleanEnv):
    def cfg(self, model="qwen4-35b-a3b-gsq-rco-q4_k_s", parallel=32, **kw):
        return cfg_for("hip", model, parallel=parallel, **kw)

    def test_on_for_gguf_with_parallel(self):
        for n in (2, 32, 64):
            d = decide(self.cfg(parallel=n), cards=[R9700], window=64)
            self.assertIsNotNone(d, n)
            self.assertEqual(d.env, {"STRATA_KQP_R9700": "1", "STRATA_KQP_R9700_EXACT": "1"})
            self.assertEqual(d.slot_cap, 64)
        self.assertIsNotNone(decide(self.cfg(), cards=[R9700, R9700], window=64))
        self.assertIsNotNone(decide(self.cfg(model="qwen4-35b-a3b-ud-q4_k_xl"), cards=[R9700], window=64))
        # the key absent: the rx9070 package is W=64 by itself, the engine version decides
        self.assertIsNotNone(decide(self.cfg(), cards=[R9700], window=None))
        self.assertIsNone(decide(self.cfg(), cards=[R9700], window=None, engine=False))
        self.assertIsNotNone(decide(self.cfg(), cards=[R9700], window=128))

    def test_off(self):
        self.assertIsNone(decide(self.cfg(parallel=1), cards=[R9700], window=64))           # one request
        self.assertIsNone(decide(self.cfg(parallel=None), cards=[R9700], window=64))
        for tier in ("compact", "balanced", "ultra"):
            for n in (1, 2, 32, 64):
                self.assertIsNone(decide(self.cfg(model="qwen4-35b-a3b-" + tier, parallel=n), cards=[R9700], window=64), (tier, n))
        self.assertIsNone(decide(self.cfg(), cards=[R9700], window=32))                      # a window narrower than 64
        self.assertIsNone(decide(self.cfg(), cards=[RX9070], window=64))                     # 16 GB RX 9070
        self.assertIsNone(decide(self.cfg(), cards=[{"arch": "gfx1100", "mib": 24576}], window=64))
        self.assertIsNone(decide(self.cfg(), cards=[{"arch": "gfx1151", "mib": 65536}], window=64))
        self.assertIsNone(decide(self.cfg(), cards=[R9700, {"arch": "gfx1100", "mib": 24576}], window=64))   # every card must be one
        self.assertIsNone(decide(self.cfg(), cards=[], window=64))
        self.assertIsNone(decide(self.cfg(gpu=[0, 1]), cards=[R9700, R9700], window=64))
        for env in ({"STRATA_KQP_R9700": "0"}, {"STRATA_KQP_R9700": "1"}, {"STRATA_KQP_R9700_EXACT": "0"}):
            self.assertIsNone(decide(self.cfg(), env, cards=[R9700], window=64), env)

    def test_the_tier_list_is_one_constant(self):
        self.assertEqual(kd.STRATA_TIERS_ON, {"nvidia": (), "b70": (), "r9700": ()})
        with mock.patch.object(kd, "STRATA_TIERS_ON", {**kd.STRATA_TIERS_ON, "r9700": ("Compact",)}):
            self.assertIsNotNone(decide(self.cfg(model="qwen4-35b-a3b-compact"), cards=[R9700], window=64))
            self.assertIsNone(decide(self.cfg(model="qwen4-35b-a3b-ultra"), cards=[R9700], window=64))

    def test_nvidia_card_gets_nothing_of_it(self):
        self.assertIsNone(decide(cfg_cuda(backend="hip"), cards=[RTX3090], window=64))


class TestTiers(CleanEnv):
    """KQP is for the K-quant GGUF tiers only; the .strata tiers (Compact / Balanced / Ultra) run on the same W=128 packages but keep KQP off (interim), and a single chat on one gets the lookup 12."""
    KQP = {"STRATA_KQP_PARALLEL": "1", "STRATA_KQP_CUDA": "1"}
    ON = ["--lookup-max-t", "12"]
    STRATA = ("Compact", "Balanced", "Ultra")
    GGUF = ("qwen4-35b-a3b-gsq-rco-q4_k_s", "qwen4-35b-a3b-ud-q4_k_xl", "qwen4-35b-a3b-gsq-rco-iq3_s")

    def cfg(self, model, parallel=1, backend="cuda", **kw):
        return cfg_for(backend, model, parallel=parallel, args=["--kv", "int8", "--max-context", "131072"], **kw)

    def look(self, cfg, args=("--kv", "int8", "--spec", "2"), env=None, window=128, cards=(RTX3090,)):
        with pc(list(cards), window), contextlib.redirect_stdout(io.StringIO()):
            return kd.lookup_args(cfg, list(args), {} if env is None else env, announce=False)

    def test_strata_tiers_single_chat_no_kqp_but_lookup_12(self):
        for tier in self.STRATA:
            cfg = self.cfg("qwen4-35b-a3b-" + tier.lower())
            self.assertIsNone(decide(cfg, {}, cards=[RTX3090], window=128), tier)
            self.assertEqual(self.look(cfg), self.ON, tier)
            env = {}
            with pc([RTX3090]), contextlib.redirect_stdout(io.StringIO()):
                kd.with_kqp_default_env(cfg, cfg["args"], env)
            self.assertEqual(env, {}, tier)
            self.assertEqual(self.look(cfg, cards=(RTX5090,)), self.ON, tier)
            self.assertEqual(self.look(cfg, env={"STRATA_SM120_PERF": "1"}, cards=(RTX5090,)), self.ON, tier)     # the lookup does not depend on the KQP default
            self.assertEqual(self.look(cfg, env={"STRATA_KQP_PARALLEL": "1"}), self.ON, tier)                       # a person's own KQP name is theirs: the flag is a separate thing

    def test_strata_tiers_at_parallel_3_no_kqp_no_lookup(self):
        for tier in self.STRATA:
            cfg = self.cfg("qwen4-35b-a3b-" + tier.lower(), parallel=3)
            self.assertIsNone(decide(cfg, {}, cards=[RTX3090], window=128), tier)
            self.assertEqual(self.look(cfg), [], tier)
            self.assertEqual(self.look(cfg, args=("--kv", "int8", "--spec", "2", "--batch", "3")), [], tier)

    def test_strata_tier_lookup_conditions_still_apply(self):
        cfg = self.cfg("qwen4-35b-a3b-compact")
        for bad in (("--kv", "int8"), ("--spec", "1"), ("--spec", "2", "--suffix-draft", "0"), ("--spec", "2", "--lookup-chain", "2"), ("--spec", "2", "--draft", "dflash2"),
                    ("--spec", "2", "--layer-split", "20"), ("--spec", "2", "--lookup-max-t", "6")):
            self.assertEqual(self.look(cfg, args=bad), [], bad)
        self.assertEqual(self.look(cfg, env={"STRATA_LOOKUP_MAX_T": "0"}), [])
        self.assertEqual(self.look(cfg, window=8), [])                                   # an X2 package: nothing
        self.assertEqual(self.look(cfg, window=None), [])
        for backend in ("sycl", "hip", "metal"):
            self.assertEqual(self.look(self.cfg("qwen4-35b-a3b-compact", backend=backend)), [], backend)

    def test_main_route_converted_tier_files_are_strata_tiers_too(self):
        cfg = {**cfg_cuda(parallel=1), "model_name": "my-copy", "args": ["--pack", "x", "--native", "Compact.gguf", "--kv", "int8"]}
        self.assertIsNone(decide(cfg, {}, cards=[RTX3090], window=128))
        self.assertEqual(self.look(cfg, args=("--native", "Compact.gguf", "--kv", "int8", "--spec", "2")), self.ON)

    def test_gguf_tiers_single_chat_kqp_and_lookup(self):
        for model in self.GGUF:
            cfg = self.cfg(model)
            self.assertEqual(decide(cfg, {}, cards=[RTX3090], window=128).env, self.KQP, model)
            self.assertEqual(self.look(cfg), self.ON, model)

    def test_gguf_tiers_parallel_kqp_and_slot_cap(self):
        for model in self.GGUF:
            cfg = self.cfg(model, parallel=48)
            d = decide(cfg, {}, cards=[RTX3090], window=128)
            self.assertEqual((d.env, d.slot_cap), (self.KQP, 32), model)
            self.assertEqual(decide(cfg, {}, cards=[A6000], window=128).slot_cap, 64, model)
            self.assertEqual(self.look(cfg), [], model)                                 # a batch: no lookup flag

    def test_b70_by_tier(self):
        with mock.patch.object(kd, "on_windows", return_value=True):
            for tier in self.STRATA:
                for n in (1, 8):
                    self.assertIsNone(decide(self.cfg("qwen4-35b-a3b-" + tier.lower(), parallel=n, backend="sycl"), {}, cards=[B70], window=128), (tier, n))
            for model in self.GGUF:
                self.assertEqual(decide(self.cfg(model, backend="sycl"), {}, cards=[B70], window=128).env, {"STRATA_KQP_B70": "1"}, model)
        with mock.patch.object(kd, "on_windows", return_value=False):
            self.assertIsNone(decide(self.cfg(self.GGUF[0], backend="sycl"), {}, cards=[B70], window=128))

    def test_the_persons_opt_outs(self):
        cfg = self.cfg(self.GGUF[0])
        for env in ({"STRATA_KQP_PARALLEL": "0"}, {"STRATA_KQP_CUDA": "0"}, {"STRATA_KQP_PARALLEL": "1"}):
            self.assertIsNone(decide(cfg, env, cards=[RTX3090], window=128), env)
            self.assertEqual(self.look(cfg, env=env), [], env)
        self.assertEqual(self.look(cfg, env={"STRATA_LOOKUP_MAX_T": "0"}), [])

    def test_the_8211_guard(self):
        cfg = self.cfg(self.GGUF[0])
        self.assertIsNone(decide(cfg, {"STRATA_SM120_PERF": "1"}, cards=[RTX5090], window=128))
        self.assertEqual(self.look(cfg, env={"STRATA_SM120_PERF": "1"}, cards=(RTX5090,)), [])

    def test_x2_packages_without_the_key_get_nothing(self):
        for model in self.GGUF + tuple("qwen4-35b-a3b-" + t.lower() for t in self.STRATA):
            for window in (None, 8):
                self.assertIsNone(decide(self.cfg(model), {}, cards=[RTX3090], window=window), (model, window))
                self.assertEqual(self.look(self.cfg(model), window=window), [], (model, window))

    def test_the_tier_helpers(self):
        self.assertEqual(kd.tier_kind(self.cfg("qwen4-35b-a3b-ultra"), None), "strata")
        self.assertEqual(kd.tier_kind(self.cfg(self.GGUF[0]), None), "gguf")
        self.assertEqual(kd.tier_kind({"model_name": "other", "args": []}, []), "")
        with mock.patch.object(kd, "STRATA_TIERS_ON", {**kd.STRATA_TIERS_ON, "nvidia": ("Compact",)}):
            self.assertIsNotNone(decide(self.cfg("qwen4-35b-a3b-compact"), {}, cards=[RTX3090], window=128))      # growing the one constant turns a tier on
            self.assertIsNone(decide(self.cfg("qwen4-35b-a3b-ultra"), {}, cards=[RTX3090], window=128))


class TestMetalAndCpu(CleanEnv):
    def test_nothing(self):
        for backend in ("metal", "cpu"):
            self.assertIsNone(decide(cfg_for(backend), cards=[RTX3090, B70, R9700]), backend)
        self.assertEqual(sorted(kd.BACKEND_FAMILY), ["cuda", "hip", "sycl"])


class TestPackageField(CleanEnv):
    def package(self, build=None, manifest=None):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        folder = Path(tmp.name)
        exe = folder / "strata.exe"
        exe.write_bytes(b"x")
        if build is not None:
            (folder / "BUILD.json").write_text(json.dumps(build), encoding="utf-8")
        if manifest is not None:
            (folder / "engine-component.json").write_text(json.dumps(manifest), encoding="utf-8")
        return str(exe)

    def test_build_json_says_the_window(self):
        self.assertEqual(kd.verify_max_t(self.package(build={"version": "0.1.84", "verify_max_t": 128})), 128)
        self.assertEqual(kd.verify_max_t(self.package(build={"verify_max_t": 64})), 64)

    def test_no_key_or_a_default_build(self):
        self.assertIsNone(kd.verify_max_t(self.package(build={"version": "0.1.84"})))
        self.assertIsNone(kd.verify_max_t(self.package()))
        self.assertIsNone(kd.verify_max_t(str(Path(tempfile.gettempdir()) / "no-such-folder-kqp" / "strata")))
        self.assertIsNone(kd.verify_max_t(None))

    def test_a_key_that_is_not_a_number_counts_as_none(self):
        for bad in ("128", True, 0, -1, 128.0, None, [128]):
            self.assertIsNone(kd.verify_max_t(self.package(build={"verify_max_t": bad})), bad)

    def test_the_manifest_is_read_second(self):
        self.assertEqual(kd.verify_max_t(self.package(manifest={"verify_max_t": 128})), 128)
        self.assertEqual(kd.verify_max_t(self.package(build={"verify_max_t": 8}, manifest={"verify_max_t": 128})), 8)

    def test_decide_reads_the_package_next_to_the_engine(self):
        wide = self.package(build={"verify_max_t": 128})
        narrow = self.package(build={"verify_max_t": 8})
        none = self.package(build={})
        with engine_has_only_kqp(True):
            self.assertIsNotNone(kd.decide(cfg_cuda(exe=wide), {}, cards=[RTX3090]))
            self.assertIsNone(kd.decide(cfg_cuda(exe=narrow), {}, cards=[RTX3090]))
            self.assertIsNone(kd.decide(cfg_cuda(exe=none), {}, cards=[RTX3090]))


class TestBatchMtpKeep(CleanEnv):
    """--batch-mtp stays through a Qwen4 start's drafting with STRATA_KQP_PARALLEL, and now with the Control's own NVIDIA default."""

    def engine_args(self, cfg, cards, window=128, engine=True):
        with tempfile.TemporaryDirectory() as tmp:
            mtp_dir = Path(tmp) / "mtp-rt-blk40"
            mtp_dir.mkdir()
            for name in ("experts.bin", "dense.bin"):
                (mtp_dir / name).write_bytes(b"ok")
            (mtp_dir / "index.txt").write_text("ok", encoding="utf-8")
            cfg = {**cfg, "drafting": "off", qwen4_family.MTP_CONFIG_KEY: str(mtp_dir), qwen4_family.MTP_MODE_KEY: "auto", qwen4_family.MTP_SPEC_CONFIG_KEY: 3,
                   "args": ["--pack", tmp, "--native", "trunk40-GSQ-RCO-Q4_K_S.gguf", "--kv", "int8", "--max-context", "131072", "--batch-mtp"]}
            with pc(cards, window, engine), mock.patch("serve.qwen4_kind.probe", return_value=None), \
                 mock.patch("strata_control.qwen4_family.mtp_files_missing", return_value=False), \
                 mock.patch("serve.server.drafting_vram_mib", return_value=96 * 1024), contextlib.redirect_stdout(io.StringIO()):
                return server.engine_args(cfg, announce=False)

    def test_kept_with_the_default(self):
        got = self.engine_args(cfg_cuda(parallel=4), [A6000])
        self.assertIn("--mtp", got)
        self.assertIn("--batch-mtp", got)
        self.assertEqual(got[got.index("--batch") + 1], "4")

    def test_not_kept_on_a_w8_package(self):
        got = self.engine_args(cfg_cuda(parallel=4), [A6000], window=8)
        self.assertIn("--mtp", got)
        self.assertNotIn("--batch-mtp", got)

    def test_not_kept_when_the_person_turned_the_switch_off(self):
        got = self.engine_args(cfg_cuda(parallel=4, env={"STRATA_KQP_PARALLEL": "0"}), [A6000])
        self.assertNotIn("--batch-mtp", got)

    def test_kept_with_the_persons_switch_in_the_run_config(self):
        got = self.engine_args(cfg_cuda(parallel=4, env={"STRATA_KQP_PARALLEL": "1"}), [A6000], window=8)
        self.assertIn("--batch-mtp", got)

    def test_not_kept_for_the_b70_default(self):
        with mock.patch.object(kd, "on_windows", return_value=True):          # the B70 default is on (Windows), and still keeps no --batch-mtp: that follows the NVIDIA default only
            got = self.engine_args(cfg_for("sycl", parallel=4), [B70])
        self.assertNotIn("--batch-mtp", got)


class TestLookup12(CleanEnv):
    """A W=128 CUDA start gets the KQP switches at any parallel count; a single chat also gets --lookup-max-t 12 where the lookup conditions hold (one decision: kd.decide / kd.lookup_args)."""
    ARGS = ["--kv", "int8", "--spec", "2"]
    ON = ["--lookup-max-t", "12"]
    KQP = {"STRATA_KQP_PARALLEL": "1", "STRATA_KQP_CUDA": "1"}

    def look(self, cfg=None, args=None, env=None, window=128, cards=(RTX3090,)):
        cfg = cfg if cfg is not None else cfg_cuda(parallel=1)
        args = list(self.ARGS if args is None else args)
        with pc(list(cards), window), contextlib.redirect_stdout(io.StringIO()):
            return kd.lookup_args(cfg, args, {} if env is None else env, announce=False)

    def kqp(self, cfg=None, args=None, env=None, window=128, cards=(RTX3090,)):
        cfg = cfg if cfg is not None else cfg_cuda(parallel=1)
        return decide(cfg, {} if env is None else env, cards=list(cards), window=window, args=args)

    def test_single_chat_gets_the_kqp_env_and_the_lookup_flag(self):
        self.assertEqual(self.kqp().env, self.KQP)
        self.assertEqual(self.look(), self.ON)
        for kw in ({"cfg": cfg_cuda(parallel=None)}, {"args": self.ARGS + ["--suffix-draft", "3"]}, {"args": ["--spec", "4", "--batch", "1"]}, {"window": 256}, {"cards": (RTX5090,)}):
            self.assertEqual(self.look(**kw), self.ON, kw)
            self.assertEqual(self.kqp(**{k: v for k, v in kw.items() if k != "args"}).env, self.KQP, kw)
        env = {}
        with pc([RTX3090]), contextlib.redirect_stdout(io.StringIO()):
            kd.with_kqp_default_env(cfg_cuda(parallel=1), ["--kv", "int8"], env)
        self.assertEqual(env, self.KQP)                                                # parallel 1: KQP on (NEEDS_PARALLEL nvidia is False)
        self.assertFalse(kd.NEEDS_PARALLEL["nvidia"])

    def test_a_single_chat_where_the_lookup_conditions_fail_has_kqp_and_no_flag(self):
        for bad in (self.ARGS + ["--layer-split", "20"], self.ARGS + ["--peer-device", "1"], self.ARGS + ["--draft", "dflash2"], self.ARGS + ["--lookup-chain", "2"],
                    self.ARGS + ["--suffix-draft", "0"], ["--kv", "int8"], ["--spec", "1"], ["--spec", "x"], self.ARGS + ["--lookup-max-t", "0"], self.ARGS + ["--lookup-max-t", "6"]):
            self.assertEqual(self.look(args=bad), [], bad)
        for cfg in (cfg_cuda(parallel=1, drafting="dflash2"), cfg_cuda(parallel=1, user_args=["--lookup-max-t", "8"])):
            self.assertEqual(self.look(cfg=cfg), [])
            self.assertEqual(self.kqp(cfg=cfg).env, self.KQP)                          # the KQP env comes from the run config: KQP on, no lookup flag
        self.assertEqual(self.kqp(args=["--kv", "int8", "--suffix-draft", "0"]).env, self.KQP)
        self.assertEqual(self.look(args=self.ARGS + ["--lookup-chain", "0"]), self.ON)
        self.assertEqual(self.look(cfg=cfg_cuda(parallel=1, gpu=[0, 1])), [])
        self.assertIsNone(self.kqp(cfg=cfg_cuda(parallel=1, gpu=[0, 1]), cards=(RTX3090, RTX3090)))     # two cards: not one card, nothing at all

    def test_a_batch_has_the_kqp_env_the_slot_cap_and_no_flag(self):
        d = self.kqp(cfg=cfg_cuda(parallel=8))
        self.assertEqual(d.env, self.KQP)
        self.assertEqual(d.slot_cap, 32)                                               # 24 GB card
        self.assertEqual(self.kqp(cfg=cfg_cuda(parallel=8), cards=(A6000,)).slot_cap, 64)
        for batch in (self.ARGS + ["--batch", "2"], self.ARGS + ["--parallel", "4"], self.ARGS + ["--slots", "8"]):
            self.assertEqual(self.look(args=batch), [], batch)
        self.assertEqual(self.look(cfg=cfg_cuda(parallel=8)), [])

    def test_an_x2_package_and_other_cards_get_nothing(self):
        for window in (8, None, 64):
            self.assertEqual(self.look(window=window), [], window)
            self.assertIsNone(self.kqp(window=window), window)
        self.assertEqual(self.look(cards=()), [])
        self.assertEqual(self.look(cards=({"arch": "sm_75", "mib": 11264, "name": "RTX 2080 Ti"},)), [])
        self.assertEqual(self.look(cards=(RTX3090, RTX3090)), [])                       # several cards, none named

    def test_other_backends_and_models_get_nothing(self):
        for backend in ("sycl", "hip", "metal", "cpu"):
            self.assertEqual(self.look(cfg=cfg_for(backend, parallel=1)), [], backend)
        self.assertEqual(self.look(cfg={**cfg_cuda(parallel=1), "arch": "other", "exe": "strata", "model_name": "qwen3-8b"}), [])

    def test_the_persons_choice_wins_and_nothing_is_added(self):
        self.assertEqual(self.look(env={"STRATA_LOOKUP_MAX_T": "0"}), [])
        self.assertEqual(self.kqp(env={"STRATA_LOOKUP_MAX_T": "0"}).env, self.KQP)         # the person turned the lookup off: KQP stays (the KQP name is theirs only when they set it)
        self.assertEqual(self.look(env={"STRATA_LOOKUP_MAX_T": "12"}), self.ON)
        self.assertEqual(self.look(cfg=cfg_cuda(parallel=1, env={"STRATA_LOOKUP_MAX_T": "0"}), env=None), [])
        for env in ({"STRATA_KQP_PARALLEL": "0"}, {"STRATA_KQP_PARALLEL": "1"}, {"STRATA_KQP_CUDA": "0"}, {"STRATA_KQP_CUDA": "1"}, {"STRATA_KQP_PARALLEL_EXACT": "0"}):
            self.assertEqual(self.look(env=env), [], env)                              # a person's KQP name: nothing added, the flag neither (KQP=0 is the opt-out)
            self.assertIsNone(self.kqp(env=env), env)
        env = {}
        with pc([RTX3090]), contextlib.redirect_stdout(io.StringIO()):
            kd.with_kqp_default_env(cfg_cuda(parallel=1, env={"STRATA_KQP_PARALLEL": "0"}), ["--kv", "int8"], env)
        self.assertEqual(env, {})

    def test_nv8211_default_keeps_both_out(self):
        self.assertEqual(self.look(env={"STRATA_SM120_PERF": "1"}, cards=(RTX5090,)), [])
        self.assertIsNone(self.kqp(env={"STRATA_SM120_PERF": "1"}, cards=(RTX5090,)))
        self.assertEqual(self.look(env={"STRATA_SM120_PERF": "0"}, cards=(RTX5090,)), self.ON)

    def test_the_constant_false_is_the_earlier_arrangement(self):
        self.assertIs(kd.LOOKUP12_WITH_KQP, True)
        with mock.patch.object(kd, "LOOKUP12_WITH_KQP", False):
            self.assertEqual(self.look(), [])                                          # the Control's KQP default is in force: no flag
            self.assertEqual(self.look(window=8), [])
            self.assertEqual(self.look(cards=(), window=128), self.ON)                  # no measured card: no KQP default, the 12 alone
            self.assertEqual(self.look(env={"STRATA_KQP_PARALLEL": "1"}), [])

    def test_engine_args_reach_the_flag(self):
        with tempfile.TemporaryDirectory() as tmp:
            mtp_dir = Path(tmp) / "mtp-rt-blk40"
            mtp_dir.mkdir()
            for name in ("experts.bin", "dense.bin"):
                (mtp_dir / name).write_bytes(b"ok")
            (mtp_dir / "index.txt").write_text("ok", encoding="utf-8")
            cfg = {**cfg_cuda(parallel=1), "drafting": "off", qwen4_family.MTP_CONFIG_KEY: str(mtp_dir), qwen4_family.MTP_MODE_KEY: "auto", qwen4_family.MTP_SPEC_CONFIG_KEY: 3,
                   "args": ["--pack", tmp, "--native", "trunk40-GSQ-RCO-Q4_K_S.gguf", "--kv", "int8", "--max-context", "131072"]}

            def run(window, c=cfg):
                with pc([RTX3090], window), mock.patch("serve.qwen4_kind.probe", return_value=None), mock.patch("strata_control.qwen4_family.mtp_files_missing", return_value=False), \
                        mock.patch("serve.server.drafting_vram_mib", return_value=96 * 1024), contextlib.redirect_stdout(io.StringIO()):
                    return server.engine_args(c, announce=False)
            got = run(128)
            self.assertIn("--spec", got)
            self.assertEqual(got[got.index("--lookup-max-t") + 1], "12")
            self.assertNotIn("--lookup-max-t", run(8))
            self.assertNotIn("--lookup-max-t", run(128, {**cfg, "env": {"STRATA_KQP_PARALLEL": "0"}}))
            self.assertNotIn("--lookup-max-t", run(128, {**cfg, "parallel": 4}))
            env = {}
            with pc([RTX3090]), contextlib.redirect_stdout(io.StringIO()):
                kd.with_kqp_default_env(cfg, cfg["args"], env)
            self.assertEqual(env, self.KQP)                                            # the same start: the switches and the flag agree


if __name__ == "__main__":
    unittest.main()
