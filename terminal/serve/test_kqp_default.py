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
RTX4090 = {"arch": "sm_89", "mib": 24564, "name": "NVIDIA GeForce RTX 4090"}
RTX3060 = {"arch": "sm_86", "mib": 12282, "name": "NVIDIA GeForce RTX 3060"}
B70 = {"arch": "bmg-g31", "mib": 32000, "name": "Intel Arc Pro B70"}
R9700 = {"arch": "gfx1201", "mib": 32624}
RX9070 = {"arch": "gfx1201", "mib": 16304}


def cfg_cuda(**kw) -> dict:
    return {"exe": "component:strata-q4-lite", "arch": "qwen4exp_q4_lite", "model_name": "qwen4-35b-a3b-gsq-rco-q4_k_s", "backend": "cuda", "parallel": 1,
            "args": ["--kv", "int8", "--max-context", "131072"], **kw}


def cfg_for(backend: str, model: str = "qwen4-35b-a3b-gsq-rco-q4_k_s", **kw) -> dict:
    return cfg_cuda(backend=backend, model_name=model, **kw)


def decide(cfg, env=None, *, cards, window=128, engine=True, args=None, vram=kd._READ, fix=1, classes=True):
    """kd.decide with the PC and the package replaced: `cards`, the package's verify_max_t (`window`, None = no key), its "kqp_fix" (`fix`, None = no key; 1 = the X5 packages)
    and whether the engine version has the feature."""
    with engine_has_only_kqp(engine):
        return kd.decide(cfg, {} if env is None else env, args=args, cards=cards, window=window, vram_mib=vram, fix=fix, classes=classes)


@contextlib.contextmanager
def pc(cards, window=128, engine=True, fix=1):
    """The whole PC for code that reaches decide() through the server (engines.parallel_args, qwen4_kind, child_env)."""
    real = kd._decide

    def fake(cfg, env, args, c, v, w, f=kd._READ, classes=True):
        return real(cfg, env, args, cards, v, window, fix, classes)
    with engine_has_only_kqp(engine), mock.patch.object(kd, "_decide", fake):
        yield


class CleanEnv(unittest.TestCase):
    def setUp(self):
        patcher = mock.patch.dict(os.environ, {}, clear=False)
        patcher.start()
        self.addCleanup(patcher.stop)
        for name in sum((list(v) for v in kd.FAMILY_NAMES.values()), []) + ["STRATA_BATCH_MTP", "STRATA_KQP_B70_BURST_ADMIT", "STRATA_LOOKUP_MAX_T"]:
            os.environ.pop(name, None)
        # the engine installed on this computer must not decide: the tests below describe packages before 0.1.99, which get --lookup-max-t 12 from the Control
        old = mock.patch.object(kd, "engine_decides_lookup", return_value=False)
        old.start()
        self.addCleanup(old.stop)
        rule = mock.patch.object(kd, "engine_has_spec_rule", return_value=False)          # nor its draft rule
        rule.start()
        self.addCleanup(rule.stop)


class TestDraftRuleOfTheEngine(unittest.TestCase):
    """STRATA_SPEC_FIT=6 tells engine 0.1.99 and later that nobody chose the draft threshold or depth of a single GGUF chat on an RTX 50 card.  The command line keeps its 0.5 in every case."""

    RT = "D:/m/mtp-rt"
    ARGS = ["--native", "m.gguf", "--mtp", RT, "--spec", "4", "--spec-min-p", "0.5"]

    def fit(self, version="0.1.99", *, cards=(RTX5090,), env=None, **kw):
        """STRATA_SPEC_FIT of the engine's environment (None: not set) for one start."""
        with tempfile.TemporaryDirectory() as d:
            build = {"verify_max_t": 128, "kqp_fix": 1, **({} if version is None else {"version": version})}
            (Path(d) / "BUILD.json").write_text(json.dumps(build), encoding="utf-8")
            cfg = cfg_cuda(exe=str(Path(d) / "strata"), **kw)
            return kd.with_spec_fit_env(cfg, list(cfg.get("args") or []), dict(env or {}), cards=list(cards)).get("STRATA_SPEC_FIT")

    def test_nobody_chose_anything(self):
        for version in ("0.1.99", "0.1.100", "0.2.0"):
            self.assertEqual(self.fit(version), "6", version)
        self.assertEqual(self.fit(cards=({"arch": "sm_120", "mib": 12227, "name": "NVIDIA GeForce RTX 5070"},)), "6")   # the engine keeps the threshold there if experts are in RAM
        self.assertEqual(self.fit(env={"STRATA_SM120_PERF": "1"}), "6")       # the table named and not switched off
        self.assertEqual(self.fit(qwen4_mtp_spec=4), "6")                     # setup's own depth for this card
        self.assertEqual(self.fit(env={"STRATA_SPEC_FIT": "0"}), "0")         # a value of the person's wins

    def test_older_or_unnamed_engines(self):
        for version in ("0.1.98", "0.1.79", None, "", "dev"):
            self.assertIsNone(self.fit(version), version)

    def test_a_chosen_threshold_or_depth_wins(self):
        hand = ["--native", "m.gguf", "--spec", "4"]
        for name, kw in (("threshold in the user args", {"user_args": ["--spec-min-p", "0.5"]}),
                         ("threshold changed by hand", {"args": hand + ["--spec-min-p", "0.5"], "args_written": hand}),
                         ("threshold calibrated", {"calibrated": {"settings": {"--spec-min-p": "0.50"}}}),
                         ("threshold calibrated, a list", {"calibrated": {"settings": ["--spec-min-p", "0.50"]}}),
                         ("threshold in the config", {"qwen4_mtp_min_p": 0.5}),
                         ("depth in the user args", {"user_args": ["--spec", "4"]}), ("another depth in the config", {"qwen4_mtp_spec": 3}),
                         ("depth calibrated", {"calibrated": {"settings": {"--spec": "4"}}})):
            self.assertIsNone(self.fit(**kw), name)

    def test_other_starts_stay_as_they_are(self):
        for name, kw in (("several chats", {"parallel": 4}),
                         ("layer split", {"layer_split": "auto"}), ("two cards named", {"gpu": [0, 1], "cards": (RTX5090, RTX5090)}),
                         ("two cards, none named", {"cards": (RTX5090, RTX5090)}), ("no card read", {"cards": ()}),
                         ("dflash2", {"drafting": "dflash2"}), ("a .strata tier", {"model_name": "qwen4-35b-a3b-compact"}),
                         ("AMD", {"backend": "hip"}), ("Intel", {"backend": "sycl"}), ("Mac", {"backend": "metal"}),
                         ("RTX 30", {"cards": (RTX3090,)}), ("RTX 40", {"cards": (RTX4090,)}),              # in the engine's table, but not measured with this
                         ("DGX Spark", {"cards": ({"arch": "sm_121", "mib": 122000, "name": "NVIDIA DGX Spark"},)}),
                         ("an older card", {"cards": ({"arch": "sm_75", "mib": 24576, "name": "NVIDIA TITAN RTX"},)})):
            self.assertIsNone(self.fit(**kw), name)
        self.assertIsNone(self.fit(args=[*self.ARGS, "--batch", "4"]))
        for env in ({"STRATA_SPEC_COST": "0"}, {"STRATA_SPEC_COST": "1"}, {"STRATA_SM120_PERF": "0"}, {"STRATA_DEFAULTS": "026"}, {"STRATA_DEFAULTS": "v0.2.6"}):
            self.assertIsNone(self.fit(env=env), env)

    def test_a_whole_start(self):
        """The way the server builds it: the threshold and --spec 4 are on the command line as before, the environment says that nobody chose them; with four chats it does not."""
        with tempfile.TemporaryDirectory() as d:
            rt = Path(d) / "mtp-rt-blk40"
            rt.mkdir()
            (Path(d) / "BUILD.json").write_text(json.dumps({"verify_max_t": 128, "kqp_fix": 1, "version": "0.1.99"}), encoding="utf-8")
            args = ["--pack", d, "--native", "trunk40-GSQ-RCO-Q4_K_S.gguf", "--kv", "int8", "--max-context", "131072", "--spec", "2"]
            base = cfg_cuda(exe=str(Path(d) / "strata"), args=args, args_written=list(args), drafting="off", qwen4_mtp=str(rt), qwen4_mtp_mode="auto", qwen4_mtp_spec=4)
            clean = {k: v for k, v in os.environ.items() if not k.startswith("STRATA_")}
            from strata_control import engine_component as ec
            with mock.patch.dict(os.environ, clean, clear=True), mock.patch.object(ec, "cuda_cards_present", return_value=[RTX5090]), pc([RTX5090]), \
                    mock.patch("serve.qwen4_kind.probe", return_value=None), mock.patch("strata_control.qwen4_family.mtp_files_missing", return_value=False), \
                    mock.patch("serve.server.drafting_vram_mib", return_value=32 * 1024), contextlib.redirect_stdout(io.StringIO()):
                one, one_env = server.engine_args(base, announce=False), server.child_env(base)
                four_env = server.child_env({**base, "parallel": 4})
                own, own_env = (f({**base, "user_args": ["--spec-min-p", "0.35"]}) for f in (lambda c: server.engine_args(c, announce=False), server.child_env))
        self.assertEqual((one[one.index("--spec") + 1], one[one.index("--spec-min-p") + 1]), ("4", "0.5"))
        self.assertEqual(one_env.get("STRATA_SPEC_FIT"), "6")
        self.assertNotIn("STRATA_SPEC_FIT", four_env)
        self.assertEqual(own[own.index("--spec-min-p") + 1], "0.35")
        self.assertNotIn("STRATA_SPEC_FIT", own_env)


class TestLookupChosenByTheEngine(unittest.TestCase):
    """Engine 0.1.99 and later choose the lookup window themselves (32 tokens, 12 when the experts spill), but only without --lookup-max-t: a K-quant GGUF tier gets no flag there."""

    def look(self, version, model="qwen4-35b-a3b-gsq-rco-q4_k_s"):
        with tempfile.TemporaryDirectory() as d:
            build = {"verify_max_t": 128, "kqp_fix": 1, **({} if version is None else {"version": version})}
            (Path(d) / "BUILD.json").write_text(json.dumps(build), encoding="utf-8")
            cfg = cfg_cuda(exe=str(Path(d) / "strata"), model_name=model)
            with pc([RTX5090]), contextlib.redirect_stdout(io.StringIO()):
                return kd.lookup_args(cfg, ["--kv", "int8", "--spec", "2"], {}, announce=False)

    def test_a_new_engine_gets_no_flag(self):
        for version in ("0.1.99", "0.1.100", "0.2.0"):
            self.assertEqual(self.look(version), [], version)

    def test_an_older_or_unnamed_engine_keeps_the_12(self):
        for version in ("0.1.98", "0.1.79", None, "", "dev"):
            self.assertEqual(self.look(version), ["--lookup-max-t", "12"], version)

    def test_a_strata_tier_keeps_the_12(self):
        self.assertEqual(self.look("0.1.99", "qwen4-35b-a3b-compact"), ["--lookup-max-t", "12"])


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
        with mock.patch.object(kd, "on_windows", return_value=True), mock.patch.object(kd, "B70_DEFAULT_ON", True):       # (the B70 default is dormant in 0.2.34: the rule is tested with the constant on)
            self.assertIsNotNone(decide(cfg_for("sycl"), {"STRATA_SM120_PERF": "1"}, cards=[B70]))       # only the NVIDIA family looks at them
        self.assertIsNotNone(decide(cfg_cuda(), {}, cards=[RTX5090]))

    def test_main_route_compact_on_a_w8_engine_never_gets_kqp(self):
        compact = cfg_cuda(model_name="qwen4-35b-a3b-compact", args=["--model", "Qwen4-35B-A3B-Compact.strata", "--kv", "int8"], parallel=16)
        for window in (8, None):
            for env in ({}, {"STRATA_SM120_PERF": "1"}):
                for card in (RTX5090, RTX3090):
                    self.assertIsNone(decide(compact, env, cards=[card], window=window), (window, env, card["arch"]))

    def test_a_single_chat_is_on_with_the_wide_package(self):
        # 5070 / 3090 controls: W=128 + KQP on + --lookup-max-t 12 is bit-identical to 0.2.33 and KQP on is not slower at C1; X5 (kqp_fix packages): parallel starts too
        for cfg in (cfg_cuda(parallel=1), cfg_cuda(parallel=None), cfg_cuda(parallel=1, args=["--batch", "1"]), cfg_cuda(parallel=2), cfg_cuda(parallel=1, args=["--batch", "4"])):
            self.assertEqual(decide(cfg, cards=[RTX3090]).env, {"STRATA_KQP_PARALLEL": "1", "STRATA_KQP_CUDA": "1"})
        self.assertFalse(kd.NEEDS_PARALLEL["nvidia"])
        self.assertFalse(kd.NEEDS_PARALLEL["b70"])
        self.assertTrue(kd.NEEDS_PARALLEL["r9700"])
        self.assertEqual(kd.SINGLE_ONLY, {"nvidia": False})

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
        # the guard belongs to the parallel defaults that remain (B70, R9700); NVIDIA parallel gets no default (single chats only)
        self.assertEqual(kd.slot_cap(24576), 32)
        self.assertEqual(kd.slot_cap(16384), 32)
        self.assertEqual(kd.slot_cap(49140), 64)
        self.assertEqual(kd.slot_cap(32607), 64)
        self.assertEqual(kd.slot_cap(None), 32)
        self.assertEqual(decide(cfg_cuda(), cards=[RTX3090]).slot_cap, 32)
        self.assertEqual(decide(cfg_cuda(), cards=[A6000]).slot_cap, 64)
        self.assertEqual(decide(cfg_cuda(), cards=[RTX5090]).slot_cap, 64)

    def test_nvidia_parallel_gets_the_default_with_the_slot_cap(self):
        # X5: the kqp_fix packages carry the drafter-graph fix of the RTX 3090 C16 crash, so parallel starts get KQP (the point of the owner's request), with the VRAM slot cap
        kqp = {"STRATA_KQP_PARALLEL": "1", "STRATA_KQP_CUDA": "1"}
        for n in (2, 3, 16, 32, 64):
            for card, cap in ((RTX3090, 32), (RTX4090, 32), (RTX3060, 32), (A6000, 64), (RTX5090, 64)):
                d = decide(cfg_cuda(parallel=n), cards=[card])
                self.assertEqual((d.env, d.slot_cap), (kqp, cap), (n, card["name"]))
            for model in ("qwen4-35b-a3b-ud-q4_k_xl", "qwen4-35b-a3b-gsq-rco-iq3_s"):
                self.assertEqual(decide(cfg_cuda(parallel=n, model_name=model), cards=[RTX3090]).env, kqp, (n, model))
            for model in ("qwen4-35b-a3b-compact", "qwen4-35b-a3b-balanced", "qwen4-35b-a3b-ultra"):          # never a .strata tier (the Q4S drafter exits at the first parallel admission)
                self.assertIsNone(decide(cfg_cuda(parallel=n, model_name=model), cards=[RTX3090]), (n, model))
        for args in (["--batch", "2"], ["--parallel", "16"], ["--slots", "64"], ["--batch", "1"]):
            self.assertEqual(decide(cfg_cuda(parallel=1, args=args), cards=[RTX3090]).env, kqp, args)
        self.assertFalse(kd.SINGLE_ONLY["nvidia"])
        for fix in (None, 0):                                                    # an unmarked package (X W=8 or the unfixed W=128 builds): no default at any count
            self.assertIsNone(decide(cfg_cuda(parallel=16), cards=[RTX3090], fix=fix), fix)
        with mock.patch.object(kd, "SINGLE_ONLY", {"nvidia": True}):           # the X4 rule is one constant away
            self.assertIsNone(decide(cfg_cuda(parallel=16), cards=[RTX3090]))
            self.assertIsNotNone(decide(cfg_cuda(parallel=1), cards=[RTX3090]))


class TestParallelArgs(CleanEnv):
    def run_parallel(self, cfg, args=None):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            got = engines.parallel_args(cfg, list(args if args is not None else cfg.get("args") or []))
        return got, out.getvalue()

    def wide_package(self, tmp, window=128):
        exe = Path(tmp) / "strata"
        exe.write_bytes(b"x")
        (Path(tmp) / "BUILD.json").write_text(json.dumps({"verify_max_t": window}), encoding="utf-8")
        return str(exe)

    def test_nvidia_parallel_gets_the_default_and_the_vram_cap_line(self):
        # X5: on a marked W=128 package a parallel start gets KQP; a 24 GB card runs at most 32 requests together (one line), a 48 GB one 64
        for n, want in ((2, ["--batch", "2"]), (16, ["--batch", "16"]), (32, ["--batch", "32"]), (48, ["--batch", "32"])):
            with pc([RTX3090]):
                got, said = self.run_parallel(cfg_cuda(parallel=n))
            self.assertEqual(got, want, n)
            if n > 32:
                self.assertEqual(said.count("\n"), 1, n)
                self.assertIn("at most 32", said, n)
                self.assertIn("24 GB", said, n)
            else:
                self.assertEqual(said, "", n)
        with pc([A6000]):
            self.assertEqual(self.run_parallel(cfg_cuda(parallel=48)), (["--batch", "48"], ""))
            got, said = self.run_parallel(cfg_cuda(parallel=90))
        self.assertEqual(got, ["--batch", "64"])
        self.assertIn("at most 64", said)
        env = {}
        with pc([RTX3090]), contextlib.redirect_stdout(io.StringIO()):
            kd.with_kqp_default_env(cfg_cuda(parallel=16), cfg_cuda()["args"], env)
        self.assertEqual(env, {"STRATA_KQP_PARALLEL": "1", "STRATA_KQP_CUDA": "1"})

    def test_nvidia_parallel_on_an_unmarked_wide_package_is_the_0233_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            exe = self.wide_package(tmp)
            with pc([RTX3090], fix=None):                             # the unfixed W=128 builds (verify_max_t 128, no kqp_fix): no default
                for n, want_said in ((2, ""), (16, ""), (20, "at most 16"), (48, "at most 16")):
                    got, said = self.run_parallel(cfg_cuda(parallel=n, exe=exe))
                    self.assertEqual(got, ["--batch", str(n)], n)                  # --batch as the old path; the engine caps
                    self.assertIn(want_said, said, n)
                    self.assertNotIn("at most 8", said, n)
                    self.assertNotIn("at most 32", said, n)
            self.wide_package(tmp, 8)
            with pc([RTX3090], window=8):
                got, said = self.run_parallel(cfg_cuda(parallel=48, exe=exe))
            self.assertEqual(got, ["--batch", "48"])
            self.assertIn("at most 8", said)                                       # an X2 package: the 0.2.33 line

    def test_a_package_without_the_key_says_8(self):
        with pc([RTX3090], window=8):
            got, said = self.run_parallel(cfg_cuda(parallel=48))
        self.assertEqual(got, ["--batch", "48"])
        self.assertIn("at most 8", said)
        self.assertEqual(engines.parallel_args({"parallel": 4}, []), ["--batch", "4"])
        self.assertEqual(engines.parallel_args({"parallel": 1}, []), [])

    def test_the_persons_switch_at_parallel_is_honoured_and_not_capped(self):
        os.environ["STRATA_KQP_PARALLEL"] = "1"
        with pc([RTX3090]):
            got, said = self.run_parallel(cfg_cuda(parallel=48))
        self.assertEqual((got, said), (["--batch", "48"], ""))                     # the engine gets 64 slots to ask for
        del os.environ["STRATA_KQP_PARALLEL"]
        with pc([RTX3090]):
            got, said = self.run_parallel(cfg_cuda(parallel=48, env={"STRATA_KQP_PARALLEL": "1"}))
        self.assertEqual((got, said), (["--batch", "48"], ""))

    def test_the_vram_guard_still_caps_b70_and_r9700_defaults(self):
        small_b70 = {"arch": "bmg-g31", "mib": 24576, "name": "Intel Arc Pro B70 (24 GB, a test card)"}
        with mock.patch.object(kd, "on_windows", return_value=True), mock.patch.object(kd, "B70_DEFAULT_ON", True), pc([small_b70]):
            got, said = self.run_parallel(cfg_for("sycl", parallel=48))
            self.assertEqual(got, ["--batch", "16"])                             # the B70 cap (16) is below the 24 GB VRAM guard (32)
            self.assertEqual(said.count("\n"), 1)
            self.assertIn('"parallel": 48', said)
            self.assertIn("24 GB", said)
            self.assertIn("at most 16", said)
            got, said = self.run_parallel(cfg_for("sycl", parallel=16))
            self.assertEqual((got, said), (["--batch", "16"], ""))
        with mock.patch.object(kd, "R9700_DEFAULT_ON", True), pc([R9700], window=64):
            got, said = self.run_parallel(cfg_for("hip", parallel=48))
            self.assertEqual((got, said), (["--batch", "48"], ""))
            got, said = self.run_parallel(cfg_for("hip", parallel=90))
            self.assertEqual(got, ["--batch", "64"])
            self.assertIn("at most 64", said)


class TestMessageMatchesSlots(CleanEnv):
    """The number a person reads (the server's line and the Terminal's launch notice) is the number of requests the engine runs together, whether KQP is on by rule, set by the
    person or off (16 / 32 / 64 / 8).  0.2.34 X4 QA (RTX 5070, a fixed W=128 package, STRATA_KQP_PARALLEL=1): the launch notice said "keeps 8" while the engine made 16 slot sessions."""
    RTX5070 = {"arch": "sm_120", "mib": 12227, "name": "NVIDIA GeForce RTX 5070"}

    def plan(self, cfg, cards, window=128, fix=1):
        with pc(list(cards), window, fix=fix), mock.patch.object(kd, "verify_max_t", return_value=window):
            return engines.parallel_plan(cfg, list(cfg.get("args") or []), cfg["parallel"])

    def said(self, line):
        import re
        m = re.search(r"at most (\d+) requests together; it will use (\d+)", line)
        if m:
            self.assertEqual(m.group(1), m.group(2), line)
            return int(m.group(2))
        m = re.search(r"runs at most (\d+) requests together with the wide windows .*it will use (\d+)", line)
        self.assertIsNotNone(m, line)
        self.assertEqual(m.group(1), m.group(2), line)
        return int(m.group(2))

    def test_the_kqp_default_line_is_the_batch_and_the_slots(self):
        for card, n, want in ((RTX3090, 48, 32), (RTX3090, 33, 32), (self.RTX5070, 64, 32), (A6000, 90, 64), (RTX5090, 65, 64)):
            batch, slots, line = self.plan(cfg_cuda(parallel=n), [card])
            self.assertEqual((batch, slots), (want, want), (card["name"], n))
            self.assertEqual(self.said(line), want, (card["name"], n))
        for card, n in ((RTX3090, 32), (self.RTX5070, 16), (A6000, 64)):
            self.assertEqual(self.plan(cfg_cuda(parallel=n), [card]), (n, n, ""), (card["name"], n))

    def test_the_persons_switch_line_says_64(self):
        os.environ["STRATA_KQP_PARALLEL"] = "1"
        for n in (16, 48, 64):
            self.assertEqual(self.plan(cfg_cuda(parallel=n), [self.RTX5070]), (n, n, ""), n)    # the QA case: 16 run, nothing said
        batch, slots, line = self.plan(cfg_cuda(parallel=80), [self.RTX5070])
        self.assertEqual((slots, self.said(line)), (64, 64))

    def test_kqp_off_lines_say_what_the_engine_runs(self):
        for window, fix, n, want in ((128, None, 20, 16), (128, None, 48, 16), (8, 1, 12, 8), (None, None, 12, 8)):
            batch, slots, line = self.plan(cfg_cuda(parallel=n), [RTX3090], window=window, fix=fix)
            self.assertEqual((batch, slots), (n, want), (window, fix, n))                      # --batch N is passed on (the engine adjusts and says so); the line names its number
            self.assertEqual(self.said(line), want, (window, fix, n))
        self.assertEqual(self.plan(cfg_cuda(parallel=16), [RTX3090], fix=None), (16, 16, ""))

    def test_the_launch_notice_uses_the_same_number(self):
        from strata_cli.launch import settings as S

        def notice(n, window, env=None, cards=(RTX3090,), fix=1):
            s = S.LaunchSettings(family="qwen4-35b-a3b", model="GSQ-RCO-Q4_K_S", parallel=n)
            with mock.patch.dict(os.environ, env or {}), pc(list(cards), window, fix=fix), mock.patch.object(kd, "verify_max_t", return_value=window), \
                    mock.patch("strata_control.qwen4_family.parallel_offered", return_value=True), mock.patch("strata_control.qwen4_family.main_parallel_offered", return_value=True):
                return " ".join(x.line() for x in S.qwen4_parallel_notices(s, vram_gb=None, ram_gb=None, vendor="nvidia"))

        self.assertEqual(notice(16, 128, {"STRATA_KQP_PARALLEL": "1"}, cards=(self.RTX5070,)), "")          # the QA case: no "keeps 8"
        self.assertIn("keeps 64", notice(80, 128, {"STRATA_KQP_PARALLEL": "1"}, cards=(self.RTX5070,)))
        self.assertEqual(notice(32, 128), "")                                                           # the KQP default on a marked package: 32 on a 24 GB card
        self.assertIn("keeps 32", notice(48, 128))
        self.assertIn("keeps 16", notice(20, 128, fix=None))                                            # an unmarked wide package: the engine's 16
        self.assertEqual(notice(16, 128, fix=None), "")
        self.assertIn("keeps 8", notice(12, 8))                                                         # the 8-row package: as before
        self.assertIn("keeps 8", notice(12, None))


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
        for patcher in (mock.patch.object(kd, "on_windows", return_value=True), mock.patch.object(kd, "B70_DEFAULT_ON", True)):       # (the default is dormant in 0.2.34: the rule is tested with the constant on)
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
            with mock.patch.object(kd, "R9700_DEFAULT_ON", True):                    # (dormant in 0.2.34: the rule is tested with the constant on)
                self.assertIsNotNone(decide(cfg_for("hip", parallel=8), cards=[R9700], window=64))

    def test_on_with_a_wide_sycl_package(self):
        d = decide(self.cfg(), cards=[B70])
        self.assertEqual(d.family, "b70")
        self.assertEqual(d.env, {"STRATA_KQP_B70": "1"})
        self.assertNotIn("STRATA_KQP_B70_BURST_ADMIT", d.env)             # the burst admission is never set here
        self.assertEqual(d.slot_cap, 16)                                  # 0.2.34 X5: the B70 cap (B70_SLOT_CAP; a 32 GB card would get 64 from slot_cap)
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


class TestB70X5(CleanEnv):
    """X5: the B70 default is ON (B70_DEFAULT_ON) with a kqp_fix package, Windows, K-quant GGUF tiers; an unmarked package (X4: the first-request stop with the draft layer) gets none."""

    def test_on_with_a_marked_package_off_without(self):
        self.assertIs(kd.B70_DEFAULT_ON, True)
        with mock.patch.object(kd, "on_windows", return_value=True):
            for model in ("qwen4-35b-a3b-gsq-rco-q4_k_s", "qwen4-35b-a3b-ud-q4_k_xl", "qwen4-35b-a3b-compact"):
                for n in (1, 2, 16):
                    cfg = cfg_for("sycl", model, parallel=n)
                    want = {} if model.endswith("compact") else {"STRATA_KQP_B70": "1"}
                    d = decide(cfg, cards=[B70], window=128)
                    self.assertEqual(d.env if d else {}, want, (model, n))
                    self.assertIsNone(decide(cfg, cards=[B70], window=128, fix=None), (model, n))
                    for fix, expect in ((1, want), (None, {})):
                        env = {}
                        with pc([B70], 128, fix=fix), contextlib.redirect_stdout(io.StringIO()):
                            kd.with_kqp_default_env(cfg, cfg["args"], env)
                        self.assertEqual(env, expect, (model, n, fix))
                        with pc([B70], 128, fix=fix), contextlib.redirect_stdout(io.StringIO()):
                            child = server.child_env(cfg)
                        self.assertEqual(child.get("STRATA_KQP_B70"), expect.get("STRATA_KQP_B70"), (model, n, fix))
                        self.assertNotIn("STRATA_KQP_B70_BURST_ADMIT", child, (model, n, fix))
        with mock.patch.object(kd, "on_windows", return_value=False):
            self.assertIsNone(decide(cfg_for("sycl"), cards=[B70], window=128))                  # Linux: off (B70_WINDOWS_ONLY)
        with mock.patch.object(kd, "on_windows", return_value=True), mock.patch.object(kd, "B70_DEFAULT_ON", False):
            self.assertIsNone(decide(cfg_for("sycl"), cards=[B70], window=128))                  # the X4 rule is one constant away

    def test_the_persons_own_switch_is_untouched(self):
        for value in ("1", "0"):
            cfg = cfg_for("sycl", parallel=1, env={"STRATA_KQP_B70": value})
            with mock.patch.object(kd, "on_windows", return_value=True), pc([B70], 128), contextlib.redirect_stdout(io.StringIO()):
                child = server.child_env(cfg)
            self.assertEqual(child.get("STRATA_KQP_B70"), value)
            self.assertNotIn("STRATA_KQP_B70_BURST_ADMIT", child)

    def test_parallel_args(self):
        with mock.patch.object(kd, "on_windows", return_value=True):
            with pc([B70], 128, fix=None), contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(engines.parallel_args(cfg_for("sycl", parallel=48), []), ["--batch", "48"])     # unmarked: the old path
            with pc([B70], 128), contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(engines.parallel_args(cfg_for("sycl", parallel=48), []), ["--batch", "16"])     # marked: the B70 cap of 16 (B70_SLOT_CAP)

    def test_the_b70_default_runs_at_most_16(self):
        # 0.2.34 X5: only N=16 was tested with the B70 default on (N=64 ran the 33.8 GB box out of RAM); parallel 8 / 16 / 32 / 64 -> 8 / 16 / 16 / 16, one line above 16
        self.assertEqual(kd.B70_SLOT_CAP, 16)
        with mock.patch.object(kd, "on_windows", return_value=True):
            for n, want in ((8, 8), (16, 16), (32, 16), (64, 16)):
                cfg = cfg_for("sycl", parallel=n)
                with pc([B70], 128), mock.patch.object(kd, "verify_max_t", return_value=128):
                    plan = engines.parallel_plan(cfg, [], n)
                    buf = io.StringIO()
                    with contextlib.redirect_stdout(buf):
                        out = engines.parallel_args(cfg, [])
                    from strata_cli.launch import settings as S
                    planned = S.qwen4_planned_slots("GSQ-RCO-Q4_K_S", "sycl", n)
                self.assertEqual(plan[:2], (want, want), n)
                self.assertEqual(out, ["--batch", str(want)], n)
                self.assertEqual(planned, want, n)                                       # the Terminal's notice: the same number
                said = buf.getvalue().strip()
                if n > 16:
                    self.assertEqual(said, "[strata] " + kd.CAP_NOTE.format(n=n, gb=B70["mib"] / 1024.0, cap=16), n)
                    self.assertEqual(plan[2], said, n)
                else:
                    self.assertEqual((said, plan[2]), ("", ""), n)
            # the person's own switch: the B70 cap does not apply (their 64)
            with pc([B70], 128), mock.patch.object(kd, "verify_max_t", return_value=128), mock.patch.dict(os.environ, {"STRATA_KQP_B70": "1", "STRATA_KQP_PARALLEL": "1"}), \
                    contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(engines.parallel_args(cfg_for("sycl", parallel=64), []), ["--batch", "64"])

    def test_nvidia_and_r9700_caps_are_unchanged(self):
        self.assertEqual((kd.slot_cap(RTX3090["mib"]), kd.slot_cap(A6000["mib"]), kd.slot_cap(RTX5090["mib"])), (32, 64, 64))
        self.assertEqual(decide(cfg_cuda(parallel=64), cards=[RTX3090], window=128).slot_cap, 32)
        self.assertEqual(decide(cfg_cuda(parallel=64), cards=[A6000], window=128).slot_cap, 64)
        with mock.patch.object(kd, "R9700_DEFAULT_ON", True):
            d = decide(cfg_for("hip", parallel=64), cards=[R9700], window=64)
            self.assertIsNotNone(d)
            self.assertEqual(d.slot_cap, kd.slot_cap(R9700["mib"]))


class TestR9700X5(CleanEnv):
    """X5: the R9700 default is ON (R9700_DEFAULT_ON) with a kqp_fix package, a K-quant GGUF tier, parallel 2 or more; an unmarked package (X4: the drafter-graph crash) gets none."""

    def test_the_shipped_value_is_off(self):
        self.assertIs(kd.R9700_DEFAULT_ON, False)                                     # 0.2.34 X5 fallback
        for n in (2, 16, 64):
            cfg = cfg_for("hip", parallel=n)
            self.assertIsNone(decide(cfg, cards=[R9700], window=64), n)             # a marked package too
            env = {}
            with pc([R9700], 64), contextlib.redirect_stdout(io.StringIO()):
                kd.with_kqp_default_env(cfg, cfg["args"], env)
            self.assertEqual(env, {}, n)

    @mock.patch.object(kd, "R9700_DEFAULT_ON", True)
    def test_on_with_a_marked_package_off_without(self):
        self.assertIs(kd.R9700_DEFAULT_ON, True)                                      # the rule, with the constant on
        on = {"STRATA_KQP_R9700": "1", "STRATA_KQP_R9700_EXACT": "1"}
        for model in ("qwen4-35b-a3b-gsq-rco-q4_k_s", "qwen4-35b-a3b-ud-q4_k_xl", "qwen4-35b-a3b-compact"):
            for n in (1, 2, 16, 64):
                cfg = cfg_for("hip", model, parallel=n)
                want = on if (n >= 2 and not model.endswith("compact")) else {}
                for window in (64, None):
                    d = decide(cfg, cards=[R9700], window=window)
                    self.assertEqual(d.env if d else {}, want, (model, n, window))
                    self.assertIsNone(decide(cfg, cards=[R9700], window=window, fix=None), (model, n, window))
                for fix, expect in ((1, want), (None, {})):
                    env = {}
                    with pc([R9700], 64, fix=fix), contextlib.redirect_stdout(io.StringIO()):
                        kd.with_kqp_default_env(cfg, cfg["args"], env)
                    self.assertEqual(env, expect, (model, n, fix))
        with mock.patch.object(kd, "R9700_DEFAULT_ON", False):
            self.assertIsNone(decide(cfg_for("hip", parallel=16), cards=[R9700], window=64))      # the X4 rule is one constant away

    def test_the_persons_own_switch_is_untouched(self):
        env = {"STRATA_KQP_R9700": "1"}
        cfg = cfg_for("hip", parallel=32)
        with pc([R9700], 64), contextlib.redirect_stdout(io.StringIO()):
            kd.with_kqp_default_env(cfg, cfg["args"], env)
        self.assertEqual(env, {"STRATA_KQP_R9700": "1"})
        server_env = server.child_env({**cfg, "env": {"STRATA_KQP_R9700": "1", "STRATA_KQP_R9700_EXACT": "0"}})
        self.assertEqual((server_env.get("STRATA_KQP_R9700"), server_env.get("STRATA_KQP_R9700_EXACT")), ("1", "0"))

    def test_parallel_args_is_the_old_path(self):
        out = io.StringIO()
        with pc([R9700], 64), contextlib.redirect_stdout(out):
            got = engines.parallel_args(cfg_for("hip", parallel=48), [])
        self.assertEqual(got, ["--batch", "48"])


class TestR9700(CleanEnv):
    """The R9700 rules for when the constant is flipped (0.2.35): the tier / parallel / card / package logic stays tested."""

    def setUp(self):
        super().setUp()
        patcher = mock.patch.object(kd, "R9700_DEFAULT_ON", True)
        patcher.start()
        self.addCleanup(patcher.stop)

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
        self.assertEqual(kd.STRATA_TIERS_ON, {"nvidia": (), "b70": (), "r9700": ()})      # never a .strata tier (the Q4S drafter exits at the first parallel admission)
        with mock.patch.object(kd, "STRATA_TIERS_ON", {**kd.STRATA_TIERS_ON, "r9700": ("Compact",)}):
            self.assertIsNotNone(decide(self.cfg(model="qwen4-35b-a3b-compact"), cards=[R9700], window=64))
            self.assertIsNone(decide(self.cfg(model="qwen4-35b-a3b-ultra"), cards=[R9700], window=64))

    def test_nvidia_card_gets_nothing_of_it(self):
        self.assertIsNone(decide(cfg_cuda(backend="hip"), cards=[RTX3090], window=64))


class TestTiers(CleanEnv):
    """KQP for the K-quant GGUF tiers only; never a .strata tier (Compact / Balanced / Ultra: KQP on with their Q4S draft layer exits at the first parallel admission, FIX-GRAPH
    2026-12-17), on any family; a single NVIDIA chat on one gets the lookup 12 whenever the lookup conditions hold, without KQP."""
    KQP = {"STRATA_KQP_PARALLEL": "1", "STRATA_KQP_CUDA": "1"}
    ON = ["--lookup-max-t", "12"]
    STRATA = ("Compact", "Balanced", "Ultra")
    GGUF = ("qwen4-35b-a3b-gsq-rco-q4_k_s", "qwen4-35b-a3b-ud-q4_k_xl", "qwen4-35b-a3b-gsq-rco-iq3_s")

    def cfg(self, model, parallel=1, backend="cuda", **kw):
        return cfg_for(backend, model, parallel=parallel, args=["--kv", "int8", "--max-context", "131072"], **kw)

    def look(self, cfg, args=("--kv", "int8", "--spec", "2"), env=None, window=128, cards=(RTX3090,)):
        with pc(list(cards), window), contextlib.redirect_stdout(io.StringIO()):
            return kd.lookup_args(cfg, list(args), {} if env is None else env, window=window, announce=False)

    def test_strata_tiers_never_get_kqp_on_any_class_or_count(self):
        # the required rule (coordinator, 2026-12-17): every .strata tier x single / parallel x every NVIDIA class -> no KQP env; a single chat keeps the lookup 12
        self.assertEqual(set(self.STRATA), set(qwen4_family.BUILDS))
        rtx3070 = {"arch": "sm_86", "mib": 8192, "name": "NVIDIA GeForce RTX 3070"}
        for tier in self.STRATA:
            for n in (1, None, 2, 8, 16, 32, 64):
                cfg = self.cfg("qwen4-35b-a3b-" + tier.lower(), parallel=n)
                for card in (RTX3060, rtx3070, RTX3090, A6000, RTX4090, RTX5090):
                    self.assertIsNone(decide(cfg, {}, cards=[card], window=128), (tier, n, card["name"]))
                    env = {}
                    with pc([card]), contextlib.redirect_stdout(io.StringIO()):
                        kd.with_kqp_default_env(cfg, cfg["args"], env)
                        self.assertFalse(kd.parallel_on(cfg, None, {}), (tier, n, card["name"]))
                        child = server.child_env(cfg)
                    self.assertEqual(env, {}, (tier, n, card["name"]))
                    self.assertNotIn("STRATA_KQP_PARALLEL", child, (tier, n, card["name"]))
                    self.assertNotIn("STRATA_KQP_CUDA", child, (tier, n, card["name"]))
                    self.assertEqual(self.look(cfg, cards=(card,)), self.ON if (n or 1) == 1 else [], (tier, n, card["name"]))
            for backend, card in (("hip", R9700), ("sycl", B70)):                         # R9700 and B70 stay GGUF-only too
                with mock.patch.object(kd, "on_windows", return_value=True):
                    for n in (1, 2, 16):
                        self.assertIsNone(decide(self.cfg("qwen4-35b-a3b-" + tier.lower(), parallel=n, backend=backend), {}, cards=[card], window=128), (tier, backend, n))
        with mock.patch.object(kd, "on_windows", return_value=True):
            with mock.patch.object(kd, "R9700_DEFAULT_ON", True):
                self.assertEqual(decide(self.cfg(self.GGUF[0], parallel=16, backend="hip"), {}, cards=[R9700], window=64).env, {"STRATA_KQP_R9700": "1", "STRATA_KQP_R9700_EXACT": "1"})
            self.assertEqual(decide(self.cfg(self.GGUF[0], parallel=1, backend="sycl"), {}, cards=[B70], window=128).env, {"STRATA_KQP_B70": "1"})

    def test_strata_tiers_single_chat_lookup_12_without_kqp(self):
        for tier in self.STRATA:
            cfg = self.cfg("qwen4-35b-a3b-" + tier.lower())
            for card in (RTX3090, RTX5090, A6000):
                self.assertIsNone(decide(cfg, {}, cards=[card], window=128), (tier, card["name"]))
            self.assertEqual(self.look(cfg), self.ON, tier)
            env = {}
            with pc([RTX3090]), contextlib.redirect_stdout(io.StringIO()):
                kd.with_kqp_default_env(cfg, cfg["args"], env)
            self.assertEqual(env, {}, tier)
            self.assertEqual(self.look(cfg, cards=(RTX5090,)), self.ON, tier)
            for fix in (None, 0):                                                        # an unmarked package (X, X4's unfixed W=128 test builds): no KQP, the 12 as before
                self.assertIsNone(decide(cfg, {}, cards=[RTX3090], window=128, fix=fix), (tier, fix))
                with pc([RTX3090], fix=fix), contextlib.redirect_stdout(io.StringIO()):
                    self.assertEqual(kd.lookup_args(cfg, ["--kv", "int8", "--spec", "2"], {}, window=128, announce=False), self.ON, (tier, fix))
            self.assertEqual(self.look(cfg, env={"STRATA_SM120_PERF": "1"}, cards=(RTX5090,)), self.ON, tier)     # the lookup does not depend on the KQP default
            self.assertEqual(self.look(cfg, env={"STRATA_KQP_PARALLEL": "1"}), self.ON, tier)                       # a person's own KQP name is theirs: the flag is a separate thing

    def test_strata_tiers_at_parallel_3_no_kqp_no_lookup(self):
        for tier in self.STRATA:
            cfg = self.cfg("qwen4-35b-a3b-" + tier.lower(), parallel=3)
            self.assertIsNone(decide(cfg, {}, cards=[RTX3090], window=128), tier)
            self.assertIsNone(decide(cfg, {}, cards=[RTX3090], window=128, fix=None), tier)
            self.assertEqual(self.look(cfg), [], tier)                                    # a batch: no lookup flag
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
        self.assertEqual(kd.tier_kind(cfg, None), "strata")
        self.assertIsNone(decide(cfg, {}, cards=[RTX3090], window=128))
        self.assertEqual(self.look(cfg, args=("--native", "Compact.gguf", "--kv", "int8", "--spec", "2")), self.ON)

    def test_gguf_tiers_single_chat_kqp_and_lookup(self):
        for model in self.GGUF:
            cfg = self.cfg(model)
            self.assertEqual(decide(cfg, {}, cards=[RTX3090], window=128).env, self.KQP, model)
            self.assertEqual(self.look(cfg), self.ON, model)

    def test_gguf_tiers_parallel_get_kqp_on_nvidia(self):
        for model in self.GGUF:
            for n in (2, 16, 48):
                cfg = self.cfg(model, parallel=n)
                d = decide(cfg, {}, cards=[RTX3090], window=128)
                self.assertEqual((d.env, d.slot_cap), (self.KQP, 32), (model, n))
                self.assertIsNone(decide(cfg, {}, cards=[RTX3090], window=128, fix=None), (model, n))
                self.assertEqual(self.look(cfg), [], (model, n))                       # a batch: no lookup flag

    def test_b70_by_tier(self):
        with mock.patch.object(kd, "on_windows", return_value=True), mock.patch.object(kd, "B70_DEFAULT_ON", True):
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
        wide = self.package(build={"verify_max_t": 128, "kqp_fix": 1})
        narrow = self.package(build={"verify_max_t": 8, "kqp_fix": 1})
        with engine_has_only_kqp(True):
            self.assertIsNotNone(kd.decide(cfg_cuda(exe=wide), {}, cards=[RTX3090]))
            self.assertIsNone(kd.decide(cfg_cuda(exe=narrow), {}, cards=[RTX3090]))
            self.assertIsNone(kd.decide(cfg_cuda(exe=none), {}, cards=[RTX3090]))

    def test_kqp_fix_is_read_like_the_window(self):
        self.assertEqual(kd.kqp_fix(self.package(build={"verify_max_t": 128, "kqp_fix": 1})), 1)
        self.assertEqual(kd.kqp_fix(self.package(manifest={"kqp_fix": 2})), 2)                              # engine-component.json second
        self.assertEqual(kd.kqp_fix(self.package(build={"kqp_fix": 0}, manifest={"kqp_fix": 1})), 0)       # BUILD.json first
        self.assertIsNone(kd.kqp_fix(self.package(build={"verify_max_t": 128})))
        self.assertIsNone(kd.kqp_fix(self.package()))
        for bad in ("1", True, -1, 1.0, None, [1]):
            self.assertIsNone(kd.kqp_fix(self.package(build={"kqp_fix": bad})), bad)


class TestX5Marker(CleanEnv):
    """X5: every family's default also needs the package's "kqp_fix" (KQP_FIX_MIN); a package without it is KQP-off, as today.  Real package folders (BUILD.json next to the engine)."""
    package = TestPackageField.package

    def test_the_constants(self):
        self.assertEqual(kd.KQP_FIX_KEY, "kqp_fix")
        self.assertEqual(kd.KQP_FIX_MIN, {"nvidia": 1, "b70": 1, "r9700": 1})

    def on(self, cfg, cards):
        with engine_has_only_kqp(True):
            return kd.decide(cfg, {}, cards=cards)

    def test_the_x_package_without_the_key_is_off(self):
        for build in ({"version": "0.1.84"}, {}, None):
            self.assertIsNone(self.on(cfg_cuda(exe=self.package(build=build)), [RTX3090]), build)

    def test_the_unfixed_w128_test_packages_are_off(self):
        # a3bf99a4 (cuda W=128), ea98787 / a92fb83 (Windows SYCL W=128), b6a96e56: verify_max_t 128 and no kqp_fix
        unfixed = self.package(build={"version": "0.1.84", "verify_max_t": 128})
        for model in ("qwen4-35b-a3b-gsq-rco-q4_k_s", "qwen4-35b-a3b-compact"):
            self.assertIsNone(self.on(cfg_cuda(exe=unfixed, model_name=model), [RTX3090]), model)
            self.assertIsNone(self.on(cfg_cuda(exe=self.package(build={"verify_max_t": 128, "kqp_fix": 0})), [RTX3090]))
        with mock.patch.object(kd, "on_windows", return_value=True), mock.patch.object(kd, "B70_DEFAULT_ON", True):
            self.assertIsNone(self.on(cfg_for("sycl", exe=unfixed), [B70]))

    def test_x5_w128_with_the_key_is_on_per_the_class_table(self):
        fixed = self.package(build={"version": "0.1.85", "verify_max_t": 128, "kqp_fix": 1})
        for card in (RTX3090, RTX5090, A6000, RTX4090, RTX3060):
            for model in ("qwen4-35b-a3b-gsq-rco-q4_k_s", "qwen4-35b-a3b-ud-q4_k_xl"):
                d = self.on(cfg_cuda(exe=fixed, model_name=model), [card])
                self.assertEqual(d.env, {"STRATA_KQP_PARALLEL": "1", "STRATA_KQP_CUDA": "1"}, (card["name"], model))
            for model in ("qwen4-35b-a3b-compact", "qwen4-35b-a3b-balanced", "qwen4-35b-a3b-ultra"):                # never a .strata tier
                self.assertIsNone(self.on(cfg_cuda(exe=fixed, model_name=model), [card]), (card["name"], model))
        with mock.patch.object(kd, "NV_KQP_DEFAULT_ON", {**kd.NV_KQP_DEFAULT_ON, "sm_89": False}):
            self.assertIsNone(self.on(cfg_cuda(exe=fixed), [RTX4090]))
            self.assertIsNotNone(self.on(cfg_cuda(exe=fixed), [RTX3090]))
        self.assertEqual(self.on(cfg_cuda(exe=fixed, parallel=4), [RTX3090]).env, {"STRATA_KQP_PARALLEL": "1", "STRATA_KQP_CUDA": "1"})   # parallel starts too (X5)
        self.assertEqual(self.on(cfg_cuda(exe=fixed, parallel=48), [RTX3090]).slot_cap, 32)
        self.assertIsNone(self.on(cfg_cuda(exe=fixed, parallel=16, model_name="qwen4-35b-a3b-compact"), [RTX3090]))   # Compact --batch 16: the FIX-GRAPH exit case
        self.assertIsNone(self.on(cfg_cuda(exe=self.package(build={"verify_max_t": 8, "kqp_fix": 1})), [RTX3090]))   # the X W=8 packages: below the rule

    def test_compact_single_chat_on_a_marked_w128_package_gets_the_12_without_kqp(self):
        # RC-0234's X5 check, through the real package reading: a .strata tier never gets KQP (the Q4S drafter exits at the first parallel admission); marked or not -> the 12 only;
        # a GGUF tier on the marked package -> KQP_PARALLEL + KQP_CUDA + the 12
        cfg_of = lambda exe: cfg_cuda(exe=exe, model_name="qwen4-35b-a3b-compact", parallel=1, args=["--model", "Qwen4-35B-A3B-Compact.strata", "--kv", "int8"])
        args = ["--model", "Qwen4-35B-A3B-Compact.strata", "--kv", "int8", "--spec", "2"]
        marked = cfg_of(self.package(build={"version": "0.1.85", "verify_max_t": 128, "kqp_fix": 1}))
        unmarked = cfg_of(self.package(build={"version": "0.1.84", "verify_max_t": 128}))
        gguf = cfg_cuda(exe=marked["exe"], parallel=1)
        for card in (RTX3090, RTX4090, RTX5090):
            with engine_has_only_kqp(True), contextlib.redirect_stdout(io.StringIO()):
                env = {}
                kd.with_kqp_default_env(marked, args, env, cards=[card])
                self.assertEqual(env, {}, card["name"])
                self.assertEqual(kd.lookup_args(marked, args, {}, cards=[card], announce=False), ["--lookup-max-t", "12"], card["name"])
                env = {}
                kd.with_kqp_default_env(gguf, ["--kv", "int8", "--spec", "2"], env, cards=[card])
                self.assertEqual(env, {"STRATA_KQP_PARALLEL": "1", "STRATA_KQP_CUDA": "1"}, card["name"])
                self.assertEqual(kd.lookup_args(gguf, ["--kv", "int8", "--spec", "2"], {}, cards=[card], announce=False), ["--lookup-max-t", "12"], card["name"])
                env = {}
                kd.with_kqp_default_env(unmarked, args, env, cards=[card])
                self.assertEqual(env, {}, card["name"])
                self.assertEqual(kd.lookup_args(unmarked, args, {}, cards=[card], announce=False), ["--lookup-max-t", "12"], card["name"])

    def test_rx9070_w64_with_the_key_is_on_and_without_it_off(self):
        hip = cfg_for("hip", parallel=32)
        with mock.patch.object(kd, "R9700_DEFAULT_ON", True):
            self.assertEqual(self.on({**hip, "exe": self.package(build={"verify_max_t": 64, "kqp_fix": 1})}, [R9700]).env,
                             {"STRATA_KQP_R9700": "1", "STRATA_KQP_R9700_EXACT": "1"})
            self.assertIsNotNone(self.on({**hip, "exe": self.package(build={"version": "0.1.85", "kqp_fix": 1})}, [R9700]))   # no window key: the engine version, as before
            self.assertIsNone(self.on({**hip, "exe": self.package(build={"verify_max_t": 64})}, [R9700]))       # the X rx9070 package (0.1.84, the unfixed arrays)
            self.assertIsNone(self.on({**hip, "exe": self.package(build={"version": "0.1.84"})}, [R9700]))
        with mock.patch.object(kd, "R9700_DEFAULT_ON", False):
            self.assertIsNone(self.on({**hip, "exe": self.package(build={"verify_max_t": 64, "kqp_fix": 1})}, [R9700]))   # R9700_DEFAULT_ON is still the switch

    def test_b70_w128_with_the_key_is_on_and_w8_off(self):
        with mock.patch.object(kd, "on_windows", return_value=True), mock.patch.object(kd, "B70_DEFAULT_ON", True):
            self.assertEqual(self.on(cfg_for("sycl", exe=self.package(build={"verify_max_t": 128, "kqp_fix": 1})), [B70]).env, {"STRATA_KQP_B70": "1"})
            self.assertIsNone(self.on(cfg_for("sycl", exe=self.package(build={"verify_max_t": 8, "kqp_fix": 1})), [B70]))   # SYCL W=8 + the key: below the rule
            self.assertIsNone(self.on(cfg_for("sycl", exe=self.package(build={"kqp_fix": 1})), [B70]))
        with mock.patch.object(kd, "on_windows", return_value=True), mock.patch.object(kd, "B70_DEFAULT_ON", False):
            self.assertIsNone(self.on(cfg_for("sycl", exe=self.package(build={"verify_max_t": 128, "kqp_fix": 1})), [B70]))   # B70_DEFAULT_ON is still the switch


class TestNvClasses(CleanEnv):
    """X5: the NVIDIA default per card class (NV_KQP_DEFAULT_ON) and its smallest card (NV_KQP_MIN_MIB); shipped all on, floors 0.  A class off: no KQP, the lookup 12 stays."""
    KQP = {"STRATA_KQP_PARALLEL": "1", "STRATA_KQP_CUDA": "1"}
    ON = ["--lookup-max-t", "12"]

    def look(self, cfg, cards, env=None, fix=1):
        with pc(list(cards), 128, fix=fix), contextlib.redirect_stdout(io.StringIO()):
            return kd.lookup_args(cfg, ["--kv", "int8", "--spec", "2"], {} if env is None else env, window=128, announce=False)

    def test_shipped_all_on(self):
        self.assertEqual(kd.NV_KQP_DEFAULT_ON, {"sm_120": True, "sm_89": True, "sm_86": True})
        self.assertEqual(kd.NV_KQP_MIN_MIB, {"sm_120": 0, "sm_89": 0, "sm_86": 0})
        self.assertEqual(set(kd.NV_KQP_DEFAULT_ON), set(kd.CUDA_ARCHS))
        self.assertEqual(set(kd.NV_KQP_MIN_MIB), set(kd.CUDA_ARCHS))
        self.assertIs(kd.NV_OFF_CLASS_LOOKUP12, True)
        for card in (RTX3090, RTX3060, RTX4090, RTX5090, A6000):
            self.assertEqual(decide(cfg_cuda(), cards=[card]).env, self.KQP, card["name"])

    def test_a_class_off_has_no_kqp_and_keeps_the_lookup_12(self):
        for arch, card, other in (("sm_89", RTX4090, RTX3090), ("sm_86", RTX3060, RTX5090), ("sm_120", RTX5090, RTX4090)):
            with mock.patch.object(kd, "NV_KQP_DEFAULT_ON", {**kd.NV_KQP_DEFAULT_ON, arch: False}):
                for model in ("qwen4-35b-a3b-gsq-rco-q4_k_s", "qwen4-35b-a3b-ud-q4_k_xl"):
                    cfg = cfg_for("cuda", model)
                    self.assertIsNone(decide(cfg, cards=[card]), (arch, model))
                    env = {}
                    with pc([card]), contextlib.redirect_stdout(io.StringIO()):
                        kd.with_kqp_default_env(cfg, cfg["args"], env)
                    self.assertEqual(env, {}, (arch, model))
                    self.assertFalse(self.parallel_on(cfg, card), (arch, model))
                    self.assertEqual(self.look(cfg, [card]), self.ON, (arch, model))          # the 8-row build's lookup window, KQP off
                    self.assertEqual(decide(cfg, cards=[other]).env, self.KQP, (arch, model))   # the other classes are untouched
                    self.assertEqual(self.look(cfg, [other]), self.ON, (arch, model))

    def parallel_on(self, cfg, card):
        with pc([card]):
            return kd.parallel_on(cfg, None, {})

    def test_a_card_under_its_class_floor(self):
        with mock.patch.object(kd, "NV_KQP_MIN_MIB", {**kd.NV_KQP_MIN_MIB, "sm_86": 16 * 1024}):
            self.assertIsNone(decide(cfg_cuda(), cards=[RTX3060]))                            # 12 GB under a 16 GiB floor
            self.assertEqual(self.look(cfg_cuda(), [RTX3060]), self.ON)
            self.assertEqual(decide(cfg_cuda(), cards=[RTX3090]).env, self.KQP)                 # 24 GB: on
            self.assertEqual(decide(cfg_cuda(), cards=[A6000]).env, self.KQP)
        with mock.patch.object(kd, "NV_KQP_MIN_MIB", {**kd.NV_KQP_MIN_MIB, "sm_86": 11 * 1024}):
            self.assertEqual(decide(cfg_cuda(), cards=[RTX3060]).env, self.KQP)                 # "12 GB and up" = 11 * 1024: a 12 GB card reports about 12 282 MiB

    def test_a_class_off_keeps_the_persons_choices_and_the_lookup_rules(self):
        with mock.patch.object(kd, "NV_KQP_DEFAULT_ON", {**kd.NV_KQP_DEFAULT_ON, "sm_89": False}):
            cfg = cfg_cuda()
            for env in ({"STRATA_KQP_PARALLEL": "0"}, {"STRATA_KQP_CUDA": "0"}, {"STRATA_LOOKUP_MAX_T": "0"}, {"STRATA_SM89_PERF": "1"}):
                self.assertEqual(self.look(cfg, [RTX4090], env=env), [], env)                   # an opt-out or an #8211 set: nothing, as on a class that is on
            self.assertEqual(self.look(cfg_cuda(parallel=3), [RTX4090]), [])                      # a batch: no lookup flag
            self.assertEqual(self.look(cfg, [RTX4090], fix=None), [])                             # an unmarked package: no KQP default, so no flag for a GGUF tier (as today)
            self.assertEqual(self.look(cfg_for("cuda", "qwen4-35b-a3b-compact"), [RTX4090], fix=None), self.ON)   # a .strata tier keeps its 12
            env = {"STRATA_KQP_PARALLEL": "1"}
            cfg_own = cfg_cuda(env=env)
            child = None
            with pc([RTX4090]), contextlib.redirect_stdout(io.StringIO()):
                child = server.child_env(cfg_own)
            self.assertEqual(child.get("STRATA_KQP_PARALLEL"), "1")                               # the person's own switch passes through on a class that is off
        with mock.patch.object(kd, "NV_OFF_CLASS_LOOKUP12", False), mock.patch.object(kd, "NV_KQP_DEFAULT_ON", {**kd.NV_KQP_DEFAULT_ON, "sm_89": False}):
            self.assertEqual(self.look(cfg_cuda(), [RTX4090]), [])

    def test_the_class_helper(self):
        self.assertTrue(kd.nv_class_on("sm_86", 24576))
        self.assertFalse(kd.nv_class_on("sm_75", 24576))                                          # not in the table: off
        self.assertFalse(kd.nv_class_on("sm_121", 131072))
        self.assertFalse(kd.nv_class_on("sm_86", "x"))
        with mock.patch.object(kd, "NV_KQP_MIN_MIB", {**kd.NV_KQP_MIN_MIB, "sm_86": 12000}):
            self.assertFalse(kd.nv_class_on("sm_86", 11999))
            self.assertTrue(kd.nv_class_on("sm_86", 12000))


class TestBatchMtpKeep(CleanEnv):
    """--batch-mtp stays through a Qwen4 start's drafting at parallel 2 or more with STRATA_KQP_PARALLEL in force (the person's, or the NVIDIA default on a marked package); a single chat never keeps it."""

    def engine_args(self, cfg, cards, window=128, engine=True, fix=1):
        with tempfile.TemporaryDirectory() as tmp:
            mtp_dir = Path(tmp) / "mtp-rt-blk40"
            mtp_dir.mkdir()
            for name in ("experts.bin", "dense.bin"):
                (mtp_dir / name).write_bytes(b"ok")
            (mtp_dir / "index.txt").write_text("ok", encoding="utf-8")
            cfg = {**cfg, "drafting": "off", qwen4_family.MTP_CONFIG_KEY: str(mtp_dir), qwen4_family.MTP_MODE_KEY: "auto", qwen4_family.MTP_SPEC_CONFIG_KEY: 3,
                   "args": ["--pack", tmp, "--native", "trunk40-GSQ-RCO-Q4_K_S.gguf", "--kv", "int8", "--max-context", "131072", "--batch-mtp"]}
            with pc(cards, window, engine, fix), mock.patch("serve.qwen4_kind.probe", return_value=None), \
                 mock.patch("strata_control.qwen4_family.mtp_files_missing", return_value=False), \
                 mock.patch("serve.server.drafting_vram_mib", return_value=96 * 1024), contextlib.redirect_stdout(io.StringIO()):
                return server.engine_args(cfg, announce=False)

    def test_kept_by_the_default_at_parallel_on_a_marked_package(self):
        got = self.engine_args(cfg_cuda(parallel=4), [A6000])                  # X5: NVIDIA parallel gets the KQP default (kqp_fix: the drafter-graph fix), and keeps --batch-mtp
        self.assertIn("--mtp", got)
        self.assertIn("--batch-mtp", got)
        self.assertEqual(got[got.index("--batch") + 1], "4")

    def test_not_kept_on_an_unmarked_wide_package(self):
        got = self.engine_args(cfg_cuda(parallel=4), [A6000], fix=None)        # the unfixed W=128 builds: no default, the 0.2.33 path
        self.assertIn("--mtp", got)
        self.assertNotIn("--batch-mtp", got)
        self.assertEqual(got[got.index("--batch") + 1], "4")

    def test_a_single_chat_never_keeps_it(self):
        for cfg in (cfg_cuda(parallel=1), cfg_cuda(parallel=None), cfg_cuda(parallel=1, env={"STRATA_KQP_PARALLEL": "1"})):
            got = self.engine_args(cfg, [A6000])
            self.assertNotIn("--batch-mtp", got)
            self.assertNotIn("--batch", got)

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
        with mock.patch.object(kd, "on_windows", return_value=True), mock.patch.object(kd, "B70_DEFAULT_ON", True):          # the B70 default is on (Windows), and still keeps no --batch-mtp: that follows the NVIDIA default only
            got = self.engine_args(cfg_for("sycl", parallel=4), [B70])
        self.assertNotIn("--batch-mtp", got)


class TestLookup12(CleanEnv):
    """A single chat on a W=128 GGUF-tier CUDA start gets the KQP switches and, where the lookup conditions hold, --lookup-max-t 12 (one decision: kd.decide / kd.lookup_args).
    Parallel 2 or more gets the KQP switches with the VRAM cap and no lookup flag (X5: kqp_fix packages); on an unmarked package neither."""
    ARGS = ["--kv", "int8", "--spec", "2"]
    ON = ["--lookup-max-t", "12"]
    KQP = {"STRATA_KQP_PARALLEL": "1", "STRATA_KQP_CUDA": "1"}

    def look(self, cfg=None, args=None, env=None, window=128, cards=(RTX3090,)):
        cfg = cfg if cfg is not None else cfg_cuda(parallel=1)
        args = list(self.ARGS if args is None else args)
        with pc(list(cards), window), contextlib.redirect_stdout(io.StringIO()):
            return kd.lookup_args(cfg, args, env, window=window, announce=False)                # env None: the process environment with the run config's env over it, as the server calls it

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
        self.assertEqual(env, self.KQP)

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

    def test_a_batch_gets_kqp_and_no_lookup_flag(self):
        for n in (2, 16, 64):
            self.assertEqual(self.kqp(cfg=cfg_cuda(parallel=n)).env, self.KQP, n)           # X5: parallel starts get the KQP default too
            self.assertEqual(self.look(cfg=cfg_cuda(parallel=n)), [], n)
        for batch in (self.ARGS + ["--batch", "2"], self.ARGS + ["--parallel", "4"], self.ARGS + ["--slots", "8"]):
            self.assertEqual(self.look(args=batch), [], batch)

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
        self.assertEqual(self.look(cfg=cfg_cuda(parallel=1, user_args=["--lookup-max-t", "8"])), [])
        for env in ({"STRATA_KQP_PARALLEL": "0"}, {"STRATA_KQP_PARALLEL": "1"}, {"STRATA_KQP_CUDA": "0"}, {"STRATA_KQP_CUDA": "1"}, {"STRATA_KQP_PARALLEL_EXACT": "0"}):
            self.assertEqual(self.look(env=env), [], env)                              # a person's KQP name: nothing added, the flag neither (KQP=0 is the opt-out)
            self.assertIsNone(self.kqp(env=env), env)
        env = {"STRATA_KQP_PARALLEL": "0"}                                                  # child_env has put the run config's env into the environment before this call
        with pc([RTX3090]), contextlib.redirect_stdout(io.StringIO()):
            kd.with_kqp_default_env(cfg_cuda(parallel=1, env={"STRATA_KQP_PARALLEL": "0"}), ["--kv", "int8"], env)
        self.assertEqual(env, {"STRATA_KQP_PARALLEL": "0"})
        with pc([RTX3090]), contextlib.redirect_stdout(io.StringIO()):
            child = server.child_env(cfg_cuda(parallel=1, env={"STRATA_KQP_PARALLEL": "0"}))
        self.assertEqual(child.get("STRATA_KQP_PARALLEL"), "0")
        self.assertNotIn("STRATA_KQP_CUDA", child)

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

    def start(self, cfg, window=128, cards=(RTX3090,), batch_mtp=True, fix=1):
        """(engine argv, child env) of one start, the way the server builds them."""
        with tempfile.TemporaryDirectory() as tmp:
            mtp_dir = Path(tmp) / "mtp-rt-blk40"
            mtp_dir.mkdir()
            for name in ("experts.bin", "dense.bin"):
                (mtp_dir / name).write_bytes(b"ok")
            (mtp_dir / "index.txt").write_text("ok", encoding="utf-8")
            cfg = {**cfg, "drafting": "off", qwen4_family.MTP_CONFIG_KEY: str(mtp_dir), qwen4_family.MTP_MODE_KEY: "auto", qwen4_family.MTP_SPEC_CONFIG_KEY: 3,
                   "args": ["--pack", tmp, "--native", "trunk40-GSQ-RCO-Q4_K_S.gguf", "--kv", "int8", "--max-context", "131072"] + (["--batch-mtp"] if batch_mtp else [])}
            with pc(list(cards), window, fix=fix), mock.patch.object(kd, "verify_max_t", return_value=window), mock.patch("serve.qwen4_kind.probe", return_value=None), \
                    mock.patch("strata_control.qwen4_family.mtp_files_missing", return_value=False), mock.patch("serve.server.drafting_vram_mib", return_value=96 * 1024), \
                    contextlib.redirect_stdout(io.StringIO()):
                return server.engine_args(cfg, announce=False), server.child_env(cfg)

    def test_a_parallel_1_start_never_goes_through_the_batch_code(self):
        # the engine argv has no --batch / --parallel / --slots and no --batch-mtp; the env has the KQP switches; --lookup-max-t 12 is there (parallel 1 explicit, and absent)
        for parallel in (1, None):
            argv, env = self.start({**cfg_cuda(), "parallel": parallel})
            for flag in ("--batch", "--parallel", "--slots", "--batch-mtp"):
                self.assertNotIn(flag, argv, (parallel, flag))
            self.assertEqual(argv[argv.index("--lookup-max-t") + 1], "12", parallel)
            self.assertEqual(env.get("STRATA_KQP_PARALLEL"), "1", parallel)
            self.assertEqual(env.get("STRATA_KQP_CUDA"), "1", parallel)
        cfg = dict(cfg_cuda())
        cfg.pop("parallel")                                                              # a config with no "parallel" key at all
        argv, env = self.start(cfg)
        self.assertNotIn("--batch", argv)
        self.assertNotIn("--batch-mtp", argv)
        self.assertIn("--lookup-max-t", argv)
        self.assertEqual(env.get("STRATA_KQP_PARALLEL"), "1")

    def test_a_parallel_start_gets_kqp_with_the_cap(self):
        # X5 (kqp_fix packages): a parallel start gets the KQP switches, --batch with the VRAM cap (24 GB: 32), --batch-mtp kept, no lookup flag
        for n, batch in ((2, "2"), (16, "16"), (64, "32")):
            argv, env = self.start({**cfg_cuda(), "parallel": n})
            self.assertEqual(argv[argv.index("--batch") + 1], batch, n)
            self.assertIn("--batch-mtp", argv, n)
            self.assertNotIn("--lookup-max-t", argv, n)
            self.assertEqual(env.get("STRATA_KQP_PARALLEL"), "1", n)
            self.assertEqual(env.get("STRATA_KQP_CUDA"), "1", n)

    def test_a_parallel_start_on_an_unmarked_package_is_the_0233_path(self):
        for n in (2, 16, 64):
            argv, env = self.start({**cfg_cuda(), "parallel": n}, batch_mtp=False, fix=None)
            self.assertEqual(argv[argv.index("--batch") + 1], str(n), n)                 # --batch as the old path
            self.assertNotIn("--lookup-max-t", argv, n)
            self.assertNotIn("STRATA_KQP_PARALLEL", env, n)
            self.assertNotIn("STRATA_KQP_CUDA", env, n)
        argv, env = self.start({**cfg_cuda(), "parallel": 16, "env": {"STRATA_KQP_PARALLEL": "1"}}, batch_mtp=True)
        self.assertIn("--batch-mtp", argv)                                               # the person's opt-in at parallel is honoured: --batch-mtp kept, env theirs
        self.assertEqual(env.get("STRATA_KQP_PARALLEL"), "1")
        self.assertNotIn("--lookup-max-t", argv)

    def test_the_run_configs_env_is_read_by_the_server_path(self):
        # a person who sets STRATA_LOOKUP_MAX_T=0 in the run config's env gets no flag; the same through the process environment
        argv, env = self.start({**cfg_cuda(parallel=1), "env": {"STRATA_LOOKUP_MAX_T": "0"}})
        self.assertNotIn("--lookup-max-t", argv)
        self.assertEqual(env.get("STRATA_KQP_PARALLEL"), "1")                           # the lookup opt-out leaves the KQP default alone
        os.environ["STRATA_LOOKUP_MAX_T"] = "0"
        argv, env = self.start(cfg_cuda(parallel=1))
        self.assertNotIn("--lookup-max-t", argv)
        del os.environ["STRATA_LOOKUP_MAX_T"]
        argv, env = self.start({**cfg_cuda(parallel=1), "env": {"STRATA_LOOKUP_MAX_T": "12"}})
        self.assertEqual(argv[argv.index("--lookup-max-t") + 1], "12")

    def test_engine_args_reach_the_flag(self):
        argv, env = self.start(cfg_cuda(parallel=1))
        self.assertIn("--spec", argv)
        self.assertEqual(argv[argv.index("--lookup-max-t") + 1], "12")
        self.assertNotIn("--lookup-max-t", self.start(cfg_cuda(parallel=1), window=8)[0])
        self.assertNotIn("--lookup-max-t", self.start({**cfg_cuda(parallel=1), "env": {"STRATA_KQP_PARALLEL": "0"}})[0])
        self.assertEqual(self.start({**cfg_cuda(parallel=1), "env": {"STRATA_KQP_PARALLEL": "0"}})[1].get("STRATA_KQP_PARALLEL"), "0")


if __name__ == "__main__":
    unittest.main()
