"""STRATA_KQP_METAL on by default on a Mac (owner 2026-12-17), the Control's part:
- the Control passes STRATA_KQP_METAL=1 to a Qwen4 Mac engine that has the feature (ENGINE_FEATURE_MIN["metal_kqp"]) AND a wide window (BUILD.json / manifest "verify_max_t" >= 64); the person's value wins, 0 too;
- the joint-prefill coalesce follows it; the parallel cap goes past 8 up to what the Mac's memory holds (the cap itself: tests/terminal/test_mac_parallel_ram_cap.py);
- nothing changes off a Mac, on another backend or model, with an older or narrow (W=8) engine.

    python -m pytest tests/terminal/test_kqp_metal_default.py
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
from serve import qwen4_kind, server                      # noqa: E402
from serve.server_parts import engines                    # noqa: E402
from strata_control import qwen4_family as F, qwen4_fit   # noqa: E402

GSQ_BYTES = 20_437_597_504            # GSQ-RCO-Q4_K_S trunk view (GGUF_QUANTS["GSQ-RCO-Q4_K_S"]["trunk_view"])
ENV_NAME = "STRATA_KQP_METAL"


def mac_cfg(**over) -> dict:
    cfg = {"exe": "component:strata-q4-lite", "arch": F.ARCH, "backend": "metal", "model_name": "qwen4-35b-a3b-gsq-rco-q4_k_s",
           "args": ["--pack", "/p", "--native", "/nonexistent/trunk40-GSQ-RCO-Q4_K_S.gguf", "--kv", "int8", "--max-context", "8192"], "env": dict(F.METAL_ENV)}
    cfg.update(over)
    return cfg


class Engine:
    """An installed q4_lite engine of `version` whose manifest / BUILD.json says `verify` (None: no key)."""

    def __init__(self, version="0.1.84", verify=64, where="build_json"):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        raw = {"version": version}
        if verify is not None and where == "manifest":
            raw["verify_max_t"] = verify
        if verify is not None and where == "build_json":
            (root / "BUILD.json").write_text(json.dumps({"version": version, "verify_max_t": verify}), encoding="utf-8")
        self.have = [SimpleNamespace(version=version, raw=raw, root=root)]

    def __enter__(self):
        self.patch = mock.patch("strata_control.shape_engine.installed", lambda shape, components=None: self.have)
        self.patch.start()
        return self

    def __exit__(self, *exc):
        self.patch.stop()
        self.tmp.cleanup()


class Clean(unittest.TestCase):
    def setUp(self):
        for patcher in (mock.patch.dict(os.environ, {}, clear=False), mock.patch("sys.platform", "darwin")):
            patcher.start()
            self.addCleanup(patcher.stop)
        for name in (ENV_NAME, "STRATA_COALESCE_PREFILL", "STRATA_COALESCE_WAIT_MS", "STRATA_KQP_PARALLEL", "STRATA_BATCH_MTP"):
            os.environ.pop(name, None)


class TestEngineGate(Clean):
    def test_window_from_build_json_or_manifest(self):
        with Engine(verify=64, where="build_json"):
            self.assertEqual(F.engine_verify_max_t(), 64)
        with Engine(verify=128, where="manifest"):
            self.assertEqual(F.engine_verify_max_t(), 128)
        with Engine(verify=None):
            self.assertEqual(F.engine_verify_max_t(), 0)              # no key: W=8
        with Engine(verify=16, where="build_json") as e:
            e.have[0].raw["verify_max_t"] = 64                         # the manifest speaks first
            self.assertEqual(F.engine_verify_max_t(), 64)

    def test_ready_needs_the_version_and_the_window(self):
        self.assertFalse(F.kqp_metal_engine_ready())                   # no engine installed
        with mock.patch("strata_control.shape_engine.installed", lambda shape, components=None: []):
            self.assertFalse(F.kqp_metal_engine_ready())
        with Engine("0.1.84", 64):
            self.assertTrue(F.kqp_metal_engine_ready())
        with Engine("0.1.85", 128):
            self.assertTrue(F.kqp_metal_engine_ready())
        with Engine("0.1.84", 8):
            self.assertFalse(F.kqp_metal_engine_ready())               # the release W=8 package
        with Engine("0.1.84", 32):
            self.assertFalse(F.kqp_metal_engine_ready())
        with Engine("0.1.84", None):
            self.assertFalse(F.kqp_metal_engine_ready())
        with Engine("0.1.83", 64):
            self.assertFalse(F.kqp_metal_engine_ready())               # a build before the feature
        self.assertEqual(F.ENGINE_FEATURE_MIN["metal_kqp"], "0.1.84")


class TestDefaultEnv(Clean):
    def test_on_by_default_with_a_wide_engine(self):
        with Engine("0.1.84", 64):
            self.assertEqual(F.kqp_metal_default_env(mac_cfg()), {ENV_NAME: "1"})
            self.assertEqual(F.kqp_metal_state(mac_cfg()), "default")

    def test_nothing_with_an_older_or_narrow_engine(self):
        for version, verify in (("0.1.83", 64), ("0.1.84", 8), ("0.1.84", None)):
            with Engine(version, verify):
                self.assertEqual(F.kqp_metal_default_env(mac_cfg()), {}, (version, verify))
                self.assertEqual(F.kqp_metal_state(mac_cfg()), "unset")

    def test_the_persons_value_wins_zero_too(self):
        with Engine("0.1.84", 64):
            os.environ[ENV_NAME] = "0"
            self.assertEqual(F.kqp_metal_default_env(mac_cfg()), {})
            self.assertEqual(F.kqp_metal_state(mac_cfg()), "off")
            os.environ[ENV_NAME] = "1"
            self.assertEqual(F.kqp_metal_default_env(mac_cfg()), {})   # theirs is passed as it is: nothing added
            self.assertEqual(F.kqp_metal_state(mac_cfg()), "person")
            cfg = mac_cfg(env={**F.METAL_ENV, ENV_NAME: "0"})          # the config's env overrides the process's, as in the engine's start
            self.assertEqual(F.kqp_metal_state(cfg), "off")
            os.environ.pop(ENV_NAME)
            self.assertEqual(F.kqp_metal_state(mac_cfg(env={ENV_NAME: "off"})), "off")
            self.assertEqual(F.kqp_metal_state(mac_cfg(env={ENV_NAME: "1"})), "person")

    def test_a_person_one_counts_on_a_narrow_engine_too(self):
        with Engine("0.1.84", 8):
            os.environ[ENV_NAME] = "1"
            self.assertEqual(F.kqp_metal_state(mac_cfg()), "person")

    def test_not_on_another_platform_backend_or_model(self):
        with Engine("0.1.84", 64):
            with mock.patch("sys.platform", "linux"):
                self.assertEqual(F.kqp_metal_default_env(mac_cfg()), {})
            self.assertEqual(F.kqp_metal_default_env(mac_cfg(), platform_name="win32"), {})
            for be in ("cuda", "hip", "sycl", None):
                self.assertEqual(F.kqp_metal_default_env(mac_cfg(backend=be)), {}, be)
            self.assertEqual(F.kqp_metal_default_env(mac_cfg(arch="flash_next", exe="component:strata")), {})        # a Flash-Next Mac start: not measured
            self.assertEqual(F.kqp_metal_default_env({}), {})
            self.assertEqual(F.kqp_metal_default_env(None), {})

    def test_with_kqp_metal_env_adds_once_and_says_so(self):
        with Engine("0.1.84", 64):
            env = {"PATH": "x"}
            buf = io.StringIO()
            with redirect_stdout(buf):
                qwen4_kind.with_kqp_metal_env(mac_cfg(), [], env)
            self.assertEqual(env[ENV_NAME], "1")
            self.assertIn("STRATA_KQP_METAL=1", buf.getvalue())
            env = {ENV_NAME: "0"}
            qwen4_kind.with_kqp_metal_env(mac_cfg(), [], env)
            self.assertEqual(env, {ENV_NAME: "0"})
        with Engine("0.1.84", 8):
            env = {}
            qwen4_kind.with_kqp_metal_env(mac_cfg(), [], env)
            self.assertEqual(env, {})

    def test_child_env_of_the_server(self):
        cfg = mac_cfg()
        with Engine("0.1.84", 64), mock.patch.object(server, "COALESCE_PREFILL", 0), mock.patch.object(server, "COALESCE_WAIT_MS", 0), redirect_stdout(io.StringIO()):
            env = server.child_env(cfg)
            self.assertEqual(env.get(ENV_NAME), "1")
            self.assertEqual(server.COALESCE_PREFILL, 64)
        cfg0 = mac_cfg(env={**F.METAL_ENV, ENV_NAME: "0"})
        with Engine("0.1.84", 64), mock.patch.object(server, "COALESCE_PREFILL", 0), redirect_stdout(io.StringIO()):
            env = server.child_env(cfg0)
            self.assertEqual(env.get(ENV_NAME), "0")
            self.assertEqual(server.COALESCE_PREFILL, 0)
        with Engine("0.1.84", 8), mock.patch.object(server, "COALESCE_PREFILL", 0), redirect_stdout(io.StringIO()):
            env = server.child_env(cfg)
            self.assertNotIn(ENV_NAME, env)
            self.assertEqual(server.COALESCE_PREFILL, 0)


class TestCoalesce(Clean):
    def test_follows_the_switch(self):
        with mock.patch.object(server, "COALESCE_PREFILL", 0), mock.patch.object(server, "COALESCE_WAIT_MS", 0):
            self.assertTrue(server.kqp_metal_coalesce({ENV_NAME: "1"}))
            self.assertEqual((server.COALESCE_PREFILL, server.COALESCE_WAIT_MS), (64, 20))
        for env in ({}, {ENV_NAME: "0"}, {ENV_NAME: "off"}, {ENV_NAME: "1", "STRATA_COALESCE_PREFILL": "0"}, {ENV_NAME: "1", "STRATA_COALESCE_PREFILL": "8"}):
            with mock.patch.object(server, "COALESCE_PREFILL", 0), mock.patch.object(server, "COALESCE_WAIT_MS", 0):
                self.assertFalse(server.kqp_metal_coalesce(env), env)
                self.assertEqual(server.COALESCE_PREFILL, 0)
        with mock.patch.object(server, "COALESCE_PREFILL", 0):
            self.assertFalse(server.kqp_metal_coalesce({ENV_NAME: "1"}, platform_name="linux"))
        with mock.patch.object(server, "COALESCE_PREFILL", 16), mock.patch.object(server, "COALESCE_WAIT_MS", 5):
            self.assertFalse(server.kqp_metal_coalesce({ENV_NAME: "1"}))
            self.assertEqual((server.COALESCE_PREFILL, server.COALESCE_WAIT_MS), (16, 5))


class TestParallelArgs(Clean):
    def run_args(self, cfg, ram, **kw):
        buf = io.StringIO()
        with redirect_stdout(buf):
            out = engines.parallel_args(cfg, list(cfg["args"]), ram_gb=ram, **kw)
        return out, buf.getvalue()

    def test_a_big_mac_gets_64_with_the_switch_on(self):
        with Engine("0.1.84", 64):
            out, said = self.run_args(mac_cfg(parallel=64), 128)
            self.assertEqual(out, ["--batch", "64"])
            self.assertEqual(said, "")

    def test_cap_table_with_the_switch_on(self):
        with Engine("0.1.84", 64):
            for ram, held in ((16, 1), (24, 1), (36, 6), (48, 24), (64, 48), (96, 64), (128, 64)):
                out, said = self.run_args(mac_cfg(parallel=64), ram)
                self.assertEqual(out, ["--batch", str(held)] if held > 1 else [], ram)       # the RAM rule always wins (no floor of 8); one slot = no --batch
                if held < 64:
                    self.assertEqual(said.count("[strata]"), 1, said)           # one line when the cap is below what was asked
                    self.assertIn(f"holds about {held} requests", said)
                    self.assertIn(f"it will use {held}", said)
                else:
                    self.assertEqual(said, "")

    def test_the_ram_cap_wins_at_128k_on_36_and_48_gb(self):
        # QA-MAC: Compact 128K int8 = 9.5 GB + 4.57 GB a slot; 8 slots = 42 GB, which does not fit a 36 or 48 GB Mac inside 70 %
        compact = dict(model_name="qwen4-35b-a3b-compact", args=["--model", "/x/Qwen4-35B-A3B-Compact.strata", "--max-context", "131072", "--kv", "int8"])
        gsq = dict(args=["--pack", "/p", "--native", "/nonexistent/trunk40-GSQ-RCO-Q4_K_S.gguf", "--kv", "int8", "--max-context", "131072"])
        with Engine("0.1.84", 64):
            for cfg_extra in (compact, gsq):
                for ram, want in ((36, 1), (48, 3 if cfg_extra is compact else 2)):
                    for asked in (8, 16, 64):
                        out, said = self.run_args(mac_cfg(parallel=asked, **cfg_extra), ram)
                        self.assertEqual(out, ["--batch", str(want)] if want > 1 else [], (ram, asked))
                        self.assertIn(f"holds about {want} requests", said)
                        used = want
                        self.assertLessEqual(9.5 + (used - 1) * 4.57, 0.70 * ram)           # QA-MAC's measured price at the count the Control passes

    def test_the_ram_cap_applies_whatever_the_kqp_state(self):
        # QA-MAC: the W=64 engine with KQP off already holds 43 GB at --parallel 8 at 128K; the cap protects every Qwen4 start on Metal
        compact = dict(model_name="qwen4-35b-a3b-compact", args=["--model", "/x/Qwen4-35B-A3B-Compact.strata", "--max-context", "131072", "--kv", "int8"])
        arms = (("W=64, switch on by default", Engine("0.1.84", 64), {}),
                ("W=64, person 0 (env)", Engine("0.1.84", 64), {ENV_NAME: "0"}),
                ("W=64 package without the feature", Engine("0.1.83", 64), {}),
                ("W=8 package", Engine("0.1.84", 8), {}),
                ("no window key", Engine("0.1.84", None), {}))
        for label, engine, env in arms:
            with engine, mock.patch.dict(os.environ, env):
                for ram, want in ((36, None), (48, 3), (64, 5)):
                    out, said = self.run_args(mac_cfg(parallel=8, **compact), ram)
                    self.assertEqual(out, ["--batch", str(want)] if want else [], (label, ram))
                    self.assertIn(f"holds about {1 if want is None else want} requests", said)
                out, said = self.run_args(mac_cfg(parallel=8, **compact), 128)       # 15 held: 8 asked, nothing lowered, nothing said
                self.assertEqual((out, said), (["--batch", "8"], ""), label)
        with Engine("0.1.84", 8):                                                    # the config's own env 0
            out, said = self.run_args(mac_cfg(parallel=8, env={ENV_NAME: "0"}, **compact), 36)
            self.assertEqual(out, [])

    def test_the_cap_only_lowers_it_never_lifts_without_the_switch(self):
        with Engine("0.1.84", 8):
            out, said = self.run_args(mac_cfg(parallel=64), 128)             # 8K GSQ holds 64 on 128 GB, but the switch is off: the engine caps at 8 and the old line says so
            self.assertEqual(out, ["--batch", "8"])
            self.assertIn("at most 8 requests", said)

    def test_ultra_like_slots_on_the_same_macs(self):
        ultra = dict(model_name="qwen4-35b-a3b-ultra", args=["--model", "/x/Qwen4-35B-A3B-Ultra.strata", "--max-context", "131072", "--kv", "int8"])
        with Engine("0.1.84", 64):
            got = {ram: self.run_args(mac_cfg(parallel=64, **ultra), ram)[0] for ram in (36, 64, 96, 128)}
            self.assertEqual(got, {36: [], 64: ["--batch", "2"], 96: ["--batch", "7"], 128: ["--batch", "11"]})

    def test_fewer_than_the_cap_passes_untouched(self):
        with Engine("0.1.84", 64):
            self.assertEqual(self.run_args(mac_cfg(parallel=4), 128), (["--batch", "4"], ""))
            self.assertEqual(self.run_args(mac_cfg(parallel=16), 128), (["--batch", "16"], ""))
            self.assertEqual(self.run_args(mac_cfg(parallel=1), 128), ([], ""))
            out, said = self.run_args(mac_cfg(parallel=8), 16)                    # a 16 GB Mac asked for 8: it holds 1, the RAM rule wins, said once
            self.assertEqual(out, [])
            self.assertEqual(said.count("[strata]"), 1)
            self.assertIn("it will use 1", said)

    def test_off_keeps_the_old_cap_and_line(self):
        for engine in (Engine("0.1.84", 8), Engine("0.1.83", 64), Engine("0.1.84", None)):
            with engine:
                out, said = self.run_args(mac_cfg(parallel=64), 128)
                self.assertEqual(out, ["--batch", "8"])                        # the switch is off: the engine's own 8, one line
                self.assertIn("at most 8 requests", said)
        with Engine("0.1.84", 64):
            os.environ[ENV_NAME] = "0"
            out, said = self.run_args(mac_cfg(parallel=64), 128)
            self.assertEqual(out, ["--batch", "8"])
            self.assertIn("at most 8 requests", said)
            os.environ.pop(ENV_NAME)
            out, said = self.run_args(mac_cfg(parallel=64, env={ENV_NAME: "0"}), 128)
            self.assertIn("at most 8 requests", said)

    def test_unknown_memory_keeps_the_old_cap(self):
        with Engine("0.1.84", 64), mock.patch("strata_control.mac_fit.mac_info", return_value={"ram_gb": 0}):
            out, said = self.run_args(mac_cfg(parallel=64), None)
            self.assertEqual(out, ["--batch", "64"])
            self.assertIn("at most 8 requests", said)

    def test_a_person_one_lifts_the_cap_on_any_engine(self):
        with Engine("0.1.84", 8):
            os.environ[ENV_NAME] = "1"
            self.assertEqual(self.run_args(mac_cfg(parallel=64), 128)[0], ["--batch", "64"])
            self.assertEqual(self.run_args(mac_cfg(parallel=64), 16)[0], [])

    def test_not_a_mac_not_qwen4(self):
        with Engine("0.1.84", 64):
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

    def test_the_args_own_batch_still_wins(self):
        with Engine("0.1.84", 64):
            cfg = mac_cfg(parallel=64)
            self.assertEqual(engines.parallel_args(cfg, [*cfg["args"], "--batch", "3"], ram_gb=128), [])


class TestParallelOffered(Clean):
    """The Parallel choice on a Mac (launch notices, the MCP menu): offered only with the same gate as the default, up to the RAM cap."""

    def test_offered_with_the_gate_only(self):
        for build in ("Compact", "Balanced", "Ultra", "GSQ-RCO-Q4_K_S", "UD-Q4_K_XL"):
            with Engine("0.1.84", 64):
                self.assertTrue(F.parallel_offered(build, "metal"), build)
            for version, verify in (("0.1.84", 8), ("0.1.84", None), ("0.1.83", 64)):
                with Engine(version, verify):
                    self.assertFalse(F.parallel_offered(build, "metal"), (build, version, verify))
        with Engine("0.1.84", 64):
            self.assertFalse(F.parallel_offered("not-a-build", "metal"))
            os.environ[ENV_NAME] = "0"
            self.assertFalse(F.parallel_offered("Compact", "metal"))                # the person's 0
            os.environ[ENV_NAME] = "1"
            self.assertTrue(F.parallel_offered("Compact", "metal"))

    def test_other_backends_unchanged(self):
        with Engine("0.1.84", 64):
            self.assertFalse(F.parallel_offered("Compact", "sycl"))

    def test_default_stays_one_and_no_standalone_flag(self):
        with Engine("0.1.84", 64):
            self.assertEqual(F.parallel_for("Compact", None, 8192, False, backend="metal"), 1)
            self.assertEqual(F.parallel_args(16, "Compact", "metal"), [])                # the server's `--batch N` carries the slots, never the standalone host's `--parallel N`

    def test_menu_stops_at_the_ram_cap(self):
        compact_128k = {16: [1], 24: [1], 36: [1], 48: [1, 2], 64: [1, 2, 4], 96: [1, 2, 4, 8], 128: [1, 2, 4, 8]}
        for ram, menu in compact_128k.items():
            self.assertEqual(F.metal_parallel_choices("Compact", ram, 131072, "int8"), menu, ram)
        self.assertEqual(F.metal_parallel_choices("Compact", 128, 8192, "int8"), [1, 2, 4, 8, 16, 32, 64])
        self.assertEqual(F.metal_parallel_choices("Compact", 36, 8192, "int8"), [1, 2, 4, 8])
        self.assertEqual(F.metal_parallel_choices("Compact", None, 8192, "int8"), [1])
        self.assertEqual(F.metal_parallel_cap("Ultra", 36, 131072, "int8"), 1)

    def test_launch_notice_keeps_to_the_cap(self):
        from strata_cli.launch import settings as S
        def notes(parallel, ram, ctx=131072):
            s = S.LaunchSettings(family="qwen4-35b-a3b", model="Compact", parallel=parallel, context=ctx)
            return S.qwen4_parallel_notices(s, vram_gb=None, ram_gb=ram, vendor="apple")
        with Engine("0.1.84", 64):
            self.assertEqual(notes(1, 36), [])
            self.assertEqual(notes(2, 48), [])
            warn = notes(16, 48)
            self.assertEqual(len(warn), 1)
            self.assertIn("it keeps 3", warn[0].line())
            self.assertEqual(notes(64, 128, 8192), [])
        with Engine("0.1.84", 8):
            self.assertIn("one request at a time", notes(8, 128, 8192)[0].line())


if __name__ == "__main__":
    unittest.main()
