"""Qwen4-35B-A3B through serve (serve/qwen4_kind.py): the engine is the Strata engine program of the q4_lite shape, so its start is the generic one; the family's own parts are the sidecar
(`qwen4_mtp`) and the Loop file (`qwen4_loop`) turned into engine flags at the start, the picture reader kept only for an engine that says images=1, and the thinking effort
(off | low | high | xhigh) as the config's reasoning_effort.  Another model's config goes through the unchanged path.

    python -m pytest serve/test_qwen4_kind.py
"""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

TERMINAL = Path(__file__).resolve().parents[1]
if str(TERMINAL) not in sys.path:
    sys.path.insert(0, str(TERMINAL))

from serve import qwen4_kind as K  # noqa: E402
from serve import server  # noqa: E402
from serve.server_parts import http_api  # noqa: E402
from strata_control import qwen4_family as F  # noqa: E402
ALL_READY = {k: True for k in F.LOOP_READY}          # the table with every (source, backend) supported: the behaviour of Loop on
STRATA_READY = {k: True for k in F.STRATA_BUILD_FLAG_READY}          # the strata-q4-lite flag table with every flag ready

CFG = {"exe": "component:strata-q4-lite", "arch": "qwen4exp_q4_lite", "model_name": "qwen4-35b-a3b-compact", "drafting": "off",
       "args": ["--native", "C:/m/Qwen4-35B-A3B-Compact.strata", "--ple-gguf", "C:/m/Qwen4-35B-A3B-PLE-Q4.gguf", "--vision", "C:/m/Qwen4-35B-A3B-Vision.strata", "--ctx", "32768"]}


EXE = "C:/engine/shapes/q4_lite/strata.exe"


def with_info(info):
    return mock.patch.object(K, "probe", return_value=info)


class Which(unittest.TestCase):
    def test_only_a_qwen4_config_is_taken(self):
        self.assertTrue(K.is_qwen4(CFG))
        self.assertTrue(K.is_qwen4({"exe": "component:strata-q4-lite"}))
        self.assertTrue(K.is_qwen4({"arch": "qwen4exp_q4_lite"}))
        self.assertTrue(K.is_qwen4({"exe": "C:/engine/shapes/q4_lite/strata-q4-lite.exe"}))
        for other in ({"arch": "ling32"}, {"arch": "inkling2_loop"}, {"exe": "component:strata-engine"}, {"arch": "qwen35moe"}, {}, None):
            self.assertFalse(K.is_qwen4(other), other)

    def test_the_family_module_and_serve_agree(self):
        self.assertEqual((K.ARCH, K.REFERENCE), (F.ARCH, "component:" + F.COMPONENT))
        self.assertEqual(set(K.CONFIG_KEYS), {F.MTP_CONFIG_KEY, F.MTP_MODE_KEY, F.LOOP_CONFIG_KEY})


class Sidecars(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.addCleanup(self._td.cleanup)
        self.td = Path(self._td.name)
        self.mtp, self.loop = self.td / F.MTP_FILE, self.td / F.LOOP_FILE
        self.mtp.write_bytes(b"m")
        self.loop.write_bytes(b"l")

    def cfg(self, **kw):
        return {**CFG, **kw}

    @mock.patch.dict(F.STRATA_BUILD_FLAG_READY, STRATA_READY)          # the strata-q4-lite engine takes every optional flag: the older behaviour
    def test_nothing_is_added_without_the_keys_and_the_arguments_are_the_generic_ones(self):
        with with_info({"arch": "qwen4exp_q4_lite", "images": "1"}):
            args = server.engine_args(self.cfg(), EXE, announce=False)
        for flag in ("--mtp", *F.ENGINE_LOOP_FLAGS):
            self.assertNotIn(flag, args)
        self.assertEqual(args[:2], ["--native", "C:/m/Qwen4-35B-A3B-Compact.strata"])
        self.assertIn("--vision", args)

    @mock.patch.dict(F.STRATA_BUILD_FLAG_READY, STRATA_READY)          # the strata-q4-lite engine takes every optional flag: the older behaviour
    def test_the_sidecar_becomes_the_engines_flag_for_auto_and_on_and_not_for_off(self):
        for mode in ("auto", "on"):
            with with_info({"arch": "x", "images": "1", "mtp": "1"}):
                args = server.engine_args(self.cfg(**{F.MTP_CONFIG_KEY: str(self.mtp), F.MTP_MODE_KEY: mode}), EXE, announce=False)
            self.assertEqual(args[args.index(F.ENGINE_FILE_FLAGS["mtp"]) + 1], str(self.mtp))
        with with_info({"arch": "x", "images": "1"}):
            args = server.engine_args(self.cfg(**{F.MTP_CONFIG_KEY: str(self.mtp), F.MTP_MODE_KEY: "off"}), EXE, announce=False)
        self.assertNotIn(F.ENGINE_FILE_FLAGS["mtp"], args)

    def test_the_gguf_build_swaps_its_plain_spec_for_the_drafters(self):
        cfg = self.cfg(**{F.MTP_CONFIG_KEY: str(self.mtp), F.MTP_MODE_KEY: "auto", "model_name": "qwen4-35b-a3b-ud-q4_k_xl"})
        cfg["args"] = ["--native", "C:/m/trunk40.gguf", "--spec", "2", "--max-context", "32768"]
        with with_info({"arch": "x", "images": "1", "mtp": "1"}):
            args = server.engine_args(cfg, EXE, announce=False)
        self.assertEqual(args[args.index("--spec") + 1], "3")                        # the K of the config (qwen4_mtp_spec), default 3
        self.assertEqual(args[args.index("--spec-min-p") + 1], "0.5")
        self.assertEqual(args.count("--spec"), 1)
        cfg[F.MTP_SPEC_CONFIG_KEY] = 4
        with with_info({"arch": "x", "images": "1", "mtp": "1"}):
            args4 = server.engine_args(cfg, EXE, announce=False)
        self.assertEqual(args4[args4.index("--spec") + 1], "4")                      # the K setup / the launcher chose for a 24 GB card
        self.assertEqual(args[args.index("--mtp") + 1], str(self.mtp))
        cfg[F.MTP_MODE_KEY] = "off"
        with with_info({"arch": "x", "images": "1"}):
            args = server.engine_args(cfg, EXE, announce=False)
        self.assertEqual(args[args.index("--spec") + 1], "2")                   # a native pack needs --spec >= 2 even without the drafter

    @mock.patch.dict(F.STRATA_BUILD_FLAG_READY, STRATA_READY)          # the strata-q4-lite engine takes every optional flag: the older behaviour
    def test_an_engine_that_says_mtp_0_starts_without_it_with_one_line(self):
        with with_info({"arch": "x", "images": "1", "mtp": "0"}), mock.patch("builtins.print") as pr:
            args = server.engine_args(self.cfg(**{F.MTP_CONFIG_KEY: str(self.mtp)}), EXE, announce=True)
        self.assertNotIn(F.ENGINE_FILE_FLAGS["mtp"], args)
        self.assertTrue(any("does not take the MTP sidecar" in str(c) for c in pr.call_args_list))

    @mock.patch.dict(F.LOOP_READY, ALL_READY)          # the engine supports Loop: the behaviour of the switch on
    @mock.patch.dict(F.STRATA_BUILD_FLAG_READY, STRATA_READY)          # the strata-q4-lite engine takes every optional flag: the older behaviour
    def test_loop_is_added_only_with_its_key_and_the_file(self):
        with with_info({"arch": "x", "images": "1"}):
            on = server.engine_args(self.cfg(**{F.LOOP_CONFIG_KEY: str(self.loop)}), EXE, announce=False)
            gone = server.engine_args(self.cfg(**{F.LOOP_CONFIG_KEY: str(self.td / "missing.safetensors")}), EXE, announce=False)
        i = on.index("--loop")
        self.assertEqual(on[i:i + 4], ["--loop", "2", "--loop-file", str(self.loop)])      # a .strata build (Compact): the standalone engine's own spelling
        self.assertNotIn("--loop-file", gone)

    @mock.patch.dict(F.LOOP_READY, ALL_READY)          # the engine supports Loop: the behaviour of the switch on
    def test_loop_flags_already_in_the_arguments_are_not_doubled(self):
        cfg = self.cfg(args=[*CFG["args"], "--loop-adapter", str(self.loop), "--loop-passes", "2", "--loop-coda", "universal", "--loop-direct-t1"], **{F.LOOP_CONFIG_KEY: str(self.loop)})
        with with_info({"arch": "x", "images": "1"}):
            args = server.engine_args(cfg, EXE, announce=False)
        for flag in F.ENGINE_LOOP_FLAGS:
            self.assertEqual(args.count(flag), 1, flag)
        self.assertEqual(args[args.index("--loop-coda") + 1], "universal")              # a flag the person wrote is kept, not replaced and not doubled

    def test_the_config_keys_never_reach_the_generic_path(self):
        cfg = self.cfg(**{F.MTP_CONFIG_KEY: str(self.mtp), F.LOOP_CONFIG_KEY: str(self.loop)})
        inner = K.split_config(cfg)
        for key in K.CONFIG_KEYS:
            self.assertNotIn(key, inner)
        self.assertTrue(inner[K.SPLIT_MARK])
        self.assertIn(F.MTP_CONFIG_KEY, cfg)                                          # the caller's config is not changed


class Pictures(unittest.TestCase):
    @mock.patch.dict(F.STRATA_BUILD_FLAG_READY, STRATA_READY)          # the strata-q4-lite engine takes every optional flag: the older behaviour
    def test_the_reader_stays_only_on_an_engine_that_says_images_1(self):
        with with_info({"arch": "x", "images": "1", "vision": "gpu"}):
            self.assertIn("--vision", server.engine_args(dict(CFG), EXE, announce=False))
        for info in ({"arch": "x", "images": "0"}, {"arch": "x"}, None):
            with with_info(info), mock.patch("builtins.print") as pr:
                args = server.engine_args(dict(CFG), EXE, announce=True)
            self.assertNotIn("--vision", args)
            self.assertNotIn("C:/m/Qwen4-35B-A3B-Vision.strata", args)
            self.assertEqual(args[args.index("--ple-gguf") + 1], "C:/m/Qwen4-35B-A3B-PLE-Q4.gguf")        # the rest stays
            self.assertTrue(any("does not read images yet" in str(c) for c in pr.call_args_list))

    def test_info_lines_are_parsed(self):
        self.assertEqual(K.parse_info("junk\narch=qwen4 layers=40 images=1 mtp=1\n"), {"arch": "qwen4", "layers": "40", "images": "1", "mtp": "1"})
        self.assertEqual(K.parse_info("nothing here"), {})


class Effort(unittest.TestCase):
    def test_the_level_becomes_the_requests_default(self):
        self.assertEqual(K.effort_default({F.EFFORT_CONFIG_KEY: "high"}), "high")
        self.assertEqual(K.effort_default({F.EFFORT_CONFIG_KEY: "low"}), "low")
        self.assertEqual(K.effort_default({F.EFFORT_CONFIG_KEY: "xhigh"}), "xhigh")
        self.assertEqual(K.effort_default({F.EFFORT_CONFIG_KEY: "off"}), "none")
        self.assertEqual(K.effort_default({"thinking": "on"}), "high")                # the plain switch is the alias
        self.assertEqual(K.effort_default({"thinking": "off"}), "none")
        self.assertIsNone(K.effort_default({}))

    def test_the_configs_own_reasoning_effort_wins(self):
        self.assertIsNone(K.effort_default({"reasoning_effort": "low", F.EFFORT_CONFIG_KEY: "high"}))

    def test_the_template_table_decides_the_words_when_it_is_filled_in(self):
        with mock.patch.dict(F.EFFORT_TEMPLATE_VALUE, {"high": "high_template", "off": "no_think"}):
            self.assertEqual(K.effort_default({F.EFFORT_CONFIG_KEY: "high"}), "high_template")
            self.assertEqual(K.effort_default({F.EFFORT_CONFIG_KEY: "off"}), "none")                 # off is always the config vocabulary's none
            self.assertEqual(K.effort_default({F.EFFORT_CONFIG_KEY: "low"}), "low")

    def test_the_shared_defaults_accept_xhigh_only_for_qwen4(self):
        self.assertEqual(http_api.clean_shared_defaults({"reasoning_effort": "xhigh"}, qwen4=True), {"reasoning_effort": "xhigh"})
        with self.assertRaises(ValueError):
            http_api.clean_shared_defaults({"reasoning_effort": "xhigh"})
        self.assertEqual(http_api.clean_shared_defaults({"reasoning_effort": "high"}), {"reasoning_effort": "high"})
        self.assertEqual(http_api.clean_shared_defaults({"reasoning_effort": "max"}, hy4=True), {"reasoning_effort": "max"})


class Others(unittest.TestCase):
    def test_another_models_arguments_are_the_generic_ones_untouched(self):
        cfg = {"exe": "component:strata-engine", "arch": "qwen4exp", "model_name": "qwen3.8-flash-next", "drafting": "off", "args": ["--gguf", "x.gguf", "--vision", "v.gguf"]}
        with mock.patch.object(K, "probe") as probe:
            args = server.engine_args(dict(cfg), EXE, announce=False)
            probe.assert_not_called()
        self.assertEqual(args[:4], ["--gguf", "x.gguf", "--vision", "v.gguf"])


class LoopComing(unittest.TestCase):
    """A config from an earlier setup with the Loop key or flags starts without them where qwen4_family.LOOP_READY is False for its build and backend, with one log line."""

    def test_the_key_and_the_flags_are_ignored(self):
        with tempfile.TemporaryDirectory() as d:
            loop = Path(d) / F.LOOP_FILE
            loop.write_bytes(b"x")
            cfg = dict(CFG, **{F.LOOP_CONFIG_KEY: str(loop)})
            cfg["args"] = [*cfg["args"], "--loop-adapter", str(loop), "--loop-passes", "2", "--loop-coda", "universal", "--loop-direct-t1"]
            args = K.extra_args(cfg, cfg["args"], None, announce=False)
        for flag in F.ENGINE_LOOP_FLAGS:
            self.assertNotIn(flag, args)
        with mock.patch("builtins.print") as pr:
            K.extra_args(cfg, cfg["args"], None, announce=True)
        self.assertEqual(sum(F.loop_coming_note("Compact", "cuda") in str(c) for c in pr.call_args_list), 1)

    def test_only_the_patched_combination_gets_the_flags(self):
        with tempfile.TemporaryDirectory() as d:
            loop = Path(d) / F.LOOP_FILE
            loop.write_bytes(b"x")
            gguf = dict(CFG, **{F.LOOP_CONFIG_KEY: str(loop), "model_name": "qwen4-35b-a3b-ud-q4_k_xl"})
            compact = dict(CFG, **{F.LOOP_CONFIG_KEY: str(loop)})
            with mock.patch.dict(F.LOOP_READY, {("gguf", "cuda"): True, ("gguf", "metal"): False}):
                on = K.extra_args(gguf, gguf["args"], None, announce=False)
                self.assertEqual(on[on.index("--loop-coda") + 1], "universal")
                self.assertIn("--loop-direct-t1", on)
                for cfg in (compact, {**gguf, "backend": "hip"}, {**gguf, "backend": "metal"}):
                    args = K.extra_args(cfg, cfg["args"], None, announce=False)
                    for flag in F.ENGINE_LOOP_FLAGS:
                        self.assertNotIn(flag, args)


class StrataFlagsComing(unittest.TestCase):
    """A .strata build while the engine takes no --mtp, --vision or --loop: serve never passes them (the engine exits 2 on an unknown flag), with one line each."""

    def test_the_sidecar_key_and_the_vision_flag_are_ignored(self):
        with tempfile.TemporaryDirectory() as d:
            mtp = Path(d) / F.MTP_FILE
            mtp.write_bytes(b"m")
            cfg = dict(CFG, **{F.MTP_CONFIG_KEY: str(mtp), F.MTP_MODE_KEY: "auto"})
            with mock.patch("builtins.print") as pr:
                args = K.extra_args(cfg, cfg["args"], None, announce=True)
        for flag in ("--mtp", "--spec", "--vision"):
            self.assertNotIn(flag, args, flag)
        said = " ".join(str(c) for c in pr.call_args_list)
        self.assertIn(F.STRATA_COMING_NOTE, said)
        with mock.patch.dict(F.STRATA_BUILD_FLAG_READY, STRATA_READY), tempfile.TemporaryDirectory() as d:
            mtp = Path(d) / F.MTP_FILE
            mtp.write_bytes(b"m")
            cfg = dict(CFG, **{F.MTP_CONFIG_KEY: str(mtp), F.MTP_MODE_KEY: "auto"})
            with with_info({"arch": "x", "images": "1", "mtp": "1"}):
                args = K.extra_args(cfg, cfg["args"], EXE, announce=False)
        self.assertEqual(args[args.index("--mtp") + 1], str(mtp))
        self.assertEqual(args[args.index("--spec") + 1], "4")

    def test_the_serve_probe(self):
        self.assertTrue(F.strata_serve_ready())
        self.assertTrue(K.engine_serves(CFG))                                 # the engine has --serve (SHIP, GATE-Q4-SERVE)
        self.assertIsNone(K.serve_blocked(CFG))
        with mock.patch.dict(F.STRATA_BUILD_FLAG_READY, {"serve": False}):
            self.assertEqual(K.serve_blocked(CFG), F.STRATA_SERVE_NOTE)       # a table that says "not yet": one plain sentence, never the engine's exit 2
            gguf = dict(CFG, model_name="qwen4-35b-a3b-ud-q4_k_xl")
            self.assertIsNone(K.serve_blocked(gguf))                          # the GGUF build is unaffected
            self.assertIsNone(K.serve_blocked({"model_name": "something-else"}))


if __name__ == "__main__":
    unittest.main()
