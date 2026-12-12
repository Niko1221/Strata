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

# One engine (owner decision 2026-12-14): the standalone strata-q4-lite is AMD's only; the fixtures that test its start name backend hip.
CFG = {"exe": "component:strata-q4-lite", "arch": "qwen4exp_q4_lite", "model_name": "qwen4-35b-a3b-compact", "drafting": "off",
       "args": ["--native", "C:/m/Qwen4-35B-A3B-Compact.strata", "--ple-gguf", "C:/m/Qwen4-35B-A3B-PLE-Q4.gguf", "--vision", "C:/m/Qwen4-35B-A3B-Vision.strata", "--ctx", "32768"]}
HIP_CFG = dict(CFG, backend="hip")          # the same tier on AMD: the only backend that still runs it on strata-q4-lite


GGUF = {"exe": "component:strata-q4-lite", "arch": "qwen4exp_q4_lite", "model_name": "qwen4-35b-a3b-ud-q4_k_xl", "drafting": "off",
        "args": ["--native", "C:/m/trunk40.gguf", "--native-dense-gguf", "C:/m/trunk40.gguf", "--ple-gguf", "C:/m/shard2.gguf", "--vision", "--spec", "2", "--max-context", "32768"]}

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
        return {**GGUF, **kw}

    @mock.patch.dict(F.STRATA_BUILD_FLAG_READY, STRATA_READY)          # the strata-q4-lite engine takes every optional flag: the older behaviour
    def test_nothing_is_added_without_the_keys_and_the_arguments_are_the_generic_ones(self):
        with with_info({"arch": "qwen4exp_q4_lite", "images": "1"}):
            args = server.engine_args(self.cfg(), EXE, announce=False)
        for flag in ("--mtp", *F.ENGINE_LOOP_FLAGS):
            self.assertNotIn(flag, args)
        self.assertEqual(args[:2], ["--native", "C:/m/trunk40.gguf"])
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
        i = on.index("--loop-adapter")
        self.assertEqual(on[i:i + 6], ["--loop-adapter", str(self.loop), "--loop-passes", "2", "--loop-coda", "universal"])      # the GGUF build: the qwen4exp engine's spelling; never --loop-direct-t1 (no engine takes it)
        self.assertNotIn("--loop-direct-t1", on)
        self.assertNotIn("--loop-adapter", gone)

    @mock.patch.dict(F.LOOP_READY, ALL_READY)          # the engine supports Loop: the behaviour of the switch on
    def test_loop_flags_already_in_the_arguments_are_not_doubled(self):
        cfg = self.cfg(args=[*GGUF["args"], "--loop-adapter", str(self.loop), "--loop-passes", "2", "--loop-coda", "universal", "--loop-direct-t1"], **{F.LOOP_CONFIG_KEY: str(self.loop)})
        with with_info({"arch": "x", "images": "1"}):
            args = server.engine_args(cfg, EXE, announce=False)
        for flag in F.ENGINE_LOOP_FLAGS[:3]:
            self.assertEqual(args.count(flag), 1, flag)
        self.assertNotIn("--loop-direct-t1", args)                                      # an older setup wrote it into the arguments: no engine takes it, so it is taken out
        self.assertEqual(args[args.index("--loop-coda") + 1], "universal")              # a flag the person wrote is kept, not replaced and not doubled

    @mock.patch.dict(F.LOOP_READY, ALL_READY)
    def test_gguf_loop_on_starts_without_the_draft_layer_and_says_so_once(self):
        both = self.cfg(args=[*GGUF["args"], "--mtp", str(self.mtp), "--spec", "3", "--spec-min-p", "0.5"], **{F.MTP_CONFIG_KEY: str(self.mtp), F.LOOP_CONFIG_KEY: str(self.loop)})
        with with_info({"arch": "x", "images": "1"}), mock.patch("builtins.print") as pr:
            args = server.engine_args(both, EXE, announce=True)
        self.assertNotIn("--mtp", args)
        self.assertNotIn("--spec-min-p", args)
        self.assertEqual(args[args.index("--spec") + 1], "2")                           # the plain lookahead a native pack needs
        self.assertEqual(args.count("--spec"), 1)
        self.assertEqual(args.count("--loop-adapter"), 1)
        self.assertEqual(sum(F.LOOP_MTP_NOTE in str(c) for c in pr.call_args_list), 1)
        with with_info({"arch": "x", "images": "1"}):                                   # Loop off (no key): the draft layer stays
            off = server.engine_args(self.cfg(**{F.MTP_CONFIG_KEY: str(self.mtp)}), EXE, announce=False)
        self.assertIn("--mtp", off)
        with mock.patch.dict(F.LOOP_READY, {("gguf", "hip"): False}), with_info({"arch": "x", "images": "1"}):      # coming (hip): Loop is stripped and MTP is not touched
            hip = server.engine_args({**both, "backend": "hip"}, EXE, announce=False)
        self.assertNotIn("--loop-adapter", hip)

    @mock.patch.dict(F.LOOP_READY, ALL_READY)
    def test_no_engine_argv_ever_has_loop_direct_t1_through_the_real_engine_args_path(self):
        stale = ["--loop-adapter", str(self.loop), "--loop-passes", "2", "--loop-coda", "universal", "--loop-direct-t1"]          # what an older setup wrote into the arguments
        strata_args = ["--model", "C:/m/Qwen4-35B-A3B-Compact.strata", "--ple-gguf", "C:/m/P.gguf", "--max-ctx", "32768"]
        cases = {"gguf cuda": {**GGUF, "backend": "cuda"}, "gguf metal": {**GGUF, "backend": "metal"},
                 "strata metal": {**GGUF, "model_name": "qwen4-35b-a3b-compact", "backend": "metal"},
                 "strata cuda": {**CFG, "args": strata_args, "backend": "cuda"}, "strata hip": {**CFG, "args": strata_args, "backend": "hip"}}
        for name, base in cases.items():
            for with_stale in (False, True):
                cfg = {**base, F.LOOP_CONFIG_KEY: str(self.loop), F.MTP_CONFIG_KEY: str(self.mtp), "args": [*base["args"], *(stale if with_stale else [])]}
                with with_info({"arch": "x", "images": "1"}):
                    args = server.engine_args(cfg, EXE, announce=False)
                self.assertNotIn("--loop-direct-t1", args, (name, with_stale))
                self.assertEqual(args.count("--loop-adapter"), 1, (name, with_stale))
                self.assertTrue(K.loop_direct_default(cfg), name)                      # the server sends loop_passes=1 itself
            self.assertEqual(("--mtp" in args), name == "strata metal", name)        # Loop on: no draft layer on the GGUF build and the standalone host; a Mac tier keeps it

    @mock.patch.dict(F.LOOP_READY, ALL_READY)
    def test_the_server_bypasses_the_loop_for_thinking_off_on_the_gguf_build(self):
        on = self.cfg(**{F.LOOP_CONFIG_KEY: str(self.loop)})
        for backend in ("cuda", "metal"):
            self.assertTrue(K.loop_direct_default({**on, "backend": backend}), backend)     # the server's loop_direct_t1 (loop_passes=1 per request); the flag itself never reaches the engine
        self.assertFalse(K.loop_direct_default(self.cfg()))                              # no Loop key
        with mock.patch.dict(F.LOOP_READY, {("gguf", "hip"): False}):
            self.assertFalse(K.loop_direct_default({**on, "backend": "hip"}))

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
            self.assertIn("--vision", server.engine_args(dict(GGUF), EXE, announce=False))
        for info in ({"arch": "x", "images": "0"}, {"arch": "x"}):
            with with_info(info), mock.patch("builtins.print") as pr:
                args = server.engine_args(dict(GGUF), EXE, announce=True)
            self.assertNotIn("--vision", args)
            self.assertEqual(args[args.index("--ple-gguf") + 1], "C:/m/shard2.gguf")        # the rest stays
            self.assertTrue(any("does not read images yet" in str(c) for c in pr.call_args_list))

    def test_an_engine_that_cannot_be_asked_keeps_the_reader(self):
        # the Metal `strata` has no --info (m1002 run): the probe gives None, which is "unknown", not "no pictures"
        with with_info(None):
            self.assertIn("--vision", server.engine_args(dict(GGUF), EXE, announce=False))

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

    def test_thinking_off_beats_a_leftover_effort(self):
        # the 0.2.28 check "run D": effort "high" (the install's) + thinking "off" (the person's edit) thought on every request that named nothing.
        # The person's edit is told from the install's own pair by `ui_thinking_written` (what setup wrote): it was "on" and the switch is off now.
        W = F.THINKING_WRITTEN_KEY
        self.assertEqual(K.effort_default({F.EFFORT_CONFIG_KEY: "high", "thinking": "off", W: "on"}), "none")
        self.assertEqual(K.effort_default({F.EFFORT_CONFIG_KEY: "xhigh", "thinking": "off", W: "on"}), "none")
        self.assertEqual(K.effort_default({F.EFFORT_CONFIG_KEY: "low", "thinking": False, W: "on"}), "none")      # a JSON false is off too
        self.assertEqual(K.effort_default({F.EFFORT_CONFIG_KEY: "high", "thinking": "false", W: "on"}), "none")
        self.assertEqual(K.effort_default({"thinking": "off"}), "none")                    # no effort beside it: the switch alone says off
        # ... but only Off is stronger: `thinking: on` (the install's word beside any level) never overrides an effort
        self.assertEqual(K.effort_default({F.EFFORT_CONFIG_KEY: "off", "thinking": "on"}), "none")
        self.assertEqual(K.effort_default({F.EFFORT_CONFIG_KEY: "xhigh", "thinking": "on"}), "xhigh")
        self.assertEqual(K.effort_default({F.EFFORT_CONFIG_KEY: "high", "thinking": True}), "high")
        self.assertIsNone(K.effort_default({F.EFFORT_CONFIG_KEY: "high", "thinking": "off", "reasoning_effort": "low"}))      # reasoning_effort still wins over both

    def test_an_app_that_saves_effort_alone_cannot_leave_thinking_stuck_off(self):
        # 0.2.28's app host saves `effort` only.  A config whose `thinking: "off"` is the one setup wrote (or an older install's, with no `ui_thinking_written`) must follow the effort chosen later.
        W = F.THINKING_WRITTEN_KEY
        off_install = F.effort_keys("off")                                                    # `strata install --effort off`, or an install of 0.2.26 / 0.2.27 (the default was Off then)
        self.assertEqual(off_install, {"effort": "off", "thinking": "off", W: "off"})
        self.assertEqual(K.effort_default(off_install), "none")
        for picked in ("low", "high", "xhigh"):
            self.assertEqual(K.effort_default({**off_install, "effort": picked}), picked, picked)    # the app's menu saves the new level only
        legacy = {"effort": "off", "thinking": "off"}                                         # no ui_thinking_written: an install older than the marker
        for picked in ("low", "high", "xhigh"):
            self.assertEqual(K.effort_default({**legacy, "effort": picked}), picked, picked)
        on_install = F.effort_keys("high")                                                    # an app-only user: Off, then High again
        self.assertEqual(K.effort_default({**on_install, "effort": "off"}), "none")
        self.assertEqual(K.effort_default({**on_install, "effort": "high"}), "high")
        self.assertEqual(K.effort_default({**on_install, "thinking": "off"}), "none")          # ... and the person's own `thinking: off` after setup still wins

    def test_the_source_of_the_level_is_named(self):
        W = F.THINKING_WRITTEN_KEY
        self.assertEqual(K.effort_source({F.EFFORT_CONFIG_KEY: "high", "thinking": "off", W: "on"}), 'thinking "off" in the config, which wins over effort "high"')
        self.assertEqual(K.effort_source({F.EFFORT_CONFIG_KEY: "high", "thinking": "off", W: "off"}), 'effort "high" in the config')
        self.assertEqual(K.effort_source({F.EFFORT_CONFIG_KEY: "off", "thinking": "off"}), 'effort "off" in the config')
        self.assertEqual(K.effort_source({F.EFFORT_CONFIG_KEY: "xhigh", "thinking": "on"}), 'effort "xhigh" in the config')
        self.assertEqual(K.effort_source({"thinking": "off"}), 'thinking "off" in the config')
        self.assertEqual(K.effort_source({"thinking": "on"}), 'thinking "on" in the config')
        self.assertEqual(K.effort_source({"reasoning_effort": "none", F.EFFORT_CONFIG_KEY: "high"}), "reasoning_effort in the config")
        self.assertIsNone(K.effort_source({}))

    def test_the_start_line_names_the_level_and_where_it_came_from(self):
        from serve.server import thinking_level_line
        cfg = {F.EFFORT_CONFIG_KEY: "high", "thinking": "off", F.THINKING_WRITTEN_KEY: "on"}
        line = thinking_level_line(K.effort_default(cfg), False, K.effort_source(cfg))
        self.assertIn("thinking level: none", line)
        self.assertIn('thinking "off" in the config, which wins over effort "high"', line)
        self.assertIn("reasoning_effort in the config", thinking_level_line("none", False))        # no source given: the old wording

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
            cfg = dict(HIP_CFG, **{F.LOOP_CONFIG_KEY: str(loop)})
            cfg["args"] = [*cfg["args"], "--loop-adapter", str(loop), "--loop-passes", "2", "--loop-coda", "universal", "--loop-direct-t1"]
            with mock.patch.dict(F.LOOP_READY, {("strata", "hip"): False}):              # (the .strata builds' Loop is ready on CUDA since INT #48: "coming" is patched back for this case)
                args = K.extra_args(cfg, cfg["args"], None, announce=False)
        for flag in F.ENGINE_LOOP_FLAGS:
            self.assertNotIn(flag, args)
        with mock.patch("builtins.print") as pr, mock.patch.dict(F.LOOP_READY, {("strata", "hip"): False}):
            K.extra_args(cfg, cfg["args"], None, announce=True)
        self.assertEqual(sum(F.loop_coming_note("Compact", "hip") in str(c) for c in pr.call_args_list), 1)

    def test_only_the_patched_combination_gets_the_flags(self):
        with tempfile.TemporaryDirectory() as d:
            loop = Path(d) / F.LOOP_FILE
            loop.write_bytes(b"x")
            gguf = dict(CFG, **{F.LOOP_CONFIG_KEY: str(loop), "model_name": "qwen4-35b-a3b-ud-q4_k_xl"})
            compact = dict(CFG, **{F.LOOP_CONFIG_KEY: str(loop), "backend": "hip"})          # a tier on AMD: the standalone host (a tier on NVIDIA is on the main route and follows the gguf row)
            with mock.patch.dict(F.LOOP_READY, {("gguf", "cuda"): True, ("strata", "hip"): False}):
                on = K.extra_args(gguf, gguf["args"], None, announce=False)
                self.assertEqual(on[on.index("--loop-coda") + 1], "universal")
                self.assertNotIn("--loop-direct-t1", on)
                for cfg in (compact, {**gguf, "backend": "hip"}, {**gguf, "backend": "sycl"}):          # (gguf, metal) is ready since the Loop merge
                    args = K.extra_args(cfg, cfg["args"], None, announce=False)
                    for flag in F.ENGINE_LOOP_FLAGS:
                        self.assertNotIn(flag, args)


class StrataFlagsComing(unittest.TestCase):
    """A .strata build while the engine takes no --mtp, --vision or --loop: serve never passes them (the engine exits 2 on an unknown flag), with one line each."""

    def test_the_sidecar_key_and_the_vision_flag_are_ignored(self):
        with tempfile.TemporaryDirectory() as d, mock.patch.dict(F.STRATA_BUILD_FLAG_READY, {"mtp": False, "vision": False}):      # (an engine package from before the draft layer and the picture reader: the older behaviour)
            mtp = Path(d) / F.MTP_FILE
            mtp.write_bytes(b"m")
            cfg = dict(HIP_CFG, **{F.MTP_CONFIG_KEY: str(mtp), F.MTP_MODE_KEY: "auto"})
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
        self.assertEqual(args[args.index("--spec") + 1], "2")             # a .strata build: K = 2

    def test_the_serve_probe(self):
        self.assertTrue(F.strata_serve_ready())
        self.assertTrue(K.engine_serves(HIP_CFG))                                 # the engine has --serve (SHIP, GATE-Q4-SERVE)
        self.assertIsNone(K.serve_blocked(HIP_CFG))
        with mock.patch.dict(F.STRATA_BUILD_FLAG_READY, {"serve": False}):
            self.assertEqual(K.serve_blocked(HIP_CFG), F.STRATA_SERVE_NOTE)       # a table that says "not yet": one plain sentence, never the engine's exit 2
            gguf = dict(CFG, model_name="qwen4-35b-a3b-ud-q4_k_xl")
            self.assertIsNone(K.serve_blocked(gguf))                          # the GGUF build is unaffected
            self.assertIsNone(K.serve_blocked({"model_name": "something-else"}))


class EffortStaysAtTheTop(unittest.TestCase):
    """The app writes "effort_position": "end" for every Load; Qwen4's template writes the level as its FIRST system turn and the prompt must be exactly the template's, so serve never moves it."""

    def test_a_qwen4_config_never_gets_the_tail_role_token(self):
        for cfg in ({"arch": "qwen4exp_q4_lite", "exe": "component:strata-q4-lite", "effort_position": "end"},
                    {"exe": "component:strata-q4-lite/strata-q4-lite", "effort_position": "end"}):
            self.assertIsNone(server.effort_end_args(cfg, "C:/x/strata", None))
        # another model keeps its own behaviour: the Hy4 line (it returns None too) is not the point, an unknown value still raises
        with self.assertRaises(ValueError):
            server.effort_end_args({"arch": "qwen4exp_q4_lite", "effort_position": "sideways"}, "C:/x/strata", None)


class StrataServe(unittest.TestCase):
    """The standalone strata-q4-lite (the .strata builds): only the flags it takes, its own GEN keys, no logprobs; the GGUF build and every other family are untouched."""

    CFG = {"exe": "component:strata-q4-lite/strata-q4-lite", "arch": "qwen4exp_q4_lite", "model_name": "qwen4-35b-a3b-compact", "backend": "hip",
           "args": ["--model", "C:/m/Qwen4-35B-A3B-Compact.strata", "--ple-gguf", "C:/m/Qwen4-35B-A3B-PLE-Q4.gguf", "--max-ctx", "32768"]}

    def setUp(self):
        patcher = mock.patch.object(F, "wddm_card", return_value=False)      # the argument lists below are the engine's default start: whatever card this computer has (WddmReserve has its own tests)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_the_program_and_the_build(self):
        self.assertTrue(K.is_strata_q4_exe("C:/engine/shapes/q4_lite/strata-q4-lite.exe"))
        self.assertTrue(K.is_strata_q4_exe("/opt/strata-q4-lite"))
        self.assertFalse(K.is_strata_q4_exe("C:/engine/shapes/q4_lite/strata.exe"))
        self.assertTrue(K.is_strata_build(self.CFG))
        self.assertTrue(K.is_strata_build({**self.CFG, "model_name": "something", "args": ["--native", "C:/m/Qwen4-35B-A3B-Ultra.strata"]}))
        self.assertFalse(K.is_strata_build({**self.CFG, "model_name": "qwen4-35b-a3b-ud-q4_k_xl"}))
        self.assertFalse(K.is_strata_build({"arch": "ling32", "model_name": "ling-3.2-air-sq-96"}))

    def test_only_the_flags_the_engine_takes_go_to_it(self):
        cfg = {**self.CFG, F.LOOP_CONFIG_KEY: "C:/m/L", "args": [*self.CFG["args"], "--mtp", "C:/m/M.strata", "--vision", "C:/m/V.strata", "--loop-adapter", "C:/m/L", "--loop-passes", "2", "--loop-coda", "compact", "--loop-direct-t1", "--spec", "3", "--pool-workers", "4", "--device", "1", "--foo", "x"]}
        with mock.patch("builtins.print") as pr:
            args = server.engine_args(cfg, "C:/e/strata-q4-lite.exe", announce=True)
        self.assertEqual(args, ["--model", "C:/m/Qwen4-35B-A3B-Compact.strata", "--ple-gguf", "C:/m/Qwen4-35B-A3B-PLE-Q4.gguf", "--max-ctx", "32768", "--mtp", "C:/m/M.strata", "--loop-adapter", "C:/m/L", "--loop-passes", "2",
                                "--loop-coda", "compact", "--spec", "3", "--device", "1"])           # the draft layer (Q4-CORE #53) and the Loop (INT #48) go through; --loop-direct-t1 is the server's own option and stays out
        said = " ".join(str(c) for c in pr.call_args_list)
        self.assertIn("--foo", said)                                   # an unknown flag is said once
        self.assertIn("--pool-workers", said)
        self.assertNotIn("--vision", said)                             # a flag the engine accepts and ignores is left out quietly
        for flag in ("--vision", "--loop-direct-t1", "--native", "--ctx"):
            self.assertNotIn(flag, args)
        with mock.patch.dict(F.LOOP_READY, {("strata", "hip"): False}):
            off = K.strata_engine_args(cfg, None, announce=False)                      # Loop "coming" for this build and card: no Loop flag reaches the engine
        for flag in F.ALL_LOOP_FLAGS:
            self.assertNotIn(flag, off)

    def test_the_expert_helper_flags_survive_the_gate(self):
        # 2026-12-12 (review follow-on): the q4 lane renders --expert-helper-device / --expert-helper-budget-mib into the serve config and the engine takes both (q4_main.cpp:191-192, its own validation :443-468).
        # Before the whitelist line they rode NO table and the gate dropped them ("the engine does not take ..."): the helper arm was silently off at activation.  The tower flag keeps its own vision gate next to them.
        cfg = {**self.CFG, "args": [*self.CFG["args"], "--device", "0", "--expert-helper-device", "1", "--expert-helper-budget-mib", "4096", "--vision-tower-device", "1"]}
        with mock.patch("builtins.print") as pr:
            args = K.strata_engine_args(cfg, None, announce=True)
        said = " ".join(str(c) for c in pr.call_args_list)
        self.assertNotIn("expert-helper", said)                                          # no "the engine does not take" line for them anymore
        self.assertEqual(args[args.index("--expert-helper-device") + 1], "1")
        self.assertEqual(args[args.index("--expert-helper-budget-mib") + 1], "4096")
        self.assertNotIn("--vision-tower-device", args)                                  # unchanged: the tower flag means nothing without a picture reader (quiet drop, it is in IGNORED)

    def test_the_expert_helper_flags_are_in_the_serve_table_alone(self):
        # the table discipline the admission follows: FLAGS only (unconditional value-carrying engine start flags, like --vram-budget) — no GATED entry (no serve-side condition gates them), no IGNORED entry (the engine acts on them), not vision family
        for flag in ("--expert-helper-device", "--expert-helper-budget-mib"):
            self.assertIn(flag, F.STRATA_SERVE_FLAGS)
            self.assertEqual(F.STRATA_SERVE_FLAGS[flag], 1)                              # each takes one value (an integer)
            self.assertNotIn(flag, F.STRATA_SERVE_GATED)
            self.assertNotIn(flag, F.STRATA_SERVE_IGNORED)
            self.assertNotIn(flag, F.STRATA_VISION_FLAGS)

    def test_the_sidecar_key_becomes_mtp_and_spec_two(self):
        with tempfile.TemporaryDirectory() as d:
            mtp = Path(d) / F.MTP_FILE
            mtp.write_bytes(b"m")
            cfg = {**self.CFG, F.MTP_CONFIG_KEY: str(mtp), F.MTP_MODE_KEY: "auto"}
            args = K.strata_engine_args(cfg, None, announce=False)
            self.assertEqual(args[args.index("--mtp") + 1], str(mtp))
            self.assertEqual(args[args.index("--spec") + 1], "2")
            self.assertEqual(args.count("--mtp"), 1)
            self.assertNotIn("--embed-host", args)                                         # no workaround: Q4-CORE #56 makes the draft layer work with the default host embedding
            off = K.strata_engine_args({**cfg, F.MTP_MODE_KEY: "off"}, None, announce=False)
            self.assertNotIn("--mtp", off)
            none = K.strata_engine_args({k: v for k, v in cfg.items() if k != F.MTP_CONFIG_KEY}, None, announce=False)
            self.assertNotIn("--mtp", none)
            with mock.patch.dict(F.STRATA_BUILD_FLAG_READY, {"mtp": False}):
                old = K.strata_engine_args(cfg, None, announce=False)                      # an engine package without it: never passed (exit 2)
            self.assertNotIn("--mtp", old)
            self.assertNotIn("--spec", old)
            gone = K.strata_engine_args({**cfg, F.MTP_CONFIG_KEY: str(Path(d) / "nowhere.strata")}, None, announce=False)
            self.assertNotIn("--mtp", gone)                                                # a missing file: the model starts without it

    def test_the_loop_key_becomes_the_two_flags_once_and_the_server_sends_loop_passes_one_for_thinking_off(self):
        with tempfile.TemporaryDirectory() as d:
            loop = Path(d) / F.LOOP_FILE
            loop.write_bytes(b"x")
            cfg = {**self.CFG, F.LOOP_CONFIG_KEY: str(loop)}
            args = K.strata_engine_args(cfg, None, announce=False)
            self.assertEqual(args[-4:], ["--loop-adapter", str(loop), "--loop-passes", "2"])      # no coda (the engine picks compact for the Compact tier), no --loop-direct-t1
            self.assertEqual(args.count("--loop-adapter"), 1)
            cfg2 = {**self.CFG, "args": [*self.CFG["args"], "--loop-adapter", str(loop), "--loop-passes", "2"], F.LOOP_CONFIG_KEY: str(loop)}
            self.assertEqual(K.strata_engine_args(cfg2, None, announce=False).count("--loop-adapter"), 1)      # flags already in the arguments: not doubled
            self.assertTrue(K.loop_direct_default(cfg))
            self.assertFalse(K.loop_direct_default(self.CFG))                           # no Loop key: nothing to bypass
            self.assertTrue(K.loop_direct_default({**cfg, "exe": "component:strata-q4-lite", "model_name": "qwen4-35b-a3b-ud-q4_k_xl", "backend": "cuda"}))      # the GGUF build too: the server bypasses the Loop for thinking off (no engine flag)
            with mock.patch.dict(F.LOOP_READY, {("strata", "hip"): False}):
                self.assertFalse(K.loop_direct_default(cfg))

    def test_the_users_own_options_are_kept_when_the_engine_takes_them(self):
        cfg = {**self.CFG, "user_args": ["--chunk", "512"]}
        args = K.strata_engine_args(cfg, None, announce=False)
        self.assertEqual(args[args.index("--chunk") + 1], "512")

    def test_the_gguf_build_keeps_the_strata_engine_path(self):
        gguf = {"exe": "component:strata-q4-lite", "arch": "qwen4exp_q4_lite", "model_name": "qwen4-35b-a3b-ud-q4_k_xl",
                "args": ["--native", "C:/m/trunk40.gguf", "--native-dense-gguf", "C:/m/trunk40.gguf", "--ple-gguf", "C:/m/s2.gguf", "--spec", "2", "--max-context", "32768"]}
        with with_info({"arch": "x", "images": "1"}):
            args = server.engine_args(gguf, EXE, announce=False)
        self.assertIn("--native-dense-gguf", args)                      # the generic start, as before
        self.assertIn("--max-context", args)

    def test_the_gen_keys(self):
        keys = server.StrataEngine.sampling_keys({"temperature": 0.7, "top_p": 0.8, "top_k": 20, "min_p": 0.1, "presence_penalty": 1.5, "seed": 3}, q4s=True)
        self.assertEqual(keys, " temperature=0.7 top_p=0.8 top_k=20 min_p=0.1 penalty_present=1.5 penalty_last_n=64 seed=3")
        self.assertEqual(server.StrataEngine.sampling_keys({"top_k": 500}, q4s=True), " top_k=64")
        self.assertEqual(server.StrataEngine.sampling_keys({"temperature": 0, "top_p": 1.0, "repetition_penalty": 1.0, "presence_penalty": 0.0}, q4s=True), "")
        keys = server.StrataEngine.sampling_keys({"repetition_penalty": 1.1, "frequency_penalty": 0.2, "penalty_last_n": 128}, q4s=True)
        self.assertEqual(keys, " penalty_repeat=1.1 penalty_freq=0.2 penalty_last_n=128")
        noisy = {"temperature": 1.0, "logprobs": 3, "logit_bias": {"1": 2}, "strata_checkpoint": False, "strata_prefix": {"tokens": 4},
                 "experimental_speed_projection": True, "strata_img_keys": ["ab"]}
        keys = server.StrataEngine.sampling_keys(noisy, q4s=True)
        for banned in ("hold", "logprobs", "image", "loop", "pin=", "ckpt", "img_keys", "cvec", "bias"):
            self.assertNotIn(banned, keys, banned)
        self.assertEqual(keys, " temperature=1.0")
        self.assertEqual(server.StrataEngine.sampling_keys({"loop_passes": 1}, q4s=True), " loop_passes=1")             # the Loop's keys (INT #48; _run sends them only to an engine whose INFO says loop_passes)
        self.assertEqual(server.StrataEngine.sampling_keys({"loop_passes": 2, "loop_cd_omega": 0.5, "loop_cd_thinking": True}, q4s=True), " loop_passes=2 loop_cd_omega=0.5 loop_cd_thinking=1")
        old = server.StrataEngine.sampling_keys({"temperature": 0.7, "min_p": 0.1, "presence_penalty": 1.5})                  # the generic branch is unchanged
        self.assertIn("min_p=0.1", old)
        self.assertEqual(server.StrataEngine.sampling_keys({"temperature": 0.7, "top_p": 0.5, "min_p": 0.1}, ling32=True), " temperature=0.7 top_p=0.5")

    def test_logprobs_and_logit_bias_are_refused_for_this_engine_only(self):
        eng = mock.Mock(q4s_engine=True, ling32_engine=False, hy4_engine=False, inkling_engine=False, split_engine=False)
        with self.assertRaises(ValueError):
            K.refuse(eng, {"logprobs": True, "top_logprobs": 2})
        with self.assertRaises(ValueError):
            K.refuse(eng, {"logit_bias": {"5": 1}})
        K.refuse(eng, {"min_p": 0.1, "presence_penalty": 1.5})                     # these pass
        other = mock.Mock(q4s_engine=False)
        K.refuse(other, {"logprobs": True, "top_logprobs": 2})                       # not this engine: the others' own rules apply


class WddmReserve(unittest.TestCase):
    """ELASTIC's RTX 5070 run: the engine's default reserve of 640 MB lets the display driver page when another app takes about 1.4 GB (prompt reading 3.5 s -> 29-44 s).  On a Windows display card
    (WDDM) the .strata builds start with `--vram-reserve 1536` (MB, the engine's existing flag); Linux, a Mac and a TCC / headless card keep the engine's default."""

    CFG = {"exe": "component:strata-q4-lite", "arch": "qwen4exp_q4_lite", "model_name": "qwen4-35b-a3b-compact", "backend": "cuda",
           "args": ["--model", "C:/m/Qwen4-35B-A3B-Compact.strata", "--ple-gguf", "C:/m/Qwen4-35B-A3B-PLE-Q4.gguf", "--max-ctx", "32768"]}

    def start(self, cfg=None, *, windows, models):
        real = F.wddm_card                                                    # the real rule, with this computer's OS and cards stood in
        with mock.patch.object(F, "wddm_card", side_effect=lambda device=None, **kw: real(device, windows=windows, models=models)):
            return K.strata_engine_args(cfg or self.CFG, None, announce=False)

    def test_windows_display_card_gets_1536(self):
        args = self.start(windows=True, models=["WDDM"])
        self.assertEqual(args[-2:], ["--vram-reserve", "1536"])
        self.assertEqual(args.count("--vram-reserve"), 1)

    def test_linux_gets_the_engines_default(self):
        args = self.start(windows=False, models=["N/A"])
        self.assertNotIn("--vram-reserve", args)
        self.assertNotIn("--vram-reserve", self.start(windows=False, models=["WDDM"]))      # (a WDDM answer cannot come from Linux, and would still not be used)

    def test_a_tcc_or_headless_card_keeps_the_default(self):
        for kind in ("TCC", "MCDM", "[N/A]", ""):
            self.assertNotIn("--vram-reserve", self.start(windows=True, models=[kind]), kind)
        self.assertNotIn("--vram-reserve", self.start(windows=True, models=[]))             # nvidia-smi cannot say: the default

    def test_a_mac_and_amd_keep_the_default(self):
        self.assertEqual(F.vram_reserve_args("metal", None, windows=True, models=["WDDM"]), [])
        self.assertEqual(F.vram_reserve_args("hip", None, windows=True, models=["WDDM"]), [])
        self.assertEqual(F.vram_reserve_args("cuda", None, windows=True, models=["WDDM"]), ["--vram-reserve", "1536"])
        self.assertEqual(F.vram_reserve_args("cuda", None, windows=False, models=["WDDM"]), [])

    def test_the_card_the_start_uses_decides(self):
        self.assertEqual(F.vram_reserve_args("cuda", 1, windows=True, models=["TCC", "WDDM"]), ["--vram-reserve", "1536"])
        self.assertEqual(F.vram_reserve_args("cuda", 0, windows=True, models=["TCC", "WDDM"]), [])
        cfg = {**self.CFG, "args": [*self.CFG["args"], "--device", "0"]}
        self.assertNotIn("--vram-reserve", self.start(cfg, windows=True, models=["TCC", "WDDM"]))

    def test_the_persons_own_reserve_stays(self):
        cfg = {**self.CFG, "args": [*self.CFG["args"], "--vram-reserve", "2048"]}
        args = self.start(cfg, windows=True, models=["WDDM"])
        self.assertEqual(args.count("--vram-reserve"), 1)
        self.assertEqual(args[args.index("--vram-reserve") + 1], "2048")

    def test_the_engine_takes_the_flag(self):
        self.assertIn("--vram-reserve", F.STRATA_SERVE_FLAGS)                                 # (the existing flag, MB; not the -mib alias)
        self.assertNotIn("--vram-reserve-mib", F.STRATA_SERVE_FLAGS)


class AutoIsThePlanAtTheStart(unittest.TestCase):
    """Control 0.1.82 (QA, boxia RX 6700 XT 12 GB, 2026-12-15): a 0.2.31-era Compact config on AMD (`"drafting": "off"`, the sidecar key, mode word auto, no --mtp in "args") started strata-q4-lite WITH
    `--mtp <MTP.strata> --spec 2` from `strata serve` and from `strata launch --mtp auto`, while `strata drafting plan --mode auto` said off (QWEN4_PLAIN_HIP).  Auto at the start is now the plan's rule."""
    CFG = {"exe": "component:strata-q4-lite/strata-q4-lite", "arch": "qwen4exp_q4_lite", "model_name": "qwen4-35b-a3b-compact", "backend": "hip", "drafting": "off",
           "args": ["--model", "C:/m/Qwen4-35B-A3B-Compact.strata", "--ple-gguf", "C:/m/Qwen4-35B-A3B-PLE-Q4.gguf", "--max-ctx", "32768"]}

    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.mtp = Path(d.name) / F.MTP_FILE
        self.mtp.write_bytes(b"m")
        self.cfg = {**self.CFG, F.MTP_CONFIG_KEY: str(self.mtp), F.MTP_MODE_KEY: "auto"}
        for p in (mock.patch.object(F, "wddm_card", return_value=False), mock.patch.dict(F.STRATA_BUILD_FLAG_READY, STRATA_READY)):
            p.start()
            self.addCleanup(p.stop)

    def start(self, cfg, card_mib, announce=False):
        with mock.patch.object(K, "_card_mib", return_value=card_mib), mock.patch("builtins.print") as pr:
            args = K.strata_engine_args(cfg, None, announce=announce)
        return args, " ".join(str(c) for c in pr.call_args_list)

    def test_amd_a_compact_that_spills_starts_plain_with_the_plans_line(self):
        from strata_control import drafting
        self.assertTrue(drafting.qwen4_auto_plain("hip", "qwen4-35b-a3b-compact", 12 * 1024))         # the plan's answer for the 6700 XT
        args, said = self.start(self.cfg, 12 * 1024, announce=True)
        for flag in ("--mtp", "--spec", "--spec-min-p"):
            self.assertNotIn(flag, args, flag)
        self.assertIn(drafting.QWEN4_PLAIN_HIP, said)
        self.assertIn(str(self.mtp), self.cfg[F.MTP_CONFIG_KEY])                                       # the caller's config is not changed (the next start on a bigger card decides again)

    def test_a_card_that_holds_the_build_and_a_card_not_read_keep_the_draft_layer(self):
        for mib in (24 * 1024, None):
            args, _ = self.start(self.cfg, mib)
            self.assertEqual(args[args.index("--mtp") + 1], str(self.mtp), mib)
            self.assertEqual(args[args.index("--spec") + 1], "2", mib)

    def test_a_drafter_by_name_still_starts_on_the_small_card_and_off_stays_off(self):
        for named in ({F.MTP_MODE_KEY: "on"}, {"mtp": True, F.MTP_MODE_KEY: "on"}, {"drafting": "mtp"}):     # the app's On (qwen4MtpPatch), `strata launch --mtp on` / --drafting mtp
            args, _ = self.start({**self.cfg, **named}, 12 * 1024)
            self.assertIn("--mtp", args, named)
        for off in ({"mtp": False}, {F.MTP_MODE_KEY: "off"}):
            args, _ = self.start({**self.cfg, **off}, 24 * 1024)
            self.assertNotIn("--mtp", args, off)

    def test_strata_serve_and_strata_launch_mtp_auto_take_the_same_road(self):
        from strata_cli.launch import runner as R
        from strata_cli.launch import settings as S
        from strata_control import tune_knobs
        with mock.patch.object(K, "_card_mib", return_value=12 * 1024), mock.patch("builtins.print"):
            served = server.engine_args(self.cfg, None, announce=False)                               # `strata serve --config <cfg>`
            launched_cfg = R.derive_config(self.cfg, S.LaunchSettings(family="qwen4-35b-a3b", port=8123, mtp="auto"), bool_flags=tune_knobs.BOOL_FLAGS, log="x.log")
            self.assertEqual(launched_cfg[F.MTP_MODE_KEY], "auto")                                    # launch keeps the word: the start decides
            launched = server.engine_args(launched_cfg, None, announce=False)                         # `strata launch ... --mtp auto`
            on_cfg = R.derive_config(self.cfg, S.LaunchSettings(family="qwen4-35b-a3b", port=8123, mtp="on"), bool_flags=tune_knobs.BOOL_FLAGS, log="x.log")
            on = server.engine_args(on_cfg, None, announce=False)
        self.assertNotIn("--mtp", served)
        self.assertNotIn("--mtp", launched)
        self.assertIn("--mtp", on)                                                                     # `--mtp on` by name: the drafter

    def test_drafting_off_alone_is_not_the_draft_layers_off(self):
        # setup writes "drafting": "off" into every Qwen4 config, the app writes it when DFlash2 is left, and the app shows such a config as Auto (qwen4.mjs qwen4MtpChoice): the mode word decides
        self.assertTrue(K.mtp_auto_asked(self.cfg))
        args, _ = self.start(self.cfg, 24 * 1024)
        self.assertIn("--mtp", args)

    def test_nvidia_ultra_that_spills_is_plain_and_other_backends_are_untouched(self):
        from strata_control import drafting
        ultra = {**self.cfg, "backend": "cuda", "model_name": "qwen4-35b-a3b-ultra"}
        with mock.patch.object(K, "_card_mib", return_value=12 * 1024), mock.patch("builtins.print"):
            plain = K.auto_plain_cfg(ultra)
            self.assertIs(plain["mtp"], False)
            self.assertEqual(plain[F.MTP_MODE_KEY], "off")
            compact = {**ultra, "model_name": "qwen4-35b-a3b-compact"}
            self.assertIs(K.auto_plain_cfg(compact), compact)                                      # CUDA: only Ultra has the rule (qwen4_fit.MTP_AUTO_OFF_BUILDS)
            for be in ("metal", "sycl"):
                other = {**ultra, "backend": be}
                self.assertIs(K.auto_plain_cfg(other), other)                                      # a Mac: unified; Intel Arc: sycl_drafter_cfg (its own rule)
        self.assertTrue(drafting.qwen4_auto_plain("cuda", "qwen4-35b-a3b-ultra", 12 * 1024))
        self.assertFalse(drafting.qwen4_auto_plain("cuda", "qwen4-35b-a3b-compact", 12 * 1024))


_PATCHES = []


def setUpModule():
    # the fixtures name files that are not on this disk (C:/m/...): the optional parts and the prepared files count as whole here; test_qwen4_missing_files.py covers the missing case
    # the card of this computer is not read (Auto at the start, auto_plain_cfg): a card not read keeps what the config says; AutoIsThePlanAtTheStart names its card
    for p in (mock.patch.object(F, "mtp_files_missing", return_value=None), mock.patch.object(K, "mmproj_gone", return_value=False), mock.patch.object(F, "required_files_missing", return_value=[]),
              mock.patch.object(K, "_card_mib", return_value=None)):
        p.start()
        _PATCHES.append(p)


def tearDownModule():
    for p in _PATCHES:
        p.stop()


if __name__ == "__main__":
    unittest.main()
