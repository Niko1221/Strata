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
HIP_CFG = dict(CFG, backend="hip", exe="component:strata-q4-lite/strata-q4-lite")          # the same tier saved on AMD for strata-q4-lite (0.2.33; not moved yet: its saved route keeps the standalone host)


GGUF = {"exe": "component:strata-q4-lite", "arch": "qwen4exp_q4_lite", "model_name": "qwen4-35b-a3b-ud-q4_k_xl", "drafting": "off",
        "args": ["--native", "C:/m/trunk40.gguf", "--native-dense-gguf", "C:/m/trunk40.gguf", "--ple-gguf", "C:/m/shard2.gguf", "--vision", "--spec", "2", "--max-context", "32768"]}

EXE = "C:/engine/shapes/q4_lite/strata.exe"


def with_info(info):
    return mock.patch.object(K, "probe", return_value=info)


class PrefillDefault(unittest.TestCase):
    def test_announce_retained_prefill_only_for_guarded_chunk(self):
        from contextlib import redirect_stdout
        from io import StringIO

        for value, announce, expected in (("4096", True, True), ("4096", False, False), ("auto", True, False)):
            with self.subTest(value=value, announce=announce):
                args = ["--native", "m.gguf", "--draft", "dflash2", "--prefill", value]
                cfg = dict(GGUF, backend="hip", args=args)
                with redirect_stdout(StringIO()) as log:
                    out = K._with_a2_prefill_default(
                        cfg, list(args), engine_version="0.1.100", platform="linux", archs=["gfx1100"], announce=announce)
                self.assertEqual(out, args)
                if expected:
                    self.assertIn("keeping --prefill 4096", log.getvalue())
                    self.assertIn("args_written", log.getvalue())
                else:
                    self.assertEqual(log.getvalue(), "")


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

    def test_explicit_gguf_spec_wins_over_mtp_depth(self):
        from strata_control import arg_layers

        (self.td / "dense.bin").touch()
        for depth in ("2", "4"):
            with self.subTest(depth=depth), with_info({"mtp": "1", "images": "1"}):
                cfg = self.cfg(qwen4_mtp=str(self.td), qwen4_mtp_mode="on", qwen4_mtp_spec=3)
                arg_layers.layer(cfg, {"--spec": depth})
                args = server.engine_args(cfg, EXE, announce=False)
                self.assertIn("--mtp", args)
                self.assertEqual(args.count("--spec"), 1)
                self.assertEqual(args[args.index("--spec") + 1], depth)
                self.assertEqual(args[args.index("--spec-min-p") + 1], "0.5")

    def test_gguf_batch_mtp_follows_the_active_sidecar(self):
        (self.td / "dense.bin").touch()
        for drafting, mode, flags, expected in (
            ("off", "on", ["--batch-mtp"], 1),
            ("mtp", "on", ["--batch-mtp"], 1),
            ("off", "on", [], 0),
            ("off", "off", ["--batch-mtp"], 0),
        ):
            with self.subTest(drafting=drafting, mode=mode, flags=flags), with_info({"mtp": "1", "images": "1"}):
                cfg = self.cfg(qwen4_mtp=str(self.td), qwen4_mtp_mode=mode, drafting=drafting,
                               parallel=2, user_args=flags)
                args = server.engine_args(cfg, EXE, announce=False)
                self.assertEqual("--mtp" in args, mode == "on")
                self.assertEqual(args.count("--batch-mtp"), expected)

    def test_gguf_own_draft_vocab_follows_the_active_sidecar(self):
        from strata_control import drafting
        (self.td / "dense.bin").touch()
        flag, own = "--mtp-draft-vocab", str(self.td / "my_vocab.bin")
        default_v = drafting.vocab_path(GGUF["args"])
        default_vocab = [str(default_v)] if default_v else []
        by_hand = {"args": GGUF["args"] + [flag, own], "args_written": GGUF["args"]}
        by_setup = {"args": GGUF["args"] + [flag, own], "args_written": GGUF["args"] + [flag, own]}
        for name, more, expected in (
            ("user_args", {"user_args": [flag, own]}, [own]),
            ("added to args by hand", by_hand, [own]),
            ("drafting mtp: one copy", {"user_args": [flag, own], "drafting": "mtp"}, [own]),
            ("over the config's subset name", {"user_args": [flag, own], F.MTP_DRAFT_VOCAB_CONFIG_KEY: "en"}, [own]),
            ("over the default of --mtp-q4", {"user_args": [flag, own], F.MTP_Q4_CONFIG_KEY: "all"}, [own]),
            ("written by setup", by_setup, default_vocab),
            ("no value", {"user_args": [flag]}, default_vocab),
            ("not set", {}, default_vocab),
            ("draft layer off", {"user_args": [flag, own], F.MTP_MODE_KEY: "off"}, []),
        ):
            with self.subTest(name), with_info({"mtp": "1", "images": "1"}):
                cfg = self.cfg(**{F.MTP_CONFIG_KEY: str(self.td), F.MTP_MODE_KEY: "on", **more})
                args = server.engine_args(cfg, EXE, announce=False)
                self.assertEqual([args[i + 1] for i, a in enumerate(args) if a == flag], expected)

    def test_explicit_spec_works_on_strata_tiers_and_calibrated_min_p_and_user_mtp_flags_hold(self):
        (self.td / "dense.bin").touch()
        # #8238: user-typed --spec 2 / --spec 4 works on .strata main_conv tiers too
        main_tier = "C:/d/models/qwen4-35b-a3b/main/compact/Qwen4-35B-A3B-Compact-main.gguf"
        for depth in ("2", "4"):
            with self.subTest(strata_depth=depth), with_info({"mtp": "1", "images": "1"}):
                cfg = {**CFG, "backend": "cuda", "args": ["--native", main_tier, "--spec", "2"],
                       "args_written": ["--native", main_tier, "--spec", "2"],
                       "user_args": ["--spec", depth],
                       F.MTP_CONFIG_KEY: str(self.td), F.MTP_MODE_KEY: "on", F.MTP_SPEC_CONFIG_KEY: 3}
                args = server.engine_args(cfg, EXE, announce=False)
                self.assertEqual(args.count("--spec"), 1)
                self.assertEqual(args[args.index("--spec") + 1], depth)
        # #7970: calibrated --spec-min-p is applied when user didn't pass one, and user --mtp-q4 / --mtp-hnorm survive drafting: off
        with with_info({"mtp": "1", "images": "1"}):
            cfg = self.cfg(**{
                F.MTP_CONFIG_KEY: str(self.td), F.MTP_MODE_KEY: "on",
                "calibrated": {"settings": {"--spec-min-p": "0.25"}},
                "user_args": ["--mtp-q4", "proj", "--mtp-hnorm"],
            })
            args = server.engine_args(cfg, EXE, announce=False)
            self.assertEqual(args[args.index("--spec-min-p") + 1], "0.25")
            self.assertEqual(args[args.index("--mtp-q4") + 1], "proj")
            self.assertIn("--mtp-hnorm", args)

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

    def test_the_drafters_q4_and_min_p_come_from_the_config(self):
        cfg = self.cfg(**{F.MTP_CONFIG_KEY: str(self.mtp), F.MTP_MODE_KEY: "auto", F.MTP_MIN_P_CONFIG_KEY: 0.3,
                          F.MTP_Q4_CONFIG_KEY: "head", "model_name": "qwen4-35b-a3b-ud-q4_k_xl"})
        cfg["args"] = ["--native", "C:/m/trunk40.gguf", "--spec", "2", "--max-context", "32768"]
        with with_info({"arch": "x", "images": "1", "mtp": "1"}):
            args = server.engine_args(cfg, EXE, announce=False)
        self.assertEqual(args[args.index("--spec-min-p") + 1], "0.3")
        self.assertEqual(args[args.index("--mtp-q4") + 1], "head")
        self.assertEqual(args.count("--mtp-q4"), 1)
        self.assertEqual(args.count("--mtp-draft-vocab"), 1)          # the subset the Q4_0 head reads (drafting.vocab_path)
        for bad in (1.5, "0.3", True):                                # not a number in [0, 1]: the 0.5 default stands
            cfg[F.MTP_MIN_P_CONFIG_KEY] = bad
            with with_info({"arch": "x", "images": "1", "mtp": "1"}):
                args = server.engine_args(cfg, EXE, announce=False)
            self.assertEqual(args[args.index("--spec-min-p") + 1], "0.5", bad)
        cfg[F.MTP_MIN_P_CONFIG_KEY] = 0.5
        cfg[F.MTP_Q4_CONFIG_KEY] = "bogus"                            # not head | proj | all: no --mtp-q4
        with with_info({"arch": "x", "images": "1", "mtp": "1"}):
            args = server.engine_args(cfg, EXE, announce=False)
        self.assertNotIn("--mtp-q4", args)
        cfg[F.MTP_Q4_CONFIG_KEY] = "head"                             # a person's own --mtp-q4 beside the config's word: one copy reaches the engine, never two
        cfg["args"] = ["--native", "C:/m/trunk40.gguf", "--spec", "2", "--mtp-q4", "proj", "--max-context", "32768"]
        with with_info({"arch": "x", "images": "1", "mtp": "1"}):
            args = server.engine_args(cfg, EXE, announce=False)
        self.assertEqual(args.count("--mtp-q4"), 1)
        cfg["args"] = ["--native", "C:/m/trunk40.gguf", "--spec", "2", "--max-context", "32768"]
        cfg[F.MTP_DRAFT_VOCAB_CONFIG_KEY] = "en"                      # the config's subset name: the shipped en file reaches the engine
        with with_info({"arch": "x", "images": "1", "mtp": "1"}):
            args = server.engine_args(cfg, EXE, announce=False)
        self.assertEqual(args.count("--mtp-draft-vocab"), 1)
        self.assertTrue(args[args.index("--mtp-draft-vocab") + 1].endswith("draft_vocab_en.bin"))
        cfg[F.MTP_DRAFT_VOCAB_CONFIG_KEY] = "bogus"                   # D1: unknown subset falls back to default short draft vocab on non-Mac
        cfg[F.MTP_Q4_CONFIG_KEY] = "bogus"
        cfg["args"] = ["--native", "C:/m/trunk40.gguf", "--spec", "2", "--max-context", "32768"]
        with with_info({"arch": "x", "images": "1", "mtp": "1"}):
            args = server.engine_args(cfg, EXE, announce=False)
        self.assertIn("--mtp-draft-vocab", args)
        cfg_mac = {**cfg, "backend": "metal"}
        with with_info({"arch": "x", "images": "1", "mtp": "1"}):
            args_mac = server.engine_args(cfg_mac, EXE, announce=False)
        self.assertNotIn("--mtp-draft-vocab", args_mac)

    def test_spec_override_in_args_is_announced_when_derived_value_wins(self):
        # #10626: when args has --spec 2 and top-level qwen4_mtp_spec derives --spec 3, announce both values instead of dropping silently.
        import contextlib
        import io
        cfg = self.cfg(**{F.MTP_CONFIG_KEY: str(self.mtp), F.MTP_MODE_KEY: "on", F.MTP_SPEC_CONFIG_KEY: 3, "model_name": "qwen4-35b-a3b-ud-q4_k_xl"})
        cfg["args"] = ["--native", "C:/m/trunk40.gguf", "--spec", "2", "--max-context", "32768"]
        buf = io.StringIO()
        with with_info({"arch": "x", "images": "1", "mtp": "1"}), contextlib.redirect_stdout(buf):
            args = server.engine_args(cfg, EXE, announce=True)
        self.assertEqual(args[args.index("--spec") + 1], "3")
        out = buf.getvalue()
        self.assertIn("--spec 2", out)
        self.assertIn("--spec 3", out)
        self.assertIn("qwen4_mtp_spec=3", out)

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
            with mock.patch.dict(F.LOOP_READY, {("gguf", "cuda"): True, ("gguf", "hip"): False, ("strata", "hip"): False}), mock.patch.dict(F.MAIN_TIER_LOOP_READY, {"hip": False}):
                on = K.extra_args(gguf, gguf["args"], None, announce=False)
                self.assertEqual(on[on.index("--loop-coda") + 1], "universal")
                self.assertNotIn("--loop-direct-t1", on)
                for cfg in (compact, {**gguf, "backend": "hip"}, {**gguf, "backend": "sycl"}):          # (gguf, metal) is ready since the Loop merge; (gguf, hip) is patched back to "coming" for this case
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


class EffortStaysAtTheTop(unittest.TestCase):
    """The app writes effort_position=end for every Load; Qwen4 needs an explicit opt-in too."""

    def test_the_apps_end_setting_alone_keeps_the_level_at_the_top(self):
        for cfg in ({"arch": "qwen4exp_q4_lite", "exe": "component:strata-q4-lite", "effort_position": "end"},
                    {"exe": "component:strata-q4-lite/strata-q4-lite", "effort_position": "end"}):
            self.assertIsNone(server.effort_end_args(cfg, "C:/x/strata", None))
        # another model keeps its own behaviour: the Hy4 line (it returns None too) is not the point, an unknown value still raises
        with self.assertRaises(ValueError):
            server.effort_end_args({"arch": "qwen4exp_q4_lite", "effort_position": "sideways"}, "C:/x/strata", None)

    def test_qwen4_needs_both_switches_a_gguf_and_engine_support(self):
        with tempfile.TemporaryDirectory() as folder:
            exe = Path(folder) / "strata.exe"
            exe.write_bytes(b"--tail-role-token")
            tok = mock.Mock()
            tok.encode.return_value = [8678]
            opt = dict(effort_position="end", env={"STRATA_Q4_TAIL_EFFORT": "1"})
            self.assertIsNone(server.effort_end_args(dict(GGUF, effort_position="end"), str(exe), tok))
            self.assertIsNone(server.effort_end_args(dict(GGUF, env=opt["env"]), str(exe), tok))
            self.assertIsNone(server.effort_end_args(dict(HIP_CFG, **opt), str(exe), tok))
            self.assertEqual(server.effort_end_args(dict(GGUF, **opt), str(exe), tok), ["--tail-role-token", "8678"])
            exe.write_bytes(b"--serve")
            self.assertIsNone(server.effort_end_args(dict(GGUF, **opt), str(exe), tok))

    def test_the_standalone_q4_lite_host_never_gets_the_tail_role_token(self):
        """The .strata builds' own program (strata-q4-lite) is a different engine: the trailing effort turn is the GGUF build's only."""
        with tempfile.TemporaryDirectory() as folder:
            exe = Path(folder) / "strata-q4-lite.exe"
            exe.write_bytes(b"--tail-role-token")
            tok = mock.Mock()
            tok.encode.return_value = [8678]
            opt = dict(effort_position="end", env={"STRATA_Q4_TAIL_EFFORT": "1"})
            self.assertIsNone(server.effort_end_args(dict(GGUF, **opt), str(exe), tok))


class StrataServe(unittest.TestCase):
    """The standalone strata-q4-lite (the .strata builds): only the flags it takes, its own GEN keys, no logprobs; the GGUF build and every other family are untouched."""

    CFG = {"exe": "component:strata-q4-lite/strata-q4-lite", "arch": "qwen4exp_q4_lite", "model_name": "qwen4-35b-a3b-compact", "backend": "hip",
           "args": ["--model", "C:/m/Qwen4-35B-A3B-Compact.strata", "--ple-gguf", "C:/m/Qwen4-35B-A3B-PLE-Q4.gguf", "--max-ctx", "32768"]}

    def setUp(self):
        patcher = mock.patch.object(F, "wddm_card", return_value=False)      # the argument lists below are the engine's default start: whatever card this computer has (WddmReserve has its own tests)
        patcher.start()
        self.addCleanup(patcher.stop)


    def test_the_gguf_build_keeps_the_strata_engine_path(self):
        gguf = {"exe": "component:strata-q4-lite", "arch": "qwen4exp_q4_lite", "model_name": "qwen4-35b-a3b-ud-q4_k_xl",
                "args": ["--native", "C:/m/trunk40.gguf", "--native-dense-gguf", "C:/m/trunk40.gguf", "--ple-gguf", "C:/m/s2.gguf", "--spec", "2", "--max-context", "32768"]}
        with with_info({"arch": "x", "images": "1"}):
            args = server.engine_args(gguf, EXE, announce=False)
        self.assertIn("--native-dense-gguf", args)                      # the generic start, as before
        self.assertIn("--max-context", args)


class WddmReserve(unittest.TestCase):
    """ELASTIC's RTX 5070 run: the engine's default reserve of 640 MB lets the display driver page when another app takes about 1.4 GB (prompt reading 3.5 s -> 29-44 s).  On a Windows display card
    (WDDM) the .strata builds start with `--vram-reserve 1536` (MB, the engine's existing flag); Linux, a Mac and a TCC / headless card keep the engine's default."""

    CFG = {"exe": "component:strata-q4-lite", "arch": "qwen4exp_q4_lite", "model_name": "qwen4-35b-a3b-compact", "backend": "cuda",
           "args": ["--model", "C:/m/Qwen4-35B-A3B-Compact.strata", "--ple-gguf", "C:/m/Qwen4-35B-A3B-PLE-Q4.gguf", "--max-ctx", "32768"]}

    def test_a_mac_and_amd_keep_the_default(self):
        self.assertEqual(F.vram_reserve_args("metal", None, windows=True, models=["WDDM"]), [])
        self.assertEqual(F.vram_reserve_args("hip", None, windows=True, models=["WDDM"]), [])
        self.assertEqual(F.vram_reserve_args("cuda", None, windows=True, models=["WDDM"]), ["--vram-reserve", "1536"])
        self.assertEqual(F.vram_reserve_args("cuda", None, windows=False, models=["WDDM"]), [])


@mock.patch.object(__import__("strata_control.qwen4_fit", fromlist=["x"]), "HIP_SPILL_PLAIN", True)          # the q4-lite rule this saved start was measured with (0.2.34: off on the main route)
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

    def test_windows_card_gib_aligns_dual_amd_to_hip_order_and_single_gpu_is_noop(self):
        from serve import telemetry as T
        from strata_control import engine_component as ec
        single = [{"vendor": "1002", "device": 0x7550, "name": "AMD Radeon RX 9070 XT", "vram_gb": 16.0}]
        with mock.patch.object(ec, "windows_display_adapters", return_value=single), \
                mock.patch.object(T, "windows_amd_cards") as hip_cards:
            self.assertEqual(K.windows_card_gib({"backend": "hip"}), 16.0)
            hip_cards.assert_not_called()
        dual = [{"vendor": "1002", "device": 0x7550, "name": "AMD Radeon RX 9070 XT", "vram_gb": 15.92},
                {"vendor": "1002", "device": 0x7551, "name": "AMD Radeon AI PRO R9700", "vram_gb": 31.86}]
        hip_ordered = [{"name": "AMD Radeon AI PRO R9700", "vram_bytes": int(31.86 * (1 << 30))},
                       {"name": "AMD Radeon RX 9070 XT", "vram_bytes": int(15.92 * (1 << 30))}]
        with mock.patch.object(ec, "windows_display_adapters", return_value=dual), \
                mock.patch.object(T, "windows_amd_cards", return_value=hip_ordered):
            self.assertAlmostEqual(K.windows_card_gib({"backend": "hip", "gpu": 0}), 31.86, places=2)
            self.assertAlmostEqual(K.windows_card_gib({"backend": "hip", "gpu": 1}), 15.92, places=2)
            self.assertAlmostEqual(K.windows_card_gib({"backend": "hip"}), 31.86, places=2)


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
