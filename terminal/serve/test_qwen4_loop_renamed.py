"""#8403: Loop turned itself off, without a word, when a run config's model_name was changed.

A run config copied to a name of the person's own ("qwen4-35b-a3b-ultra-loop", a bench profile) still runs the same model file, but the start read the build from the NAME only, found none, and
dropped the Loop flags (`loop_ready(None)` is False).  The build now comes from the name, else from the model file the arguments name (qwen4_family.build_of_config), and a Loop that is left out for a
model that is none of ours says so in one line.

    python -m pytest serve/test_qwen4_loop_renamed.py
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
from strata_control import qwen4_family as F  # noqa: E402

STRATA = {"exe": "component:strata-q4-lite/strata-q4-lite", "arch": F.ARCH, "backend": "cuda", "model_name": "qwen4-35b-a3b-ultra", "drafting": "off",
          "args": ["--model", "C:/m/Qwen4-35B-A3B-Ultra.strata", "--ple-gguf", "C:/m/Qwen4-35B-A3B-PLE-Q8_0.gguf", "--max-ctx", "262144"]}
GGUF = {"exe": "component:strata-q4-lite", "arch": F.ARCH, "backend": "cuda", "model_name": "qwen4-35b-a3b-ud-iq3_xxs", "drafting": "off",
        "args": ["--native", "C:/m/trunk40-UD-IQ3_XXS.gguf", "--native-dense-gguf", "C:/m/trunk40-UD-IQ3_XXS.gguf", "--ple-gguf", "C:/m/shard2.gguf", "--spec", "2", "--max-context", "32768"]}


def loop_args(args):
    return [args[i:i + 2] for i, a in enumerate(args) if a in ("--loop-adapter", "--loop-passes")]


class TheBuildOfAConfig(unittest.TestCase):
    def test_the_name_first_then_the_file(self):
        self.assertEqual(F.build_of_config(STRATA), "Ultra")
        self.assertEqual(F.build_of_config(dict(STRATA, model_name="qwen4-35b-a3b-ultra-loop")), "Ultra")        # the issue's copy
        self.assertEqual(F.build_of_config(dict(STRATA, model_name="my model")), "Ultra")
        self.assertEqual(F.build_of_config(dict(STRATA, model_name=None)), "Ultra")
        self.assertEqual(F.build_of_config(dict(GGUF, model_name="x")), "UD-IQ3_XXS")                           # a quant's trunk view
        self.assertEqual(F.build_of_config(dict(STRATA, model_name="qwen4-35b-a3b-compact")), "Compact")         # a name that names a build wins, as before
        self.assertEqual(F.build_of_config(dict(STRATA, model_name="x"), ["--model", "C:/m/Qwen4-35B-A3B-Balanced.strata"]), "Balanced")      # the arguments of THIS start
        self.assertEqual(F.build_of_config({"model_name": "qwen4-35b-a3b-custom-gsq-rco-iq3-xxs", "args": ["--native", "C:/m/Own-main-weights.gguf"]}), F.GGUF_BUILD)   # a custom-label GGUF (#8472, #8092)
        self.assertIsNone(F.build_of_config({"model_name": "other", "args": ["--model", "C:/m/other.strata"]}))
        self.assertIsNone(F.build_of_config(None))
        self.assertIsNone(F.build_of_config({}))


class LoopSurvivesARename(unittest.TestCase):
    def setUp(self):
        self.td = tempfile.TemporaryDirectory()
        self.addCleanup(self.td.cleanup)
        self.loop = Path(self.td.name) / F.LOOP_FILE
        self.loop.write_bytes(b"l")

    def strata(self, **more):
        cfg = {**STRATA, F.LOOP_CONFIG_KEY: str(self.loop), **more}
        return K.strata_engine_args(cfg, None, announce=False)

    def test_the_issue_a_strata_build_under_a_new_model_name_keeps_its_loop(self):
        for name in ("qwen4-35b-a3b-ultra", "qwen4-35b-a3b-ultra-loop", "my-ultra", None):
            args = self.strata(model_name=name)
            self.assertEqual(loop_args(args), [["--loop-adapter", str(self.loop)], ["--loop-passes", "2"]], name)
            self.assertEqual(args.count("--loop-adapter"), 1, name)

    def test_the_flags_setup_wrote_into_the_arguments_stay_too(self):
        cfg = {**STRATA, "model_name": "qwen4-35b-a3b-ultra-loop", F.LOOP_CONFIG_KEY: str(self.loop), "args": [*STRATA["args"], "--loop-adapter", str(self.loop), "--loop-passes", "2"]}
        args = K.strata_engine_args(cfg, None, announce=False)
        self.assertEqual(args.count("--loop-adapter"), 1)
        self.assertEqual(args.count("--loop-passes"), 1)

    def test_the_draft_layer_still_steps_aside_for_loop_under_a_new_name(self):
        mtp = Path(self.td.name) / F.MTP_FILE
        mtp.write_bytes(b"m")
        args = self.strata(model_name="qwen4-35b-a3b-ultra-loop", **{F.MTP_CONFIG_KEY: str(mtp)})
        self.assertNotIn("--mtp", args)
        self.assertIn("--loop-adapter", args)

    def test_the_server_bypass_for_thinking_off_follows_the_file_too(self):
        cfg = {**STRATA, "model_name": "qwen4-35b-a3b-ultra-loop", F.LOOP_CONFIG_KEY: str(self.loop)}
        self.assertTrue(K.loop_direct_default(cfg))

    def test_the_gguf_build_under_a_new_name_keeps_its_loop(self):
        cfg = {**GGUF, "model_name": "my-iq3-loop", F.LOOP_CONFIG_KEY: str(self.loop)}
        with mock.patch.dict(F.LOOP_READY, {("gguf", "cuda"): True}):
            args = K.extra_args(cfg, list(cfg["args"]), None, announce=False)
        self.assertIn("--loop-adapter", args)
        self.assertEqual(args[args.index("--loop-coda") + 1], "universal")

    def test_a_model_that_is_none_of_ours_says_so_once_and_is_never_a_failed_start(self):
        cfg = {**STRATA, "model_name": "something", "args": ["--model", "C:/m/other.strata", "--ple-gguf", "C:/m/p.gguf"], F.LOOP_CONFIG_KEY: str(self.loop)}
        with mock.patch("builtins.print") as printed:
            args = K.strata_engine_args(cfg, None, announce=True)
        self.assertNotIn("--loop-adapter", args)
        said = [str(c) for c in printed.call_args_list if "Loop" in str(c)]
        self.assertEqual(len(said), 1)
        self.assertIn("none of the Qwen4-35B-A3B builds", said[0])

    def test_loop_that_was_never_asked_for_prints_nothing(self):
        with mock.patch("builtins.print") as printed:
            K.strata_engine_args(dict(STRATA, model_name="something-else"), None, announce=True)
        self.assertFalse([c for c in printed.call_args_list if "Loop" in str(c)])

    def test_coming_for_a_known_build_keeps_the_coming_line_and_now_says_it_for_a_strata_build(self):
        with mock.patch.dict(F.LOOP_READY, {("strata", "cuda"): False}), mock.patch("builtins.print") as printed:
            args = K.strata_engine_args({**STRATA, F.LOOP_CONFIG_KEY: str(self.loop)}, None, announce=True)
        self.assertNotIn("--loop-adapter", args)
        self.assertEqual(sum(F.loop_coming_note("Ultra", "cuda") in str(c) for c in printed.call_args_list), 1)


class DraftLayerSurvivesACustomName(unittest.TestCase):
    """#8472, #8092: a GGUF of the person's own (setup --custom-label: model_name qwen4-35b-a3b-custom-<label>, files with their own names) lost its draft layer, and the log blamed a missing file."""

    def test_the_runtime_folder_is_taken_and_the_flags_are_added(self):
        with tempfile.TemporaryDirectory() as d:
            rt = Path(d) / "mtp-rt"
            rt.mkdir()
            (rt / "dense.bin").write_bytes(b"d")
            (rt / "experts.bin").write_bytes(b"e")
            cfg = {**GGUF, "model_name": "qwen4-35b-a3b-custom-gsq-rco-iq3-xxs", F.MTP_CONFIG_KEY: str(rt), "drafting": "mtp",
                   "args": ["--native", "C:/m/IST-main-weights.gguf", "--native-dense-gguf", "C:/m/IST-main-weights.gguf", "--ple-gguf", "C:/m/IST-PLE-table.gguf", "--spec", "2", "--max-context", "32768"]}
            with mock.patch("builtins.print") as printed:
                args = K.extra_args(cfg, list(cfg["args"]), None, announce=True)
            self.assertEqual(args[args.index("--mtp") + 1], str(rt))
            self.assertEqual(args[args.index("--spec") + 1], "3")
            self.assertEqual(args.count("--spec"), 1)
            self.assertFalse([c for c in printed.call_args_list if "not complete" in str(c)])
            named = {**cfg, "model_name": "qwen4-35b-a3b-ud-q4_k_xl"}                 # the shipped name: the same start
            self.assertEqual(K.extra_args(named, list(named["args"]), None, announce=False), args)


class LaunchKeepsTheKey(unittest.TestCase):
    """`strata launch` rewrote the config's Loop key by the model_name too (runner.py): the same helper there."""

    def test_the_launcher_reads_the_build_from_the_file(self):
        src = (TERMINAL / "strata_cli" / "launch" / "runner.py").read_text(encoding="utf-8")
        self.assertNotIn("loop_ready(qwen4_family.build_of_model_name(", src)
        self.assertIn("loop_ready(qwen4_family.build_of_config(cfg)", src)


if __name__ == "__main__":
    unittest.main()
