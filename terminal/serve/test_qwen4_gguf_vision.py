"""Issue 7905 / 7921 part 1: a Qwen4 GGUF run (program `strata`) keeps its picture reader at start.

The app's Load once wrote `--vision <...Qwen4-35B-A3B-Vision.strata>` into a GGUF build's run config; on `strata` `--vision` is a bare switch (the reader is the config's "vision" section), so the engine
stopped at "unknown argument".  And a GGUF quant that is not one of GGUF_BUILDS (Q8_0, a custom name) lost `--vision` even with a valid reader section.  At start: the value goes, the section is used,
the switch stays whatever the quant is called; a config without a reader, and the .strata tiers on the standalone host, are as before.

    python -m pytest serve/test_qwen4_gguf_vision.py
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from serve import qwen4_kind as K  # noqa: E402
from serve import server  # noqa: E402
from strata_control import qwen4_family as F  # noqa: E402

EXE = "C:/engine/shapes/q4_lite/strata.exe"
SECTION = {"exe": "C:/engine/strata-vision.exe", "mmproj": "C:/m/mmproj-BF16.gguf", "model": "C:/m/trunk40.gguf", "gpu": True, "max_tokens": 1024}
SHARD = "C:/m/qwen4-35b-a3b/Qwen4-35B-A3B-Vision.strata"


def gguf(name: str, vision_args: list, section=SECTION, backend: str = "cuda") -> dict:
    cfg = {"exe": "component:strata-q4-lite", "arch": "qwen4exp_q4_lite", "model_name": name, "backend": backend, "drafting": "off",
           "args": ["--native", "C:/m/trunk40.gguf", "--native-dense-gguf", "C:/m/trunk40.gguf", "--ple-gguf", "C:/m/shard2.gguf", *vision_args, "--spec", "2", "--max-context", "32768"]}
    if section is not None:
        cfg["vision"] = dict(section)
    return cfg


def start(cfg: dict, info=None) -> list:
    with mock.patch.object(K, "probe", return_value=info), mock.patch("builtins.print"):
        return server.engine_args(dict(cfg), EXE, announce=True)


class SevenNineOhFive(unittest.TestCase):
    def test_the_run_config_the_app_wrote_starts_with_a_bare_switch(self):
        """exactly the config of the issue: GGUF UD-Q4_K_XL, `--vision <Vision.strata>` after the load, the section still there"""
        cfg = gguf("qwen4-35b-a3b-ud-q4_k_xl", ["--vision", SHARD])
        for info in (None, {"arch": "qwen4", "images": "1"}):
            args = start(cfg, info)
            self.assertIn("--vision", args)
            self.assertNotIn(SHARD, args)
            nxt = args[args.index("--vision") + 1]
            self.assertTrue(nxt.startswith("--"), f"--vision must stay a switch, followed by a flag, not {nxt!r}")
            self.assertEqual(args[args.index("--ple-gguf") + 1], "C:/m/shard2.gguf")          # the rest stays
            self.assertEqual(args[args.index("--max-context") + 1], "32768")

    def test_a_bare_switch_is_left_as_it_is(self):
        args = start(gguf("qwen4-35b-a3b-ud-q4_k_xl", ["--vision"]))
        self.assertEqual(args.count("--vision"), 1)

    def test_every_quant_name_keeps_the_reader_with_a_valid_section(self):
        names = [F.model_key(b) for b in F.GGUF_BUILDS] + ["qwen4-35b-a3b-ud-q8_0", "qwen4-35b-a3b-q8_0", "qwen4-35b-a3b-my-own-quant"]          # (the bare family name is the default .strata tier: the standalone host, below)
        for name in names:
            for value in ([], [SHARD]):
                with self.subTest(name=name, written=bool(value)):
                    args = start(gguf(name, ["--vision", *value]))
                    self.assertIn("--vision", args)
                    self.assertNotIn(SHARD, args)

    def test_a_name_the_family_does_not_know_keeps_it_too(self):
        """(7921 part 1) Q8_0 / custom names were stripped even when the config has a valid vision block"""
        self.assertIsNone(F.build_of_model_name("qwen4-35b-a3b-ud-q8_0"))
        self.assertIn("--vision", start(gguf("qwen4-35b-a3b-ud-q8_0", ["--vision"])))

    def test_without_a_valid_reader_section_it_is_taken_out_for_an_unknown_quant(self):
        for section in (None, {}, {"exe": "C:/engine/strata-vision.exe"}, {"mmproj": "C:/m/mmproj-BF16.gguf"}):
            with self.subTest(section=section):
                self.assertNotIn("--vision", start(gguf("qwen4-35b-a3b-ud-q8_0", ["--vision", SHARD], section=section)))

    def test_the_engine_that_says_no_pictures_still_wins(self):
        for name in ("qwen4-35b-a3b-ud-q4_k_xl", "qwen4-35b-a3b-ud-q8_0"):
            self.assertNotIn("--vision", start(gguf(name, ["--vision", SHARD]), {"arch": "qwen4", "images": "0"}))

    def test_a_mac_keeps_the_switch_form(self):
        args = start(gguf("qwen4-35b-a3b-ud-q4_k_xl", ["--vision", SHARD], backend="metal"))
        self.assertEqual(args.count("--vision"), 1)
        self.assertNotIn(SHARD, args)

    def test_a_strata_tier_on_the_standalone_host_is_as_before(self):
        cfg = {"exe": "component:strata-q4-lite/strata-q4-lite", "arch": "qwen4exp_q4_lite", "model_name": "qwen4-35b-a3b-compact", "backend": "cuda", "drafting": "off",
               "args": ["--model", "C:/m/Qwen4-35B-A3B-Compact.strata", "--ple-gguf", "C:/m/ple.gguf", "--vision", SHARD, "--ctx", "32768"], "vision": dict(SECTION)}
        args = K.extra_args(cfg, cfg["args"], None, announce=False)
        self.assertNotIn("--vision", args)          # the engine takes no pictures there yet: unchanged, a valid section does not change it

    def test_helpers(self):
        self.assertEqual(K.bare_vision(["--a", "--vision", "p", "--b"]), ["--a", "--vision", "--b"])
        self.assertEqual(K.bare_vision(["--vision", "--b"]), ["--vision", "--b"])
        self.assertEqual(K.bare_vision(["--b", "--vision"]), ["--b", "--vision"])
        self.assertEqual(K.bare_vision(["--vision", "a", "--vision", "b"]), ["--vision", "--vision"])
        self.assertFalse(K.has_vision_block({}))
        self.assertTrue(K.has_vision_block({"vision": SECTION}))


_PATCHES = []


def setUpModule():
    # the fixtures name files that are not on this disk (C:/m/...): the optional parts and the prepared files count as whole here; test_qwen4_missing_files.py covers the missing case
    for p in (mock.patch.object(F, "mtp_files_missing", return_value=None), mock.patch.object(K, "mmproj_gone", return_value=False), mock.patch.object(F, "required_files_missing", return_value=[])):
        p.start()
        _PATCHES.append(p)


def tearDownModule():
    for p in _PATCHES:
        p.stop()


if __name__ == "__main__":
    unittest.main()
