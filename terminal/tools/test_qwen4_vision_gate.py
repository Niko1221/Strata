"""Pictures for a .strata tier on the standalone host (strata-q4-lite --vision Vision.strata) are gated on the INSTALLED engine's version (qwen4_family.ENGINE_FEATURE_MIN["vision"]).
The released engines (0.1.74 and older) exit 2 on `--vision`: they get no flag, no Vision file in the plan and no picture row; the same Control switches pictures on when the feed delivers
an engine >= 0.1.75.  The GGUF build (UD) and a Mac tier (Metal converter) are not affected."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from strata_control import qwen4_family as q4  # noqa: E402

RELEASED = ("0.1.74", "0.1.74.1", "0.1.73", None)
NEW = q4.ENGINE_FEATURE_MIN["vision"]


def on_engine(version):
    return mock.patch.object(q4, "installed_engine_version", lambda components=None: version)


class VisionGate(unittest.TestCase):
    def test_the_threshold_is_the_new_engine(self):
        self.assertEqual(NEW, "0.1.75")
        self.assertFalse(q4.STRATA_BUILD_FLAG_READY["vision"], "the table stays False: the installed engine decides")

    def test_released_engine_reads_no_pictures_and_gets_no_flag(self):
        for version in RELEASED:
            with on_engine(version):
                self.assertFalse(q4.strata_vision_ready(), version)
                for build in q4.BUILDS:
                    self.assertFalse(q4.vision_ready(build, "hip"), (version, build))          # AMD: the standalone host (one engine, owner 2026-12-14: the only backend that still has it)
                    self.assertTrue(q4.vision_ready(build, "cuda"), (version, build))          # NVIDIA: the main route reads pictures with strata-vision, whatever the old engine says
                args = q4.engine_args("/m/Compact.strata", ple="/m/ple.gguf", vision="/m/Vision.strata", ctx=32768, backend="hip")
                self.assertNotIn("--vision", args, version)

    def test_new_engine_reads_pictures_and_the_flag_comes_with_the_model(self):
        for version in (NEW, "0.1.75.1", "0.1.76"):
            with on_engine(version):
                self.assertTrue(q4.strata_vision_ready(), version)
                for build in q4.BUILDS:
                    self.assertTrue(q4.vision_ready(build), (version, build))
                args = q4.engine_args("/m/Compact.strata", ple="/m/ple.gguf", vision="/m/Vision.strata", ctx=32768)
                self.assertEqual(args[args.index("--vision") + 1], "/m/Vision.strata", version)
                self.assertNotIn("--vision", q4.engine_args("/m/Compact.strata", ple="/m/ple.gguf", ctx=32768), "no picture file: no flag")

    def test_the_gguf_build_and_a_mac_tier_do_not_depend_on_it(self):
        for version in RELEASED + (NEW,):
            with on_engine(version):
                self.assertTrue(q4.vision_ready("UD-Q4_K_XL"), version)
                self.assertTrue(q4.vision_ready("Compact", "metal"), version)         # the Metal converter path: pictures since 0.2.26


if __name__ == "__main__":
    unittest.main()
