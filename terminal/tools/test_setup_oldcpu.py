"""Tests for setup.py's experimental older-CPU build (#394 #595 #623): which floor a CPU without AVX2 gets, the CMake
definition, a build folder configured afresh when the floor changes, and the MCP server's note instead of a refusal.
No compiler, no GPU.

    python -m unittest tools.test_setup_oldcpu
"""
from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
import setup  # noqa: E402


def cpu(avx: bool, sse42: bool):
    """strata-machine's answer for a CPU without AVX2 (terminal/crates/strata-machine reads CPUID)."""
    return mock.patch.object(setup.machine, "cpu", lambda: {"name": "Old Xeon", "avx512": False, "avx2": False, "avx": avx,
                                                             "sse42": sse42, "hybrid": None, "sockets": None})


class FloorTest(unittest.TestCase):
    def setUp(self):
        self.env = mock.patch.dict(os.environ, {"STRATA_ISA_FLOOR": ""})
        self.env.start()
        self.x86 = mock.patch.object(setup, "is_arm64", lambda: False)      # these are x86 CPU flags: an Arm test machine reads no floor at all
        self.x86.start()

    def tearDown(self):
        self.x86.stop()
        self.env.stop()

    def test_avx2_cpu_gets_the_normal_engine(self):
        self.assertEqual(setup.cpu_floor(True), "")

    def test_the_cpu_decides_the_floor(self):
        for avx, sse42, want in ((True, True, "avx"), (False, True, "none"), (False, False, "unsupported")):
            with cpu(avx, sse42):
                self.assertEqual(setup.cpu_floor(False), want)

    def test_env_asks_for_a_floor_build_on_any_cpu(self):
        for v in ("avx", "none", "AVX"):
            with mock.patch.dict(os.environ, {"STRATA_ISA_FLOOR": v}):
                self.assertEqual(setup.cpu_floor(True), v.lower())
        with mock.patch.dict(os.environ, {"STRATA_ISA_FLOOR": "bogus"}):
            self.assertEqual(setup.cpu_floor(True), "")


class DefsTest(unittest.TestCase):
    def test_defs_and_fresh_configure(self):
        with tempfile.TemporaryDirectory() as d:
            b = Path(d)
            cache = b / "CMakeCache.txt"
            self.assertEqual(setup.isa_floor_defs("", b, {}), [])            # the normal build: nothing added
            cache.write_text("x")
            self.assertEqual(setup.isa_floor_defs("avx", b, {"isa_floor": "avx"}), ["-DSTRATA_ISA_FLOOR=avx"])
            self.assertTrue(cache.exists())                                  # same floor: the folder is kept
            self.assertEqual(setup.isa_floor_defs("none", b, {"isa_floor": "avx"}), ["-DSTRATA_ISA_FLOOR=none"])
            self.assertFalse(cache.exists())                                 # another floor: configured afresh
            cache.write_text("x")
            self.assertEqual(setup.isa_floor_defs("", b, {"isa_floor": "none"}), [])
            self.assertFalse(cache.exists())                                 # back to the normal build
            cache.write_text("x")
            setup.isa_floor_defs("", b, {})
            self.assertTrue(cache.exists())                                  # the normal build's folder untouched


class McpTest(unittest.TestCase):
    def test_no_avx2_is_a_note_not_a_refusal(self):
        import strata_mcp as M
        s = M.Strata(ROOT)
        gpu = [{"index": 0, "name": "x", "vram_gb": 24.0, "usable": True, "vendor": "nvidia"}]
        r = s.recommend({"ram_gb": 64, "gpus": gpu, "cpu": {"avx2": False}})
        self.assertIsNotNone(r["model"])
        self.assertTrue(any("no AVX2" in n and "EXPERIMENTAL" in n for n in r["notes"]))


if __name__ == "__main__":
    unittest.main()
