#!/usr/bin/env python3
"""Focused packaging & CLI tests for terminal/tools/vision (#11129)."""
from __future__ import annotations

import re
import unittest
from pathlib import Path

VISION_DIR = Path(__file__).resolve().parent
VISION_CMAKE = VISION_DIR / "CMakeLists.txt"
VISION_CPP = VISION_DIR / "strata_vision.cpp"


class TestVisionWindowsHipDelayload(unittest.TestCase):
    def test_windows_hip_delayloads_hipblas_and_hipblaslt(self):
        text = VISION_CMAKE.read_text(encoding="utf-8")
        m = re.search(r"if\(WIN32 AND STRATA_VISION_HIP\)(.*?)endif\(\)", text, re.S)
        # Note: nested if(TARGET ...) inside WIN32 AND STRATA_VISION_HIP — grab full outer block cleanly.
        start = text.index("if(WIN32 AND STRATA_VISION_HIP)")
        block = text[start:start + 900]
        self.assertIn("delayimp", block)
        self.assertIn("/DELAYLOAD:hipblas.dll", block)
        self.assertIn("/DELAYLOAD:libhipblaslt.dll", block)
        self.assertIn("/DELAYLOAD:rocblas.dll", block)

    def test_cli_supports_help_flag(self):
        text = VISION_CPP.read_text(encoding="utf-8")
        self.assertIn('a == "--help"', text)
        self.assertIn('a == "-h"', text)


if __name__ == "__main__":
    unittest.main(verbosity=2)
