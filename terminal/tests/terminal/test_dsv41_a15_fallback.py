"""Regression tests for strata-dsv41 A15 cautious fallback.

strip_draft_args() treated any `--engram` argv as Hy4.1-Flash, appended `--draft off`
(unsupported by strata-dsv41, exit 2), and kept DSpark flags. strata-dsv41 carries
`--engram` and `--dspark-gguf`/`--dspark`, so it must be recognized from its executable
name (POSIX or Windows paths) or `--dspark*` flags, its DSpark flags stripped in spaced
and `=` forms, `--engram` kept, and automatic DSpark loading disabled on known DeepSeek executables; Hy4.1-Flash stays unchanged.
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
TERMINAL = REPO / "terminal"
for _p in (str(TERMINAL), str(TERMINAL / "tools"), str(REPO / "tools" / "release_grid")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from serve import server  # noqa: E402

DSV41_EXE = "/opt/strata/engine/strata-dsv41"
DSV41_ARGV = [
    "--model", "/models/v.gguf",
    "--engram", "/models/e.gguf",
    "--dspark-gguf", "/models/d.gguf",
    "--parallel", "8",
]


class TestA15Dsv41Fallback(unittest.TestCase):
    def test_cautious_restart_disables_automatic_dspark_loading(self):
        for exe in (DSV41_EXE, r"C:\Program Files\Strata\strata-ds4.exe"):
            for draft in ([], ["--dspark", "none"], ["--dspark-gguf=d.gguf"], ["--dspark"]):
                with self.subTest(exe=exe, draft=draft):
                    keep = ["--engram", "e.gguf", "--parallel", "8"]
                    out = server.strip_draft_args(draft + keep, exe=exe)
                    self.assertEqual(out, keep + ["--dspark", "none"])
                    self.assertEqual(server.strip_draft_args(out, exe=exe), out)

    def test_dsv41_with_exe_strips_dspark_keeps_engram_and_no_draft(self):
        out = server.strip_draft_args(DSV41_ARGV, exe=DSV41_EXE, backend="cuda", hy4_flash=False)
        self.assertNotIn("--draft", out)
        self.assertNotIn("--dspark-gguf", out)
        self.assertNotIn("/models/d.gguf", out)
        self.assertNotIn("--spec", out)
        self.assertIn("--engram", out)
        self.assertIn("/models/e.gguf", out)
        self.assertIn("--parallel", out)
        self.assertIn("--model", out)
        self.assertEqual(out.count("--engram"), 1)

    def test_dsv41_without_exe_strips_dspark_keeps_engram_and_no_draft(self):
        out = server.strip_draft_args(DSV41_ARGV)
        self.assertNotIn("--draft", out)
        self.assertNotIn("--dspark-gguf", out)
        self.assertNotIn("/models/d.gguf", out)
        self.assertNotIn("--spec", out)
        self.assertIn("--engram", out)
        self.assertIn("/models/e.gguf", out)
        self.assertIn("--parallel", out)

    def test_dspark_value_and_equals_forms_are_stripped(self):
        args = [
            "--model", "/models/v.gguf",
            "--engram", "/models/e.gguf",
            "--dspark", "/models/d1.gguf",
            "--dspark-gguf=/models/d2.gguf",
            "--dspark=/models/d3.gguf",
            "--dspark-gguf", "/models/d4.gguf",
            "--parallel", "8",
        ]
        out = server.strip_draft_args(args, exe=DSV41_EXE)
        self.assertEqual(out[-2:], ["--dspark", "none"])
        out = out[:-2]
        self.assertNotIn("--draft", out)
        self.assertNotIn("--spec", out)
        for gone in ("--dspark", "--dspark-gguf", "/models/d1.gguf", "/models/d2.gguf",
                     "/models/d3.gguf", "/models/d4.gguf"):
            self.assertNotIn(gone, out)
        self.assertIn("--engram", out)
        self.assertIn("/models/e.gguf", out)
        self.assertIn("--parallel", out)

    def test_dspark_argument_alone_marks_dsv41_without_exe(self):
        args = [
            "--model", "/models/v.gguf",
            "--engram", "/models/e.gguf",
            "--dspark-gguf=/models/d.gguf",
            "--parallel", "8",
        ]
        out = server.strip_draft_args(args)
        self.assertNotIn("--draft", out)
        self.assertNotIn("--spec", out)
        self.assertNotIn("--dspark-gguf", out)
        self.assertIn("--engram", out)
        self.assertIn("/models/e.gguf", out)

    def test_dsv41_exe_and_ds4_exe_are_never_hy4(self):
        for exe in (
            "strata-dsv41",
            DSV41_EXE,
            "/opt/strata/engine/strata-ds4",
            r"C:\opt\strata\engine\strata-dsv41.exe",
            r"C:\opt\strata\engine\strata-ds4.exe",
        ):
            with self.subTest(exe=exe):
                out = server.strip_draft_args(["--engram", "/models/e.gguf", "--parallel", "8"], exe=exe)
                self.assertNotIn("--draft", out)
                self.assertNotIn("--spec", out)
                self.assertIn("--engram", out)

    def test_dsv41_exe_strips_equals_flags_even_without_dspark_argument(self):
        args = ["--engram", "/models/e.gguf", "--parallel", "8"]
        for exe in ("strata-dsv41.exe", r"C:\opt\strata\engine\strata-dsv41.exe"):
            with self.subTest(exe=exe):
                out = server.strip_draft_args(args + ["--dspark=off"], exe=exe)
                self.assertNotIn("--draft", out)
                self.assertNotIn("--spec", out)
                self.assertEqual(out[-2:], ["--dspark", "none"])
                self.assertNotIn("--dspark", out[:-2])
                self.assertIn("--engram", out)
                self.assertIn("/models/e.gguf", out)


class TestHy4NonRegression(unittest.TestCase):
    def test_hy4_exe_still_appends_draft_off(self):
        args = ["--native", "/m/hy4.gguf", "--engram", "/m/e.gguf", "--draft-model", "/m/dfly.gguf"]
        out = server.strip_draft_args(args, exe="/bin/strata-hy4", backend="cuda")
        self.assertEqual(out[-2:], ["--draft", "off"])
        self.assertNotIn("--draft-model", out)
        self.assertNotIn("/m/dfly.gguf", out)

    def test_hy4_flash_flag_still_appends_draft_off(self):
        out = server.strip_draft_args(["--native", "/m/hy4.gguf"], hy4_flash=True)
        self.assertEqual(out[-2:], ["--draft", "off"])

    def test_engram_alone_without_dsv41_indicator_still_hy4(self):
        out = server.strip_draft_args(["--native", "/m/hy4.gguf", "--engram", "/m/e.gguf"])
        self.assertEqual(out[-2:], ["--draft", "off"])


if __name__ == "__main__":
    unittest.main()
