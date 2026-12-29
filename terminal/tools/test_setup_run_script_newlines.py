"""run-<model>.bat is written with plain CRLF line ends: setup writes the \\r\\n itself, so text mode on Windows must not
translate them again (it made "@echo off\\r\\r\\n").  The test writes the script into a temporary folder with WIN set,
so it runs on Linux too (where the doubling cannot happen, but the line ends are still checked).

    python -m unittest tools.test_setup_run_script_newlines
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import setup  # noqa: E402
from strata_control import run_shortcuts  # noqa: E402


class RunScriptNewlines(unittest.TestCase):
    def test_bat_has_single_crlf(self):
        with tempfile.TemporaryDirectory() as d:
            with mock.patch.object(setup, "WIN", True), mock.patch.object(setup, "ROOT", Path(d)):
                script = setup.write_run_script("IQ3_XXS", Path(d) / "strata-iq3_xxs.json", 8080)
            data = script.read_bytes()
        self.assertNotIn(b"\r\r\n", data)
        self.assertTrue(data.startswith(b"@echo off\r\ntitle Strata IQ3_XXS\r\n"), data[:40])
        self.assertTrue(data.endswith(b"if errorlevel 1 pause\r\n"))


class RunScriptNonAscii(unittest.TestCase):
    """#7230: cmd.exe reads a batch file in the console's code page, so a UTF-8 path needs chcp 65001 before it."""

    def write(self, root, python=sys.executable):
        with mock.patch.object(setup, "WIN", True), mock.patch.object(setup, "ROOT", root), \
                mock.patch.object(setup, "home", return_value=root.parent), mock.patch.object(sys, "executable", str(python)):
            return setup.write_run_script("IQ3_S", root.parent / "strata-iq3_s.json", 8080, False)

    def test_chcp_only_for_a_non_ascii_path(self):
        with tempfile.TemporaryDirectory() as d:
            for name, chcp in (("plain", b""), ("Инсталяторы", b"chcp 65001 >nul\r\n"), ("árvíztűrő", b"chcp 65001 >nul\r\n")):
                with self.subTest(name):
                    data = self.write(Path(d) / name / "terminal").read_bytes()
                    self.assertTrue(data.startswith(b"@echo off\r\n" + chcp + b"title Strata IQ3_S\r\ncd /d "), data[:60])

    def test_shortcut_repair_still_knows_the_script(self):
        with tempfile.TemporaryDirectory() as d:
            for name in ("plain", "Инсталяторы"):
                with self.subTest(name):
                    old = Path(d) / name / "0.1.44"                  # a pruned Control: the folder is gone
                    script = self.write(old, old / "python" / "python.exe")
                    (old.parent / "strata-iq3_s.json").write_text("{}")
                    self.assertIsNotNone(run_shortcuts._stock_shortcut(script, old.parent))

    @unittest.skipUnless(os.name == "nt", "needs Windows cmd")
    def test_cmd_starts_the_server_from_a_non_ascii_path(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d) / "Инсталяторы árvíztűrő" / "terminal"
            (root / "serve").mkdir(parents=True)
            (root / "serve" / "server.py").write_text("import json, os, sys; print(json.dumps([os.getcwd(), sys.argv]))")
            script = self.write(root)
            # its own hidden console, set to an OEM code page: the result does not depend on this PC's, nor change it
            done = subprocess.run(f'cmd /d /c "chcp 866 >nul & "{script}""', stdin=subprocess.DEVNULL, capture_output=True,
                                  creationflags=subprocess.CREATE_NO_WINDOW, timeout=60)
            self.assertIn(b"--config", done.stdout, done.stderr)
            cwd, argv = json.loads(done.stdout)
            self.assertTrue(os.path.samefile(cwd, root))
            self.assertEqual(argv[argv.index("--config") + 1], str(root.parent / "strata-iq3_s.json"))


if __name__ == "__main__":
    unittest.main()
