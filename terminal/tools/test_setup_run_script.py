"""The Windows run-<model>.bat carries a UTF-8 BOM (#7230): cmd.exe reads a batch file in the OEM code page (cp866 on a
Russian PC) unless a BOM says UTF-8, so an install path with non-ASCII letters turned into mojibake and `cd /d` could
not find the folder. The .sh keeps no BOM: one would break its shebang.

    python -m unittest tools.test_setup_run_script -v
"""
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import setup                                        # noqa: E402

BOM = b"\xef\xbb\xbf"


class RunScript(unittest.TestCase):
    def write(self, root: Path):
        return setup.write_run_script("IQ3_S", root / "strata-iq3_s.json", 8080, open_browser=False)

    def test_the_windows_batch_file_carries_a_utf8_bom_and_the_path_survives(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            install = root / "Инсталяторы" / "Strata-portable" / "terminal"       # the issue's path shape
            install.mkdir(parents=True)
            with mock.patch.object(setup, "WIN", True), mock.patch.object(setup, "ROOT", install), \
                    mock.patch.object(setup, "home", return_value=root):
                script = self.write(root)
            self.assertEqual(script.name, "run-iq3_s.bat")
            raw = script.read_bytes()
            self.assertTrue(raw.startswith(BOM), "cmd.exe needs the BOM to read the batch file as UTF-8 (#7230)")
            text = raw.decode("utf-8-sig")
            self.assertIn('cd /d "' + str(install) + '"', text, "the install path survives as UTF-8")
            self.assertIn("@echo off", text)
            self.assertIn("if errorlevel 1 pause", text)
            self.assertNotIn("\r\r\n", text)                                      # #1939: the bytes carry single \\r\\n only

    def test_the_shell_script_keeps_no_bom(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            with mock.patch.object(setup, "WIN", False), mock.patch.object(setup, "ROOT", root), \
                    mock.patch.object(setup, "home", return_value=root):
                script = self.write(root)
            self.assertEqual(script.name, "run-iq3_s.sh")
            raw = script.read_bytes()
            self.assertFalse(raw.startswith(BOM), "a BOM would break the shebang")
            self.assertTrue(raw.startswith(b"#!/bin/sh"))


if __name__ == "__main__":
    unittest.main()
