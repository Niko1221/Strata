"""When the Rust front end is built, `connect` without a harness agrees with the Python CLI."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CRATE = ROOT / "crates" / "strata-cli"


def binary() -> Path | None:
    explicit = os.environ.get("STRATA_RUST_CLI_BIN")
    candidates = [Path(explicit)] if explicit else []
    candidates += [CRATE / "target" / "release" / ("strata.exe" if os.name == "nt" else "strata"),
                   CRATE / "target" / "debug" / ("strata.exe" if os.name == "nt" else "strata")]
    return next((p for p in candidates if p.is_file()), None)


class Connect(unittest.TestCase):
    def setUp(self):
        self.exe = binary()
        if self.exe is None:
            self.skipTest("the Rust front end is not built in this checkout")
        self.temp = tempfile.TemporaryDirectory(prefix="strata-rust-connect-")
        self.addCleanup(self.temp.cleanup)
        self.env = {**os.environ, "PYTHONNOUSERSITE": "1", "PYTHONUTF8": "1", "STRATA_PYTHON": sys.executable,
                    "STRATA_CLI_PYTHON": "off"}
        for key in ("PYTHONHOME", "PYTHONPATH"):
            self.env.pop(key, None)

    def run_both(self, *argv):
        native = subprocess.run([str(self.exe), *argv], capture_output=True, text=True, timeout=30,
                                env=self.env, cwd=self.temp.name)
        python = subprocess.run([sys.executable, str(ROOT / "strata.py"), *argv], capture_output=True, text=True,
                                timeout=30, env=self.env, cwd=self.temp.name)
        return native, python

    def test_list_matches_python(self):
        native, python = self.run_both("connect")
        self.assertEqual(native.returncode, python.returncode, native.stderr)
        self.assertEqual(native.stdout, python.stdout)
        self.assertEqual(native.stderr, python.stderr)
        for word in ("opencode", "codex", "claude-code", "omp", "pi", "hermes", "openclaw", "deepseek-harness"):
            self.assertIn(word, native.stdout)

    def test_list_json_matches_python(self):
        native, python = self.run_both("connect", "--output", "json")
        self.assertEqual(native.returncode, python.returncode, native.stderr)
        self.assertEqual(json.loads(native.stdout), json.loads(python.stdout))
        value = json.loads(native.stdout)
        self.assertIs(value["ok"], True)
        self.assertEqual(value["harnesses"][0]["id"], "opencode")
        self.assertEqual(value["harnesses"][-1]["id"], "deepseek-harness")


if __name__ == "__main__":
    unittest.main()
