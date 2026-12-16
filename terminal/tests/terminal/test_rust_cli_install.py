"""When the Rust front end is built, `strata install` hands setup.py the setup arguments unchanged."""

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


class Install(unittest.TestCase):
    def setUp(self):
        self.exe = binary()
        if self.exe is None:
            self.skipTest("the Rust front end is not built in this checkout")

    def run_install(self, folder: Path, *argv: str):
        env = {**os.environ, "STRATA_INSTALL_DIR": str(folder), "STRATA_PYTHON": sys.executable,
               "PYTHONNOUSERSITE": "1", "PYTHONUTF8": "1"}
        for key in ("PYTHONHOME", "PYTHONPATH"):
            env.pop(key, None)
        return subprocess.run([str(self.exe), "install", *argv], capture_output=True, text=True, timeout=120, env=env)

    def test_setup_arguments_and_cwd_reach_setup_py(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / "setup.py").write_text(
                "import json, os, sys\n"
                "print(json.dumps({'argv': sys.argv[1:], 'cwd': os.getcwd(), 'backtrace': os.environ.get('GGML_NO_BACKTRACE')}))\n",
                encoding="utf-8")
            done = self.run_install(folder, "--family", "qwen", "--update", "--", "--model", "Q2_0")
            self.assertEqual(done.returncode, 0, done.stderr)
            seen = json.loads(done.stdout.strip().splitlines()[-1])
            self.assertEqual(seen["argv"], ["--update", "--family", "qwen", "--model", "Q2_0"])
            self.assertEqual(Path(seen["cwd"]).resolve(), folder.resolve())
            self.assertEqual(seen["backtrace"], "1")

    def test_a_folder_without_setup_py_says_so_and_returns_5(self):
        with tempfile.TemporaryDirectory() as tmp:
            done = self.run_install(Path(tmp), "--yes")
            self.assertEqual(done.returncode, 5)
            self.assertIn("no installer (setup.py)", done.stderr)


if __name__ == "__main__":
    unittest.main()
