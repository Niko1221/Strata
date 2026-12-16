"""When the Rust front end is built, `presets list|show` agrees with the Python CLI and the saved store it reads."""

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


class Presets(unittest.TestCase):
    def setUp(self):
        self.exe = binary()
        if self.exe is None:
            self.skipTest("the Rust front end is not built in this checkout")
        self.temp = tempfile.TemporaryDirectory(prefix="strata-rust-presets-")
        self.addCleanup(self.temp.cleanup)
        self.directory = Path(self.temp.name) / "presets"
        self.directory.mkdir()
        self.env = {**os.environ, "STRATA_PRESET_DIR": str(self.directory), "PYTHONNOUSERSITE": "1",
                    "PYTHONUTF8": "1", "STRATA_PYTHON": sys.executable, "STRATA_CLI_PYTHON": "off"}
        for key in ("PYTHONHOME", "PYTHONPATH"):
            self.env.pop(key, None)
        self.fast = "a" * 32
        self.cheap = "b" * 32
        self.other = "c" * 32
        self._write(self.fast, {
            "schema": "strata.preset/1", "id": self.fast, "name": "Fast",
            "choices": {"model": "Qwen3.8-Flash-Next", "quant": "Q4_K_XL"},
            "answers": {"class": "exact"},
            "measured": {"gain_pct": 12.5, "decode_tok_s": 42.0},
            "baseline": {"decode_tok_s": 37.0}, "created_epoch": 10,
            "created": "2026-01-01", "tuner": "auto", "slot": "x",
        })
        self._write(self.cheap, {
            "schema": "strata.preset/1", "id": self.cheap, "name": "Cheap",
            "choices": {"model": "MiniCPM5", "quant": "Q4_K_M"},
            "answers": {"class": "placement", "default_repeatable": False},
            "created_epoch": 20,
        })
        self._write(self.other, {
            "schema": "strata.preset/1", "id": self.other, "name": "Other",
            "choices": {"model": "Qwen4"},
            "answers": {"class": "nonrepeatable"},
            "measured": {"gain_pct": -3.2}, "created_epoch": 10,
        })
        (self.directory / "active.json").write_text(json.dumps({"slot1": {"active": self.cheap}}), encoding="utf-8")
        (self.directory / "bad.json").write_text("{not json", encoding="utf-8")
        self._write("d" * 32, {"schema": "something/else", "id": "d" * 32, "name": "Wrong"})
        self._write("e" * 32, {"schema": "strata.preset/1", "id": "e" * 32, "name": "Duplicate",
                               "choices": {"model": "x"}, "answers": {"class": "quality"},
                               "created_epoch": 5})
        self._write("f" * 32, {"schema": "strata.preset/1", "id": "f" * 32, "name": "Duplicate",
                               "choices": {"model": "y"}, "answers": {"class": "quality"},
                               "created_epoch": 4})

    def _write(self, pid: str, data: dict) -> None:
        (self.directory / f"{pid}.json").write_text(json.dumps(data), encoding="utf-8")

    def run_both(self, *argv):
        native = subprocess.run([str(self.exe), *argv], capture_output=True, text=True, timeout=120, env=self.env)
        python = subprocess.run([sys.executable, str(ROOT / "strata.py"), *argv], capture_output=True, text=True,
                                timeout=120, env=self.env, cwd=str(ROOT.parent))
        return native, python

    def test_list_machine_and_model_filter_match_python(self):
        for argv in (("presets", "list", "--output", "json"),
                     ("presets", "list", "--model", "minicpm", "--output", "json"),
                     ("presets", "list", "--model", "qwen", "--output", "json")):
            native, python = self.run_both(*argv)
            self.assertEqual(native.returncode, python.returncode, native.stderr)
            self.assertEqual(json.loads(native.stdout), json.loads(python.stdout), argv)

    def test_list_human_lines_match_python(self):
        native, python = self.run_both("presets", "list")
        self.assertEqual(native.returncode, python.returncode, native.stderr)
        self.assertEqual(native.stdout, python.stdout)
        self.assertEqual(native.stderr, python.stderr)

    def test_show_by_prefix_name_machine_and_human(self):
        for argv in (("presets", "show", "aaaa", "--output", "json"),
                     ("presets", "show", self.fast, "--output", "json"),
                     ("presets", "show", "aaaa"),
                     ("presets", "show", "Fast"),
                     ("presets", "show", "fast", "--output", "json")):
            native, python = self.run_both(*argv)
            self.assertEqual(native.returncode, python.returncode, native.stderr)
            self.assertEqual(json.loads(native.stdout), json.loads(python.stdout), argv)

    def test_errors_match_python(self):
        for argv in (("presets", "show", "nope"),
                     ("presets", "show", "nope", "--output", "json"),
                     ("presets", "show", "Duplicate", "--output", "json")):
            native, python = self.run_both(*argv)
            self.assertEqual(native.returncode, python.returncode, argv)
            self.assertEqual(native.returncode, 5)
            if "--output" in argv:
                self.assertEqual(json.loads(native.stdout), json.loads(python.stdout), argv)
            else:
                self.assertEqual(native.stderr, python.stderr, argv)

    def test_an_empty_store_matches_python(self):
        with tempfile.TemporaryDirectory(prefix="strata-rust-presets-empty-") as tmp:
            env = {**self.env, "STRATA_PRESET_DIR": str(Path(tmp) / "presets")}
            for argv in (("presets", "list"), ("presets", "list", "--output", "json")):
                native = subprocess.run([str(self.exe), *argv], capture_output=True, text=True, timeout=120, env=env)
                python = subprocess.run([sys.executable, str(ROOT / "strata.py"), *argv], capture_output=True, text=True,
                                        timeout=120, env=env, cwd=str(ROOT.parent))
                self.assertEqual(native.returncode, python.returncode, native.stderr)
                if "--output" in argv:
                    self.assertEqual(json.loads(native.stdout), json.loads(python.stdout), argv)
                else:
                    self.assertEqual(native.stdout, python.stdout, argv)


if __name__ == "__main__":
    unittest.main()
