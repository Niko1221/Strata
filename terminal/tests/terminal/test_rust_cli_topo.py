"""When the Rust front end is built, `topo` agrees with the Python CLI and the fake engine probe it runs."""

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

FAKE = '''#!/usr/bin/env python3
import json, os, sys, time
if os.environ.get("FAKE_SLEEP"):
    time.sleep(float(os.environ["FAKE_SLEEP"]))
if os.environ.get("FAKE_FAIL"):
    print("CUDA error: unknown", file=sys.stderr)
    print("strata-topo: boom", file=sys.stderr)
    raise SystemExit(1)
if os.environ.get("FAKE_BAD"):
    print("not json")
    raise SystemExit(0)
print(json.dumps({
    "schema_version": 1,
    "devices": [],
    "args": sys.argv[1:],
    "quiet": os.environ.get("GGML_NO_BACKTRACE"),
}))
raise SystemExit(int(os.environ.get("FAKE_EXIT", "0")))
'''


def binary() -> Path | None:
    explicit = os.environ.get("STRATA_RUST_CLI_BIN")
    candidates = [Path(explicit)] if explicit else []
    candidates += [CRATE / "target" / "release" / ("strata.exe" if os.name == "nt" else "strata"),
                   CRATE / "target" / "debug" / ("strata.exe" if os.name == "nt" else "strata")]
    return next((p for p in candidates if p.is_file()), None)


class Topo(unittest.TestCase):
    def setUp(self):
        self.exe = binary()
        if self.exe is None:
            self.skipTest("the Rust front end is not built in this checkout")
        if os.name == "nt":
            self.skipTest("the fake engine probe is a POSIX script")
        self.temp = tempfile.TemporaryDirectory(prefix="strata-rust-topo-")
        self.addCleanup(self.temp.cleanup)
        self.fake = Path(self.temp.name) / "strata-topo"
        self.fake.write_text(FAKE, encoding="utf-8")
        self.fake.chmod(0o755)
        self.env = {**os.environ, "PYTHONNOUSERSITE": "1", "PYTHONUTF8": "1", "STRATA_PYTHON": sys.executable,
                    "STRATA_CLI_PYTHON": "off"}
        for key in ("PYTHONHOME", "PYTHONPATH", "STRATA_TOPO_EXE", "STRATA_BACKTRACE", "GGML_NO_BACKTRACE"):
            self.env.pop(key, None)

    def run_both(self, *argv, extra=None):
        env = {**self.env, **(extra or {})}
        native = subprocess.run([str(self.exe), *argv], capture_output=True, text=True, timeout=30,
                                env=env, cwd=self.temp.name)
        python = subprocess.run([sys.executable, str(ROOT / "strata.py"), *argv], capture_output=True, text=True,
                                timeout=30, env=env, cwd=self.temp.name)
        return native, python

    def test_json_arguments_and_quiet_environment_match_python(self):
        argv = ("topo", "--json", "--exe", str(self.fake), "--no-measure", "--no-p2p", "--devices", "0,1",
                "--timeout", "30")
        native, python = self.run_both(*argv)
        self.assertEqual(native.returncode, python.returncode, native.stderr)
        self.assertEqual(json.loads(native.stdout), json.loads(python.stdout))
        data = json.loads(native.stdout)
        self.assertIs(data["ok"], True)
        self.assertEqual(data["args"], ["--json", "--no-measure", "--no-p2p", "--devices", "0,1"])
        self.assertEqual(data["quiet"], "1")
        self.assertEqual(native.stderr, python.stderr)

    def test_output_json_and_human_match_python(self):
        for argv in (("topo", "--output", "json", "--exe", str(self.fake)),
                     ("topo", "--exe", str(self.fake))):
            native, python = self.run_both(*argv)
            self.assertEqual(native.returncode, python.returncode, native.stderr)
            if "--output" in argv:
                self.assertEqual(json.loads(native.stdout), json.loads(python.stdout), argv)
            else:
                self.assertEqual(native.stdout, python.stdout, argv)
            self.assertEqual(native.stderr, python.stderr, argv)

    def test_a_no_gpu_exit_is_a_valid_answer(self):
        native, python = self.run_both("topo", "--json", "--exe", str(self.fake), extra={"FAKE_EXIT": "3"})
        self.assertEqual(native.returncode, python.returncode)
        self.assertEqual(native.returncode, 0)
        self.assertEqual(json.loads(native.stdout), json.loads(python.stdout))

    def test_failures_and_missing_program_match_python(self):
        native, python = self.run_both("topo", "--json", "--exe", str(self.fake), extra={"FAKE_FAIL": "1"})
        self.assertEqual(native.returncode, python.returncode)
        self.assertEqual(native.returncode, 5)
        self.assertEqual(json.loads(native.stdout), json.loads(python.stdout))

        missing = str(self.fake.with_name("no-such-strata-topo"))
        native, python = self.run_both("topo", "--json", "--exe", missing)
        self.assertEqual(native.returncode, python.returncode)
        self.assertEqual(native.returncode, 5)
        self.assertEqual(json.loads(native.stdout), json.loads(python.stdout))

        native, python = self.run_both("topo", "--exe", str(self.fake), extra={"FAKE_FAIL": "1"})
        self.assertEqual(native.returncode, python.returncode)
        self.assertEqual(native.stderr, python.stderr)

    def test_bad_output_and_timeout_keep_the_python_codes(self):
        native, python = self.run_both("topo", "--json", "--exe", str(self.fake), extra={"FAKE_BAD": "1"})
        self.assertEqual(native.returncode, python.returncode)
        self.assertEqual(json.loads(native.stdout)["error"]["code"], "topo_bad_output")
        self.assertEqual(json.loads(python.stdout)["error"]["code"], "topo_bad_output")

        native, python = self.run_both("topo", "--json", "--exe", str(self.fake), "--timeout", "0.2",
                                       extra={"FAKE_SLEEP": "5"})
        self.assertEqual(native.returncode, python.returncode)
        self.assertEqual(native.returncode, 5)
        self.assertEqual(json.loads(native.stdout)["error"]["code"], "topo_timeout")
        self.assertEqual(json.loads(python.stdout)["error"]["code"], "topo_timeout")

    def test_the_environment_names_the_program(self):
        native, python = self.run_both("topo", "--json", extra={"STRATA_TOPO_EXE": str(self.fake)})
        self.assertEqual(native.returncode, python.returncode, native.stderr)
        self.assertEqual(json.loads(native.stdout), json.loads(python.stdout))
        self.assertEqual(json.loads(native.stdout)["args"], ["--json"])


if __name__ == "__main__":
    unittest.main()
