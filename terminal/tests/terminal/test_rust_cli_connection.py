"""When the Rust front end is built, `connection list|show` agrees with the Python CLI and the records it reads."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from strata_cli import connections

ROOT = Path(__file__).resolve().parents[2]
CRATE = ROOT / "crates" / "strata-cli"


def binary() -> Path | None:
    explicit = os.environ.get("STRATA_RUST_CLI_BIN")
    candidates = [Path(explicit)] if explicit else []
    candidates += [CRATE / "target" / "release" / ("strata.exe" if os.name == "nt" else "strata"),
                   CRATE / "target" / "debug" / ("strata.exe" if os.name == "nt" else "strata")]
    return next((p for p in candidates if p.is_file()), None)


class Connection(unittest.TestCase):
    def setUp(self):
        self.exe = binary()
        if self.exe is None:
            self.skipTest("the Rust front end is not built in this checkout")
        self.temp = tempfile.TemporaryDirectory(prefix="strata-rust-connections-")
        self.addCleanup(self.temp.cleanup)
        self.directory = Path(self.temp.name) / "connections"
        self.env = {**os.environ, "STRATA_CONNECTION_DIR": str(self.directory), "PYTHONNOUSERSITE": "1",
                    "PYTHONUTF8": "1", "STRATA_PYTHON": sys.executable}
        for key in ("PYTHONHOME", "PYTHONPATH"):
            self.env.pop(key, None)
        with mock.patch.dict(os.environ, {"STRATA_CONNECTION_DIR": str(self.directory)}):
            connections.create("edge", "https://Example.COM:443", prefix="/proxy/strata", credential_env="STRATA_READ_KEY")
            connections.create("local", "http://127.0.0.1:8095")

    def run_both(self, *argv):
        native = subprocess.run([str(self.exe), *argv], capture_output=True, text=True, timeout=120, env=self.env)
        python = subprocess.run([sys.executable, str(ROOT / "strata.py"), *argv], capture_output=True, text=True, timeout=120,
                                env=self.env, cwd=str(ROOT.parent))
        return native, python

    def test_list_and_show_machine_records_match(self):
        for argv in (("connection", "list", "--output", "json"),
                     ("connection", "show", "edge", "--json"),
                     ("connection", "list", "--json", "--quiet")):
            native, python = self.run_both(*argv)
            self.assertEqual(native.returncode, python.returncode, native.stderr)
            self.assertEqual(json.loads(native.stdout), json.loads(python.stdout), argv)

    def test_human_records_are_the_same_json_without_the_envelope(self):
        for argv in (("connection", "list"), ("connection", "show", "edge")):
            native, python = self.run_both(*argv)
            self.assertEqual(native.returncode, python.returncode, native.stderr)
            self.assertEqual(json.loads(native.stdout), json.loads(python.stdout), argv)


    def test_create_writes_the_same_bytes_and_revision_as_python(self):
        with tempfile.TemporaryDirectory(prefix="strata-rust-create-") as tmp:
            root = Path(tmp)
            envs = []
            for tool in ("native", "python"):
                directory = root / tool / "connections"
                envs.append({**self.env, "STRATA_CONNECTION_DIR": str(directory)})
            argv = ("connection", "create", "edge", "--url", "https://Example.COM:443",
                    "--prefix", "/proxy/strata", "--credential-env", "STRATA_READ_KEY", "--json")
            native = subprocess.run([str(self.exe), *argv], capture_output=True, text=True, timeout=120, env=envs[0])
            python = subprocess.run([sys.executable, str(ROOT / "strata.py"), *argv], capture_output=True, text=True,
                                    timeout=120, env=envs[1], cwd=str(ROOT.parent))
            self.assertEqual(native.returncode, python.returncode, native.stderr)
            self.assertEqual(json.loads(native.stdout), json.loads(python.stdout))
            self.assertEqual((root / "native" / "connections" / "edge.json").read_bytes(),
                             (root / "python" / "connections" / "edge.json").read_bytes())

    def test_create_of_an_existing_name_is_refused_with_code_2(self):
        argv = ("connection", "create", "edge", "--url", "https://example.com", "--json")
        native = subprocess.run([str(self.exe), *argv], capture_output=True, text=True, timeout=120, env=self.env)
        python = subprocess.run([sys.executable, str(ROOT / "strata.py"), *argv], capture_output=True, text=True,
                                timeout=120, env=self.env, cwd=str(ROOT.parent))
        self.assertEqual(native.returncode, python.returncode)
        self.assertEqual(json.loads(native.stdout)["error"]["code"], 2)


    def test_set_plan_and_save_match_python(self):
        with tempfile.TemporaryDirectory(prefix="strata-rust-set-") as tmp:
            root = Path(tmp)
            envs = []
            for tool in ("native", "python"):
                directory = root / tool / "connections"
                with mock.patch.dict(os.environ, {"STRATA_CONNECTION_DIR": str(directory)}):
                    connections.create("edge", "https://example.com:443", prefix="/old", credential_env="KEY")
                envs.append({**self.env, "STRATA_CONNECTION_DIR": str(directory)})
            revision = "0" * 16
            with mock.patch.dict(os.environ, {"STRATA_CONNECTION_DIR": str(root / "python" / "connections")}):
                revision = connections.load("edge")[1]
            for extra, expected_file_change in ((("--plan", "--if-revision", revision), False),
                                                (("--if-revision", revision), True)):
                argv = ("connection", "set", "edge", "prefix=/new", *extra, "--json")
                native = subprocess.run([str(self.exe), *argv], capture_output=True, text=True, timeout=120, env=envs[0])
                python = subprocess.run([sys.executable, str(ROOT / "strata.py"), *argv], capture_output=True, text=True,
                                        timeout=120, env=envs[1], cwd=str(ROOT.parent))
                self.assertEqual(native.returncode, python.returncode, native.stderr)
                self.assertEqual(json.loads(native.stdout), json.loads(python.stdout))
                before = (root / "native" / "connections" / "edge.json").read_bytes()
                after = (root / "python" / "connections" / "edge.json").read_bytes()
                self.assertEqual(before, after)
                if not expected_file_change:
                    self.assertNotIn(b"/new", before)
                else:
                    self.assertIn(b"/new", before)
                    revision = json.loads(native.stdout)["revision"]

    def test_a_stale_revision_is_refused_with_code_6_and_changes_nothing(self):
        record = self.directory / "edge.json"
        before = record.read_bytes()
        argv = ("connection", "set", "edge", "prefix=/new", "--if-revision", "0" * 16, "--json")
        native = subprocess.run([str(self.exe), *argv], capture_output=True, text=True, timeout=120, env=self.env)
        python = subprocess.run([sys.executable, str(ROOT / "strata.py"), *argv], capture_output=True, text=True,
                                timeout=120, env=self.env, cwd=str(ROOT.parent))
        self.assertEqual(native.returncode, python.returncode)
        self.assertEqual(json.loads(native.stdout)["error"]["code"], 6)
        self.assertEqual(record.read_bytes(), before)

    def test_an_invalid_assignment_is_refused_with_code_2(self):
        for assignment in ("nope", "name=x"):
            argv = ("connection", "set", "edge", assignment, "--json")
            native = subprocess.run([str(self.exe), *argv], capture_output=True, text=True, timeout=120, env=self.env)
            python = subprocess.run([sys.executable, str(ROOT / "strata.py"), *argv], capture_output=True, text=True,
                                    timeout=120, env=self.env, cwd=str(ROOT.parent))
            self.assertEqual(native.returncode, python.returncode)
            self.assertEqual(json.loads(native.stdout)["error"]["code"], 2)


    def test_config_show_origins_and_overrides_match_python(self):
        env = {**self.env, "STRATA_CONNECTION": "edge", "STRATA_URL": "https://ignored.example", "STRATA_READ_KEY": "test-secret"}
        for argv in (("config", "show", "--effective", "--output", "json"),
                     ("config", "show", "--url", "https://Other.example", "--credential-env", "OTHER_KEY",
                      "--timeout", "4.5", "--json")):
            native = subprocess.run([str(self.exe), *argv], capture_output=True, text=True, timeout=120, env=env)
            python = subprocess.run([sys.executable, str(ROOT / "strata.py"), *argv], capture_output=True, text=True,
                                    timeout=120, env=env, cwd=str(ROOT.parent))
            self.assertEqual(native.returncode, python.returncode, native.stderr)
            self.assertEqual(json.loads(native.stdout), json.loads(python.stdout), argv)
            self.assertNotIn("test-secret", native.stdout)
        effective = json.loads(subprocess.run([str(self.exe), "config", "show", "--output", "json"], capture_output=True,
                                              text=True, timeout=120, env=env).stdout)["effective"]
        self.assertEqual(effective["origins"]["url"], "connection")
        self.assertEqual(effective["base_url"], "https://example.com:443/proxy/strata")
        self.assertTrue(effective["credential_present"])

    def test_config_errors_match_python(self):
        for argv in (("config", "show", "--url", "https://other.example", "--connection", "edge", "--json"),
                     ("config", "show", "--connection", "missing", "--json"),
                     ("config", "show", "--timeout", "0", "--json")):
            native = subprocess.run([str(self.exe), *argv], capture_output=True, text=True, timeout=120, env=self.env)
            python = subprocess.run([sys.executable, str(ROOT / "strata.py"), *argv], capture_output=True, text=True,
                                    timeout=120, env=self.env, cwd=str(ROOT.parent))
            self.assertEqual(native.returncode, python.returncode, argv)
            self.assertEqual(json.loads(native.stdout)["error"]["code"], json.loads(python.stdout)["error"]["code"], argv)

    def test_a_missing_connection_and_an_unreadable_file_keep_the_python_codes(self):
        native, python = self.run_both("connection", "show", "missing", "--json")
        self.assertEqual(native.returncode, python.returncode)
        self.assertEqual(json.loads(native.stdout)["error"]["code"], 5)
        (self.directory / "bad.json").write_text("not json", encoding="utf-8")
        native, python = self.run_both("connection", "show", "bad", "--json")
        self.assertEqual(native.returncode, python.returncode)
        self.assertEqual(json.loads(native.stdout)["error"]["code"], 5)

    def test_a_drifted_mode_is_repaired_as_python_does(self):
        record = self.directory / "edge.json"
        record.chmod(0o644)
        done = subprocess.run([str(self.exe), "connection", "show", "edge", "--json"], capture_output=True, text=True,
                              timeout=120, env=self.env)
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertEqual(record.stat().st_mode & 0o077, 0)


if __name__ == "__main__":
    unittest.main()
