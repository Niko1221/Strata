"""When the Rust front end is built, `models list --served --json` agrees with the Python CLI."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import threading
import unittest
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CRATE = ROOT / "crates" / "strata-cli"

SNAPSHOT = {
    "schema_version": 1, "source": "server",
    "instance": {"id": "inst"},
    "model": {"id": "model-x", "loaded": True},
}


def binary() -> Path | None:
    explicit = os.environ.get("STRATA_RUST_CLI_BIN")
    candidates = [Path(explicit)] if explicit else []
    candidates += [CRATE / "target" / "release" / ("strata.exe" if os.name == "nt" else "strata"),
                   CRATE / "target" / "debug" / ("strata.exe" if os.name == "nt" else "strata")]
    return next((p for p in candidates if p.is_file()), None)


@contextmanager
def serve():
    state = {"body": json.dumps(SNAPSHOT).encode()}

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(state["body"])))
            self.end_headers()
            self.wfile.write(state["body"])

        def log_message(self, *_args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}", state
    finally:
        server.shutdown()
        server.server_close()


class Models(unittest.TestCase):
    def setUp(self):
        self.exe = binary()
        if self.exe is None:
            self.skipTest("the Rust front end is not built in this checkout")
        self.temp = tempfile.TemporaryDirectory(prefix="strata-rust-models-")
        self.addCleanup(self.temp.cleanup)
        self.env = {**os.environ, "PYTHONNOUSERSITE": "1", "PYTHONUTF8": "1", "STRATA_PYTHON": sys.executable,
                    "STRATA_CLI_PYTHON": "off"}
        for key in ("PYTHONHOME", "PYTHONPATH", "STRATA_URL", "STRATA_CONNECTION", "STRATA_PROFILE_DIR",
                    "STRATA_CONNECTION_DIR", "STRATA_API_KEY"):
            self.env.pop(key, None)

    def run_both(self, *argv, env_extra=None):
        env = {**self.env, **(env_extra or {})}
        native = subprocess.run([str(self.exe), *argv], capture_output=True, text=True, timeout=30,
                                env=env, cwd=self.temp.name)
        python = subprocess.run([sys.executable, str(ROOT / "strata.py"), *argv], capture_output=True, text=True,
                                timeout=30, env=env, cwd=self.temp.name)
        return native, python

    def test_served_model_matches_python(self):
        with serve() as (url, _state):
            for argv in (("models", "list", "--served", "--url", url, "--json"),
                         ("models", "list", "--served", "--url", url, "--output", "json"),
                         ("models", "list", "--served", "--url", url, "--json", "--quiet")):
                native, python = self.run_both(*argv)
                self.assertEqual(native.returncode, python.returncode, native.stderr)
                self.assertEqual(json.loads(native.stdout), json.loads(python.stdout), argv)
            payload = json.loads(native.stdout)
            self.assertEqual(payload["model_count"], 1)
            self.assertEqual(payload["models"][0]["id"], "model-x")
            self.assertEqual(payload["models"][0]["instance_id"], "inst")
            self.assertEqual(payload["server"], url)

    def test_unloaded_and_environment_url(self):
        with serve() as (url, state):
            state["body"] = json.dumps({"schema_version": 1, "source": "server", "instance": {"id": "inst"},
                                        "model": {"id": "", "loaded": False}}).encode()
            native, python = self.run_both("models", "list", "--served", "--json",
                                           env_extra={"STRATA_URL": url})
            self.assertEqual(native.returncode, python.returncode, native.stderr)
            self.assertEqual(json.loads(native.stdout), json.loads(python.stdout))
            self.assertEqual(json.loads(native.stdout)["model_count"], 0)

    def test_install_dir_with_served_matches_python(self):
        native, python = self.run_both("models", "list", "--served", "--install-dir", "/tmp", "--json")
        self.assertEqual(native.returncode, python.returncode)
        self.assertEqual(native.returncode, 2)
        self.assertEqual(json.loads(native.stdout), json.loads(python.stdout))


if __name__ == "__main__":
    unittest.main()
