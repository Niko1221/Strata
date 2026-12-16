"""When the Rust front end is built, `monitor --once --output json` agrees with the Python CLI."""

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
    "schema_version": 1,
    "source": "server",
    "sampled_at": 10.0,
    "instance": {"id": "inst", "boot_time": 1, "server": "srv", "state": "ready"},
    "model": {"id": "model", "loaded": True, "context": 32768},
    "work": {"slots_effective": 1, "slots": [{"slot": 0, "state": "idle"}], "active": 0},
    "rates": {"answer_tok_s": 1.0, "prefill_tok_s": 2.0},
    "topology": {"mode": "split", "resolved": True, "stages": []},
    "devices": [],
    "activity": {"available": True, "last_seq": 2, "events": [
        {"seq": 1, "at": 1.0, "request_id": "abcdef012345", "event": "queued", "outcome": None},
        {"seq": 2, "at": 2.0, "request_id": "abcdef012345", "event": "finished", "outcome": "stop"},
    ]},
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


class Monitor(unittest.TestCase):
    def setUp(self):
        self.exe = binary()
        if self.exe is None:
            self.skipTest("the Rust front end is not built in this checkout")
        self.temp = tempfile.TemporaryDirectory(prefix="strata-rust-monitor-")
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

    def test_once_json_matches_python_with_flags(self):
        with serve() as (url, _state):
            commands = (
                ("monitor", "--once", "--url", url, "--json"),
                ("monitor", "--once", "--output", "json", "--url", url, "--theme", "dark",
                 "--color", "never", "--glyphs", "ascii", "--interval", "0.6", "--requests", "7"),
                ("monitor", "--once", "--json", "--quiet", "--url", url),
            )
            for argv in commands:
                native, python = self.run_both(*argv)
                self.assertEqual(native.returncode, python.returncode, native.stderr)
                self.assertEqual(json.loads(native.stdout), json.loads(python.stdout), argv)

    def test_environment_url_works(self):
        with serve() as (url, _state):
            native, python = self.run_both("monitor", "--once", "--json", env_extra={"STRATA_URL": url})
            self.assertEqual(native.returncode, python.returncode, native.stderr)
            self.assertEqual(json.loads(native.stdout), json.loads(python.stdout))

    def test_json_requires_once_like_python(self):
        native, python = self.run_both("monitor", "--json", "--url", "http://127.0.0.1:1")
        self.assertEqual(native.returncode, python.returncode)
        self.assertEqual(native.returncode, 2)
        self.assertEqual(json.loads(native.stdout), json.loads(python.stdout))

    def test_interval_and_requests_validation_matches_python(self):
        for extra in (("--interval", "0.4"), ("--interval", "31"), ("--requests", "0"), ("--requests", "51")):
            argv = ("monitor", "--once", "--json", "--url", "http://127.0.0.1:1", *extra)
            native, python = self.run_both(*argv)
            self.assertEqual(native.returncode, python.returncode, argv)
            self.assertEqual(native.returncode, 2, argv)
            self.assertEqual(json.loads(native.stdout), json.loads(python.stdout), argv)


if __name__ == "__main__":
    unittest.main()
