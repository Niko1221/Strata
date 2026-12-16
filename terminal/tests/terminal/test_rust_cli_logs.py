"""When the Rust front end is built, `logs --output json` agrees with the Python CLI."""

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
    "activity": {
        "available": True, "last_seq": 2,
        "events": [
            {"seq": 1, "at": 1.0, "request_id": "abcdef012345", "event": "queued", "outcome": None},
            {"seq": 2, "at": 2.0, "request_id": "abcdef012345", "event": "finished", "outcome": "stop"},
        ],
    },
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


class Logs(unittest.TestCase):
    def setUp(self):
        self.exe = binary()
        if self.exe is None:
            self.skipTest("the Rust front end is not built in this checkout")
        self.temp = tempfile.TemporaryDirectory(prefix="strata-rust-logs-")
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

    def test_one_shot_json_matches_python(self):
        with serve() as (url, _state):
            for argv in (("logs", "--url", url, "--json"),
                         ("logs", "--url", url, "--output", "json"),
                         ("logs", "--url", url, "--json", "--quiet")):
                native, python = self.run_both(*argv)
                self.assertEqual(native.returncode, python.returncode, native.stderr)
                self.assertEqual(json.loads(native.stdout), json.loads(python.stdout), argv)
            record = json.loads(native.stdout)
            self.assertEqual(record["source"], "runtime_activity")
            self.assertEqual(record["retained"], 2)
            self.assertEqual(record["last_seq"], 2)
            self.assertEqual(record["instance_id"], "inst")

    def test_environment_url_works(self):
        with serve() as (url, _state):
            native, python = self.run_both("logs", "--json", env_extra={"STRATA_URL": url})
            self.assertEqual(native.returncode, python.returncode, native.stderr)
            self.assertEqual(json.loads(native.stdout), json.loads(python.stdout))

    def test_follow_and_jsonl_rules_match_python(self):
        for extra in (("--json", "--follow"), ("--follow", "--output", "json"),
                      ("--output", "jsonl"), ("--json", "--output", "jsonl")):
            argv = ("logs", "--url", "http://127.0.0.1:1", *extra)
            native, python = self.run_both(*argv)
            self.assertEqual(native.returncode, python.returncode, argv)
            self.assertEqual(native.returncode, 2, argv)
            self.assertEqual(json.loads(native.stdout), json.loads(python.stdout), argv)

    def test_source_interval_and_unavailable_activity_match_python(self):
        with serve() as (url, state):
            native, python = self.run_both("logs", "--url", url, "--json", "--source", "harness")
            self.assertEqual(native.returncode, python.returncode)
            self.assertEqual(native.returncode, 5)
            self.assertEqual(json.loads(native.stdout), json.loads(python.stdout))

            native, python = self.run_both("logs", "--url", url, "--json", "--interval", "0.1")
            self.assertEqual(native.returncode, python.returncode)
            self.assertEqual(native.returncode, 2)
            self.assertEqual(json.loads(native.stdout), json.loads(python.stdout))

            state["body"] = json.dumps({"schema_version": 1, "source": "server"}).encode()
            native, python = self.run_both("logs", "--url", url, "--json")
            self.assertEqual(native.returncode, python.returncode)
            self.assertEqual(native.returncode, 5)
            self.assertEqual(json.loads(native.stdout), json.loads(python.stdout))


if __name__ == "__main__":
    unittest.main()
