"""When the Rust front end is built, `status --json` agrees with the Python CLI on sanitized telemetry."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import threading
import unittest
from contextlib import contextmanager
from unittest import mock
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from strata_cli import connections

ROOT = Path(__file__).resolve().parents[2]
CRATE = ROOT / "crates" / "strata-cli"

TELEMETRY = {
    "schema_version": 1, "source": "server", "sampled_at": 123.5,
    "instance": {"id": "i\x1b\x7fX", "boot_time": 10, "server": "srv", "state": "ready", "extra": "drop"},
    "model": {"id": "model\x1b", "loaded": True, "context": 32768, "vision": True},
    "work": {
        "slots_requested": 4, "slots_effective": 2, "active": 1, "queued": 0, "waiting": 0, "outside_slots": 0,
        "groups": 1, "requests_omitted": 0, "max_queue": 8, "admission_limit": 4, "admission_reserved": 1,
        "admission_rejected": 0, "oldest_queue_s": 0.0, "queue_timeout_s": 30, "queue_timeouts": 0,
        "client_disconnect_cancels": 0,
        "batch_sample_windows": 10, "batch_sample_rows": 20, "batch_sample_active_rows": 5,
        "batch_sample_span_s": 1.5, "batch_sample_age_s": 0.2,
        "stage_sample_elapsed_us": 1000000, "stage_in_flight_us": [200000, 300000], "stage_sample_age_s": 0.1,
        "slots": [
            {"slot": 0, "group": 0, "replica": 0, "request_id": "req001", "state": "decoding",
             "held_tokens": 10, "prompt_tokens": 20, "prompt_read": 20, "generated": 5, "elapsed_s": 1.2,
             "tok_s": 4.0},
            {"slot": 1, "group": 0, "replica": 0, "request_id": "req002", "state": "idle",
             "held_tokens": 0, "prompt_tokens": 0, "prompt_read": 0, "generated": 0, "elapsed_s": 0.0,
             "tok_s": 0.0},
        ],
        "requests": [
            {"id": "r1", "state": "reading", "queued_at": 1.0, "admitted_at": 2.0, "slot": 0, "group": 0,
             "replica": 0, "prompt_tokens": 20, "prompt_read": 10, "generated": 0, "first_engine_token_s": 0.5}
        ],
        "replica_batches": [], "replica_stage_samples": [],
    },
    "rates": {"answer_tok_s": 10.0, "answer_window_s": 2.0, "prefill_tok_s": 100.0,
              "output_tokens_server_counter": 500},
    "topology": {
        "mode": "split", "configured_split": "2", "selected_devices": [0, 1], "replica_devices": [],
        "replica_stages": [], "resolved": True,
        "stages": [
            {"stage": 0, "layer_start": 0, "layer_end": 19, "engine_ordinal": 0, "device_index": 0},
            {"stage": 1, "layer_start": 20, "layer_end": 39, "engine_ordinal": 1, "device_index": 1},
        ],
        "source": "declared", "extra": "drop",
    },
    "devices": [{"index": 0, "name": "RTX\x1bA4000\u00a0M\u0301", "mem_used": 1.0, "mem_total": 2.0,
                 "util": 50, "temp": 60, "power": 100, "power_limit": 200, "pcie_gen": 5, "pcie_gen_max": 5,
                 "pcie_width": 8, "pcie_width_max": 16}],
    "ram": {"used": 1.0, "total": 2.0},
    "recent": [{"id": "r1", "time": 1.0, "duration_s": 1.0, "finish": "stop", "prompt_tokens": 20, "reused": 0,
                "output_tokens": 5, "prompt_ms": 10.0, "decode_ms": 20.0, "first_engine_token_s": 0.5}],
    "totals": {"since": 1.0, "requests": 2, "prompt_tokens": 20, "output_tokens": 5},
    "activity": {
        "last_seq": 2,
        "events": [
            {"seq": 1, "at": 1.0, "request_id": "abcdef012345", "event": "queued", "outcome": None},
            {"seq": 2, "at": 2.0, "request_id": "abcdef012345", "event": "finished", "outcome": "stop"},
        ],
    },
    "quality": {"request_correlation": "on", "per_device": "off"},
    "extra": "drop",
}

REPLICA = {
    "schema_version": 1, "source": "server", "sampled_at": 2,
    "work": {
        "slots_effective": 1,
        "slots": [{"slot": 0, "group": 0, "replica": 0, "request_id": "r", "state": "idle", "held_tokens": 0,
                   "prompt_tokens": 0, "prompt_read": 0, "generated": 0, "elapsed_s": 0, "tok_s": 0}],
        "replica_batches": [
            {"replica": 0, "batch_sample_windows": 2, "batch_sample_rows": 4, "batch_sample_active_rows": 2,
             "batch_sample_span_s": 1.0, "batch_sample_age_s": 0.5},
            {"replica": 1, "batch_sample_windows": 0, "batch_sample_rows": 4, "batch_sample_active_rows": 2,
             "batch_sample_span_s": 1.0, "batch_sample_age_s": 0.5},
            {"replica": 0, "batch_sample_windows": 2, "batch_sample_rows": 4, "batch_sample_active_rows": 2,
             "batch_sample_span_s": 1.0, "batch_sample_age_s": 0.5},
        ],
        "replica_stage_samples": [
            {"replica": 0, "stage_sample_elapsed_us": 1000000, "stage_in_flight_us": [100000, 200000],
             "stage_sample_age_s": 0.1},
            {"replica": 1, "stage_sample_elapsed_us": 1000000, "stage_in_flight_us": [100000, 200000, 300000],
             "stage_sample_age_s": 0.2},
            {"replica": 2, "stage_sample_elapsed_us": 1000000, "stage_in_flight_us": [100000, 200000],
             "stage_sample_age_s": 0.2},
        ],
        "batch_sample_windows": 9, "batch_sample_rows": 9, "batch_sample_active_rows": 1,
        "batch_sample_span_s": 1, "batch_sample_age_s": 1,
        "stage_sample_elapsed_us": 1000000, "stage_in_flight_us": [1, 2], "stage_sample_age_s": 1,
    },
    "topology": {
        "mode": "replicas2", "resolved": True, "selected_devices": [0, 1, 9, 1],
        "replica_devices": [
            {"replica": 0, "devices": [0, 1]}, {"replica": 1, "devices": [2]},
            {"replica": 0, "devices": [3]}, {"replica": 2, "devices": [2]},
        ],
        "replica_stages": [
            {"replica": 0, "stages": [
                {"stage": 0, "layer_start": 0, "layer_end": 9, "engine_ordinal": 0, "device_index": 0},
                {"stage": 1, "layer_start": 10, "layer_end": 19, "engine_ordinal": 1, "device_index": 2},
            ]},
            {"replica": 1, "stages": [
                {"stage": 0, "layer_start": 0, "layer_end": 9, "engine_ordinal": 0, "device_index": 2},
                {"stage": 1, "layer_start": 10, "layer_end": 19, "engine_ordinal": 1, "device_index": 2},
            ]},
        ],
        "stages": [
            {"stage": 0, "layer_start": 0, "layer_end": 9, "engine_ordinal": 0, "device_index": 0},
            {"stage": 1, "layer_start": 10, "layer_end": 19, "engine_ordinal": 1, "device_index": 1},
        ],
        "source": "declared",
    },
    "devices": [], "ram": {"used": 0, "total": 0}, "recent": [], "totals": {},
    "activity": {
        "last_seq": 5,
        "events": [
            {"seq": 1, "at": 1.0, "request_id": "abcdef012345", "event": "queued", "outcome": None},
            {"seq": 1, "at": 2.0, "request_id": "abcdef012345", "event": "queued", "outcome": None},
            {"seq": 2, "at": -1.0, "request_id": "abcdef012345", "event": "queued", "outcome": None},
            {"seq": 2, "at": 2.0, "request_id": "ABCDEF012345", "event": "queued", "outcome": None},
            {"seq": 2, "at": 2.0, "request_id": "abcdef012345", "event": "finished", "outcome": "bogus"},
            {"seq": 2, "at": 2.0, "request_id": "abcdef012345", "event": "finished", "outcome": "stop"},
        ],
    },
    "rates": {}, "quality": {},
}


def binary() -> Path | None:
    explicit = os.environ.get("STRATA_RUST_CLI_BIN")
    candidates = [Path(explicit)] if explicit else []
    candidates += [CRATE / "target" / "release" / ("strata.exe" if os.name == "nt" else "strata"),
                   CRATE / "target" / "debug" / ("strata.exe" if os.name == "nt" else "strata")]
    return next((p for p in candidates if p.is_file()), None)


@contextmanager
def serve():
    state = {"status": 200, "body": b"{}", "content_type": "application/json", "location": None, "seen": []}

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            state["seen"].append((self.path, self.headers.get("Authorization")))
            self.send_response(state["status"])
            self.send_header("Content-Type", state["content_type"])
            if state["location"] is not None:
                self.send_header("Location", state["location"])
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


class Status(unittest.TestCase):
    def setUp(self):
        self.exe = binary()
        if self.exe is None:
            self.skipTest("the Rust front end is not built in this checkout")
        self.temp = tempfile.TemporaryDirectory(prefix="strata-rust-status-")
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

    def test_telemetry_is_sanitized_like_python(self):
        with serve() as (url, state):
            state["body"] = json.dumps(TELEMETRY).encode()
            for argv in (("status", "--url", url, "--json"),
                         ("status", "--url", url, "--output", "json")):
                native, python = self.run_both(*argv)
                self.assertEqual(native.returncode, python.returncode, native.stderr)
                self.assertEqual(json.loads(native.stdout), json.loads(python.stdout), argv)
            snapshot = json.loads(native.stdout)["snapshot"]
            self.assertEqual(snapshot["quality"]["placement"], "reported")
            self.assertEqual(snapshot["quality"]["batch_window_rows"], "measured")
            self.assertEqual(snapshot["quality"]["stage_in_flight"], "measured_host_span")
            self.assertNotIn("extra", snapshot)
            self.assertEqual(snapshot["instance"]["id"], "i  X")
            self.assertEqual(snapshot["devices"][0]["name"], "RTX A4000 M\u0301")

    def test_replica_telemetry_is_sanitized_like_python(self):
        with serve() as (url, state):
            state["body"] = json.dumps(REPLICA).encode()
            native, python = self.run_both("status", "--url", url, "--json")
            self.assertEqual(native.returncode, python.returncode, native.stderr)
            self.assertEqual(json.loads(native.stdout), json.loads(python.stdout))
            snapshot = json.loads(native.stdout)["snapshot"]
            self.assertEqual(snapshot["quality"]["replica_stage_in_flight"], "measured_host_span")
            self.assertEqual(snapshot["topology"]["replica_devices"][0]["devices"], [0, 1])
            self.assertEqual(snapshot["quality"]["placement"], "unavailable")

    def test_credential_reaches_the_request_and_never_the_output(self):
        with serve() as (url, state):
            state["body"] = json.dumps({"schema_version": 1, "source": "server"}).encode()
            native, python = self.run_both("status", "--url", url, "--json", "--credential-env", "MY_KEY",
                                           env_extra={"MY_KEY": "secret"})
            self.assertEqual(native.returncode, python.returncode, native.stderr)
            self.assertEqual(json.loads(native.stdout), json.loads(python.stdout))
            self.assertNotIn("secret", native.stdout)
            self.assertEqual([header for _path, header in state["seen"]], ["Bearer secret", "Bearer secret"])

    def test_status_errors_match_python(self):
        cases = [
            (401, b"{}", "application/json", None, 4),
            (500, b"{}", "application/json", None, 3),
            (302, b"{}", "application/json", "http://127.0.0.1:1/other", 3),
            (200, b"{}", "application/json", None, 5),
            (200, b'{"schema_version": 2}', "application/json", None, 5),
            (200, b"not json", "application/json", None, 3),
            (200, b"[]", "application/json", None, 3),
            (200, b'{"schema_version": 1}', "text/plain", None, 3),
        ]
        with serve() as (url, state):
            for status, body, content_type, location, expected in cases:
                state.update(status=status, body=body, content_type=content_type, location=location)
                native, python = self.run_both("status", "--url", url, "--json")
                self.assertEqual(native.returncode, python.returncode, (status, body))
                self.assertEqual(native.returncode, expected, (status, body))
                self.assertEqual(json.loads(native.stdout), json.loads(python.stdout), (status, body))

    def test_a_saved_connection_works(self):
        with serve() as (url, state):
            state["body"] = json.dumps({"schema_version": 1, "source": "server"}).encode()
            with tempfile.TemporaryDirectory(prefix="strata-rust-status-connections-") as directory:
                with mock.patch.dict(os.environ, {"STRATA_CONNECTION_DIR": directory}):
                    connections.create("edge", url)
                native, python = self.run_both("status", "--json", env_extra={
                    "STRATA_CONNECTION_DIR": directory, "STRATA_CONNECTION": "edge"})
                self.assertEqual(native.returncode, python.returncode, native.stderr)
                self.assertEqual(json.loads(native.stdout), json.loads(python.stdout))

    def test_environment_url_and_connection_resolution_basics(self):
        with serve() as (url, state):
            state["body"] = json.dumps({"schema_version": 1, "source": "server"}).encode()
            native, python = self.run_both("status", "--json", env_extra={"STRATA_URL": url})
            self.assertEqual(native.returncode, python.returncode, native.stderr)
            self.assertEqual(json.loads(native.stdout), json.loads(python.stdout))
            native, python = self.run_both("status", "--url", url, "--connection", "missing", "--json")
            self.assertEqual(native.returncode, python.returncode)
            self.assertEqual(native.returncode, 2)
            self.assertEqual(json.loads(native.stdout), json.loads(python.stdout))


if __name__ == "__main__":
    unittest.main()
