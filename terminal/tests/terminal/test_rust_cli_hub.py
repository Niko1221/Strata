"""The native hub download selects the same files as the Python reference, including --merged."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CRATE = ROOT / "crates" / "strata-cli"

FILES = [
    {"path": "model-Q8_0.gguf", "size": 10, "lfs": {"oid": "a" * 64, "size": 10}, "type": "file"},
    {"path": "model-lora-F16.gguf", "size": 3, "lfs": {"oid": "b" * 64, "size": 3}, "type": "file"},
    {"path": "adapter/adapter.gguf", "size": 4, "lfs": {"oid": "c" * 64, "size": 4}, "type": "file"},
    {"path": "mmproj-model.gguf", "size": 2, "lfs": {"oid": "d" * 64, "size": 2}, "type": "file"},
]


def binary() -> Path | None:
    explicit = os.environ.get("STRATA_RUST_CLI_BIN")
    candidates = [Path(explicit)] if explicit else []
    candidates += [CRATE / "target" / "release" / ("strata.exe" if os.name == "nt" else "strata"),
                   CRATE / "target" / "debug" / ("strata.exe" if os.name == "nt" else "strata")]
    return next((p for p in candidates if p.is_file()), None)


class _Tree(BaseHTTPRequestHandler):
    def do_GET(self):  # noqa: N802 - http.server's name
        if "/api/models/" in self.path and "/tree/" in self.path:
            body = json.dumps(FILES).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        else:
            self.send_response(404)
            self.end_headers()

    def log_message(self, *args):
        pass


class HubDownload(unittest.TestCase):
    def setUp(self):
        self.exe = binary()
        if self.exe is None:
            self.skipTest("the Rust front end is not built in this checkout")
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), _Tree)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.addCleanup(self.server.shutdown)
        self.temp = tempfile.TemporaryDirectory(prefix="strata-hub-")
        self.addCleanup(self.temp.cleanup)
        self.env = {**os.environ, "PYTHONNOUSERSITE": "1", "PYTHONUTF8": "1", "STRATA_PYTHON": sys.executable,
                    "STRATA_HF_ENDPOINT": f"http://127.0.0.1:{self.server.server_port}"}
        for key in ("PYTHONHOME", "PYTHONPATH"):
            self.env.pop(key, None)

    def test_merged_dry_run_matches_python(self):
        native = subprocess.run([str(self.exe), "hub", "download", "org/repo", "--merged", "--dry-run"],
                                capture_output=True, text=True, timeout=30,
                                env={**self.env, "STRATA_CLI_PYTHON": "off"}, cwd=self.temp.name)
        python = subprocess.run([sys.executable, str(ROOT / "strata.py"), "hub", "download", "org/repo",
                                 "--merged", "--dry-run"], capture_output=True, text=True, timeout=30,
                                env=self.env, cwd=self.temp.name)
        self.assertEqual(native.returncode, python.returncode, native.stderr)
        self.assertEqual(native.stdout, python.stdout)
        self.assertIn("model-Q8_0.gguf", native.stdout)
        self.assertIn("mmproj-model.gguf", native.stdout)
        self.assertNotIn("lora", native.stdout)
        self.assertNotIn("adapter/", native.stdout)


if __name__ == "__main__":
    unittest.main()
