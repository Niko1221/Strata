#!/usr/bin/env python3
"""Tests of util_sample.py: the fixture selftest, and the streaming client against a local fake SSE server."""
import json
import os
import sys
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import util_sample as u  # noqa: E402


class _Sse(BaseHTTPRequestHandler):
    def do_POST(self):
        self.rfile.read(int(self.headers["Content-Length"]))
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        time.sleep(0.2)
        for i in range(5):
            self.wfile.write(("data: " + json.dumps({"choices": [{"delta": {"content": "x%d" % i}}]}) + "\n\n").encode())
            self.wfile.flush()
            time.sleep(0.05)
        self.wfile.write(b"data: [DONE]\n\n")

    def log_message(self, *a):
        pass


class UtilSampleTest(unittest.TestCase):
    def test_selftest(self):
        self.assertEqual(u.main(["selftest"]), 0)

    def test_stream_request_stamps(self):
        srv = HTTPServer(("127.0.0.1", 0), _Sse)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        try:
            r = u.stream_request("http://127.0.0.1:%d" % srv.server_port, "m", "hi", 10)
        finally:
            srv.shutdown()
        self.assertIsNone(r["error"])
        self.assertEqual(len(r["tokens"]), 5)
        self.assertGreaterEqual(r["t1"] - r["t0"], 0.19)   # the server's 0.2 s before the first piece is the "prefill"
        self.assertGreater(r["t2"], r["t1"])


if __name__ == "__main__":
    unittest.main()
