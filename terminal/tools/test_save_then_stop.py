"""tools/test_save_then_stop.py - save_then_stop replays each conversation, waits for SAVED, and only then stops.

A fake server stands in for the engine: it answers /health, /v1/chat/completions and /slots/{i}?action=save, and records
the order of the calls, so the test can check that the stop command ran last and never ran when a save failed.
"""
import json
import os
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from tools import save_then_stop


class FakeEngine:
    def __init__(self, save_answer="SAVED"):
        self.calls = []
        self.save_answer = save_answer
        self.saved_names = []


def start(fake):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, code, body):
            data = body.encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            fake.calls.append(("GET", self.path))
            if self.path == "/health":
                self._send(200, "ok")
            else:
                self._send(404, "no")

        def do_POST(self):
            n = int(self.headers.get("Content-Length", 0))
            body = self.rfile.read(n)
            fake.calls.append(("POST", self.path, body))
            if self.path == "/v1/chat/completions":
                self._send(200, json.dumps({"ok": True}))
            elif "?action=save" in self.path:
                name = json.loads(body)["filename"]
                fake.saved_names.append(name)
                self._send(200, fake.save_answer)
            else:
                self._send(404, "no")

    srv = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


def write_list(tmp_path, entries):
    p = tmp_path / "sessions.txt"
    lines = ["# name|request"]
    for name, req in entries:
        lines.append(f"{name}|{req}")
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return p


def write_req(tmp_path, name, body=None):
    p = tmp_path / f"{name}.json"
    p.write_text(json.dumps(body or {"prompt": [1, 2, 3], "max_new": 4}), encoding="utf-8")
    return p


def test_saves_every_conversation_then_stops(tmp_path):
    fake = FakeEngine()
    srv = start(fake)
    try:
        url = f"http://127.0.0.1:{srv.server_address[1]}"
        lst = write_list(tmp_path, [
            ("x", str(write_req(tmp_path, "x"))),
            ("y", str(write_req(tmp_path, "y"))),
        ])
        marker = tmp_path / "stopped"
        rc = save_then_stop.main(["--list", str(lst), "--url", url,
                                  "--stop", f'python3 -c "open(r\'{marker}\', \'w\').close()"'])
        assert rc == 0
        assert fake.saved_names == ["x", "y"]
        assert marker.exists(), "the stop command did not run"
        # every save came after its own replay
        posts = [c for c in fake.calls if c[0] == "POST"]
        assert posts[0][1] == "/v1/chat/completions" and "action=save" in posts[1][1]
        assert posts[2][1] == "/v1/chat/completions" and "action=save" in posts[3][1]
    finally:
        srv.shutdown()


def test_a_failed_save_stops_nothing(tmp_path):
    fake = FakeEngine(save_answer="ERR no room")
    srv = start(fake)
    try:
        url = f"http://127.0.0.1:{srv.server_address[1]}"
        lst = write_list(tmp_path, [("x", str(write_req(tmp_path, "x")))])
        marker = tmp_path / "stopped"
        rc = save_then_stop.main(["--list", str(lst), "--url", url,
                                  "--stop", f'python3 -c "open(r\'{marker}\', \'w\').close()"'])
        assert rc == 1
        assert not marker.exists(), "nothing may be stopped after a failed save"
    finally:
        srv.shutdown()


def test_unreachable_server_is_a_usage_error(tmp_path):
    lst = write_list(tmp_path, [("x", str(write_req(tmp_path, "x")))])
    rc = save_then_stop.main(["--list", str(lst), "--url", "http://127.0.0.1:1"])
    assert rc == 2


def test_dry_run_changes_nothing(tmp_path, capsys):
    lst = write_list(tmp_path, [("x", str(write_req(tmp_path, "x")))])
    rc = save_then_stop.main(["--list", str(lst), "--dry-run", "--stop", "false"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "would save x" in out and "would then run: false" in out