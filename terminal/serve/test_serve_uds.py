"""Unit tests for opt-in POSIX Unix domain socket HTTP serving (--uds, issue #9978)."""
from __future__ import annotations

import contextlib
import errno
import io
import http.client
import json
import os
import socket
import stat
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

SERVE_DIR = Path(__file__).resolve().parent
TERMINAL_DIR = SERVE_DIR.parent
for p in (str(TERMINAL_DIR), str(TERMINAL_DIR / "tools")):
    if p not in sys.path:
        sys.path.insert(0, p)

from serve import server  # noqa: E402


class _UnixHTTPConnection(http.client.HTTPConnection):
    def __init__(self, uds_path: Path, host: str = "localhost", timeout: float = 10.0):
        super().__init__(host, timeout=timeout)
        self._uds_path = str(uds_path)

    def connect(self):
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.sock.settimeout(self.timeout)
        self.sock.connect(self._uds_path)


def _make_service(answer: str = "hello over uds") -> server.Service:
    tok = server.ByteTokenizer()
    eng = server.MockEngine(tok, "</think>\n\n" + answer)
    tpl = server.ChatTemplate(server.ROOT / "serve/chat_template.jinja")
    return server.Service(eng, tok, tpl, model_name="mock-model")


class ParseAndValidateUdsTests(unittest.TestCase):
    def test_parse_uds_mode_valid_and_invalid(self):
        self.assertEqual(server.parse_uds_mode(None), 0o600)
        self.assertEqual(server.parse_uds_mode(""), 0o600)
        self.assertEqual(server.parse_uds_mode("0600"), 0o600)
        self.assertEqual(server.parse_uds_mode("0660"), 0o660)
        self.assertEqual(server.parse_uds_mode("660"), 0o660)
        self.assertEqual(server.parse_uds_mode("0o640"), 0o640)
        self.assertEqual(server.parse_uds_mode(0o660), 0o660)
        for bad in ("0888", "abc", "-1", True, 0o1000, -1):
            with self.assertRaises(ValueError):
                server.parse_uds_mode(bad)

    def test_unsupported_platform_fails_cleanly_only_when_uds_requested(self):
        with mock.patch.object(server, "UnixServer", None), \
                mock.patch("serve.server_parts.http_api.UnixServer", None):
            with self.assertRaises(OSError):
                server.validate_uds_path("/tmp/strata-unsupported.sock")
            with self.assertRaises(OSError):
                server.serve_uds(_make_service(), "/tmp/strata-unsupported.sock")

    @unittest.skipUnless(hasattr(socket, "AF_UNIX") and server.UnixServer is not None, "AF_UNIX unavailable")
    def test_validate_rejects_relative_and_empty_paths(self):
        for bad in ("", "   ", "relative.sock", "sub/relative.sock", "/tmp/bad\x00.sock"):
            with self.assertRaises(ValueError):
                server.validate_uds_path(bad)


@unittest.skipUnless(hasattr(socket, "AF_UNIX") and server.UnixServer is not None, "AF_UNIX unavailable")
class ServeUdsTests(unittest.TestCase):
    def test_health_and_sse_chat_and_default_mode_and_cleanup(self):
        svc = _make_service("ok")
        with tempfile.TemporaryDirectory() as td:
            sock_path = Path(td) / "sub" / "strata.sock"
            uds = server.serve_uds(svc, sock_path)
            try:
                mode = stat.S_IMODE(os.lstat(sock_path).st_mode)
                self.assertEqual(mode, 0o600)

                conn = _UnixHTTPConnection(sock_path)
                try:
                    conn.request("GET", "/health")
                    r = conn.getresponse()
                    data = json.loads(r.read().decode("utf-8"))
                    self.assertEqual(r.status, 200)
                    self.assertEqual(data["status"], "ok")
                finally:
                    conn.close()

                conn2 = _UnixHTTPConnection(sock_path)
                try:
                    body = json.dumps({
                        "model": "mock-model",
                        "stream": True,
                        "messages": [{"role": "user", "content": "ping"}],
                    }).encode("utf-8")
                    conn2.request("POST", "/v1/chat/completions", body=body,
                                  headers={"Content-Type": "application/json"})
                    r2 = conn2.getresponse()
                    raw = r2.read()
                    self.assertEqual(r2.status, 200)
                    text = "".join(
                        json.loads(ln[6:])["choices"][0]["delta"].get("content", "")
                        for ln in raw.splitlines() if ln.startswith(b"data: {")
                    )
                    self.assertEqual(text, "ok")
                    self.assertIn(b"data: [DONE]\n\n", raw)
                finally:
                    conn2.close()
            finally:
                uds.shutdown()
                uds.server_close()
            self.assertFalse(sock_path.exists(), "server_close() must unlink its own socket")

    def test_custom_mode_0660(self):
        svc = _make_service()
        with tempfile.TemporaryDirectory() as td:
            sock_path = Path(td) / "group.sock"
            uds = server.serve_uds(svc, sock_path, mode=0o660)
            try:
                self.assertEqual(stat.S_IMODE(os.lstat(sock_path).st_mode), 0o660)
            finally:
                uds.shutdown()
                uds.server_close()

    def test_preserves_regular_file_symlink_dir_and_live_listener_and_cleans_stale(self):
        svc = _make_service()
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)

            reg = td_path / "regular.txt"
            reg.write_text("keep-me", encoding="utf-8")
            with self.assertRaises(OSError):
                server.serve_uds(svc, reg)
            self.assertEqual(reg.read_text(encoding="utf-8"), "keep-me")

            link = td_path / "link.sock"
            os.symlink(str(td_path / "target.sock"), link)
            with self.assertRaises(OSError):
                server.serve_uds(svc, link)
            self.assertTrue(link.is_symlink())

            sub_dir = td_path / "adir"
            sub_dir.mkdir()
            with self.assertRaises(OSError):
                server.serve_uds(svc, sub_dir)
            self.assertTrue(sub_dir.is_dir())

            # Live listener must never be unlinked or replaced
            live_path = td_path / "live.sock"
            live_uds = server.serve_uds(svc, live_path)
            try:
                with self.assertRaises(OSError) as ctx:
                    server.serve_uds(svc, live_path)
                self.assertEqual(ctx.exception.errno, errno.EADDRINUSE)
                conn = _UnixHTTPConnection(live_path)
                try:
                    conn.request("GET", "/health")
                    r = conn.getresponse()
                    r.read()
                    self.assertEqual(r.status, 200)
                finally:
                    conn.close()
            finally:
                live_uds.shutdown()
                live_uds.server_close()

            # Stale socket (bound, then closed without unlink) must be replaced cleanly
            stale_path = td_path / "stale.sock"
            s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            s.bind(str(stale_path))
            s.close()
            self.assertTrue(stat.S_ISSOCK(os.lstat(stale_path).st_mode))
            uds = server.serve_uds(svc, stale_path)
            try:
                conn = _UnixHTTPConnection(stale_path)
                try:
                    conn.request("GET", "/health")
                    r = conn.getresponse()
                    r.read()
                    self.assertEqual(r.status, 200)
                finally:
                    conn.close()
            finally:
                uds.shutdown()
                uds.server_close()
            self.assertFalse(stale_path.exists())

    def test_server_close_does_not_unlink_replaced_socket(self):
        svc = _make_service()
        with tempfile.TemporaryDirectory() as td:
            sock_path = Path(td) / "replaced.sock"
            uds = server.serve_uds(svc, sock_path)
            # Simulate external replacement with a different inode before shutdown
            os.unlink(sock_path)
            other = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            other.bind(str(sock_path))
            other_ino = os.lstat(sock_path).st_ino
            try:
                uds.shutdown()
                uds.server_close()
                self.assertTrue(sock_path.exists(), "must not unlink a socket owned by another inode")
                self.assertEqual(os.lstat(sock_path).st_ino, other_ino)
            finally:
                other.close()
                if sock_path.exists():
                    os.unlink(sock_path)

    def test_host_header_allowed_and_foreign_403_without_index_error(self):
        svc = _make_service()
        with tempfile.TemporaryDirectory() as td:
            sock_path = Path(td) / "host.sock"
            uds = server.serve_uds(svc, sock_path)
            try:
                for ok_host in ("localhost", "localhost:8080", "127.0.0.1:8080", "[::1]:8080", "unix"):
                    conn = _UnixHTTPConnection(sock_path, host=ok_host)
                    try:
                        conn.request("GET", "/health", headers={"Host": ok_host})
                        r = conn.getresponse()
                        r.read()
                        self.assertEqual(r.status, 200, f"Host {ok_host!r} should pass on UDS")
                    finally:
                        conn.close()

                conn_bad = _UnixHTTPConnection(sock_path, host="evil.example")
                try:
                    conn_bad.request("GET", "/health", headers={"Host": "evil.example"})
                    r_bad = conn_bad.getresponse()
                    body = json.loads(r_bad.read().decode("utf-8"))
                    self.assertEqual(r_bad.status, 403)
                    self.assertEqual(body["error"]["type"], "forbidden")
                finally:
                    conn_bad.close()
            finally:
                uds.shutdown()
                uds.server_close()

    def test_serve_uds_preserves_existing_tcp_host_names(self):
        svc = _make_service()
        svc.host_names = {"api.example.test"}
        with tempfile.TemporaryDirectory() as td:
            uds = server.serve_uds(svc, Path(td) / "union.sock")
            try:
                self.assertIn("api.example.test", svc.host_names)
                self.assertIn("unix", svc.host_names)
                self.assertIn("localhost", svc.host_names)
            finally:
                uds.shutdown()
                uds.server_close()

    def test_cli_rejects_uds_combined_with_explicit_host_or_port(self):
        with tempfile.TemporaryDirectory() as td:
            sock = str(Path(td) / "cli.sock")
            for args in (
                ["--engine", "mock", "--uds", sock, "--port", "9001"],
                ["--engine", "mock", "--uds", sock, "--host", "127.0.0.1"],
                ["--engine", "mock", "--uds", "relative.sock"],
                ["--engine", "mock", "--uds-mode", "0660"],
            ):
                with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as ctx:
                    server.main(args)
                self.assertNotEqual(ctx.exception.code, 0)

    def test_main_uds_end_to_end_ready_file_and_clean_shutdown(self):
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            sock_path = td_path / "main.sock"
            ready_path = td_path / "ready.json"
            events: list[tuple[str, dict]] = []
            ready_ev = threading.Event()

            def _sink(name: str, payload: dict):
                events.append((name, payload))
                if name == "ready":
                    ready_ev.set()

            stop_sleep = threading.Event()

            def _fake_sleep(_s: float):
                stop_sleep.wait(timeout=10.0)
                raise KeyboardInterrupt()

            rc_box: list[int] = []

            def _run():
                with mock.patch.object(server.time, "sleep", side_effect=_fake_sleep):
                    rc_box.append(server.main(
                        ["--engine", "mock", "--uds", str(sock_path), "--uds-mode", "0660",
                         "--ready-file", str(ready_path)],
                        lifecycle_event=_sink,
                    ))

            th = threading.Thread(target=_run, daemon=True)
            th.start()
            try:
                self.assertTrue(ready_ev.wait(timeout=10.0), "server did not reach ready state")
                self.assertEqual(stat.S_IMODE(os.lstat(sock_path).st_mode), 0o660)
                rec = json.loads(ready_path.read_text(encoding="utf-8"))
                self.assertEqual(rec["api_url"], f"unix://{sock_path}")
                self.assertEqual(rec["uds_path"], str(sock_path))
                self.assertIsNone(rec["bound_port"])

                conn = _UnixHTTPConnection(sock_path)
                try:
                    conn.request("GET", "/health")
                    r = conn.getresponse()
                    self.assertEqual(r.status, 200)
                    self.assertEqual(json.loads(r.read().decode("utf-8"))["status"], "ok")
                finally:
                    conn.close()
            finally:
                stop_sleep.set()
                th.join(timeout=10.0)

            self.assertEqual(rc_box, [0])
            self.assertFalse(sock_path.exists(), "main() shutdown must unlink its Unix socket")
            self.assertFalse(ready_path.exists(), "main() shutdown must remove ready file")


if __name__ == "__main__":
    unittest.main()
