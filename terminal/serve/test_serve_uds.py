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
import subprocess
import time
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

    def test_concurrent_starts_never_displace_live_listener_threads(self):
        """Simultaneous multi-thread starts on fresh and stale paths yield exactly 1 winner and 0 displacement."""
        for pre_stale in (False, True):
            with tempfile.TemporaryDirectory() as td:
                sock_path = Path(td) / ("stale_race.sock" if pre_stale else "fresh_race.sock")
                if pre_stale:
                    stale = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                    stale.bind(str(sock_path))
                    stale.close()
                    self.assertTrue(sock_path.exists())

                n_workers = 12
                barrier = threading.Barrier(n_workers)
                winners: list = []
                errors: list[OSError] = []
                lock = threading.Lock()

                def _try_start():
                    svc = _make_service()
                    barrier.wait(timeout=5.0)
                    try:
                        uds = server.serve_uds(svc, sock_path)
                    except OSError as e:
                        with lock:
                            errors.append(e)
                    else:
                        with lock:
                            winners.append(uds)

                threads = [threading.Thread(target=_try_start) for _ in range(n_workers)]
                for t in threads:
                    t.start()
                for t in threads:
                    t.join(timeout=10.0)

                try:
                    self.assertEqual(len(winners), 1, f"expected 1 winner (pre_stale={pre_stale}), got {len(winners)}")
                    self.assertEqual(len(errors), n_workers - 1)
                    self.assertTrue(all(e.errno == errno.EADDRINUSE for e in errors),
                                    f"expected EADDRINUSE for all losers, got {[e.errno for e in errors]}")
                    winner = winners[0]
                    st = os.lstat(sock_path)
                    self.assertEqual((st.st_dev, st.st_ino), winner._bound_inode)

                    conn = _UnixHTTPConnection(sock_path)
                    try:
                        conn.request("GET", "/health")
                        r = conn.getresponse()
                        self.assertEqual(r.status, 200)
                        self.assertEqual(json.loads(r.read().decode("utf-8"))["status"], "ok")
                    finally:
                        conn.close()
                finally:
                    for w in winners:
                        w.shutdown()
                        w.server_close()

                self.assertFalse(sock_path.exists(), "winner shutdown must remove socket")
                self.assertFalse((Path(td) / f".{sock_path.name}.lock").exists(),
                                 "winner shutdown must remove sibling lockfile")

    def test_concurrent_starts_never_displace_live_listener_processes(self):
        """Simultaneous cross-process UnixServer binds serialize via flock with exactly 1 winner."""
        with tempfile.TemporaryDirectory() as td:
            sock_path = Path(td) / "proc_race.sock"
            go_file = Path(td) / "go.flag"
            # Pre-create a stale socket to exercise simultaneous stale cleanup across processes.
            stale = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            stale.bind(str(sock_path))
            stale.close()

            term_dir = str(Path(server.__file__).resolve().parent.parent)
            worker_code = (
                "import errno, http.server, os, sys, time\n"
                "from pathlib import Path\n"
                f"sys.path.insert(0, {term_dir!r})\n"
                "from serve.server_parts.http_api import UnixServer\n"
                "sock_path, go_path = Path(sys.argv[1]), Path(sys.argv[2])\n"
                "deadline = time.monotonic() + 10.0\n"
                "while not go_path.exists() and time.monotonic() < deadline:\n"
                "    time.sleep(0.002)\n"
                "try:\n"
                "    srv = UnixServer(sock_path, http.server.BaseHTTPRequestHandler)\n"
                "except OSError as e:\n"
                "    print(f'ERR:{e.errno}', flush=True)\n"
                "    sys.exit(0)\n"
                "st = os.lstat(sock_path)\n"
                "print(f'WIN:{st.st_ino}', flush=True)\n"
                "time.sleep(0.35)\n"
                "st_after = os.lstat(sock_path)\n"
                "assert st_after.st_ino == st.st_ino, 'winner socket was displaced!'\n"
                "srv.server_close()\n"
            )
            procs = [
                subprocess.Popen(
                    [sys.executable, "-c", worker_code, str(sock_path), str(go_file)],
                    stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                )
                for _ in range(6)
            ]
            time.sleep(0.15)
            go_file.write_text("go", encoding="utf-8")

            outs = []
            for proc in procs:
                out, err = proc.communicate(timeout=15.0)
                self.assertEqual(proc.returncode, 0, f"worker failed: stdout={out!r} stderr={err!r}")
                outs.append(out.strip())

            wins = [o for o in outs if o.startswith("WIN:")]
            errs = [o for o in outs if o.startswith("ERR:")]
            self.assertEqual(len(wins), 1, f"expected exactly 1 process winner, got {outs}")
            self.assertEqual(len(errs), 5, f"expected 5 losers, got {outs}")
            self.assertTrue(all(o == f"ERR:{errno.EADDRINUSE}" for o in errs), f"unexpected errors: {errs}")
            self.assertFalse(sock_path.exists())
            self.assertFalse((Path(td) / f".{sock_path.name}.lock").exists())

    def test_crash_leftover_lockfile_and_stale_socket_recover_cleanly(self):
        """A stale socket plus unlocked leftover lockfile (after SIGKILL) is reclaimed cleanly."""
        with tempfile.TemporaryDirectory() as td:
            sock_path = Path(td) / "crashed.sock"
            lock_path = Path(td) / f".{sock_path.name}.lock"
            stale = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            stale.bind(str(sock_path))
            stale.close()
            lock_path.write_text("", encoding="utf-8")

            svc = _make_service()
            uds = server.serve_uds(svc, sock_path)
            try:
                with self.assertRaises(OSError) as ctx:
                    server.check_uds_path_available(sock_path)
                self.assertEqual(ctx.exception.errno, errno.EADDRINUSE)
            finally:
                uds.shutdown()
                uds.server_close()
            self.assertFalse(sock_path.exists())
            self.assertFalse(lock_path.exists())

    def test_strata_uds_env_var_starts_uds_listener(self):
        """STRATA_UDS env var selects --uds mode when --uds is not passed on CLI."""
        with tempfile.TemporaryDirectory() as td:
            sock_path = Path(td) / "env.sock"
            ready_ev = threading.Event()
            stop_sleep = threading.Event()

            def _sink(name: str, payload: dict):
                if name == "ready":
                    ready_ev.set()

            def _fake_sleep(_s: float):
                stop_sleep.wait(timeout=10.0)
                raise KeyboardInterrupt()

            rc_box: list[int] = []

            def _run():
                with mock.patch.dict(os.environ, {"STRATA_UDS": str(sock_path)}, clear=False),                      mock.patch.object(server.time, "sleep", side_effect=_fake_sleep):
                    rc_box.append(server.main(["--engine", "mock"], lifecycle_event=_sink))

            th = threading.Thread(target=_run, daemon=True)
            th.start()
            try:
                self.assertTrue(ready_ev.wait(timeout=10.0), "STRATA_UDS server did not reach ready state")
                conn = _UnixHTTPConnection(sock_path)
                try:
                    conn.request("GET", "/health")
                    r = conn.getresponse()
                    self.assertEqual(r.status, 200)
                finally:
                    conn.close()
            finally:
                stop_sleep.set()
                th.join(timeout=10.0)

            self.assertEqual(rc_box, [0])
            self.assertFalse(sock_path.exists())


if __name__ == "__main__":
    unittest.main()
