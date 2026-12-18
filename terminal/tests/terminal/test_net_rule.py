"""The network rule (terminal/crates/strata-net/src/rule.rs) as the Python code meets it, through strata_control/fetch.py and the program
strata-fetch, against local servers: one that accepts and never answers (a black hole), a port that refuses, a server that answers and then
trickles bytes, a server that answers normally. Timings are scaled down through fetch.RULE (limits under a second); the rule's own numbers
are pinned by the Rust tests. The slow real-time trickle test (bytes every 20-50 s for more than 5 minutes) runs with STRATA_SLOW_NET_TESTS=1.
The helpers here (BlackHole, Server, refused_port, ok_body, trickle) serve the other network tests too."""
import http.server
import os
import shutil
import socket
import socketserver
import ssl
import subprocess
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

from strata_control import fetch, tls


class BlackHole:
    """Accepts connections and never sends a byte (and never reads one)."""

    def __init__(self):
        self.sock = socket.socket()
        self.sock.bind(("127.0.0.1", 0))
        self.sock.listen(16)
        self.port = self.sock.getsockname()[1]
        self.held, self.stop = [], False
        self.thread = threading.Thread(target=self._accept, daemon=True)
        self.thread.start()

    def _accept(self):
        while not self.stop:
            try:
                c, _ = self.sock.accept()
            except OSError:
                return
            self.held.append(c)

    def close(self):
        self.stop = True
        for c in self.held:
            c.close()
        self.sock.close()


#: "fails at once" for a refused connection. Windows itself reports a refused loopback port only after 2.03-2.04 s (measured on the owner PC: it tries the
#: connection again first), longer than the scaled test windows, so there the refused-port tests use windows of 3 / 6 s, a waiting-line delay of 3 s and
#: a limit of 4 s; on Linux and macOS the refusal is immediate (0.4 / 0.8 s windows, 0.5 s). Either way far under the rule's 12 s / 44 s windows.
AT_ONCE_S = 4.0 if os.name == "nt" else 0.5
REFUSED_WINDOW = (3.0, 6.0) if os.name == "nt" else (0.4, 0.8)
REFUSED_WAIT_LINE_S = 3.0 if os.name == "nt" else 0.5


def refused_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


class Server:
    """A small HTTP server; `behave(handler)` writes each answer."""

    def __init__(self, behave):
        outer = self
        self.requests = 0

        class H(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *a):
                pass

            def do_GET(self):
                outer.requests += 1
                behave(self, outer.requests)

            do_HEAD = do_GET

        class TS(socketserver.ThreadingMixIn, http.server.HTTPServer):
            daemon_threads = True
            allow_reuse_address = True

        self.httpd = TS(("127.0.0.1", 0), H)
        self.port = self.httpd.server_address[1]
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def url(self, path="/f"):
        return f"http://127.0.0.1:{self.port}{path}"

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()


def ok_body(body=b"hello"):
    def behave(h, n):
        h.send_response(200)
        h.send_header("Content-Length", str(len(body)))
        h.end_headers()
        if h.command != "HEAD":
            h.wfile.write(body)
    return behave


def trickle(total: int, every: float):
    def behave(h, n):
        h.send_response(200)
        h.send_header("Content-Length", str(total))
        h.end_headers()
        for _ in range(total):
            time.sleep(every)
            try:
                h.wfile.write(b"x")
                h.wfile.flush()
            except OSError:
                return
    return behave


def untrusted(behave) -> Server:
    """A Server over https with a certificate nobody trusts (a new self-signed one, made with openssl): what antivirus web scanning or a
    company proxy looks like to a program that checks."""
    folder = Path(tempfile.mkdtemp())
    subprocess.run(["openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-days", "1", "-subj", "/CN=127.0.0.1",
                    "-keyout", str(folder / "key.pem"), "-out", str(folder / "cert.pem")], check=True, capture_output=True)
    srv = Server(behave)
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.load_cert_chain(folder / "cert.pem", folder / "key.pem")
    srv.httpd.socket = context.wrap_socket(srv.httpd.socket, server_side=True)
    return srv


def read_then_silence(h, n):
    time.sleep(5)


#: the rule's window, scaled: (0.4, 0.8) is the full window here
QUICK = {"tries": [0.4, 0.8], "gap": 0.1, "wait_after": 5.0, "wait_every": 5.0, "stall": 2.0, "give_up": 3.0}


class Base(unittest.TestCase):
    def setUp(self):
        self.lines = []
        p = mock.patch.dict(fetch.RULE, QUICK)
        p.start()
        self.addCleanup(p.stop)
        fetch.GIVEN_UP.clear()
        self.addCleanup(fetch.GIVEN_UP.clear)

    def open(self, url, **kw):
        kw.setdefault("say", self.lines.append)
        return fetch.request(url, **kw)


class BlackHoleFailsFast(Base):
    def test_accepts_and_never_answers_fails_after_both_limits(self):
        hole = BlackHole()
        self.addCleanup(hole.close)
        t0 = time.monotonic()
        with self.assertRaises(fetch.NetFailure) as cm:
            self.open(f"http://127.0.0.1:{hole.port}/f")
        took = time.monotonic() - t0
        self.assertEqual(cm.exception.kind, "no_answer")
        self.assertGreaterEqual(took, 1.2)
        self.assertLess(took, 3.0)                          # 0.4 + 0.1 + 0.8 and the program's start, not two stall periods
        self.assertEqual(len(hole.held), 2)                  # one retry, no more
        self.assertIn("127.0.0.1 did not answer within", cm.exception.headline("the picture reader"))
        self.assertIn("so the picture reader could not be downloaded.", cm.exception.headline("the picture reader"))
        self.assertTrue(cm.exception.detail())

    def test_a_tls_handshake_that_never_answers_is_bounded(self):
        hole = BlackHole()
        self.addCleanup(hole.close)
        t0 = time.monotonic()
        with self.assertRaises(fetch.NetFailure) as cm:
            self.open(f"https://127.0.0.1:{hole.port}/f")
        self.assertEqual(cm.exception.kind, "no_answer")
        self.assertLess(time.monotonic() - t0, 3.0)

    def test_the_wait_for_the_answer_counts_in_the_connection_phase(self):
        srv = Server(read_then_silence)                      # reads the request, never answers: not 60 s of stall
        self.addCleanup(srv.close)
        t0 = time.monotonic()
        with self.assertRaises(fetch.NetFailure):
            self.open(srv.url())
        self.assertLess(time.monotonic() - t0, 3.0)

    def test_the_host_is_not_tried_again_in_this_run(self):
        hole = BlackHole()
        self.addCleanup(hole.close)
        with self.assertRaises(fetch.NetFailure):
            self.open(f"http://127.0.0.1:{hole.port}/a")
        self.assertEqual(list(fetch.GIVEN_UP), [f"127.0.0.1:{hole.port}"])
        t0 = time.monotonic()
        with self.assertRaises(fetch.NetFailure) as cm:
            self.open(f"http://127.0.0.1:{hole.port}/b")
        self.assertLess(time.monotonic() - t0, 1.0)
        self.assertEqual(cm.exception.kind, "again")
        self.assertEqual(len(hole.held), 2)
        self.assertIn("did not answer a moment ago either", cm.exception.headline("the model files"))
        with self.assertRaises(fetch.NetFailure) as cm:     # a read that asks again by name does not ask the memory
            self.open(f"http://127.0.0.1:{hole.port}/b", check_memory=False)
        self.assertEqual(cm.exception.kind, "no_answer")
        fetch.GIVEN_UP[f"127.0.0.1:{hole.port}"] = time.monotonic() - 601      # the memory lasts 10 minutes
        with self.assertRaises(fetch.NetFailure) as cm:
            self.open(f"http://127.0.0.1:{hole.port}/c")
        self.assertEqual(cm.exception.kind, "no_answer")

    def test_a_shorter_call_reads_the_memory_but_never_writes_it(self):
        hole = BlackHole()
        self.addCleanup(hole.close)
        with self.assertRaises(fetch.NetFailure) as cm:
            self.open(f"http://127.0.0.1:{hole.port}/models", tries=(0.2, 0.2))      # an optional 5 s read, scaled
        self.assertEqual(cm.exception.kind, "no_answer")
        self.assertEqual(fetch.GIVEN_UP, {}, "a short read does not mark the host")
        with self.assertRaises(fetch.NetFailure) as cm:                            # the required download: its own full window
            self.open(f"http://127.0.0.1:{hole.port}/engine")
        self.assertEqual(cm.exception.kind, "no_answer")
        self.assertEqual(len(hole.held), 4)
        self.assertIn(f"127.0.0.1:{hole.port}", fetch.GIVEN_UP)
        with self.assertRaises(fetch.NetFailure) as cm:                            # and a later short read skips it at once
            self.open(f"http://127.0.0.1:{hole.port}/models", tries=(0.2, 0.2))
        self.assertEqual(cm.exception.kind, "again")
        self.assertEqual(len(hole.held), 4)

    def test_the_waiting_line_names_the_host(self):
        hole = BlackHole()
        self.addCleanup(hole.close)
        with mock.patch.dict(fetch.RULE, {"wait_after": 0.2, "wait_every": 0.4}), self.assertRaises(fetch.NetFailure):
            self.open(f"http://127.0.0.1:{hole.port}/f", tries=(0.8, 0.8))
        self.assertGreaterEqual(len(self.lines), 2)
        self.assertEqual(self.lines[0], "Waiting for 127.0.0.1 to answer (0 s so far)")
        for line in self.lines:
            self.assertRegex(line, fetch.WAITING_RE)


class ClearFailuresAreImmediate(Base):
    def test_a_refused_port_fails_at_once_without_retry_or_line(self):
        port = refused_port()
        t0 = time.monotonic()
        with mock.patch.dict(fetch.RULE, {"tries": list(REFUSED_WINDOW), "wait_after": REFUSED_WAIT_LINE_S}), \
                self.assertRaises(fetch.NetFailure) as cm:
            self.open(f"http://127.0.0.1:{port}/f")
        self.assertLess(time.monotonic() - t0, AT_ONCE_S + 0.5)
        self.assertEqual(cm.exception.kind, "offline")
        self.assertEqual(fetch.GIVEN_UP, {})
        self.assertEqual(self.lines, [])
        self.assertIn("This computer could not connect to 127.0.0.1 (it looks offline)", cm.exception.headline("the model files"))

    def test_no_dns_answer_fails_at_once(self):
        with mock.patch.dict(os.environ):
            for name in ("ALL_PROXY", "all_proxy", "HTTPS_PROXY", "https_proxy", "HTTP_PROXY", "http_proxy"):
                os.environ.pop(name, None)
            t0 = time.monotonic()
            with self.assertRaises(fetch.NetFailure) as cm:
                self.open("http://strata-test.invalid/f")
        self.assertLess(time.monotonic() - t0, 3.0)
        self.assertEqual((cm.exception.kind, cm.exception.host), ("offline", "strata-test.invalid"))

    def test_404_is_not_tried_again_503_is_tried_once(self):
        def behave(h, n):
            h.send_response(404 if h.path == "/gone" else (503 if n == 1 else 200))
            h.send_header("Content-Length", "0")
            h.end_headers()
        srv = Server(behave)
        self.addCleanup(srv.close)
        self.assertEqual(self.open(srv.url("/busy")).status, 200)       # request 1: 503, request 2: 200
        self.assertEqual(srv.requests, 2)
        with self.assertRaises(fetch.HttpError) as cm:
            self.open(srv.url("/gone"))
        self.assertEqual((cm.exception.code, str(cm.exception)), (404, "HTTP Error 404: Not Found"))
        self.assertEqual(srv.requests, 3)

    @unittest.skipUnless(shutil.which("openssl"), "needs openssl to make a certificate")
    def test_a_refused_certificate_is_its_own_answer_at_once(self):
        srv = untrusted(ok_body(b"hello"))
        self.addCleanup(srv.close)
        t0 = time.monotonic()
        with self.assertRaises(tls.CertificateProblem) as cm:
            self.open(f"https://127.0.0.1:{srv.port}/f")
        self.assertLess(time.monotonic() - t0, 2.0)
        self.assertEqual(cm.exception.host, f"127.0.0.1:{srv.port}")
        self.assertEqual(srv.requests, 0)

    def test_a_handshake_that_breaks_is_not_a_certificate_problem(self):
        srv = Server(ok_body(b"hello"))                      # plain http on the port: the TLS handshake fails, but not on a certificate
        self.addCleanup(srv.close)
        with self.assertRaises(OSError) as cm:
            self.open(f"https://127.0.0.1:{srv.port}/f")
        self.assertNotIsInstance(cm.exception, (fetch.HttpError, tls.CertificateProblem))


class WorkingServers(Base):
    def test_a_normal_answer_is_one_request_and_no_line(self):
        srv = Server(ok_body(b"hello"))
        self.addCleanup(srv.close)
        answer = self.open(srv.url())
        self.assertEqual((answer.status, answer.body, answer.headers.get("content-length")), (200, b"hello", "5"))
        self.assertEqual(srv.requests, 1)
        self.assertEqual(self.lines, [])

    def test_a_body_longer_than_the_limit_keeps_one_byte_more(self):
        srv = Server(ok_body(b"0123456789"))
        self.addCleanup(srv.close)
        self.assertEqual(self.open(srv.url(), limit=4).body, b"01234")
        self.assertEqual(self.open(srv.url(), head=True).body, b"")

    def test_the_hugging_face_token_goes_to_hugging_face_only(self):
        seen = []

        def behave(h, n):
            seen.append((h.headers.get("Host", "").split(":")[0], h.headers.get("Authorization")))
            ok_body()(h, n)
        srv = Server(behave)
        self.addCleanup(srv.close)
        with mock.patch.dict(os.environ, {"HF_TOKEN": "hf_test_secret", "HF_ENDPOINT": f"http://127.0.0.1:{srv.port}"}):
            self.open(srv.url())                                                  # HF_ENDPOINT's host is Hugging Face's
            self.open(f"http://localhost:{srv.port}/f")                          # another host never gets the token
        with mock.patch.dict(os.environ, {"HF_TOKEN": "", "HUGGING_FACE_HUB_TOKEN": "", "HF_ENDPOINT": f"http://127.0.0.1:{srv.port}"}):
            self.open(srv.url())                                                  # no token: nothing is sent
        self.assertEqual(seen, [("127.0.0.1", "Bearer hf_test_secret"), ("localhost", None), ("127.0.0.1", None)])

    def test_a_trickle_slower_than_the_connect_limit_keeps_going(self):
        srv = Server(trickle(8, 0.3))                        # a byte every 0.3 s for 2.4 s: longer than every connect limit
        self.addCleanup(srv.close)
        with mock.patch.dict(fetch.RULE, {"tries": [0.2, 0.2], "stall": 1.0}):
            self.assertEqual(self.open(srv.url()).body, b"x" * 8)

    @unittest.skipUnless(os.environ.get("STRATA_SLOW_NET_TESTS") == "1", "real-time trickle: STRATA_SLOW_NET_TESTS=1")
    def test_real_time_trickle_for_more_than_five_minutes(self):
        """A few bytes every 20-50 s for about 6 minutes, with the rule's own times: the link is slow but alive and is never cut."""
        gaps = [20, 35, 50, 25, 45, 30, 50, 40, 20, 50]             # 365 s
        body = b"abc" * len(gaps)

        def behave(h, n):
            h.send_response(200)
            h.send_header("Content-Length", str(len(body)))
            h.end_headers()
            for g in gaps:
                time.sleep(g)
                h.wfile.write(b"abc")
                h.wfile.flush()
        srv = Server(behave)
        self.addCleanup(srv.close)
        folder = Path(tempfile.mkdtemp())
        t0 = time.monotonic()
        with mock.patch.dict(fetch.RULE, clear=True):
            ended = fetch.single(srv.url(), folder / "f.part", len(body), user_agent="strata-test")
        self.assertEqual(ended["outcome"], "done")
        self.assertGreater(time.monotonic() - t0, 300)


class Words(unittest.TestCase):
    def test_stalled_words(self):
        self.assertEqual(fetch.stalled_words("the model files", {"have": 37, "give_up": 300.0}, 100),
                         ("No data arrived for 5 minutes, so the download of the model files stopped at 37%.",
                          "Run the same command again: it continues where it stopped."))

    def test_what_words(self):
        self.assertEqual(fetch.what_words(None), "the model files")
        self.assertEqual(fetch.what_words("vision encoder"), "the picture reader")
        self.assertEqual(fetch.what_words("llama.cpp source"), "the tools that prepare models")
        self.assertEqual(fetch.what_words("Strata engine"), "the Strata engine")

    def test_why(self):
        self.assertEqual(fetch.why({"outcome": "status", "status": 404, "have": 0}), "HTTP Error 404: Not Found")
        self.assertEqual(fetch.why({"outcome": "incomplete", "have": 1234}), "the server stopped sending it after 1,234 bytes")
        self.assertEqual(fetch.why({"outcome": "disk", "have": 0, "reason": "No space left on device", "room": "full"}),
                         "No space left on device")


if __name__ == "__main__":
    unittest.main()
