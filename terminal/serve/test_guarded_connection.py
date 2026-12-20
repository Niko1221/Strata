import os
import socket
import unittest

from serve.guarded_connection import GuardedConnection

POSIX_SOCKETS = unittest.skipIf(os.name != "posix",
                                "a Windows socket is a handle, not a file descriptor: os.close, os.fstat and os.dup2 cannot reach it")


class GuardedConnectionTests(unittest.TestCase):
    def setUp(self):
        self.server, self.client = socket.socketpair()
        self.addCleanup(self.client.close)
        self.guard = GuardedConnection(self.server)
        self.addCleanup(self.guard.close)
        self.reader = self.guard.makefile("rb", 8)
        self.addCleanup(self.reader.close)

    @POSIX_SOCKETS
    def test_loss_after_buffered_header_preserves_exact_body_and_reply(self):
        self.client.sendall(b"HEAD\nabc")
        self.assertEqual(self.reader.readline(), b"HEAD\n")
        os.close(self.server.fileno())
        self.client.sendall(b"def")
        self.assertEqual(self.reader.read(6), b"abcdef")
        self.guard.sendall(b"ok")
        self.assertEqual(self.client.recv(2), b"ok")
        self.assertIsNone(self.guard.reserve)

    @POSIX_SOCKETS
    def test_reassigned_descriptor_cannot_supply_another_requests_bytes(self):
        with socket.socket() as listener:
            listener.bind(("127.0.0.1", 0))
            listener.listen()
            with socket.create_connection(listener.getsockname()) as client:
                accepted, _ = listener.accept()
                guard = GuardedConnection(accepted)
                self.addCleanup(guard.close)
                with socket.create_connection(listener.getsockname()) as other:
                    replacement, _ = listener.accept()
                    with replacement:
                        fd = accepted.fileno()
                        os.dup2(replacement.fileno(), fd)
                        try:
                            client.sendall(b"original")
                            other.sendall(b"unrelated")
                            with guard.makefile("rb") as reader:
                                self.assertEqual(reader.read(8), b"original")
                            guard.close()
                            os.fstat(fd)
                            self.assertEqual(replacement.recv(9), b"unrelated")
                        finally:
                            if accepted.fileno() == fd:
                                accepted.detach()
                            os.close(fd)

    def test_peer_reset_releases_both_descriptors(self):
        import struct
        with socket.socket() as listener:
            listener.bind(("127.0.0.1", 0))
            listener.listen()
            with socket.create_connection(listener.getsockname()) as client:
                accepted, _ = listener.accept()
                guard = GuardedConnection(accepted)
                descriptors = (accepted.fileno(), guard.reserve.fileno())
                client.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
            try:
                with self.assertRaises(ConnectionResetError):
                    guard.read_into(bytearray(8))
            finally:
                guard.close()
            for fd in descriptors:
                with self.assertRaises(OSError):
                    os.fstat(fd)

    def test_non_socket_reuse_preserves_file_and_reports_loss_without_leaking(self):
        import errno
        import sys
        from serve.socket_lifecycle import SocketLifecycle

        if sys.platform not in ("darwin", "linux"):
            self.skipTest("requires POSIX descriptor accounting")
        directory = "/dev/fd" if sys.platform == "darwin" else "/proc/self/fd"
        reports = []
        audit = SocketLifecycle(reports.append)
        audit.accepted(self.server, ("127.0.0.1", 1))
        self.guard.audit = audit
        fd = self.server.fileno()
        with open(os.devnull, "rb") as stream:
            os.dup2(stream.fileno(), fd)
        try:
            before = len(os.listdir(directory))
            self.client.sendall(b"ok")
            self.assertEqual(self.reader.read(2), b"ok")
            self.assertEqual(len(os.listdir(directory)), before)
            self.assertEqual(len(reports), 1)
            self.assertEqual(reports[0]["errno"], errno.ENOTSOCK)
            self.assertFalse(reports[0]["fd_is_socket"])
            self.guard.close()
            os.fstat(fd)
        finally:
            if self.server.fileno() == fd:
                self.server.detach()
            os.close(fd)

    def _record_failures(self):
        from serve.socket_lifecycle import SocketLifecycle
        reports = []
        audit = SocketLifecycle(reports.append)
        audit.install()
        self.addCleanup(audit.uninstall)
        audit.accepted(self.server, ("127.0.0.1", 1))
        self.guard.audit = audit
        return reports

    def test_loss_of_the_read_duplicate_identifies_that_descriptor(self):
        from unittest.mock import patch
        reports = self._record_failures()
        server_fd = self.server.fileno()
        real_recv = socket.socket.recv_into
        closed = []

        def intercept(sock, *args):
            if not closed:
                closed.append(sock.fileno())
                os.close(closed[0])
            return real_recv(sock, *args)

        self.client.sendall(b"ok")
        with patch.object(socket.socket, "recv_into", intercept):
            self.assertEqual(self.reader.read(2), b"ok")
        report, = reports
        self.assertEqual(report["owner"]["accepted_fd"], server_fd)
        self.assertEqual(report["owner"]["role"], "pinned")
        self.assertEqual(report["fd"], closed[0])
        self.assertFalse(report["fd_valid"])
        self.assertIn("os_close", [e["operation"] for e in report["recent_events"]])

    @POSIX_SOCKETS
    def test_reader_keeps_completed_bytes_on_close_error(self):
        from unittest.mock import patch
        reports = self._record_failures()
        real_recv = socket.socket.recv_into
        closed = []

        def intercept(sock, *args):
            n = real_recv(sock, *args)
            if not closed:
                closed.append(sock.fileno())
                os.close(closed[0])
            return n

        self.client.sendall(b"abcdefghijk")
        self.client.shutdown(socket.SHUT_WR)
        with patch.object(socket.socket, "recv_into", intercept):
            self.assertEqual(self.reader.read(11), b"abcdefghijk")
        self.assertIsNotNone(self.guard.reserve)
        report, = reports
        self.assertEqual(report["owner"]["role"], "pinned")
        self.assertEqual(report["fd"], closed[0])

    def test_eof_does_not_activate_reserve(self):
        self.client.shutdown(socket.SHUT_WR)
        self.assertEqual(self.reader.read(), b"")
        self.assertIs(self.guard.current, self.server)

    def test_close_releases_both_descriptors(self):
        reserve = self.guard.reserve
        self.guard.close()
        self.assertEqual((self.server.fileno(), reserve.fileno()), (-1, -1))


class HttpReadRecoveryTests(unittest.TestCase):
    def test_body_descriptor_loss_runs_inference_once(self):
        import http.client
        import json
        from pathlib import Path
        from unittest.mock import patch
        from serve import server
        from serve.frontend import ChatTemplate

        tok = server.ByteTokenizer()
        engine = server.MockEngine(tok, ["ok", "duplicate"], max_context=16384)
        svc = server.Service(engine, tok, ChatTemplate(Path(server.__file__).with_name("chat_template.jinja")))
        original = GuardedConnection.read_into
        reads = []

        def lose_after_headers(conn, buf):
            if len(reads) == 1:
                conn.current.close()
            reads.append(len(buf))
            return original(conn, buf)

        with patch.dict(os.environ, {"STRATA_GUARD_HTTP_READS": "1"}), \
                patch.object(GuardedConnection, "read_into", lose_after_headers):
            httpd = server.serve(svc, port=0)
            client = http.client.HTTPConnection("127.0.0.1", httpd.server_port, timeout=5)
            try:
                payload = {"model": "mock", "input": "test", "max_output_tokens": 64,
                           "metadata": {"padding": "x" * 750000}}
                client.request("POST", "/v1/responses", json.dumps(payload),
                               {"Content-Type": "application/json"})
                response = client.getresponse()
                self.assertEqual(response.status, 200)
                self.assertEqual(json.loads(response.read())["status"], "completed")
                self.assertGreaterEqual(len(reads), 2)
                self.assertEqual(engine.turns, 1)
            finally:
                client.close()
                httpd.shutdown()
                httpd.server_close()
