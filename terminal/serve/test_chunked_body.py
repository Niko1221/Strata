"""#893 / #894: a request body sent as Transfer-Encoding: chunked (a relay or proxy) is decoded, on every route that
reads a body; a malformed or oversized one is a 400 / 413, not an empty body. Incomplete chunked framing must not
apply an otherwise valid JSON body.

    python -m unittest serve.test_chunked_body -v
"""
import json
import socket
import unittest
from pathlib import Path

from serve.frontend import ChatTemplate
from serve.server import ByteTokenizer, MockEngine, Service, serve
import serve.server as server

ROOT = Path(__file__).resolve().parent.parent
CRLF = b"\r\n"


def chunked(data: bytes, size: int = 7, trailers: bytes = b"") -> bytes:
    out = b""
    for i in range(0, len(data), size):
        piece = data[i:i + size]
        out += b"%x;ext=1" % len(piece) + CRLF + piece + CRLF
    return out + b"0" + CRLF + trailers + CRLF


class ChunkedBody(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tok = ByteTokenizer()
        cls.engine = MockEngine(tok, "hello there", max_context=4096)
        cls.svc = Service(cls.engine, tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        cls.httpd = serve(cls.svc, port=0)
        cls.port = cls.httpd.server_address[1]

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()

    def send(self, head: bytes, body: bytes):
        """-> (status, JSON body) of one raw request."""
        with socket.create_connection(("127.0.0.1", self.port), timeout=20) as s:
            s.sendall(b"POST " + head + b"Host: 127.0.0.1" + CRLF + b"Connection: close" + CRLF + CRLF + body)
            s.shutdown(socket.SHUT_WR)
            data = b""
            while True:
                piece = s.recv(65536)
                if not piece:
                    break
                data += piece
        status = int(data.split(b" ", 2)[1])
        payload = data.split(CRLF + CRLF, 1)[1]
        return status, (json.loads(payload) if payload.strip().startswith(b"{") else payload)

    def chat(self, extra: bytes, body: bytes):
        return self.send(b"/v1/chat/completions HTTP/1.1" + CRLF + b"Content-Type: application/json" + CRLF + extra, body)

    def test_a_chunked_chat_request_is_read(self):
        req = json.dumps({"messages": [{"role": "user", "content": "hi"}], "max_tokens": 20}).encode()
        status, body = self.chat(b"Transfer-Encoding: chunked" + CRLF, chunked(req))
        self.assertEqual(status, 200, body)
        self.assertIn("choices", body)

    def test_chunked_wins_over_content_length(self):
        req = json.dumps({"messages": [{"role": "user", "content": "hi"}], "max_tokens": 20}).encode()
        status, body = self.chat(b"Transfer-Encoding: chunked" + CRLF + b"Content-Length: 3" + CRLF,
                                 chunked(req, trailers=b"X-Trailer: 1" + CRLF))
        self.assertEqual(status, 200, body)

    def test_a_content_length_request_is_unchanged(self):
        req = json.dumps({"messages": [{"role": "user", "content": "hi"}], "max_tokens": 20}).encode()
        status, body = self.chat(b"Content-Length: %d" % len(req) + CRLF, req)
        self.assertEqual(status, 200, body)

    def test_a_byte_that_is_no_utf8_still_answers(self):
        # Grok Build compacts a whole session into one body; a byte that is no UTF-8 used to fail the request with
        # "'utf-8' codec can't decode byte ..." before the JSON was read. It must cost one character, not the request.
        req = json.dumps({"messages": [{"role": "user", "content": "micro \u00b5"}], "max_tokens": 20},
                         ensure_ascii=False).encode()        # the micro sign as its two UTF-8 bytes (c2 b5)
        bad = req.replace("\u00b5".encode(), b"\xb5")         # a lone b5: the exact "invalid start byte" Grok sent
        self.assertNotEqual(bad, req)
        for extra, framed in ((b"Content-Length: %d" % len(bad) + CRLF, bad),
                              (b"Transfer-Encoding: chunked" + CRLF, chunked(bad))):
            with self.subTest(framing=extra):
                status, body = self.chat(extra, framed)
                self.assertEqual(status, 200, body)
                self.assertIn("choices", body)

    def test_a_zstd_request_body_is_decoded(self):
        # Grok Build sends the compaction request body zstd-compressed (Content-Encoding: zstd); the raw bytes start
        # with the frame magic 28 b5 2f fd, which used to fail json.loads.  A small size makes the compressed body
        # larger than the raw one, so the magic bytes really are on the wire.
        req = json.dumps({"messages": [{"role": "user", "content": "hi"}], "max_tokens": 20}).encode()
        for enc in ("gzip", "zstd", "deflate"):
            try:
                comp = {"gzip": lambda b: __import__("gzip").compress(b),
                        "deflate": lambda b: __import__("zlib").compress(b),
                        "zstd": lambda b: __import__("zstandard").ZstdCompressor().compress(b)}[enc](req)
            except ImportError:
                self.skipTest(f"no {enc} module")
            with self.subTest(encoding=enc):
                head = (b"Content-Type: application/json" + CRLF + b"Content-Encoding: " + enc.encode() + CRLF +
                        b"Content-Length: %d" % len(comp) + CRLF)
                status, body = self.chat(head, comp)
                self.assertEqual(status, 200, body)
                self.assertIn("choices", body)

    def test_an_unreadable_content_encoding_is_a_415(self):
        req = json.dumps({"messages": [{"role": "user", "content": "hi"}], "max_tokens": 20}).encode()
        head = (b"Content-Type: application/json" + CRLF + b"Content-Encoding: x-not-a-coding" + CRLF +
                b"Content-Length: %d" % len(req) + CRLF)
        status, body = self.chat(head, req)
        self.assertEqual(status, 415, body)
        self.assertIn("Content-Encoding", body["error"]["message"])

    def test_a_bad_chunk_size_is_a_400(self):
        status, body = self.chat(b"Transfer-Encoding: chunked" + CRLF, b"zz" + CRLF + b"{}" + CRLF + b"0" + CRLF + CRLF)
        self.assertEqual(status, 400, body)
        self.assertIn("chunk", body["error"]["message"])

    def test_a_truncated_chunked_body_is_a_400(self):
        status, body = self.chat(b"Transfer-Encoding: chunked" + CRLF, b"10" + CRLF + b"{}")
        self.assertEqual(status, 400, body)

    def test_an_oversized_chunked_body_is_a_413_and_is_never_allocated(self):
        old = server.CHUNKED_BODY_MAX
        server.CHUNKED_BODY_MAX = 1000
        try:
            status, body = self.chat(b"Transfer-Encoding: chunked" + CRLF, b"FFFFFFFF" + CRLF)   # announces 4 GiB
            self.assertEqual(status, 413, body)
            status, body = self.chat(b"Transfer-Encoding: chunked" + CRLF, chunked(b"x" * 3000, size=500))
            self.assertEqual(status, 413, body)
        finally:
            server.CHUNKED_BODY_MAX = old

    def test_a_chunked_settings_body_is_read_too(self):
        body = json.dumps({"defaults": {"temperature": 0.5}}).encode()
        head = (b"/settings HTTP/1.1" + CRLF + b"Content-Type: application/json" + CRLF +
                b"Transfer-Encoding: chunked" + CRLF)
        status, got = self.send(head, chunked(body))
        self.assertEqual(status, 200, got)

    def assert_settings_body_rejected(self, extra: bytes, body: bytes):
        previous = dict(self.svc.shared)
        self.addCleanup(self.svc.set_shared, previous)
        before = self.svc.set_shared({"temperature": 0.7})
        head = b"/settings HTTP/1.1" + CRLF + b"Content-Type: application/json" + CRLF + extra
        status, got = self.send(head, body)
        self.assertEqual((status, self.svc.shared), (400, before), got)

    def test_incomplete_chunked_trailers_do_not_change_settings(self):
        body = json.dumps({"defaults": {"temperature": 0.5}}).encode()
        prefix = chunked(body)[:-len(CRLF)]                 # the zero chunk, without the terminating blank line
        for tail in (b"", b"X-Trailer: 1", b"X-Trailer: 1" + CRLF, b"\r", b"\n", b" " + CRLF):
            with self.subTest(tail=tail):
                self.assert_settings_body_rejected(b"Transfer-Encoding: chunked" + CRLF, prefix + tail)

    def test_chunked_trailer_limit_does_not_change_settings(self):
        body = json.dumps({"defaults": {"temperature": 0.5}}).encode()
        prefix = chunked(body)[:-len(CRLF)]
        for end in (b"", CRLF):
            with self.subTest(end=end):
                trailers = (b"X-Trailer: 1" + CRLF) * 64 + end
                self.assert_settings_body_rejected(b"Transfer-Encoding: chunked" + CRLF, prefix + trailers)

    def test_an_overlong_chunked_trailer_does_not_change_settings(self):
        body = json.dumps({"defaults": {"temperature": 0.5}}).encode()
        trailers = b"X-Trailer: " + b"x" * 8193 + CRLF
        self.assert_settings_body_rejected(b"Transfer-Encoding: chunked" + CRLF, chunked(body, trailers=trailers))

    def test_complete_settings_bodies_still_apply(self):
        previous = dict(self.svc.shared)
        self.addCleanup(self.svc.set_shared, previous)
        body = json.dumps({"defaults": {"temperature": 0.5}}).encode()
        for extra, framed in ((b"Content-Length: %d" % len(body) + CRLF, body),
                              (b"Transfer-Encoding: chunked" + CRLF, chunked(body)),
                              (b"Transfer-Encoding: chunked" + CRLF,
                               chunked(body, trailers=(b"X-Trailer: 1" + CRLF) * 63))):
            with self.subTest(extra=extra, size=len(framed)):
                self.svc.set_shared({"temperature": 0.7})
                head = b"/settings HTTP/1.1" + CRLF + b"Content-Type: application/json" + CRLF + extra
                status, got = self.send(head, framed)
                self.assertEqual((status, self.svc.shared), (200, {"temperature": 0.5}), got)

    def test_a_chunked_control_body_is_consumed(self):
        head = (b"/unload HTTP/1.1" + CRLF + b"Content-Type: application/json" + CRLF +
                b"Transfer-Encoding: chunked" + CRLF)
        status, got = self.send(head, chunked(b"{}"))
        self.assertIn(status, (200, 409), got)


def decode_chunked(raw: bytes) -> tuple[bytes, bool]:
    """Decode RFC 9112 chunked body -> (decoded_bytes, saw_terminating_zero_chunk)."""
    out = bytearray()
    i = 0
    while i < len(raw):
        nl = raw.find(CRLF, i)
        if nl < 0:
            return bytes(out), False
        size = int(raw[i:nl].split(b";", 1)[0].strip(), 16)
        i = nl + 2
        if size == 0:
            return bytes(out), raw[i:i + 2] == CRLF
        out.extend(raw[i:i + size])
        i += size + 2
    return bytes(out), False


class ChunkedSSEResponses(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tok = ByteTokenizer()
        cls.engine = MockEngine(tok, "hello there", max_context=4096)
        cls.svc = Service(cls.engine, tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        cls.httpd = serve(cls.svc, port=0)
        cls.port = cls.httpd.server_address[1]

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()

    def raw_request(self, method: bytes, path: bytes, body: bytes | None = None) -> tuple[bytes, dict[str, str], bytes]:
        hdrs = [method + b" " + path + b" HTTP/1.1", b"Host: 127.0.0.1"]
        if body is not None:
            hdrs.append(b"Content-Type: application/json")
            hdrs.append(b"Content-Length: %d" % len(body))
        req = CRLF.join(hdrs) + CRLF + CRLF + (body or b"")
        with socket.create_connection(("127.0.0.1", self.port), timeout=10) as s:
            s.settimeout(10)
            s.sendall(req)
            data = bytearray()
            while True:
                piece = s.recv(65536)
                if not piece:
                    break
                data.extend(piece)
        head, _, payload = bytes(data).partition(CRLF + CRLF)
        lines = head.split(CRLF)
        status_line = lines[0]
        parsed = {}
        for ln in lines[1:]:
            k, _, v = ln.decode("latin-1").partition(":")
            parsed[k.strip().lower()] = v.strip()
        return status_line, parsed, payload

    def test_chat_completions_sse_uses_http11_chunked_and_terminates(self):
        body = json.dumps({"messages": [{"role": "user", "content": "hi"}], "max_tokens": 20, "stream": True}).encode()
        status_line, hdrs, raw = self.raw_request(b"POST", b"/v1/chat/completions", body)
        self.assertTrue(status_line.startswith(b"HTTP/1.1 200"), status_line)
        self.assertEqual(hdrs.get("transfer-encoding", "").lower(), "chunked")
        self.assertEqual(hdrs.get("connection", "").lower(), "close")
        decoded, terminated = decode_chunked(raw)
        self.assertTrue(terminated, raw[-40:])
        self.assertTrue(decoded.endswith(b"data: [DONE]\n\n"), decoded[-80:])

    def test_non_streaming_and_non_sse_routes_remain_http10_unchanged(self):
        body = json.dumps({"messages": [{"role": "user", "content": "hi"}], "max_tokens": 20}).encode()
        status_line, hdrs, raw = self.raw_request(b"POST", b"/v1/chat/completions", body)
        self.assertTrue(status_line.startswith(b"HTTP/1.0 200"), status_line)
        self.assertEqual(int(hdrs["content-length"]), len(raw))
        self.assertIn("choices", json.loads(raw))

        opt_line, _, _ = self.raw_request(b"OPTIONS", b"/v1/chat/completions")
        self.assertTrue(opt_line.startswith(b"HTTP/1.0 204"), opt_line)

        nf_line, _, _ = self.raw_request(b"GET", b"/does-not-exist-8121")
        self.assertTrue(nf_line.startswith(b"HTTP/1.0 404"), nf_line)

        bad_line, _, _ = self.raw_request(b"POST", b"/v1/chat/completions", b"{bad json")
        self.assertTrue(bad_line.startswith(b"HTTP/1.0 400"), bad_line)

    def test_messages_and_responses_sse_emit_chunked_terminator_on_success_and_error(self):
        msg_body = json.dumps({"model": "strata", "max_tokens": 20, "stream": True,
                               "messages": [{"role": "user", "content": "hi"}]}).encode()
        m_line, m_hdrs, m_raw = self.raw_request(b"POST", b"/v1/messages", msg_body)
        self.assertTrue(m_line.startswith(b"HTTP/1.1 200"), m_line)
        self.assertEqual(m_hdrs.get("transfer-encoding", "").lower(), "chunked")
        self.assertEqual(m_hdrs.get("connection", "").lower(), "close")
        _, m_term = decode_chunked(m_raw)
        self.assertTrue(m_term, m_raw[-40:])

        resp_body = json.dumps({"model": "strata", "input": "hi", "max_output_tokens": 20, "stream": True}).encode()
        r_line, r_hdrs, r_raw = self.raw_request(b"POST", b"/v1/responses", resp_body)
        self.assertTrue(r_line.startswith(b"HTTP/1.1 200"), r_line)
        self.assertEqual(r_hdrs.get("transfer-encoding", "").lower(), "chunked")
        self.assertEqual(r_hdrs.get("connection", "").lower(), "close")
        _, r_term = decode_chunked(r_raw)
        self.assertTrue(r_term, r_raw[-40:])

        # Error paths mid-stream must still emit the terminating 0\r\n\r\n chunk.
        from unittest import mock

        def boom(*a, **kw):
            raise RuntimeError("injected mid-stream failure")

        with mock.patch.object(self.svc, "run", side_effect=boom):
            em_line, em_hdrs, em_raw = self.raw_request(b"POST", b"/v1/messages", msg_body)
            self.assertTrue(em_line.startswith(b"HTTP/1.1 200"), em_line)
            self.assertEqual(em_hdrs.get("transfer-encoding", "").lower(), "chunked")
            _, em_term = decode_chunked(em_raw)
            self.assertTrue(em_term, em_raw[-40:])

            er_line, er_hdrs, er_raw = self.raw_request(b"POST", b"/v1/responses", resp_body)
            self.assertTrue(er_line.startswith(b"HTTP/1.1 200"), er_line)
            self.assertEqual(er_hdrs.get("transfer-encoding", "").lower(), "chunked")
            _, er_term = decode_chunked(er_raw)
            self.assertTrue(er_term, er_raw[-40:])


if __name__ == "__main__":
    unittest.main()
