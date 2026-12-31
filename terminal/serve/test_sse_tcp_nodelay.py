"""TCP_NODELAY on HTTP handler sockets in serve/server.py.

Covers two invariants on the streaming path:
  * `make_handler(...)` sets `Handler.disable_nagle_algorithm = True`;
  * accepted HTTP/1.1 chunked SSE connections (`POST /v1/chat/completions` with `"stream": true`) have
    `IPPROTO_TCP` / `TCP_NODELAY` enabled on `handler.connection` before response headers or chunked SSE
    frames are written, and stream valid SSE events through `data: [DONE]`.

No GPU or model is used.
"""
import json
import socket
import sys
import unittest
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve.frontend import ChatTemplate  # noqa: E402
from serve.server import ByteTokenizer, MockEngine, Service, make_handler, serve  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


class SseTcpNodelay(unittest.TestCase):
    def _make_service(self):
        tok = ByteTokenizer()
        return Service(MockEngine(tok, "</think>\n\nhello world", max_context=4096), tok,
                       ChatTemplate(ROOT / "serve/chat_template.jinja"))

    def test_handler_class_disables_nagle(self):
        handler_cls = make_handler(self._make_service())
        self.assertIs(handler_cls.disable_nagle_algorithm, True)

    def test_accepted_chunked_sse_socket_enables_tcp_nodelay(self):
        httpd = serve(self._make_service(), port=0)
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)

        seen = []
        orig_sse = httpd.RequestHandlerClass._sse

        def tracked_sse(handler):
            seen.append(handler.connection.getsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY))
            orig_sse(handler)

        httpd.RequestHandlerClass._sse = tracked_sse
        body = json.dumps({"model": "m", "messages": [{"role": "user", "content": "hi"}],
                           "max_tokens": 64, "stream": True}).encode()
        req = urllib.request.Request(f"http://127.0.0.1:{httpd.server_address[1]}/v1/chat/completions",
                                     data=body, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=15) as resp:
            transfer_encoding = resp.headers.get("Transfer-Encoding")
            raw = resp.read()

        self.assertEqual(transfer_encoding, "chunked")
        frames = [x[len("data: "):] for x in raw.decode("utf-8").split("\n\n") if x.startswith("data: ")]
        self.assertGreater(len(frames), 1)
        self.assertEqual(frames[-1], "[DONE]")
        for frame in frames[:-1]:
            self.assertEqual(json.loads(frame)["object"], "chat.completion.chunk")
        self.assertEqual(len(seen), 1)
        self.assertNotEqual(seen[0], 0, "accepted HTTP/1.1 chunked SSE socket must have TCP_NODELAY enabled")


if __name__ == "__main__":
    unittest.main()
