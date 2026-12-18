"""SSE socket framing and speculative token-burst queue draining in serve/server.py.

Covers three invariants on the streaming path:
  * accepted HTTP connections enable TCP_NODELAY (`Handler.disable_nagle_algorithm = True`);
  * the closing OpenAI SSE frame coalesces the final finish/usage chunk(s) and `data: [DONE]` into one socket write;
  * `StrataEngine.generate()` yields the first token immediately without waiting for more output, drains already-queued
    `"T "` burst lines via `get_nowait()`, and honours `cancel` mid-burst.

No GPU or model is used.
"""
import io
import json
import queue
import socket
import sys
import threading
import unittest
from pathlib import Path
from unittest import mock
import urllib.request

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve import server  # noqa: E402
from serve.frontend import ChatTemplate  # noqa: E402
from serve.server import ByteTokenizer, MockEngine, Service, serve  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


class CountingQueue(queue.Queue):
    def __init__(self):
        super().__init__()
        self.timed_gets = 0
        self.nowait_gets = 0

    def get(self, block=True, timeout=None):
        if block:
            self.timed_gets += 1
        else:
            self.nowait_gets += 1
        return super().get(block=block, timeout=timeout)


def _bare_engine(lines_q):
    engine = object.__new__(server.StrataEngine)
    engine.proc = mock.Mock()
    engine.proc.poll.return_value = None
    engine.proc.stdin = io.StringIO()
    engine.lines = lines_q
    engine.can_stop = True
    engine.silence_s = 10.0
    engine.log_path = None
    engine.batch = 0
    engine.last = {}
    return engine


class SseNodelayAndCoalescing(unittest.TestCase):
    def _start_server(self):
        tok = ByteTokenizer()
        svc = Service(MockEngine(tok, "</think>\n\nhello world", max_context=4096), tok,
                      ChatTemplate(ROOT / "serve/chat_template.jinja"))
        httpd = serve(svc, port=0)
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)
        return httpd

    def test_handler_enables_tcp_nodelay(self):
        httpd = self._start_server()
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
            raw = resp.read()
        self.assertIn(b"data: [DONE]\n\n", raw)
        self.assertTrue(httpd.RequestHandlerClass.disable_nagle_algorithm)
        self.assertEqual(len(seen), 1)
        self.assertNotEqual(seen[0], 0, "accepted HTTP stream socket must have TCP_NODELAY enabled")

    def test_closing_usage_and_done_coalesced_into_one_write(self):
        httpd = self._start_server()
        writes = []
        orig_sse = httpd.RequestHandlerClass._sse

        def tracked_sse(handler):
            orig_sse(handler)
            real_write = handler.wfile.write

            def record_write(data):
                writes.append(bytes(data))
                return real_write(data)

            handler.wfile.write = record_write

        httpd.RequestHandlerClass._sse = tracked_sse
        url = f"http://127.0.0.1:{httpd.server_address[1]}/v1/chat/completions"

        for include_usage, expected_tail_frames in ((True, 3), (False, 2)):
            with self.subTest(include_usage=include_usage):
                writes.clear()
                extra = {"stream_options": {"include_usage": True}} if include_usage else {}
                body = json.dumps({"model": "m", "messages": [{"role": "user", "content": "hi"}],
                                   "max_tokens": 64, "stream": True, **extra}).encode()
                req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
                with urllib.request.urlopen(req, timeout=15) as resp:
                    frames = [x[len("data: "):] for x in resp.read().decode().split("\n\n") if x.startswith("data: ")]
                self.assertEqual(frames[-1], "[DONE]")
                parsed = [json.loads(x) for x in frames[:-1]]
                self.assertGreater(len(writes), 1, "content tokens must still flush immediately before the end")
                self.assertTrue(all(b"data: [DONE]" not in w for w in writes[:-1]))
                self.assertTrue(writes[-1].endswith(b"data: [DONE]\n\n"))
                self.assertEqual(writes[-1].count(b"\n\n"), expected_tail_frames,
                                 "closing finish/usage chunk(s) and [DONE] must share one socket write")
                if include_usage:
                    self.assertEqual(parsed[-1]["choices"], [])
                    self.assertNotIn("usage", parsed[-2])
                    self.assertGreater(parsed[-1]["usage"]["completion_tokens"], 0)
                else:
                    self.assertEqual(parsed[-1]["choices"][0]["finish_reason"], "stop")
                    self.assertGreater(parsed[-1]["usage"]["completion_tokens"], 0)


class SpeculativeBurstQueueDrain(unittest.TestCase):
    def test_first_token_yields_immediately_and_burst_drains_without_timed_waits(self):
        q = CountingQueue()
        engine = _bare_engine(q)
        cancel = threading.Event()
        q.put("T 65\n")

        gen = engine.generate([1, 2], 16, {}, cancel)
        # Only one token is queued so far: generate() must yield it at once without waiting for a second line.
        self.assertEqual(next(gen), 65)
        self.assertTrue(q.empty())

        # Simulate a speculative verify round flushing 8 accepted tokens and DONE together.
        for tid in range(66, 74):
            q.put(f"T {tid}\n")
        q.put("DONE 9 2 1 1 stop\n")
        q.timed_gets = 0
        q.nowait_gets = 0

        rest = list(gen)
        self.assertEqual(rest, [66, 67, 68, 69, 70, 71, 72, 73])
        self.assertEqual(engine.last.get("finish"), "stop")
        self.assertEqual(engine.last.get("generated"), 9)
        self.assertEqual(q.timed_gets, 0, "already-queued burst lines must drain via get_nowait()")
        self.assertEqual(q.nowait_gets, 9)

    def test_mid_burst_cancel_stops_yielding_and_drains_engine(self):
        q = CountingQueue()
        engine = _bare_engine(q)
        cancel = threading.Event()
        for tid in (80, 81, 82, 83):
            q.put(f"T {tid}\n")
        q.put("DONE 2 2 1 1 cancel\n")

        gen = engine.generate([1, 2], 16, {}, cancel)
        self.assertEqual(next(gen), 80)
        self.assertEqual(next(gen), 81)
        cancel.set()
        self.assertEqual(list(gen), [])
        self.assertIn("STOP\n", engine.proc.stdin.getvalue())
        self.assertTrue(q.empty())
        self.assertEqual(engine.last.get("finish"), "cancel")

    def test_custom_non_queue_lines_object_remains_compatible(self):
        lines = mock.Mock()
        lines.get.side_effect = ["T 90\n", "DONE 1 2 1 1 stop\n"]
        engine = _bare_engine(lines)
        self.assertEqual(list(engine.generate([1], 4, {}, threading.Event())), [90])
        self.assertEqual(engine.last.get("finish"), "stop")


if __name__ == "__main__":
    unittest.main()
