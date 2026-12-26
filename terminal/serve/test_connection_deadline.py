"""A client that has stopped does not own a handler thread, and does not own the engine's single turn.

The handler's connection has a deadline (PEER_STALL_S, STRATA_PEER_STALL_S): the longest a socket operation may block
with nothing moving either way.  Two peers that used to hold on for good:

  * one that connects and sends nothing at all - not even a request line;
  * one that asks for a streamed answer and then never reads it, which blocks the write while the generator is
    suspended inside the turn that holds the engine.

A client that is still working is never cut off: this is a deadline for one stalled operation, not a bound on a
request, and a peer that keeps sending or reading never reaches it.

    python -m unittest serve.test_connection_deadline -v
"""
import contextlib
import io
import json
import socket
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

import serve.server as server
from serve.frontend import ChatTemplate
from serve.server import ByteTokenizer, MockEngine, QueueWaitExpired, Service, serve

ROOT = Path(__file__).resolve().parent.parent
STALL = 1.0                                     # the deadline under test: the tests must not wait for the default
LONG = "the quick brown fox jumps over the lazy dog. " * 4000   # a script whose SSE encoding outruns the socket buffers


def wire(body) -> bytes:
    b = json.dumps(body).encode()
    return (b"POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\n"
            b"Content-Length: " + str(len(b)).encode() + b"\r\n\r\n" + b)


class PeerStall(unittest.TestCase):
    def server(self, script: str):
        """A server whose handler was built with the short deadline.  PEER_STALL_S is read where the handler class is
        made, so it has to be patched around serve() rather than around the requests."""
        with mock.patch.object(server, "PEER_STALL_S", STALL):
            tok = ByteTokenizer()
            svc = Service(MockEngine(tok, script, max_context=65536), tok,
                          ChatTemplate(ROOT / "serve/chat_template.jinja"))
            httpd = serve(svc, port=0)
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)
        return httpd.server_address[1]

    def test_a_client_that_says_nothing_is_let_go(self):
        port = self.server("hello there")
        s = socket.create_connection(("127.0.0.1", port), timeout=30)
        try:
            s.settimeout(20.0)
            t0 = time.monotonic()
            try:
                first = s.recv(1)              # nothing to read: the server ends the connection instead of waiting
            except socket.timeout:
                self.fail("the connection was still held: the handler thread is parked on a client that said nothing")
            took = time.monotonic() - t0
            self.assertEqual(first, b"", "the connection is ended, nothing is sent to a client that made no request")
            self.assertGreaterEqual(took, STALL * 0.5, "the deadline, not a race")
            self.assertLess(took, 10, "it has to be let go at the deadline")
        finally:
            s.close()

    def test_a_stream_nobody_reads_does_not_hold_the_turn(self):
        port = self.server(LONG)
        slow = socket.create_connection(("127.0.0.1", port), timeout=30)
        other = None
        try:
            slow.sendall(wire({"messages": [{"role": "user", "content": "hi"}], "max_tokens": 20000, "stream": True}))
            slow.settimeout(10.0)
            self.assertTrue(slow.recv(256).startswith(b"HTTP/1.1 200"), "the stream has to open")
            # from here the client reads nothing, so the server's write blocks with the turn held
            time.sleep(0.5)
            other = socket.create_connection(("127.0.0.1", port), timeout=30)
            other.sendall(wire({"messages": [{"role": "user", "content": "hi"}], "max_tokens": 4}))
            other.settimeout(20.0)
            t0 = time.monotonic()
            answer = other.recv(256)
            took = time.monotonic() - t0
            self.assertTrue(answer.startswith(b"HTTP/1.0 200"), answer)
            self.assertLess(took, 15, "the second client waited for the turn a stalled stream was holding")
        finally:
            # closing them releases the server side whatever state it is in, so a failing run cannot park a thread
            slow.close()
            if other is not None:
                other.close()

    def test_a_slow_but_reading_client_is_served(self):
        # the deadline is per socket operation, so reading a little at a time is not a stall: this one reads the whole
        # stream, slowly, and has to get all of it
        port = self.server("the quick brown fox jumps over the lazy dog. " * 100)
        s = socket.create_connection(("127.0.0.1", port), timeout=30)
        try:
            s.sendall(wire({"messages": [{"role": "user", "content": "hi"}], "max_tokens": 20000, "stream": True}))
            s.settimeout(30.0)
            seen = b""
            while b"data: [DONE]" not in seen:
                piece = s.recv(8192)
                if not piece:
                    break
                seen += piece
                time.sleep(0.02)               # a reader slower than the writer, but always reading
            self.assertIn(b"data: [DONE]", seen)
        finally:
            s.close()

    def test_the_deadline_can_be_switched_off(self):
        # 0 means the old behaviour (wait for ever), which is what #1317 chose for the engine's own reads
        with mock.patch.object(server, "PEER_STALL_S", None):
            tok = ByteTokenizer()
            svc = Service(MockEngine(tok, "hello there", max_context=4096), tok,
                          ChatTemplate(ROOT / "serve/chat_template.jinja"))
            httpd = serve(svc, port=0)
        try:
            self.assertIsNone(httpd.RequestHandlerClass.timeout)
            s = socket.create_connection(("127.0.0.1", httpd.server_address[1]), timeout=30)
            try:
                s.sendall(wire({"messages": [{"role": "user", "content": "hi"}], "max_tokens": 4}))
                s.settimeout(20.0)
                self.assertTrue(s.recv(256).startswith(b"HTTP/1.0 200"))
            finally:
                s.close()
        finally:
            httpd.shutdown()
            httpd.server_close()


class StreamFraming(unittest.TestCase):
    """A stream is HTTP/1.1 and chunked, so each event is a finished chunk. A response that is not a stream stays
    HTTP/1.0. Both still say Connection: close."""

    def server(self):
        with mock.patch.object(server, "PEER_STALL_S", STALL):
            tok = ByteTokenizer()
            svc = Service(MockEngine(tok, "hello", max_context=4096), tok,
                          ChatTemplate(ROOT / "serve/chat_template.jinja"))
            httpd = serve(svc, port=0)
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)
        return httpd.server_address[1]

    def read_all(self, sock) -> bytes:
        sock.settimeout(20.0)
        seen = b""
        while True:
            piece = sock.recv(8192)
            if not piece:
                break
            seen += piece
        return seen

    def test_a_stream_is_chunked_and_ends_with_done(self):
        port = self.server()
        s = socket.create_connection(("127.0.0.1", port), timeout=30)
        try:
            s.sendall(wire({"messages": [{"role": "user", "content": "hi"}], "max_tokens": 20, "stream": True}))
            raw = self.read_all(s)
        finally:
            s.close()
        head, _, body = raw.partition(b"\r\n\r\n")
        self.assertTrue(head.startswith(b"HTTP/1.1 200"), head)
        self.assertIn(b"Transfer-Encoding: chunked", head)
        self.assertIn(b"Connection: close", head)
        self.assertNotIn(b"Content-Length", head)
        self.assertIn(b"data: [DONE]", body)
        self.assertTrue(body.endswith(b"0\r\n\r\n"), body[-24:])

    def test_a_finished_answer_stays_http10(self):
        port = self.server()
        s = socket.create_connection(("127.0.0.1", port), timeout=30)
        try:
            s.sendall(wire({"messages": [{"role": "user", "content": "hi"}], "max_tokens": 4}))
            raw = self.read_all(s)
        finally:
            s.close()
        head, _, _body = raw.partition(b"\r\n\r\n")
        self.assertTrue(head.startswith(b"HTTP/1.0 200"), head)
        self.assertNotIn(b"Transfer-Encoding", head)
        self.assertIn(b"Connection: close", head)


class DeepSeekToolThinkCap(unittest.TestCase):
    def test_only_a_long_deepseek_tool_request_is_shortened(self):
        cap = server.deepseek_tool_think_cap
        self.assertEqual(cap("deepseek41", 51972, 192840, True), 256)
        self.assertEqual(cap("deepseek41", 51972, 65536, True), 3909)
        self.assertEqual(cap("deepseek41", 51972, 65535, True), 51972)
        self.assertEqual(cap("deepseek41", 800, 192840, True), 800)
        self.assertEqual(cap("deepseek41", 51972, 192840, False), 51972)
        self.assertEqual(cap("qwen4", 51972, 192840, True), 51972)
        self.assertEqual(cap(None, 51972, 192840, True), 51972)
        self.assertIsNone(cap("deepseek41", None, 192840, True))

    def test_clock_boost_targets_only_the_named_cards(self):
        with mock.patch.object(server.subprocess, "run") as run:
            server.boost_card_clocks("0, 3, 4", ms=1500)
        exe = Path(__file__).resolve().parent.parent / "v100-clock-burn"
        if not exe.is_file():
            run.assert_not_called()
            return
        cmd = run.call_args.args[0]
        self.assertEqual(cmd[0], str(exe))
        self.assertEqual(cmd[1:], ["1500", "0", "3", "4"])
        self.assertEqual(run.call_args.kwargs["env"]["CUDA_DEVICE_ORDER"], "PCI_BUS_ID")
        server.boost_card_clocks("")
        self.assertEqual(run.call_count, 1)
        self.assertNotIn("CUDA_VISIBLE_DEVICES", run.call_args.kwargs["env"])

    def test_clock_hold_repeats_until_stopped(self):
        exe = Path(__file__).resolve().parent.parent / "v100-clock-burn"
        stop = threading.Event()
        seen = []

        def run(cmd, **_kw):
            seen.append(list(cmd))
            if len(seen) >= 2:
                stop.set()

        with mock.patch.object(server.subprocess, "run", side_effect=run), \
                mock.patch.object(server, "sample_cards", return_value=None):   # no reading: every tick burns
            server.hold_card_clocks("0,3,4", stop, ms=200, every_s=0.01)
        if not exe.is_file():
            self.assertEqual(seen, [])
            return
        self.assertEqual(len(seen), 2)
        self.assertEqual(seen[0][1:], ["200", "0", "3", "4"])
        self.assertEqual(seen[1][1:], ["200", "0", "3", "4"])
        already = threading.Event()
        already.set()
        with mock.patch.object(server.subprocess, "run") as parked, \
                mock.patch.object(server, "sample_cards", return_value=None):
            server.hold_card_clocks("0,3,4", already, ms=200, every_s=0.01)
        parked.assert_not_called()

    def test_the_hold_burns_only_where_the_clock_can_rise(self):
        """A card at its top clock, or one the power cap holds back, gets no burn: it cannot rise, and the burn
        takes the model's time slice and adds to the load the cap measures.  A card at 1230 does."""
        exe = Path(__file__).resolve().parent.parent / "v100-clock-burn"
        stop = threading.Event()
        seen = []

        def run(cmd, **_kw):
            seen.append(list(cmd))
            stop.set()

        reading = [{"index": 0, "mhz": 1380.0, "max_mhz": 1380.0, "w": 140.0, "limit_w": 150.0, "c": 70.0, "busy": 90.0, "capped": False},
                   {"index": 3, "mhz": 1230.0, "max_mhz": 1380.0, "w": 110.0, "limit_w": 150.0, "c": 70.0, "busy": 60.0, "capped": False},
                   {"index": 4, "mhz": 1150.0, "max_mhz": 1380.0, "w": 150.0, "limit_w": 150.0, "c": 70.0, "busy": 90.0, "capped": True}]
        samples = []
        with mock.patch.object(server.subprocess, "run", side_effect=run), \
                mock.patch.object(server, "sample_cards", return_value=reading):
            server.hold_card_clocks("0,3,4", stop, ms=200, every_s=0.01, samples=samples)
        self.assertEqual(samples, [reading])
        if not exe.is_file():
            self.assertEqual(seen, [])
            return
        self.assertEqual([c[1:] for c in seen], [["200", "3"]])

    def test_a_reading_of_the_cards(self):
        text = ("0, 1230, 1380, 148.5, 150.00, 78, 95, Active, Not Active, Not Active\n"
                "3, 1380, 1380, 100.1, 150.00, 70, 40, Not Active, Not Active, Active\n")
        done = mock.Mock(returncode=0, stdout=text)
        with mock.patch.object(server.subprocess, "run", return_value=done) as run:
            rows = server.sample_cards("0,3")
        self.assertEqual(run.call_args.args[0][:3], ["nvidia-smi", "-i", "0,3"])
        self.assertIn("clocks_event_reasons.sw_power_cap", run.call_args.args[0][3])
        self.assertEqual([(r["index"], r["mhz"], r["max_mhz"], r["capped"]) for r in rows],
                         [(0, 1230.0, 1380.0, True), (3, 1380.0, 1380.0, True)])
        self.assertEqual(rows[0]["w"], 148.5)
        line = server.card_samples_text([rows, [dict(r, mhz=1300.0, w=120.0) for r in rows]])
        self.assertIn("GPU 0 1230/1265/1300 MHz, 148 of 150 W, 78 C, cap active in 100% of 2", line)
        self.assertIn("GPU 3 1300/1340/1380 MHz", line)
        with mock.patch.object(server.subprocess, "run", return_value=mock.Mock(returncode=1, stdout="")):
            self.assertIsNone(server.sample_cards("0"))
        self.assertIsNone(server.sample_cards(""))

    def test_the_thinking_gives_up_its_tokens_once_the_read_ate_the_window(self):
        """2026-12-25 12:27: a 183k read took 276 s of the client's 295 s; the 256-token thinking and its second
        pass took 10 more, and the tool call was cut at 598 tokens."""
        cap = server.think_cap_after_read
        self.assertEqual(cap(256, 60.0), 256)             # room for the thinking and the answer
        self.assertEqual(cap(256, 40.0), 256)
        self.assertEqual(cap(256, 35.0), int((35.0 - 25.0 - 4.0) * 35.0))
        self.assertEqual(cap(256, 19.0), 1)               # the thinking closes at its first token
        self.assertEqual(cap(56057, 35.0), int((35.0 - 25.0 - 4.0) * 35.0))
        self.assertEqual(cap(1, 10.0), 1)
        self.assertIsNone(cap(None, 10.0))
        self.assertEqual(cap(0, 10.0), 0)


class ClientWindow(unittest.TestCase):
    """STRATA_CLIENT_WALL_S: a request queued until its window cannot cover a read and an answer is let go at once."""

    def setUp(self):
        tok = ByteTokenizer()
        self.svc = Service(MockEngine(tok, "ok"), tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        self.svc.fifo.acquire()                           # another request holds the turn
        self.addCleanup(self.svc.fifo.release)
        p = mock.patch.object(server, "QUEUE_BEAT_S", 0.05)
        p.start()
        self.addCleanup(p.stop)

    def test_a_queued_request_out_of_window_is_let_go(self):
        with mock.patch.object(server, "CLIENT_WALL_S", 0.3), mock.patch.object(server, "QUEUE_MIN_ROOM_S", 0.15):
            run = self.svc.run(self.svc.tok.encode("hi"), False, None, 8, {}, threading.Event())
            self.assertEqual(next(run), ("ping", None))
            with self.assertRaises(QueueWaitExpired) as caught:
                list(run)
            self.assertIn("window is left", str(caught.exception))
        self.assertEqual(self.svc.status["queued"], 0)
        self.assertTrue(self.svc.fifo.locked())            # still the other request's

    def test_the_turn_is_given_back_when_the_engine_frees_too_late(self):
        class Fifo:
            def __init__(self):
                self.calls = 0
                self.releases = 0

            def acquire(self, timeout=None):
                self.calls += 1
                if self.calls < 2:
                    return False
                server.QUEUE_MIN_ROOM_S = 10.5                # the window ran out while this one waited
                return True

            def release(self):
                self.releases += 1

            def locked(self):
                return False

        fifo = Fifo()
        self.svc.fifo = fifo                              # the real lock stays held for the cleanup to release
        with mock.patch.object(server, "CLIENT_WALL_S", 10.0), mock.patch.object(server, "QUEUE_MIN_ROOM_S", 0.5):
            run = self.svc.run(self.svc.tok.encode("hi"), False, None, 8, {}, threading.Event())
            self.assertEqual(next(run), ("ping", None))
            with self.assertRaises(QueueWaitExpired):
                list(run)
            self.assertEqual(server.QUEUE_MIN_ROOM_S, 10.5)
        self.assertEqual(fifo.releases, 1)                # the turn it took for a moment is given back
        self.assertEqual(self.svc.status["queued"], 0)

    def test_without_a_window_a_queued_request_waits_as_before(self):
        with mock.patch.object(server, "CLIENT_WALL_S", 0.0):
            run = self.svc.run(self.svc.tok.encode("hi"), False, None, 8, {}, threading.Event())
            pings = [next(run) for _ in range(3)]
        self.assertEqual(pings, [("ping", None)] * 3)
        self.assertEqual(self.svc.status["queued"], 1)
        run.close()
        self.assertEqual(self.svc.status["queued"], 0)

    def test_the_thinking_closes_at_once_when_the_read_ate_the_window(self):
        """The whole path: the read leaves almost none of the window, the budget is 256, and the reply still
        answers - the thinking closes at its first token, and the answer follows in the second pass."""
        tok = ByteTokenizer()
        eng = MockEngine(tok, ["planning " * 100, "the answer"], delay_s=0.2)   # 0.2 s before the first token: the read
        svc = Service(eng, tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        printed = io.StringIO()
        with mock.patch.object(server, "CLIENT_WALL_S", 0.4), mock.patch.object(server, "QUEUE_MIN_ROOM_S", 0.0), \
                contextlib.redirect_stdout(printed):
            out = list(svc.run(tok.encode("hi"), True, None, 256, {"reasoning_budget_tokens": 256}, threading.Event()))
        self.assertEqual(out[-1][0], "done")
        self.assertEqual(out[-1][1]["finish"], "stop")
        content = "".join(e.text for k, e in out if k == "event" and e.kind == "content")
        reasoning = "".join(e.text for k, e in out if k == "event" and e.kind == "reasoning")
        self.assertIn("the answer", content)
        self.assertLess(len(reasoning), 80)                # a token and the wrap-up, not 256 tokens of thinking
        self.assertIn("thinking capped at 1 of budget 128 after the read", printed.getvalue())   # 256, less the answer's room
        self.assertIn("thinking budget reached (1 tokens): wrapping up the thinking", printed.getvalue())


class PingChunk(unittest.TestCase):
    """STRATA_SSE_PING_CHUNK: on the chat route the ping SSE_PING_S or more after the last one goes out as a chunk with
    an empty delta, because an idle timer that counts chunks never saw the comment (Grok Build's "inference idle timeout
    after 300s with no chunks" ended a 276k-token read on 2026-12-25).  The other pings stay comments, and the role chunk
    still opens the answer."""

    ROLE = {"role": "assistant", "content": ""}

    def chunks(self, on, content="hi", pings=4, structured=False):
        from serve.frontend import Event
        from serve.structured import prepare_format
        clock = [100.0]
        done = ("done", {"finish": "stop", "completion_tokens": 1, "prompt_tokens": 3})

        def run(*args, **kw):
            for _ in range(pings):
                clock[0] += 10.0                       # the engine's heartbeat, every KEEPALIVE_S, while the prompt is read
                yield "ping", None
            yield "event", Event("content", content)
            yield done

        svc = mock.Mock()
        svc.engine = None
        svc.model_for.return_value = "m"
        svc.run.side_effect = run
        fmt = {"type": "json_schema", "json_schema": {"name": "p", "strict": True,
               "schema": {"type": "object", "properties": {"a": {"type": "string"}}, "required": ["a"], "additionalProperties": False}}}
        _, validator = prepare_format(fmt, [{"role": "user", "content": "x"}]) if structured else (None, None)
        with mock.patch.object(server, "SSE_PING_CHUNK", on), \
             mock.patch.object(server.time, "monotonic", side_effect=lambda: clock[0]):
            out = server.openai_chunks(svc, {}, [1, 2, 3], False, None, 16, None)
            return list(server.structured_chunks(out, validator) if structured else out)

    def test_the_pings_stay_comments_by_default(self):
        out = self.chunks(False)
        self.assertEqual(out[:4], [None] * 4)
        self.assertEqual(out[4]["choices"][0]["delta"], self.ROLE)
        self.assertEqual(out[5]["choices"][0]["delta"], {"content": "hi"})

    def test_every_fifteen_seconds_a_ping_is_a_chunk_with_an_empty_delta(self):
        out = self.chunks(True)
        # the stream starts at 100 s: pings at 110 (10 s since the start: a comment), 120 (20 s: a chunk), 130, 140
        self.assertIsNone(out[0])
        self.assertIsNone(out[2])
        for c in (out[1], out[3]):
            self.assertEqual(c["object"], "chat.completion.chunk")
            self.assertEqual(c["choices"], [{"index": 0, "delta": {}, "finish_reason": None}])
            self.assertNotIn("prompt_progress", c)
        self.assertEqual(out[4]["choices"][0]["delta"], self.ROLE)         # the role chunk still opens the answer, once
        self.assertEqual(out[5]["choices"][0]["delta"], {"content": "hi"})
        self.assertEqual(sum(1 for c in out if c and c["choices"][0]["delta"].get("role")), 1)

    def test_a_structured_stream_passes_the_keep_alive_through_and_still_opens_with_the_role(self):
        out = self.chunks(True, content='{"a": "b"}', structured=True)
        keepalives = [c for c in out if c and c["choices"][0]["delta"] == {} and c["choices"][0]["finish_reason"] is None]
        self.assertEqual(len(keepalives), 2)
        first = next(c for c in out if c and c["choices"][0]["delta"])
        self.assertEqual(first["choices"][0]["delta"], self.ROLE)
        text = "".join(c["choices"][0]["delta"].get("content") or "" for c in out if c)
        self.assertEqual(text, '{"a":"b"}')                       # the validator's canonical form


if __name__ == "__main__":
    unittest.main()
