"""#10201: a client that hangs up while its prompt is being read must not hold up the request behind it.

The reporter's agent benchmark (Claude Code over /v1/messages, ~37K-token prompts, three conversations on one engine slot)
saw streams that never ended while the engine sat idle.  The server log showed six requests the clients gave up during the
prompt read (`done: 0 tokens ... (cancel, cancel=True)`), each just after another request arrived, but not who ended them.

These tests drive the real StrataEngine and Service over HTTP (the canary fake engine behind them, no GPU) and pin:
  * a streamed /v1/messages request cancelled during its prompt read frees the turn: the next request, sent at once, ends
    with message_stop (and so does one that was already waiting behind it);
  * the same when the cancelling client hangs up with a reset (a killed process) instead of a clean close;
  * the `done:` line of such a request says who ended it, which request it was and when, so the next report can tell a
    client that left from a request the server ended.
"""
import contextlib
import io
import json
import re
import socket
import struct
import threading
import time
import unittest
from pathlib import Path

from serve.frontend import ChatTemplate
from serve.server import ByteTokenizer, Service, serve
from serve.test_stream_ownership import FakeEngines


def message_body(text, max_tokens=64):
    return json.dumps({"model": "m", "stream": True, "max_tokens": max_tokens,
                       "messages": [{"role": "user", "content": text}]}).encode()


def open_stream(port, body):
    s = socket.create_connection(("127.0.0.1", port), timeout=30)
    s.sendall(b"POST /v1/messages HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nanthropic-version: 2023-06-01\r\n"
              b"Content-Length: %d\r\n\r\n" % len(body) + body)
    return s


def read_until(s, marker: bytes, timeout=30.0):
    """Bytes read from the stream until `marker` is in them (or the server closed it)."""
    s.settimeout(0.5)
    buf, end = b"", time.monotonic() + timeout
    while marker not in buf and time.monotonic() < end:
        try:
            chunk = s.recv(65536)
        except socket.timeout:
            continue
        if not chunk:
            break
        buf += chunk
    return buf


def reply_text(data: bytes) -> str:
    """The text a client assembles from the thinking / text deltas of a stream."""
    deltas = (json.loads(m.group(1))["delta"] for m in re.finditer(rb'data: (\{"type": "content_block_delta".*?\})\n', data))
    return "".join(d.get("thinking", "") + d.get("text", "") for d in deltas)


def hang_up(s, reset=False):
    if reset:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))    # close sends RST
    s.close()


class CancelInPrefill(FakeEngines, unittest.TestCase):
    SLOW = "KA0001 SLOWPREFILL " + "x" * 2600           # the fake's prompt read takes seconds: a cancel lands inside it

    def setUp(self):
        self.engines = self.make_engines(1, batch=0, step=0.004)
        self.engine = self.engines[0]
        self.svc = Service(self.engine, ByteTokenizer(), ChatTemplate(Path(__file__).parent / "chat_template.jinja"))
        self.httpd = serve(self.svc, port=0)
        self.port = self.httpd.server_address[1]
        self.log = io.StringIO()

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()
        self.cleanup_engines()

    def finish_stream(self, text, timeout=40.0):
        """A whole streamed request, as a client sees it: -> (the bytes, whether message_stop came)."""
        s = open_stream(self.port, message_body(text))
        try:
            data = read_until(s, b"message_stop", timeout)
        finally:
            s.close()
        return data, b"message_stop" in data

    def wait_until(self, what, cond, timeout=20.0):
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            if cond():
                return
            time.sleep(0.02)
        self.fail("timed out waiting for " + what)

    def cancel_during_prefill_then_next(self, reset):
        with contextlib.redirect_stdout(self.log):
            a = open_stream(self.port, message_body(self.SLOW))
            head = read_until(a, b"message_start", 20)
            self.assertIn(b"message_start", head, "the stream did not start")
            self.wait_until("the engine to start reading the prompt", lambda: self.svc.status["queued"] == 0
                            and getattr(self.engine, "progress", None) is not None)
            hang_up(a, reset)
            data, ok = self.finish_stream("say KA0002 please")          # at once, while the engine still stops the read
        self.assertTrue(ok, f"the request after a cancelled prompt read never ended: {data[-300:]!r}")
        self.assertIn("KA0002", reply_text(data))
        self.wait_until("the engine turn to be free", lambda: self.svc.fifo.acquire(blocking=False))
        self.svc.fifo.release()

    def test_next_request_ends_after_a_cancel_in_the_prompt_read(self):
        self.cancel_during_prefill_then_next(reset=False)

    def test_next_request_ends_after_a_reset_in_the_prompt_read(self):
        self.cancel_during_prefill_then_next(reset=True)

    def test_a_request_waiting_behind_the_cancelled_one_ends(self):
        results = {}
        with contextlib.redirect_stdout(self.log):
            a = open_stream(self.port, message_body(self.SLOW))
            read_until(a, b"message_start", 20)
            self.wait_until("the engine to start reading the prompt", lambda: getattr(self.engine, "progress", None) is not None)

            def waiting():
                results["b"] = self.finish_stream("say KA0003 please")
            tb = threading.Thread(target=waiting)
            tb.start()
            self.wait_until("the second request to queue", lambda: self.svc.status["queued"] >= 1)
            hang_up(a)
            tb.join(60)
            results["c"] = self.finish_stream("say KA0004 please")
        data, ok = results["b"]
        self.assertTrue(ok, f"the request that waited behind a cancelled prompt read never ended: {data[-300:]!r}")
        self.assertIn("KA0003", reply_text(data))
        self.assertTrue(results["c"][1], "and neither did the one after it")

    def test_several_cancels_in_a_row_leave_the_server_answering(self):
        with contextlib.redirect_stdout(self.log):
            for i in range(4):
                a = open_stream(self.port, message_body(self.SLOW.replace("KA0001", f"KA10{i:02d}")))
                read_until(a, b"message_start", 20)
                time.sleep(0.2 + 0.1 * i)
                hang_up(a, reset=bool(i % 2))
            data, ok = self.finish_stream("say KA0005 please")
        self.assertTrue(ok, f"no answer after four cancelled prompt reads: {data[-300:]!r}")

    def test_the_done_line_says_who_ended_the_request_which_one_it_was_and_when(self):
        with contextlib.redirect_stdout(self.log):
            a = open_stream(self.port, message_body(self.SLOW))
            read_until(a, b"message_start", 20)
            self.wait_until("the engine to start reading the prompt", lambda: getattr(self.engine, "progress", None) is not None)
            hang_up(a)
            self.wait_until("the cancelled request's done line", lambda: "cancel=True" in self.log.getvalue())
            self.finish_stream("say KA0006 please")
        done = [ln for ln in self.log.getvalue().splitlines() if ln.startswith("[strata] done:") and "cancel=True" in ln]
        self.assertTrue(done, self.log.getvalue())
        self.assertRegex(done[0], r"\((?:cancel|disconnect), cancel=True: (?:the client closed its connection \(seen by the 0\.5 s watcher\)"
                                  r"|writing to the client failed \(\w+\))\)")
        self.assertRegex(done[0], r"\[request [0-9a-f]{12}, \d{4}-\d\d-\d\d \d\d:\d\d:\d\d\]$")
        ok = [ln for ln in self.log.getvalue().splitlines() if ln.startswith("[strata] done:") and "cancel=False" in ln]
        self.assertTrue(ok and re.search(r"cancel=False\).* \[request [0-9a-f]{12}, ", ok[0]), ok)


class LowVramSaidInTheServerWindow(unittest.TestCase):
    """The engine warns of a nearly full card only in its own log; the server window (the one people read) says it too."""

    def narrate(self, engine_lines):
        import tempfile
        from serve import server
        with tempfile.TemporaryDirectory() as d:
            log = Path(d) / "engine.log"
            log.write_text("".join(ln + "\n" for ln in engine_lines), encoding="utf-8")
            done, out = threading.Event(), io.StringIO()
            with contextlib.redirect_stdout(out):
                t = threading.Thread(target=server.narrate_start, args=(str(log), 0, [], done, 100.0))
                t.start()
                time.sleep(1.5)                                  # the narrator polls the log every 0.5 s
                done.set()
                t.join(10)
        return out.getvalue()

    def test_a_nearly_full_card_is_said_once_with_the_engines_number(self):
        said = self.narrate(["strata generate: session is up (engine 0.1.84)",
                             "strata serve: 226 MiB of VRAM free with everything loaded - LOW: requests may stall; "
                             "add --vram-reserve-mib 414 to the config's args (or lower --max-context)"])
        self.assertEqual(said.count("only 226 MiB of video memory are free"), 1, said)
        self.assertIn("--vram-reserve-mib 414", said)

    def test_a_card_with_room_says_nothing(self):
        said = self.narrate(["strata serve: 740 MiB of VRAM free with everything loaded"])
        self.assertNotIn("video memory", said)


if __name__ == "__main__":
    unittest.main()
