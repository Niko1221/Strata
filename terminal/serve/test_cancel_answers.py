"""A request the server cancels (the drain deadline, --shutdown-timeout) always gets an explicit answer on every API
route: HTTP 503 with Retry-After before the answer started, an error event after it.  It never ends as a successful
reply whose text was cut off, and it never ends without a reply.  A client that hung up gets no write at all."""
from __future__ import annotations

import contextlib
import http.client
import io
import json
import socket
import sys
import threading
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve.server import ByteTokenizer, Service, serve  # noqa: E402
from serve.server_parts.engines import ClientGone  # noqa: E402
from serve.test_responses import TEMPLATE, HeldEngine  # noqa: E402

CHAT = {"messages": [{"role": "user", "content": "hi"}], "reasoning_effort": "none", "max_tokens": 64}
ANTHROPIC = {"model": "m", "max_tokens": 64, "messages": [{"role": "user", "content": "hi"}]}


class CancelledByTheServer(unittest.TestCase):
    script = "</think>\n\nThe file says before."

    def setUp(self):
        self.tok = ByteTokenizer()
        self.engine = HeldEngine(self.tok, self.script, max_context=16384)
        self.svc = Service(self.engine, self.tok, TEMPLATE)
        self.httpd = serve(self.svc, port=0)
        self.port = self.httpd.server_address[1]

    def tearDown(self):
        self.engine.release.set()
        self.httpd.shutdown()
        self.httpd.server_close()

    def post(self, path, body):
        """(status, Retry-After, raw body)."""
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=30)
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                c.request("POST", path, body=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
                r = c.getresponse()
                return r.status, r.getheader("Retry-After"), r.read().decode()
        finally:
            c.close()

    def stop_during(self, path, body, drain=True):
        """post() and, while the engine holds the answer, run the shutdown's steps (as at a drain deadline)."""
        seen = {}

        def stop():
            self.engine.holding.wait(30)
            if drain:
                self.svc.begin_drain()
            seen["cancelled"] = self.svc.cancel_owned_requests()
        t = threading.Thread(target=stop)
        t.start()
        try:
            result = self.post(path, body)
        finally:
            t.join()
        self.assertEqual(seen, {"cancelled": 1})
        return result

    def assert_unavailable(self, status, retry_after, raw, code="server_draining"):
        self.assertEqual(status, 503, raw)
        self.assertEqual(retry_after, "1")
        body = json.loads(raw)
        self.assertEqual(body["error"]["type"], "server_error")
        self.assertEqual(body["error"]["code"], code)
        self.assertNotIn("choices", body)
        self.assertNotIn("content", body)

    # ---------------------------------------------------------------- /v1/chat/completions
    def test_chat_cancelled_mid_answer_is_a_503_not_a_cut_off_reply(self):
        self.assert_unavailable(*self.stop_during("/v1/chat/completions", CHAT))

    def test_chat_cancelled_before_the_first_token(self):
        self.engine.tokens = 0
        self.assert_unavailable(*self.stop_during("/v1/chat/completions", CHAT))

    def test_chat_cancelled_without_a_drain_names_no_drain(self):
        status, retry_after, raw = self.stop_during("/v1/chat/completions", CHAT, drain=False)
        self.assert_unavailable(status, retry_after, raw, code="server_error")
        self.assertNotIn("draining", json.loads(raw)["error"]["message"])

    def test_chat_stream_cancelled_mid_answer_ends_with_an_error(self):
        status, _, raw = self.stop_during("/v1/chat/completions", {**CHAT, "stream": True})
        self.assertEqual(status, 200)
        data = [json.loads(line[len("data: "):]) for line in raw.splitlines()
                if line.startswith("data: ") and line != "data: [DONE]"]
        self.assertEqual(data[-1]["error"]["code"], "server_draining")
        self.assertIn("draining", data[-1]["error"]["message"])
        finishes = [c["choices"][0].get("finish_reason") for c in data if c.get("choices")]
        self.assertFalse([f for f in finishes if f], finishes)  # no finish_reason that claims a whole answer
        self.assertTrue(raw.rstrip().endswith("data: [DONE]"))

    # ---------------------------------------------------------------- /v1/messages
    def test_anthropic_cancelled_mid_answer_is_a_503_not_a_cut_off_reply(self):
        self.assert_unavailable(*self.stop_during("/v1/messages", ANTHROPIC))

    def test_anthropic_stream_cancelled_mid_answer_ends_with_an_error_event(self):
        status, _, raw = self.stop_during("/v1/messages", {**ANTHROPIC, "stream": True})
        self.assertEqual(status, 200)
        events = [block.splitlines() for block in raw.split("\n\n") if block.startswith("event: ")]
        names = [lines[0][len("event: "):] for lines in events]
        self.assertEqual(names[-1], "error", names)
        self.assertNotIn("message_stop", names)
        self.assertIn("draining", json.loads(events[-1][1][len("data: "):])["error"]["message"])

    # ---------------------------------------------------------------- /v1/responses
    def test_responses_cancelled_without_a_drain_is_a_503(self):
        status, retry_after, raw = self.stop_during("/v1/responses", {"input": "hi", "reasoning": {"effort": "none"}},
                                                    drain=False)
        self.assert_unavailable(status, retry_after, raw, code="server_error")
        self.assertNotIn("output", json.loads(raw))

    def test_responses_without_a_final_result_is_a_500(self):
        def run(*args):
            yield "event", __import__("serve.responses", fromlist=["Event"]).Event("content", "partial")
        self.svc.run = run
        status, _, raw = self.post("/v1/responses", {"input": "hi"})
        self.assertEqual(status, 500, raw)
        body = json.loads(raw)
        self.assertEqual(body["error"]["type"], "server_error")
        self.assertIn("without a final result", body["error"]["message"])
        self.assertNotIn("output", body)

    # ---------------------------------------------------------------- while the request is prepared
    def test_a_cancel_while_the_request_is_prepared_is_answered(self):
        def cancelled_prepare(*args, **kw):
            self.svc.begin_drain()      # (the request was admitted before the drain began)
            self.svc.cancel_owned_requests()
            raise ClientGone()          # what a picture download or encode does when its request is cancelled
        for path, body in (("/v1/chat/completions", CHAT), ("/v1/messages", ANTHROPIC),
                           ("/v1/responses", {"input": "hi"})):
            with self.subTest(path=path):
                self.tearDown()
                self.setUp()            # a fresh server: the previous case left this one draining
                self.svc.prepare = cancelled_prepare
                self.assert_unavailable(*self.post(path, body))

    # ---------------------------------------------------------------- a client that hangs up
    def hang_up(self, path, body, draining):
        """A client sends a request and closes its socket while the engine holds it -> (raw reply, monitor state)."""
        self.svc.api_monitor = True
        data = json.dumps(body).encode()
        with contextlib.redirect_stdout(io.StringIO()):
            with socket.create_connection(("127.0.0.1", self.port), timeout=30) as s:
                s.sendall(f"POST {path} HTTP/1.1\r\nContent-Type: application/json\r\n"
                          f"Content-Length: {len(data)}\r\n\r\n".encode() + data)
                self.assertTrue(self.engine.holding.wait(30))
                if draining:
                    self.svc.begin_drain()
                s.shutdown(socket.SHUT_WR)
                reply = s.recv(65536)
            self.assertEqual(self.svc.wait_for_drain(30), 0)
            deadline = time.monotonic() + 30
            while "finished_at" not in self.svc.request_records()[0] and time.monotonic() < deadline:
                time.sleep(0.01)
        return reply, self.svc.request_records()[0]["state"]

    def test_a_client_that_hangs_up_gets_no_write_on_any_route(self):
        for path, body in (("/v1/chat/completions", CHAT), ("/v1/messages", ANTHROPIC),
                           ("/v1/responses", {"input": "hi", "reasoning": {"effort": "none"}})):
            for draining in (False, True):
                with self.subTest(path=path, draining=draining):
                    self.tearDown()
                    self.setUp()
                    reply, state = self.hang_up(path, body, draining)
                    self.assertEqual(reply, b"")
                    self.assertEqual(state, "disconnected")


if __name__ == "__main__":
    unittest.main()
