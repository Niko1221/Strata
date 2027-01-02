"""STRATA_ASYNC_COMPACT (serve/async_compact.py, off by default, LOSSY).  End to end on the mock engine: no GPU, no model."""
import http.client
import json
import sys
import threading
import time
import unittest
from pathlib import Path

TERMINAL = Path(__file__).resolve().parents[1]
if str(TERMINAL) not in sys.path:
    sys.path.insert(0, str(TERMINAL))

from serve import async_compact as ac
from serve.frontend import ChatTemplate
from serve.server import ByteTokenizer, MockEngine, Service, serve

ASK = "Create a detailed summary of the conversation so far."


class Counting(MockEngine):
    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.runs = 0

    def generate(self, *a, **kw):
        self.runs += 1
        return super().generate(*a, **kw)


class Pure(unittest.TestCase):
    def setUp(self):
        self.addCleanup(ac.configure, {}, lambda m: None)

    def test_off_by_default(self):
        said = []
        for env in ({}, {"STRATA_ASYNC_COMPACT": "0"}, {"STRATA_ASYNC_COMPACT": "x"}):
            self.assertFalse(ac.configure(env, say=said.append))
        self.assertEqual(said, [])

    def test_start_line_says_lossy(self):
        said = []
        self.assertTrue(ac.configure({"STRATA_ASYNC_COMPACT": "1000"}, say=said.append))
        self.assertIn("STRATA_ASYNC_COMPACT=1000", said[0])
        self.assertIn("LOSSY", said[0])

    def test_key_and_instruction(self):
        a = [{"role": "user", "content": "do  it"}, {"role": "assistant", "content": "ok", "reasoning_content": "x"}]
        b = [{"role": "user", "content": "do it"}, {"role": "assistant", "content": "ok"}]
        self.assertEqual(ac.conversation_key(a), ac.conversation_key(b))
        self.assertNotEqual(ac.conversation_key(a), ac.conversation_key(b[:1]))
        self.assertEqual(ac.instruction_of([{"role": "user", "content": ASK}]), ASK)
        self.assertIsNone(ac.instruction_of([{"role": "user", "content": "hi"}]))
        self.assertIsNone(ac.instruction_of([{"role": "assistant", "content": ASK}]))


class EndToEnd(unittest.TestCase):
    def setUp(self):
        self.addCleanup(ac.configure, {}, lambda m: None)

    def start(self, tokens):
        ac.configure({"STRATA_ASYNC_COMPACT": str(tokens)} if tokens else {}, say=lambda m: None)
        tok = ByteTokenizer()
        self.engine = Counting(tok, "a short answer", max_context=16384)
        svc = Service(self.engine, tok, ChatTemplate(TERMINAL / "serve/chat_template.jinja"))
        httpd = serve(svc, port=0)
        self.addCleanup(lambda: (httpd.shutdown(), httpd.server_close()))
        return httpd

    def ask(self, httpd, messages):
        conn = http.client.HTTPConnection("127.0.0.1", httpd.server_address[1], timeout=30)
        try:
            conn.request("POST", "/v1/chat/completions",
                         json.dumps({"messages": messages, "max_tokens": 200, "reasoning_effort": "none"}),
                         {"Content-Type": "application/json"})
            r = conn.getresponse()
            body = r.read().decode()
            self.assertEqual(r.status, 200, body)
            return json.loads(body)["choices"][0]["message"]["content"]
        finally:
            conn.close()

    def wait_written(self, before):
        until = time.monotonic() + 20
        while ac.stats["written"] == before and time.monotonic() < until:
            time.sleep(0.05)
        self.assertEqual(ac.stats["written"], before + 1)

    def test_the_summary_is_written_ahead_and_served(self):
        httpd = self.start(10)
        history = [{"role": "user", "content": "first task"}]
        history.append({"role": "assistant", "content": self.ask(httpd, history)})
        history.append({"role": "user", "content": ASK})
        summary = self.ask(httpd, history)                     # the first compaction: generated, the instruction learned
        self.assertEqual(self.engine.runs, 2)
        written = ac.stats["written"]
        history = [{"role": "user", "content": "second task"}]
        history.append({"role": "assistant", "content": self.ask(httpd, history)})
        self.wait_written(written)
        self.assertEqual(self.engine.runs, 4)                  # the turn and the background run
        history.append({"role": "user", "content": ASK})
        self.assertEqual(self.ask(httpd, history), summary)
        self.assertEqual(self.engine.runs, 4)                  # served without the engine
        history[0]["content"] = "another task"
        self.ask(httpd, history)
        self.assertEqual(self.engine.runs, 5)                  # another conversation: generated

    def test_off_and_below_the_threshold_nothing_runs_ahead(self):
        for tokens in (0, 100000):
            httpd = self.start(tokens)
            history = [{"role": "user", "content": ASK}]
            self.ask(httpd, history)
            self.ask(httpd, [{"role": "user", "content": "a task"}])
            time.sleep(0.3)
            self.assertEqual(self.engine.runs, 2)

    def test_a_new_request_cancels_the_background_run(self):
        ac.configure({"STRATA_ASYNC_COMPACT": "1"}, say=lambda m: None)
        job = ac.state["job"] = threading.Event()
        ac.on_request()
        self.assertTrue(job.is_set())


if __name__ == "__main__":
    unittest.main()
