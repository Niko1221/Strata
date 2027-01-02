"""STRATA_PREFILL_TYPING (serve/prefill_warm.py, off by default).  No GPU, no model: the rule and the server on the mock engine."""
from __future__ import annotations

import json
import sys
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest import mock

TERMINAL = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TERMINAL))
from serve import prefill_warm  # noqa: E402
from serve.frontend import ChatTemplate  # noqa: E402
from serve.server import ByteTokenizer, MockEngine, Service, serve  # noqa: E402


class Logic(unittest.TestCase):
    def setUp(self):
        self.addCleanup(prefill_warm.configure, {}, lambda m: None)

    def test_off_by_default(self):
        said = []
        for env in ({}, {"STRATA_PREFILL_TYPING": ""}, {"STRATA_PREFILL_TYPING": "0"}):
            self.assertFalse(prefill_warm.configure(env, say=said.append))
        self.assertEqual(said, [])

    def test_start_line_and_floor(self):
        said = []
        self.assertTrue(prefill_warm.configure({"STRATA_PREFILL_TYPING": "1"}, say=said.append))
        self.assertIn("STRATA_PREFILL_TYPING=1", said[0])
        self.assertIn("BEFORE Send", said[0])
        for value, floor in (("", 512), ("100", 100), ("x", 512), ("0", 512)):
            prefill_warm.configure({"STRATA_PREFILL_TYPING_MIN": value}, say=said.append)
            self.assertEqual(prefill_warm.MIN_TOKENS, floor, value)

    def test_stable_prefix_is_the_common_start_minus_one(self):
        self.assertEqual(prefill_warm.stable_prefix([1, 2, 3, 4], [1, 2, 3, 9, 9]), 2)
        self.assertEqual(prefill_warm.stable_prefix([1], [1, 2]), 0)
        self.assertEqual(prefill_warm.stable_prefix([], [1]), 0)

    def test_probe_messages(self):
        m = [{"role": "system", "content": "s"}, {"role": "user", "content": "draft"}]
        self.assertEqual(prefill_warm.probe_messages(m)[-1]["content"], "draft" + prefill_warm.PROBE)
        self.assertEqual(m[-1]["content"], "draft")                          # the input is not changed
        self.assertIsNone(prefill_warm.probe_messages([{"role": "assistant", "content": "x"}]))
        self.assertIsNone(prefill_warm.probe_messages([{"role": "user", "content": [{"type": "image", "source": "u"}]}]))
        self.assertIsNone(prefill_warm.probe_messages([]))

    def test_gate_cancels_queued_reads_only(self):
        g = prefill_warm.Gate()
        a, b, c = threading.Event(), threading.Event(), threading.Event()
        g.begin(a)
        g.begin(b)
        self.assertTrue(a.is_set())
        g.probe = lambda ev: ev is not b                 # b has begun reading: left to end
        g.note_real()
        g.begin(c)
        self.assertFalse(b.is_set())
        g.note_real()
        self.assertTrue(c.is_set())
        g.end(b)


class RecordingEngine(MockEngine):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.calls = []

    def generate(self, ids, max_new, sampling, cancel, embeddings=None):
        self.calls.append({"max_new": max_new, "sampling": dict(sampling or {})})
        yield from super().generate(ids, max_new, sampling, cancel, embeddings)


class Wiring(unittest.TestCase):
    def setUp(self):
        self.addCleanup(prefill_warm.configure, {}, lambda m: None)

    def start(self, on, floor="100", api_key=""):
        prefill_warm.configure({"STRATA_PREFILL_TYPING": "1", "STRATA_PREFILL_TYPING_MIN": floor} if on else {},
                               say=lambda m: None)
        tok = ByteTokenizer()
        self.engine = RecordingEngine(tok, "</think>\n\nok", max_context=8192)
        self.svc = Service(self.engine, tok, ChatTemplate(TERMINAL / "serve/chat_template.jinja"))
        self.svc.api_key = api_key
        self.svc.api_monitor = True
        httpd = serve(self.svc, port=0)
        self.addCleanup(lambda: (httpd.shutdown(), httpd.server_close()))
        self.base = f"http://127.0.0.1:{httpd.server_address[1]}"

    def call(self, path, body=None, headers=None):
        req = urllib.request.Request(self.base + path, data=None if body is None else json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json", **(headers or {})})
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                return r.status, json.loads(r.read())
        except urllib.error.HTTPError as e:
            with e:
                return e.code, json.loads(e.read())

    def test_off_there_is_no_endpoint_and_nothing_runs(self):
        self.start(False)
        boom = mock.Mock(side_effect=AssertionError("the prefill code ran with the switch off"))
        with mock.patch.object(prefill_warm, "plan", boom), mock.patch.object(prefill_warm.GATE, "note_real", boom):
            status, _ = self.call("/v1/prefill", {"messages": [{"role": "user", "content": "x" * 900}]})
            self.assertEqual(status, 404)
            self.assertEqual(self.engine.calls, [])
            status, body = self.call("/v1/chat/completions", {"max_tokens": 8, "strata_prefill": True,
                                                              "messages": [{"role": "user", "content": "hi"}]})
            self.assertEqual(status, 200)
            self.assertEqual(self.engine.calls[0]["max_new"], 8)
        self.assertNotIn("prefill_typing", self.call("/health")[1])

    def test_on_a_draft_is_read_as_one_token_with_the_prefix_pinned(self):
        self.start(True)
        self.assertIs(self.call("/health")[1]["prefill_typing"], True)
        status, body = self.call("/v1/prefill", {"stream": True, "max_tokens": 400,
                                                 "messages": [{"role": "user", "content": "x" * 900}]})
        self.assertEqual(status, 200, body)
        self.assertTrue(body["strata_prefill"]["warmed"])
        n = body["strata_prefill"]["stable_tokens"]
        self.assertTrue(100 <= n < body["strata_prefill"]["prompt_tokens"])
        self.assertEqual(self.engine.calls[-1]["max_new"], 1)
        self.assertEqual(self.engine.calls[-1]["sampling"].get("strata_prefix"), {"tokens": n})
        self.assertEqual(list(self.svc.api_requests), [])               # the draft is not kept in the request monitor
        status, _ = self.call("/v1/chat/completions", {"max_tokens": 8, "messages": [{"role": "user", "content": "z" * 900}]})
        self.assertEqual(status, 200)
        self.assertEqual(self.engine.calls[-1]["max_new"], 8)
        self.assertNotIn("strata_prefix", self.engine.calls[-1]["sampling"])
        self.assertEqual(len(self.svc.api_requests), 1)

    def test_on_a_short_draft_is_not_read(self):
        self.start(True, floor="5000")
        status, body = self.call("/v1/prefill", {"messages": [{"role": "user", "content": "hello"}]})
        self.assertEqual((status, body["warmed"]), (200, False))
        self.assertEqual(self.engine.calls, [])

    def test_the_api_key_rule(self):
        self.start(True, api_key="k-1234567890")
        draft = {"messages": [{"role": "user", "content": "x" * 900}]}
        self.assertEqual(self.call("/v1/prefill", draft)[0], 401)
        self.assertEqual(self.engine.calls, [])
        self.assertEqual(self.call("/v1/prefill", draft, {"Authorization": "Bearer k-1234567890"})[0], 200)


if __name__ == "__main__":
    unittest.main()
