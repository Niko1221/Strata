"""DEV isolation regressions, CPU only."""
import json
import secrets
import unittest
import urllib.request
from pathlib import Path

from serve.server import ByteTokenizer, ChatTemplate, MockEngine, Service, serve


class Isolation(unittest.TestCase):
    def setUp(self):
        self.tok = ByteTokenizer()
        self.engine = MockEngine(self.tok, "x", max_context=8192)
        self.svc = Service(self.engine, self.tok, ChatTemplate(Path(__file__).with_name("chat_template.jinja")))
        self.keys = [secrets.token_hex(16) for _ in range(2)]
        self.svc.api_key = self.keys
        self.httpd = serve(self.svc, port=0)
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}/v1/chat/completions"
        self.end = self.engine.script[-1:]

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()

    def perform(self, mark, read=False, system="shop", principal=0, explicit=None, role="system", **fields):
        script = self.tok.encode(f"<think>\n{mark}\n</think>\n\n42", parse_special=True)
        self.engine.script = self.engine.scripts[0] = script + self.end
        turns = [dict(role=role, content=system), dict(role="user", content="count")]
        if read:
            msg = dict(role="assistant", content="42")
            if explicit:
                msg["reasoning_content"] = explicit
            turns += [msg, dict(role="user", content="next")]
        req = urllib.request.Request(self.url, data=json.dumps(dict(messages=turns, **fields)).encode(),
                                     headers={"Content-Type": "application/json", "Authorization": "Bearer " + self.keys[principal]})
        with urllib.request.urlopen(req, timeout=10) as resp:
            resp.read()
        return self.tok.decode(self.engine.last_prompt)

    def pair(self, a, b):
        self.perform("markerA", **a)
        self.assertNotIn("markerA", self.perform("test", True, **b))
        self.perform("markerB", **b)
        for config, yes, no in [(a, "markerA", "markerB"), (b, "markerB", "markerA")]:
            prompt = self.perform("again", True, **config)
            self.assertIn(yes, prompt)
            self.assertNotIn(no, prompt)

    def test_different_system(self):
        self.pair({"system": "one"}, {"system": "two"})

    def test_different_developer(self):
        self.pair({"role": "developer", "system": "one"}, {"role": "developer", "system": "two"})

    def test_different_principals(self):
        self.pair({"principal": 0}, {"principal": 1})

    def test_chat(self):
        self.pair({"strata_conversation_id": "a"}, {"strata_conversation_id": "b"})

    def test_server_and_client_tools(self):
        self.pair({"strata_mcp": True}, {"strata_mcp": False})

    def test_user(self):
        self.pair({"user": "a"}, {"user": "b"})

    def test_collision_and_explicit(self):
        for x in ("markerA", "markerB", "markerB"):
            self.perform(x)
        self.assertNotIn("marker", self.perform("ok", True))
        self.assertIn("provided", self.perform("ok", True, explicit="provided"))

    def test_eviction_no_fallback(self):
        self.svc.TURN_REASONING_MAX = 1
        self.perform("markerA", system="A")
        self.perform("markerB", system="B")
        self.assertNotIn("marker", self.perform("ok", True, system="A"))
        self.assertEqual(len(self.svc.turn_reasoning), 1)
