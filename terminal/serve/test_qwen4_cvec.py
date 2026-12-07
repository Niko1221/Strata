"""The control vector on Qwen4's standalone engine (strata-q4-lite --control-vector-scaled): the request's
experimental_speed_projection becomes the GEN key cvec=0|1 only for an engine whose INFO names a vector.

    python -m unittest serve.test_qwen4_cvec -v
"""
import http.client
import json
import unittest
from pathlib import Path

from serve.frontend import ChatTemplate
from serve.server import ByteTokenizer, MockEngine, Service, StrataEngine, serve

ROOT = Path(__file__).resolve().parent.parent


class Q4sRecordingEngine(MockEngine):
    def __init__(self, tok, info):
        super().__init__(tok, "Hello.", max_context=4096)
        self.q4s_engine = True
        self.info = dict(info)
        self.seen_sampling: list[dict] = []

    def generate(self, prompt_ids, max_new, sampling=None, cancel=None, embeddings=None):
        self.seen_sampling.append(dict(sampling or {}))
        return super().generate(prompt_ids, max_new, sampling=sampling, cancel=cancel, embeddings=embeddings)


class GenKeys(unittest.TestCase):
    def test_the_key_follows_the_request(self):
        self.assertEqual(StrataEngine.sampling_keys({"experimental_speed_projection": True}, q4s=True), " cvec=1")
        self.assertEqual(StrataEngine.sampling_keys({"experimental_speed_projection": False}, q4s=True), " cvec=0")
        self.assertEqual(StrataEngine.sampling_keys({"temperature": 0.5}, q4s=True), " temperature=0.5")     # absent: no key (the engine's own default)


class RunFilter(unittest.TestCase):
    def start(self, info):
        self.tok = ByteTokenizer()
        self.engine = Q4sRecordingEngine(self.tok, info)
        self.svc = Service(self.engine, self.tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        self.httpd = serve(self.svc, port=0)
        self.addCleanup(self.httpd.server_close)
        self.addCleanup(self.httpd.shutdown)

    def post(self, body):
        c = http.client.HTTPConnection("127.0.0.1", self.httpd.server_address[1], timeout=20)
        try:
            c.request("POST", "/v1/chat/completions", body=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
            r = c.getresponse()
            return r.status, json.loads(r.read() or b"{}")
        finally:
            c.close()

    def ask(self, on):
        return self.post({"messages": [{"role": "user", "content": "hi"}], "max_tokens": 8, "experimental_speed_projection": on})

    def test_an_engine_with_a_vector_gets_the_switch(self):
        self.start({"cvec": "project:8-33"})
        for on in (True, False):
            code, out = self.ask(on)
            self.assertEqual(code, 200, out)
            self.assertIs(self.engine.seen_sampling[-1].get("experimental_speed_projection"), on)

    def test_an_engine_without_one_never_sees_it(self):
        for info in ({}, {"cvec": "0"}):
            with self.subTest(info=info):
                self.start(info)
                code, out = self.ask(True)
                self.assertEqual(code, 200, out)
                self.assertNotIn("experimental_speed_projection", self.engine.seen_sampling[-1])


if __name__ == "__main__":
    unittest.main()
