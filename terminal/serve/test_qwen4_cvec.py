"""The control vector on Qwen4's standalone engine (strata-q4-lite --control-vector-scaled): the request's
experimental_speed_projection becomes the GEN key cvec=0|1 only for an engine whose INFO names a vector.

    python -m unittest serve.test_qwen4_cvec -v
"""
import http.client
import json
import unittest
from pathlib import Path
from unittest import mock

from serve import qwen4_kind as K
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


class StartFlags(unittest.TestCase):
    """--control-vector-* reach strata-q4-lite --serve only when its --features says cvec=1; otherwise they leave with ALL their values."""
    CVEC = ["--control-vector-scaled", "C:/v/q4.gguf:1.0", "--control-vector-scaled", "C:/v/q4b.gguf:1.0", "--control-vector-layer-range", "8", "33",
            "--cvec-mode", "project", "--cvec-dir", "per-layer", "--cvec-combine", "separate"]
    CFG = {"exe": "component:strata-q4-lite/strata-q4-lite", "arch": "qwen4exp_q4_lite", "model_name": "qwen4-35b-a3b-ultra",
           "args": ["--model", "C:/m/Qwen4-35B-A3B-Ultra.strata", "--ple-gguf", "C:/m/P.gguf", "--max-ctx", "32768"] + CVEC + ["--vram-reserve", "1536"]}

    def args(self, feats):
        with mock.patch.object(K, "features", return_value=feats):
            return K.strata_engine_args(dict(self.CFG), "C:/e/strata-q4-lite.exe", announce=False)

    def test_an_engine_that_takes_a_vector(self):
        a = self.args({"cvec": "1"})
        i = a.index("--control-vector-layer-range")
        self.assertEqual(a[i:i + 3], ["--control-vector-layer-range", "8", "33"])
        for f, v in (("--control-vector-scaled", "C:/v/q4.gguf:1.0"), ("--cvec-mode", "project"), ("--cvec-dir", "per-layer"), ("--cvec-combine", "separate")):
            self.assertEqual(a[a.index(f) + 1], v)
        self.assertIn("C:/v/q4b.gguf:1.0", a)                      # the second file of a rank-2 vector stays

    def test_an_older_engine_gets_none_of_it(self):
        for feats in ({}, {"cvec": "0"}, None):
            with self.subTest(feats=feats):
                a = self.args(feats)
                for word in self.CVEC:
                    self.assertNotIn(word, a, word)               # no flag and no stray value ("33" used to stay behind: exit 2)


if __name__ == "__main__":
    unittest.main()
