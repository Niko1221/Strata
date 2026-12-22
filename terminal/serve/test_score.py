from __future__ import annotations

import io
import json
import queue
import unittest
import urllib.error
import urllib.request
from pathlib import Path

from serve.frontend import ChatTemplate
from serve.server import ByteTokenizer, EngineDied, MockEngine, Service, StrataEngine, serve

ROOT = Path(__file__).resolve().parents[1]


class FakeScoreEngine(MockEngine):
    def __init__(self, tokenizer, *, score_supported: bool = True):
        super().__init__(tokenizer, "</think>\n\nok", max_context=4096)
        self.info = {"score": 1 if score_supported else 0}
        self.score_calls: list[dict] = []
        self.score_error: Exception | None = None

    def score(self, token_ids: list[int], from_pos: int = 0, cvec: bool | None = None, timeout: float = 300.0) -> dict:
        self.score_calls.append({"tokens": list(token_ids), "from_pos": from_pos, "cvec": cvec})
        if self.score_error is not None:
            raise self.score_error
        count = len(token_ids) - 1 - from_pos
        base = -0.5 if cvec is False else -1.0
        logprobs = [round(base - 0.1 * i, 6) for i in range(count)]
        sum_lp = sum(logprobs)
        return {"count": count, "from": from_pos, "mean_nll": -sum_lp / count, "sum_logprob": sum_lp, "ms": 7.5, "logprobs": logprobs}


class StrataEngineScoreWireTest(unittest.TestCase):
    def _make_engine(self, responses: list[str | None]):
        eng = object.__new__(StrataEngine)
        eng.batch, eng.ended, eng.lines = 0, False, queue.Queue()
        for line in responses:
            eng.lines.put(line)
        stdin_buf = io.StringIO()
        eng.proc = type("FakeProc", (), {"stdin": stdin_buf, "poll": lambda self: None, "wait": lambda self, timeout=None: 1})()
        return eng, stdin_buf

    def test_ok_basic_and_options(self):
        eng, stdin_buf = self._make_engine(["INFO ignore=1\n", "SC 2 0 1.250000 4.5 -1.000000 -1.500000\n"])
        res = eng.score([10, 20, 30])
        self.assertEqual(stdin_buf.getvalue(), "SCORE 10,20,30\n")
        self.assertEqual((res["count"], res["from"], res["logprobs"]), (2, 0, [-1.0, -1.5]))
        self.assertAlmostEqual(res["mean_nll"], 1.25)
        self.assertAlmostEqual(res["sum_logprob"], -2.5)

        eng2, stdin_buf2 = self._make_engine(["SC 2 2 0.750000 3.2 -0.500000 -1.000000\n"])
        res2 = eng2.score([1, 2, 3, 4, 5], from_pos=2, cvec=False)
        self.assertEqual(stdin_buf2.getvalue(), "SCORE cvec=0 from=2 1,2,3,4,5\n")
        self.assertEqual((res2["count"], res2["from"]), (2, 2))
        self.assertAlmostEqual(res2["sum_logprob"], -1.5)

    def test_errors_and_validation(self):
        eng, _ = self._make_engine(["ERR score: token id out of vocabulary range\n"])
        with self.assertRaisesRegex(ValueError, "out of vocabulary range"):
            eng.score([1, 9999999])
        for bad_line in ([None], ["SC 1 0 1.0 2.0 -1.0\n"], ["DONE 0\n"]):
            eng_bad, _ = self._make_engine(bad_line)
            with self.assertRaises(EngineDied):
                eng_bad.score([1, 2, 3])
        eng_v, stdin_buf = self._make_engine([])
        for args, kw in (([1], {}), ([1, True], {}), ([1, -5], {}), ([1, 2, 3], {"from_pos": 2}), ([1, 2, 3], {"cvec": 1})):
            with self.assertRaises(ValueError):
                eng_v.score(args, **kw)
        self.assertEqual(stdin_buf.getvalue(), "")


class ScoreEndpointTest(unittest.TestCase):
    def _start(self, engine, *, api_key: str = ""):
        tok = ByteTokenizer()
        svc = Service(engine, tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        svc.api_key = api_key
        httpd = serve(svc, port=0)
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)
        self.base = f"http://127.0.0.1:{httpd.server_address[1]}"
        return svc, tok

    def request(self, method: str, path: str, body=None, headers: dict | None = None):
        hdrs = dict(headers or {})
        data = None if body is None else (bytes(body) if isinstance(body, (bytes, bytearray)) else json.dumps(body).encode("utf-8"))
        if body is not None and not isinstance(body, (bytes, bytearray)):
            hdrs.setdefault("Content-Type", "application/json")
        req = urllib.request.Request(self.base + path, data=data, headers=hdrs, method=method)
        try:
            with urllib.request.urlopen(req, timeout=15) as r:
                return r.status, json.loads(r.read())
        except urllib.error.HTTPError as e:
            with e:
                return e.code, json.loads(e.read())

    def test_tokens_prompt_completion_and_cvec(self):
        tok = ByteTokenizer()
        eng = FakeScoreEngine(tok)
        self._start(eng)

        status, body = self.request("POST", "/v1/score", {"tokens": [10, 20, 30, 40]})
        self.assertEqual((status, body["count"], body["from"], body["tokens"]), (200, 3, 0, [10, 20, 30, 40]))
        self.assertAlmostEqual(body["mean_nll"], -body["sum_logprob"] / 3)
        self.assertEqual(eng.score_calls[-1], {"tokens": [10, 20, 30, 40], "from_pos": 0, "cvec": None})

        status, body = self.request("POST", "/v1/score", {"tokens": [10, 20, 30, 40], "from": 2, "cvec": False})
        self.assertEqual((status, body["count"], body["from"]), (200, 1, 2))
        self.assertIs(eng.score_calls[-1]["cvec"], False)

        prompt_ids, comp_ids = tok.encode("Hi!"), tok.encode("Yes.")
        status, body = self.request("POST", "/v1/score", {"prompt": "Hi!", "completion": "Yes."})
        self.assertEqual((status, body["tokens"], body["from"], body["count"]), (200, prompt_ids + comp_ids, len(prompt_ids) - 1, len(comp_ids)))

    def test_status_codes_and_auth(self):
        tok = ByteTokenizer()
        self._start(FakeScoreEngine(tok, score_supported=False))
        self.assertEqual(self.request("POST", "/v1/score", {"tokens": [1, 2, 3]})[0], 409)

        eng = FakeScoreEngine(tok, score_supported=True)
        svc, _ = self._start(eng, api_key="secret-token")
        self.assertEqual(self.request("POST", "/v1/score", {"tokens": [1, 2, 3]})[0], 401)
        hdr = {"Authorization": "Bearer secret-token"}
        self.assertEqual(self.request("POST", "/v1/score", {"tokens": [1, 2, 3]}, headers=hdr)[0], 200)

        svc.fifo.acquire()
        try:
            self.assertEqual(self.request("POST", "/v1/score", {"tokens": [1, 2, 3]}, headers=hdr)[0], 409)
        finally:
            svc.fifo.release()

        for payload in ({}, {"tokens": [1]}, {"tokens": [1, 2], "prompt": "a", "completion": "b"},
                        {"tokens": [1, -1]}, {"tokens": [1, True]}, {"tokens": [1, 2, 3], "from": 2},
                        {"tokens": [1, 2, 3], "cvec": 1}, {"prompt": "hi"}, {"prompt": "", "completion": "hi"},
                        {"prompt": "hi", "completion": "ok", "from": 0}):
            self.assertEqual(self.request("POST", "/v1/score", payload, headers=hdr)[0], 400, payload)

        eng.score_error = ValueError("cannot score while batch slots are actively decoding")
        self.assertEqual(self.request("POST", "/v1/score", {"tokens": [1, 2, 3]}, headers=hdr)[0], 409)
        eng.score_error = EngineDied("the engine stopped unexpectedly")
        self.assertEqual(self.request("POST", "/v1/score", {"tokens": [1, 2, 3]}, headers=hdr)[0], 503)


if __name__ == "__main__":
    unittest.main()
