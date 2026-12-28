"""serve/test_websearch.py - Anthropic's server-side web_search (serve/websearch.py) against a fake SearXNG: the
tool schema, request detection, the search backend's parsing and failure paths, and the whole loop end to end
through /v1/messages - a search call, the results it fetched, and the answer the model synthesises from them.

    python -m unittest serve.test_websearch -v
"""
from __future__ import annotations

import contextlib
import http.client
import http.server
import json
import os
import threading
import unittest
import urllib.parse
from pathlib import Path

from serve import websearch
from serve.frontend import ChatTemplate
from serve.server import ByteTokenizer, MockEngine, Service, serve
from serve.test_tool_markup_retry import call  # noqa: E402  (the qwen tool-call text builder the other serve tests use)

ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = ChatTemplate(ROOT / "serve" / "chat_template.jinja")
CTX = 4096

HITS = [{"title": "Fake One", "url": "https://fake.example/one", "content": "The first fake hit."},
        {"title": "Fake Two", "url": "https://fake.example/two", "content": "The second fake hit."}]


class FakeSearXNG(http.server.ThreadingHTTPServer):
    """A SearXNG that answers /search with HITS and remembers what it was asked."""

    daemon_threads = True

    def __init__(self):
        super().__init__(("127.0.0.1", 0), _Handler)
        self.queries: list[str] = []
        self.thread = threading.Thread(target=self.serve_forever, daemon=True)
        self.thread.start()

    def stop(self):
        self.shutdown()
        self.server_close()


class _Handler(http.server.BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_GET(self):
        server = self.server
        if not self.path.startswith("/search"):
            self.send_error(404)
            return
        query = ""
        for part in self.path.split("?", 1)[-1].split("&"):
            if part.startswith("q="):
                query = urllib.parse.unquote_plus(part[2:])
        server.queries.append(query)
        body = json.dumps({"query": query, "results": HITS}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


@contextlib.contextmanager
def _patch_hits(hits):
    old = HITS[:]
    HITS[:] = hits
    try:
        yield
    finally:
        HITS[:] = old


def call_script(query: str) -> str:
    """The model's text for one web_search call, as Qwen's template asks for it."""
    return (f"</think>\n\nLet me check.\n\n<tool_call>\n<function={websearch.TOOL_NAME}>\n"
            f"<parameter=query>\n{query}\n</parameter>\n</function>\n</tool_call>")


class ToolSchema(unittest.TestCase):
    def test_the_tool_is_a_real_schema_with_a_query_parameter(self):
        spec = websearch.tool_definition()
        self.assertEqual(spec["name"], websearch.TOOL_NAME)
        self.assertEqual(spec["parameters"]["required"], ["query"])
        self.assertEqual(spec["parameters"]["properties"]["query"]["type"], "string")

    def test_requested_reads_the_requests_own_tools(self):
        declared = {"type": "web_search_20250305", "name": websearch.TOOL_NAME, "max_uses": 3}
        self.assertIs(websearch.requested({"tools": [declared]}), declared)
        self.assertIsNone(websearch.requested({"tools": [{"type": "function", "name": "Grep"}]}))
        self.assertIsNone(websearch.requested({}))
        self.assertIsNone(websearch.requested({"tools": [None, "not a dict"]}))
        # a client tool legally named web_search belongs to the client - only the type marks the server tool
        self.assertIsNone(websearch.requested({"tools": [{"name": websearch.TOOL_NAME, "input_schema": {}}]}))
        self.assertIsNone(websearch.requested({"tools": [{"type": "function", "name": websearch.TOOL_NAME}]}))


class SearchBackend(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = FakeSearXNG()
        cls.url = f"http://127.0.0.1:{cls.engine.server_address[1]}"

    @classmethod
    def tearDownClass(cls):
        cls.engine.stop()

    def test_search_parses_results_and_forwards_the_query(self):
        ws = websearch.WebSearch(url=self.url)
        got = ws.search("  what is the weather  ")
        self.assertTrue(got["ok"], got)
        self.assertEqual(self.engine.queries[-1], "what is the weather")
        self.assertEqual([r["url"] for r in got["results"]], [h["url"] for h in HITS])
        self.assertIn("Fake One", got["text"])
        self.assertIn("https://fake.example/two", got["text"])

    def test_a_down_engine_is_a_result_not_a_crash(self):
        got = websearch.WebSearch(url="http://127.0.0.1:1", timeout=1.0).search("anything")
        self.assertFalse(got["ok"])
        self.assertTrue(got["text"].startswith("error:"))
        self.assertEqual(got["results"], [])

    def test_empty_and_resultless_queries(self):
        ws = websearch.WebSearch(url=self.url)
        self.assertFalse(ws.search("   ")["ok"])
        self.assertIn("empty", ws.search("")["text"])
        with _patch_hits([]):
            got = ws.search("nothing")
        self.assertTrue(got["ok"])
        self.assertIn("no results", got["text"])

    def test_caps_and_cleaning(self):
        ws = websearch.WebSearch(url=self.url, max_results=1, max_content_chars=5)
        long_hit = dict(HITS[0], content="abcdefghij")
        with _patch_hits([long_hit, HITS[1]]):
            got = ws.search("caps")
        self.assertEqual(len(got["results"]), 1)
        self.assertLessEqual(len(got["results"][0]["content"]), 6)


class TheLoopEndToEnd(unittest.TestCase):
    """The whole wire through /v1/messages: a declared web_search, a scripted search call, the fetched results as
    server blocks, and the synthesised answer. The end-to-end test is also the regression test for the
    string-arguments bug: feeding the call back as a JSON string aborts the next round's prepare, and the turn ends
    after the results with no answer (the qwen4 chat template raises on string tool_call arguments)."""

    def setUp(self):
        self.engine_http = FakeSearXNG()
        os.environ["STRATA_WEBSEARCH_URL"] = f"http://127.0.0.1:{self.engine_http.server_address[1]}"

    def tearDown(self):
        try:
            self.engine_http.stop()
        except Exception:
            pass
        os.environ.pop("STRATA_WEBSEARCH_URL", None)
        httpd = getattr(self, "httpd", None)
        if httpd is not None:
            httpd.shutdown()
            httpd.server_close()

    def start(self, *scripts):
        tok = ByteTokenizer()
        self.model = MockEngine(tok, list(scripts), max_context=CTX)
        svc = Service(self.model, tok, TEMPLATE)
        self.httpd = serve(svc, port=0)
        self.base_port = self.httpd.server_address[1]

    def body(self, max_uses=2):
        return {"model": "x", "max_tokens": 512, "stream": False,
                "thinking": {"type": "disabled"},
                "tools": [{"type": "web_search_20250305", "name": websearch.TOOL_NAME, "max_uses": max_uses}],
                "messages": [{"role": "user", "content": "What did the search say?"}]}

    def post(self, body):
        conn = http.client.HTTPConnection("127.0.0.1", self.base_port, timeout=30)
        try:
            conn.request("POST", "/v1/messages", json.dumps(body), {"Content-Type": "application/json"})
            response = conn.getresponse()
            return response.status, json.loads(response.read().decode())
        finally:
            conn.close()

    def test_search_then_answer_with_server_blocks(self):
        self.start(call_script("the weather query"), "</think>\n\nThe search said: SUNNY.")
        code, reply = self.post(self.body())
        self.assertEqual(code, 200, reply)
        blocks = reply["content"]
        kinds = [b["type"] for b in blocks]
        self.assertIn("server_tool_use", kinds)
        self.assertIn("web_search_tool_result", kinds)
        self.assertIn("text", kinds)
        use = next(b for b in blocks if b["type"] == "server_tool_use")
        result = next(b for b in blocks if b["type"] == "web_search_tool_result")
        self.assertEqual(use["name"], websearch.TOOL_NAME)
        self.assertEqual(result["tool_use_id"], use["id"])
        urls = [c.get("url") for c in result["content"] if c.get("type") == "web_search_result"]
        self.assertEqual(urls, [h["url"] for h in HITS])
        text = "".join(b.get("text", "") for b in blocks if b["type"] == "text")
        self.assertIn("SUNNY", text)                  # the answer synthesised AFTER the results: the loop lived
        self.assertEqual(self.engine_http.queries, ["the weather query"])
        self.assertEqual(self.model.turns, 2)          # one round for the call, one for the answer

    def test_max_uses_bounds_the_searches(self):
        self.start(call_script("endless"), call_script("endless"))   # the last script repeats: the model keeps asking
        code, reply = self.post(self.body(max_uses=1))
        self.assertEqual(code, 200, reply)
        results = [b for b in reply["content"] if b["type"] == "web_search_tool_result"]
        self.assertEqual(len(results), 1)
        self.assertEqual(len(self.engine_http.queries), 1)
        self.assertEqual(self.model.turns, 2)          # the call round, then the round that hit the cap

    def test_a_client_tool_call_after_the_search_ends_the_turn_as_tool_use(self):
        self.start(call_script("the weather query"), "</think>\n\n" + call("read", file_path="a.txt"))
        body = self.body()
        body["tools"].append({"name": "read", "input_schema": {"type": "object",
                                                               "properties": {"file_path": {"type": "string"}}}})
        code, reply = self.post(body)
        self.assertEqual(code, 200, reply)
        self.assertEqual(reply.get("stop_reason"), "tool_use")     # the client answers the read call, as it must
        kinds = [b["type"] for b in reply["content"]]
        self.assertIn("web_search_tool_result", kinds)             # the search ran first
        self.assertIn("tool_use", kinds)
        use = next(b for b in reply["content"] if b["type"] == "tool_use")
        self.assertEqual(use["name"], "read")
        self.assertEqual(self.model.turns, 2)

    def test_a_call_cut_inside_the_search_round_is_reported(self):
        # the upstream cut-off diagnostic must survive this loop too: a call cut at max_tokens completes no
        # tool_call, yet the client has to hear that it was cut (strata_unread_tool_markup, GUI-C-1116)
        self.start("</think>\n\n" + call(websearch.TOOL_NAME, query="x" * 600))
        body = self.body()
        body["max_tokens"] = 80
        body["tools"].append({"name": "read", "input_schema": {"type": "object", "properties": {}}})
        code, reply = self.post(body)
        self.assertEqual(code, 200, reply)
        self.assertEqual(reply.get("strata_unread_tool_markup"), {"reason": "cut_off", "chars": 0})

    def test_a_failed_search_still_reaches_the_model_as_a_result(self):
        self.start(call_script("the dead query"), "</think>\n\nAnswering without the web.")
        self.engine_http.stop()                        # take the fake engine down before the request
        code, reply = self.post(self.body())
        self.assertEqual(code, 200, reply)
        result = next(b for b in reply["content"] if b["type"] == "web_search_tool_result")
        self.assertIn("error", json.dumps(result))
        text = "".join(b.get("text", "") for b in reply["content"] if b["type"] == "text")
        self.assertIn("Answering without the web.", text)


if __name__ == "__main__":
    unittest.main()