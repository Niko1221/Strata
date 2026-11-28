"""serve/test_grammar_routes.py - pancake --grammar on (TEST_LEDGER.md T-315; the fork's item 89): every API route hands an
engine that says `grammar` the request's tool-call or JSON grammar, and any other engine none.  Mock engine, no GPU.

    python -m pytest -q serve/test_grammar_routes.py
"""
from __future__ import annotations

import json
import sys
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest import mock

TERMINAL = Path(__file__).resolve().parents[1]
if str(TERMINAL) not in sys.path:
    sys.path.insert(0, str(TERMINAL))

from serve import grammar  # noqa: E402
from serve.frontend import ChatTemplate, JsonOutputParser  # noqa: E402
from serve.server import ByteTokenizer, MockEngine, Service, serve  # noqa: E402

TEMPLATE = TERMINAL / "serve" / "chat_template.jinja"
SCHEMA = {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}
CHAT_TOOLS = [{"type": "function", "function": {"name": "read", "description": "d", "parameters": SCHEMA}}]
NO_THINK = {"chat_template_kwargs": {"enable_thinking": False}}


class ThinkTokenizer(ByteTokenizer):
    """<think> and </think> one token each, as in the pack (the engine finds them by these texts)."""
    SPECIALS = ByteTokenizer.SPECIALS + ["<think>", "</think>"]


class RecordingEngine(MockEngine):
    grammar = True                                       # as an engine whose READY line says "grammar"

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.calls = []

    def generate(self, ids, max_new, sampling, cancel, embeddings=None):
        self.calls.append((list(ids), dict(sampling or {})))
        return super().generate(ids, max_new, sampling, cancel, embeddings)


class PlainEngine(RecordingEngine):
    grammar = False                                      # upstream's READY line, or --grammar off


class Routes(unittest.TestCase):
    def start(self, engine_cls=RecordingEngine, tok_cls=ThinkTokenizer, script="</think>\n\nok", setup=None):
        tok = tok_cls()
        self.engine = engine_cls(tok, script, max_context=8192)
        self.svc = Service(self.engine, tok, ChatTemplate(TEMPLATE))
        if setup:
            setup(self.svc)
        httpd = serve(self.svc, port=0)
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)
        self.base = f"http://127.0.0.1:{httpd.server_address[1]}"

    def post(self, path, body):
        req = urllib.request.Request(self.base + path, data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json", "anthropic-version": "2023-06-01"})
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                return r.status, r.read().decode()
        except urllib.error.HTTPError as e:
            return e.code, e.read().decode()

    def sent(self):
        """The grammar of the request's first engine pass (None: no key)."""
        self.assertTrue(self.engine.calls, "the request never reached the engine")
        return self.engine.calls[0][1].get(grammar.REQUEST_KEY)

    def chat(self, **body):
        status, raw = self.post("/v1/chat/completions", {"model": "m", "max_tokens": 32,
                                                         "messages": [{"role": "user", "content": "hi"}], **body})
        self.assertEqual(status, 200, raw)
        return raw

    def test_chat_completions_tools(self):
        self.start()
        self.chat(tools=CHAT_TOOLS)
        spec = self.sent()
        self.assertEqual(spec["kind"], "tools")
        self.assertEqual([t["function"]["name"] for t in spec["tools"]], ["read"])
        self.assertEqual(spec["tools"][0]["function"]["parameters"], SCHEMA)
        self.assertEqual(spec["tool_choice"], "auto")

    def test_chat_completions_json_schema_and_json_object(self):
        self.start(script='{"path": "a"}')
        fmt = {"type": "json_schema", "json_schema": {"name": "x", "schema": SCHEMA}}
        self.chat(response_format=fmt, **NO_THINK)
        self.assertEqual(self.sent(), {"kind": "json_schema", "schema": SCHEMA})
        self.engine.calls.clear()
        self.chat(response_format={"type": "json_object"}, **NO_THINK)
        self.assertEqual(self.sent(), {"kind": "json_object"})

    def test_anthropic_messages(self):
        self.start()
        status, raw = self.post("/v1/messages", {
            "model": "m", "max_tokens": 32, "messages": [{"role": "user", "content": "hi"}],
            "tools": [{"name": "read", "description": "d", "input_schema": SCHEMA}],
            "tool_choice": {"type": "tool", "name": "read"}})
        self.assertEqual(status, 200, raw)
        spec = self.sent()
        self.assertEqual(spec["kind"], "tools")
        self.assertEqual([t["function"]["name"] for t in spec["tools"]], ["read"])
        self.assertEqual(spec["tool_choice"], {"type": "tool", "name": "read"})   # the engine reads the name

    def test_anthropic_deferred_tools_take_no_tool_grammar(self):
        self.start()
        status, raw = self.post("/v1/messages", {
            "model": "m", "max_tokens": 32, "messages": [{"role": "user", "content": "hi"}],
            "tools": [{"name": "read", "description": "d", "input_schema": SCHEMA},
                      {"name": "late", "description": "d", "input_schema": SCHEMA, "defer_loading": True}]})
        self.assertEqual(status, 200, raw)
        self.assertIsNone(self.sent())         # the client holds more tools: a call for any name stays a call (#4663)

    def test_responses(self):
        self.start()
        status, raw = self.post("/v1/responses", {
            "model": "m", "max_output_tokens": 32, "input": "hi",
            "tools": [{"type": "function", "name": "read", "description": "d", "parameters": SCHEMA}]})
        self.assertEqual(status, 200, raw)
        spec = self.sent()
        self.assertEqual(spec["kind"], "tools")
        self.assertEqual([t["function"]["name"] for t in spec["tools"]], ["read"])

    def test_no_tools_no_format_no_grammar(self):
        self.start()
        self.chat()
        self.assertIsNone(self.sent())

    def test_an_engine_without_grammar_gets_no_key_whatever_the_client_sends(self):
        self.start(engine_cls=PlainEngine)
        self.chat(tools=CHAT_TOOLS, **{grammar.REQUEST_KEY: {"kind": "json_object"}})
        self.assertIsNone(self.sent())
        self.assertNotIn(grammar.REQUEST_KEY, self.engine.calls[0][1])
        status, raw = self.post("/v1/messages", {"model": "m", "max_tokens": 32, "messages": [{"role": "user", "content": "hi"}],
                                                 "tools": [{"name": "read", "description": "d", "input_schema": SCHEMA}]})
        self.assertEqual(status, 200, raw)
        self.assertTrue(all(grammar.REQUEST_KEY not in s for _, s in self.engine.calls))

    def test_a_client_value_is_replaced_on_a_grammar_engine(self):
        self.start()
        self.chat(**{grammar.REQUEST_KEY: {"kind": "json_object"}})
        self.assertIsNone(self.sent())

    def test_a_json_form_template_takes_no_tool_grammar(self):
        self.start(setup=lambda svc: setattr(svc, "parser_cls", JsonOutputParser))
        self.chat(tools=CHAT_TOOLS)
        self.assertIsNone(self.sent())

    def test_a_tool_the_history_called_takes_no_tool_grammar(self):
        self.start()
        history = [{"role": "user", "content": "hi"},
                   {"role": "assistant", "content": "", "tool_calls": [
                       {"id": "c1", "type": "function", "function": {"name": "old_tool", "arguments": "{}"}}]},
                   {"role": "tool", "tool_call_id": "c1", "content": "done"},
                   {"role": "user", "content": "again"}]
        status, raw = self.post("/v1/chat/completions", {"model": "m", "max_tokens": 32, "messages": history, "tools": CHAT_TOOLS})
        self.assertEqual(status, 200, raw)
        self.assertIsNone(self.sent())         # #4663: the parser takes old_tool as declared; the grammar could not

    def test_a_pass_the_engine_would_read_wrongly_goes_without_it(self):
        # a tokenizer that spells <think> in bytes: the engine could not see the open thinking block
        self.start(tok_cls=ByteTokenizer)
        with mock.patch("builtins.print"):
            self.chat(tools=CHAT_TOOLS)
        self.assertIsNone(self.sent())
        self.engine.calls.clear()
        self.chat(tools=CHAT_TOOLS, **NO_THINK)          # no thinking: nothing to see, the grammar goes
        self.assertEqual(self.sent()["kind"], "tools")


if __name__ == "__main__":
    unittest.main()
