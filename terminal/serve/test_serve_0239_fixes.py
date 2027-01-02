"""Unit tests for 0.2.39 serve fixes: #10785 (invisible Cf characters in tool names) and #10623 (unsupported grammar -> 400)."""
from __future__ import annotations

import http.client
import json
import sys
import unittest
from pathlib import Path

TERMINAL = Path(__file__).resolve().parents[1]
if str(TERMINAL) not in sys.path:
    sys.path.insert(0, str(TERMINAL))

from serve.frontend import CALL_END, CALL_START, ChatTemplate, OutputParser
from serve.server import ByteTokenizer, MockEngine, Service, serve


class InvisibleToolNameAliasTest(unittest.TestCase):
    """#10785: zero-width and other Unicode Cf characters inside tool names must still match declared tools/aliases."""

    TOOL = {
        "name": "write",
        "parameters": {
            "type": "object",
            "properties": {"path": {"type": "string"}, "content": {"type": "string"}},
            "required": ["path", "content"],
        },
    }

    def test_invisible_chars_in_alias_or_declared_name_resolve_to_declared_tool(self):
        names = [
            "write",
            "tools.write",
            "tools\u200bwrite",
            "tools.\u200bwrite",
            "tools\u200cwrite",
            "tools\u2060write",
            "wri\u200bte",
            "\ufeffwrite",
        ]
        for name in names:
            with self.subTest(name=name):
                raw = (
                    f"{CALL_START}\n<function={name}>\n"
                    "<parameter=path>\n/tmp/x\n</parameter>\n"
                    "<parameter=content>\nhi\n</parameter>\n"
                    f"</function>\n{CALL_END}"
                )
                p = OutputParser(thinking=False, tools=[self.TOOL], stream_tools=True, declared_only=True)
                evs = p.feed(raw) + p.finish("stop")
                calls = [e.call for e in evs if e.kind == "tool_call"]
                content = "".join(e.text for e in evs if e.kind == "content")
                self.assertEqual([c.name for c in calls], ["write"])
                self.assertEqual(p.unread, 0)
                self.assertEqual(content, "")


class GrammarUnsupportedTest(unittest.TestCase):
    """#10623: passing unsupported top-level `grammar` to /v1/chat/completions must return HTTP 400, not HTTP 200."""

    def test_chat_completions_rejects_grammar_with_400(self):
        tok = ByteTokenizer()
        tpl = ChatTemplate(TERMINAL / "serve" / "chat_template.jinja")
        svc = Service(MockEngine(tok, script="Paris"), tok, tpl)
        httpd = serve(svc, "127.0.0.1", 0)
        port = httpd.server_address[1]
        try:
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
            body = json.dumps({
                "model": "strata",
                "messages": [{"role": "user", "content": "Capital of France?"}],
                "grammar": 'root ::= "Lyon"',
            })
            conn.request("POST", "/v1/chat/completions", body, {"Content-Type": "application/json"})
            resp = conn.getresponse()
            data = json.loads(resp.read().decode("utf-8"))
            self.assertEqual(resp.status, 400)
            self.assertIn("grammar", data["error"]["message"].lower())
            self.assertIn("response_format", data["error"]["message"])
        finally:
            httpd.shutdown()
            httpd.server_close()


if __name__ == "__main__":
    unittest.main()
