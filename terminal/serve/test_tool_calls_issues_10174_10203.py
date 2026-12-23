"""#10174 and #10203 through the real server (MockEngine, the three HTTP APIs, whole and streamed): the model's text of each issue must reach the client as a
tool call, with finish_reason "tool_calls" (OpenAI), no text content, and the same arguments whichever way it is asked.

  - #10174: `...assertions in the tests:<tool_call> <function=read> ...` written inside the reasoning, no `</think>` at all (a natural stop).
  - #10203: a call with no `</parameter>` and no `</function>`, in the answer.

    python -m unittest serve.test_tool_calls_issues_10174_10203
"""
from __future__ import annotations

import json
import sys
import unittest
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve.frontend import ChatTemplate  # noqa: E402
from serve.server import ByteTokenizer, MockEngine, Service, serve  # noqa: E402
from serve.test_server import CTX  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
S, I = {"type": "string"}, {"type": "integer"}
TOOLS = {"read": {"path": S, "limit": I}, "bash": {"command": S, "timeout": I}, "edit": {"oldString": S, "newString": S, "path": S}}

ISSUE_10174 = ('...assertions in the tests:<tool_call> <function=read> <parameter=path> <PROJECT>\\skills\\local-ocr\\evals\\fixtures\\generate_regression_fixtures.py '
               '</parameter> <parameter=limit> 60 </parameter> </function> </tool_call>')
ISSUE_10174_TEXT = "...assertions in the tests:"
ISSUE_10174_ARGS = {"path": "<PROJECT>\\skills\\local-ocr\\evals\\fixtures\\generate_regression_fixtures.py", "limit": 60}
ISSUE_10203 = ("<tool_call>\n<function=edit>\n<parameter=oldString>\n\tif err != nil {\n\t\treturn err\n\t}\n<parameter=newString>\n\tif err != nil {\n"
               "\t\treturn fmt.Errorf(\"report: %w\", err)\n\t}\n<parameter=path>\n/home/user/proj/report_release.go\n</tool_call>")
ISSUE_10203_ARGS = {"oldString": "\tif err != nil {\n\t\treturn err\n\t}", "newString": "\tif err != nil {\n\t\treturn fmt.Errorf(\"report: %w\", err)\n\t}",
                    "path": "/home/user/proj/report_release.go"}


def ask(script, max_tokens=2000):
    """-> {(api, stream): {"calls": [(name, arguments)], "text": answer text, "reasoning": reasoning text, "finish": finish reason}}"""
    tok = ByteTokenizer()
    svc = Service(MockEngine(tok, script, max_context=CTX), tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
    svc.reasoning_close_retry = False               # these cases are the text the model wrote, not a reply that ended inside its thinking
    httpd = serve(svc, port=0)
    base = f"http://127.0.0.1:{httpd.server_address[1]}"
    msgs = [{"role": "user", "content": "go on"}]
    reqs = {
        "openai": ("/v1/chat/completions", {"tools": [{"type": "function", "function": {"name": n, "parameters": {"type": "object", "properties": p}}}
                                                      for n, p in TOOLS.items()], "messages": msgs, "max_tokens": max_tokens}),
        "anthropic": ("/v1/messages", {"tools": [{"name": n, "input_schema": {"type": "object", "properties": p}} for n, p in TOOLS.items()],
                                       "messages": msgs, "max_tokens": max_tokens}),
        "responses": ("/v1/responses", {"tools": [{"type": "function", "name": n, "parameters": {"type": "object", "properties": p}} for n, p in TOOLS.items()],
                                        "input": "go on", "max_output_tokens": max_tokens}),
    }
    out = {}
    try:
        for api, (path, body) in reqs.items():
            for stream in (False, True):
                req = urllib.request.Request(base + path, data=json.dumps(dict(body, model="x", stream=stream)).encode(),
                                             headers={"Content-Type": "application/json", "anthropic-version": "2023-06-01"})
                with urllib.request.urlopen(req, timeout=60) as r:
                    raw = r.read().decode()
                out[api, stream] = read(api, stream, raw)
    finally:
        httpd.shutdown()
        httpd.server_close()
    return out


def read(api, stream, raw):
    r = {"calls": [], "text": "", "reasoning": "", "finish": None}
    if not stream:
        m = json.loads(raw)
        if api == "openai":
            msg = m["choices"][0]["message"]
            r["calls"] = [(c["function"]["name"], json.loads(c["function"]["arguments"])) for c in msg.get("tool_calls") or []]
            r["text"], r["reasoning"] = msg.get("content") or "", msg.get("reasoning_content") or ""
            r["finish"] = m["choices"][0]["finish_reason"]
        elif api == "anthropic":
            r["calls"] = [(b["name"], b["input"]) for b in m["content"] if b["type"] == "tool_use"]
            r["text"] = "".join(b["text"] for b in m["content"] if b["type"] == "text")
            r["reasoning"] = "".join(b.get("thinking", "") for b in m["content"] if b["type"] == "thinking")
            r["finish"] = m["stop_reason"]
        else:
            r["calls"] = [(o["name"], json.loads(o["arguments"])) for o in m["output"] if o["type"] == "function_call"]
            r["text"] = "".join(c["text"] for o in m["output"] if o["type"] == "message" for c in o["content"] if c["type"] == "output_text")
        return r
    evs = [json.loads(line[6:]) for line in raw.splitlines() if line.startswith("data: {")]
    if api == "openai":
        acc = {}
        for e in evs:
            for c in e["choices"]:
                d = c["delta"]
                r["text"] += d.get("content") or ""
                r["reasoning"] += d.get("reasoning_content") or ""
                for tc in d.get("tool_calls") or []:
                    slot = acc.setdefault(tc["index"], {"name": "", "args": ""})
                    slot["name"] += (tc.get("function") or {}).get("name") or ""
                    slot["args"] += (tc.get("function") or {}).get("arguments") or ""
                r["finish"] = c.get("finish_reason") or r["finish"]
        r["calls"] = [(v["name"], json.loads(v["args"])) for _, v in sorted(acc.items())]
    elif api == "anthropic":
        blocks = {}
        for e in evs:
            if e["type"] == "content_block_start":
                blocks[e["index"]] = {"b": e["content_block"], "json": ""}
            elif e["type"] == "content_block_delta":
                d = e["delta"]
                slot = blocks[e["index"]]
                if d["type"] == "input_json_delta":
                    slot["json"] += d["partial_json"]
                elif d["type"] == "text_delta":
                    r["text"] += d["text"]
                elif d["type"] == "thinking_delta":
                    r["reasoning"] += d["thinking"]
            elif e["type"] == "message_delta":
                r["finish"] = e["delta"].get("stop_reason")
        r["calls"] = [(v["b"]["name"], json.loads(v["json"] or "{}")) for _, v in sorted(blocks.items()) if v["b"]["type"] == "tool_use"]
    else:
        for e in evs:
            if e["type"] == "response.output_item.done" and e["item"]["type"] == "function_call":
                r["calls"].append((e["item"]["name"], json.loads(e["item"]["arguments"])))
            elif e["type"] == "response.output_text.delta":
                r["text"] += e["delta"]
    return r


class Issue10174(unittest.TestCase):
    def test_the_call_written_behind_prose_in_the_reasoning_is_a_call_on_every_api(self):
        out = ask(ISSUE_10174)
        for key, r in out.items():
            self.assertEqual([c[0] for c in r["calls"]], ["read"], (key, r))
            self.assertEqual({k: (v.strip() if isinstance(v, str) else v) for k, v in r["calls"][0][1].items()}, ISSUE_10174_ARGS, key)
            self.assertEqual(r["text"], "", key)
            if key[0] == "openai":
                self.assertEqual(r["finish"], "tool_calls", key)
                self.assertEqual(r["reasoning"], ISSUE_10174_TEXT, key)

    def test_a_mention_behind_a_word_is_not_a_call(self):
        out = ask("I could run <tool_call>\n<function=read>\n<parameter=path>\na.py\n</parameter>\n</function>\n</tool_call>")
        for key, r in out.items():
            self.assertEqual(r["calls"], [], key)


class Issue10203(unittest.TestCase):
    def test_the_call_with_no_closers_is_a_call_on_every_api(self):
        out = ask("ok</think>\n\n" + ISSUE_10203)
        for key, r in out.items():
            self.assertEqual(r["calls"], [("edit", ISSUE_10203_ARGS)], key)
            self.assertEqual(r["text"], "", key)
            if key[0] == "openai":
                self.assertEqual(r["finish"], "tool_calls", key)

    def test_the_same_after_prose_in_the_answer(self):
        out = ask("ok</think>\n\nI will edit it.\n\n" + ISSUE_10203)
        for key, r in out.items():
            self.assertEqual(r["calls"], [("edit", ISSUE_10203_ARGS)], key)
            self.assertEqual(r["text"].strip(), "I will edit it.", key)


if __name__ == "__main__":
    unittest.main()
