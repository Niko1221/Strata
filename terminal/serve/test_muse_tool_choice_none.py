"""tool_choice "none" with Muse Glimmer over HTTP (PR #13303): chat, messages and responses, JSON and SSE, with and without a thinking
budget.  The engine is scripted: no model."""
import json
import sys
import tempfile
import unittest
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve import frontend as F  # noqa: E402
from serve import muse_dialect as D  # noqa: E402
from serve import server as S  # noqa: E402

CALL = ('<atem:function_calls>\n<atem:invoke name="submit_answer">\n<atem:parameter name="answer">837</atem:parameter>\n'
        '</atem:invoke>\n</atem:function_calls>')
PLAN = "Calculating step by step, then submitting the result."
OPEN = D.WRAP_UP                                                # what ends the thinking at its budget
AGAIN = ('<|eot|><|start|>tool submit_answer<|message|><tool_output name="submit_answer">\nNot run: tool calls are turned off for this '
         'reply. Answer the user in text.\n</tool_output><|eot|><|start|>assistant to=user<|message|>')     # what asks for the answer
SPECIAL = [D.EOM, D.EOT, D.START_TOK, D.MSG, "<|begin_of_text|>"]
TEMPLATE = ("{%- for m in messages -%}<|start|>{{ m.role }}<|message|>{{ m.content }}<|eot|>{%- endfor -%}"
            "{%- if tools -%}{%- for t in tools -%}[{{ (t.function or t).name }}]{%- endfor -%}{%- endif -%}<|start|>assistant"
            "{# to=self <atem:function_calls> #}")
SCHEMA = {"type": "object", "properties": {"answer": {"type": "string"}}, "required": ["answer"]}


class Tok:
    eos_token_id = 0x110000 + 1
    special_tokens = {t: 0x110000 + i for i, t in enumerate(SPECIAL)}

    def encode(self, text, parse_special=False, plain=()):
        out = []
        while text:
            tag = next((t for t in SPECIAL if text.startswith(t)), None) if parse_special else None
            out.append(self.special_tokens[tag] if tag else ord(text[0]))
            text = text[len(tag) if tag else 1:]
        return out

    def decode(self, ids, errors="replace"):                    # the real one's arguments (tools/strata_tokenizer.py)
        return "".join(SPECIAL[i - 0x110000] if i >= 0x110000 else chr(i) for i in ids)


class Engine:
    """Writes `script` part by part: the thinking (past any budget, or ended by the model), then what follows each opening."""
    muse_engine, batch, max_context, info = True, 0, 1 << 15, {}

    def __init__(self, tok):
        self.tok, self.script, self.prompts, self.last, self.gen = tok, [], [], {}, 0

    def alive(self):
        return True

    def generate(self, ids, max_new, sampling, cancel, embeddings=None, prefill_only=False):
        self.prompts.append(self.tok.decode(ids))
        out = self.tok.encode(self.script.pop(0), parse_special=True)[:max_new]
        self.last = {"finish": "stop" if out[-1:] == [Tok.eos_token_id] else "length", "generated": len(out), "prompt_tokens": len(ids), "prompt_read": len(ids)}
        yield from out


class ToolChoiceNone(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        path = Path(cls.tmp.name) / "chat_template.jinja"
        path.write_text(TEMPLATE)
        cls.engine = Engine(Tok())
        cls.svc = S.Service(cls.engine, Tok(), S.ChatTemplate(path), model_name="muse-glimmer")
        cls.svc.muse, cls.svc.parser_cls = True, F.MuseOutputParser
        cls.svc.stop_ids = {Tok.eos_token_id}
        cls.httpd = S.serve(cls.svc, port=0)
        cls.base = f"http://127.0.0.1:{cls.httpd.server_address[1]}"

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()
        cls.tmp.cleanup()

    def ask(self, route, stream, budget, script, cap=4096, choice="none"):
        """(text, calls, finish, output tokens) as the client reads them, and the prompts of the engine's passes."""
        thinking = " to=self" + D.MSG + "".join(f"step {i}, " for i in range(40))
        self.engine.prompts = []
        self.engine.script = ([thinking, *script] if budget else [thinking + OPEN + script[0], *script[1:]])
        body = {"model": "m", "stream": stream, **({"reasoning_budget_tokens": budget} if budget else {})}
        said = [{"role": "user", "content": "31 times 27?"}]
        if route == "chat":
            body |= {"messages": said, "max_tokens": cap, "tool_choice": choice, "stream_options": {"include_usage": True} if stream else None,
                     "tools": [{"type": "function", "function": {"name": "submit_answer", "parameters": SCHEMA}}]}
        elif route == "messages":
            body |= {"messages": said, "max_tokens": cap, "tool_choice": {"type": choice}, "tools": [{"name": "submit_answer", "input_schema": SCHEMA}]}
        else:
            body |= {"input": said[0]["content"], "max_output_tokens": cap, "tool_choice": choice,
                     "tools": [{"type": "function", "name": "submit_answer", "parameters": SCHEMA}]}
        url = self.base + {"chat": "/v1/chat/completions", "messages": "/v1/messages", "responses": "/v1/responses"}[route]
        req = urllib.request.Request(url, json.dumps({k: v for k, v in body.items() if v is not None}).encode(), {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=30) as r:
            raw = r.read().decode()
        self.assertNotIn("<atem:", raw)
        ev = [json.loads(x[5:]) for x in raw.splitlines() if x.startswith("data:") and "[DONE]" not in x] if stream else [json.loads(raw)]
        if route == "chat":
            parts = [c for e in ev for c in e.get("choices", [])]
            msgs = [c.get("delta") or c.get("message") or {} for c in parts]
            return ("".join(m.get("content") or "" for m in msgs), sum(bool(c.get("id")) for m in msgs for c in m.get("tool_calls") or []),
                    [c["finish_reason"] for c in parts if c.get("finish_reason")][-1], [e["usage"] for e in ev if e.get("usage")][-1]["completion_tokens"])
        if route == "messages" and stream:
            last = [e for e in ev if e["type"] == "message_delta"][-1]
            return ("".join(e["delta"].get("text", "") for e in ev if e["type"] == "content_block_delta"),
                    sum(e["type"] == "content_block_start" and e["content_block"]["type"] == "tool_use" for e in ev),
                    last["delta"]["stop_reason"], last["usage"]["output_tokens"])
        if route == "messages":
            a = ev[0]
            return ("".join(c.get("text", "") for c in a["content"] if c["type"] == "text"), sum(c["type"] == "tool_use" for c in a["content"]),
                    a["stop_reason"], a["usage"]["output_tokens"])
        a = [e["response"] for e in ev if e.get("type") in ("response.completed", "response.incomplete")][-1] if stream else ev[0]
        return ("".join(c.get("text", "") for o in a["output"] if o["type"] == "message" for c in o["content"]),
                sum(o["type"] == "function_call" for o in a["output"]), a["status"], a["usage"]["output_tokens"])

    STOP = {"chat": "stop", "messages": "end_turn", "responses": "completed"}
    CUT = {"chat": "length", "messages": "max_tokens", "responses": "incomplete"}

    def each(self, script, want, *, again, finish=None, **kw):
        """The 12 cases: three routes, JSON and SSE, with and without a budget.  `again`: the answer is asked for in text."""
        for route in self.STOP:
            counts = set()
            for budget in (None, 8):
                for stream in (False, True):
                    with self.subTest(route=route, budget=budget, stream=stream):
                        text, calls, why, used = self.ask(route, stream, budget, script, **kw)
                        self.assertEqual((text, calls, why), (want, 0, (finish or self.STOP)[route]))
                        self.assertEqual(self.engine.script, [], "every part was asked for")
                        prompts = self.engine.prompts
                        self.assertEqual(len(prompts), 1 + bool(budget) + again)
                        if again:
                            self.assertTrue(prompts[-1].endswith(CALL + AGAIN), "the model reads that its call was not run")
                        wrote = len(Tok().encode(prompts[-1], parse_special=True)) - len(Tok().encode(prompts[0], parse_special=True))
                        wrote -= len(Tok().encode(AGAIN, parse_special=True)) if again else 0
                        # every pass counts, and the first one's stop token, which no prompt repeats; the note is prompt
                        self.assertEqual(used, wrote + self.engine.last["generated"] + again)
                        counts.add((budget, used))
            self.assertEqual(len(counts), 2, "JSON and SSE count the same")

    def test_a_result_in_the_text_is_not_asked_for_again(self):
        self.each(["31 * 27 = 837" + CALL + D.EOT], "31 * 27 = 837", again=False)
        self.each([CALL + "31 * 27 = 837" + D.EOT], "31 * 27 = 837", again=False)

    def test_a_planning_sentence_gets_its_answer(self):
        self.each([PLAN + CALL + D.EOT, "31 * 27 = 837" + D.EOT], PLAN + "\n\n31 * 27 = 837", again=True)

    def test_a_call_alone_gets_its_answer(self):
        self.each([CALL + D.EOT, "31 * 27 = 837" + D.EOT], "31 * 27 = 837", again=True)

    def test_it_is_asked_once(self):
        self.each([CALL + D.EOT, CALL + D.EOT], "", again=True)         # no text in the end, and no limit was hit: "stop" on every route
        self.each([PLAN + CALL + D.EOT, CALL + D.EOT], PLAN, again=True)

    def test_the_second_answer_has_its_own_limit(self):
        long = "".join(f"{i} " for i in range(2000))
        self.each([CALL + D.EOT, long], long[:S.MUSE_ANSWER_AFTER_CALL], again=True, finish=self.CUT, cap=8192)

    def test_without_room_it_ends_as_cut(self):
        used = self.ask("chat", False, None, [CALL + D.EOT, "837" + D.EOT])[3] - len("837") - 1
        self.assertEqual(self.ask("chat", False, None, [CALL + D.EOT], cap=used + 20), ("", 0, "length", used))

    def test_calls_that_are_allowed_still_go_out(self):
        for route in self.STOP:
            for stream in (False, True):
                text, calls, why, _ = self.ask(route, stream, None, [PLAN + CALL + D.EOT], choice="auto")
                self.assertEqual((text, calls), (PLAN, 1), (route, stream))
                self.assertEqual(len(self.engine.prompts), 1)


if __name__ == "__main__":
    unittest.main()
