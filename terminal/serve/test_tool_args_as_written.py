"""A tool call the model wrote comes back in the history rendered exactly as the model wrote it (frontend.WrittenCalls).

Qwen4 writes a boolean as `True` (sometimes `true`), #5979 reads both as true, and the template renders `true`: the
prompt then differs from the slot at that token and a hybrid model reads the whole conversation again.  The same for
every non-string value json.dumps spells otherwise.  These tests render with the vendored Qwen4 template."""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

TERMINAL = Path(__file__).resolve().parents[1]
for p in (TERMINAL, TERMINAL / "tools"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from serve import frontend as F
from serve.frontend import ChatTemplate, OutputParser, WrittenCalls, anthropic_to_messages, openai_to_messages, parse_tool_call

DATA = TERMINAL / "tests" / "data"
TOOL = {"name": "show_widget", "parameters": {"type": "object", "properties": {
    "html": {"type": "string"}, "pin": {"type": "boolean"}, "height": {"type": "integer"}, "ratio": {"type": "number"},
    "refresh": {"type": "object"}, "tags": {"type": "array"}, "note": {"type": ["string", "null"]}, "count": {"type": ["integer", "null"]}}}}
HTML = '<div style="color:red">\n  <b>True</b> 1.50 {"a":1}\n</div>'


def body(values: dict) -> str:
    """A call body in the template's form, each value written exactly as given."""
    return "<function=show_widget>\n" + "".join(f"<parameter={k}>\n{v}\n</parameter>\n" for k, v in values.items()) + "</function>"


WRITTEN = {"html": HTML, "pin": "True", "height": "+420", "ratio": "1.50", "refresh": '{"every_s":300,"on_focus":True}',
           "tags": '[\n  "a",\n  "b"\n]'}


class AsWritten(unittest.TestCase):
    def setUp(self):
        self.saved = F.WRITTEN_CALLS
        F.WRITTEN_CALLS = WrittenCalls()
        self.qwen4 = ChatTemplate(DATA / "qwen4" / "chat_template.jinja")

    def tearDown(self):
        F.WRITTEN_CALLS = self.saved

    def model_call(self, values=WRITTEN):
        """What the server does with the model's output: parse it (streamed) and keep the finished call."""
        parser = OutputParser(thinking=False, tools=[TOOL], stream_tools=True)
        events = parser.feed("<tool_call>\n" + body(values) + "\n</tool_call>") + parser.finish()
        calls = [e.call for e in events if e.kind == "tool_call"]
        self.assertEqual(len(calls), 1, events)
        F.WRITTEN_CALLS.remember(calls[0])        # server.py: Service.run's cut()
        return calls[0]

    def rendered_call(self, messages, tools):
        out = self.qwen4.render(messages, tools=tools, add_generation_prompt=True)
        return out[out.rindex("<tool_call>") + len("<tool_call>\n"):out.rindex("</tool_call>") - 1]

    def openai_history(self, call, arguments):
        return {"tools": [{"type": "function", "function": TOOL}], "messages": [
            {"role": "user", "content": "show it"},
            {"role": "assistant", "content": "", "tool_calls": [{"id": call.id, "type": "function", "function": {
                "name": call.name, "arguments": arguments}}]},
            {"role": "tool", "tool_call_id": call.id, "content": "shown"}]}

    def test_parse_keeps_only_values_the_template_would_spell_otherwise(self):
        call = parse_tool_call(body({**WRITTEN, "note": "None", "count": "None"}), TOOL)
        self.assertEqual((call.arguments["pin"], call.arguments["note"], call.arguments["count"]), (True, "None", None))
        self.assertEqual(call.written, {"pin": "True", "height": "+420", "ratio": "1.50", "refresh": WRITTEN["refresh"],
                                        "tags": WRITTEN["tags"], "count": "None"}, "a string stays as written anyway")
        canonical = parse_tool_call(body({"pin": "true", "height": "420", "refresh": '{"every_s": 300}', "html": "x"}), TOOL)
        self.assertEqual(canonical.written, {}, "already the template's spelling: nothing kept")

    def test_a_value_written_twice_keeps_the_later_spelling(self):
        call = parse_tool_call("<function=show_widget>\n<parameter=pin>\nTrue\n</parameter>\n"
                               "<parameter=pin>\nfalse\n</parameter>\n</function>", TOOL)
        self.assertEqual((call.arguments, call.written), ({"pin": False}, {}))

    def test_openai_history_renders_the_call_as_written(self):
        call = self.model_call()
        for arguments in (json.dumps(call.arguments), call.arguments):     # as text (OpenAI) or as an object
            messages, tools, _ = openai_to_messages(self.openai_history(call, arguments))
            self.assertEqual(self.rendered_call(messages, tools), body(WRITTEN))

    def test_anthropic_history_renders_the_call_as_written(self):
        call = self.model_call()
        req = {"tools": [{"name": TOOL["name"], "input_schema": TOOL["parameters"]}], "messages": [
            {"role": "user", "content": "show it"},
            {"role": "assistant", "content": [{"type": "tool_use", "id": call.id, "name": call.name, "input": call.arguments}]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": call.id, "content": "shown"}]}]}
        messages, tools, _ = anthropic_to_messages(req)
        self.assertEqual(self.rendered_call(messages, tools), body(WRITTEN))

    def test_anything_else_renders_as_before(self):
        call = self.model_call()
        before = F.WRITTEN_CALLS
        changed = {**call.arguments, "height": 421}
        other_id = type(call)(name=call.name, arguments=call.arguments)
        cases = {"changed arguments": (call, changed), "another id": (other_id, call.arguments),
                 "client sends strings": (call, {**call.arguments, "pin": "True"})}
        for what, (c, arguments) in cases.items():
            messages, tools, _ = openai_to_messages(self.openai_history(c, arguments))
            plain = dict(messages[1]["tool_calls"][0])
            plain.pop("_written", None)
            plain.pop("_order", None)
            F.WRITTEN_CALLS = WrittenCalls(enabled=False)
            want = self.rendered_call([messages[0], {**messages[1], "tool_calls": [plain]}, messages[2]], tools)
            F.WRITTEN_CALLS = before
            self.assertEqual(self.rendered_call(messages, tools), want, what)
            self.assertNotIn("_written", messages[1]["tool_calls"][0], what)

    def test_switched_off(self):
        F.WRITTEN_CALLS = WrittenCalls(enabled=False)
        call = self.model_call()
        messages, _, _ = openai_to_messages(self.openai_history(call, call.arguments))
        self.assertNotIn("_written", messages[1]["tool_calls"][0])

    def test_a_template_that_quotes_strings_ignores_it(self):
        self.assertTrue(self.qwen4.writes_strings_as_is)
        inkling = ChatTemplate(DATA / "inkling" / "chat_template.jinja")
        self.assertFalse(inkling.writes_strings_as_is)
        call = self.model_call()
        messages, tools, _ = openai_to_messages(self.openai_history(call, call.arguments))
        plain = [dict(m) for m in messages]
        plain[1]["tool_calls"] = [{k: v for k, v in c.items() if k not in ("_written", "_order")} for c in messages[1]["tool_calls"]]
        self.assertEqual(inkling.render(messages, tools=tools), inkling.render(plain, tools=tools))

    def test_render_does_not_change_the_messages(self):
        call = self.model_call()
        messages, tools, _ = openai_to_messages(self.openai_history(call, call.arguments))
        snapshot = json.dumps(messages, sort_keys=True)
        self.qwen4.render(messages, tools=tools)
        self.assertEqual(json.dumps(messages, sort_keys=True), snapshot)

    def test_the_written_order_comes_back(self):
        # a streamed call reaches the client with its strings first ({"html": ..., "pin": ...}); the model wrote
        # pin first.  Rendered in the client's order, the prompt differs from the slot at the call's first parameter.
        written = {"pin": "true", "height": "420", "html": "x", "tags": '["a"]'}
        call = self.model_call(written)
        self.assertEqual(list(call.arguments), list(written))
        streamed = {"html": "x", "pin": True, "height": 420, "tags": ["a"]}
        for arguments in (json.dumps(streamed), streamed):
            messages, tools, _ = openai_to_messages(self.openai_history(call, arguments))
            self.assertEqual(self.rendered_call(messages, tools), body(written))

    def test_the_stream_sends_strings_first(self):
        # why the order is kept: the arguments text a streaming client puts together
        parser = OutputParser(thinking=False, tools=[TOOL], stream_tools=True)
        events = parser.feed("<tool_call>\n" + body({"pin": "true", "html": "x"}) + "\n</tool_call>") + parser.finish()
        text = "".join(e.text or "" for e in events if e.kind == "tool_args")
        self.assertEqual(list(json.loads(text)), ["html", "pin"])
        self.assertEqual(list([e.call for e in events if e.kind == "tool_call"][0].arguments), ["pin", "html"])

    def test_a_single_argument_or_canonical_values_keep_no_order(self):
        w = WrittenCalls()
        one = F.ToolCall(name="t", arguments={"pin": True})
        w.remember(one)
        self.assertIsNone(w.lookup_call(one.id, "t", {"pin": True}))
        two = F.ToolCall(name="t", arguments={"b": 1, "a": "x"})
        w.remember(two)
        self.assertEqual(w.lookup_call(two.id, "t", {"a": "x", "b": 1}), ({}, ["b", "a"]))
        self.assertIsNone(w.lookup(two.id, "t", {"a": "x", "b": 1}), "no value spelled otherwise")

    def test_bounded(self):
        w = WrittenCalls()
        w.MAX = 3
        calls = [F.ToolCall(name="t", arguments={"pin": True}, written={"pin": "True"}) for _ in range(5)]
        for c in calls:
            w.remember(c)
        self.assertIsNone(w.lookup(calls[0].id, "t", {"pin": True}))
        self.assertEqual(w.lookup(calls[4].id, "t", {"pin": True}), {"pin": "True"})


if __name__ == "__main__":
    unittest.main()
