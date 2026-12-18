"""#8394: a streamed tool call echoed back by the client renders in the order the model wrote its arguments.

A streamed call sends its non-string arguments when the call closes (#5493), so `background, command, timeout` reaches the client
as `{"command":...,"background":...,"timeout":...}`.  A client that echoes that JSON back (OpenCode) made the history render the
call in another order than the engine generated and holds, and the next turn read its whole prompt again.  The call's id now
brings back the model's order.  The issue's call goes through OutputParser, its streamed arguments are echoed as the client sends
them, and the next turn's prompt (Service.render_prompt, the vendored Qwen4 template) is compared with the stream the engine holds.
No engine, no tokenizer.

    python -m pytest serve/test_tool_args_generated_order.py
"""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

TERMINAL = Path(__file__).resolve().parents[1]
if str(TERMINAL) not in sys.path:
    sys.path.insert(0, str(TERMINAL))

from serve import frontend as FE  # noqa: E402
from serve import responses  # noqa: E402
from serve import server  # noqa: E402

DATA = TERMINAL / "tests" / "data" / "qwen4"
TOOLS = [{"type": "function", "function": {"name": "shell", "parameters": {"type": "object", "properties": {
    "command": {"type": "string"}, "background": {"type": "boolean"}, "timeout": {"type": "number"}}}}}]
CALL = ("<tool_call>\n<function=shell>\n<parameter=background>\ntrue\n</parameter>\n<parameter=command>\nls\n</parameter>\n"
        "<parameter=timeout>\n900000\n</parameter>\n</function>\n</tool_call>")
FIRST = [{"role": "user", "content": "List the files, in the background."}]
OFF = {"enable_thinking": False}


class GeneratedOrder(unittest.TestCase):
    """The module state of frontend (use_family) is set for the test and put back."""

    @classmethod
    def setUpClass(cls):
        cls.ct = FE.ChatTemplate(DATA / "chat_template.jinja")

    def setUp(self):
        self.addCleanup(FE.use_family, None)
        self.svc = object.__new__(server.Service)
        self.svc.hy4, self.svc.template, self.svc.stop_ids, self.svc.think_end = False, self.ct, set(), server.THINK_END
        self.svc.set_family("qwen4")

    def stream(self, step=3):
        """The call as the server streams it: the final call (the model's order) and the arguments text the client gets."""
        p = FE.OutputParser(thinking=False, tools=[t["function"] for t in TOOLS], stream_tools=True, recover=True)
        events = []
        for i in range(0, len(CALL), step):
            events += p.feed(CALL[i:i + step])
        events += p.finish("stop")
        call = next(e.call for e in events if e.kind == "tool_call")
        return call, "".join(e.text for e in events if e.kind == "tool_args")

    def next_prompt(self, call_id, arguments):
        """The next turn's prompt, from a history that echoes the call with `arguments` (a JSON string) and its result."""
        req = {"messages": FIRST + [
            {"role": "assistant", "content": "", "tool_calls": [{"id": call_id, "type": "function",
                                                                "function": {"name": "shell", "arguments": arguments}}]},
            {"role": "tool", "tool_call_id": call_id, "content": "a.txt"}], "tools": TOOLS}
        messages, tools, _ = FE.openai_to_messages(req)
        return self.svc.render_prompt(messages, tools, OFF)

    def test_the_stream_sends_the_non_string_arguments_last(self):
        call, streamed = self.stream()
        self.assertEqual(list(call.arguments), ["background", "command", "timeout"])
        self.assertTrue(streamed.startswith('{"command":'), streamed)

    def test_the_echoed_call_continues_the_held_stream(self):
        for step in (1, 3, 17):
            with self.subTest(step=step):
                call, streamed = self.stream(step)
                server.remember_call_order(call)          # what Service.run does with each final call
                messages, tools, _ = FE.openai_to_messages({"messages": FIRST, "tools": TOOLS})
                held = self.svc.render_prompt(messages, tools, OFF) + CALL + "<|im_end|>"
                self.assertTrue(self.next_prompt(call.id, streamed).startswith(held))

    def test_an_unknown_id_or_other_names_are_left_as_sent(self):
        call, streamed = self.stream()
        server.remember_call_order(call)
        sent = self.next_prompt("call_not_generated_here", streamed)
        self.assertLess(sent.index("<parameter=command>"), sent.index("<parameter=background>"))
        other = self.next_prompt(call.id, '{"command":"ls","background":true}')      # a name fewer: not the generated call
        self.assertLess(other.index("<parameter=command>"), other.index("<parameter=background>"))

    def test_the_anthropic_history_gets_the_order_back(self):
        """Anthropic streams the same JSON (input_json_delta); its client sends the parsed `input` object back."""
        call, streamed = self.stream()
        server.remember_call_order(call)
        messages, _, _ = FE.anthropic_to_messages({"messages": [
            {"role": "user", "content": FIRST[0]["content"]},
            {"role": "assistant", "content": [{"type": "tool_use", "id": call.id, "name": "shell", "input": json.loads(streamed)}]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": call.id, "content": "a.txt"}]}],
            "tools": [{"name": "shell", "input_schema": TOOLS[0]["function"]["parameters"]}]})
        echoed = next(m for m in messages if m.get("tool_calls"))["tool_calls"][0]["function"]["arguments"]
        self.assertEqual(list(echoed), ["background", "command", "timeout"])

    def test_the_responses_input_gets_the_order_back(self):
        call, streamed = self.stream()
        server.remember_call_order(call)
        messages = responses.input_messages({"input": [
            {"type": "message", "role": "user", "content": FIRST[0]["content"]},
            {"type": "function_call", "call_id": call.id, "name": "shell", "arguments": streamed},
            {"type": "function_call_output", "call_id": call.id, "output": "a.txt"}],
            "tools": [{"type": "function", **t["function"]} for t in TOOLS]})
        echoed = next(m for m in messages if m.get("tool_calls"))["tool_calls"][0]["function"]["arguments"]
        self.assertEqual(list(echoed), ["background", "command", "timeout"])


if __name__ == "__main__":
    unittest.main()
