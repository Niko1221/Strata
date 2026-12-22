"""Xing4.0's spelling, parser, template switch and engine kind.  No engine, no GPU."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from serve import toolformat, xing4_dialect as D, xing4_kind as K
from serve.frontend import ChatTemplate, OutputParser, Xing4OutputParser, parser_for_template

TEMPLATE = """{%- macro visible_text(content) -%}
{{- content -}}
{%- endmacro -%}
{%- if messages[0]["role"] == "system" -%}
{%- set loop_messages = messages[1:] -%}
{%- else -%}
{%- set loop_messages = messages -%}
{%- endif -%}
{%- if not tools is defined -%}{%- set tools = [] -%}{%- endif -%}
{%- if messages[0]["role"] == "system" -%}<_system>{{ visible_text(messages[0]["content"]) }}{%- else -%}<_system>{%- endif -%}
{%- if tools -%}
# Tools
<tools>{% for tool in tools %}{{ tool | tojson }}{% endfor %}</tools>
<tool_call>{function-name}<param_key>{param-key-1}</param_key><param_value>{param-value-1}</param_value>...</tool_call>
{%- endif -%}
{%- for m in loop_messages -%}
{%- if m.role == "user" -%}<_user>{{ visible_text(m.content) }}
{%- elif m.role == "assistant" -%}
<_bot>
{%- if enable_thinking is not defined or enable_thinking -%} thinking
{{- m.reasoning_content or "" }}
</think>
{%- else -%}</think>
{%- endif -%}
{%- if m.content -%}{{ m.content }}{%- endif -%}
{%- for tc in m.tool_calls or [] -%}{%- set fn = tc.function or tc -%}<tool_call>{{ fn.name }}{%- for k, v in fn.arguments.items() -%}<param_key>{{ k }}</param_key><param_value>{{ v }}</param_value>{%- endfor -%}</tool_call>{%- endfor -%}
<_end>
{%- elif m.role == "tool" -%}<_observation><tool_response>{{ m.content }}</tool_response>
{%- elif m.role == "system" -%}<_system>{{ visible_text(m.content) }}
{%- endif -%}
{%- endfor -%}
{%- if add_generation_prompt -%}<_bot>{{ '</think>' if (enable_thinking is defined and not enable_thinking) else ' thinking\n' }}{%- endif -%}
"""

WEATHER = [{"type": "function", "function": {"name": "get_weather", "description": "weather",
            "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"}}}}}]
CALL = "<tool_call>get_weather<param_key>city</param_key><param_value>Paris</param_value><param_key>days</param_key><param_value>3</param_value></tool_call>"
QWEN = ("<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n<parameter=days>\n3\n</parameter>\n"
        "</function>\n</tool_call>")


def feed_by(text: str, size: int) -> str:
    d = D.Xing4Dialect()
    out = [d.feed(text[i:i + size]) for i in range(0, len(text), size)]
    out.append(d.feed("", final=True))
    return "".join(out)


class DialectTest(unittest.TestCase):
    def test_a_call_becomes_the_qwen_form(self):
        self.assertEqual(D.translate(CALL), QWEN)

    def test_every_split_gives_the_same_result(self):
        text = f"Let me check.\n{CALL}\n{CALL.replace('Paris', 'Rome')}tail"
        want = D.translate(text)
        for size in range(1, 12):
            self.assertEqual(feed_by(text, size), want, size)
        for cut in range(len(text) + 1):
            d = D.Xing4Dialect()
            self.assertEqual(d.feed(text[:cut]) + d.feed(text[cut:]) + d.feed("", final=True), want, cut)

    def test_value_streams_and_keeps_angle_brackets(self):
        d = D.Xing4Dialect()
        out = d.feed("<tool_call>write<param_key>code</param_key><param_value>if a < b && c > d:")
        self.assertIn("if a < b && c > d:", out)
        out += d.feed("</param_value></tool_call>", final=True)
        self.assertEqual(out, "<tool_call>\n<function=write>\n<parameter=code>\nif a < b && c > d:\n</parameter>\n</function>\n</tool_call>")

    def test_call_without_arguments_and_other_text(self):
        self.assertEqual(D.translate("hi <tool_call>ping</tool_call> bye"),
                         "hi <tool_call>\n<function=ping>\n</function>\n</tool_call> bye")
        self.assertEqual(D.translate("reason about <param_key> alone"), "reason about <param_key> alone")

    def test_cut_call_and_force_text(self):
        self.assertEqual(D.translate("<tool_call>get_wea"), "<tool_call>\n<function=get_wea>")
        self.assertEqual(D.force_text("<tool_call>\n<function=get_weather>\n"), "<tool_call>get_weather")
        self.assertEqual(D.force_text(None), None)

    def test_other_families_tool_markers_are_dropped_and_flagged(self):
        for marker in ("<｜tool_calls>", "<｜DSML｜tool_calls>", "<｜tool_call>"):
            for size in (1, 2, 100):
                d = D.Xing4Dialect()
                out = "".join(d.feed(("hi " + marker + " after")[i:i + size])
                              for i in range(0, len("hi " + marker + " after"), size))
                out += d.feed("", final=True)
                self.assertEqual(out, "hi ", (marker, size))
                self.assertEqual(d.bad_markers, 1, (marker, size))


class ParserTest(unittest.TestCase):
    def parse(self, text, *, thinking, size=3):
        p = Xing4OutputParser(thinking=thinking, tools=[t["function"] for t in WEATHER], stream_tools=True, recover=True)
        events = []
        for i in range(0, len(text), size):
            events += p.feed(text[i:i + size])
        events += p.finish("stop")
        return events

    def test_tool_call_event(self):
        for size in (1, 2, 7, 1000):
            ev = self.parse(f"Checking.\n{CALL}", thinking=False, size=size)
            calls = [e.call for e in ev if e.kind == "tool_call"]
            self.assertEqual(len(calls), 1, size)
            self.assertEqual(calls[0].name, "get_weather")
            self.assertEqual(calls[0].arguments, {"city": "Paris", "days": 3})
            self.assertEqual("".join(e.text for e in ev if e.kind == "content").strip(), "Checking.")

    def test_thinking_on_and_off(self):
        ev = self.parse("Need weather.</think>Sure.", thinking=True)
        self.assertEqual("".join(e.text for e in ev if e.kind == "reasoning").strip(), "Need weather.")
        self.assertEqual("".join(e.text for e in ev if e.kind == "content").strip(), "Sure.")
        ev = self.parse("Just the answer.", thinking=False)
        self.assertFalse([e for e in ev if e.kind == "reasoning"])

    def test_non_xing4_tool_markers_do_not_reach_content(self):
        p = Xing4OutputParser(thinking=False, tools=[t["function"] for t in WEATHER], stream_tools=True, recover=True)
        events = p.feed("hi <｜DSML｜tool_calls>")
        events += p.finish("stop")
        self.assertEqual("".join(e.text or "" for e in events if e.kind == "content"), "hi ")
        self.assertEqual(p.bad_markup, 1)


class TemplateAndKindTest(unittest.TestCase):
    def template(self) -> ChatTemplate:
        with tempfile.NamedTemporaryFile("w", suffix=".jinja", delete=False, encoding="utf-8") as f:
            f.write(TEMPLATE)
            path = Path(f.name)
        self.addCleanup(path.unlink)
        return ChatTemplate(path)

    def test_format_parser_and_caps(self):
        self.assertEqual(toolformat.tool_format(TEMPLATE), "xing4")
        self.assertIs(parser_for_template(TEMPLATE), Xing4OutputParser)
        self.assertIs(parser_for_template(None), OutputParser)
        caps = self.template().caps
        self.assertEqual(caps, {"supports_tools": True, "supports_tool_calls": True, "supports_system_role": True,
                                "supports_parallel_tool_calls": True, "supports_preserve_reasoning": True})

    def test_template_switch(self):
        t = self.template()
        msgs = [{"role": "user", "content": "hi"}]
        try:
            D.set_default("on")
            self.assertTrue(t.render(msgs).endswith(" thinking\n"))
            self.assertTrue(t.render(msgs, enable_thinking=False).endswith("</think>"))
            self.assertTrue(t.render(msgs, reasoning_effort="high").endswith(" thinking\n"))
        finally:
            D.set_default("on")

    def test_kind(self):
        self.assertTrue(K.is_xing4({"arch": "xing4_0"}))
        self.assertTrue(K.is_xing4({"args": ["--native", "/data/Xing4.0-29B-A4B-GGUF/xing4_0-29b-q6_k.gguf"]}))
        self.assertFalse(K.is_xing4({"arch": "qwen4exp"}))
        self.assertEqual(K.thinking_default({}), "on")
        self.assertEqual(K.thinking_default({"thinking": "off"}), "off")
        self.assertEqual(K.engine_args({"args": ["--native", "x.gguf", "--context", "4096"]}),
                         ["--native", "x.gguf", "--context", "4096"])


if __name__ == "__main__":
    unittest.main()
