"""Muse Glimmer's channel spelling (serve/muse_dialect.py), its parser (frontend.MuseOutputParser) and the tool-format detection.
No engine, no server: the dialect is pure text in, typed chunks out."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

TERMINAL = Path(__file__).resolve().parents[1]
if str(TERMINAL) not in sys.path:
    sys.path.insert(0, str(TERMINAL))
if str(TERMINAL / "tools") not in sys.path:
    sys.path.insert(0, str(TERMINAL / "tools"))

from serve import muse_dialect as D, toolformat
from serve.frontend import ChatTemplate, MuseOutputParser, parser_for_template

MSG = "<|message|>"


def whole(name, args_json):
    return D.call_text(name, args_json)


def chunks(text, size=None, final=True):
    d = D.MuseDialect()
    out = []
    if size is None:
        out += d.feed_channels(text, final=final)
    else:
        for i in range(0, len(text), size):
            out += d.feed_channels(text[i:i + size])
        out += d.feed_channels("", final=final)
    return merge(out)


def merge(chs):
    out = []
    for k, t in chs:
        if out and out[-1][0] == k and not (k == "content" and t.startswith("<tool_call>")) and not (k == "content" and out[-1][1].endswith("</tool_call>")):
            out[-1] = (k, out[-1][1] + t)
        else:
            out.append((k, t))
    return out


REASON = " to=self" + MSG + "plan it<|eom|>"
ANSWER = " to=user" + MSG + "The answer.<|eot|>"
CALL_BODY = ('<atem:function_calls><atem:invoke name="get_weather">'
             '<atem:parameter name="city">Paris</atem:parameter>'
             '<atem:parameter name="days">3</atem:parameter></atem:invoke></atem:function_calls>')
CALL = " to=get_weather" + MSG + CALL_BODY + "<|eot|>"
CALL_XML = whole("get_weather", '{"city": "Paris", "days": "3"}')


class DialectTest(unittest.TestCase):
    def test_reasoning_then_answer(self):
        self.assertEqual(chunks(REASON + ANSWER), [("reasoning", "plan it"), ("content", "The answer.")])

    def test_the_commentary_channel_is_content(self):
        self.assertEqual(chunks(REASON + " to=commentary" + MSG + "body<|eot|>"),
                         [("reasoning", "plan it"), ("content", "body")])

    def test_a_call_is_translated_to_the_xml_form(self):
        self.assertEqual(chunks(REASON + CALL), [("reasoning", "plan it"), ("content", CALL_XML)])

    def test_parameter_types(self):
        body = ('<atem:function_calls><atem:invoke name="f">'
                '<atem:parameter name="a">true</atem:parameter>'
                '<atem:parameter name="b">[1, 2]</atem:parameter>'
                '<atem:parameter name="c">{"x": 1}</atem:parameter>'
                '<atem:parameter name="d">plain</atem:parameter></atem:invoke></atem:function_calls>')
        (name, inner), = D._INVOKE.findall(body)
        params = {k: D._typed(v) for k, v in D._PARAM.findall(inner)}
        self.assertEqual(params, {"a": True, "b": [1, 2], "c": {"x": 1}, "d": "plain"})

    def test_two_invokes_in_one_block(self):
        body = ('<atem:function_calls>'
                '<atem:invoke name="a"><atem:parameter name="x">1</atem:parameter></atem:invoke>'
                '<atem:invoke name="b"><atem:parameter name="y">2</atem:parameter></atem:invoke>'
                '</atem:function_calls>')
        got = chunks(" to=a" + MSG + body + "<|eot|>")
        self.assertEqual([t for k, t in got], [whole("a", '{"x": "1"}'), whole("b", '{"y": "2"}')])

    def test_a_plain_reply_without_a_header_is_content(self):
        self.assertEqual(chunks("Hello there."), [("content", "Hello there.")])

    def test_every_split_gives_the_same_result(self):
        text = REASON + CALL
        want = chunks(text)
        self.assertEqual(sum(1 for k, t in want if t.startswith("<tool_call>")), 1)
        for size in range(1, len(text) + 1):
            self.assertEqual(chunks(text, size), want, size)

    def test_a_literal_header_mid_text_stays_text(self):
        text = "say  to=user" + MSG + " out loud<|eot|>"
        want = [("content", "say  to=user" + MSG + " out loud")]
        for size in (1, 5, len(text)):
            self.assertEqual(chunks(text, size), want, size)

    def test_a_call_written_in_the_reasoning_channel_stays_reasoning(self):
        text = " to=self" + MSG + "thinking" + CALL_BODY + "<|eot|>"
        self.assertEqual(chunks(text), [("reasoning", "thinking" + CALL_BODY)])

    def test_prose_after_a_bare_invoke_is_kept(self):
        text = (" to=get_weather" + MSG + '<atem:invoke name="get_weather">'
                '<atem:parameter name="city">Paris</atem:parameter></atem:invoke>then answer<|eot|>')
        self.assertEqual(chunks(text), [("content", whole("get_weather", '{"city": "Paris"}')),
                                        ("content", "then answer")])

    def test_a_loose_invoke_without_the_wrapper_is_a_call(self):
        text = (" to=user" + MSG + '<atem:invoke name="get_weather">'
                '<atem:parameter name="city">Paris</atem:parameter></atem:invoke><|eot|>')
        self.assertEqual(chunks(text), [("content", whole("get_weather", '{"city": "Paris"}'))])

    def test_a_half_written_call_is_never_emitted_without_its_close(self):
        d = D.MuseDialect()
        body = CALL[CALL.index(CALLS := "<atem:function_calls>"):CALL.index("</atem:function_calls>")]
        self.assertEqual(d.feed_channels(CALL[:CALL.index("</atem:function_calls>")]), [])
        self.assertEqual(d.feed_channels("", final=True), [("content", body)])


XML_CALL = ('<tool_call>\n<function=bash>\n<arguments>{"command": "ls -la /"}</arguments>\n'
            "</function>\n</tool_call>")


class ContentCallTest(unittest.TestCase):
    """What the 1.5 pack does in practice: the call is written inside the answer channel, after prose, as the XML spelling."""

    def test_prose_then_a_call_in_the_answer_channel(self):
        got = chunks(REASON + " to=commentary" + MSG + "Listing the repository contents now." + XML_CALL + "<|eot|>")
        self.assertEqual(got, [("reasoning", "plan it"),
                               ("content", "Listing the repository contents now."),
                               ("content", whole("bash", '{"command": "ls -la /"}'))])

    def test_a_call_with_no_header_at_all(self):
        self.assertEqual(chunks(XML_CALL), [("content", whole("bash", '{"command": "ls -la /"}'))])

    def test_the_parameter_spelling(self):
        block = ("<tool_call>\n<function=f>\n<parameter=a>1</parameter>\n"
                 "<parameter=b>true</parameter>\n</function>\n</tool_call>")
        self.assertEqual(chunks(" to=user" + MSG + block + "<|eot|>"),
                         [("content", whole("f", '{"a": "1", "b": true}'))])

    def test_two_calls_in_one_block(self):
        block = ("<tool_call><function=a><arguments>{}</arguments></function>"
                 "<function=b><arguments>{\"k\": 1}</arguments></function></tool_call>")
        self.assertEqual(chunks(block), [("content", whole("a", "{}")), ("content", whole("b", '{"k": 1}'))])

    def test_a_block_nothing_can_read_stays_text(self):
        got = chunks("x<tool_call>junk</tool_call>y<|eot|>")
        self.assertEqual([k for k, _ in got], ["content", "content", "content"])   # merge() keeps a call-shaped block apart
        self.assertEqual("".join(t for _, t in got), "x<tool_call>junk</tool_call>y")

    def test_every_split_of_a_content_call(self):
        text = REASON + " to=user" + MSG + "one sec." + XML_CALL + "<|eot|>"
        want = chunks(text)
        for size in range(1, len(text) + 1):
            self.assertEqual(chunks(text, size), want, size)

    def test_the_bare_function_opener_with_atem_parameters(self):
        # what the live service wrote 2026-12-20: to=computer<|message|><function name=computer> ... <atem:parameter name=command>
        reply = (" to=computer" + MSG + "<function name=computer>\n"
                 "<atem:parameter name=command>ls -la /tmp</atem:parameter>\n"
                 "</atem:invoke>\n</atem:function_calls><|eot|>")
        self.assertEqual(chunks(reply), [("content", whole("computer", '{"command": "ls -la /tmp"}'))])

    def test_an_unquoted_atem_invoke(self):
        block = ('<atem:function_calls><atem:invoke name=f>'
                 "<atem:parameter name=x>1</atem:parameter></atem:invoke></atem:function_calls>")
        self.assertEqual(chunks(" to=f" + MSG + block + "<|eot|>"), [("content", whole("f", '{"x": "1"}'))])

    def test_the_parser_sees_the_content_call(self):
        p = MuseOutputParser(tools=[{"name": "bash", "parameters": {"type": "object", "properties": {}}}])
        text = " to=commentary" + MSG + "one sec." + XML_CALL + "<|eot|>"
        ev = []
        for i in range(0, len(text), 5):
            ev += p.feed(text[i:i + 5])
        ev += p.finish()
        self.assertEqual("".join(e.text for e in ev if e.kind == "content").strip(), "one sec.")
        calls = [e.call for e in ev if e.kind == "tool_call"]
        self.assertEqual([c.name for c in calls], ["bash"])
        self.assertEqual(calls[0].arguments, {"command": "ls -la /"})


class MuseArgumentTest(unittest.TestCase):
    opener = '<atem:invoke name="echo">'

    def parse(self, body, properties, required, recipient="echo", declared="echo"):
        tools = [{"name": declared, "parameters": {
            "type": "object", "required": required, "properties": properties}}]
        s = f" to={recipient}{MSG}{body}{D.EOM}"
        results = []
        for stream in (True, False):
            for step in (1, 7, len(s)):
                p = MuseOutputParser(tools=tools, declared_only=True, stream_tools=stream)
                events = []
                for i in range(0, len(s), step):
                    events.extend(p.feed(s[i:i + step]))
                events.extend(p.finish("stop"))
                calls = [e.call.arguments for e in events if e.kind == "tool_call"]
                if not calls:
                    self.assertFalse([e for e in events if e.kind.startswith("tool_")])
                results.append(calls)
        self.assertEqual(results, [results[0]] * len(results))
        return results[0]

    def call(self, text):
        return self.opener + '<atem:parameter name="text">' + text + '</atem:parameter></atem:invoke>'

    def echo(self, body, **kwargs):
        return self.parse(body, {"text": {"type": "string"}}, ["text"], **kwargs)

    def test_tag_in_argument_does_not_start_a_call(self):
        value = "Example: " + self.opener
        self.assertEqual(self.echo(D.CALLS_OPEN + self.call(value) + D.CALLS_CLOSE), [{"text": value}])
        body = D.CALLS_OPEN + self.call(value) + self.call("next") + D.CALLS_CLOSE
        self.assertEqual(self.echo(body), [{"text": value}, {"text": "next"}])
        self.assertEqual(self.echo(self.call(value)), [{"text": value}])

    def test_function_tags_in_xml_and_json_arguments(self):
        for field in ('<parameter=text>Example: <function=echo></parameter>',
                      '<arguments>{"text":"Example: <function=echo>"}</arguments>'):
            body = "<tool_call><function=echo>" + field + "</function></tool_call>"
            self.assertEqual(self.echo(body, recipient="user"), [{"text": "Example: <function=echo>"}])

    def test_incomplete_invoke_is_never_emitted(self):
        # Both wrapped and bare invocations require a matching closing tag.
        self.assertEqual(self.echo(self.opener), [])
        self.assertEqual(self.echo(D.CALLS_OPEN + self.opener), [])
        self.assertEqual(self.echo(self.opener + '</atem:invoke>'), [{}])
        self.assertEqual(self.parse(self.opener + '</atem:invoke>', {}, []), [{}])

    def test_declared_strings_keep_the_original_text(self):
        for text in ("hello", "true", "false", "null", '{"a":1}', "[1, 2]", "  true  ", ""):
            with self.subTest(text=text):
                body = D.CALLS_OPEN + self.call(text) + D.CALLS_CLOSE
                self.assertEqual(self.echo(body), [{"text": text}])
        self.assertEqual(self.echo(self.call("true"), declared="test.echo"), [{"text": "true"}])

    def test_other_types_and_schema_free_inference(self):
        body = (self.opener + '<atem:parameter name="flag">true</atem:parameter>'
                '<atem:parameter name="data">{"a":1}</atem:parameter>'
                '<atem:parameter name="extra">[1]</atem:parameter></atem:invoke>')
        props = {"flag": {"type": "boolean"}, "data": {"type": "object"}}
        self.assertEqual(self.parse(body, props, ["data"]), [{"flag": True, "data": {"a": 1}, "extra": [1]}])


class ParserTest(unittest.TestCase):
    def test_muse_template_bos_is_scoped_to_muse(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "chat_template.jinja"
            src = "{{ bos_token }}<|start|>system<|message|>"
            path.write_text(src + "{# <atem:function_calls> #}", encoding="utf-8")
            muse = ChatTemplate(path)
            self.assertEqual(muse.render([]), "<|begin_of_text|><|start|>system<|message|>")
            path.write_text(src, encoding="utf-8")
            self.assertEqual(ChatTemplate(path).render([]), "<|start|>system<|message|>")

    def test_example_names_follow_the_declared_tool_shape(self):
        note = ("(If the tool namespace is not specified, invoke the function directly as "
                "`example_function_name_1` rather than `example_tool_name_1.example_function_name_1`)")
        examples = "".join(f'to=example_tool_name_{i}.example_function_name_{i}\\n'
                           f'<atem:invoke name="example_tool_name_{i}.example_function_name_{i}">'
                           for i in (1, 2))
        src = ("{{ messages[0].content }}{% if tools %}<atem:function_calls>" + note + examples + "{% endif %}")
        messages = [{"role": "user", "content": "to=example_tool_name_1.example_function_name_1"}]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "chat_template.jinja"
            path.write_text(src, encoding="utf-8")
            template = ChatTemplate(path)
            for tools in ([{"name": "Bash"}], [{"type": "function", "function": {"name": "Read"}}]):
                text = template.render(messages, tools)
                self.assertTrue(text.startswith(messages[0]["content"]))
                self.assertIn("to=example_function_name_1", text)
                self.assertIn('<atem:invoke name="example_function_name_2">', text)
                self.assertNotIn('name="example_tool_name_', text)
            for tools in ([{"type": "namespace", "name": "git"}], [{"name": "Read"}, {"name": "git.pull"}]):
                self.assertTrue(template.render(messages, tools).endswith(note + examples))
            self.assertEqual(template.render(messages), messages[0]["content"])
            self.assertIsNone(D.flat_tool_template(src.replace("to=example_tool_name_2", "to=updated")))

    def test_the_template_selects_the_muse_parser(self):
        src = "{{ prompt }} to={{ role }}" + MSG + "<atem:function_calls>"
        self.assertEqual(toolformat.tool_format(src), "muse")
        self.assertIs(parser_for_template(src), MuseOutputParser)

    def test_a_forced_call_opens_at_any_channel_boundary(self):
        p = MuseOutputParser(tools=[{"name": "get_weather", "parameters": {"type": "object", "properties": {}}}])
        p.feed(" to=self" + MSG + "thinking")
        self.assertTrue(p.reasoning_now)
        self.assertTrue(p.force_open)      # a forced call skips the reasoning channel
        self.assertTrue(p.clean)           # ... where a budget wrap-up could close it
        p.feed(D.EOM + " to=user" + MSG)
        self.assertFalse(p.reasoning_now)
        self.assertFalse(p.clean)          # the answer channel is not a reasoning wrap point
        self.assertTrue(p.force_open)      # ... but a forced call opens there
        p.feed("The answer.<|eot|>")
        self.assertEqual(p._dialect.state, "end")
        self.assertFalse(p.force_open)     # never after the reply ended

    def test_a_call_surfaces_as_a_tool_event(self):
        p = MuseOutputParser(tools=[{"name": "get_weather", "parameters": {"type": "object", "properties": {}}}])
        text = REASON + CALL
        ev = []
        for i in range(0, len(text), 7):
            ev += p.feed(text[i:i + 7])
        ev += p.finish()
        self.assertEqual("".join(e.text for e in ev if e.kind == "reasoning"), "plan it")
        calls = [e.call for e in ev if e.kind == "tool_call"]
        self.assertEqual([c.name for c in calls], ["get_weather"])
        self.assertEqual(calls[0].arguments, {"city": "Paris", "days": "3"})


class ForceEffortAndBudgetTest(unittest.TestCase):
    def test_openai_function_tools_keep_their_names_for_forced_choice(self):
        from serve.frontend import forced_call
        tool = {"type": "function", "function": {"name": "get_weather"}}
        self.assertEqual(forced_call({"type": "function", "function": {"name": "get_weather"}}, [tool]),
                         "<tool_call>\n<function=get_weather>\n")

    def test_forced_call_uses_the_muse_recipient_and_atem_opening(self):
        self.assertEqual(D.force_text("<tool_call>\n<function=get_weather>\n"),
                         ' to=get_weather' + MSG + '<atem:function_calls>\n<atem:invoke name="get_weather">\n')
        self.assertEqual(D.force_text("<tool_call>\n"), " to=")
        self.assertEqual(D.force_text(None), None)

    def test_the_forced_opening_is_read_as_a_call(self):
        p = MuseOutputParser(tools=[{"name": "get_weather", "parameters": {"type": "object",
                                                                           "properties": {"city": {"type": "string"}}}}])
        ev = p.feed(D.force_text("<tool_call>\n<function=get_weather>\n"))
        ev += p.feed('<atem:parameter name="city">Paris</atem:parameter></atem:invoke>'
                     '</atem:function_calls><|eot|>')
        ev += p.finish()
        calls = [e.call for e in ev if e.kind == "tool_call"]
        self.assertEqual([(c.name, c.arguments) for c in calls], [("get_weather", {"city": "Paris"})])

    def test_a_forced_call_after_the_reasoning_budget_skips_the_answer_channel(self):
        p = MuseOutputParser(tools=[{"name": "get_weather", "parameters": {"type": "object",
                                                                           "properties": {"city": {"type": "string"}}}}])
        ev = p.feed(" to=self" + MSG + "thinking")
        ev += p.feed((p.wrap_up_for_force or "") + D.force_text("<tool_call>\n<function=get_weather>\n"))
        ev += p.feed('<atem:parameter name="city">Paris</atem:parameter></atem:invoke>'
                     '</atem:function_calls><|eot|>')
        ev += p.finish()
        self.assertEqual("".join(e.text for e in ev if e.kind == "reasoning"), "thinking")
        calls = [e.call for e in ev if e.kind == "tool_call"]
        self.assertEqual([(c.name, c.arguments) for c in calls], [("get_weather", {"city": "Paris"})])

    def test_reasoning_effort_map_and_off(self):
        from serve import frontend
        old = frontend._FAMILY, dict(frontend.EFFORT), dict(frontend._OFF_KWARGS)
        try:
            frontend.use_family("muse")
            self.assertEqual(frontend.effort_kwargs("none"), {"reasoning_effort": "low"})
            self.assertEqual(frontend.effort_kwargs("low"), {"reasoning_effort": "low"})
            self.assertEqual(frontend.effort_kwargs("medium"), {"reasoning_effort": "medium"})
            self.assertEqual(frontend.effort_kwargs("high"), {"reasoning_effort": "high"})
            self.assertEqual(frontend.effort_kwargs("max"), {"reasoning_effort": "xhigh"})
            with self.assertRaises(ValueError):
                frontend.effort_kwargs("bogus")
        finally:
            frontend._FAMILY = old[0]
            frontend.EFFORT.clear()
            frontend.EFFORT.update(old[1])
            frontend._OFF_KWARGS.clear()
            frontend._OFF_KWARGS.update(old[2])

    def test_the_budget_wrap_closes_reasoning_and_opens_the_answer(self):
        p = MuseOutputParser()
        ev = p.feed(" to=self" + MSG + "thinking")
        self.assertTrue(p.reasoning_now)
        self.assertTrue(p.clean)
        ev += p.feed(D.WRAP_UP + "The answer.<|eot|>")
        ev += p.finish()
        self.assertEqual("".join(e.text for e in ev if e.kind == "reasoning"), "thinking")
        self.assertEqual("".join(e.text for e in ev if e.kind == "content"), "The answer.")


class DeclaredTypeAndNestedOpenerTest(unittest.TestCase):
    """An opener inside a parameter value is text, not a second call; a declared string stays text."""

    def _parse(self, body):
        tools = [{"name": "echo", "parameters": {"type": "object", "required": ["text"],
                                                  "properties": {"text": {"type": "string"}}}}]
        p = MuseOutputParser(tools=tools, declared_only=True, stream_tools=True)
        text = " to=echo<|message|>" + body + "<|eom|>"
        events = []
        for i in range(0, len(text), 7):
            events.extend(p.feed(text[i:i + 7]))
        events.extend(p.finish("stop"))
        return [e.call.arguments for e in events if e.kind == "tool_call"]

    def test_opener_inside_a_value_is_one_call(self):
        opener = '<atem:invoke name="echo">'
        body = ('<atem:function_calls>' + opener + '<atem:parameter name="text">Example: ' + opener +
                '</atem:parameter></atem:invoke></atem:function_calls>')
        self.assertEqual(self._parse(body), [{"text": 'Example: ' + opener}])

    def test_a_declared_string_stays_text(self):
        opener = '<atem:invoke name="echo">'
        for value in ("true", '{"a":1}', "[1]"):
            body = ('<atem:function_calls>' + opener + '<atem:parameter name="text">' + value +
                    '</atem:parameter></atem:invoke></atem:function_calls>')
            self.assertEqual(self._parse(body), [{"text": value}], value)

    def test_a_nested_parameter_opener_inside_a_value_is_text(self):
        opener = '<atem:invoke name="echo">'
        inner = '<atem:parameter name="shadow">99</atem:parameter>'
        body = ('<atem:function_calls>' + opener + '<atem:parameter name="text">x ' + inner +
                '</atem:parameter></atem:invoke></atem:function_calls>')
        self.assertEqual(self._parse(body), [{"text": 'x ' + inner}])

    def test_a_declared_key_matches_case_and_hyphen_aliases(self):
        types = {"max_tokens": "integer", "Temperature": "number"}
        self.assertEqual(D._declares(types, "Max-Tokens"), "integer")
        self.assertEqual(D._declares(types, "temperature"), "number")
        self.assertEqual(D._declares(types, "max_tokens"), "integer")
        self.assertIsNone(D._declares(types, "other"))
        self.assertIsNone(D._declares(None, "other"))


class AdversarialStreamTest(unittest.TestCase):
    """The channel state machine and the call readers at every chunk edge: a held tag or opener never leaks as text,
    a close tag inside a value is the value's text, and a stray protocol tag is no text at all."""

    TOOLS = [{"name": "f", "parameters": {"type": "object", "properties": {"x": {"type": "string"}}}}]

    def every_split(self, text, want):
        self.assertEqual(chunks(text), want, "whole")
        for size in (1, 2, 3, 5, 7, 1000):
            self.assertEqual(chunks(text, size), want, size)

    def test_a_quoted_recipient_is_the_channel(self):
        self.every_split(' to="self"' + MSG + "think<|eom|> to=\"user\"" + MSG + "hi<|eot|>",
                         [("reasoning", "think"), ("content", "hi")])

    def test_a_header_without_the_start_tag_is_the_header(self):
        self.every_split("assistant to=user" + MSG + "hi<|eot|>", [("content", "hi")])

    def test_a_stray_channel_end_is_no_text(self):
        self.every_split(" to=user" + MSG + "hi<|eom|><|eot|>", [("content", "hi")])
        self.every_split(" to=user" + MSG + "hi<|eom|><|eom|> to=user" + MSG + "again<|eot|>",
                         [("content", "hiagain")])
        self.every_split("<|eom|> to=user" + MSG + "hi<|eot|>", [("content", "hi")])

    def test_a_bare_opener_split_across_chunks_is_one_call(self):
        call = '<function=f><arguments>{}</arguments></function>'
        self.every_split(" to=user" + MSG + "run " + call + "<|eot|>",
                         [("content", "run "), ("content", whole("f", "{}"))])
        self.every_split("run " + call + " tail", [("content", "run "), ("content", whole("f", "{}")),
                                                   ("content", " tail")])

    def test_a_close_tag_inside_a_value_is_text(self):
        for closer, value in (("</atem:parameter>", "a </atem:parameter> b"),
                              ("</arguments>", 'a </arguments> b'),
                              ("</tool_call>", 'a </tool_call> b')):
            body = ('<atem:function_calls><atem:invoke name="f">'
                    f'<atem:parameter name="x">{value}</atem:parameter></atem:invoke></atem:function_calls>')
            self.every_split(" to=f" + MSG + body + "<|eot|>",
                             [("content", whole("f", '{"x": ' + json.dumps(value) + "}"))])
            block = f'<tool_call><function=f><arguments>{{"x": {json.dumps(value)}}}</arguments></function></tool_call>'
            self.every_split(" to=user" + MSG + block + "<|eot|>",
                             [("content", whole("f", '{"x": ' + json.dumps(value) + "}"))])

    def test_the_answer_wrapper_in_the_tool_channel_is_read(self):
        block = '<tool_call><function=f><arguments>{}</arguments></function></tool_call>'
        self.every_split(" to=f" + MSG + block + "<|eot|>", [("content", whole("f", "{}"))])

    def test_a_stray_wrapper_close_after_a_bare_invoke_is_no_text(self):
        invoke = '<atem:invoke name="f"><atem:parameter name="x">1</atem:parameter></atem:invoke>'
        self.every_split(" to=f" + MSG + invoke + "</atem:function_calls>" + "after<|eot|>",
                         [("content", whole("f", '{"x": "1"}')), ("content", "after")])

    def test_both_parameter_spellings_of_one_call_are_read(self):
        body = ('<atem:invoke name="f"><atem:parameter name="x">1</atem:parameter>'
                "<parameter=y>2</parameter></atem:invoke>")
        self.assertEqual(D.calls_in(body), [whole("f", '{"x": "1", "y": "2"}')])

    def test_unterminated_call_at_the_end_holds_no_end_token_and_finishes(self):
        d = D.MuseDialect()
        self.assertEqual(d.feed_channels(" to=user" + MSG + "x<tool_call>junk<|eot|>"), [("content", "x")])
        self.assertEqual(d.feed_channels("", final=True), [("content", "<tool_call>junk")])
        self.assertEqual(d.state, "end")
        self.assertEqual(d.feed_channels("more"), [])

    def test_the_lead_state_reads_a_headerless_bare_call(self):
        call = '<function=f><arguments>{"x": 1}</arguments></function>'
        self.every_split(call + "<|eot|>", [("content", whole("f", '{"x": 1}'))])


class UnclosedTagBoundaryTest(unittest.TestCase):
    def test_quoted_tool_call_in_reasoning_does_not_swallow_following_call(self):
        real_call = ('<atem:function_calls>\n'
                     '<atem:invoke name="write_note">\n'
                     '<atem:parameter name="title">tagtest</atem:parameter>\n'
                     '<atem:parameter name="body">keep <tool_call> intact</atem:parameter>\n'
                     '</atem:invoke>\n</atem:function_calls>')
        text = (" to=self" + MSG
                + "We need body literally set to 'keep <tool_call> intact'.\n"
                + "Example:\n" + real_call + "<|eom|>"
                + " to=commentary" + MSG + "Calling write_note.<|eom|>"
                + " to=write_note" + MSG + real_call + "<|eot|>")
        tools = [{"name": "write_note", "parameters": {"type": "object", "properties": {
            "title": {"type": "string"}, "body": {"type": "string"}}}}]
        for size in (1, 2, 3, 5, 7, 17, len(text)):
            p = MuseOutputParser(tools=tools)
            ev = []
            for i in range(0, len(text), size):
                ev += p.feed(text[i:i + size])
            ev += p.finish()
            calls = [e.call for e in ev if e.kind == "tool_call"]
            self.assertEqual([c.name for c in calls], ["write_note"], size)
            self.assertEqual(calls[0].arguments, {"title": "tagtest", "body": "keep <tool_call> intact"}, size)
            content = "".join(e.text for e in ev if e.kind == "content")
            self.assertNotIn("<|eom|>", content, size)
            self.assertNotIn("to=write_note", content, size)

    def test_unclosed_tool_call_in_content_stops_at_channel_boundary(self):
        real_call = ('<atem:function_calls><atem:invoke name="write_note">'
                     '<atem:parameter name="title">t</atem:parameter>'
                     '<atem:parameter name="body">ok</atem:parameter>'
                     '</atem:invoke></atem:function_calls>')
        text = (" to=commentary" + MSG + "Literal <tool_call> tag here." + "<|eom|>"
                + " to=write_note" + MSG + real_call + "<|eot|>")
        for size in (1, 5, len(text)):
            got = chunks(text, size)
            # merge() splits before any content chunk starting with <tool_call>
            self.assertEqual(got, [("content", "Literal "),
                                   ("content", "<tool_call> tag here."),
                                   ("content", whole("write_note", '{"title": "t", "body": "ok"}'))], size)
        tools = [{"name": "write_note", "parameters": {"type": "object", "properties": {
            "title": {"type": "string"}, "body": {"type": "string"}}}}]
        for size in (1, 5, len(text)):
            p = MuseOutputParser(tools=tools)
            ev = []
            for i in range(0, len(text), size):
                ev += p.feed(text[i:i + size])
            ev += p.finish()
            content = "".join(e.text for e in ev if e.kind == "content")
            self.assertEqual(content, "Literal <tool_call> tag here.", size)
            calls = [e.call for e in ev if e.kind == "tool_call"]
            self.assertEqual([(c.name, c.arguments) for c in calls],
                             [("write_note", {"title": "t", "body": "ok"})], size)

    def test_closed_non_call_tool_tag_stays_in_reasoning(self):
        text = " to=self" + MSG + "saw <tool_call>not a call</tool_call> in docs<|eom|> to=user" + MSG + "Done.<|eot|>"
        self.assertEqual(chunks(text),
                         [("reasoning", "saw <tool_call>not a call</tool_call> in docs"),
                          ("content", "Done.")])

    def test_call_in_reasoning_emits_no_tool_event(self):
        tools = [{"name": "emit", "parameters": {"type": "object", "properties": {
            "flag": {"type": "string"}, "raw": {"type": "string"}}}}]
        text = (" to=self" + MSG + "thinking\n```xml\n"
                '<atem:function_calls><atem:invoke name="emit">'
                '<atem:parameter name="flag">true</atem:parameter>'
                '<atem:parameter name="raw">{"k": 1}</atem:parameter>'
                '</atem:invoke></atem:function_calls>\n```<|eom|>'
                " to=user" + MSG + "Answer.<|eot|>")
        for size in (1, 7, len(text)):
            p = MuseOutputParser(tools=tools)
            ev = []
            for i in range(0, len(text), size):
                ev += p.feed(text[i:i + size])
            ev += p.finish()
            self.assertEqual([e.call for e in ev if e.kind == "tool_call"], [], size)
            self.assertEqual("".join(e.text for e in ev if e.kind == "content"), "Answer.", size)

    def test_streaming_chunk_boundaries_literal_header_and_bare_invoke(self):
        lit = "Literal to=self" + MSG + "example"
        for size in (1, 3, 7, len(lit)):
            self.assertEqual(chunks(lit, size), [("content", lit)], size)
        bare = " to=user" + MSG + '<atem:invoke name="test"></atem:invoke><|eot|>'
        want = [("content", whole("test", "{}"))]
        for size in (1, 2, 5, len(bare)):
            self.assertEqual(chunks(bare, size), want, size)

    def test_literal_closing_tags_and_fenced_answer_example(self):
        tools = [{"name": "echo", "parameters": {"type": "object", "properties": {"text": {"type": "string"}}}}]
        for payload in ("literal </atem:parameter> end", "a </atem:function_calls> b"):
            with self.subTest(payload=payload):
                body = (D.CALLS_OPEN + '<atem:invoke name="echo">'
                        '<atem:parameter name="text">' + payload + '</atem:parameter>'
                        '</atem:invoke>' + D.CALLS_CLOSE)
                text = " to=echo" + MSG + body + "<|eot|>"
                for size in (1, 5, len(text)):
                    p = MuseOutputParser(tools=tools)
                    ev = []
                    for i in range(0, len(text), size):
                        ev += p.feed(text[i:i + size])
                    ev += p.finish()
                    calls = [e.call for e in ev if e.kind == "tool_call"]
                    self.assertEqual([(c.name, c.arguments) for c in calls], [("echo", {"text": payload})], size)
        # Fenced ATEM example inside to=user stays verbatim text instead of Qwen XML.
        fenced = (" to=user" + MSG + "Example:\n```xml\n"
                  '<atem:function_calls><atem:invoke name="echo"></atem:invoke></atem:function_calls>\n'
                  "```<|eot|>")
        for size in (1, 7, len(fenced)):
            p = MuseOutputParser(tools=tools)
            ev = []
            for i in range(0, len(fenced), size):
                ev += p.feed(fenced[i:i + size])
            ev += p.finish()
            self.assertEqual([e.call for e in ev if e.kind == "tool_call"], [], size)
            content = "".join(e.text for e in ev if e.kind == "content")
            self.assertIn("<atem:function_calls>", content, size)
            self.assertNotIn("<tool_call>", content, size)

    def test_forced_call_closes_active_content_channel(self):
        tools = [{"name": "test", "parameters": {"type": "object", "properties": {}}}]
        p = MuseOutputParser(tools=tools)
        ev = p.feed(" to=user" + MSG + "Let me check.")
        self.assertTrue(p.force_open)
        self.assertTrue(p.channel_open)
        closing = p.wrap_up_for_force if p.channel_open else ""
        ev += p.feed(closing + D.force_text("<tool_call>\n<function=test>\n"))
        ev += p.feed("</atem:invoke></atem:function_calls><|eot|>")
        ev += p.finish()
        content = "".join(e.text for e in ev if e.kind == "content")
        self.assertEqual(content, "Let me check.")
        self.assertNotIn("to=test", content)
        self.assertEqual([e.call.name for e in ev if e.kind == "tool_call"], ["test"])

    def test_forced_call_service_run_closes_to_user_channel(self):
        from serve import server
        class _Tok:
            eos_token_id = 200001
            def encode(self, text, parse_special=False):
                return [ord(c) for c in text]
            def decode(self, ids, skip_special_tokens=False):
                return "".join(chr(i) for i in ids)
        class _Engine:
            muse_engine = True
            batch = 0
            max_context = 4096
            info = {}
            def __init__(self):
                self.calls = 0
                self.last = {}
            def alive(self):
                return True
            def generate(self, ids, max_new, sampling, cancel, embeddings=None, prefill_only=False):
                self.calls += 1
                if self.calls == 1:
                    text = " to=user" + MSG + "Checking."
                else:
                    text = "</atem:invoke></atem:function_calls><|eot|>"
                self.last = {"finish": "stop", "generated": len(text), "prompt_tokens": len(ids), "prompt_read": len(ids)}
                for ch in text:
                    yield ord(ch)
        tok = _Tok()
        eng = _Engine()
        tpl = type("T", (), {"source": "{{ prompt }} to={{ role }}" + MSG + "<atem:function_calls>"})()
        svc = server.Service(eng, tok, tpl, model_name="muse-glimmer")
        svc.muse = True
        svc.stop_ids = set()
        svc.parser_cls = MuseOutputParser
        svc._force_text = D.force_text
        tools = [{"name": "test", "parameters": {"type": "object", "properties": {}}}]
        import threading
        evs = [ev for kind, ev in svc.run([1, 2], True, tools, 256, {}, threading.Event(), force=D.force_text("<tool_call>\n<function=test>\n")) if kind == "event"]
        content = "".join(e.text for e in evs if e.kind == "content")
        self.assertNotIn("to=test", content)
        self.assertEqual([e.call.name for e in evs if e.kind == "tool_call"], ["test"])

    def test_tool_channel_eom_stops_before_later_reasoning_invoke(self):
        tools = [{"name": "echo", "parameters": {"type": "object", "properties": {}}}]
        text = (
            " to=echo" + MSG + "<atem:invoke name=echo></atem:invoke><|eom|>"
            " to=self" + MSG + "secret <atem:invoke name=echo></atem:invoke><|eot|>"
        )
        for size in (1, 5, len(text)):
            p = MuseOutputParser(tools=tools)
            ev = []
            for i in range(0, len(text), size):
                ev += p.feed(text[i:i + size])
            ev += p.finish()
            calls = [e.call.name for e in ev if e.kind == "tool_call"]
            self.assertEqual(calls, ["echo"], size)
            reasoning = "".join(e.text for e in ev if e.kind == "reasoning")
            self.assertIn("secret", reasoning, size)
            content = "".join(e.text for e in ev if e.kind == "content")
            self.assertNotIn("secret", content, size)

    def test_rejected_xml_blocks_bypass_frontend_recovery(self):
        tools = [{"name": "echo", "parameters": {"type": "object", "properties": {}}}]
        cases = [
            " to=user" + MSG + "<tool_call><function=echo></tool_call>",
            " to=user" + MSG + '<tool_call><function=echo><arguments>{"a":1}</arguments></tool_call>',
        ]
        for text in cases:
            for size in (1, 7, len(text)):
                with self.subTest(text=text, size=size):
                    p = MuseOutputParser(tools=tools)
                    ev = []
                    for i in range(0, len(text), size):
                        ev += p.feed(text[i:i + size])
                    ev += p.finish()
                    self.assertEqual([e.call for e in ev if e.kind == "tool_call"], [])

    def test_quoted_and_blockquote_examples_emit_no_tool_calls(self):
        tools = [{"name": "echo", "parameters": {"type": "object", "properties": {}}}]
        cases = [
            " to=user" + MSG + "Example: '<atem:invoke name=echo></atem:invoke>'<|eot|>",
            " to=user" + MSG + 'Example: "<atem:invoke name=echo></atem:invoke>"<|eot|>',
            " to=user" + MSG + "Inline `<atem:invoke name=echo></atem:invoke>`<|eot|>",
            " to=user" + MSG + "> <atem:invoke name=echo></atem:invoke><|eot|>",
        ]
        for text in cases:
            for size in (1, 4, len(text)):
                with self.subTest(text=text, size=size):
                    p = MuseOutputParser(tools=tools)
                    ev = []
                    for i in range(0, len(text), size):
                        ev += p.feed(text[i:i + size])
                    ev += p.finish()
                    self.assertEqual([e.call for e in ev if e.kind == "tool_call"], [])
                    content = "".join(e.text for e in ev if e.kind == "content")
                    self.assertIn("<atem:invoke name=echo></atem:invoke>", content)

    def test_bare_call_with_literal_closing_tag_and_literal_tool_call_close(self):
        tools = [{"name": "echo", "parameters": {"type": "object", "properties": {"text": {"type": "string"}}}}]
        cases = [
            (' to=user' + MSG + '<function=echo><arguments>{"text":"a </function> b"}</arguments></function><|eot|>',
             "a </function> b"),
            (' to=user' + MSG + '<atem:invoke name="echo"><atem:parameter name="text">a </atem:invoke> b</atem:parameter></atem:invoke><|eot|>',
             "a </atem:invoke> b"),
            (' to=user' + MSG + '<tool_call><function=echo><arguments>{"text":"a </tool_call> b"}</arguments></function></tool_call><|eot|>',
             "a </tool_call> b"),
            (' to=echo' + MSG + '<atem:function_calls><atem:invoke name="echo"><atem:parameter name="text">a </tool_call> b</atem:parameter></atem:invoke></atem:function_calls><|eot|>',
             "a </tool_call> b"),
        ]
        for text, expected in cases:
            for size in (1, 5, len(text)):
                with self.subTest(expected=expected, size=size):
                    p = MuseOutputParser(tools=tools)
                    ev = []
                    for i in range(0, len(text), size):
                        ev += p.feed(text[i:i + size])
                    ev += p.finish()
                    calls = [e.call for e in ev if e.kind == "tool_call"]
                    self.assertEqual([(c.name, c.arguments) for c in calls], [("echo", {"text": expected})])

    def test_fence_immediately_before_eom_does_not_suppress_next_call(self):
        tools = [{"name": "echo", "parameters": {"type": "object", "properties": {}}}]
        text = (
            " to=user" + MSG + "```\nexample\n```<|eom|>"
            " to=echo" + MSG + "<atem:function_calls><atem:invoke name=echo></atem:invoke></atem:function_calls><|eot|>"
        )
        for size in (1, 6, len(text)):
            p = MuseOutputParser(tools=tools)
            ev = []
            for i in range(0, len(text), size):
                ev += p.feed(text[i:i + size])
            ev += p.finish()
            self.assertEqual([e.call.name for e in ev if e.kind == "tool_call"], ["echo"], size)

    def test_hybrid_wrapper_close_streams_cleanly_across_splits(self):
        text = (
            " to=echo" + MSG + "<function name=echo></atem:invoke>\n"
            "</atem:function_calls><|eot|>"
        )
        want = [("content", whole("echo", "{}"))]
        for size in (1, 2, 5, len(text)):
            self.assertEqual(chunks(text, size), want, size)

    def test_short_wrap_up_keeps_forced_tool_choice(self):
        import threading
        from serve import server
        class _Tok:
            eos_token_id = 200001
            def encode(self, text, parse_special=False):
                return [ord(c) for c in text]
            def decode(self, ids, skip_special_tokens=False):
                return "".join(chr(i) for i in ids)
        class _Engine:
            muse_engine = True
            batch = 0
            max_context = 4096
            info = {}
            def __init__(self):
                self.calls = 0
                self.seen_prompts = []
                self.last = {}
            def alive(self):
                return True
            def generate(self, ids, max_new, sampling, cancel, embeddings=None, prefill_only=False):
                self.calls += 1
                self.seen_prompts.append("".join(chr(i) for i in ids))
                text = " to=self" + MSG + "think" if self.calls == 1 else "</atem:invoke></atem:function_calls><|eot|>"
                self.last = {"finish": "stop", "generated": len(text), "prompt_tokens": len(ids), "prompt_read": len(ids)}
                for ch in text:
                    yield ord(ch)
        tok = _Tok()
        eng = _Engine()
        tpl = type("T", (), {"source": "{{ prompt }} to={{ role }}" + MSG + "<atem:function_calls>"})()
        svc = server.Service(eng, tok, tpl, model_name="muse-glimmer")
        svc.muse = True
        svc.stop_ids = set()
        svc.parser_cls = MuseOutputParser
        svc._force_text = D.force_text
        tools = [{"name": "test", "parameters": {"type": "object", "properties": {}}}]
        evs = [ev for kind, ev in svc.run([1, 2], True, tools, 150, {"thinking_budget": 1}, threading.Event(), force=D.force_text("<tool_call>\n<function=test>\n")) if kind == "event"]
        self.assertEqual([e.call.name for e in evs if e.kind == "tool_call"], ["test"])
        self.assertIn("to=test", eng.seen_prompts[1])

    def test_nullable_string_parameters_stay_strings_and_null_becomes_none(self):
        """#10887: type: [string, null] and anyOf/oneOf nullable strings must not parse JSON/booleans, while literal null -> None."""
        def call(schema, value, chunk_size=None):
            p = MuseOutputParser(declared_only=True, tools=[{"name": "f", "parameters": {
                "type": "object", "required": ["x"], "properties": {"x": schema}}}])
            text = (
                ' to=f' + MSG + '<atem:function_calls>\n<atem:invoke name="f">\n'
                f'<atem:parameter name="x">{value}</atem:parameter>\n</atem:invoke>\n</atem:function_calls><|eom|>'
            )
            ev = []
            if chunk_size is None:
                ev += p.feed(text)
            else:
                for i in range(0, len(text), chunk_size):
                    ev += p.feed(text[i:i + chunk_size])
            ev += p.finish("stop")
            return [e.call.arguments for e in ev if e.kind == "tool_call"]

        # Plain string stays string even for literal "null"
        self.assertEqual(call({"type": "string"}, "null"), [{"x": "null"}])
        self.assertEqual(call({"type": "string"}, '{"name": "app"}'), [{"x": '{"name": "app"}'}])

        # List union ["string", "null"], anyOf, oneOf, nested anyOf
        nullable_schemas = [
            {"type": ["string", "null"]},
            {"anyOf": [{"type": "string"}, {"type": "null"}]},
            {"oneOf": [{"type": "string"}, {"type": "null"}]},
            {"anyOf": [{"anyOf": [{"type": "string"}]}, {"type": "null"}]},
        ]
        for schema in nullable_schemas:
            with self.subTest(schema=schema):
                self.assertEqual(call(schema, '{"name": "app"}'), [{"x": '{"name": "app"}'}])
                self.assertEqual(call(schema, "true"), [{"x": "true"}])
                self.assertEqual(call(schema, "false"), [{"x": "false"}])
                self.assertEqual(call(schema, "123"), [{"x": "123"}])
                self.assertEqual(call(schema, "null"), [{"x": None}])
                # Streaming chunk boundaries produce identical result
                self.assertEqual(call(schema, '{"name": "app"}', chunk_size=3), [{"x": '{"name": "app"}'}])
                self.assertEqual(call(schema, "null", chunk_size=2), [{"x": None}])

        # Mixed multi-type union keeps fallback _typed() behavior even when a case-variant sibling is string
        p_mix = MuseOutputParser(declared_only=True, tools=[{"name": "f", "parameters": {
            "type": "object", "properties": {"X": {"type": "string"}, "x": {"type": ["string", "object", "null"]}}}}])
        ev_mix = p_mix.feed(' to=f' + MSG + '<atem:function_calls><atem:invoke name="f">'
                            '<atem:parameter name="x">{"k": 1}</atem:parameter></atem:invoke></atem:function_calls><|eom|>')
        ev_mix += p_mix.finish("stop")
        self.assertEqual([e.call.arguments for e in ev_mix if e.kind == "tool_call"], [{"x": {"k": 1}}])
        self.assertEqual(call({"type": ["string", "object", "null"]}, '{"a": 1}'), [{"x": {"a": 1}}])
        # Unresolved $ref branch in anyOf must NOT collapse to plain string
        self.assertEqual(call({"anyOf": [{"type": "string"}, {"$ref": "#/$defs/Obj"}]}, '{"a": 1}'), [{"x": {"a": 1}}])
        # Nullable non-string unions still coerce properly
        self.assertEqual(call({"anyOf": [{"type": "boolean"}, {"type": "null"}]}, "true"), [{"x": True}])
        self.assertEqual(call({"anyOf": [{"type": "boolean"}, {"type": "null"}]}, "null"), [{"x": None}])
        self.assertEqual(call({"type": ["integer", "null"]}, "42"), [{"x": 42}])
        self.assertEqual(call({"type": ["integer", "null"]}, "null"), [{"x": None}])

    def test_literal_chunks_do_not_overtake_pending_newlines_or_angles(self):
        # #10978: pending content held in OutputParser.buf (newlines, '<', partial tags)
        # must flush before literal blockquote / code-fence / inline-code chunks.
        samples = [
            "x = 2\n>>>>>>> REPLACE\nend",
            "break;\n\n>>>>>>> REPLACE\n",
            "a\n>>> b",
            "Title\n```python\nx = 1\n```\nend",
            "List<`T`> is generic",
            "if (a <`b`)",
            "Vec<'<'>",
            "end</tool_`code`>done",
        ]
        for text in samples:
            full = " to=user" + MSG + text + "<|eot|>"
            for size in (1, 2, 3, 7, len(full)):
                p = MuseOutputParser()
                ev = []
                for i in range(0, len(full), size):
                    ev += p.feed(full[i:i + size])
                ev += p.finish()
                got = "".join(e.text for e in ev if e.kind == "content")
                self.assertEqual(got, text, f"size={size} sample={text!r}")

    def test_number_parameters_preserve_integers_and_reject_non_finite_floats(self):
        """#11144: declared `number` preserves exact integers (no float precision loss) and keeps NaN/Infinity/1e999 as text."""
        cases = (
            ("1234567890123456789", 1234567890123456789),
            ("5", 5),
            ("-42", -42),
            ("3.5", 3.5),
            ("nan", "nan"),
            ("NaN", "NaN"),
            ("Infinity", "Infinity"),
            ("-Infinity", "-Infinity"),
            ("inf", "inf"),
            ("1e999", "1e999"),
            ("", ""),
            ("null", "null"),
        )
        for raw, expected in cases:
            with self.subTest(raw=raw):
                got = D._coerced(raw, "number")
                self.assertEqual(got, expected)
                self.assertIs(type(got), type(expected))
                json.dumps({"id": got}, allow_nan=False)

        # End-to-end streamed & non-streamed tool_call event through MuseOutputParser (including frontend re-coercion)
        schema = {"name": "lookup", "parameters": {"type": "object", "properties": {"id": {"type": "number"}}}}
        for raw, expected in (("1234567890123456789", 1234567890123456789), ("5", 5), ("NaN", "NaN"),
                              ("Infinity", "Infinity"), ("1e999", "1e999"), ("nan", "nan")):
            text = (
                ' to=lookup' + MSG + '<atem:function_calls>\n<atem:invoke name="lookup">\n'
                f'<atem:parameter name="id">{raw}</atem:parameter>\n</atem:invoke>\n</atem:function_calls><|eom|>'
            )
            for stream_tools in (False, True):
                for step in (1, 7, len(text)):
                    with self.subTest(raw=raw, stream=stream_tools, step=step):
                        p = MuseOutputParser(declared_only=True, tools=[schema], stream_tools=stream_tools)
                        ev = []
                        for i in range(0, len(text), step):
                            ev += p.feed(text[i:i + step])
                        ev += p.finish("stop")
                        calls = [e.call.arguments for e in ev if e.kind == "tool_call"]
                        self.assertEqual(calls, [{"id": expected}])
                        self.assertIs(type(calls[0]["id"]), type(expected))
                        json.dumps(calls[0], allow_nan=False)

    def test_prose_xml_function_element_is_not_rewritten_as_tool_call_11237(self):
        """#11237: normal XML <function name="...">prose</function> with no parameters stays untouched text."""
        cases = (
            (None, 'The XML is <function name="add">adds two numbers</function> in the docs.'),
            ([{"name": "get_weather", "parameters": {"type": "object", "properties": {}}}],
             'In the XML, <function name="get_weather">returns the forecast</function> is the entry.'),
        )
        for tools, body in cases:
            raw = " to=user" + MSG + body + "<|eot|>"
            for step in (1, 7, len(raw)):
                with self.subTest(tools=bool(tools), step=step):
                    p = MuseOutputParser(declared_only=True, tools=tools)
                    ev = []
                    for i in range(0, len(raw), step):
                        ev += p.feed(raw[i:i + step])
                    ev += p.finish("stop")
                    self.assertEqual("".join(e.text for e in ev if e.kind == "content"), body)
                    self.assertEqual([e.call for e in ev if e.kind == "tool_call"], [])

        # Zero-argument empty calls remain valid tool calls.
        zero_arg_tool = [{"name": "get_time", "parameters": {"type": "object", "properties": {}}}]
        p = MuseOutputParser(declared_only=True, tools=zero_arg_tool)
        ev = p.feed(' to=get_time' + MSG + '<function name="get_time"></function><|eot|>') + p.finish("stop")
        self.assertEqual([(e.call.name, e.call.arguments) for e in ev if e.kind == "tool_call"], [("get_time", {})])

    def test_wrap_up_reopens_assistant_header(self):
        """#11555: normal budget wrap must include <|start|>assistant to match the template on turn N+1."""
        self.assertEqual(D.WRAP_UP, "<|eom|><|start|>assistant to=user<|message|>")
        self.assertEqual(D.WRAP_UP_SHORT, "<|eom|> to=user<|message|>")


def _tool(name: str, props: dict, required: tuple = ()) -> dict:
    p = {"type": "object", "properties": {k: (v if isinstance(v, dict) else {"type": v}) for k, v in props.items()}}
    return {"name": name, "parameters": {**p, **({"required": list(required)} if required else {})}}


class _FakeService:
    engine = None
    def __init__(self, events, finish="stop"):
        self._events, self.done_meta = events, {"finish": finish, "completion_tokens": 5, "prompt_tokens": 3}
    def model_for(self, req): return "muse"
    def run(self, *args, **kwargs):
        yield from (("event", ev) for ev in self._events)
        yield ("done", self.done_meta)


class StreamToolArgsTest(unittest.TestCase):
    WRITE_TOOL = _tool("write", {"path": "string", "content": "string", "overwrite": "boolean",
                                 "line": "integer", "note": ["string", "null"]}, ("path", "content"))
    F_TOOL = _tool("f", {"n": "integer", "flag": "boolean", "x": "string",
                         "title": "string", "path": "string", "opt": ["string", "null"]}, ("n",))

    def _run(self, text, tools, step, *, finish_reason="stop", display_filter=None):
        p = MuseOutputParser(tools=tools, declared_only=True, stream_tools=True)
        p.display_filter = display_filter
        events, early = [], []
        for i in range(0, len(text), step):
            evs = p.feed(text[i:i + step])
            events.extend(evs)
            if i + step < len(text) - 30:
                early.extend(evs)
        return events + p.finish(finish_reason), early, p

    def _endpoints(self, evs, tools, finish="stop"):
        from serve.server import anthropic_events, openai_chunks
        svc = _FakeService(evs, finish=finish)
        oai = [c for c in openai_chunks(svc, {}, [1, 2, 3], False, tools, 64, None) if c is not None]
        anth = [it for it in anthropic_events(svc, {}, [1, 2, 3], False, tools, 64, None) if it is not None]
        return svc, oai, anth

    def test_streamed_atem_emits_live_tool_args_across_endpoints(self):
        from serve.responses import Assembler
        from serve.server_parts.openai_api import openai_collect
        html = ("<!DOCTYPE html>\n" + "".join(f'<p>bird {i}: "q" \\ </atem:invoke> </tool_call> \U0001f426</p>\n' for i in range(8))
                + "<p>end </atem:parameter> ok</p>")
        invoke = (f'<atem:invoke name="write"><atem:parameter name="path">birds.html</atem:parameter>{"p" * 80}'
                  f'<atem:parameter name="content">{html}</atem:parameter><atem:parameter name="overwrite">true</atem:parameter>'
                  '<atem:parameter name="line">42</atem:parameter><atem:parameter name="note">null</atem:parameter></atem:invoke>')
        want = {"path": "birds.html", "content": html, "overwrite": True, "line": 42, "note": None}
        wrapped = f" to=write{MSG}<atem:function_calls>\n{invoke}\n</atem:function_calls><|eot|>"
        for label, stream in (("wrapped", wrapped), ("bare", f" to=write{MSG}{invoke}<|eot|>")):
            for step in (1, 7, 19, len(stream)):
                with self.subTest(label=label, step=step):
                    evs, early, _ = self._run(stream, [self.WRITE_TOOL], step)
                    if step < len(stream):
                        self.assertTrue(any(e.kind == "tool_start" for e in early))
                        self.assertGreater(sum(1 for e in early if e.kind == "tool_args"), 5)
                    starts, calls = [e for e in evs if e.kind == "tool_start"], [e.call for e in evs if e.kind == "tool_call"]
                    self.assertEqual((len(starts), len(calls), calls[0].id, calls[0].name, calls[0].arguments),
                                     (1, 1, starts[0].call.id, "write", want))
                    pairs = json.loads("".join(e.text for e in evs if e.kind == "tool_args"), object_pairs_hook=list)
                    self.assertEqual((len(pairs), dict(pairs)), (len(want), want))
        evs, _, _ = self._run(wrapped, [self.WRITE_TOOL], 17)
        svc, oai, anth = self._endpoints(evs, [self.WRITE_TOOL])
        oai_deltas = [tc["function"]["arguments"] for c in oai for tc in c["choices"][0]["delta"].get("tool_calls", ()) if tc.get("function", {}).get("arguments")]
        anth_json = "".join(e["delta"]["partial_json"] for n, e in anth if n == "content_block_delta" and e["delta"]["type"] == "input_json_delta")
        asm = Assembler({}, "muse", 3, {}, False)
        resp_deltas = [e["delta"] for e in asm.start() + [r for ev in evs for r in asm.feed(ev)] + asm.finish(svc.done_meta)
                       if e["type"] == "response.function_call_arguments.delta"]
        self.assertGreater(min(len(oai_deltas), len(resp_deltas)), 5)
        self.assertEqual((json.loads("".join(oai_deltas)), oai[-1]["choices"][0]["finish_reason"],
                          json.loads(openai_collect(iter(oai))["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"]),
                          json.loads(anth_json), anth[-2][1]["delta"]["stop_reason"], json.loads("".join(resp_deltas))),
                         (want, "tool_calls", want, want, "tool_use", want))
        _, early_u, _ = self._run(f"<function=u><parameter=x>{'a' * 160}</parameter></function>", [_tool("u", {"x": {}})], 10)
        self.assertGreater(sum(1 for e in early_u if e.kind == "tool_args"), 5)

    def test_cut_calls_recovery_and_divergent_overrides(self):
        from serve.server_parts.anthropic_api import anthropic_collect
        from serve.server_parts.openai_api import openai_collect
        cut_atem = f' to=write{MSG}<atem:function_calls><atem:invoke name="write"><atem:parameter name="path">a.html</atem:parameter><atem:parameter name="content"><html>cut'
        omitted = "<function=f><parameter=x>bad</parameter><arguments>{}</arguments></function>"
        no_close = "<tool_call>\n<function=f>\n<parameter=x>\ncomplete\n</parameter>\n</function>"
        for raw, tools, fin, steps in (
            (cut_atem, [self.WRITE_TOOL], "length", (1, 5, len(cut_atem))),
            ("<atem:function_calls><function=f><parameter=x>a</parameter></function><function=f><|eom|>", [self.F_TOOL], "stop", (1, 5, 90)),
            (omitted, [self.F_TOOL], "stop", (1, 5)),
            (no_close, [self.F_TOOL], "length", (1, 5, len(no_close))),
        ):
            for step in steps:
                with self.subTest(raw=raw[:36], step=step):
                    evs, _, _ = self._run(raw, tools, step, finish_reason=fin)
                    self.assertEqual([e for e in evs if e.kind == "tool_call"], [])
                    if step < len(raw) and raw != no_close:
                        self.assertTrue(any(e.kind == "tool_start" for e in evs))
        for raw, tools, fin in ((cut_atem, [self.WRITE_TOOL], "length"), (omitted, [self.F_TOOL], "stop")):
            _, oai, anth = self._endpoints(self._run(raw, tools, 5, finish_reason=fin)[0], tools, finish=fin)
            self.assertFalse([b for b in anthropic_collect(iter(anth))["content"] if b.get("type") == "tool_use"])
            self.assertNotIn("tool_calls", openai_collect(iter(oai))["choices"][0]["message"])
        for raw, want in ((no_close, {"x": "complete"}), ("<tool_call>\n<function=f>\n<parameter=x>\nline1\n<parameter=title>\nhi\n</tool_call>", {"x": "line1", "title": "hi"})):
            for step in (1, len(raw)):
                self.assertEqual([e.call.arguments for e in self._run(raw, [self.F_TOOL], step)[0] if e.kind == "tool_call"], [want])
        self.assertEqual([e for e in self._run("Example: <tool_call> followed by <function=f></function>", [self.F_TOOL], 1)[0] if e.kind == "tool_call"], [])
        two_om = f'<atem:function_calls>{omitted}<atem:invoke name="g"><atem:parameter name="y">ok</atem:parameter></atem:invoke></atem:function_calls>'
        self.assertEqual([(e.call.name, e.call.arguments) for e in self._run(two_om, [self.F_TOOL, _tool("g", {"y": "string"})], 5)[0] if e.kind == "tool_call"], [("g", {"y": "ok"})])

    def test_coercion_overrides_duplicates_and_aliases(self):
        exec_tool, g_tool = _tool("exec_command", {"cmd": "string", "timeout": "integer"}), _tool("g", {"n": "integer", "y": "string"})
        run_cmds = _tool("run_commands", {"commands": {"type": "array", "items": {"type": "string"}}}, ("commands",))
        for raw, tools, want, expect_missing in (
            ("\n<function=f><parameter=x>a</parameter><parameter=n>null</parameter></function>", [self.F_TOOL], {"x": "a"}, ["n"]),
            ("<function=f><parameter=x>one</parameter>,<parameter=x>two</parameter><parameter=opt>null    text</parameter><parameter=flag>True</parameter><parameter=n>4</parameter></function>",
             [self.F_TOOL], {"x": "two", "opt": "null    text", "flag": True, "n": 4}, []),
            ('<atem:function_calls><atem:invoke name="f"><atem:parameter name="x">a</atem:parameter><arguments>{"x":"over","n":2}</arguments></atem:invoke></atem:function_calls>', [self.F_TOOL], {"x": "over", "n": 2}, []),
            ("<function=exec><parameter=cmd>true</parameter><parameter=timeout>30</parameter></function>", [exec_tool], {"cmd": "true", "timeout": 30}, []),
            ('<atem:invoke name="run_commands"><atem:parameter name="command">ls -la</atem:parameter></atem:invoke>', [run_cmds], {"commands": ["ls -la"]}, []),
            ("<function=run_commands=command><parameter=command>ls -la</parameter></function>", [run_cmds], {"commands": ["ls -la"]}, []),
            ("<function=u><parameter=x>123456</parameter></function>", [_tool("u", {"x": ["integer", "boolean"]})], {"x": 123456}, []),
        ):
            for step in (1, 5, len(raw)):
                with self.subTest(raw=raw[:40], step=step):
                    evs, _, p = self._run(raw, tools, step)
                    raw_j = "".join(e.text for e in evs if e.kind == "tool_args")
                    self.assertEqual(([e.call.arguments for e in evs if e.kind == "tool_call"],
                                      [m["missing"] for m in p.missing_required], json.loads(raw_j)),
                                     ([want], [expect_missing] if expect_missing else [], want))
                    if "123456" in raw:
                        self.assertEqual(len(json.loads(raw_j, object_pairs_hook=list)), 1)
                    if raw.startswith("\n"):
                        self.assertEqual("".join(e.text for e in evs if e.kind == "content"), "")
        parallel = "<atem:function_calls><function=f><parameter=x>a</parameter></function><function=g><parameter=n>2</parameter><parameter=y>data</parameter></function></atem:function_calls>"
        for step in (1, 5, len(parallel)):
            evs, _, _ = self._run(parallel, [self.F_TOOL, g_tool], step)
            calls = [e.call for e in evs if e.kind == "tool_call"]
            self.assertEqual(([(c.name, c.arguments) for c in calls],
                              json.loads("".join(e.text for e in evs if e.kind == "tool_args" and e.call.id == calls[0].id))),
                             ([("f", {"x": "a"}), ("g", {"n": 2, "y": "data"})], {"x": "a"}))

    def test_markdown_fences_display_filter_and_parser_guards(self):
        from serve.server_parts.anthropic_api import anthropic_collect
        from serve.server_parts.opencc_filter import ToolArgDisplayFilter
        class _OpenCC:
            def convert(self, text): return text.replace("\u6c49", "\u6f22")
            def close(self): return None
        indented = f" to=user{MSG}Intro:\n\n    <function=f></function>\n    <function=g><parameter=x>demo</parameter></function>"
        fenced = f" to=user{MSG}~~~xml\n<tool_call><function=f><parameter=x>b</parameter>\n</function></tool_call>\n~~~<|eot|>"
        for md, tools in ((fenced, [self.F_TOOL]), (indented, [_tool("f", {}), _tool("g", {"x": "string"})])):
            want_md = md.split(MSG, 1)[-1].replace("<|eot|>", "")
            for step in (1, 5, len(md)):
                evs, _, _ = self._run(md, tools, step)
                self.assertEqual(([e for e in evs if e.kind.startswith("tool_")], "".join(e.text for e in evs if e.kind == "content")), ([], want_md))
        bad_open = '<atem:function_calls><function=f><atem:parameter name="x"<|eom|> to=self<|message|>SECRET'
        for step in (1, 5, len(bad_open)):
            evs, _, _ = self._run(bad_open, [self.F_TOOL], step)
            self.assertEqual(("".join(e.text for e in evs if e.kind == "reasoning"), [e for e in evs if e.kind.startswith("tool_")]), ("SECRET", []))
        filt = ToolArgDisplayFilter(_OpenCC())
        for cc_call, want_cc in (
            ("<function=f><parameter=title>\u6c49</parameter><parameter=path>\u6c49</parameter></function>", {"title": "\u6f22", "path": "\u6c49"}),
            ("<function=f><parameter=title>go to https://host/\u6c49</parameter></function>", {"title": "go to https://host/\u6c49"}),
        ):
            for step in (1, 7, len(cc_call)):
                evs, _, _ = self._run(cc_call, [self.F_TOOL], step, display_filter=filt)
                pairs = json.loads("".join(e.text for e in evs if e.kind == "tool_args"), object_pairs_hook=list)
                self.assertEqual(([e.call.arguments for e in evs if e.kind == "tool_call"], len(pairs), dict(pairs)), ([want_cc], len(want_cc), want_cc))
        _, _, anth_cut = self._endpoints(self._run("<function=f><parameter=title>abc", [self.F_TOOL], 1, finish_reason="length", display_filter=filt)[0], [self.F_TOOL], finish="length")
        self.assertFalse([b for b in anthropic_collect(iter(anth_cut))["content"] if b.get("type") == "tool_use"])
        p = MuseOutputParser(tools=[self.WRITE_TOOL], declared_only=True, stream_tools=True)
        p.feed(f' to=user{MSG}<atem:function_calls><atem:invoke name="write"><atem:parameter name="content">hi')
        self.assertFalse(p.force_open or p.clean)
        p.feed("</atem:parameter></atem:invoke></atem:function_calls>")
        self.assertTrue(p.force_open)


if __name__ == "__main__":
    unittest.main()
