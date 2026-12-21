"""Muse Glimmer's channel spelling (serve/muse_dialect.py), its parser (frontend.MuseOutputParser) and the tool-format detection.
No engine, no server: the dialect is pure text in, typed chunks out."""
from __future__ import annotations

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
        self.assertEqual(chunks("say  to=user" + MSG + " out loud<|eot|>"),
                         [("content", "say   out loud")])

    def test_a_call_written_in_the_reasoning_channel_is_surfaced(self):
        text = " to=self" + MSG + "thinking" + CALL_BODY + "<|eot|>"
        self.assertEqual(chunks(text), [("reasoning", "thinking"), ("content", CALL_XML)])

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

    def test_bare_invoke_ends_at_channel_boundary(self):
        # Required-field validation belongs to the host. A wrapped call still needs its closing tag.
        self.assertEqual(self.echo(self.opener), [{}])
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

    def test_call_in_reasoning_preserves_declared_string(self):
        tools = [{"name": "emit", "parameters": {"type": "object", "properties": {
            "flag": {"type": "string"}, "raw": {"type": "string"}}}}]
        text = (" to=self" + MSG + "thinking"
                '<atem:function_calls><atem:invoke name="emit">'
                '<atem:parameter name="flag">true</atem:parameter>'
                '<atem:parameter name="raw">{"k": 1}</atem:parameter>'
                '</atem:invoke></atem:function_calls><|eot|>')
        p = MuseOutputParser(tools=tools)
        ev = p.feed(text) + p.finish()
        calls = [e.call for e in ev if e.kind == "tool_call"]
        self.assertEqual([(c.name, c.arguments) for c in calls],
                         [("emit", {"flag": "true", "raw": '{"k": 1}'})])


if __name__ == "__main__":
    unittest.main()
