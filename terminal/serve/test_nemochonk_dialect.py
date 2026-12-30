"""NemoChonk-Nano-95B-A7B's text spelling (serve/nemochonk_dialect.py), its parser (frontend.NemochonkOutputParser), the template switch (reasoning effort), and the tool-format detection.
No engine, no server: the end-to-end tests are test_nemochonk_serve_e2e.py.  The traps listed in the dialect's docstring are the community dialect's bugs (PR #10138 review)."""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

TERMINAL = Path(__file__).resolve().parents[1]
if str(TERMINAL) not in sys.path:
    sys.path.insert(0, str(TERMINAL))
if str(TERMINAL / "tools") not in sys.path:
    sys.path.insert(0, str(TERMINAL / "tools"))

from serve import nemochonk_dialect as D, toolformat
from serve import frontend
from serve.frontend import ChatTemplate, NemochonkOutputParser, OutputParser, parser_for_template

TEMPLATE = TERMINAL / "tests" / "data" / "nemochonk" / "chat_template.jinja"
WEATHER = [{"type": "function", "function": {"name": "get_weather", "description": "weather",
                                              "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"}}}}}]
CALL = '[TOOL_CALLS]get_weather[ARGS]{"city": "Paris", "days": 3}'


def whole(name, args_json):
    return D.call_text(name, args_json)


def chunks(text, size=None, final=True):
    d = D.NemochonkDialect()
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


class DialectTest(unittest.TestCase):
    def test_reasoning_and_answer(self):
        self.assertEqual(chunks("[THINK]plan it[/THINK]The answer."), [("reasoning", "plan it"), ("content", "The answer.")])

    def test_single_call_keeps_the_arguments_as_the_model_wrote_them(self):
        self.assertEqual(chunks(CALL), [("content", whole("get_weather", '{"city": "Paris", "days": 3}'))])

    def test_parallel_calls_and_text_around(self):
        text = 'Let me look. [TOOL_CALLS]a[ARGS]{"x": 1}[TOOL_CALLS]b[ARGS]{"y": {"z": [1, 2]}} done'
        got = chunks(text)
        self.assertEqual([t for k, t in got if t.startswith("<tool_call>")], [whole("a", '{"x": 1}'), whole("b", '{"y": {"z": [1, 2]}}')])
        self.assertEqual("".join(t for k, t in got if not t.startswith("<tool_call>")), "Let me look.  done")

    def test_every_split_of_the_text_gives_the_same_result(self):
        text = f'[THINK]I will [TOOL_CALLS] call it[/THINK]Hello <think>x</think>\n{CALL}[TOOL_CALLS]b[ARGS]{{"s": "a [ARGS] [/THINK] }}"}}tail'
        want = chunks(text)
        self.assertEqual(sum(1 for k, t in want if t.startswith("<tool_call>")), 2)
        for size in range(1, 14):
            self.assertEqual(chunks(text, size), want, size)
        for cut in range(len(text) + 1):
            d = D.NemochonkDialect()
            got = merge(d.feed_channels(text[:cut]) + d.feed_channels(text[cut:]) + d.feed_channels("", final=True))
            self.assertEqual(got, want, cut)

    def test_reasoning_then_a_call(self):
        self.assertEqual(chunks("[THINK]need weather[/THINK]" + CALL), [("reasoning", "need weather"), ("content", whole("get_weather", '{"city": "Paris", "days": 3}'))])

    def test_a_tool_calls_tag_inside_the_thinking_stays_reasoning_and_never_swallows_the_end(self):
        got = chunks('[THINK]I could write [TOOL_CALLS]f[ARGS]{"a": 1} but no[/THINK]Final.')
        self.assertEqual(got, [("reasoning", 'I could write [TOOL_CALLS]f[ARGS]{"a": 1} but no'), ("content", "Final.")])

    def test_literal_think_tags_and_the_nonexistent_calls_tag_are_text(self):
        text = "Use <think>x</think> and [CALLS]foo[ARGS]{} as text."
        self.assertEqual(chunks(text), [("content", text)])
        got = chunks('[TOOL_CALLS]w[ARGS]{"note": "<think>keep</think>"}')
        self.assertEqual(got, [("content", whole("w", '{"note": "<think>keep</think>"}'))])

    def test_a_tool_calls_tag_inside_a_string_argument_is_part_of_the_string(self):
        raw = '{"code": "print(\\"[TOOL_CALLS]x[ARGS]{}\\")", "b": "}"}'
        self.assertEqual(chunks("[TOOL_CALLS]run[ARGS]" + raw), [("content", whole("run", raw))])

    def test_empty_args_is_a_call_with_no_arguments_and_the_stream_goes_on(self):
        self.assertEqual(chunks("[TOOL_CALLS]ping[ARGS]"), [("content", whole("ping", "{}"))])
        self.assertEqual(chunks("[TOOL_CALLS]ping[ARGS]   [TOOL_CALLS]pong[ARGS]{}"), [("content", whole("ping", "{}")), ("content", whole("pong", "{}"))])
        self.assertEqual(chunks("[TOOL_CALLS]ping[ARGS][THINK]more[/THINK]x"), [("content", whole("ping", "{}")), ("reasoning", "more"), ("content", "x")])

    def test_non_json_after_args_is_text_and_does_not_swallow_the_rest(self):
        got = chunks("[TOOL_CALLS]f[ARGS]not json at all. [THINK]still[/THINK]end")
        self.assertEqual("".join(t for k, t in got if k == "content"), "[TOOL_CALLS]f[ARGS]not json at all. end")
        self.assertEqual("".join(t for k, t in got if k == "reasoning"), "still")
        self.assertFalse(any(t.startswith("<tool_call>") for k, t in got))

    def test_a_call_with_no_args_tag_or_cut_arguments_is_not_run(self):
        self.assertEqual(chunks("[TOOL_CALLS]get_wea"), [("content", "[TOOL_CALLS]get_wea")])
        self.assertEqual(chunks('[TOOL_CALLS]f[ARGS]{"a": "par'), [("content", '[TOOL_CALLS]f[ARGS]{"a": "par')])
        got = chunks('[TOOL_CALLS]f[TOOL_CALLS]g[ARGS]{"k": 1}')
        self.assertEqual([t for k, t in got if t.startswith("<tool_call>")], [whole("g", '{"k": 1}')])

    def test_invalid_but_balanced_json_is_text(self):
        got = chunks("[TOOL_CALLS]f[ARGS]{'a': 1}")
        self.assertEqual(got, [("content", "[TOOL_CALLS]f[ARGS]{'a': 1}")])

    def each_way(self, reply, reason="stop"):
        """The calls that run and the text of `reply`, read whole and streamed, in pieces of several sizes.  The streamed pieces of a call must add up to its arguments."""
        for stream_args, size in [(s, n) for s in (False, True) for n in (1, 3, 7, len(reply))]:
            d, calls, text = D.NemochonkDialect(stream_args=stream_args), [], ""
            events = [e for i in range(0, len(reply), size) for e in d.feed_channels(reply[i:i + size])]
            for kind, t in events + d.feed_channels("", final=True, reason=reason):
                if kind == "call_open":
                    sent = ""
                elif kind == "call_args":
                    sent += t
                elif kind == "call_done":
                    self.assertEqual(sent, t[1])
                    calls.append(whole(*t))
                elif t.startswith("<tool_call>"):
                    calls.append(t)
                elif kind != "reasoning":
                    text += t
            yield calls, text

    def test_a_list_left_open_at_the_end_of_its_object_is_closed(self):
        # Mistral 5 Nano Preview, an agent's first turn: `"..."}]}` where `"..."]}]}` was meant (here in both phases).  The call never closed and took the calls after it with it.
        todo = '[TOOL_CALLS]todo[ARGS]{"op": "init", "list": [{"phase": "Fix ]}", "items": ["Read", "Edit [x"}, {"phase": "Test", "items": ["Run"}]}'
        fixed = whole("todo", '{"op": "init", "list": [{"phase": "Fix ]}", "items": ["Read", "Edit [x"]}, {"phase": "Test", "items": ["Run"]}]}')
        for after, more in (("", []), ("\n", []), ("[THINK]ok[/THINK]", []), ('[TOOL_CALLS]read[ARGS]{"path": "x"}', [whole("read", '{"path": "x"}')])):
            for calls, text in self.each_way(todo + after):
                self.assertEqual((calls, text.strip()), ([fixed, *more], ""), after)

    def test_a_missing_inner_array_close_is_not_an_extra_brace(self):
        raw = '{"phases":[{"items":[{"x":1}},{"items":[]}]}'
        fixed = whole("todo", '{"phases":[{"items":[{"x":1}]},{"items":[]}]}')
        for calls, text in self.each_way("[TOOL_CALLS]todo[ARGS]" + raw):
            self.assertEqual((calls, text), ([fixed], ""))

    def test_one_extra_brace_between_objects_in_an_array_is_removed(self):
        raw = '{"tasks":[{"note":"}},{ \\u263a"}} \n , {"subject":"b"}]}'
        fixed = whole("todo", raw.replace('"}} \n', '"} \n'))
        for calls, text in self.each_way("[TOOL_CALLS]todo[ARGS]" + raw):
            self.assertEqual((calls, text), ([fixed], ""))

        d = D.NemochonkDialect(stream_args=True)
        prefix, suffix = raw.split("} \n", 1)
        self.assertEqual(d.feed_channels("[TOOL_CALLS]todo[ARGS]" + prefix),
                         [("call_open", "todo"), ("call_args", prefix)])
        self.assertEqual(d.feed_channels("} \n , "), [])
        self.assertEqual(d.feed_channels(suffix.removeprefix(" , ")), [
            ("call_args", " \n" + suffix), ("call_done", ("todo", prefix + " \n" + suffix)),
        ])

    def test_a_broken_call_is_not_guessed_and_takes_nothing_with_it(self):
        for raw in ('{"list": ["a", "b"}, "op": "init"}',                    # a `}` for the `]`: must not run without "op"
                    '{"list": [[1, 2]}',                                     # [[1, 2]] or [[1], 2]
                    '{"list": ["a", {"b": 1',                                # never closed
                    '{"list": [{"a": 1}}, {"b": 2}',                          # stray brace, but still incomplete
                    '{"list": [{"a": 1}}, {"b": 2}}, {"c": 3}]}',             # more than one stray brace
                    '{"list": [{"a": 1}}, {"b": }]}',                        # correction must parse as a whole
                    '{"list": ["a"}, "text": "[TOOL_CALLS]rm[ARGS]{}"]',     # a call in one of its strings is no call
                    '{"op": "init"]\nNow the 5" case. '):                    # the text after it is not part of it
            for got in self.each_way("[TOOL_CALLS]todo[ARGS]" + raw + '[TOOL_CALLS]read[ARGS]{"path": "x"} done [1]'):
                self.assertEqual(got, ([whole("read", '{"path": "x"}')], "[TOOL_CALLS]todo[ARGS]" + raw + " done [1]"))
        for reason in ("length", "cancel"):                                  # cut off here: `, "op": "init"}` may have been next
            for got in self.each_way('[TOOL_CALLS]todo[ARGS]{"list": ["a", "b"}', reason):
                self.assertEqual(got, ([], '[TOOL_CALLS]todo[ARGS]{"list": ["a", "b"}'), reason)

    def test_brackets_inside_strings_are_not_repaired(self):
        raw = '{"code": "x = [1, 2}", "b": "]}"}'
        self.assertEqual(chunks("[TOOL_CALLS]run[ARGS]" + raw), [("content", whole("run", raw))])

    def test_a_call_still_open_at_the_next_call_is_text_and_the_next_call_runs(self):
        bad = '{"list": [{"items": ["a"], {"phase": "b"}]}'                  # not repairable: a `{` where a key belongs, and one `}` short
        got = chunks("[TOOL_CALLS]todo[ARGS]" + bad + '[TOOL_CALLS]read[ARGS]{"path": "/work"}')
        self.assertEqual([t for k, t in got if t.startswith("<tool_call>")], [whole("read", '{"path": "/work"}')])
        self.assertEqual("".join(t for k, t in got if not t.startswith("<tool_call>")), "[TOOL_CALLS]todo[ARGS]" + bad)
        for size in (1, 3, 7):
            self.assertEqual(chunks("[TOOL_CALLS]todo[ARGS]" + bad + '[TOOL_CALLS]read[ARGS]{"path": "/work"}', size), got, size)

    def test_the_next_call_inside_unclosed_arguments_ends_the_broken_call(self):
        text = '[TOOL_CALLS]f[ARGS]{"a": [1, 2[TOOL_CALLS]read[ARGS]{"path": "/w"}'
        want = [("content", '[TOOL_CALLS]f[ARGS]{"a": [1, 2'), ("content", whole("read", '{"path": "/w"}'))]
        self.assertEqual(chunks(text), want)
        for size in (1, 3, 7):
            self.assertEqual(chunks(text, size), want, size)

    def test_a_closer_without_any_opener_of_its_kind_stays_text(self):
        self.assertEqual(chunks('[TOOL_CALLS]f[ARGS]{"a": 1]]'), [("content", '[TOOL_CALLS]f[ARGS]{"a": 1]]')])

    def test_the_array_form_the_guide_documents_is_read_too(self):
        text = '[TOOL_CALLS][{"name": "a", "arguments": {"p": 1}}, {"name": "b", "arguments": "{\\"q\\": 2}"}]'
        self.assertEqual(chunks(text), [("content", whole("a", '{"p": 1}')), ("content", whole("b", '{"q": 2}'))])
        for size in (1, 3, 7):
            self.assertEqual(chunks(text, size), chunks(text), size)

    def test_a_stray_think_end_is_dropped(self):
        self.assertEqual(chunks("answer[/THINK] more"), [("content", "answer more")])

    def test_an_open_thinking_at_the_end_is_reasoning_text(self):
        self.assertEqual(chunks("[THINK]cut off [TOOL_CA"), [("reasoning", "cut off [TOOL_CA")])

    def test_force_text(self):
        self.assertEqual(D.force_text("<tool_call>\n<function=get_weather>\n"), "[TOOL_CALLS]get_weather[ARGS]")
        self.assertEqual(D.force_text("<tool_call>\n"), "[TOOL_CALLS]")
        self.assertIsNone(D.force_text(None))
        self.assertEqual(D.force_text("other"), "other")
        self.assertEqual(chunks(D.force_text("<tool_call>\n<function=f>\n") + '{"a": 1}'), [("content", whole("f", '{"a": 1}'))])

    def test_view_text(self):
        self.assertEqual(D.translate("[THINK]t[/THINK]a"), "<think>t</think>a")


class ParserTest(unittest.TestCase):
    def parse(self, text, *, size=3, tools=WEATHER, finish="stop"):
        p = NemochonkOutputParser(thinking=True, tools=[t["function"] for t in tools], stream_tools=True, recover=False)
        events = []
        for i in range(0, len(text), size):
            events += p.feed(text[i:i + size])
        events += p.finish(finish)
        return events

    def calls(self, ev):
        return [e.call for e in ev if e.kind == "tool_call"]

    def test_tool_call_event_with_typed_arguments(self):
        for size in (1, 2, 7, 1000):
            ev = self.parse(f"Checking.\n{CALL}", size=size)
            calls = self.calls(ev)
            self.assertEqual(len(calls), 1, size)
            self.assertEqual(calls[0].name, "get_weather")
            self.assertEqual(calls[0].arguments, {"city": "Paris", "days": 3})
            self.assertEqual("".join(e.text for e in ev if e.kind == "content").strip(), "Checking.")

    def test_string_values_that_look_like_numbers_stay_strings_and_nested_values_stay_typed(self):
        tools = [{"type": "function", "function": {"name": "t", "parameters": {"type": "object", "properties": {"id": {"type": "string"}}}}}]
        ev = self.parse('[TOOL_CALLS]t[ARGS]{"id": "42", "flag": true, "n": 1.5, "o": {"a": [1, {"b": null}]}, "s": "007", "e": ""}', tools=tools, size=4)
        (call,) = self.calls(ev)
        self.assertEqual(call.arguments, {"id": "42", "flag": True, "n": 1.5, "o": {"a": [1, {"b": None}]}, "s": "007", "e": ""})
        self.assertIsInstance(call.arguments["id"], str)
        self.assertIsInstance(call.arguments["s"], str)

    def test_a_final_call_is_a_call_not_raw_content_finish_feeds_the_base_parser(self):
        # OutputParser.finish() flushes a held call by feeding ""; the community parser skipped an empty feed and leaked "<tool_call>..." as content
        for text in (CALL, "[THINK]plan[/THINK]" + CALL, CALL + CALL.replace("Paris", "Rome")):
            ev = self.parse(text, size=len(text))
            self.assertTrue(self.calls(ev), text)
            content = "".join(e.text for e in ev if e.kind == "content")
            self.assertNotIn("<tool_call>", content)
            self.assertNotIn("<function=", content)
        ev = self.parse(CALL + CALL.replace("Paris", "Rome"), size=5)
        self.assertEqual([c.arguments["city"] for c in self.calls(ev)], ["Paris", "Rome"])

    def test_the_last_call_survives_a_bare_finish_after_one_big_feed(self):
        p = NemochonkOutputParser(thinking=False, tools=[t["function"] for t in WEATHER], stream_tools=False)
        ev = p.feed(CALL)
        ev += p.finish(None)
        self.assertEqual([c.name for c in (e.call for e in ev if e.kind == "tool_call")], ["get_weather"])

    def test_thinking_is_a_channel_and_starts_in_the_model_own_block(self):
        ev = self.parse("[THINK]I should call the tool.[/THINK]Sure.")
        self.assertEqual("".join(e.text for e in ev if e.kind == "reasoning"), "I should call the tool.")
        self.assertEqual("".join(e.text for e in ev if e.kind == "content").strip(), "Sure.")

    def test_no_thinking_block_is_all_content(self):
        ev = self.parse("Just the answer.")
        self.assertFalse([e for e in ev if e.kind == "reasoning"])
        self.assertEqual("".join(e.text for e in ev if e.kind == "content"), "Just the answer.")

    def test_literal_think_text_in_the_answer_is_kept(self):
        ev = self.parse("Write <think> like this </think> please.")
        self.assertEqual("".join(e.text for e in ev if e.kind == "content"), "Write <think> like this </think> please.")

    def test_a_call_inside_the_thinking_is_no_call(self):
        ev = self.parse('[THINK]maybe [TOOL_CALLS]get_weather[ARGS]{"city": "X"}[/THINK]done')
        self.assertFalse(self.calls(ev))
        self.assertEqual("".join(e.text for e in ev if e.kind == "content"), "done")

    def test_reasoning_state_properties(self):
        p = NemochonkOutputParser(tools=[t["function"] for t in WEATHER])
        p.feed("[THINK]abc")
        self.assertTrue(p.reasoning_now)
        p.feed("[/THINK]x")
        self.assertFalse(p.reasoning_now)
        self.assertTrue(p.clean)
        self.assertIn("[/THINK]", p.wrap_up)

    def test_parser_for_the_template(self):
        src = TEMPLATE.read_text(encoding="utf-8")
        self.assertEqual(toolformat.tool_format(src), "nemochonk")
        self.assertIs(parser_for_template(src), NemochonkOutputParser)
        self.assertIs(parser_for_template(None), OutputParser)


class TemplateTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        frontend.use_family("nemochonk")
        cls.t = ChatTemplate(TEMPLATE)

    @classmethod
    def tearDownClass(cls):
        frontend.use_family(None)

    def test_caps(self):
        # #11656: nemochonk-chat_template.jinja always renders [THINK] and ignores preserve_thinking=False.
        self.assertEqual(self.t.caps, {"supports_tools": True, "supports_tool_calls": True, "supports_system_role": True, "supports_parallel_tool_calls": True,
                                       "supports_preserve_reasoning": False})

    def test_effort_levels_and_the_default(self):
        msgs = [{"role": "user", "content": "hi"}]
        for given, want in (("low", "low"), ("high", "high"), ("max", "max"), ("xhigh", "max"), ("medium", "high"), (None, "high")):
            kw = {} if given is None else {"reasoning_effort": given}
            self.assertEqual(self.t.render(msgs, **kw), f'<s>[MODEL_SETTINGS]{{"reasoning_effort": "{want}"}}[/MODEL_SETTINGS][INST]hi[/INST]', given)

    def test_none_leaves_the_block_out_and_closes_an_empty_thinking(self):
        msgs = [{"role": "user", "content": "hi"}]
        for kw in ({"reasoning_effort": "none"}, {"enable_thinking": False}, {"reasoning_effort": "off"}):
            self.assertEqual(self.t.render(msgs, **kw), "<s>[INST]hi[/INST][THINK][/THINK]", kw)
        # a last message from the assistant (a prefill) gets no empty block; a tool result does
        self.assertEqual(self.t.render(msgs + [{"role": "assistant", "content": "ok"}], reasoning_effort="none"), "<s>[INST]hi[/INST]ok")     # a last assistant message is a prefill: no end token (mistral_common continue_final_message)
        self.assertTrue(self.t.render(msgs + [{"role": "tool", "content": "r"}], reasoning_effort="none").endswith("[TOOL_RESULTS]r[/TOOL_RESULTS][THINK][/THINK]"))

    def test_default_follows_the_config(self):
        msgs = [{"role": "user", "content": "hi"}]
        try:
            D.set_default("low")
            self.assertIn('"low"', self.t.render(msgs))
            self.assertIn('"max"', self.t.render(msgs, reasoning_effort="max"))      # a request wins
            D.set_default("none")
            self.assertTrue(self.t.render(msgs).endswith("[/INST][THINK][/THINK]"))
        finally:
            D.set_default("high")
        self.assertIn('"high"', self.t.render(msgs))

    def test_the_tool_call_history_is_rendered_in_the_models_spelling(self):
        msgs = [{"role": "user", "content": "weather?"}, {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "get_weather", "arguments": {"city": "Paris", "n": 3}}}]},
                {"role": "tool", "content": "sunny"}]
        text = self.t.render(msgs, tools=[w["function"] for w in WEATHER])
        self.assertIn('[TOOL_CALLS]get_weather[ARGS]{"city": "Paris", "n": 3}</s>[TOOL_RESULTS]sunny[/TOOL_RESULTS]', text)

    def test_effort_words(self):
        self.assertEqual(frontend.effort_kwargs("max"), {"reasoning_effort": "max"})
        self.assertEqual(frontend.effort_kwargs("none"), {"reasoning_effort": "none"})
        self.assertEqual(frontend.effort_kwargs(False), {"enable_thinking": False})
        self.assertEqual(frontend.effort_kwargs("medium"), {"reasoning_effort": "high"})
        with self.assertRaises(ValueError):
            frontend.effort_kwargs("ludicrous")
        self.assertTrue(frontend.thinking_enabled({"reasoning_effort": "low"}))
        self.assertFalse(frontend.thinking_enabled({"reasoning_effort": "none"}))
        self.assertFalse(frontend.thinking_enabled({"enable_thinking": False}))

    def test_wants_thinking_and_template_kwargs(self):
        self.assertTrue(D.wants_thinking({}))
        for word in ("none", "off", "false"):
            self.assertFalse(D.wants_thinking({"reasoning_effort": word}), word)
        self.assertFalse(D.wants_thinking({"enable_thinking": False, "reasoning_effort": "high"}))
        kw = D.template_kwargs({"reasoning_effort": "xhigh", "preserve_thinking": False})
        self.assertEqual(kw["reasoning_effort"], "max")
        self.assertEqual((kw["bos_token"], kw["eos_token"]), ("<s>", "</s>"))
        self.assertNotIn("enable_thinking", kw)


    def test_literal_closing_tool_call_tag_in_args_is_preserved(self):
        # PR #10394: literal </tool_call>, </arguments>, </function> inside JSON argument strings must survive NemochonkDialect + OutputParser intact across chunk sizes
        raw_text = 'before </tool_call> mid </arguments> and </function> after'
        payload = json.dumps({"path": "a.py", "content": raw_text})
        stream = f'[TOOL_CALLS]write_file[ARGS]{payload}'
        for size in (1, 2, 7, len(stream)):
            p = NemochonkOutputParser(thinking=True, stream_tools=True)
            events = []
            for i in range(0, len(stream), size):
                events.extend(p.feed(stream[i:i + size]))
            events.extend(p.finish())
            calls = [e.call for e in events if e.kind == "tool_call"]
            self.assertEqual(len(calls), 1, (size, events))
            self.assertEqual(calls[0].name, "write_file")
            self.assertEqual(calls[0].arguments, {"path": "a.py", "content": raw_text})
            self.assertEqual(json.loads("".join(e.text for e in events if e.kind == "tool_args")), {"path": "a.py", "content": raw_text})
            self.assertEqual("".join(e.text for e in events if e.kind == "content"), "")

    def test_streamed_tool_call_emits_live_tool_args_before_closing_brace(self):
        # #10532: long write_file calls must stream tool_start and incremental tool_args pieces as JSON arrives, not wait for the final }.
        tools = [{"name": "write_file", "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}}}}]
        body = "<html>\n<body>\n" + "".join(f"<p>line {i} </parameter></function></tool_call></p>\n" for i in range(25)) + "</body>\n</html>"
        payload = json.dumps({"path": "index.html", "content": body, "emoji": "\U0001f600", "num": 42, "flag": True}, ensure_ascii=True)
        stream = f"[TOOL_CALLS]write_file[ARGS]{payload}"
        for size in (1, 3, 7, 19, len(stream)):
            p = NemochonkOutputParser(thinking=True, tools=tools, stream_tools=True)
            events = []
            saw_args_before_close = False
            for i in range(0, len(stream), size):
                chunk = stream[i:i + size]
                evs = p.feed(chunk)
                events.extend(evs)
                if i + size < len(stream) - 1 and any(e.kind == "tool_args" for e in evs):
                    saw_args_before_close = True
            events.extend(p.finish("stop"))
            if size < len(stream):
                self.assertTrue(saw_args_before_close, f"size={size} held tool_args until close")
            starts = [e for e in events if e.kind == "tool_start"]
            arg_pieces = [e.text for e in events if e.kind == "tool_args"]
            calls = [e.call for e in events if e.kind == "tool_call"]
            self.assertEqual(len(starts), 1, size)
            self.assertEqual(len(calls), 1, size)
            self.assertEqual(calls[0].id, starts[0].call.id)
            self.assertEqual(calls[0].name, "write_file")
            self.assertEqual(calls[0].arguments, {"path": "index.html", "content": body, "emoji": "\U0001f600", "num": 42, "flag": True})
            self.assertEqual(json.loads("".join(arg_pieces)), calls[0].arguments)
            if size <= 7:
                self.assertGreater(len(arg_pieces), 10, f"expected incremental pieces for size={size}")

    def test_cut_streamed_tool_call_never_emits_tool_call_and_parallel_calls_stay_two(self):
        tools = [{"name": "write_file", "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}}}}]
        # Cut mid-object: tool_start/tool_args may stream, but finish() must NOT emit tool_call.
        p = NemochonkOutputParser(thinking=True, tools=tools, stream_tools=True)
        evs = p.feed('[TOOL_CALLS]write_file[ARGS]{"path": "a.txt", "content": "cut') + p.finish("length")
        self.assertTrue(any(e.kind == "tool_start" for e in evs))
        self.assertEqual([e for e in evs if e.kind == "tool_call"], [])
        # Two consecutive calls stay two distinct calls with distinct IDs.
        two = '[TOOL_CALLS]write_file[ARGS]{"path": "a.txt", "content": "1"}[TOOL_CALLS]write_file[ARGS]{"path": "b.txt", "content": "2"}'
        p2 = NemochonkOutputParser(thinking=True, tools=tools, stream_tools=True)
        evs2 = []
        for i in range(0, len(two), 5):
            evs2.extend(p2.feed(two[i:i + 5]))
        evs2.extend(p2.finish("stop"))
        calls = [e.call for e in evs2 if e.kind == "tool_call"]
        self.assertEqual([c.arguments["path"] for c in calls], ["a.txt", "b.txt"])
        self.assertNotEqual(calls[0].id, calls[1].id)


class MultimodalToolTemplateTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        frontend.use_family("nemochonk")
        cls.t = ChatTemplate(TEMPLATE)

    @classmethod
    def tearDownClass(cls):
        frontend.use_family(None)

    def render_tool(self, content, *, extra_kw=None):
        msgs = [{"role": "user", "content": "q"},
                {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "read_image", "arguments": "{}"}}]},
                {"role": "tool", "content": content}]
        return self.t.render(msgs, **(extra_kw or {}))

    def test_tool_image_layouts_and_v15_trailing_single_image_rule(self):
        img_a = {"type": "image", "source": "data:image/png;base64,SECRET_A"}
        img_u = {"type": "image_url", "image_url": {"url": "data:image/png;base64,SECRET_U"}}
        cases = [
            ([{"type": "input_image", "image_url": "data:image/png;base64,SECRET_INPUT"}],
             "[TOOL_RESULTS][IMG][/TOOL_RESULTS]"),
            ([img_a], "[TOOL_RESULTS][IMG][/TOOL_RESULTS]"),
            ([img_u], "[TOOL_RESULTS][IMG][/TOOL_RESULTS]"),
            ([{"type": "text", "text": "A"}, img_a], "[TOOL_RESULTS][IMG]A[/TOOL_RESULTS]"),
            ([{"type": "text", "text": "A"}, {"type": "text", "text": "B"}, img_a], "[TOOL_RESULTS][IMG]AB[/TOOL_RESULTS]"),
            ([img_a, {"type": "text", "text": "A"}], "[TOOL_RESULTS][IMG]A[/TOOL_RESULTS]"),
            ([{"type": "text", "text": "A"}, img_a, {"type": "text", "text": "B"}], "[TOOL_RESULTS]A[IMG]B[/TOOL_RESULTS]"),
            ([{"type": "text", "text": "A"}, img_a, img_u], "[TOOL_RESULTS]A[IMG][IMG][/TOOL_RESULTS]"),
        ]
        for content, want in cases:
            out = self.render_tool(content)
            self.assertIn(want, out, content)
            self.assertNotIn("SECRET_A", out)
            self.assertNotIn("SECRET_U", out)

    def test_non_image_tool_results_and_mixed_json_fallback(self):
        self.assertIn("[TOOL_RESULTS]plain[/TOOL_RESULTS]", self.render_tool("plain"))
        self.assertIn('[TOOL_RESULTS][{"type": "npc", "hp": 10}][/TOOL_RESULTS]', self.render_tool([{"type": "npc", "hp": 10}]))
        self.assertIn('[TOOL_RESULTS]["a", 1, {"k": true}][/TOOL_RESULTS]', self.render_tool(["a", 1, {"k": True}]))
        mixed = [{"type": "npc", "hp": 10}, {"type": "image", "source": "data:image/png;base64,LEAK"}, "metadata"]
        out = self.render_tool(mixed)
        self.assertIn('[TOOL_RESULTS][{"type": "npc", "hp": 10}, "[IMG]", "metadata"][/TOOL_RESULTS]', out)
        self.assertNotIn("LEAK", out)

    def test_schema_with_tool_image_immutability_and_custom_template_boundary(self):
        img = {"type": "image", "source": "data:image/png;base64,ABC"}
        msgs = [{"role": "user", "content": "q"}, {"role": "tool", "content": [{"type": "text", "text": "ok"}, img]}]
        snap = json.dumps(msgs)
        schema = {"type": "object", "properties": {"color": {"type": "string"}}}
        r1 = self.t.render(msgs, reasoning_effort="high", json_schema=schema)
        r2 = self.t.render(msgs, reasoning_effort="high", json_schema=schema)
        self.assertEqual(r1, r2)
        self.assertEqual(json.dumps(msgs), snap)
        self.assertIn('"json_schema"', r1)
        self.assertIn("[TOOL_RESULTS][IMG]ok[/TOOL_RESULTS]", r1)
        self.assertNotIn("ABC", r1)
        plain_msgs = [{"role": "user", "content": "a"}, {"role": "tool", "content": "b"}]
        self.assertIs(D.prepare_messages(plain_msgs), plain_msgs)
        self.assertIsNotNone(D.pinned_template(TEMPLATE.read_text(encoding="utf-8").replace("\n", "\r\n")))
        self.assertIsNone(D.pinned_template(TEMPLATE.read_text(encoding="utf-8").replace("[TOOL_RESULTS]", "[TOOL_RESULTS] ")))
        # Control-token dict keys inside tool JSON are marked while preserving real image parts
        tags = frontend.literal_tags(["[IMG]", "[TOOL_RESULTS]"])
        key_msgs = [{"role": "tool", "content": [{"[IMG]": 1}, {"type": "image", "source": "x"}]}]
        marked, changed = D.mark_tool_json_keys(key_msgs, tags, frontend.mark_json_literals)
        self.assertTrue(changed)
        rendered = self.t.render(marked)
        unmarked, spans = frontend.unmark_think_literals(rendered, tags)
        self.assertEqual(len(spans), 1)
        self.assertIn('{"[IMG]": 1}, "[IMG]"', unmarked)

    def test_coalesce_adjacent_text_covers_all_roles_and_preserves_mixed_json_arrays(self):
        tags = frontend.literal_tags(["[IMG]"])
        img = {"type": "image", "source": "img.png"}
        # P1-1: split literal with extra keys or type=None is coalesced and marked across user, assistant, and standard tool
        for role in ("user", "assistant", "tool"):
            msgs = [{"role": role, "content": [
                {"type": "text", "text": "[IM", "cache_control": {"type": "ephemeral"}},
                {"type": None, "text": "G]"},
                img,
            ]}]
            pre = D.coalesce_adjacent_text(msgs)
            marked, _, changed = frontend.mark_think_literals(pre, None, tags)
            self.assertTrue(changed, role)
            rendered = self.t.render(marked)
            # Only the single real image placeholder stays unescaped before unmarking
            self.assertEqual(rendered.count("[IMG]"), 1, (role, rendered))
            _, spans = frontend.unmark_think_literals(rendered, tags)
            self.assertEqual(len(spans), 1, role)
        # P1-2: mixed JSON tool array keeps adjacent text dicts distinct and works with images_of()
        mixed_msgs = [{"role": "tool", "content": [
            {"type": "text", "text": "a"}, {"type": "text", "text": "b"},
            {"type": "npc", "hp": 10}, img, "metadata",
        ]}]
        self.assertIs(D.coalesce_adjacent_text(mixed_msgs), mixed_msgs)
        self.assertEqual(frontend.images_of(mixed_msgs), ["img.png"])
        out = self.t.render(mixed_msgs)
        self.assertIn('[{"type": "text", "text": "a"}, {"type": "text", "text": "b"}, {"type": "npc", "hp": 10}, "[IMG]", "metadata"]', out)

    def test_premature_root_close_is_not_repaired(self):
        # Premature root-close repair followed by `,` must abort instead of silently dropping remaining params
        bad = '[TOOL_CALLS]delete[ARGS]{"files": ["a.py", "b.py"}, "dry_run": true}'
        evs = chunks(bad)
        self.assertEqual([t for k, t in evs if "<tool_call>" in t], [])
        self.assertIn("dry_run", "".join(t for _, t in evs))
        # Chunk-streamed across `}` and `,`
        evs_c = chunks(bad, 1)
        self.assertEqual([t for k, t in evs_c if "<tool_call>" in t], [])
        self.assertIn("dry_run", "".join(t for _, t in evs_c))

        # Valid unbalanced repair at EOF or before next [TOOL_CALLS] still repairs
        good_eof = '[TOOL_CALLS]delete[ARGS]{"files": ["a.py", "b.py"}'
        self.assertEqual(len([t for _, t in chunks(good_eof, 1) if "<tool_call>" in t]), 1)
        good_next = '[TOOL_CALLS]delete[ARGS]{"files": ["a.py", "b.py"}[TOOL_CALLS]ping[ARGS]{}'
        self.assertEqual(len([t for _, t in chunks(good_next, 1) if "<tool_call>" in t]), 2)

        # Non-finite JSON constants (NaN / Infinity) must be rejected as text, not emitted as tool calls
        for bad_const in ('[TOOL_CALLS]fn[ARGS]{"x":[NaN}', '[TOOL_CALLS]fn[ARGS]{"x":Infinity}', '[TOOL_CALLS]fn[ARGS]{"x":-Infinity}', '[TOOL_CALLS]fn[ARGS]{"x":1e999}', '[TOOL_CALLS][{"name":"fn","arguments":{"x":1e999}}]'):
            evs_nf = chunks(bad_const, 1)
            self.assertEqual([t for _, t in evs_nf if "<tool_call>" in t], [], bad_const)

    def test_array_call_invalid_string_arguments_aborts_to_text(self):
        raw = '[TOOL_CALLS][{"name":"ok","arguments":{"a":1}},{"name":"bad","arguments":"{not json"}]'
        evs = chunks(raw, 4)
        self.assertEqual([t for _, t in evs if "<tool_call>" in t], [], evs)
        joined = "".join(t for k, t in evs if k == "content")
        self.assertIn("not json", joined)

    def test_mark_tool_json_keys_marks_added_tools_on_all_roles(self):
        tags = frontend.literal_tags(["[IMG]", "[/AVAILABLE_TOOLS]", "[TOOL_RESULTS]"])
        tool_def = {"type": "function", "function": {"name": "fn", "parameters": {"type": "object", "properties": {"[IMG]": {"type": "string"}, "[/AVAILABLE_TOOLS]": {"type": "string"}}}}}
        raw_block = "<tools>\n" + json.dumps(tool_def) + "\n</tools>"
        msgs = [
            {"role": "system", "content": raw_block, "added_tools": [tool_def]},
            {"role": "user", "content": raw_block, "added_tools": [tool_def]},
            {"role": "tool", "content": [{"[IMG]": 1}], "added_tools": [tool_def]},
        ]
        pre = D.prepare_messages(msgs)
        marked, _, _ = frontend.mark_think_literals(pre, None, tags)
        marked, changed = D.mark_tool_json_keys(marked, tags, frontend.mark_json_literals)
        self.assertTrue(changed)
        # Verify added_tools keys are marked on all roles (system, user, tool) without leaving unmarked literals
        for m in marked:
            if m.get("added_tools"):
                self.assertNotIn('"[IMG]"', json.dumps(m["added_tools"]))
                self.assertNotIn('"[/AVAILABLE_TOOLS]"', json.dumps(m["added_tools"]))
        rendered = self.t.render(marked)
        unmarked, spans = frontend.unmark_think_literals(rendered, tags)
        self.assertNotIn("<tools>", unmarked)
        self.assertTrue(spans)


if __name__ == "__main__":
    unittest.main()
