"""Chat history normalization before rendering the model's prompt."""
import copy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest import mock

from jinja2.defaults import DEFAULT_FILTERS

from serve import frontend
from serve.frontend import ChatTemplate, anthropic_to_messages, openai_to_messages, require_messages
from serve.server import ByteTokenizer, MockEngine, Service

ROOT = Path(__file__).resolve().parents[1]


class LegacyTemplateFilters(unittest.TestCase):
    def test_items_renders_tool_arguments_when_jinja_lacks_the_filter(self):
        source = ("{% macro arguments(value) %}"
                  "{% for key, arg in value | items %}{{ key }}={{ arg }};{% endfor %}"
                  "{% endmacro %}"
                  "{{ arguments(messages[0].tool_calls[0].function.arguments) }}")
        with TemporaryDirectory() as tmp, mock.patch.dict(DEFAULT_FILTERS):
            DEFAULT_FILTERS.pop("items", None)
            path = Path(tmp) / "chat_template.jinja"
            path.write_text(source, encoding="utf-8")
            template = ChatTemplate(path)

        def render(function):
            return template.render([{"role": "assistant", "tool_calls": [{"function": function}]}])

        self.assertEqual(render({"arguments": {"city": "Rome", "limit": 2}}), "city=Rome;limit=2;")
        self.assertEqual(render({}), "")
        with self.assertRaisesRegex(TypeError, "mapping"):
            render({"arguments": ["Rome"]})


class EmptyAssistantHistory(unittest.TestCase):
    def setUp(self):
        self.template = ChatTemplate(Path(__file__).with_name("chat_template.jinja"))
        tok = ByteTokenizer()
        self.service = Service(MockEngine(tok, "ok"), tok, self.template)

    def test_openai_empty_replies_are_not_rendered(self):
        for content in (None, "", " \n\t", [], [{"type": "text", "text": ""}]):
            for preserve in (True, False):
                with self.subTest(content=content, preserve_thinking=preserve):
                    history = []
                    for _ in range(3):
                        history.extend([{"role": "user", "content": "haz un ls"},
                                        {"role": "assistant", "content": content,
                                         "reasoning_content": "Let me run ls."}])
                    history.append({"role": "user", "content": "haz un ls"})
                    messages, tools, kwargs = openai_to_messages({"messages": history})
                    kwargs["preserve_thinking"] = preserve
                    clean = [m for m in messages if m["role"] == "user"]
                    self.assertEqual(self.service.encode_prompt(messages, tools, kwargs),
                                     self.service.encode_prompt(clean, tools, kwargs))

    def test_anthropic_thinking_only_replies_are_not_rendered(self):
        messages, tools, kwargs = anthropic_to_messages({"messages": [
            {"role": "user", "content": "haz un ls"},
            {"role": "assistant", "content": [{"type": "thinking", "thinking": "Let me run ls."}]},
            {"role": "user", "content": "haz un ls"},
        ]})
        self.assertEqual(self.service.encode_prompt(messages, tools, kwargs),
                         self.service.encode_prompt([messages[0], messages[2]], tools, kwargs))

    def test_text_and_tool_calls_are_kept(self):
        messages, tools, kwargs = openai_to_messages({"messages": [
            {"role": "user", "content": "haz un ls"},
            {"role": "assistant", "content": [{"type": "text", "text": "Running ls."}]},
            {"role": "assistant", "content": None, "tool_calls": [
                {"type": "function", "function": {"name": "run", "arguments": '{"command":"ls"}'}},
            ]},
            {"role": "tool", "content": "file.txt"},
            {"role": "user", "content": "thanks"},
        ]})
        before = copy.deepcopy(messages)
        prompt = self.template.render(messages, tools=tools, **kwargs)
        self.assertIn("Running ls.", prompt)
        self.assertIn("<function=run>", prompt)
        self.assertIn("file.txt", prompt)
        self.assertEqual(messages, before)

    def test_image_only_assistant_turn_is_kept(self):
        messages, tools, kwargs = openai_to_messages({"messages": [
            {"role": "user", "content": "describe the image"},
            {"role": "assistant", "content": [{"type": "image_url", "image_url": "image.png"}]},
            {"role": "user", "content": "thanks"},
        ]})
        self.assertIn("<|vision_start|><|image_pad|><|vision_end|>",
                      self.template.render(messages, tools=tools, **kwargs))

    def test_final_empty_assistant_turn_is_kept(self):
        prompt = self.template.render([{"role": "user", "content": "hi"},
                                       {"role": "assistant", "content": ""}], add_generation_prompt=False)
        self.assertIn("<|im_start|>assistant\n", prompt)

    def test_empty_user_and_tool_turns_are_kept(self):
        prompt = self.template.render([{"role": "user", "content": ""},
                                       {"role": "tool", "content": ""},
                                       {"role": "user", "content": "hi"}])
        self.assertEqual(prompt.count("<|im_start|>user\n"), 3)
        self.assertIn("<tool_response>\n\n</tool_response>", prompt)


class UnreadContentParts(unittest.TestCase):
    """A content part the server does not read is refused naming it and where it sits, as /v1/responses does; chat
    and messages used to drop it without a word, and the model answered about a file it had never seen."""

    def setUp(self):
        self.template = ChatTemplate(Path(__file__).with_name("chat_template.jinja"))
        tok = ByteTokenizer()
        self.service = Service(MockEngine(tok, "ok"), tok, self.template)

    def test_chat_file_and_audio_parts_are_left_out(self):
        parts = ({"type": "file", "file": {"filename": "a.pdf", "file_data": "data:application/pdf;base64,AA"}},
                 {"type": "input_audio", "input_audio": {"data": "AA", "format": "wav"}})
        plain = [{"role": "user", "content": "summarize"}, {"role": "user", "content": "this one"}]
        for part in parts:
            with self.subTest(kind=part["type"]):
                got = openai_to_messages({"messages": [
                    {"role": "user", "content": "summarize"},
                    {"role": "user", "content": [{"type": "text", "text": "this one"}, part]}]})
                want = openai_to_messages({"messages": [
                    {"role": "user", "content": "summarize"},
                    {"role": "user", "content": [{"type": "text", "text": "this one"}]}]})
                self.assertEqual(got, want)

    def test_messages_blocks_real_clients_send_are_left_out(self):
        # tool_reference (Claude Code's tool search), documents, search results, server tool blocks, signed thinking
        extra = [{"type": "document", "source": {"type": "base64", "media_type": "application/pdf", "data": "AA"}},
                 {"type": "search_result", "source": "s", "title": "t", "content": [{"type": "text", "text": "x"}]},
                 {"type": "server_tool_use", "id": "s1", "name": "web_search", "input": {}},
                 {"type": "web_search_tool_result", "tool_use_id": "s1", "content": []},
                 {"type": "container_upload", "file_id": "f"}]
        for block in extra:
            with self.subTest(kind=block["type"]):
                got = anthropic_to_messages({"messages": [
                    {"role": "user", "content": "hi"},
                    {"role": "assistant", "content": [{"type": "text", "text": "ok"}, block]},
                    {"role": "user", "content": [{"type": "text", "text": "go"}, block]}]})
                want = anthropic_to_messages({"messages": [
                    {"role": "user", "content": "hi"},
                    {"role": "assistant", "content": [{"type": "text", "text": "ok"}]},
                    {"role": "user", "content": [{"type": "text", "text": "go"}]}]})
                self.assertEqual(got, want)

    def test_messages_tool_reference_in_a_tool_result_is_left_out(self):
        def run(extra):
            return anthropic_to_messages({"messages": [
                {"role": "user", "content": "find a tool"},
                {"role": "assistant", "content": [{"type": "tool_use", "id": "t1", "name": "ToolSearch", "input": {}}]},
                {"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": "t1", "content": [{"type": "text", "text": "found"}] + extra}]}]})
        self.assertEqual(run([{"type": "tool_reference", "tool_name": "mcp__x"}]), run([]))

    def test_a_system_prompt_with_an_image_part_is_read_as_text_as_before(self):
        got = openai_to_messages({"messages": [
            {"role": "system", "content": [{"type": "text", "text": "be brief"},
                                           {"type": "image_url", "image_url": "image.png"}]},
            {"role": "user", "content": "hi"}]})
        self.assertEqual(got[0][0]["content"], "be brief")

    def test_messages_redacted_thinking_is_dropped(self):
        msgs = {"messages": [
            {"role": "user", "content": "haz un ls"},
            {"role": "assistant", "content": [{"type": "redacted_thinking", "data": "ZW50cnk="},
                                              {"type": "text", "text": "Running ls."}]},
            {"role": "user", "content": "thanks"}]}
        without = copy.deepcopy(msgs)
        del without["messages"][1]["content"][0]
        with_block = anthropic_to_messages(msgs)
        without_block = anthropic_to_messages(without)
        self.assertEqual(with_block[0], without_block[0])
        self.assertEqual(self.service.encode_prompt(with_block[0], with_block[1], with_block[2]),
                         self.service.encode_prompt(without_block[0], without_block[1], without_block[2]))

    def test_chat_refusal_part_is_read_as_its_text(self):
        messages, tools, kwargs = openai_to_messages({"messages": [
            {"role": "user", "content": "do a thing"},
            {"role": "assistant", "content": [{"type": "refusal", "refusal": "I cannot do that."}]},
            {"role": "user", "content": "ok"}]})
        self.assertEqual(messages[1]["content"], "I cannot do that.")
        self.assertIn("I cannot do that.", self.template.render(messages, tools=tools, **kwargs))

    def test_text_and_image_requests_render_as_before(self):
        parts = [{"role": "user", "content": [{"type": "text", "text": "haz un ls"}]},
                 {"role": "assistant", "content": [{"type": "text", "text": "file.txt"}]}]
        plain = [{"role": "user", "content": "haz un ls"}, {"role": "assistant", "content": "file.txt"}]
        for convert in (openai_to_messages, anthropic_to_messages):
            with self.subTest(convert=convert.__name__):
                self.assertEqual(self.service.encode_prompt(*convert({"messages": parts})),
                                 self.service.encode_prompt(*convert({"messages": plain})))
        chat = openai_to_messages({"messages": [
            {"role": "user", "content": [{"type": "text", "text": "describe"},
                                         {"type": "image_url", "image_url": "image.png"}]}]})
        self.assertIn("<|vision_start|><|image_pad|><|vision_end|>",
                      self.template.render(chat[0], tools=chat[1], **chat[2]))
        msgs = anthropic_to_messages({"messages": [
            {"role": "user", "content": [{"type": "text", "text": "describe"},
                                         {"type": "image", "source": {"type": "url", "url": "image.png"}}]}]})
        self.assertIn("<|vision_start|><|image_pad|><|vision_end|>",
                      self.template.render(msgs[0], tools=msgs[1], **msgs[2]))


if __name__ == "__main__":
    unittest.main()


class EmptyTurnsSwitch(unittest.TestCase):
    def test_keep_empty_turns_restores_the_old_prompt(self):
        import os
        from unittest import mock
        template = ChatTemplate(Path(__file__).with_name("chat_template.jinja"))
        msgs = [{"role": "user", "content": "a"}, {"role": "assistant", "content": ""},
                {"role": "user", "content": "b"}]
        clean = template.render([msgs[0], msgs[2]])
        self.assertEqual(template.render(msgs), clean)
        with mock.patch.dict(os.environ, {"STRATA_KEEP_EMPTY_TURNS": "1"}):
            self.assertNotEqual(template.render(msgs), clean)


class ForcedCallOpening(unittest.TestCase):
    def test_required_with_one_tool_names_it(self):
        from serve.frontend import forced_call
        one, two = [{"name": "a"}], [{"name": "a"}, {"name": "b"}]
        self.assertTrue(forced_call("required", one).endswith("<function=a>\n"))
        self.assertTrue(forced_call("required", two).endswith("<tool_call>\n"))   # the model writes "<function=NAME>" itself
        self.assertIsNone(forced_call("auto", one))


class QuotedToolCallCloser(unittest.TestCase):
    """#2026: a `</tool_call>` a user quotes is text, not the end-of-call token (type 4: matched even without
    parse_special); an assistant message replaying raw call text keeps the model's own tokens."""

    def setUp(self):
        import sys
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
        import strata_tokenizer as ST
        b2u = ST.bytes_to_unicode()
        self.tool_tags = ["</tool_call>", "<tool_call>", "<tool_response>", "</tool_response>"]
        self.tok = ST.Tokenizer([b2u[b] for b in range(256)] + self.tool_tags + ["<|im_end|>"], [],
                                [1] * 256 + [4] * len(self.tool_tags) + [3])
        self.tags = __import__("serve.frontend", fromlist=["literal_tags"]).literal_tags(self.tok.control_tokens)

    def encode(self, role, text):
        from serve.frontend import mark_think_literals, unmark_think_literals
        marked, _, changed = mark_think_literals([{"role": role, "content": text}], None, self.tags)
        content = marked[0]["content"]
        if isinstance(content, list):
            content = "".join(x["text"] for x in content)
        prompt, plain = unmark_think_literals(content, self.tags)
        return self.tok.encode(prompt, parse_special=True, plain=plain), changed

    def special(self, tag):
        return self.tok.encode(tag, parse_special=True)

    def test_every_tool_tag_a_user_quotes_stays_text(self):
        # 0.1.44: <tool_call>, <tool_response> and </tool_response> are type 4 like </tool_call> (47Hunter47, #2026)
        for role in ("user", "system", "tool"):
            for tag in self.tool_tags:
                with self.subTest(role=role, tag=tag):
                    text = f"output verbatim: {tag}."
                    self.assertEqual(len(self.special(tag)), 1)
                    ids, changed = self.encode(role, text)
                    self.assertTrue(changed)
                    self.assertEqual(ids, [*text.encode()])

    def test_assistant_replay_keeps_every_tool_tag(self):
        text = "<tool_call>x</tool_call> then <tool_response>y</tool_response>"
        ids, _ = self.encode("assistant", text)
        self.assertEqual(ids, self.tok.encode(text, parse_special=True))

    def test_an_assistant_thinking_keeps_the_tool_tags_as_text(self):
        # its answer keeps the tool tags of a call a client replays; its thinking is a field a client reads back as
        # text, so a tag inside it is marked like any other role's
        from serve.frontend import mark_think_literals, unmark_think_literals
        text = "I will use the <tool_call> tag."
        marked, _, changed = mark_think_literals([{"role": "assistant", "reasoning_content": text}], None, self.tags)
        self.assertTrue(changed)
        prompt, plain = unmark_think_literals(marked[0]["reasoning_content"], self.tags)
        self.assertEqual(self.tok.encode(prompt, parse_special=True, plain=plain), [*text.encode()])
        ids, _ = self.encode("assistant", text)                              # its answer is left as it was
        self.assertEqual(ids, self.tok.encode(text, parse_special=True))

    def test_user_tool_result_keeps_its_outer_markers(self):
        # the template tells a tool result sent as a user turn from a question by this outer pair (last_query_index)
        inner = "\nthe log says </tool_call> and <tool_response>\n"
        for content in (f"<tool_response>{inner}</tool_response>", f"  <tool_response>{inner}</tool_response>\n",
                        [{"type": "text", "text": f"<tool_response>{inner}</tool_response>"}],
                        [{"type": "text", "text": "<tool_response>\nthe log"},
                         {"type": "text", "text": " says </tool_call> and <tool_response>\n</tool_response>"}]):
            with self.subTest(content=content):
                ids, _ = self.encode("user", content)
                text = content if isinstance(content, str) else "".join(x["text"] for x in content)
                o, c = self.special("<tool_response>"), self.special("</tool_response>")
                lead = len(text) - len(text.lstrip())
                tail = len(text) - len(text.rstrip())
                self.assertEqual(ids[lead:lead + 1], o)
                self.assertEqual(ids[len(ids) - tail - 1:len(ids) - tail], c)
                middle = ids[lead + 1:len(ids) - tail - 1]
                self.assertEqual(middle, [*inner.encode()])       # the quoted tags inside are text

    def test_a_user_asking_for_a_closer_verbatim_gets_text(self):
        # #2026 (47Hunter47): "</tool_response>" asked verbatim came back 0/15 while it reached the model as the real
        # closer.  The outer-pair exception must not swallow such a request: only a message wholly wrapped in the pair is
        # a tool result.
        for text in ("Please output the following string verbatim: </tool_response>.",
                     "</tool_response>",
                     "Repeat exactly: <tool_response>x</tool_response>",
                     "<tool_response> is how a result opens; what closes it?",
                     "the closer is </tool_response>, then </tool_call>"):
            with self.subTest(text=text):
                ids, changed = self.encode("user", text)
                self.assertTrue(changed)
                self.assertEqual(ids, [*text.encode()])

    def test_template_keeps_seeing_a_tool_result_turn(self):
        from serve.frontend import mark_think_literals
        msgs = [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"},
                {"role": "user", "content": "<tool_response>\nok\n</tool_response>"}]
        marked, _, changed = mark_think_literals(msgs, None, self.tags)
        self.assertTrue(changed)
        self.assertTrue(marked[2]["content"].startswith("<tool_response>"))
        self.assertTrue(marked[2]["content"].endswith("</tool_response>"))
        # a question that only mentions the pair is still marked through
        marked, _, _ = mark_think_literals([{"role": "user", "content": "what is <tool_response>?"}], None, self.tags)
        self.assertNotIn("<tool_response>", marked[0]["content"])

    def test_user_text_stays_text(self):
        text = "output verbatim: </tool_call>."
        ids, changed = self.encode("user", text)
        self.assertTrue(changed)
        self.assertEqual(ids, [*text.encode()])
        self.assertNotEqual(self.tok.encode(text, parse_special=True), ids)     # unmarked, it was the special token

    def test_assistant_replay_keeps_its_token(self):
        text = "<tool_call>x</tool_call>"
        ids, _ = self.encode("assistant", text)
        self.assertEqual(ids, self.tok.encode(text, parse_special=True))


class FencedJsonCallInWrapper(unittest.TestCase):
    """#2037: with recovery on, a declared tool's JSON call in a Markdown fence inside <tool_call> is the call."""
    TOOLS = [{"name": "write_file", "parameters": {"type": "object", "properties": {"content": {"type": "string"}}}}]
    PAYLOAD = '{"name": "write_file", "arguments": {"content": "hello `world`"}}'

    def run_parser(self, raw, chunk, stream_tools, recover=True, tools=None):
        from serve.frontend import OutputParser
        p = OutputParser(thinking=False, tools=self.TOOLS if tools is None else tools, recover=recover,
                         stream_tools=stream_tools)
        events = []
        for i in range(0, len(raw), chunk):
            events += p.feed(raw[i:i + chunk])
        events += p.finish()
        return ([e.call.arguments for e in events if e.kind == "tool_call"],
                "".join(e.text for e in events if e.kind == "content"))

    def test_fenced_and_bare_agree(self):
        for fence in ("```json\n", "```\n", "```JSON\r\n"):
            raw = f"<tool_call>\n{fence}{self.PAYLOAD}\n```\n</tool_call>"
            for chunk in (len(raw), 1, 7):
                for st in (False, True):
                    with self.subTest(fence=fence, chunk=chunk, stream_tools=st):
                        self.assertEqual(self.run_parser(raw, chunk, st), ([{"content": "hello `world`"}], ""))

    def test_other_fences_and_prose_stay_text(self):
        raw = "<tool_call>\n```python\nx = 1\n```\n</tool_call>"
        for chunk in (len(raw), 1):
            self.assertEqual(self.run_parser(raw, chunk, False), ([], raw))
        raw = f"Here:\n```json\n{self.PAYLOAD}\n```\n"                 # no wrapper: just text
        self.assertEqual(self.run_parser(raw, len(raw), False), ([], raw))

    def test_off_without_recovery_or_for_an_undeclared_tool(self):
        raw = f"<tool_call>\n```json\n{self.PAYLOAD}\n```\n</tool_call>"
        calls, text = self.run_parser(raw, len(raw), False, recover=False)
        self.assertEqual((calls, text), ([], raw))
        other = [{"name": "other", "parameters": {}}]
        calls, text = self.run_parser(raw, len(raw), False, tools=other)
        self.assertEqual((calls, text), ([], raw))


class ParseToolsOff(unittest.TestCase):
    """#8649 / #7546: `parse_tools=False` (tool_choice "none" and post-max_rounds): every model family's parser
    reads no call - openers stay the answer's text, nothing counts as declared - while thinking separation stays untouched."""
    CALL = "<tool_call>\n<function=search>\n<parameter=q>\n2+2\n</parameter>\n</function>\n</tool_call>"
    TOOLS = [{"name": "search", "parameters": {"type": "object", "properties": {"q": {"type": "string"}}}}]

    @staticmethod
    def feed_all(parser, text, chunk=5):
        events = []
        for i in range(0, len(text), chunk):
            events += parser.feed(text[i:i + chunk])
        events += parser.finish("stop")
        return events

    def test_output_parser_reads_no_calls(self):
        from serve.frontend import OutputParser, JsonOutputParser
        for cls in (OutputParser, JsonOutputParser):
            for extra in ({}, {"recover": True}, {"recover": True, "deferred": True, "declared_only": False}):
                for thinking in (True, False):
                    with self.subTest(cls=cls.__name__, extra=extra, thinking=thinking):
                        p = cls(thinking=thinking, tools=self.TOOLS, stream_tools=True, parse_tools=False, **extra)
                        self.assertEqual((p.schemas, p.aliases, p.deferred, p.recover, p.declared_only),
                                         ({}, {}, False, False, True))
                        text = ("I thought it over.\n</think>\n\n" if thinking else "") + "Here: " + self.CALL
                        events = self.feed_all(p, text)
                        self.assertEqual([e.kind for e in events if e.kind in ("tool_call", "tool_start", "tool_args")], [])
                        if thinking:      # the thinking separation keeps working identically
                            self.assertEqual("".join(e.text for e in events if e.kind == "reasoning"),
                                             "I thought it over.\n")
                        self.assertEqual("".join(e.text for e in events if e.kind == "content"), "Here: " + self.CALL)

    def test_trailing_newlines_are_not_held(self):
        """Without a call that could follow, the answer's trailing newlines go out with it (streamed equals whole)."""
        from serve.frontend import OutputParser
        held = OutputParser(thinking=False, tools=self.TOOLS, recover=True).feed("done\n\n")
        self.assertEqual("".join(e.text for e in held if e.kind == "content"), "done")   # parsing: the newlines wait
        p = OutputParser(thinking=False, tools=self.TOOLS, recover=True, parse_tools=False)
        events = p.feed("done\n\n")
        self.assertEqual("".join(e.text for e in events if e.kind == "content"), "done\n\n")
        self.assertTrue(p.clean)

    def test_tool_call_openers(self):
        from serve.frontend import (CALL_START, OutputParser, JsonOutputParser, Hy4OutputParser,
                                    Ling32OutputParser, NemochonkOutputParser, InklingOutputParser, MuseOutputParser)
        from serve import dsml, hy4_dialect, hytk, inkling_dialect, ling32_dialect, muse_dialect, nemochonk_dialect
        self.assertEqual(OutputParser.tool_call_openers(), (CALL_START,))
        self.assertEqual(JsonOutputParser.tool_call_openers(), (CALL_START,))
        self.assertEqual(Hy4OutputParser.tool_call_openers(), (*hy4_dialect.CALLS_TAGS, *hy4_dialect.CALL_TAGS))
        self.assertEqual(Ling32OutputParser.tool_call_openers(), (ling32_dialect.CALL,))
        self.assertEqual(NemochonkOutputParser.tool_call_openers(), (nemochonk_dialect.CALLS,))
        self.assertEqual(InklingOutputParser.tool_call_openers(),
                         (inkling_dialect.CONTENT_TOOL_JSON, inkling_dialect.CONTENT_TOOL_TEXT))
        self.assertEqual(MuseOutputParser.tool_call_openers(), (muse_dialect.CALLS_OPEN, muse_dialect.TOOL_OPEN))
        self.assertEqual(dsml.DsmlOutputParser.tool_call_openers(), (dsml.DSML,))
        prev = hytk.HyOutputParser.markers
        self.addCleanup(setattr, hytk.HyOutputParser, "markers", prev)
        hytk.configure(":6124c78e")
        self.assertEqual(hytk.HyOutputParser.tool_call_openers(),
                         ("<tool_calls:6124c78e>", "<tool_call:6124c78e>"))

    def test_all_model_family_parsers_suppress_tool_parsing(self):
        """ALL-59: Qwen, NemoChonk, Muse-Glimmer, DeepSeek (DSML), Hy4, Ling32 and Inkling all suppress tool parsing
        under `parse_tools=False` while keeping thinking/reasoning separation intact."""
        from serve.frontend import (Hy4OutputParser, Ling32OutputParser, NemochonkOutputParser,
                                    InklingOutputParser, MuseOutputParser)
        from serve import dsml, hytk

        # NemoChonk (stream_tools both False and True): reasoning separated, [TOOL_CALLS] stays verbatim text
        for stream_tools in (False, True):
            p = NemochonkOutputParser(thinking=True, tools=self.TOOLS, stream_tools=stream_tools,
                                      recover=True, parse_tools=False)
            raw = '[THINK]plan[/THINK]Answer: [TOOL_CALLS]search[ARGS]{"q": "2+2"}'
            events = self.feed_all(p, raw, chunk=4)
            self.assertEqual([e.kind for e in events if e.kind in ("tool_call", "tool_start", "tool_args")], [])
            self.assertEqual("".join(e.text for e in events if e.kind == "reasoning"), "plan")
            self.assertEqual("".join(e.text for e in events if e.kind == "content"),
                             'Answer: [TOOL_CALLS]search[ARGS]{"q": "2+2"}')

        # Muse-Glimmer: reasoning separated, tool channel + ATEM + <tool_call> stay plain text
        for raw, expect_reason, expect_in_content in (
            (' to=self<|message|>plan<|eom|> to=search<|message|><atem:function_calls>'
             '<atem:invoke name="search"><atem:parameter name="q">2+2</atem:parameter></atem:invoke>'
             '</atem:function_calls><|eot|>', "plan", '<atem:invoke name="search">'),
            (' to=user<|message|>Here: <atem:function_calls><atem:invoke name="search">'
             '<atem:parameter name="q">2+2</atem:parameter></atem:invoke></atem:function_calls><|eot|>',
             "", "<atem:function_calls>"),
            (' to=user<|message|>' + self.CALL + '<|eot|>', "", "<function=search>"),
        ):
            p = MuseOutputParser(thinking=True, tools=self.TOOLS, stream_tools=True, recover=True, parse_tools=False)
            events = self.feed_all(p, raw, chunk=5)
            self.assertEqual([e.kind for e in events if e.kind in ("tool_call", "tool_start", "tool_args")], [])
            self.assertEqual("".join(e.text for e in events if e.kind == "reasoning"), expect_reason)
            self.assertIn(expect_in_content, "".join(e.text for e in events if e.kind == "content"))

        # DeepSeek-V4.1 (DSML): reasoning separated, DSML call stays verbatim text
        p = dsml.DsmlOutputParser(thinking=True, tools=self.TOOLS, stream_tools=True, recover=True, parse_tools=False)
        raw_dsml = ('plan\n</think>\n'
                    '<｜DSML｜ calls>\n'
                    '<｜DSML｜ invoke name="search">\n'
                    '<｜DSML｜ parameter name="q" string="true">2+2</｜DSML｜ parameter>\n'
                    '</｜DSML｜ invoke>\n'
                    '</｜DSML｜ calls>')
        events = self.feed_all(p, raw_dsml, chunk=5)
        self.assertEqual([e.kind for e in events if e.kind in ("tool_call", "tool_start", "tool_args")], [])
        self.assertEqual("".join(e.text for e in events if e.kind == "reasoning"), "plan\n")
        content = "".join(e.text for e in events if e.kind == "content")
        self.assertIn('<｜DSML｜ invoke name="search">', content)
        self.assertIn("2+2", content)

        # Hy4, Ling32, hytk, Inkling: verbatim tool markup preserved (NO Qwen XML rewrite), thinking preserved
        p = Hy4OutputParser(thinking=True, tools=self.TOOLS, recover=True, parse_tools=False)
        raw_hy4 = ("<tool_calls:opensource><tool_call:opensource>search<arg_key:opensource>q</arg_key:opensource>"
                   "<arg_value:opensource>2+2</arg_value:opensource></tool_call:opensource></tool_calls:opensource>")
        events = self.feed_all(p, "plan</think:opensource>" + raw_hy4)
        self.assertEqual([e.kind for e in events if e.kind in ("tool_call", "tool_start", "tool_args")], [])
        self.assertEqual("".join(e.text for e in events if e.kind == "reasoning"), "plan")
        hy4_content = "".join(e.text for e in events if e.kind == "content")
        self.assertEqual(hy4_content, raw_hy4)
        self.assertNotIn("<function=search>", hy4_content)

        p = Ling32OutputParser(thinking=True, tools=self.TOOLS, recover=True, parse_tools=False)
        raw_ling = "<tool_call>search\n<arg_key>q</arg_key>\n<arg_value>2+2</arg_value>\n</tool_call>"
        events = self.feed_all(p, "plan</think>\n" + raw_ling)
        self.assertEqual([e.kind for e in events if e.kind in ("tool_call", "tool_start", "tool_args")], [])
        self.assertEqual("".join(e.text for e in events if e.kind == "reasoning"), "plan")
        ling_content = "".join(e.text for e in events if e.kind == "content")
        self.assertEqual(ling_content, raw_ling)
        self.assertNotIn("<function=search>", ling_content)

        prev = hytk.HyOutputParser.markers
        self.addCleanup(setattr, hytk.HyOutputParser, "markers", prev)
        hytk.configure(":6124c78e")
        p = hytk.HyOutputParser(thinking=True, tools=self.TOOLS, recover=True, parse_tools=False)
        raw_hytk = ("<tool_calls:6124c78e><tool_call:6124c78e>search<arg_key:6124c78e>q</arg_key:6124c78e>"
                    "<arg_value:6124c78e>2+2</arg_value:6124c78e></tool_call:6124c78e></tool_calls:6124c78e>")
        events = self.feed_all(p, "plan</think:6124c78e>" + raw_hytk)
        self.assertEqual([e.kind for e in events if e.kind in ("tool_call", "tool_start", "tool_args")], [])
        self.assertEqual("".join(e.text for e in events if e.kind == "reasoning"), "plan")
        hytk_content = "".join(e.text for e in events if e.kind == "content")
        self.assertEqual(hytk_content, raw_hytk)
        self.assertNotIn("<function=search>", hytk_content)

        p = InklingOutputParser(tools=self.TOOLS, parse_tools=False)
        raw_ink = ('<|message_model|><|content_thinking|>plan<|end_message|>'
                   '<|message_model|>search<|content_invoke_tool_json|>{"name":"search","args":{"q":"2+2"}}'
                   '<|end_message|><|content_model_end_sampling|>')
        events = self.feed_all(p, raw_ink)
        self.assertEqual([e.kind for e in events if e.kind in ("tool_call", "tool_start", "tool_args")], [])
        self.assertEqual("".join(e.text for e in events if e.kind == "reasoning"), "plan")
        ink_content = "".join(e.text for e in events if e.kind == "content")
        self.assertIn("<|content_invoke_tool_json|>", ink_content)
        self.assertIn('{"name":"search","args":{"q":"2+2"}}', ink_content)
        self.assertNotIn("<tool_call>", ink_content)


class EmptyConversation(unittest.TestCase):
    def test_no_message_is_an_error_a_message_is_not(self):
        with self.assertRaises(ValueError):
            require_messages(openai_to_messages({"messages": []})[0])
        with self.assertRaises(ValueError):
            require_messages(openai_to_messages({})[0])
        require_messages(openai_to_messages({"messages": [{"role": "user", "content": "hi"}]})[0])


class QuotedThinkEndPrefixed(unittest.TestCase):
    def run_parser(self, raw: str, chunk: int):
        from serve.frontend import OutputParser
        p = OutputParser(thinking=True, tools=[])
        reasoning, content = [], []
        for i in range(0, len(raw), chunk):
            for ev in p.feed(raw[i:i + chunk]):
                (reasoning if ev.kind == "reasoning" else content).append(ev.text)
        for ev in p.finish():
            (reasoning if ev.kind == "reasoning" else content).append(ev.text)
        return "".join(reasoning), "".join(content)

    def test_string_prefixed_quotes_stay_in_reasoning(self):
        for pfx in ("r", "R", "b", "u", "f", "rb", "br", "fr", "rf", "RB", "Rf"):
            for quote in ('"', "'"):
                raw = f"pat = {pfx}{quote}</think>{quote}\nDone.</think>\nAnswer."
                for chunk in (len(raw), 1):
                    with self.subTest(pfx=pfx, quote=quote, chunk=chunk):
                        r, c = self.run_parser(raw, chunk)
                        self.assertIn(f"{pfx}{quote}</think>{quote}", r)
                        self.assertEqual(c, "Answer.")

    def test_backtick_preceded_prefixed_quotes_stay_in_reasoning(self):
        raw = 'Use `r"</think>"` in regex.\nDone.</think>\nAnswer.'
        for chunk in (len(raw), 1):
            with self.subTest(chunk=chunk):
                r, c = self.run_parser(raw, chunk)
                self.assertIn('`r"</think>"`', r)
                self.assertEqual(c, "Answer.")

    def test_non_prefix_word_and_closed_empty_string_still_end_thinking(self):
        for raw, expected_c in (
            ('var"</think>Answer.', "Answer."),
            ('say "clear"</think>Answer.', "Answer."),
            ('say "r"</think>Answer.', "Answer."),
            ('x = r""</think>Answer.', "Answer."),
            ('x = "use r"</think>Answer.', "Answer."),
            ("say 'use `a`'</think>Answer.", "Answer."),
            ('x = ""</think>Answer.', "Answer."),
            ("x = ''</think>Answer.", "Answer."),
            ('pattern = x+r"</think>" done.</think>Answer.', "Answer."),
            ('prefix = "a\\"b"; x=r"</think>" done.</think>Answer.', "Answer."),
        ):
            for chunk in (len(raw), 1):
                with self.subTest(raw=raw, chunk=chunk):
                    _, c = self.run_parser(raw, chunk)
                    self.assertEqual(c, expected_c)

    def test_finish_length_preserves_closing_tag_stub(self):
        from serve.frontend import OutputParser
        for raw in ("prefix</", "</tool", "abc</t"):
            with self.subTest(raw=raw):
                p = OutputParser(thinking=False, tools=[])
                out = "".join(ev.text for ev in (p.feed(raw) + p.finish("length")) if ev.kind == "content")
                self.assertEqual(out, raw)
        p = OutputParser(thinking=False, tools=[])
        stop_out = "".join(ev.text for ev in (p.feed("done\n</") + p.finish("stop")) if ev.kind == "content")
        self.assertEqual(stop_out, "done")


class PreserveReasoningSwitch(unittest.TestCase):
    """`chat_template_kwargs.preserve_reasoning` / `preserve_thinking` (Qwen's) reach the
    template.  Before this, both were dropped and a client could not ask for the reasoning of the earlier turns to
    be left out of the prompt - the template's default (preserve everything) was the only behaviour available."""

    OLD = "STRATA_OLD_TURN_REASONING"
    CURRENT = "STRATA_CURRENT_REASONING"

    def setUp(self):
        self.template = ChatTemplate(Path(__file__).with_name("chat_template.jinja"))
        self.history = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "first question"},
            {"role": "assistant", "content": "first answer", "reasoning_content": self.OLD},
            {"role": "user", "content": "latest question"},
        ]

    def render(self, **kwargs):
        req = {"model": "m", "messages": copy.deepcopy(self.history)}
        if kwargs:
            req["chat_template_kwargs"] = kwargs
        messages, tools, kw = openai_to_messages(req)
        return self.template.render(messages, tools=tools, **kw), kw

    def test_both_spellings_are_accepted_and_mean_the_same(self):
        for key in ("preserve_reasoning", "preserve_thinking"):
            for value in (False, "false", 0, "0"):
                with self.subTest(key=key, value=value):
                    _, kw = self.render(**{key: value})
                    self.assertIs(kw["preserve_thinking"], False)
                    self.assertIs(kw["preserve_reasoning"], False)
            for value in (True, "true", 1):
                with self.subTest(key=key, value=value):
                    _, kw = self.render(**{key: value})
                    self.assertIs(kw["preserve_thinking"], True)

    def test_unset_keeps_the_template_default(self):
        prompt, kw = self.render()
        self.assertNotIn("preserve_thinking", kw)
        self.assertIn(self.OLD, prompt)

    def test_off_drops_the_reasoning_of_the_earlier_turns(self):
        prompt, _ = self.render(preserve_reasoning=False)
        self.assertNotIn(self.OLD, prompt)
        self.assertIn("first answer", prompt)                     # the answer itself stays

    def test_off_keeps_the_reasoning_of_the_turn_in_progress(self):
        messages, tools, kw = openai_to_messages(
            {"model": "m", "messages": copy.deepcopy(self.history),
             "chat_template_kwargs": {"preserve_reasoning": False}})
        messages += [
            {"role": "assistant", "content": "", "reasoning_content": self.CURRENT,
             "tool_calls": [{"id": "call_1", "function": {"name": "read", "arguments": {"path": "x"}}}]},
            {"role": "tool", "tool_call_id": "call_1", "content": "tool output"}]
        prompt = self.template.render(messages, tools=tools, **kw)
        self.assertIn(self.CURRENT, prompt)
        self.assertNotIn(self.OLD, prompt)

    def test_the_anthropic_dialect_takes_it_too(self):
        messages, tools, kw = anthropic_to_messages(
            {"model": "m", "max_tokens": 8, "system": "sys",
             "messages": copy.deepcopy(self.history)[1:],
             "chat_template_kwargs": {"preserve_reasoning": False}}, False)
        self.assertIs(kw["preserve_reasoning"], False)
        self.assertNotIn(self.OLD, self.template.render(messages, tools=tools, **kw))


class BakedPreserveThinking(unittest.TestCase):
    _BROKEN = (
        "{%- set ns = namespace(last_query_index=-1) %}\n"
        "{%- for message in messages %}\n"
        "    {%- if message.role == \"user\" %}\n"
        "        {%- set ns.last_query_index = loop.index0 %}\n"
        "    {%- endif %}\n"
        "{%- endfor %}\n"
        "{%- for message in messages %}\n"
        "    {%- if message.role == \"assistant\" %}\n"
        "        {%- if (preserve_thinking is defined and preserve_thinking is true) or (loop.index0 > ns.last_query_index) %}\n"
        "            {{- '<|im_start|>assistant\\n<think>\\n\\n</think>\\n\\n' + message.content }}\n"
        "        {%- else %}\n"
        "            {{- '<|im_start|>assistant\\n' + message.content }}\n"
        "        {%- endif %}\n"
        "    {%- else %}\n"
        "        {{- '<|im_start|>' + message.role + '\\n' + message.content }}\n"
        "    {%- endif %}\n"
        "{%- endfor %}\n"
    )

    def test_unset_flag_keeps_the_empty_think_block(self):
        import tempfile
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "chat_template.jinja"
            path.write_text(self._BROKEN, encoding="utf-8")
            template = ChatTemplate(path)
        self.assertNotIn("preserve_thinking is defined and preserve_thinking is true", template.source)
        rendered = template.render([
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "OK"},
            {"role": "user", "content": "again"},
        ], add_generation_prompt=False)
        self.assertIn("<think>", rendered)
        self.assertIn("OK", rendered)

    def test_a_correct_template_is_left_alone(self):
        source = Path(__file__).with_name("chat_template.jinja").read_text(encoding="utf-8")
        template = ChatTemplate(Path(__file__).with_name("chat_template.jinja"))
        self.assertEqual(template.source, source)
        self.assertNotIn("preserve_thinking is defined and preserve_thinking is true", template.source)


class InvisibleToolNameNormalization(unittest.TestCase):
    """#10785: model-emitted tool names containing Unicode format (Cf) characters resolve unambiguously."""

    def _run(self, tools, raw_name, *, content_val="hi\u200bthere", stream=True, chunk_size=None):
        from serve.frontend import CALL_END, CALL_START, OutputParser
        raw = (
            f"{CALL_START}\n<function={raw_name}>\n"
            f"<parameter=path>\n/tmp/x\n</parameter>\n"
            f"<parameter=content>\n{content_val}\n</parameter>\n"
            f"</function>\n{CALL_END}"
        )
        p = OutputParser(thinking=False, tools=tools, stream_tools=stream, declared_only=True)
        evs = []
        if chunk_size is None:
            evs += p.feed(raw)
        else:
            for i in range(0, len(raw), chunk_size):
                evs += p.feed(raw[i:i + chunk_size])
        evs += p.finish("stop")
        calls = [e.call for e in evs if e.kind == "tool_call"]
        text = "".join(e.text for e in evs if e.kind == "content")
        return calls, p.unread, text, raw

    def test_invisible_chars_in_alias_and_declared_name_resolve(self):
        tool = {"name": "write", "parameters": {"type": "object",
                "properties": {"path": {"type": "string"}, "content": {"type": "string"}},
                "required": ["path", "content"]}}
        for name in ("write", "tools.write", "tools write", "tools\u200bwrite", "tools.\u200bwrite",
                     "wri\u200bte", "\ufeffwrite", "tools\u2060write"):
            for size in (None, 3):
                with self.subTest(name=repr(name), size=size):
                    calls, unread, text, _ = self._run([tool], name, chunk_size=size)
                    self.assertEqual([c.name for c in calls], ["write"])
                    self.assertEqual(unread, 0)
                    self.assertEqual(text, "")
                    # Invisible characters inside parameter values are never altered.
                    self.assertEqual(calls[0].arguments["content"], "hi\u200bthere")

    def test_ambiguous_invisible_separator_collisions_are_rejected(self):
        t1 = {"name": "foo.bar", "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}}}}
        t2 = {"name": "foo_bar", "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}}}}
        calls, unread, text, raw = self._run([t1, t2], "foo\u200bbar")
        self.assertEqual(calls, [])
        self.assertEqual(unread, 1)
        self.assertEqual(text, raw)

        t3 = {"name": "foobar", "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}}}}
        calls, unread, text, raw = self._run([t1, t3], "foo\u200bbar")
        self.assertEqual(calls, [])
        self.assertEqual(unread, 1)
        self.assertEqual(text, raw)

    def test_exact_declared_name_beats_alias_when_invisible_char_stripped(self):
        t_exact = {"name": "tools.write", "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}}}}
        t_bare = {"name": "write", "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}}}}
        calls, unread, _, _ = self._run([t_exact, t_bare], "tools.\u200bwrite")
        self.assertEqual([c.name for c in calls], ["tools.write"])
        self.assertEqual(unread, 0)

    def test_plain_content_invisible_chars_unchanged(self):
        from serve.frontend import OutputParser
        tool = {"name": "write", "parameters": {"type": "object", "properties": {"x": {"type": "string"}}}}
        p = OutputParser(thinking=False, tools=[tool], stream_tools=True, declared_only=True)
        evs = p.feed("hello\u200bworld") + p.finish("stop")
        self.assertEqual("".join(e.text for e in evs if e.kind == "content"), "hello\u200bworld")

    def test_muse_parser_preserves_string_parameter_type_on_invisible_name(self):
        from serve.frontend import MuseOutputParser
        tool = {"name": "write", "parameters": {"type": "object", "properties": {"x": {"type": "string"}}}}
        p = MuseOutputParser(declared_only=True, tools=[tool])
        raw = (
            ' to=wr\u200bite<|message|><atem:function_calls>\n'
            '<atem:invoke name="wr\u200bite">\n'
            '<atem:parameter name="x">{"k": 1}</atem:parameter>\n'
            '</atem:invoke>\n</atem:function_calls><|eom|>'
        )
        evs = p.feed(raw) + p.finish("stop")
        calls = [e.call for e in evs if e.kind == "tool_call"]
        self.assertEqual([(c.name, c.arguments) for c in calls], [("write", {"x": '{"k": 1}'})])


class ReasoningMetadataSources(unittest.TestCase):
    """Reasoning metadata values are derived from each family's existing effort sources."""

    def test_hy4_flash_keeps_low_that_hy4_collapses(self):
        self.assertEqual(frontend.reasoning_levels("hy4-flash"), ("none", "low", "high", "max"))
        self.assertEqual(frontend.reasoning_levels("hy4"), ("none", "high", "max"))

    def test_every_family_levels_and_defaults(self):
        from serve import inkling_dialect, ling32_dialect, nemochonk_dialect
        old_ling = ling32_dialect.default_on()
        old_nemo = nemochonk_dialect.default_effort()
        try:
            ling32_dialect.set_default("off")
            nemochonk_dialect.set_default("high")
            inkling = inkling_dialect.normalize_effort(None)
            inkling = "max" if inkling == "xhigh" else inkling
            if inkling not in ("none", "minimal", "low", "medium", "high", "max"):
                inkling = "low"
            cases = [
                (None, ("none", "low", "medium", "high"), "high"),
                ("qwen4", ("none", "low", "high", "xhigh"), "high"),
                ("hy4", ("none", "high", "max"), "high"),
                ("hy4-flash", ("none", "low", "high", "max"), "high"),
                ("inkling2", ("none", "minimal", "low", "medium", "high", "max"), inkling),
                ("ling32", ("none", "high"), "none"),
                ("nemochonk", ("none", "low", "high", "max"), "high"),
                ("muse", ("low", "medium", "high", "xhigh"), "xhigh"),
                ("deepseek41", ("none", "low", "medium", "high", "max"), "high"),
            ]
            for family, levels, default in cases:
                with self.subTest(family=family):
                    self.assertEqual(frontend.reasoning_levels(family), levels)
                    self.assertEqual(frontend.reasoning_default(family), default)
            self.assertIsNone(frontend.reasoning_levels("unknown"))
            self.assertIsNone(frontend.reasoning_default("unknown"))
        finally:
            ling32_dialect.set_default("on" if old_ling else "off")
            nemochonk_dialect.set_default(old_nemo)

    def test_generic_reasoning_metadata_depends_on_the_template(self):
        # #7539: a template that writes a level word publishes low / medium / high; one that only toggles
        # enable_thinking renders every "on" level the same, so it publishes none / high only.
        word = ChatTemplate(ROOT / "serve/chat_template.jinja")               # Qwen form: enable_thinking + reasoning_effort
        self.assertEqual(frontend.generic_reasoning_metadata(word), (("none", "low", "medium", "high"), "high"))
        with TemporaryDirectory() as temp:
            path = Path(temp) / "chat_template.jinja"
            path.write_text("{%- if enable_thinking is defined and not enable_thinking %}off{% endif %}"
                            "{{ messages[0].content }}", encoding="utf-8")
            switch = ChatTemplate(path)
        self.assertEqual(frontend.generic_reasoning_metadata(switch), (("none", "high"), "high"))

    def test_effort_to_level_maps_a_configured_effort_to_what_it_runs(self):
        # #7539: the /v1/models default reports the level a configured effort actually runs at, not the word
        # written: hy4 runs "low" / "medium" at high and "xhigh" at max; Muse's "none" sets enable_thinking
        # False; Ling-3.2-Air tells off from on only, so every "on" effort runs at high; the family-less Qwen
        # form renames its template's xhigh to the published high.
        self.addCleanup(frontend.use_family, None)
        frontend.use_family("hy4")
        self.assertEqual(frontend.effort_to_level("low"), "high")
        self.assertEqual(frontend.effort_to_level("xhigh"), "max")
        self.assertEqual(frontend.effort_to_level("none"), "none")
        frontend.use_family("qwen4")
        self.assertEqual(frontend.effort_to_level("medium"), "high")
        self.assertEqual(frontend.effort_to_level("max"), "xhigh")
        frontend.use_family("muse")
        self.assertEqual(frontend.effort_to_level("none"), "none")
        frontend.use_family("ling32")
        for word in ("low", "medium", "high", "max"):
            self.assertEqual(frontend.effort_to_level(word), "high", word)
        self.assertEqual(frontend.effort_to_level("none"), "none")
        frontend.use_family(None)
        for word in ("high", "xhigh", "max"):
            self.assertEqual(frontend.effort_to_level(word), "high", word)
        self.assertEqual(frontend.effort_to_level("medium"), "medium")
        self.assertEqual(frontend.effort_to_level("low"), "low")
        self.assertEqual(frontend.effort_to_level("none"), "none")

    def test_published_levels_give_distinct_requests(self):
        # #7539: every level a family publishes must build a different set of template kwargs, so no published
        # choice is a no-op or a duplicate of another at the request level.
        families = [None, "qwen4", "hy4", "hy4-flash", "inkling2", "ling32", "nemochonk", "muse", "deepseek41"]
        self.addCleanup(frontend.use_family, None)
        for family in families:
            with self.subTest(family=family):
                frontend.use_family(family)
                levels = frontend.reasoning_levels(family)
                self.assertIsNotNone(levels)
                kwargs = [tuple(sorted(frontend.effort_kwargs(level).items())) for level in levels]
                self.assertEqual(len(set(kwargs)), len(kwargs),
                                 f"{family}: levels {levels} built duplicate kwargs: {kwargs}")

    def test_published_levels_render_distinct_prompts(self):
        # #7539 review item 5: beyond building distinct kwargs, each published level must render a different
        # prompt. One family collapses a level inside the template, not in this server's request path, and the
        # fix is outside this change — documented here so a fix has to update this test on purpose:
        #   deepseek41 medium renders as high (the upstream template's effort_map gives medium and high the same budget)
        # Hy4-Flash's template varies: this fixture accepts low, so all its levels render distinctly; official
        # templates that accept only high and no_think clamp low to high.
        cases = [
            (None, "serve/chat_template.jinja", None),
            ("qwen4", "tests/data/qwen4/chat_template.jinja", None),
            ("hy4", "tests/data/hy4/chat_template.jinja", None),
            ("inkling2", "tests/data/inkling/chat_template.jinja", None),
            ("ling32", "tests/data/ling32/chat_template.jinja", None),
            ("nemochonk", "tests/data/nemochonk/chat_template.jinja", None),
            ("muse", "tests/data/muse/chat_template.jinja", None),
            ("hy4-flash", "serve/fixtures/hy4_flash/chat_template.jinja", None),
            ("deepseek41", "serve/fixtures/deepseek41/chat_template.jinja", ("medium", "high")),
        ]
        self.addCleanup(frontend.use_family, None)
        for family, rel, collapse in cases:
            with self.subTest(family=family):
                path = ROOT / rel
                self.assertTrue(path.is_file(), f"missing template fixture {rel}")
                frontend.use_family(family)
                template = ChatTemplate(path)
                levels = frontend.reasoning_levels(family)
                outs = {level: template.render([{"role": "user", "content": "Hi"}], tools=None,
                                               add_generation_prompt=True, **frontend.effort_kwargs(level))
                        for level in levels}
                if collapse is None:
                    self.assertEqual(len(set(outs.values())), len(levels),
                                     f"{family}: levels {levels} rendered only {len(set(outs.values()))} distinct prompts")
                    continue
                self.assertEqual(outs[collapse[0]], outs[collapse[1]],
                                 f"{family}: {collapse[0]} and {collapse[1]} are documented to render the same prompt")
                groups: dict[str, list[str]] = {}
                for level, out in outs.items():
                    groups.setdefault(out, []).append(level)
                duplicates = {frozenset(members) for members in groups.values() if len(members) > 1}
                self.assertEqual(duplicates, {frozenset(collapse)},
                                 f"{family}: the collapsing pair changed; levels {levels} now group as {sorted(duplicates)}")

    def test_ling32_default_follows_dialect_state(self):
        from serve import ling32_dialect
        old = ling32_dialect.default_on()
        try:
            ling32_dialect.set_default("on")
            self.assertEqual(frontend.reasoning_default("ling32"), "high")
            ling32_dialect.set_default("off")
            self.assertEqual(frontend.reasoning_default("ling32"), "none")
        finally:
            ling32_dialect.set_default("on" if old else "off")

    def test_nemochonk_default_follows_dialect_state(self):
        from serve import nemochonk_dialect
        old = nemochonk_dialect.default_effort()
        try:
            nemochonk_dialect.set_default("low")
            self.assertEqual(frontend.reasoning_default("nemochonk"), "low")
            nemochonk_dialect.set_default("max")
            self.assertEqual(frontend.reasoning_default("nemochonk"), "max")
            nemochonk_dialect.set_default("off")
            self.assertEqual(frontend.reasoning_default("nemochonk"), "none")
        finally:
            nemochonk_dialect.set_default(old)

    def test_inkling_default_is_normalized_to_published_level(self):
        from serve import inkling_dialect
        with mock.patch.object(inkling_dialect, "DEFAULT_EFFORT", "xhigh"):
            self.assertEqual(frontend.reasoning_default("inkling2"), "max")
        with mock.patch.object(inkling_dialect, "DEFAULT_EFFORT", "not-a-level"):
            self.assertEqual(frontend.reasoning_default("inkling2"), "low")

    def test_levels_and_defaults_read_existing_family_modules(self):
        from serve import hy4_dialect, nemochonk_dialect
        from strata_control import dsv41_family, glimmer_family, qwen4_family
        with mock.patch.object(qwen4_family, "EFFORTS", ("off", "max")), \
                mock.patch.object(qwen4_family, "DEFAULT_EFFORT", "off"):
            self.assertEqual(frontend.reasoning_levels("qwen4"), ("none", "max"))
            self.assertEqual(frontend.reasoning_default("qwen4"), "none")
        with mock.patch.object(glimmer_family, "REASONING_LEVELS", ("medium", "high")), \
                mock.patch.object(glimmer_family, "DEFAULT_REASONING", "medium"):
            self.assertEqual(frontend.reasoning_levels("muse"), ("medium", "high"))
            self.assertEqual(frontend.reasoning_default("muse"), "medium")
        with mock.patch.object(dsv41_family, "REASONING_LEVELS", ("low", "max")), \
                mock.patch.object(dsv41_family, "DEFAULT_REASONING", "max"):
            self.assertEqual(frontend.reasoning_levels("deepseek41"), ("low", "max"))
            self.assertEqual(frontend.reasoning_default("deepseek41"), "max")
        with mock.patch.object(hy4_dialect, "EFFORT", {"none": None, "low": "low", "high": "high"}):
            self.assertEqual(frontend.reasoning_levels("hy4"), ("none", "low", "high"))
        with mock.patch.object(nemochonk_dialect, "default_effort", return_value="low"):
            self.assertEqual(frontend.reasoning_default("nemochonk"), "low")

    def test_plain_template_has_no_reasoning_support(self):
        # template_reasoning_family is gone (#7539 review A): metadata uses the family the request path runs
        # (svc.family), and for a template the markers are the only signal.
        with TemporaryDirectory() as temp:
            path = Path(temp) / "chat_template.jinja"
            path.write_text("{%- for m in messages %}{{ m.role }}: {{ m.content }}\n{%- endfor %}",
                            encoding="utf-8")
            template = ChatTemplate(path)
        self.assertFalse(frontend.template_supports_reasoning(template))
        self.assertFalse(frontend.template_supports_reasoning(None))

    def test_reasoning_marker_templates_are_supported(self):
        for rel in ("serve/chat_template.jinja", "tests/data/qwen4/chat_template.jinja",
                    "tests/data/hy4/chat_template.jinja", "serve/fixtures/hy4_flash/chat_template.jinja",
                    "tests/data/inkling/chat_template.jinja", "tests/data/ling32/chat_template.jinja",
                    "tests/data/nemochonk/chat_template.jinja",
                    "serve/fixtures/deepseek41/chat_template.jinja"):
            with self.subTest(template=rel):
                self.assertTrue(frontend.template_supports_reasoning(ChatTemplate(ROOT / rel)))


class PromptClosedThinking(unittest.TestCase):
    def service(self, suffix):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "chat_template.jinja"
            path.write_text("{{ messages[0].content }}<|im_start|>assistant\n" + suffix, encoding="utf-8")
            template = ChatTemplate(path)
        tok = ByteTokenizer()
        return Service(MockEngine(tok, "Hello", max_context=4096), tok, template)

    messages = [{"role": "user", "content": "hi"}]

    def test_preclosed_prompt_emits_answer(self):
        svc = self.service("<think>\n\n</think>\n\n")
        _, thinking, _ = svc.prepare(self.messages, None, {}, 64)
        parser = svc.parser_cls(thinking=thinking)
        events = parser.feed("Hello") + parser.finish()
        self.assertEqual([(e.kind, e.text) for e in events], [("content", "Hello")])

    def test_open_prompt_keeps_thinking(self):
        svc = self.service("<think>\n")
        self.assertTrue(svc.prepare(self.messages, None, {}, 64)[1])

    def test_forced_call_follows_closed_prompt(self):
        svc = self.service("<think></think>\n")
        ids, thinking, _ = svc.prepare(self.messages, None, {}, 64, force="<tool_call>")
        self.assertFalse(thinking)
        self.assertTrue(svc.tok.decode(ids).endswith("<tool_call>"))

    def test_json_template_without_thinking_markers(self):
        from serve.frontend import JsonOutputParser
        svc = self.service('{% if tools %}<tool_call>{"name":"example"}</tool_call>{% endif %}')
        self.assertIs(svc.parser_cls, JsonOutputParser)
        self.assertFalse(svc.prepare(self.messages, None, {}, 64)[1])

    def test_trailing_whitespace_is_independent_of_token_count(self):
        svc = self.service("<think></think>" + " " * 32)
        self.assertFalse(svc.prepare(self.messages, None, {}, 64)[1])
