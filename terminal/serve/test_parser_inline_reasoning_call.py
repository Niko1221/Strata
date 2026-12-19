"""#10174: a `<tool_call>` that follows prose directly on the same line inside the reasoning is the model's call (Qwen4-35B-A3B ends a long reasoning
stretch with `...in the tests:<tool_call> <function=read>...` and stops).  The 0.1.40.1 rescue read a call in the reasoning only at the start of a
line, so the call stayed reasoning text and the client got empty content, no tool_calls and finish_reason=stop.

The snippets are the two of the issue, byte for byte (the issue shows them on one line), and the same two with the line breaks of the template's form.
Every feed is whole, 1, 2 and 7 characters at a time, with the streamed arguments on and off.  The gates of the old rescue stay: a declared tool, outside
code, only whitespace or more calls after it, a natural stop; `I could run <tool_call>` (a mention behind a word and a space) stays reasoning (the
corpus case mention-midsentence-declared).

    python -m unittest serve.test_parser_inline_reasoning_call
"""
import unittest

from serve.frontend import OutputParser

BASH = {"name": "bash", "parameters": {"properties": {"command": {"type": "string"}, "timeout": {"type": "integer"}}}}
READ = {"name": "read", "parameters": {"properties": {"path": {"type": "string"}, "limit": {"type": "integer"}}}}
TOOLS = [BASH, READ]

# the two captures of the issue, as the issue prints them
ISSUE_1 = ('...Let me check git status now.  <actokens>19</actokens><tool_call> <function=bash> <parameter=command> cd "<PROJECT>" && git status --short '
           '</parameter> <parameter=timeout> 30 </parameter> </function> </tool_call>')
ISSUE_2 = ('...assertions in the tests:<tool_call> <function=read> <parameter=path> <PROJECT>\\skills\\local-ocr\\evals\\fixtures\\generate_regression_fixtures.py '
           '</parameter> <parameter=limit> 60 </parameter> </function> </tool_call>')
PROSE_1, PROSE_2 = "...Let me check git status now.  <actokens>19</actokens>", "...assertions in the tests:"


def lines(text):
    """The issue's one-line form with the template's own line breaks."""
    for a, b in ((" <function", "\n<function"), ("> <parameter", ">\n<parameter"), (" </parameter>", "\n</parameter>"),
                 (" </function>", "\n</function>"), (" </tool_call>", "\n</tool_call>")):
        text = text.replace(a, b)
    return text.replace("<tool_call> ", "<tool_call>\n")


def run(text, step, tools=TOOLS, thinking=True, stream=True, recover=True, finish="stop"):
    p = OutputParser(thinking=thinking, tools=tools, stream_tools=stream, recover=recover)
    ev = []
    for k in range(0, len(text), step):
        ev += p.feed(text[k:k + step])
    ev += p.finish(finish)
    return ev, p


def calls(ev):
    return [(e.call.name, e.call.arguments) for e in ev if e.kind == "tool_call"]


def kind(ev, k):
    return "".join(e.text for e in ev if e.kind == k)


class Feeds(unittest.TestCase):
    def each(self, text, **kw):
        for step in (1, 2, 7, 100000):
            for stream in (False, True):
                ev, p = run(text, step, stream=stream, **kw)
                yield f"step={step} stream={stream}", ev, p


class IssueSnippets(unittest.TestCase):
    def check(self, text, prose, want):
        for step in (1, 2, 7, 100000):
            for stream in (False, True):
                where = f"step={step} stream={stream}"
                ev, p = run(text, step, stream=stream)
                got = calls(ev)
                self.assertEqual([c[0] for c in got], [want[0]], where)
                self.assertEqual({k: (v.strip() if isinstance(v, str) else v) for k, v in got[0][1].items()}, want[1], where)
                self.assertEqual(kind(ev, "reasoning"), prose, where)       # the prose before the tag stays reasoning text
                self.assertEqual(kind(ev, "content"), "", where)
                self.assertEqual((p.rescued, p.refused), (1, 0), where)

    def test_the_first_capture(self):
        self.check(ISSUE_1, PROSE_1, ("bash", {"command": 'cd "<PROJECT>" && git status --short', "timeout": 30}))

    def test_the_second_capture(self):
        self.check(ISSUE_2, PROSE_2, ("read", {"path": "<PROJECT>\\skills\\local-ocr\\evals\\fixtures\\generate_regression_fixtures.py", "limit": 60}))

    def test_the_first_capture_with_the_templates_line_breaks(self):
        self.check(lines(ISSUE_1), PROSE_1, ("bash", {"command": 'cd "<PROJECT>" && git status --short', "timeout": 30}))

    def test_the_second_capture_with_the_templates_line_breaks(self):
        self.check(lines(ISSUE_2), PROSE_2, ("read", {"path": "<PROJECT>\\skills\\local-ocr\\evals\\fixtures\\generate_regression_fixtures.py", "limit": 60}))

    def test_a_call_from_the_reasoning_is_sent_whole_never_streamed(self):
        # like the line-start rescue: it is held until the turn shows it was an act, so a client never sees a half call
        for step in (1, 2, 7, 100000):
            ev, _ = run(lines(ISSUE_2), step, stream=True)
            self.assertEqual([e.kind for e in ev if e.kind in ("tool_start", "tool_args")], [], step)
            self.assertEqual(len(calls(ev)), 1, step)


class Variants(Feeds):
    CALL = "<tool_call>\n<function=read>\n<parameter=path>\na.py\n</parameter>\n</function>\n</tool_call>"

    def test_two_calls_glued_together(self):
        for where, ev, p in self.each("Both files:" + self.CALL + self.CALL):
            self.assertEqual([c[0] for c in calls(ev)], ["read", "read"], where)
            self.assertEqual(kind(ev, "reasoning"), "Both files:", where)

    def test_the_thinking_closed_after_the_call(self):
        for where, ev, p in self.each("Now:" + self.CALL + "\n</think>\n\nDone."):
            self.assertEqual([c[0] for c in calls(ev)], ["read"], where)
            self.assertEqual(kind(ev, "content"), "Done.", where)
            self.assertEqual(kind(ev, "reasoning"), "Now:", where)

    def test_after_a_sentence_and_spaces(self):
        for where, ev, p in self.each("That is the plan.  " + self.CALL):
            self.assertEqual([c[0] for c in calls(ev)], ["read"], where)

    def test_after_a_colon_and_a_space(self):
        for where, ev, p in self.each("Reading it now: " + self.CALL):
            self.assertEqual([c[0] for c in calls(ev)], ["read"], where)

    def test_a_call_on_a_line_of_its_own_is_as_before(self):
        for where, ev, p in self.each("Reading it now.\n" + self.CALL):
            self.assertEqual([c[0] for c in calls(ev)], ["read"], where)
            self.assertEqual(kind(ev, "reasoning"), "Reading it now.\n", where)

    def test_the_prose_before_it_streams_before_the_call_is_known(self):
        ev, _ = run("A long line of thinking that goes on and on. And then:" + self.CALL, 1)
        first_call = next(i for i, e in enumerate(ev) if e.kind == "tool_call")
        self.assertTrue(first_call > 0)
        self.assertEqual(kind(ev[:first_call], "reasoning"), "A long line of thinking that goes on and on. And then:")


class StaysReasoning(Feeds):
    CALL = Variants.CALL

    def stays(self, text, **kw):
        for where, ev, p in self.each(text, **kw):
            self.assertEqual(calls(ev), [], where)
            self.assertEqual(kind(ev, "reasoning"), text, where)
            self.assertEqual(kind(ev, "content"), "", where)

    def test_a_mention_behind_a_word_and_a_space(self):
        # the corpus case mention-midsentence-declared
        self.stays("I could run <tool_call>\n<function=read>\n<parameter=path>\nprint(1)\n</parameter>\n</function>\n</tool_call>")

    def test_a_mention_with_more_prose_after_it(self):
        self.stays("The format is " + self.CALL + " ok.\nI will follow it for the real call next.")
        self.stays("Both:" + self.CALL + " and also " + self.CALL)

    def test_prose_after_the_call(self):
        self.stays("Reading it now:" + self.CALL + "\nand then I think some more.")

    def test_inside_inline_code(self):
        self.stays("I must emit `" + self.CALL.replace("\n", " ") + "` first.")
        self.stays("Use `read:" + self.CALL)

    def test_inside_a_code_fence(self):
        self.stays("Example:\n```\nrun:" + self.CALL + "\n```\n")

    def test_inside_an_indented_block(self):
        self.stays("Example:\n\n    run:" + self.CALL)

    def test_a_tool_the_request_did_not_declare(self):
        self.stays("Reading it now:" + self.CALL.replace("read", "unknown_tool"))

    def test_the_tag_named_as_text(self):
        self.stays("the glued<tool_call>tag is what the template calls it, and the thinking goes on and on")
        self.stays("a block<tool_call> then prose")

    def test_a_call_that_never_closes(self):
        self.stays("Reading it now:<tool_call>\n<function=read>\n<parameter=path>\na.py\n</parameter>\n")

    def test_a_turn_cut_by_max_tokens(self):
        self.stays("Reading it now:" + self.CALL, finish="length")

    def test_recovery_off(self):
        self.stays("Reading it now:" + self.CALL, recover=False)

    def test_no_tools_declared(self):
        self.stays("Reading it now:" + self.CALL, tools=[])


class Dialects(unittest.TestCase):
    HY4 = ("<tool_calls:opensource><tool_call:opensource>read<arg_key:opensource>path</arg_key:opensource><arg_value:opensource>a.go</arg_value:opensource>"
           "</tool_call:opensource></tool_calls:opensource>")

    def feed(self, cls, text, step, **kw):
        p = cls(thinking=True, tools=TOOLS, stream_tools=True, recover=True, **kw)
        ev = []
        for k in range(0, len(text), step):
            ev += p.feed(text[k:k + step])
        return ev + p.finish("stop")

    def test_hy4_calls_after_prose_in_its_thinking(self):
        # the tagged call of Hy4-Flash is translated to the same text: written behind its prose it was lost the same way
        from serve.frontend import Hy4OutputParser
        for step in (1, 7, 100000):
            ev = self.feed(Hy4OutputParser, "plan the read now:" + self.HY4, step)
            self.assertEqual(calls(ev), [("read", {"path": "a.go"})], step)
            self.assertEqual(kind(ev, "reasoning"), "plan the read now:", step)

    def test_the_json_form_is_not_read_behind_prose_in_the_thinking(self):
        # the rescue reads the template's XML form only; the JSON wrapper of Qwen3 / Hermes in the thinking is as before
        from serve.frontend import JsonOutputParser
        text = 'plan:<tool_call>\n{"name": "read", "arguments": {"path": "a.go"}}\n</tool_call>'
        for step in (1, 100000):
            ev = self.feed(JsonOutputParser, text, step)
            self.assertEqual(calls(ev), [], step)
            self.assertEqual(kind(ev, "reasoning"), text, step)


class Answer(unittest.TestCase):
    def test_a_call_in_the_answer_is_unchanged(self):
        for step in (1, 7, 100000):
            ev, _ = run("Now:" + Variants.CALL, step, thinking=False)
            self.assertEqual([c[0] for c in calls(ev)], ["read"], step)
            self.assertEqual(kind(ev, "content"), "Now:", step)


if __name__ == "__main__":
    unittest.main()
