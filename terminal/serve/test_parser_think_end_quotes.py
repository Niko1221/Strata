"""#5605 / #6218: whether a `</think>` right after a quote ends the thinking or is the model quoting its own tag.
- #5605: a quote that CLOSES a sentence (`said "Reply with the number only."</think>2`) does not open a quotation the tag is in: the thinking ends there
  (the answer was kept as reasoning, so it came back empty).  The same holds when the answer opens with that quote: Qwen4 ended
  `KEY = "x"` and answered `"x"`, and closed a code fence right before the tag and opened one after it.  #8084: a backtick that
  closes the line's inline code (`` `f();` ``) or a fence ends the thinking too.
- #6218: a tag on its own line inside a backtick span the model opened and closes after it (`the marker `, line break, tag, line break, backtick) is quoted.
- a quoted string the thinking opened on its line quotes the tag however far the opening quote sits (a quoted test string); a backtick alone is no such sign.
- the pinned cases stay: `returns "</think>\\n\\n2"`, `` `</think>` ``, `'</think>'`, `("</think>...` are quotes; `plan</think>answer` and a tag followed by a line break end it.

    python -m unittest serve.test_parser_think_end_quotes
"""
import unittest

from serve.frontend import OutputParser

END = "</" + "think>"


def split(text, step):
    p = OutputParser(thinking=True)
    ev = []
    for k in range(0, max(len(text), 1), step):
        ev += p.feed(text[k:k + step])
    ev += p.finish()
    return {kind: "".join(e.text for e in ev if e.kind == kind) for kind in ("reasoning", "content")}


class ThinkEndQuotes(unittest.TestCase):
    def check(self, text, reasoning, content):
        for step in (1, 2, 7, 100000):
            self.assertEqual(split(text, step), {"reasoning": reasoning, "content": content}, (text, step))

    def test_a_closing_quote_before_the_end_5605(self):
        self.check('The user said "Reply with the number only."' + END + "2", 'The user said "Reply with the number only."', "2")
        self.check("It is `x`" + END + "answer", "It is `x`", "answer")
        self.check("she said 'go.'" + END + "ok", "she said 'go.'", "ok")

    def test_an_answer_that_opens_with_the_quote_the_reasoning_closed(self):
        self.check('KEY = "_strata_keep_ckpt"' + END + '"_strata_keep_ckpt"', 'KEY = "_strata_keep_ckpt"', '"_strata_keep_ckpt"')
        self.check("It is `x`" + END + "`x`", "It is `x`", "`x`")
        code = "```python\ndef f():\n    return 1\n```"
        self.check(code + END + "```python\ndef f(): pass\n```", code, "```python\ndef f(): pass\n```")
        self.check("use ``" + END + "`` here\n" + END + "\n\nok", "use ``" + END + "`` here\n", "ok")
        # the value ends in `:` or `=`, which before a quote would mean an opening one: the line's second quote closes
        self.check('HEADER = "x-billing-header:"' + END + "`x-billing-header:`", 'HEADER = "x-billing-header:"', "`x-billing-header:`")
        self.check('START = "<parameter="' + END + '"<parameter="', 'START = "<parameter="', '"<parameter="')

    def test_a_backtick_that_closes_inline_code_or_a_fence_8084(self):
        self.check("delete `this.sound.tearOff();`" + END + "now `GameEngine`", "delete `this.sound.tearOff();`", "now `GameEngine`")
        code = "```js\nf();\n```"
        self.check(code + END + "`onModalAction` gets a branch", code, "`onModalAction` gets a branch")
        # a stray backtick earlier on the line does not turn the one that quotes the tag into a closing one
        self.check("use `run then `" + END + "` and on\n" + END + "\n\nok", "use `run then `" + END + "` and on\n", "ok")

    def test_the_end_after_a_quote_and_a_line_break_still_ends(self):
        self.check('she said "yes"' + END + "\n\nanswer", 'she said "yes"', "answer")

    def test_an_opening_quote_before_the_tag_is_still_a_quote(self):
        for before in ('it returns "', "split it on '", "call `", 'text = ("'):
            text = "plan " + before + END + 'x" and on\n' + END + "\n\nanswer"
            self.check(text, "plan " + before + END + 'x" and on\n', "answer")

    def test_the_tag_on_its_own_line_inside_a_backtick_span_6218(self):
        self.check("the marker `\n" + END + "\n\n` appears once\n" + END + "\n\nanswer", "the marker `\n" + END + "\n\n` appears once\n", "answer")

    def test_a_backtick_answer_after_a_real_end_is_not_taken_for_a_quote(self):
        self.check("used `x`\n" + END + "\n\n`code` block", "used `x`\n", "`code` block")
        self.check("plan\n" + END + "\n\n`code` block", "plan\n", "`code` block")

    def test_a_closed_code_fence_glued_to_the_tag_ends_the_thinking_empty0229(self):
        """GSQ-RCO-IQ3_XXS writes a draft code block in the thinking and ends it with the fence and the tag in one piece; the answer follows at once.  The pair rule
        took the tag for a quote between two backtick runs: the whole turn stayed reasoning and the reply was empty (16 of 60)."""
        fence = "`" * 3
        draft = fence + "python\ndef f(n):\n    return n > 1\n" + fence
        answer = fence + "python\ndef f(n):\n    return n > 1\n" + fence
        self.check(draft + END + answer, draft, answer)
        self.check("Simple.\n" + draft + END + "\n\n" + answer, "Simple.\n" + draft, answer)
        self.check(draft + END + "x", draft, "x")
        self.check("code: " + fence + END + "ok", "code: " + fence, "ok")

    def test_a_fence_glued_tag_at_the_end_of_the_turn_is_still_the_end(self):
        fence = "`" * 3
        self.check(fence + "python\nx\n" + fence + END, fence + "python\nx\n" + fence, "")

    def check_every_split(self, text, reasoning, content):
        """The text fed in two pieces cut at every position (the tag and the fence cut in the middle included), and one character at a time."""
        want = {"reasoning": reasoning, "content": content}
        for k in range(len(text) + 1):
            p = OutputParser(thinking=True)
            ev = p.feed(text[:k]) + p.feed(text[k:]) + p.finish()
            got = {kind: "".join(e.text for e in ev if e.kind == kind) for kind in ("reasoning", "content")}
            self.assertEqual(got, want, (text, k))

    def test_the_fence_forms_at_every_split_empty0229(self):
        f3, f4 = "`" * 3, "`" * 4
        body = "python\ndef f(n):\n    return n > 1\n"
        for text, reasoning, content in (
                (f3 + body + f3 + END + f3 + body + f3, f3 + body + f3, f3 + body + f3),                 # the form of the 16 empty turns
                (f3 + body + f3 + END + "\n\n" + f3 + body + f3, f3 + body + f3, f3 + body + f3),
                (f3 + body + f3 + "\n" + END + "\n" + f3 + body + f3, f3 + body + f3 + "\n", f3 + body + f3),     # on its own line: always ended it
                (f3 + body + f4 + END + "ok", f3 + body + f4, "ok"),                                       # four backticks
                ("x " + f3 + END + "ok", "x " + f3, "ok")):
            with self.subTest(text=text[:30]):
                self.check_every_split(text, reasoning, content)
                self.check(text, reasoning, content)

    def test_a_prose_quote_of_the_tag_stays_reasoning_empty0229(self):
        quote = "the closing tag `" + END + "` ends the thinking"
        for tail in ("", " and I keep going.\n"):
            text = quote + tail + END + "\n\nanswer"
            with self.subTest(tail=tail):
                self.check_every_split(text, quote + tail, "answer")
                self.check(text, quote + tail, "answer")

    def test_one_backtick_before_the_tag_is_still_a_quote(self):
        text = "plan call `" + END + "x` and on\n" + END + "\n\nanswer"
        self.check(text, "plan call `" + END + "x` and on\n", "answer")

    def test_no_quote_at_all(self):
        self.check("plan" + END + "answer", "plan", "answer")
        self.check("Simple.\n" + END + "\n\n2", "Simple.\n", "2")

    # PR #10195 (AMV007): a call glued to the tag after a closing backtick
    CALL = "<tool_call>\n<function=edit>\n<parameter=filePath>\nf.js\n</parameter>\n</function>\n</tool_call>"
    TOOLS = [{"name": "edit", "parameters": {"properties": {"filePath": {"type": "string"}}}}]

    def run_calls(self, text, step, tools=None, recover=True):
        p = OutputParser(thinking=True, tools=self.TOOLS if tools is None else tools, stream_tools=True, recover=recover)
        ev = []
        for k in range(0, len(text), step):
            ev += p.feed(text[k:k + step])
        ev += p.finish("stop")
        return ev, p

    def test_a_call_glued_to_the_tag_after_a_backtick_ends_the_thinking(self):
        """The model ended its reasoning with an inline code span and put the call straight after the tag on the same
        line: ``plan `var p = fract(uv) * TAU - 250.0;`</think><tool_call>...``; the heuristic took the tag for a quote
        and both edits stayed in the reasoning, so the turn ended with no tool calls at all.  (The PR's own test, unchanged.)"""
        call = self.CALL
        tools = self.TOOLS
        text = "plan `var p = fract(uv) * TAU - 250.0;`" + END + call + call
        for step in (1, 2, 7, 100000):
            p = OutputParser(thinking=True, tools=tools, stream_tools=True, recover=True)
            ev = []
            for k in range(0, len(text), step):
                ev += p.feed(text[k:k + step])
            ev += p.finish("stop")
            self.assertEqual([e.call.name for e in ev if e.kind == "tool_call"], ["edit", "edit"], step)
            self.assertEqual("".join(e.text for e in ev if e.kind == "reasoning"),
                             "plan `var p = fract(uv) * TAU - 250.0;`", step)
            self.assertEqual((p.rescued, p.refused), (0, 0), step)

    def test_the_glued_call_after_other_quotes_and_without_recovery(self):
        for before in ('She said "go."', "it is 'x'", "a `b`", "the `x = 1;`"):
            text = "plan " + before + END + self.CALL
            for step in (1, 2, 7, 100000):
                for recover in (True, False):
                    ev, _ = self.run_calls(text, step, recover=recover)
                    self.assertEqual([e.call.name for e in ev if e.kind == "tool_call"], ["edit"], (before, step, recover))
                    self.assertEqual("".join(e.text for e in ev if e.kind == "reasoning"), "plan " + before, (before, step))

    def test_the_glued_call_after_a_code_fence(self):
        text = "draft:\n```js\nvar p = 1;\n```" + END + self.CALL
        for step in (1, 2, 7, 100000):
            ev, _ = self.run_calls(text, step)
            self.assertEqual([e.call.name for e in ev if e.kind == "tool_call"], ["edit"], step)

    def test_a_quoted_tag_before_a_tool_call_tag_that_is_text_stays_a_quote(self):
        # the tag after an opening quote and a `<tool_call>` that no call follows: a quotation of the model's own format, as before the PR
        text = 'the model writes "' + END + '<tool_call>" and then a block\n' + END + "\n\nanswer"
        for step in (1, 2, 7, 100000):
            ev, _ = self.run_calls(text, step)
            self.assertEqual([e.kind for e in ev if e.kind == "tool_call"], [], step)
            self.assertEqual("".join(e.text for e in ev if e.kind == "content"), "answer", step)

    def test_a_partial_opener_after_the_tag_is_held_until_it_is_known(self):
        # the text ends inside `<tool_ca` after a quote: no event for it before the next characters; at the end it is the reasoning text it was
        p = OutputParser(thinking=True, tools=self.TOOLS, recover=True)
        ev = p.feed("plan `x`" + END + "<tool_ca")
        self.assertEqual("".join(e.text for e in ev if e.kind == "reasoning"), "plan `x`")
        self.assertEqual("".join(e.text for e in ev if e.kind == "content"), "")

    def test_without_declared_tools_nothing_changes(self):
        # An opening quote before `</think><tool_call>` without declared tools stays quoted (#10195 gate);
        # a closed inline code span (`` `x;` ``) before `</think>` ends the thinking (#8249 / #8084).
        text = "plan `" + END + "<tool_call>"
        for step in (1, 7, 100000):
            self.assertEqual(split(text, step), {"reasoning": "plan `" + END + "<tool_call>", "content": ""}, step)

    def test_fenced_code_block_right_after_think_end_never_swallowed_0238(self):
        """All 4 repro cases from BUG-QWEN4-THINKING-MODE-SWITCH.md: thinking -> fenced code block must close reasoning."""
        f3 = "`" * 3
        code = f3 + "python\ndef f(): pass\n" + f3
        # Case 1: stray odd backtick on prior thinking line + </think> + newline + ```python
        self.check("Note: check `foo\n" + END + "\n" + code, "Note: check `foo\n", code)
        # Case 2a: space before closing backtick + </think>```python
        self.check("Use `foo `" + END + code, "Use `foo `", code)
        # Case 2b: double-backtick inline code + </think>```python (and prose)
        self.check("Use `` `foo` ``" + END + code, "Use `` `foo` ``", code)
        self.check("Use `` `foo` ``" + END + "Answer.", "Use `` `foo` ``", "Answer.")
        # Case 3: unclosed code fence in thinking + inline backtick ending in ':' + </think>```python
        self.check(f3 + "python\n# note `a:`" + END + code, f3 + "python\n# note `a:`", code)
        # Case 4: unclosed quote before </think> followed by ```python code fence
        self.check('Output: "' + END + code, 'Output: "', code)
        for text, reasoning, content in (
            ("Note: check `foo\n" + END + "\n" + code, "Note: check `foo\n", code),
            ("Use `foo `" + END + code, "Use `foo `", code),
            ("Use `` `foo` ``" + END + code, "Use `` `foo` ``", code),
            (f3 + "python\n# note `a:`" + END + code, f3 + "python\n# note `a:`", code),
            ('Output: "' + END + code, 'Output: "', code),
        ):
            with self.subTest(case=text[:25]):
                self.check_every_split(text, reasoning, content)

    def test_qwen4_special_think_end_token_fast_path_0238(self):
        """Dedicated special </think> token (Qwen4 248069) closes reasoning immediately via feed_token(is_special=True),
        while non-special literal quoted text tokens still stay inside reasoning."""
        p = OutputParser(thinking=True)
        ev = []
        # Literal quoted </think> emitted as ordinary text (is_special=False): stays in reasoning
        ev += p.feed_token('Quote: "', is_special=False)
        ev += p.feed_token(END, is_special=False)
        ev += p.feed_token('" and draft `foo', is_special=False)
        self.assertEqual(p.state, "reasoning")
        # Real Qwen4 special token 248069 (is_special=True): closes reasoning even right after ` or "
        ev += p.feed_token(END, is_special=True)
        self.assertEqual(p.state, "content")
        ev += p.feed_token("```python\nprint(1)\n```", is_special=False)
        ev += p.finish()
        reasoning = "".join(e.text for e in ev if e.kind == "reasoning")
        content = "".join(e.text for e in ev if e.kind == "content")
        self.assertEqual(reasoning, 'Quote: "' + END + '" and draft `foo')
        self.assertEqual(content, "```python\nprint(1)\n```")
    def test_a_tag_far_from_the_quote_that_opened_its_line_is_a_mention(self):
        # a thinking that works on the parser writes quoted test strings: the tag inside one is the model writing about
        # it, however far the opening quote sits; the real end is the tag on a line with no quote open
        quoted = ('Test B2b earlier: "plan\\n<tool_call>\\nand then write the name\\n' + END +
                  '\\n\\nanswer" -> in Strata, output resumed at the close, so yes, held.\n\n')
        self.check(quoted + "the real end follows\n" + END + "\n\nanswer",
                   quoted + "the real end follows\n", "answer")

    def test_a_quote_closed_on_its_line_is_still_a_real_end(self):
        # the quotes pair up on the line, so the tag is the thinking's own end
        self.check('he said "yes" then' + END + "\n\nanswer", 'he said "yes" then', "answer")

    def test_a_tag_at_the_end_of_a_line_is_the_real_end(self):
        # the thinking's own close written at the end of a line: a quote or an apostrophe on that line is no sign that
        # the tag is inside a string, or every turn whose last thought line holds "what's" would lose its answer
        for thought in ("Let me check what's there.", 'He said "hello', "It's done, isn't it."):
            self.check(thought + END + "\n\nanswer", thought, "answer")

    def test_a_backtick_alone_is_no_such_sign(self):
        # a real close often follows a stray backtick, and a line of only backticks is a fence: only a quote of a
        # quoted string holds the tag
        self.check("the flag `\n" + END + "\n\nanswer", "the flag `\n", "answer")
        self.check("a fence:\n" + "`" * 3 + END + "\n\nanswer", "a fence:\n" + "`" * 3, "answer")


class LineScope(unittest.TestCase):
    """The quote a tag is judged by is the one on its line: nothing carries across a newline."""

    CALL = "<tool_call>\n<function=read>\n<parameter=path>a.txt\n</parameter>\n</function>\n</tool_call>"
    TOOLS = [{"name": "read", "parameters": {"properties": {"path": {"type": "string"}}}}]

    def calls(self, text):
        p = OutputParser(thinking=True, tools=self.TOOLS, stream_tools=True)
        evs = p.feed(text) + p.finish()
        return [e.call.name for e in evs if e.kind == "tool_call"]

    def test_a_quote_left_open_earlier_neither_hides_a_call_nor_makes_one(self):
        # a quote left open on an earlier line is no state: the call at the start of a later line is a call
        self.assertEqual(self.calls('a thought with an open quote: " here\nthe next line is clean\n' + self.CALL),
                         ["read"])

    def test_a_call_followed_by_prose_in_the_reasoning_is_text(self):
        # the opener starts a line inside a string written across lines, and prose follows it: the pending rule decides
        # by what the turn shows, so it stays reasoning text (a line-local quote test would not see it either)
        self.assertEqual(self.calls('a quoted example: "plan\n' + self.CALL + '\nend of the quote"\n'), [])
        # the same call with nothing after it but the end of the turn is an act, and is delivered
        self.assertEqual(self.calls('a quoted example: "plan\n' + self.CALL), ["read"])

    def test_a_call_mid_line_inside_the_string_stays_text(self):
        self.assertEqual(self.calls('a quoted example: "plan ' + self.CALL + ' end"\n'), [])


if __name__ == "__main__":
    unittest.main()
