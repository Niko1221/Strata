"""#5605 / #6218: whether a `</think>` right after a quote ends the thinking or is the model quoting its own tag.
- #5605: a quote that CLOSES a sentence (`said "Reply with the number only."</think>2`) does not open a quotation the tag is in: the thinking ends there
  (the answer was kept as reasoning, so it came back empty).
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
