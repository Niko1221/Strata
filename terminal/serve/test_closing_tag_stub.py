"""A reply that ends on the first characters of a closing tag does not show them as text.

Observed with Qwen4-35B-A3B through OpenCode (2026-12-08): after two calls a reply ended on "\\n</". The parser held it
as a possible tag and flushed it at the end as the answer's last text, so the chat showed a lone "</".

    python -m unittest serve.test_closing_tag_stub -v
"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from serve.frontend import OutputParser  # noqa: E402

TOOLS = [{"name": "grep", "parameters": {"type": "object", "properties": {"pattern": {"type": "string"}}}}]
CALL = "<tool_call>\n<function=grep>\n<parameter=pattern>\nfoo\n</parameter>\n</function>\n</tool_call>"


def run(text, thinking=False, step=1):
    p = OutputParser(thinking=thinking, tools=TOOLS, stream_tools=True)
    evs = []
    for k in range(0, len(text), step):
        evs += p.feed(text[k:k + step])
    evs += p.finish("stop")
    return (sum(e.kind == "tool_call" for e in evs),
            "".join(e.text or "" for e in evs if e.kind == "content"))


class ClosingTagStub(unittest.TestCase):
    def test_a_stub_after_the_calls_is_dropped(self):
        for tail in ("\n</", "</", "\n</tool", "\n</tool_call", "\n</function", "\n</param", "\n</thi"):
            for thinking in (False, True):
                for step in (1, 3, 1000):
                    if tail == "\n</thi" and not thinking:
                        continue                  # with no thinking a `</think>` is the answer's text, not held (below)
                    with self.subTest(tail=tail, thinking=thinking, step=step):
                        text = ("plan</think>\n\n" if thinking else "") + CALL + "\n" + CALL + tail
                        self.assertEqual(run(text, thinking, step), (2, ""))

    def test_a_stub_after_answer_text_is_dropped_but_the_text_stays(self):
        self.assertEqual(run("Here is the plan.\n</"), (0, "Here is the plan."))

    def test_real_text_is_kept(self):
        self.assertEqual(run(CALL + "\nDone."), (1, "Done."))
        self.assertEqual(run("Use a < b"), (0, "Use a < b"))
        self.assertEqual(run("the tag is <b"), (0, "the tag is <b"))
        self.assertEqual(run("x <"), (0, "x <"))          # a lone "<" is not a closing tag's start: kept

    def test_with_no_thinking_a_think_tag_is_not_held(self):
        """With thinking off a `</think>` is text (THINK_END is held only after thinking): it streams as it comes."""
        p = OutputParser(thinking=False, tools=TOOLS, stream_tools=True)
        sent = "".join(e.text or "" for c in "</thi" for e in p.feed(c) if e.kind == "content")
        self.assertEqual(sent, "</thi")

    def test_a_whole_closing_tag_written_as_text_is_unchanged(self):
        count, text = run("Close it with </div>")
        self.assertEqual((count, text), (0, "Close it with </div>"))


if __name__ == "__main__":
    unittest.main()
