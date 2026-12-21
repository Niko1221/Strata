"""serve/test_reasoning_invoke_dialect.py - Claude's `<invoke name="T">...</invoke>` dialect
(bare, inside `<function_calls>`, or inside `<tool_call>`) emitted inside reasoning without a
preceding `</think>`, when `tool_call_recovery` (`recover=True`) is enabled and tools are declared.

Like #804 and #5804, calls inside reasoning are held in `pending` and only promoted to `tool_call`
events when followed by `</think>`, another call, or a natural stop (`reason in (None, "stop")`).
Prose after the call, code fences / inline code / indented blocks, undeclared tool names, truncated
finishes (`length` / `cancel` / `error`), and `recover=False` all keep the text as reasoning.

    python -m unittest serve.test_reasoning_invoke_dialect -v
"""
from __future__ import annotations

import random
import sys
import unittest
import unittest.mock
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve import frontend  # noqa: E402
from serve.frontend import OutputParser  # noqa: E402

TOOLS = [
    {"name": "edit", "parameters": {"properties": {"path": {"type": "string"}, "edits": {"type": "array"}}}},
    {"name": "bash", "parameters": {"properties": {"command": {"type": "string"}, "timeout": {"type": "integer"}}}},
    {"name": "read", "parameters": {"properties": {"path": {"type": "string"}}}},
    {"name": "ping", "parameters": {"properties": {}}},
]

LIVE_REPRO = (
    "Good. Fix those `out.` to `o.`.\n\n\n"
    '<invoke name="edit">\n'
    '<parameter name="path">/workspace/project/src/track/spline.js</parameter>\n'
    '<parameter name="edits">[{"newText": "    o.curv = lerp(this.curv[i0], this.curv[i1], f);\\n'
    '    o.i0 = i0; o.i1 = i1;\\n    return o;", "oldText": "    out.curv = lerp(this.curv[i0], '
    'this.curv[i1], f);\\n    out.i0 = i0; out.i1 = i1;\\n    return o;"}]</parameter>\n'
    "</invoke>"
)

LIVE_EXPECTED_ARGS = {
    "path": "/workspace/project/src/track/spline.js",
    "edits": [
        {
            "newText": "    o.curv = lerp(this.curv[i0], this.curv[i1], f);\n    o.i0 = i0; o.i1 = i1;\n    return o;",
            "oldText": "    out.curv = lerp(this.curv[i0], this.curv[i1], f);\n    out.i0 = i0; out.i1 = i1;\n    return o;",
        }
    ],
}

INVOKE_BASH = '<invoke name="bash">\n<parameter name="command">ls -la</parameter>\n</invoke>'
INVOKE_READ_A = '<invoke name="read">\n<parameter name="path">a.txt</parameter>\n</invoke>'
INVOKE_READ_B = '<invoke name="read">\n<parameter name="path">b.txt</parameter>\n</invoke>'
INVOKE_PING = '<invoke name="ping">\n</invoke>'
QWEN_READ = "<tool_call>\n<function=read>\n<parameter=path>\nb.txt\n</parameter>\n</function>\n</tool_call>"


def run(text, piece=0, stream_tools=False, recover=True, finish="stop", tools=TOOLS, thinking=True):
    p = OutputParser(thinking=thinking, tools=tools, recover=recover, stream_tools=stream_tools, declared_only=True)
    evs = []
    if piece == -1:
        rnd, i = random.Random(7), 0
        while i < len(text):
            k = rnd.randint(1, 9)
            evs += p.feed(text[i:i + k])
            i += k
    elif piece:
        for i in range(0, len(text), piece):
            evs += p.feed(text[i:i + piece])
    else:
        evs += p.feed(text)
    evs += p.finish(finish)
    return evs, p


def calls(evs):
    return [(e.call.name, e.call.arguments) for e in evs if e.kind == "tool_call"]


def joined(evs, kind):
    return "".join(e.text for e in evs if e.kind == kind)


class ReasoningInvokeDialect(unittest.TestCase):
    def assert_parity(self, text, want_calls, want_reasoning=None, want_content="", **kw):
        seen = set()
        for piece in (0, 1, 3, 7, -1):
            for stream in (False, True):
                with self.subTest(piece=piece, stream=stream):
                    evs, _ = run(text, piece=piece, stream_tools=stream, **kw)
                    got_calls = calls(evs)
                    got_reasoning = joined(evs, "reasoning")
                    got_content = joined(evs, "content")
                    self.assertEqual(got_calls, want_calls)
                    self.assertEqual(got_content, want_content)
                    if want_reasoning is not None:
                        self.assertEqual(got_reasoning, want_reasoning)
                    self.assertFalse([e for e in evs if e.kind in ("tool_start", "tool_args")])
                    seen.add((
                        tuple((n, repr(a)) for n, a in got_calls),
                        got_reasoning,
                        got_content,
                    ))
        self.assertEqual(len(seen), 1, seen)

    def assert_cut_every_byte(self, text, want_calls, want_reasoning=None, want_content="", **kw):
        for cut in range(1, len(text)):
            with self.subTest(cut=cut):
                p = OutputParser(thinking=True, tools=kw.get("tools", TOOLS),
                                 recover=kw.get("recover", True), stream_tools=True, declared_only=True)
                evs = p.feed(text[:cut]) + p.feed(text[cut:]) + p.finish(kw.get("finish", "stop"))
                self.assertEqual(calls(evs), want_calls)
                self.assertEqual(joined(evs, "content"), want_content)
                if want_reasoning is not None:
                    self.assertEqual(joined(evs, "reasoning"), want_reasoning)

    def test_live_repro_bare_invoke_in_reasoning(self):
        self.assert_parity(
            LIVE_REPRO,
            want_calls=[("edit", LIVE_EXPECTED_ARGS)],
            want_reasoning="Good. Fix those `out.` to `o.`.\n\n\n",
        )
        self.assert_cut_every_byte(
            LIVE_REPRO,
            want_calls=[("edit", LIVE_EXPECTED_ARGS)],
            want_reasoning="Good. Fix those `out.` to `o.`.\n\n\n",
        )

    def test_bare_invoke_in_reasoning_followed_by_think_end(self):
        text = "Let me check.\n" + INVOKE_BASH + "\n</think>\n\nDone."
        self.assert_parity(
            text,
            want_calls=[("bash", {"command": "ls -la"})],
            want_reasoning="Let me check.\n",
            want_content="Done.",
        )

    def test_bare_invoke_at_start_of_reasoning(self):
        self.assert_parity(
            INVOKE_BASH,
            want_calls=[("bash", {"command": "ls -la"})],
            want_reasoning="",
        )

    def test_bare_invoke_zero_parameters(self):
        self.assert_parity(
            "Checking.\n" + INVOKE_PING,
            want_calls=[("ping", {})],
            want_reasoning="Checking.\n",
        )

    def test_bare_invoke_with_aliased_tool_name(self):
        text = 'Plan.\n<invoke name="tools.read">\n<parameter name="path">a.txt</parameter>\n</invoke>'
        self.assert_parity(
            text,
            want_calls=[("read", {"path": "a.txt"})],
            want_reasoning="Plan.\n",
        )

    def test_function_calls_wrapper_in_reasoning(self):
        text = "I will list it.\n<function_calls>\n" + INVOKE_BASH + "\n</function_calls>"
        self.assert_parity(
            text,
            want_calls=[("bash", {"command": "ls -la"})],
            want_reasoning="I will list it.\n",
        )
        self.assert_cut_every_byte(
            text,
            want_calls=[("bash", {"command": "ls -la"})],
            want_reasoning="I will list it.\n",
        )

    def test_function_calls_wrapper_followed_by_think_end(self):
        text = "Plan.\n<function_calls>\n" + INVOKE_BASH + "\n</function_calls>\n</think>\n\nAnswer."
        self.assert_parity(
            text,
            want_calls=[("bash", {"command": "ls -la"})],
            want_reasoning="Plan.\n",
            want_content="Answer.",
        )

    def test_function_calls_wrapper_omitted_closer(self):
        for suffix, want_content in (("", ""), ("\n</think>\n\nDone.", "Done.")):
            text = "Plan.\n<function_calls>\n" + INVOKE_BASH + suffix
            self.assert_parity(
                text,
                want_calls=[("bash", {"command": "ls -la"})],
                want_reasoning="Plan.\n",
                want_content=want_content,
            )

    def test_function_calls_multiple_invokes_in_one_wrapper(self):
        text = "Plan.\n<function_calls>\n" + INVOKE_READ_A + "\n" + INVOKE_READ_B + "\n</function_calls>"
        want = [("read", {"path": "a.txt"}), ("read", {"path": "b.txt"})]
        self.assert_parity(text, want_calls=want, want_reasoning="Plan.\n")
        self.assert_cut_every_byte(text, want_calls=want, want_reasoning="Plan.\n")

    def test_tool_call_wrapped_invoke_in_reasoning(self):
        for suffix, want_content in (
            ("\n</tool_call>", ""),
            ("\n</tool_call>\n</think>\n\nDone.", "Done."),
            ("", ""),
            ("\n</think>\n\nDone.", "Done."),
        ):
            text = "Plan.\n<tool_call>\n" + INVOKE_BASH + suffix
            self.assert_parity(
                text,
                want_calls=[("bash", {"command": "ls -la"})],
                want_reasoning="Plan.\n",
                want_content=want_content,
            )
            self.assert_cut_every_byte(
                text,
                want_calls=[("bash", {"command": "ls -la"})],
                want_reasoning="Plan.\n",
                want_content=want_content,
            )

    def test_tool_call_invoke_value_holding_closing_tags(self):
        val = 'echo "</parameter> and </invoke> and </tool_call> and </function_calls>"'
        text = (
            "Plan.\n<tool_call>\n<invoke name=\"bash\">\n"
            f'<parameter name="command">{val}</parameter>\n'
            "</invoke>\n</tool_call>"
        )
        self.assert_parity(
            text,
            want_calls=[("bash", {"command": val})],
            want_reasoning="Plan.\n",
        )

    def test_multiple_consecutive_calls_in_reasoning(self):
        cases = [
            "Plan.\n" + INVOKE_READ_A + "\n\n" + INVOKE_READ_B,
            "Plan.\n" + INVOKE_READ_A + "\n" + QWEN_READ,
            "Plan.\n" + QWEN_READ.replace("b.txt", "a.txt") + "\n" + INVOKE_READ_B,
            ("Plan.\n<function_calls>\n" + INVOKE_READ_A + "\n</function_calls>\n"
             "<function_calls>\n" + INVOKE_READ_B + "\n</function_calls>"),
            ("Plan.\n<tool_call>\n" + INVOKE_READ_A + "\n"
             "<tool_call>\n" + INVOKE_READ_B + "\n</tool_call>"),
        ]
        want = [("read", {"path": "a.txt"}), ("read", {"path": "b.txt"})]
        for text in cases:
            self.assert_parity(text, want_calls=want, want_reasoning="Plan.\n")

    def test_prose_after_invoke_keeps_it_as_reasoning(self):
        cases = [
            "Plan.\n" + INVOKE_BASH + "\nWait, let me check first.\n</think>\n\nok",
            "Plan.\n<function_calls>\n" + INVOKE_BASH + "\n</function_calls>\nActually no.\n</think>\n\nok",
            "Plan.\n<function_calls>\n" + INVOKE_READ_A + "\n" + INVOKE_READ_B + "\n</function_calls>\nNever mind.\n</think>\n\nok",
            "Plan.\n<tool_call>\n" + INVOKE_BASH + "\n</tool_call>\nWait, let me check.\n</think>\n\nok",
            "Plan.\n<tool_call>\n" + INVOKE_BASH + "\nWait, let me check.\n</think>\n\nok",
        ]
        for text in cases:
            want_reasoning, want_content = text.split("</think>\n\n", 1)
            self.assert_parity(text, want_calls=[], want_reasoning=want_reasoning, want_content=want_content)

    def test_draft_invoke_then_prose_then_final_invoke(self):
        text = "First idea:\n" + INVOKE_READ_A + "\nNo, read b instead.\n" + INVOKE_READ_B
        self.assert_parity(
            text,
            want_calls=[("read", {"path": "b.txt"})],
            want_reasoning="First idea:\n" + INVOKE_READ_A + "\nNo, read b instead.\n",
        )

    def test_quoted_fenced_indented_and_midsentence_stay_reasoning(self):
        cases = [
            "Example:\n```\n" + INVOKE_BASH + "\n```\n</think>\n\nok",
            "Example:\n```xml\n<function_calls>\n" + INVOKE_BASH + "\n</function_calls>\n```\n</think>\n\nok",
            "Example:\n~~~\n" + INVOKE_BASH + "\n~~~\n</think>\n\nok",
            "Use `" + INVOKE_BASH + "` like this.\n</think>\n\nok",
            "Use `\n" + INVOKE_BASH + "\n`\n</think>\n\nok",
            "Example:\n\n    <invoke name=\"bash\">\n    <parameter name=\"command\">ls</parameter>\n    </invoke>\n</think>\n\nok",
            "Mid-sentence " + INVOKE_BASH + "\n</think>\n\nok",
            "Mid-sentence <function_calls>\n" + INVOKE_BASH + "\n</function_calls>\n</think>\n\nok",
            'Write <invoke name="bash"> to call it.\n</think>\n\nok',
            'Plan.\n<invoke name="undeclared">\n<parameter name="x">1</parameter>\n</invoke>\n</think>\n\nok',
            'Plan.\n<function_calls>\n<invoke name="undeclared">\n<parameter name="x">1</parameter>\n</invoke>\n</function_calls>\n</think>\n\nok',
            'Plan.\n<tool_call>\n<invoke name="undeclared">\n<parameter name="x">1</parameter>\n</invoke>\n</tool_call>\n</think>\n\nok',
        ]
        for text in cases:
            want_reasoning, want_content = text.split("</think>\n\n", 1)
            self.assert_parity(text, want_calls=[], want_reasoning=want_reasoning, want_content=want_content)

    def test_truncated_finish_keeps_call_as_reasoning(self):
        cases = [
            LIVE_REPRO,
            "Plan.\n<function_calls>\n" + INVOKE_BASH + "\n</function_calls>",
            "Plan.\n<function_calls>\n" + INVOKE_BASH,
            "Plan.\n<tool_call>\n" + INVOKE_BASH + "\n</tool_call>",
            "Plan.\n<tool_call>\n" + INVOKE_BASH,
        ]
        for text in cases:
            for finish in ("length", "cancel", "error"):
                self.assert_parity(text, want_calls=[], want_reasoning=text, finish=finish)
            evs, p = run(text, finish="length")
            self.assertEqual((p.rescued, p.refused), (0, 1))
            evs, p = run(text, finish="stop")
            self.assertEqual((p.rescued, p.refused), (1, 0))

    def test_unclosed_invoke_or_think_end_inside_invoke_stays_reasoning(self):
        cases = [
            ('Plan.\n<invoke name="bash">\n<parameter name="command">ls', ""),
            ('Plan.\n<invoke name="bash">', ""),
            ('Plan.\n<function_calls>\n<invoke name="bash">\n<parameter name="command">ls', ""),
            ('Plan.\n<tool_call>\n<invoke name="bash">\n<parameter name="command">ls', ""),
            ('Plan.\n<invoke name="bash">\n<parameter name="command">ls\n</think>\n\nAnswer.', "Answer."),
            ('Plan.\n<function_calls>\n<invoke name="bash">\n</think>\n\nAnswer.', "Answer."),
        ]
        for text, want_content in cases:
            want_reasoning = text.split("</think>\n\n", 1)[0] if want_content else text
            self.assert_parity(text, want_calls=[], want_reasoning=want_reasoning, want_content=want_content)

    def test_rcall_max_releases_unclosed_invoke(self):
        text = 'Plan.\n<invoke name="bash">\n' + ("thinking " * 200) + "</think>\n\nDone."
        with unittest.mock.patch.object(frontend, "RCALL_MAX", 200):
            evs, _ = run(text, piece=50)
        self.assertEqual(calls(evs), [])
        self.assertEqual(joined(evs, "reasoning"), text.split("</think>")[0])
        self.assertEqual(joined(evs, "content"), "Done.")

    def test_recovery_off_leaves_invoke_in_reasoning_unchanged(self):
        cases = [
            LIVE_REPRO,
            "Plan.\n<function_calls>\n" + INVOKE_BASH + "\n</function_calls>",
            "Plan.\n<tool_call>\n" + INVOKE_BASH + "\n</tool_call>",
            "Plan.\n<tool_call>\n" + INVOKE_BASH,
        ]
        for text in cases:
            self.assert_parity(text, want_calls=[], want_reasoning=text, recover=False)

    def test_no_tools_declared_leaves_invoke_as_reasoning(self):
        for tools in (None, []):
            self.assert_parity(LIVE_REPRO, want_calls=[], want_reasoning=LIVE_REPRO, tools=tools)


if __name__ == "__main__":
    unittest.main()
