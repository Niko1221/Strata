"""serve/test_tool_name_stutter.py - #7403: a low-bit quant's stutter in `<function=NAME>` resolves to the declared tool.

A model on a low-bit quantization (Qwen3.8-Flash-Next IQ3_S) writes a declared tool's name with one stray character:
`<function=bash,>`, a doubled leading letter `<function=ggrep_text>` (declared `grep_text`), or a `p_` prefix
`<function=p_present_files>` (declared `present_files`).  With recover on, the call resolves to that declared tool, in
the whole-body and the streaming path.  A name that is not declared is still not a call.

    python -m unittest serve.test_tool_name_stutter -v
"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from serve.frontend import OutputParser  # noqa: E402

BASH = {"name": "bash", "parameters": {"properties": {"command": {"type": "string"}}}}
GREP = {"name": "grep_text", "parameters": {"properties": {"pattern": {"type": "string"}}}}
PRESENT = {"name": "present_files", "parameters": {"properties": {"paths": {"type": "string"}}}}
TOOLS = [BASH, GREP, PRESENT]


def call(name, arg_name="command", value="echo ok"):
    return ("<tool_call>\n<function=%s>\n<parameter=%s>%s</parameter>\n</function>\n</tool_call>"
            % (name, arg_name, value))


def run(text, stream_tools=False, recover=True, step=3):
    p = OutputParser(thinking=False, tools=list(TOOLS), stream_tools=stream_tools, recover=recover)
    evs = []
    for i in range(0, len(text), step):
        evs += p.feed(text[i:i + step])
    evs += p.finish("stop")
    return evs


def calls(evs):
    return [(e.call.name, e.call.arguments) for e in evs if e.kind == "tool_call"]


def text(evs):
    return "".join(e.text or "" for e in evs if e.kind in ("content", "reasoning"))


class Stutter(unittest.TestCase):
    def test_stutter_resolves_to_the_declared_tool(self):
        cases = [
            ("bash,", "bash", "command", "echo ok"),          # trailing punctuation
            ("bash;", "bash", "command", "echo ok"),
            ("bash=command", "bash", "command", "echo ok"),   # accidental `=param`
            ("ggrep_text", "grep_text", "pattern", "x"),      # doubled leading letter
            ("p_present_files", "present_files", "paths", "a"),  # single letter + underscore prefix
        ]
        for raw, name, arg, value in cases:
            body = call(raw, arg, value)
            for stream in (False, True):
                for step in (1, 3, 1000):
                    with self.subTest(raw=raw, stream=stream, step=step):
                        evs = run(body, stream, True, step)
                        self.assertEqual(calls(evs), [(name, {arg: value})])
                        self.assertEqual(text(evs).strip(), "")

    def test_an_undeclared_name_is_never_invented(self):
        for raw in ("ggrep_bash", "x_bash", "bash_extra", "undeclared"):
            body = call(raw)
            for stream in (False, True):
                with self.subTest(raw=raw, stream=stream):
                    evs = run(body, stream, True)
                    self.assertEqual(calls(evs), [])
                    self.assertIn("<tool_call>", text(evs))

    def test_stutter_needs_recovery(self):
        body = call("ggrep_text", "pattern", "x")
        for stream in (False, True):
            with self.subTest(stream=stream):
                evs = run(body, stream, recover=False)
                self.assertEqual(calls(evs), [])
                self.assertIn("<tool_call>", text(evs))


if __name__ == "__main__":
    unittest.main()
