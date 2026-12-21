"""PR #10138 fork #87 (a): tool-call string values that look like other types ("123", "null", "true") must stay strings under a ["string", "null"] or any other schema, in streaming and non-streaming
parsing; numbers, booleans, null and nested values keep their types.  The arguments are the exact json-decoded object the model wrote (nemochonk_dialect writes them as `<arguments>{json}</arguments>`)."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

TERMINAL = Path(__file__).resolve().parents[1]
if str(TERMINAL) not in sys.path:
    sys.path.insert(0, str(TERMINAL))

from serve.frontend import NemochonkOutputParser  # noqa: E402

ARGS = '{"a": "123", "b": "null", "c": "true", "d": 123, "e": null, "f": true, "g": "1.50", "h": ["1", 2, null], "i": {"j": "false", "k": 0}, "l": ""}'
EXPECT = {"a": "123", "b": "null", "c": "true", "d": 123, "e": None, "f": True, "g": "1.50", "h": ["1", 2, None], "i": {"j": "false", "k": 0}, "l": ""}


def tools(kind):
    t = {"a": {"type": ["string", "null"]}, "b": {"type": ["string", "null"]}, "c": {"type": ["string", "null"]}, "d": {"type": ["integer", "null"]}, "e": {"type": ["string", "null"]},
         "f": {"type": "boolean"}, "g": {"type": ["string", "number"]}, "h": {"type": "array"}, "i": {"type": "object"}, "l": {"type": ["string", "null"]}}
    if kind == "bare":
        t = {}
    return [{"name": "f", "parameters": {"type": "object", "properties": t}}]


def run(text, *, stream, size, kind):
    p = NemochonkOutputParser(thinking=True, tools=tools(kind), stream_tools=stream, recover=False)
    events = []
    for i in range(0, len(text), size):
        events += p.feed(text[i:i + size])
    events += p.finish("stop")
    return [e.call for e in events if e.kind == "tool_call"]


class TypedArguments(unittest.TestCase):
    def test_the_json_types_survive_in_every_mode(self):
        text = f"[TOOL_CALLS]f[ARGS]{ARGS}"
        for kind in ("typed", "bare"):                       # a schema that names string|null / integer / ..., and a tool whose schema says nothing
            for stream in (False, True):
                for size in (1, 5, 1000):
                    calls = run(text, stream=stream, size=size, kind=kind)
                    self.assertEqual(len(calls), 1, (kind, stream, size))
                    self.assertEqual(calls[0].arguments, EXPECT, (kind, stream, size))
                    for k in ("a", "b", "c", "g", "l"):
                        self.assertIsInstance(calls[0].arguments[k], str, (kind, stream, size, k))
                    self.assertIsNone(calls[0].arguments["e"])
                    self.assertIs(calls[0].arguments["f"], True)

    def test_parallel_calls_keep_their_own_types(self):
        text = '[TOOL_CALLS]f[ARGS]{"a": "123"}[TOOL_CALLS]f[ARGS]{"a": 123}'
        for stream in (False, True):
            calls = run(text, stream=stream, size=3, kind="typed")
            self.assertEqual([c.arguments for c in calls], [{"a": "123"}, {"a": 123}], stream)


if __name__ == "__main__":
    unittest.main()
