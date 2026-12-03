"""STR-B003-A: a literal think closer inside a Markdown fence is reasoning."""

import json
import threading
import unittest
from unittest.mock import patch

from serve import hytk
from serve.frontend import Hy4OutputParser, OutputParser
from serve.server import Service, openai_chunks, openai_collect
from serve.test_reasoning_loop_recovery import RecordingEngine, Tokenizer


END = "</think>"
THOUGHT = "Checking the label.\n"
ANSWER = "Recording labels."
NAME = "record_label"
TOOLS = [{
    "name": NAME,
    "parameters": {
        "type": "object",
        "properties": {
            "label": {"type": "string"},
            "count": {"type": "integer"},
            "enabled": {"type": "boolean"},
        },
        "required": ["label", "count", "enabled"],
    },
}]


def call_markup(label, count, enabled):
    return (
        f"<tool_call>\n<function={NAME}>\n"
        f"<parameter=label>{label}</parameter>\n"
        f"<parameter=count>{count}</parameter>\n"
        f"<parameter=enabled>{json.dumps(enabled)}</parameter>\n"
        "</function>\n</tool_call>"
    )


FIRST = call_markup("blue", 2, True)
SECOND = call_markup("green", 0, False)
EXPECTED = [
    (NAME, {"label": "blue", "count": 2, "enabled": True}),
    (NAME, {"label": "green", "count": 0, "enabled": False}),
]


def fenced_thought(fence, end=END):
    return f"{THOUGHT}{fence}\n{end}\n{fence}\n"


class FencedReasoning(unittest.TestCase):
    def parser_cases(self, text, parser_cls=OutputParser):
        for streaming in (False, True):
            for width in (1, 2, 3, 7, len(text)):
                with self.subTest(stream_tools=streaming, width=width):
                    parser = parser_cls(
                        thinking=True, tools=TOOLS, stream_tools=streaming,
                        recover=False, declared_only=True,
                    )
                    self.assertIs(parser.stream_tools, streaming)
                    events = []
                    for start in range(0, len(text), width):
                        events.extend(parser.feed(text[start:start + width]))
                    yield parser, events

    def assert_calls(self, events, expected):
        calls = [event.call for event in events if event.kind == "tool_call"]
        self.assertEqual([call.name for call in calls], [name for name, _ in expected])
        # Equality alone would allow Python booleans to compare equal to integers.
        self.assertEqual(
            [json.dumps(call.arguments, sort_keys=True) for call in calls],
            [json.dumps(arguments, sort_keys=True) for _, arguments in expected],
        )

    def assert_output(self, events, reasoning, content, calls):
        for channel, expected in (("reasoning", reasoning), ("content", content)):
            with self.subTest(channel=channel):
                self.assertEqual(
                    "".join(event.text for event in events if event.kind == channel),
                    expected,
                )
        with self.subTest(check="completed calls"):
            self.assert_calls(events, calls)

    def check_closed_turn(self, reasoning, markup, calls):
        text = reasoning + END + "\n\n" + ANSWER + "\n" + markup
        for parser, events in self.parser_cases(text):
            events.extend(parser.finish("stop"))
            self.assert_output(events, reasoning, ANSWER, calls)

    def test_r01_backtick_fence(self):
        # A genuine closer after prose also exercises ordinary inline closure.
        self.check_closed_turn(fenced_thought("```") + "Ready.", FIRST, EXPECTED[:1])

    def test_r02_tilde_fence(self):
        self.check_closed_turn(fenced_thought("~~~") + "Ready.", FIRST, EXPECTED[:1])

    def test_turn_ending_on_a_fenced_delimiter_keeps_it(self):
        reasoning = THOUGHT + "```\n" + END
        for parser, events in self.parser_cases(reasoning):
            events.extend(parser.finish("stop"))
            self.assert_output(events, reasoning, "", [])

    def test_hy4_fences_keep_the_delimiter_spelling(self):
        markers = hytk.Markers(":6124c78e")
        with patch.object(hytk.HyOutputParser, "markers", markers):
            for parser_cls, end in ((hytk.HyOutputParser, markers.think_close),
                                    (Hy4OutputParser, "</think:opensource>")):
                for fence in ("```", "~~~"):
                    with self.subTest(parser=parser_cls.__module__, fence=fence):
                        reasoning = fenced_thought(fence, end) + "Ready."
                        for parser, events in self.parser_cases(reasoning + end + "\n" + ANSWER, parser_cls):
                            events.extend(parser.finish("stop"))
                            self.assert_output(events, reasoning, ANSWER, [])

    def check_pending(self, reasoning, finish):
        for parser, before in self.parser_cases(reasoning + FIRST):
            with self.subTest(check="pending before finalization"):
                self.assertTrue(parser.pending)
                self.assertFalse(any(event.kind.startswith("tool_") for event in before))
            after = parser.finish(finish)
            deliver = finish == "stop"
            self.assert_output(
                before + after, reasoning if deliver else reasoning + FIRST,
                "", EXPECTED[:1] if deliver else [],
            )
            with self.subTest(check="second finalization"):
                self.assertTrue(all(not event.kind.startswith("tool_")
                                    for event in parser.finish(finish)))

    def test_r04_natural_eos_releases_pending_call_once(self):
        for fence in (None, "```", "~~~"):
            with self.subTest(fence=fence):
                self.check_pending(fenced_thought(fence) if fence else THOUGHT, "stop")

    def test_r05_length_keeps_pending_call_in_reasoning(self):
        for fence in (None, "```", "~~~"):
            with self.subTest(fence=fence):
                self.check_pending(fenced_thought(fence) if fence else THOUGHT, "length")

    def test_r06_adjacent_typed_calls(self):
        self.check_closed_turn(THOUGHT, FIRST + "\n" + SECOND, EXPECTED)

    def test_r07_incomplete_parameter(self):
        incomplete = FIRST.split("</parameter>", 1)[0]
        for parser, events in self.parser_cases(THOUGHT + END + "\n" + incomplete):
            with self.subTest(finish="length"):
                events.extend(parser.finish("length"))
                self.assert_calls(events, [])

    def test_r09_quoted_tool_markup_is_text(self):
        for fence in ("```", "~~~"):
            quoted = f"{fence}\n{FIRST}\n{fence}\n"
            content = ANSWER + "\n" + quoted
            with self.subTest(fence=fence):
                for parser, events in self.parser_cases(THOUGHT + quoted + END + "\n" + content):
                    events.extend(parser.finish("stop"))
                    self.assert_output(events, THOUGHT + quoted, content, [])
                    self.assertFalse(any(event.kind.startswith("tool_") for event in events))

    def test_r10_ordinary_unfenced_closure(self):
        self.check_closed_turn(THOUGHT, FIRST, EXPECTED[:1])

    def test_r08_openai_stream_and_collection(self):
        for fence in (None, "```", "~~~"):
            with self.subTest(fence=fence):
                reasoning = fenced_thought(fence) + "Ready." if fence else THOUGHT
                self.check_openai_turn(reasoning)

    def check_openai_turn(self, reasoning):
        script = reasoning + END + "\n\n" + ANSWER + "\n" + FIRST + "\n" + SECOND
        tok = Tokenizer()
        ids = tok.encode("<|im_start|>assistant\n<think>\n", parse_special=True)
        engine = RecordingEngine(tok, [script])
        service = Service(engine, tok, None)
        service.answer_room = False
        service.reasoning_close_retry = False
        service.reasoning_loop_recovery = False
        service.tool_markup_retry = False
        service.tool_call_recovery = False
        self.assertIs(service.parser_cls, OutputParser)
        self.assertIsNone(service.mcp)

        cap = len(engine.script) + 1
        chunks = list(openai_chunks(service, {}, ids, True, TOOLS, cap, threading.Event()))
        self.assertEqual(engine.calls, [(ids, cap)])
        choices = [chunk["choices"][0] for chunk in chunks if chunk is not None]
        deltas = [choice["delta"] for choice in choices]
        with self.subTest(view="stream reasoning"):
            self.assertEqual("".join(d.get("reasoning_content") or "" for d in deltas), reasoning)
        with self.subTest(view="stream content"):
            self.assertEqual("".join(d.get("content") or "" for d in deltas), ANSWER)
        with self.subTest(view="stream call starts"):
            starts = [part for delta in deltas for part in delta.get("tool_calls", [])
                      if "id" in part]
            self.assertEqual(
                [(part["index"], part["function"]["name"], part["function"]["arguments"])
                 for part in starts],
                [(0, NAME, ""), (1, NAME, "")],
            )
            self.assertEqual(len({part["id"] for part in starts}), 2)
        with self.subTest(view="stream finish"):
            self.assertEqual([c["finish_reason"] for c in choices if c["finish_reason"]],
                             ["tool_calls"])
            self.assertEqual(choices[-1]["finish_reason"], "tool_calls")

        choice = openai_collect(iter(chunks))["choices"][0]
        message = choice["message"]
        with self.subTest(view="collected reasoning"):
            self.assertEqual(message.get("reasoning_content"), reasoning)
        with self.subTest(view="collected content"):
            self.assertEqual(message["content"], ANSWER)
        with self.subTest(view="collected calls"):
            calls = message.get("tool_calls", [])
            self.assertEqual([call["function"]["name"] for call in calls], [NAME, NAME])
            self.assertEqual(
                [json.dumps(json.loads(call["function"]["arguments"]), sort_keys=True)
                 for call in calls],
                [json.dumps(arguments, sort_keys=True) for _, arguments in EXPECTED],
            )
        with self.subTest(view="collected finish"):
            self.assertEqual(choice["finish_reason"], "tool_calls")


if __name__ == "__main__":
    unittest.main()
