"""STR-B006: pending reasoning calls and the opt-in close retry."""
from pathlib import Path
import threading
import unittest
from unittest.mock import patch

from serve import frontend, hytk
from serve.server import REASONING_CLOSE, Service, openai_chunks, openai_collect
from serve.test_reasoning_loop_recovery import RecordingEngine, Tokenizer


CAP = 512
THOUGHT = "Checking the label.\n"
CALL = (
    "<tool_call>\n<function=record_label>\n"
    "<parameter=label>blue</parameter>\n</function>\n</tool_call>"
)
TOOLS = [{
    "name": "record_label",
    "parameters": {
        "type": "object",
        "properties": {"label": {"type": "string"}},
        "required": ["label"],
    },
}, {"name": "mark_done", "parameters": {"type": "object", "properties": {}}}]
LABEL_CALL = ("record_label", {"label": "blue"})
CONTINUATION = "Continuation sentinel."

HY4_TEMPLATE = Path(__file__).parent / "fixtures" / "hy4_flash" / "chat_template.jinja"
HY4 = hytk.Markers(":6124c78e")
HY4_INNER_CALL = (
    f"{HY4.call_open}record_label{HY4.key_open}label{HY4.key_close}"
    f"{HY4.val_open}blue{HY4.val_close}{HY4.call_close}"
)
HY4_CALL = HY4.calls_open + "\n" + HY4_INNER_CALL + "\n" + HY4.calls_close
TRANSLATED_CALL = (
    "<tool_call>\n<function=record_label>\n"
    "<parameter=label>\nblue\n</parameter>\n</function>\n</tool_call>\n"
)


class CloseRetryOrdering(unittest.TestCase):
    def assert_turn(self, first, *, retry, continued=False, calls=(), reasoning=THOUGHT,
                    hy4=False, finish="stop"):
        tok = Tokenizer()
        engine = RecordingEngine(tok, [first, CONTINUATION])
        if hy4:
            tok.special_ids = {"eos": tok.encode("<|im_end|>", parse_special=True)[0]}
            restore_markers = patch.object(hytk.HyOutputParser, "markers", HY4)
            restore_markers.start()
            self.addCleanup(restore_markers.stop)
            self.addCleanup(frontend.use_family, None)
            service = Service(engine, tok, frontend.ChatTemplate(HY4_TEMPLATE))
            service.set_family("hy4-flash")
            self.assertIs(service.parser_cls, hytk.HyOutputParser)
            self.assertEqual(service.think_end, HY4.think_close)
            ids, thinking, _ = service.prepare([{"role": "user", "content": "Record a label."}], TOOLS, {}, CAP)
            self.assertTrue(thinking)
        else:
            service = Service(engine, tok, None)
            ids = tok.encode("<|im_start|>assistant\n<think>\n", parse_special=True)
        service.answer_room = False
        service.reasoning_close_retry = retry
        service.reasoning_loop_recovery = False
        service.tool_markup_retry = True
        # Only the schema is declared. Direct generation has no tool dispatcher.
        self.assertIsNone(service.mcp)
        cancel = threading.Event()
        first_ids = tok.encode(first, parse_special=True)
        cap = len(first_ids) if finish == "length" else CAP
        events = list(service.run(ids, True, TOOLS, cap, {}, cancel))
        output = [event for kind, event in events if kind == "event"]
        done, = [value for kind, value in events if kind == "done"]
        response = openai_collect(openai_chunks(
            service, {}, ids, True, TOOLS, cap, cancel, run=iter(events),
        ))
        choice = response["choices"][0]

        close_ids = tok.encode(REASONING_CLOSE.replace("</think>", service.think_end), parse_special=True)
        # Each pass counts its EOS against the cap, including the first pass of a retry.
        spent = len(first_ids) + (finish == "stop")
        expected_passes = [(ids, cap)]
        if continued:
            spent += len(close_ids)
            expected_passes.append((ids + first_ids + close_ids, cap - spent))
            spent += len(tok.encode(CONTINUATION)) + 1

        actual = [(event.call.name, event.call.arguments)
                  for event in output if event.kind == "tool_call"]
        with self.subTest(check="tool events"):
            self.assertEqual(actual, list(calls))
        with self.subTest(check="generation passes"):
            self.assertEqual([cap for _, cap in engine.calls],
                             [cap for _, cap in expected_passes])
            self.assertEqual(engine.calls, expected_passes)
        with self.subTest(check="finish reasons"):
            self.assertEqual(done["finish"], finish)
            self.assertEqual(choice["finish_reason"], "tool_calls" if calls else finish)
        with self.subTest(check="completion tokens"):
            self.assertEqual(done["completion_tokens"], spent)
            self.assertEqual(response["usage"]["completion_tokens"], spent)
        with self.subTest(check="output"):
            self.assertEqual("".join(e.text for e in output if e.kind == "reasoning"),
                             reasoning)
            self.assertEqual("".join(e.text for e in output if e.kind == "content"),
                             CONTINUATION if continued else "")
        self.assertTrue(all(kind in {"event", "done", "ping"} for kind, _ in events))

    def test_b006_t01_pending_call_retry_disabled(self):
        self.assert_turn(THOUGHT + CALL, retry=False, calls=(LABEL_CALL,))

    def test_b006_t02_pending_call_retry_enabled(self):
        self.assert_turn(THOUGHT + CALL, retry=True, calls=(LABEL_CALL,))

    def test_b006_t03_call_after_reasoning_closure(self):
        self.assert_turn(THOUGHT + "</think>\n\n" + CALL, retry=True, calls=(LABEL_CALL,))

    def test_b006_t04_reasoning_only_allows_one_continuation(self):
        self.assert_turn(THOUGHT, retry=True, continued=True,
                         reasoning=THOUGHT + "\n")

    def test_b006_t05_invalid_markup_is_reasoning(self):
        # An EOF inside a call stays in rcall, outside the close-retry gate.
        incomplete = CALL.split("</parameter>")[0]
        with self.subTest(markup="incomplete"):
            self.assert_turn(THOUGHT + incomplete, retry=True,
                             reasoning=THOUGHT + incomplete)
        # A closed block with an undeclared name is prose and leaves the retry eligible.
        undeclared = CALL.replace("record_label", "unknown_label")
        with self.subTest(markup="undeclared"):
            self.assert_turn(THOUGHT + undeclared, retry=True, continued=True,
                             reasoning=THOUGHT + undeclared + "\n")

    def test_length_cut_keeps_pending_call_in_reasoning(self):
        self.assert_turn(THOUGHT + CALL, retry=True, finish="length", reasoning=THOUGHT + CALL)

    def test_hy4_pending_call(self):
        self.assert_turn(THOUGHT + HY4_CALL, hy4=True, retry=True, calls=(LABEL_CALL,))

    def test_hy4_pending_call_without_outer_closer(self):
        self.assert_turn(THOUGHT + HY4_INNER_CALL, hy4=True, retry=True, calls=(LABEL_CALL,))

    def test_hy4_name_in_progress(self):
        first = THOUGHT + HY4.call_open + "mark_done"
        self.assert_turn(first, hy4=True, retry=True, calls=(("mark_done", {}),))

    def test_hy4_pending_call_then_unfinished_undeclared_name(self):
        first = THOUGHT + HY4_INNER_CALL + HY4.call_open + "unknown_label"
        self.assert_turn(first, hy4=True, retry=True, calls=(LABEL_CALL,), reasoning=(
            THOUGHT + "<tool_call>\n<function=unknown_label>\n</function>\n</tool_call>\n"
        ))

    def test_hy4_closed_undeclared_call_allows_retry(self):
        first = THOUGHT + HY4_CALL.replace("record_label", "unknown_label")
        self.assert_turn(first, hy4=True, retry=True, continued=True, reasoning=(
            THOUGHT + TRANSLATED_CALL.replace("record_label", "unknown_label") + "\n"
        ))

    def test_hy4_partial_marker_after_a_pending_call_allows_retry(self):
        tail = HY4.think_close[:-1]
        self.assert_turn(THOUGHT + HY4_CALL + tail, hy4=True, retry=True, continued=True,
                         reasoning=THOUGHT + TRANSLATED_CALL + tail + "\n")
