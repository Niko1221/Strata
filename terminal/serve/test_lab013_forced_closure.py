"""CPU-only checks for a server-controlled close inside Markdown examples."""
from pathlib import Path
import threading
import unittest
from unittest.mock import patch

from serve import frontend, hytk
from serve.server import REASONING_CLOSE, REASONING_WRAP_UP, Service, openai_chunks, openai_collect
from serve.test_lab013_b003a import END, EXPECTED, FIRST, TOOLS
from serve.test_reasoning_loop_recovery import RecordingEngine, Tokenizer

HY4_TEMPLATE = Path(__file__).parent / "fixtures" / "hy4_flash" / "chat_template.jinja"
HY4_SUFFIX = ":6124c78e"
HY4_CALL = (
    f"<tool_calls{HY4_SUFFIX}>\n<tool_call{HY4_SUFFIX}>record_label"
    f"<arg_key{HY4_SUFFIX}>label</arg_key{HY4_SUFFIX}><arg_value{HY4_SUFFIX}>blue</arg_value{HY4_SUFFIX}>"
    f"<arg_key{HY4_SUFFIX}>count</arg_key{HY4_SUFFIX}><arg_value{HY4_SUFFIX}>2</arg_value{HY4_SUFFIX}>"
    f"<arg_key{HY4_SUFFIX}>enabled</arg_key{HY4_SUFFIX}><arg_value{HY4_SUFFIX}>true</arg_value{HY4_SUFFIX}>"
    f"</tool_call{HY4_SUFFIX}>\n</tool_calls{HY4_SUFFIX}>"
)


class ForcedClosure(unittest.TestCase):
    def assert_turn(self, fence, *, budget, hy4=False):
        cap = 1024
        tok = Tokenizer()
        end = f"</think{HY4_SUFFIX}>" if hy4 else END
        # A Qwen-form example sits inside the fence, including for Hy4.
        thought = fence + "\n" + end + "\n" + FIRST.replace("blue", "example") + "\nStill thinking."
        answer = "Recovered answer."
        continuation = answer + "\n\n" + (HY4_CALL if hy4 else FIRST)
        engine = RecordingEngine(tok, [thought, continuation])
        if hy4:
            tok.special_ids = {"eos": tok.encode("<|im_end|>", parse_special=True)[0]}
            markers = patch.object(hytk.HyOutputParser, "markers", hytk.Markers())
            markers.start()
            self.addCleanup(markers.stop)
            self.addCleanup(frontend.use_family, None)
        service = Service(engine, tok, frontend.ChatTemplate(HY4_TEMPLATE) if hy4 else None)
        if hy4:
            service.set_family("hy4-flash")
            self.assertEqual(service.think_end, end)
            self.assertIs(service.parser_cls, hytk.HyOutputParser)
            ids, thinking, _ = service.prepare([{"role": "user", "content": "Record a label."}], TOOLS, {}, cap)
            self.assertTrue(thinking)
        else:
            ids = tok.encode("<|im_start|>assistant\n<think>\n", parse_special=True)
        service.answer_room = False
        service.reasoning_close_retry = not budget
        service.reasoning_loop_recovery = False
        service.tool_markup_retry = True
        cancel = threading.Event()
        thought_ids = tok.encode(thought, parse_special=True)
        sampling = {"reasoning_budget_tokens": len(thought_ids)} if budget else {}
        injection = (REASONING_WRAP_UP if budget else REASONING_CLOSE).replace(END, end)
        extra = tok.encode(injection, parse_special=True)
        events = list(service.run(ids, True, TOOLS, cap, sampling, cancel))
        done, = [value for kind, value in events if kind == "done"]
        response = openai_collect(openai_chunks(
            service, sampling, ids, True, TOOLS, cap, cancel, run=iter(events),
        ))
        choice = response["choices"][0]
        message = choice["message"]

        first_spent = len(thought_ids) + (0 if budget else 1)
        self.assertEqual(engine.calls, [
            (ids, cap),
            (ids + thought_ids + extra, cap - first_spent - len(extra)),
        ])
        expected_tokens = first_spent + len(extra) + len(tok.encode(continuation)) + 1
        self.assertEqual(done["completion_tokens"], expected_tokens)
        self.assertEqual(response["usage"]["completion_tokens"], expected_tokens)
        with self.subTest(check="channels"):
            self.assertEqual((message["content"] or "").strip(), answer)
            reasoning = "".join(event.text for kind, event in events
                                if kind == "event" and event.kind == "reasoning")
            self.assertEqual(reasoning, thought + injection.split(end)[0])
        with self.subTest(check="calls"):
            calls = [(event.call.name, event.call.arguments) for kind, event in events
                     if kind == "event" and event.kind == "tool_call"]
            self.assertEqual(calls, EXPECTED[:1])
            self.assertEqual(len(message["tool_calls"]), 1)
            self.assertEqual(choice["finish_reason"], "tool_calls")
        with self.subTest(check="reasoning token accounting"):
            through_close = injection.split(end)[0] + end + "\n"
            self.assertEqual(done["reasoning_tokens"],
                             len(thought_ids) + len(tok.encode(through_close, parse_special=True)))

    def test_retry_with_backticks(self):
        self.assert_turn("```", budget=False)

    def test_retry_with_tildes(self):
        self.assert_turn("~~~", budget=False)

    def test_budget_with_backticks(self):
        self.assert_turn("```", budget=True)

    def test_budget_with_tildes(self):
        self.assert_turn("~~~", budget=True)

    def test_hy4_retry_with_backticks(self):
        self.assert_turn("```", budget=False, hy4=True)

    def test_hy4_budget_with_tildes(self):
        self.assert_turn("~~~", budget=True, hy4=True)
