"""STR-B007: request budget aliases must override shared defaults."""
import threading
import unittest
from unittest.mock import Mock

from serve.server import HOLD_KEY, Service, make_handler
from serve.test_reasoning_loop_recovery import RecordingEngine, Tokenizer


CAP = 8192
CANONICAL = "reasoning_budget_tokens"


class HoldTokenizer(Tokenizer):
    SPECIALS = [*Tokenizer.SPECIALS, "</think>"]


class BudgetAliasPrecedence(unittest.TestCase):
    def assert_generation_budget(self, request, expected, *, answer_room=False, shared=True):
        tok = HoldTokenizer()
        # A small script fits below every positive budget. Capture the actual
        # hold passed to generation, so a raw sampling field cannot pass this test.
        engine = RecordingEngine(tok, ["Checking.\n</think>\n\nDone."])
        engine.can_hold = True
        service = Service(engine, tok, None)
        service.answer_room = answer_room
        service.reasoning_close_retry = False
        self.assertIsNone(service.shared_path)
        if shared:
            self.assertEqual(service.set_shared({CANONICAL: 4096}), {CANONICAL: 4096})
        request = service.with_shared({"max_completion_tokens": CAP, **request}, "openai")
        ids = tok.encode("<|im_start|>assistant\n<think>\n", parse_special=True)
        events = list(service.run(ids, True, [], request["max_completion_tokens"], request,
                                  threading.Event()))
        done, = [value for kind, value in events if kind == "done"]
        self.assertEqual(done["finish"], "stop")
        self.assertEqual(engine.calls, [(ids, CAP)])
        end_id, = tok.encode("</think>", parse_special=True)
        self.assertEqual(
            [(cap, sampling.get(HOLD_KEY))
             for (_, cap), sampling in zip(engine.calls, engine.sampling_calls)],
            [(CAP, (expected, end_id) if expected is not None else None)],
        )

    def test_b007_t01_request_canonical_overrides_shared(self):
        self.assert_generation_budget({CANONICAL: 512}, 512)

    def test_b007_t02_vllm_alias_overrides_shared(self):
        self.assert_generation_budget({"thinking_token_budget": 512}, 512)

    def test_b007_t03_qwen_alias_overrides_shared(self):
        self.assert_generation_budget({"thinking_budget": 512}, 512)

    def test_b007_t04_llama_cpp_alias_overrides_shared(self):
        self.assert_generation_budget({"thinking_budget_tokens": 512}, 512)

    def test_b007_t05_request_canonical_overrides_request_alias(self):
        self.assert_generation_budget({CANONICAL: 1024, "thinking_token_budget": 512}, 1024)

    def test_b007_t06_alias_zero_disables_explicit_budget(self):
        request = {"thinking_token_budget": 0}
        with self.subTest(answer_room=False):
            self.assert_generation_budget(request, None)
        with self.subTest(answer_room=True):
            self.assert_generation_budget(request, 6144, answer_room=True)  # 8192 minus its answer quarter

    def test_b007_t07_no_request_budget_uses_shared(self):
        self.assert_generation_budget({}, 4096)

    def test_b007_t08_conflicting_aliases_follow_documented_order(self):
        cases = [
            ({"thinking_token_budget": 512, "thinking_budget": 1024,
              "thinking_budget_tokens": 2048}, 512),
            ({"thinking_budget": 1024, "thinking_budget_tokens": 2048}, 1024),
        ]
        for request, expected in cases:
            for shared in (False, True):
                with self.subTest(request=request, shared=shared):
                    self.assert_generation_budget(request, expected, shared=shared)

    def assert_rejected(self, request, *, shared=True):
        tok = HoldTokenizer()
        engine = RecordingEngine(tok, ["Checking.\n</think>\n\nDone."])
        engine.can_hold = True
        service = Service(engine, tok, None)
        service.reasoning_close_retry = False
        if shared:
            self.assertEqual(service.set_shared({CANONICAL: 4096}), {CANONICAL: 4096})
        request = service.with_shared({"max_completion_tokens": CAP, **request}, "openai")
        ids = tok.encode("<|im_start|>assistant\n<think>\n", parse_special=True)
        with self.assertRaises(ValueError):
            list(service.run(ids, True, [], request["max_completion_tokens"], request,
                             threading.Event()))

    def test_b007_t09_null_canonical_and_valid_request_alias(self):
        # A null under the canonical name does not hide a request that named an alias.
        self.assert_generation_budget({CANONICAL: None, "thinking_token_budget": 512}, 512)

    def test_b007_t10_null_higher_priority_alias_and_valid_lower_alias(self):
        # A null higher-priority alias falls through to the next named name.
        self.assert_generation_budget({"thinking_token_budget": None, "thinking_budget": 512}, 512)

    def test_b007_t11_negative_budget_suppresses(self):
        # A negative value is a whole number that means no budget: it turns the shared one off.
        self.assert_generation_budget({CANONICAL: -5}, None)

    def test_b007_t12_integral_float_budget_is_normalized(self):
        self.assert_generation_budget({CANONICAL: 512.0}, 512)

    def test_b007_t13_invalid_winning_value_is_rejected_not_fallen_through(self):
        # The invalid canonical value wins over the valid lower alias, and is rejected (a 400),
        # rather than ignored in favor of the valid alias.
        self.assert_rejected({CANONICAL: "lots", "thinking_token_budget": 512})

    def test_b007_t14_zero_overrides_nonzero_shared_default(self):
        # An explicit 0 wins over a nonzero shared default and disables the budget.
        self.assert_generation_budget({CANONICAL: 0}, None)

    def test_b007_t15_shared_settings_reject_nonempty_aliases(self):
        tok = HoldTokenizer()
        service = Service(RecordingEngine(tok, ["Checking.\n</think>\n\nDone."]), tok, None)
        self.assertEqual(service.shared, {})
        for alias in ("thinking_token_budget", "thinking_budget", "thinking_budget_tokens"):
            with self.subTest(alias=alias):
                with self.assertRaises(ValueError):
                    service.set_shared({alias: 512})
                self.assertEqual(service.shared, {})  # unchanged after each rejection


class AnthropicNearContextBudget(unittest.TestCase):
    def generate(self, fields):
        tok = HoldTokenizer()
        engine = RecordingEngine(tok, ["Checking.\n</think>\n\nDone."])
        engine.max_context = 32768
        engine.can_hold = True
        service = Service(engine, tok, None)
        service.answer_room = False
        service.set_shared({CANONICAL: 4096})
        ids = tok.encode("x" * 27853)
        thinking_passes = []

        def prepare(messages, tools, kwargs, max_new, **_):
            thinking = kwargs.get("enable_thinking") is not False
            thinking_passes.append(thinking)
            return ids, thinking, max_new

        service.prepare = prepare
        handler = object.__new__(make_handler(service))
        handler._no_local_images = Mock()
        handler._watch_client = Mock()
        handler._json = Mock()
        handler._anthropic({"messages": [{"role": "user", "content": "Check."}],
                            "max_tokens": 4096, **fields})
        self.assertEqual(handler._json.call_args.args[0], 200)
        self.assertEqual(engine.calls, [(ids, 4096)])
        return thinking_passes, engine.sampling_calls[0].get(HOLD_KEY)

    def test_explicit_canonical_and_alias_budgets_keep_thinking(self):
        for name in (CANONICAL, "thinking_token_budget", "thinking_budget", "thinking_budget_tokens"):
            with self.subTest(name=name):
                prepares, hold = self.generate({name: 512})
                self.assertEqual(prepares, [True])
                end_id, = HoldTokenizer().encode("</think>", parse_special=True)
                self.assertEqual(hold, (512, end_id))

    def test_missing_and_null_request_budgets_still_disable_unasked_thinking(self):
        for fields in ({}, {CANONICAL: None, "thinking_token_budget": None}):
            with self.subTest(fields=fields):
                self.assertEqual(self.generate(fields), ([True, False], None))

    def test_explicit_zero_alias_keeps_thinking_and_suppresses_shared_budget(self):
        self.assertEqual(self.generate({"thinking_token_budget": 0}), ([True], None))


if __name__ == "__main__":
    unittest.main()
