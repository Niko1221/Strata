"""Tests for opt-in reactive think_eos_ban (#5839, #9245): step 1 token with stop_ids banned on mid-thinking EOS."""
import json
import sys
import unittest
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from serve.frontend import ChatTemplate  # noqa: E402
from serve.server import HOLD_KEY, IM_END, Service, serve  # noqa: E402
from serve.test_server import ByteTokenizer  # noqa: E402


class ThinkByteTokenizer(ByteTokenizer):
    """ByteTokenizer with <think> and </think> as single special tokens, like Qwen3.8/Qwen4."""
    SPECIALS = ByteTokenizer.SPECIALS + ["<think>", "</think>"]


class ScriptedReactiveEngine:
    """Mock engine that records every pass's prompt, max_new, and sampling dict."""

    def __init__(self, tok: ByteTokenizer, info=None, *, can_hold=False, batch=0, split_engine=False):
        self.tok = tok
        self.max_context = 4096
        self.im_end = tok.encode(IM_END, parse_special=True)[0]
        self.info = {"logit_bias": 1} if info is None else info
        self.can_hold = can_hold
        self.can_hold_batch = can_hold
        self.batch = batch
        self.split_engine = split_engine
        self.prompts = []
        self.samplings = []
        self.max_news = []
        self.last = None
        self.gen = 1
        self.passes = None

    def alive(self):
        return True

    def ensure_loaded(self):
        return None

    def generate(self, ids, max_new, sampling, cancel):
        self.prompts.append(list(ids))
        self.samplings.append(dict(sampling) if isinstance(sampling, dict) else sampling)
        self.max_news.append(max_new)
        if self.passes is not None:
            idx = len(self.prompts) - 1
            toks = list(self.passes[idx]) if idx < len(self.passes) else [self.im_end]
        else:
            bias = (sampling or {}).get("logit_bias") or {}
            if len(self.prompts) == 1:
                # Normal unbiased pass hits EOS mid-thinking while trying to write <|im_end|>
                toks = self.tok.encode("Check ", parse_special=False) + [self.im_end]
            elif isinstance(bias, dict) and bias.get(self.im_end) == -100.0:
                # 1-token banned step cannot emit EOS; writes ordinary '<'
                toks = self.tok.encode("<", parse_special=False)
            else:
                # Resumed unbiased pass finishes spelling |im_end|>, closes </think>, and answers
                toks = (self.tok.encode("|im_end|> in ChatML.", parse_special=False)
                        + self.tok.encode("</think>\n\nThe answer.", parse_special=True)
                        + [self.im_end])
        emitted = 0
        for t in toks[:max_new]:
            if cancel.is_set():
                break
            emitted += 1
            yield t
        self.last = {"prompt_tokens": len(ids), "reused": 0, "generated": emitted, "finish": "stop"}


class ThinkEosBanTests(unittest.TestCase):
    def setUp(self):
        self.tok = ThinkByteTokenizer()
        self.im_end = self.tok.encode(IM_END, parse_special=True)[0]
        self.eot_id = self.tok.encode("<|endoftext|>", parse_special=True)[0]
        self.engine = ScriptedReactiveEngine(self.tok)
        self.svc = Service(self.engine, self.tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        self.svc.stop_ids = {self.im_end, self.eot_id}
        self.httpd = serve(self.svc, port=0)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()

    def chat(self, **extra):
        body = {"model": "m", "messages": [{"role": "user", "content": "check ChatML"}],
                "max_tokens": 400, **extra}
        req = urllib.request.Request(self.base + "/v1/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=30) as r:
            return json.loads(r.read().decode())["choices"][0]

    def test_off_by_default_preserves_existing_behavior(self):
        # #9245: think_eos_ban is now True by default; explicit False disables the retry.
        self.assertTrue(self.svc.think_eos_ban)
        self.svc.think_eos_ban = False
        c = self.chat()
        self.assertEqual(len(self.engine.prompts), 1)
        self.assertNotIn("logit_bias", self.engine.samplings[0] or {})
        self.assertFalse(c["message"].get("content"))
        self.assertEqual(c["finish_reason"], "stop")

    def test_normal_thinking_turn_stays_single_pass_and_unbiased(self):
        self.svc.think_eos_ban = True
        self.engine.passes = [
            self.tok.encode("Normal reasoning.</think>\n\nNormal answer.", parse_special=True) + [self.im_end]
        ]
        c = self.chat()
        self.assertEqual(len(self.engine.prompts), 1)
        self.assertNotIn("logit_bias", self.engine.samplings[0] or {})
        self.assertEqual(c["message"]["reasoning_content"], "Normal reasoning.")
        self.assertEqual(c["message"]["content"], "Normal answer.")
        self.assertEqual(c["finish_reason"], "stop")

    def test_mid_thinking_eos_triggers_one_token_ban_then_resumes_unbiased(self):
        self.svc.think_eos_ban = True
        c = self.chat()
        self.assertEqual(len(self.engine.prompts), 3)
        # Pass 1: unbiased until EOS
        self.assertNotIn("logit_bias", self.engine.samplings[0] or {})
        # Pass 2: exactly 1 token with stop_ids banned
        self.assertEqual(self.engine.max_news[1], 1)
        self.assertEqual(self.engine.samplings[1]["logit_bias"], {self.im_end: -100.0, self.eot_id: -100.0})
        self.assertTrue(self.tok.decode(self.engine.prompts[1]).endswith("Check "))
        # Pass 3: resumed unbiased right after '<'
        self.assertNotIn("logit_bias", self.engine.samplings[2] or {})
        self.assertTrue(self.tok.decode(self.engine.prompts[2]).endswith("Check <"))
        self.assertEqual(c["message"]["reasoning_content"], "Check <|im_end|> in ChatML.")
        self.assertEqual(c["message"]["content"], "The answer.")
        self.assertEqual(c["finish_reason"], "stop")

    def test_multiple_mid_thinking_eos_recoveries_in_one_turn(self):
        self.svc.think_eos_ban = True
        self.engine.passes = [
            self.tok.encode("First ", parse_special=False) + [self.im_end],
            self.tok.encode("<", parse_special=False),
            self.tok.encode("|im_end|> and second ", parse_special=False) + [self.eot_id],
            self.tok.encode("<", parse_special=False),
            self.tok.encode("|endoftext|>.</think>\n\nDone.", parse_special=True) + [self.im_end],
        ]
        c = self.chat()
        self.assertEqual(len(self.engine.prompts), 5)
        self.assertEqual(self.engine.max_news[1], 1)
        self.assertEqual(self.engine.max_news[3], 1)
        self.assertEqual(c["message"]["reasoning_content"], "First <|im_end|> and second <|endoftext|>.")
        self.assertEqual(c["message"]["content"], "Done.")
        self.assertEqual(c["finish_reason"], "stop")

    def test_pending_tool_call_inside_thinking_still_promotes_on_stop(self):
        # #4427/#1058: a tool call written inside <think> followed by EOS must still become tool_calls
        self.svc.think_eos_ban = True
        tools = [{"type": "function", "function": {"name": "ping", "parameters": {"type": "object", "properties": {}}}}]
        self.engine.passes = [
            self.tok.encode("Need ping.\n<tool_call>\n<function=ping>\n</function>\n</tool_call>", parse_special=False)
            + [self.im_end]
        ]
        c = self.chat(tools=tools)
        self.assertEqual(len(self.engine.prompts), 1)
        self.assertEqual(c["finish_reason"], "tool_calls")
        self.assertEqual(c["message"]["tool_calls"][0]["function"]["name"], "ping")

    def test_client_logit_bias_dict_and_pair_list_preserved_across_banned_step(self):
        self.svc.think_eos_ban = True
        for name, client_bias, expected_restored in (
            ("dict", {str(ord("x")): -5.0, str(self.im_end): 2.0}, {str(ord("x")): -5.0, str(self.im_end): 2.0}),
            ("pair_list", [[ord("x"), -5.0], [self.im_end, 2.0]], [[ord("x"), -5.0], [self.im_end, 2.0]]),
        ):
            with self.subTest(name):
                self.engine.prompts.clear()
                self.engine.samplings.clear()
                self.engine.max_news.clear()
                c = self.chat(logit_bias=client_bias)
                self.assertEqual(len(self.engine.prompts), 3)
                self.assertEqual(self.engine.samplings[0]["logit_bias"], expected_restored)
                self.assertEqual(
                    self.engine.samplings[1]["logit_bias"],
                    {ord("x"): -5.0, self.im_end: -100.0, self.eot_id: -100.0},
                )
                self.assertEqual(self.engine.samplings[2]["logit_bias"], expected_restored)
                self.assertEqual(c["message"]["content"], "The answer.")

    def test_banned_step_emitting_close_think_clears_budget_hold_for_answer(self):
        self.svc.think_eos_ban = True
        self.engine.can_hold = True
        self.engine.passes = [
            self.tok.encode("Done thinking", parse_special=False) + [self.im_end],
            self.tok.encode("</think>", parse_special=True),
            self.tok.encode("\n\nFinal answer.", parse_special=False) + [self.im_end],
        ]
        c = self.chat(reasoning_budget_tokens=100)
        self.assertEqual(len(self.engine.prompts), 3)
        self.assertIn(HOLD_KEY, self.engine.samplings[0])
        self.assertNotIn(HOLD_KEY, self.engine.samplings[1])
        self.assertEqual(self.engine.max_news[1], 1)
        self.assertNotIn(HOLD_KEY, self.engine.samplings[2] or {})
        self.assertNotIn("logit_bias", self.engine.samplings[2] or {})
        self.assertEqual(c["message"]["content"], "Final answer.")

    def test_falls_through_to_reasoning_close_retry_after_cap(self):
        self.svc.think_eos_ban = True
        self.svc.reasoning_close_retry = True
        # Emit EOS 17 times in thinking; after 16 banned 1-token steps, 17th falls through to reasoning_close_retry
        passes = []
        for _ in range(16):
            passes.append(self.tok.encode("a", parse_special=False) + [self.im_end])
            passes.append(self.tok.encode("b", parse_special=False))
        passes.append(self.tok.encode("c", parse_special=False) + [self.im_end])
        passes.append(self.tok.encode("Fallback answer.", parse_special=False) + [self.im_end])
        self.engine.passes = passes
        c = self.chat()
        self.assertEqual(c["message"]["content"], "Fallback answer.")
        self.assertEqual(c["finish_reason"], "stop")

    def test_noop_when_engine_lacks_logit_bias_or_is_split_or_q4s_or_hy4_or_inkling(self):
        self.svc.think_eos_ban = True
        for name, mutate in (
            ("no_logit_bias", lambda: setattr(self.engine, "info", {})),
            ("split_engine", lambda: setattr(self.engine, "split_engine", True)),
            ("q4s", lambda: setattr(self.svc, "q4s", True)),
            ("hy4", lambda: setattr(self.svc, "hy4", True)),
            ("inkling", lambda: setattr(self.svc, "inkling", True)),
        ):
            with self.subTest(name):
                self.engine.info = {"logit_bias": 1}
                self.engine.split_engine = False
                self.svc.q4s = self.svc.hy4 = self.svc.inkling = False
                mutate()
                self.assertEqual(self.svc._think_ban_ids(), ())

    def test_works_on_batch_engine_with_logit_bias(self):
        self.svc.think_eos_ban = True
        self.engine.batch = 2
        c = self.chat()
        self.assertEqual(len(self.engine.prompts), 3)
        self.assertEqual(self.engine.max_news[1], 1)
        self.assertEqual(self.engine.samplings[1]["logit_bias"], {self.im_end: -100.0, self.eot_id: -100.0})
        self.assertNotIn("logit_bias", self.engine.samplings[2] or {})
        self.assertEqual(c["message"]["content"], "The answer.")

    def test_held_close_think_before_eos_is_not_retried(self):
        # #537: quote + </think> + EOS means </think> was the real close, not mid-thinking EOS
        self.svc.think_eos_ban = True
        self.engine.passes = [
            self.tok.encode('two plus two is "4"</think>', parse_special=True) + [self.im_end]
        ]
        c = self.chat()
        self.assertEqual(len(self.engine.prompts), 1)
        self.assertEqual(c["message"]["reasoning_content"], 'two plus two is "4"')
        self.assertFalse(c["message"].get("content"))

    def test_max_tokens_reached_on_eos_does_not_retry(self):
        self.svc.think_eos_ban = True
        self.engine.passes = [self.tok.encode("ab", parse_special=False) + [self.im_end]]
        c = self.chat(max_tokens=3)
        self.assertEqual(len(self.engine.prompts), 1)
        self.assertEqual(c["finish_reason"], "stop")


if __name__ == "__main__":
    unittest.main()
