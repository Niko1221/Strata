"""Tests for opt-in think_eos_ban (#5839, #9245): ban stop tokens during thinking passes."""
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


class ScriptedBiasEngine:
    """Mock engine that records every pass's prompt and sampling dict, and emits
    an EOS token mid-thinking unless that stop token is banned (-100) in logit_bias."""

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
        self.passes = None  # optional list of token-id lists per pass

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
                if bias.get(self.im_end) == -100.0:
                    # Banned: model spells the token out as ordinary text, then closes </think>
                    toks = (self.tok.encode("Check <|im_end|> in ChatML.", parse_special=False)
                            + self.tok.encode("</think>\n\nThe answer.", parse_special=True))
                else:
                    # Unbanned: model emits real EOS mid-reasoning
                    toks = self.tok.encode("Check ", parse_special=False) + [self.im_end]
            else:
                toks = self.tok.encode("\n\nThe answer.", parse_special=False) + [self.im_end]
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
        self.engine = ScriptedBiasEngine(self.tok)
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
        c = self.chat()
        self.assertEqual(len(self.engine.prompts), 1)
        self.assertNotIn("logit_bias", self.engine.samplings[0] or {})
        self.assertFalse(c["message"].get("content"))
        self.assertEqual(c["finish_reason"], "stop")

    def test_on_bans_stop_ids_in_thinking_and_resumes_unbiased_for_answer(self):
        self.svc.think_eos_ban = True
        c = self.chat()
        self.assertEqual(len(self.engine.prompts), 2)
        bias0 = self.engine.samplings[0].get("logit_bias")
        self.assertEqual(bias0, {self.im_end: -100.0, self.eot_id: -100.0})
        self.assertNotIn("logit_bias", self.engine.samplings[1] or {})
        self.assertTrue(self.tok.decode(self.engine.prompts[1]).endswith("</think>"))
        self.assertEqual(c["message"]["reasoning_content"], "Check <|im_end|> in ChatML.")
        self.assertEqual(c["message"]["content"], "The answer.")
        self.assertEqual(c["finish_reason"], "stop")

    def test_quoted_close_think_stays_in_thinking_pass(self):
        self.svc.think_eos_ban = True
        self.engine.passes = [
            self.tok.encode("Quote `</think>` safely, then finish.</think>\n\nIgnored.", parse_special=True),
            self.tok.encode("\n\nFinal.", parse_special=False) + [self.im_end],
        ]
        c = self.chat()
        self.assertEqual(len(self.engine.prompts), 2)
        self.assertEqual(c["message"]["reasoning_content"], "Quote `</think>` safely, then finish.")
        self.assertEqual(c["message"]["content"], "Final.")
        self.assertEqual(c["finish_reason"], "stop")

    def test_client_logit_bias_merged_in_thinking_and_restored_in_answer(self):
        self.svc.think_eos_ban = True
        c = self.chat(logit_bias={str(ord("x")): -5.0, str(self.im_end): 2.0})
        self.assertEqual(len(self.engine.prompts), 2)
        self.assertEqual(
            self.engine.samplings[0]["logit_bias"],
            {ord("x"): -5.0, self.im_end: -100.0, self.eot_id: -100.0},
        )
        self.assertEqual(
            self.engine.samplings[1]["logit_bias"],
            {str(ord("x")): -5.0, str(self.im_end): 2.0},
        )
        self.assertEqual(c["message"]["content"], "The answer.")

    def test_non_thinking_request_is_not_banned_or_split(self):
        self.svc.think_eos_ban = True
        self.engine.passes = [self.tok.encode("Direct.", parse_special=False) + [self.im_end]]
        c = self.chat(chat_template_kwargs={"enable_thinking": False})
        self.assertEqual(len(self.engine.prompts), 1)
        self.assertNotIn("logit_bias", self.engine.samplings[0] or {})
        self.assertEqual(c["message"]["content"], "Direct.")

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
        self.assertEqual(self.svc._think_ban_ids(), (self.im_end, self.eot_id))
        c = self.chat()
        self.assertEqual(len(self.engine.prompts), 2)
        self.assertEqual(self.engine.samplings[0]["logit_bias"], {self.im_end: -100.0, self.eot_id: -100.0})
        self.assertNotIn("logit_bias", self.engine.samplings[1] or {})
        self.assertEqual(c["message"]["content"], "The answer.")

    def test_clears_thinking_budget_hold_after_natural_close_think(self):
        self.svc.think_eos_ban = True
        self.engine.can_hold = True
        c = self.chat(reasoning_budget_tokens=100)
        self.assertEqual(len(self.engine.prompts), 2)
        self.assertIn(HOLD_KEY, self.engine.samplings[0])
        self.assertEqual(self.engine.samplings[0]["logit_bias"], {self.im_end: -100.0, self.eot_id: -100.0})
        self.assertNotIn(HOLD_KEY, self.engine.samplings[1] or {})
        self.assertNotIn("logit_bias", self.engine.samplings[1] or {})
        self.assertEqual(c["message"]["content"], "The answer.")

    def test_thinking_budget_wrap_up_resumes_unbiased(self):
        self.svc.think_eos_ban = True
        self.engine.passes = [
            self.tok.encode("Long reasoning " * 10, parse_special=False),
            self.tok.encode("Wrapped answer.", parse_special=False) + [self.im_end],
        ]
        c = self.chat(reasoning_budget_tokens=20)
        self.assertEqual(len(self.engine.prompts), 2)
        self.assertEqual(self.engine.samplings[0]["logit_bias"], {self.im_end: -100.0, self.eot_id: -100.0})
        self.assertNotIn("logit_bias", self.engine.samplings[1] or {})
        self.assertEqual(c["message"]["content"], "Wrapped answer.")
        self.assertEqual(c["finish_reason"], "stop")

    def test_max_tokens_reached_at_close_think_does_not_start_empty_pass(self):
        self.svc.think_eos_ban = True
        # "ok</think>" is 3 tokens in ThinkByteTokenizer (o, k, </think>)
        self.engine.passes = [self.tok.encode("ok</think>ignored", parse_special=True)]
        c = self.chat(max_tokens=3)
        self.assertEqual(len(self.engine.prompts), 1)
        self.assertEqual(c["message"]["reasoning_content"], "ok")
        self.assertEqual(c["finish_reason"], "length")

    def test_tool_call_after_close_think_continues_unbiased(self):
        self.svc.think_eos_ban = True
        tools = [{"type": "function", "function": {"name": "ping", "parameters": {"type": "object", "properties": {}}}}]
        self.engine.passes = [
            self.tok.encode("Need ping.</think>\n<tool_call>\n<function=ping>", parse_special=True),
            self.tok.encode("\n<tool_call>\n<function=ping>\n</function>\n</tool_call>", parse_special=False) + [self.im_end],
        ]
        c = self.chat(tools=tools)
        self.assertEqual(len(self.engine.prompts), 2)
        self.assertEqual(self.engine.samplings[0]["logit_bias"], {self.im_end: -100.0, self.eot_id: -100.0})
        self.assertNotIn("logit_bias", self.engine.samplings[1] or {})
        self.assertEqual(c["finish_reason"], "tool_calls")
        self.assertEqual(c["message"]["tool_calls"][0]["function"]["name"], "ping")

    def test_forced_tool_choice_opens_call_and_resumes_unbiased(self):
        self.svc.think_eos_ban = True
        tools = [{"type": "function", "function": {"name": "ping", "parameters": {"type": "object", "properties": {}}}}]
        self.engine.passes = [
            self.tok.encode("Call ping.</think>\n\n", parse_special=True),
            self.tok.encode("\n</function>\n</tool_call>", parse_special=False) + [self.im_end],
        ]
        c = self.chat(tools=tools, tool_choice={"type": "function", "function": {"name": "ping"}})
        self.assertEqual(len(self.engine.prompts), 2)
        self.assertEqual(self.engine.samplings[0]["logit_bias"], {self.im_end: -100.0, self.eot_id: -100.0})
        self.assertNotIn("logit_bias", self.engine.samplings[1] or {})
        self.assertEqual(c["finish_reason"], "tool_calls")
        self.assertEqual(c["message"]["tool_calls"][0]["function"]["name"], "ping")


if __name__ == "__main__":
    unittest.main()
