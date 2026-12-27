"""A spent thinking budget on DeepSeek-V4.1-Flash: the next turn's history continues the stream the engine holds.

The DeepSeek template renders an assistant turn as reasoning_content + "</think>" + content, and its DSML tool calls
follow after their own blank line.  The former wrap-up (`...answer.\\n</think>\\n\\n`) put line breaks around </think>
that the next turn never renders, so the rebuilt prompt diverged just before the end of the cached stream and the engine
had no restore point to reuse (the whole prompt was read again).  No engine, no tokenizer: only the rendered text is
compared, through Service.render_prompt with the vendored template.
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

TERMINAL = Path(__file__).resolve().parents[1]
if str(TERMINAL) not in sys.path:
    sys.path.insert(0, str(TERMINAL))

from serve import dsml  # noqa: E402
from serve import frontend as FE  # noqa: E402
from serve import server  # noqa: E402
from serve.server_parts.base import REASONING_WRAP_UP  # noqa: E402

FIRST = [{"role": "user", "content": "Which is larger, 17*23 or 19*21?"}]
TOOLS = [{"name": "calc", "description": "calculate", "parameters": {"type": "object", "properties": {"expr": {"type": "string"}}}}]
THOUGHT = "17*23 = 391 and 19*21 = 399, so the second one is larger."
ANSWER = "19×21 = 399 is larger than 17×23 = 391."


class Ds41WrapUp(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ct = FE.ChatTemplate(dsml.FIXTURE_TEMPLATE)

    def setUp(self):
        self.addCleanup(FE.use_family, None)

    def service(self):
        class Tok:
            @staticmethod
            def encode(text, parse_special=True):
                return []

        svc = object.__new__(server.Service)
        svc.hy4, svc.ling32, svc.nemochonk, svc.muse, svc.inkling = False, False, False, False, False
        svc.effort_end = False
        svc.template, svc.stop_ids, svc.think_end, svc.tok = self.ct, set(), server.THINK_END, Tok()
        svc.set_family("deepseek41")
        return svc

    def stream_and_next_turn(self, wrap):
        svc = self.service()
        stream = svc.render_prompt(FIRST, TOOLS, {"reasoning_effort": 1}) + THOUGHT + wrap + ANSWER + "<｜end▁of▁sentence｜>"
        reasoning, _, content = (THOUGHT + wrap + ANSWER).partition("</think>")
        content = content.lstrip("\n")      # the parser drops newlines right after </think> from the visible content
        history = FIRST + [{"role": "assistant", "content": content, "reasoning_content": reasoning},
                           {"role": "user", "content": "Thanks. Now say OK."}]
        return stream, svc.render_prompt(history, TOOLS, {"reasoning_effort": 1})

    def test_the_next_turn_continues_a_ds41_wrap_up(self):
        stream, nxt = self.stream_and_next_turn(self.service().wrap_up_text(None))
        self.assertTrue(nxt.startswith(stream), "the next turn's prompt does not start with the held stream")

    def test_extra_newlines_around_the_closer_break_the_next_turn(self):
        stream, nxt = self.stream_and_next_turn(REASONING_WRAP_UP)
        self.assertFalse(nxt.startswith(stream))

    def test_the_ds41_wrap_up_is_the_exact_closer(self):
        self.assertEqual(self.service().wrap_up_text(None), "</think>")


class Ds41DefaultBudget(unittest.TestCase):
    def service(self, configured=False, budget=0):
        svc = object.__new__(server.Service)
        svc.family, svc.shared, svc.config_effort = "deepseek41", {}, "low"
        svc.reasoning_budget_tokens, svc.reasoning_budget_configured = budget, configured
        return svc

    def test_defaults_follow_effort_levels(self):
        svc = self.service()
        self.assertEqual(svc.reasoning_budget({}), 16384)
        self.assertEqual(svc.reasoning_budget({"reasoning_effort": "low"}), 16384)
        self.assertEqual(svc.reasoning_budget({"reasoning_effort": "medium"}), 24576)
        self.assertEqual(svc.reasoning_budget({"reasoning_effort": "high"}), 32768)
        self.assertEqual(svc.reasoning_budget({"reasoning_effort": 100}), 32768)

    def test_request_and_config_override_the_default(self):
        svc = self.service()
        self.assertEqual(svc.reasoning_budget({"reasoning_budget_tokens": 512}), 512)
        self.assertIsNone(svc.reasoning_budget({"reasoning_budget_tokens": 0}))
        self.assertIsNone(self.service(configured=True, budget=0).reasoning_budget({}))
        self.assertEqual(self.service(configured=True, budget=2048).reasoning_budget({}), 2048)


if __name__ == "__main__":
    unittest.main()
