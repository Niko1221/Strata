"""Reasoning wrap-up, `reasoning_close_retry`, and `reasoning_loop_recovery` for NemoChonk.

    python -m unittest serve/test_nemochonk_reasoning_guards.py
"""
from __future__ import annotations

import io
import sys
import threading
import unittest
from contextlib import redirect_stdout
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from serve import nemochonk_dialect  # noqa: E402
from serve.server import ByteTokenizer, Service  # noqa: E402


class NemochonkTokenizer(ByteTokenizer):
    SPECIALS = [
        "<s>",
        "</s>",
        "[INST]",
        "[/INST]",
        "[SYSTEM_PROMPT]",
        "[/SYSTEM_PROMPT]",
        "[MODEL_SETTINGS]",
        "[/MODEL_SETTINGS]",
        "[THINK]",
        "[/THINK]",
        "[TOOL_CALLS]",
        "[ARGS]",
    ]
    special_ids = {"bos": 256, "eos": 257}


class ScriptedEngine:
    nemochonk_engine = True
    batch = 0
    can_hold = False
    can_hold_batch = False
    max_context = 65536

    def __init__(self, tok: NemochonkTokenizer, responder):
        self.tok = tok
        self.responder = responder
        self.last = {}
        self.prompts: list[str] = []

    def generate(self, ids, max_new, sampling, cancel, embeddings=None):
        prompt = self.tok.decode(list(ids))
        self.prompts.append(prompt)
        reply = self.responder(prompt, len(self.prompts))
        out = self.tok.encode(reply, parse_special=True)
        sent = 0
        for t in out[:max_new]:
            if cancel.is_set():
                break
            sent += 1
            yield t
        self.last = {"finish": "stop", "prompt": len(ids), "gen": sent}


def _run_service(responder, *, max_new=256, sampling=None, close_retry=False, loop_recovery=False):
    tok = NemochonkTokenizer()
    eng = ScriptedEngine(tok, responder)
    svc = Service(eng, tok, None, "nemochonk-test")
    svc.set_family("nemochonk")
    svc.reasoning_close_retry = close_retry
    svc.reasoning_loop_recovery = loop_recovery
    ids, thinking, mn = svc.prepare(
        [{"role": "user", "content": "Question"}],
        None,
        {"reasoning_effort": "low"},
        max_new=max_new,
    )
    events = []
    done = None
    buf = io.StringIO()
    with redirect_stdout(buf):
        for kind, payload in svc.run(ids, thinking, None, mn, sampling or {"temperature": 0.0}, threading.Event()):
            if kind == "event":
                events.append(payload)
            elif kind == "done":
                done = payload
    reasoning = "".join(e.text for e in events if e.kind == "reasoning" and e.text)
    content = "".join(e.text for e in events if e.kind == "content" and e.text)
    return reasoning, content, done, eng.prompts, buf.getvalue()


class TestNemochonkReasoningGuards(unittest.TestCase):
    def test_wrap_up_omits_qwen_double_newline(self):
        def responder(prompt, pass_n):
            if pass_n == 1:
                return "[THINK]" + ("step " * 40) + "[/THINK]Never reached.</s>"
            self.assertTrue(prompt.endswith(nemochonk_dialect.REASONING_WRAP_UP), prompt)
            self.assertFalse(prompt.endswith("[/THINK]\n\n"))
            return "Sunny.</s>"

        reasoning, content, done, prompts, _ = _run_service(
            responder,
            max_new=256,
            sampling={"temperature": 0.0, "reasoning_budget_tokens": 12},
        )
        self.assertEqual(len(prompts), 2)
        self.assertTrue(reasoning.startswith("step "))
        self.assertEqual(content, "Sunny.")
        self.assertEqual(done["finish"], "stop")

    def test_reasoning_close_retry_recovers_empty_stop_inside_think(self):
        def responder(prompt, pass_n):
            if pass_n == 1:
                return "[THINK]Stopped too early.</s>"
            self.assertEqual(pass_n, 2)
            self.assertTrue(prompt.endswith("[THINK]Stopped too early.\n[/THINK]"), prompt)
            return "Actual answer.</s>"

        reasoning, content, done, prompts, _ = _run_service(
            responder,
            close_retry=True,
        )
        self.assertEqual(len(prompts), 2)
        self.assertIn("Stopped too early.", reasoning)
        self.assertEqual(content, "Actual answer.")
        self.assertEqual(done["finish"], "stop")

    def test_reasoning_loop_recovery_stop_breaks_repeated_thinking(self):
        phrase = "checking the exact same branch condition again and again without making progress "
        repeated_reply = "[THINK]" + (phrase * 220) + "[/THINK]Too late.</s>"

        def responder(prompt, pass_n):
            return repeated_reply

        reasoning, content, done, prompts, log = _run_service(
            responder,
            max_new=25000,
            loop_recovery="stop",
        )
        self.assertEqual(len(prompts), 1)
        self.assertEqual(content, "")
        self.assertEqual(done["finish"], "length")
        self.assertLess(done["completion_tokens"], len(repeated_reply))
        self.assertIn("repeated the same passages", log)

    def test_max_tokens_inside_think_logs_budget_hint(self):
        def responder(prompt, pass_n):
            return "[THINK]" + ("x" * 200)

        _, content, done, _, log = _run_service(responder, max_new=40)
        self.assertEqual(content, "")
        self.assertEqual(done["finish"], "length")
        self.assertIn("reached max tokens while still thinking", log)


if __name__ == "__main__":
    unittest.main()
