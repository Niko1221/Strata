"""Qwen4 on strata-q4-lite: a thinking cut by its budget (or pass limit) continues from what the engine holds.  strata-q4-lite cannot pause at a token: the
STOP that ends the cut pass lets it make a few more tokens, which it keeps, so a next pass of prompt + the server's tokens + the wrap-up parted from what it
held and the whole prompt was read again (#7966).  Service._q4s_overrun gives those tokens back so the next pass's prompt keeps them before the wrap-up.

    python -m unittest serve.test_q4s_overrun
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

TERMINAL = Path(__file__).resolve().parents[1]
if str(TERMINAL) not in sys.path:
    sys.path.insert(0, str(TERMINAL))

from serve import server  # noqa: E402


_REUSE = None


def setUpModule():          # the reuse check is opt-in (server.qwen4_reuse_on): on for these tests, as it was before the switch
    global _REUSE
    from unittest import mock as _mock
    _REUSE = _mock.patch.dict("os.environ", {"STRATA_QWEN4_REUSE": "1"})
    _REUSE.start()


def tearDownModule():
    _REUSE.stop()

STOP_ID, THINK_END_ID = 2, 4


class Tok:
    def encode(self, text, parse_special=False):
        return [THINK_END_ID] if text == "</think>" else [99]


def service(held, proc="p", q4s=True):
    eng = SimpleNamespace(q4s_engine=q4s, proc=proc, q4s_resident=held)
    svc = SimpleNamespace(engine=eng, stop_ids={STOP_ID}, tok=Tok(), think_end="</think>")
    return lambda prompt, seg: server.Service._q4s_overrun(svc, prompt, seg)


class Overrun(unittest.TestCase):
    PROMPT, SEG = [10, 11, 12, 13], [20, 21, 22]

    def test_tokens_made_after_the_stop_are_given_back(self):
        f = service(("p", self.PROMPT + self.SEG + [23, 24, 25]))
        self.assertEqual(f(self.PROMPT, self.SEG), [23, 24, 25])

    def test_none_made_after_the_stop(self):
        self.assertEqual(service(("p", self.PROMPT + self.SEG))(self.PROMPT, self.SEG), [])

    def test_held_tokens_that_differ_are_not_used(self):
        self.assertEqual(service(("p", self.PROMPT + [20, 99, 22, 23]))(self.PROMPT, self.SEG), [])
        self.assertEqual(service(("p", [10, 11, 77, 13] + self.SEG + [23]))(self.PROMPT, self.SEG), [])

    def test_a_stop_id_or_think_end_in_them_is_not_used(self):
        self.assertEqual(service(("p", self.PROMPT + self.SEG + [23, STOP_ID]))(self.PROMPT, self.SEG), [])
        self.assertEqual(service(("p", self.PROMPT + self.SEG + [THINK_END_ID, 23]))(self.PROMPT, self.SEG), [])

    def test_too_many_is_not_a_stop_lag(self):
        many = list(range(100, 100 + server.Q4S_OVERRUN_MAX + 1))
        self.assertEqual(service(("p", self.PROMPT + self.SEG + many))(self.PROMPT, self.SEG), [])

    def test_another_engine_or_process_or_nothing_held(self):
        held = ("p", self.PROMPT + self.SEG + [23])
        self.assertEqual(service(held, q4s=False)(self.PROMPT, self.SEG), [])
        self.assertEqual(service(held, proc="restarted")(self.PROMPT, self.SEG), [])
        self.assertEqual(service(None)(self.PROMPT, self.SEG), [])


class ReuseLogReason(unittest.TestCase):
    """The engine log's `qwen4 reuse:` line names why a prompt was or was not checked; a prompt nobody recorded a reason for says so,
    instead of a skip reason that sends people looking for pictures or another endpoint (#7966)."""

    def log_line(self, why, n_prompt=1000):
        import io
        eng = SimpleNamespace(q4s_why=why, reused=0, log=io.StringIO())
        server.StrataEngine._q4s_log(eng, n_prompt, 12)
        return eng.log.getvalue()

    def test_no_reason_recorded_says_so(self):
        line = self.log_line(None)
        self.assertIn("no reason recorded for this prompt", line)
        self.assertNotIn("pictures", line)

    def test_a_server_pass_names_itself(self):
        eng = SimpleNamespace(q4s_engine=True)
        svc = SimpleNamespace(engine=eng)
        server.Service._q4s_note(svc, list(range(1000)), "the server's own pass: the answer after the thinking was cut by its limit")
        self.assertIn("the server's own pass: the answer after", self.log_line(eng.q4s_why))

    def test_another_prompt_does_not_take_the_reason(self):
        self.assertIn("no reason recorded", self.log_line((1000, "extends what is held"), n_prompt=5000))

    def test_other_engines_get_no_reason(self):
        eng = SimpleNamespace(q4s_engine=False)
        server.Service._q4s_note(SimpleNamespace(engine=eng), [1, 2, 3], "x")
        self.assertFalse(hasattr(eng, "q4s_why"))


if __name__ == "__main__":
    unittest.main()
