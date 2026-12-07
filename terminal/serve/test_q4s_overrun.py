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


if __name__ == "__main__":
    unittest.main()
