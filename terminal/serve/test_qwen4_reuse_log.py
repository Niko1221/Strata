"""Qwen4 on strata-q4-lite: the engine log's `qwen4 reuse:` line names why a prompt was or was not checked.  A pass the server starts
itself (the answer after a thinking cut by its limit, a forced tool call, a retry) names itself, and a prompt nobody recorded a reason
for says so, instead of a skip reason that sends people looking for pictures or another endpoint (#7966).

    python -m unittest serve.test_qwen4_reuse_log
"""
from __future__ import annotations

import io
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

TERMINAL = Path(__file__).resolve().parents[1]
if str(TERMINAL) not in sys.path:
    sys.path.insert(0, str(TERMINAL))

from serve import server  # noqa: E402


class ReuseLogReason(unittest.TestCase):

    def log_line(self, why, n_prompt=1000):
        eng = SimpleNamespace(q4s_why=why, reused=0, log=io.StringIO())
        server.StrataEngine._q4s_log(eng, n_prompt, 12)
        return eng.log.getvalue()

    def test_no_reason_recorded_says_so(self):
        line = self.log_line(None)
        self.assertIn("no reason recorded for this prompt", line)
        self.assertNotIn("pictures", line)

    def test_a_server_pass_names_itself(self):
        eng = SimpleNamespace(q4s_engine=True)
        server.Service._q4s_note(SimpleNamespace(engine=eng), list(range(1000)),
                                 "the server's own pass: the answer after the thinking was cut by its limit")
        self.assertIn("the server's own pass: the answer after", self.log_line(eng.q4s_why))

    def test_another_prompt_does_not_take_the_reason(self):
        self.assertIn("no reason recorded", self.log_line((1000, "extends what is held"), n_prompt=5000))

    def test_other_engines_get_no_reason(self):
        eng = SimpleNamespace(q4s_engine=False)
        server.Service._q4s_note(SimpleNamespace(engine=eng), [1, 2, 3], "x")
        self.assertFalse(hasattr(eng, "q4s_why"))


if __name__ == "__main__":
    unittest.main()
