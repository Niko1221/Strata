"""Regression: the client->template reasoning-effort map follows the model's template vocabulary.

Qwen4-35B-A3B's template knows off/low/high/xhigh (no medium, a distinct high); Flash-Next's knows
low/medium/xhigh (high means xhigh). use_template_efforts maps each client word to an accepted template
word, so 'medium' is not rejected and 'high' is not silently turned into xhigh on Qwen4-35B-A3B.

    python -m unittest tests.terminal.test_effort_levels
"""
from __future__ import annotations

import unittest

import serve.frontend as F


class EffortLevels(unittest.TestCase):
    def tearDown(self):
        F.use_family(None)                      # restore the default Qwen table for the next test

    def test_qwen4_vocabulary(self):
        F.use_template_efforts(("off", "low", "high", "xhigh"))
        self.assertEqual(F.EFFORT["high"], "high")        # a distinct high, not xhigh
        self.assertEqual(F.EFFORT["medium"], "high")      # no Qwen4 'medium': the nearest accepted word
        self.assertEqual(F.EFFORT["xhigh"], "xhigh")
        self.assertEqual(F.effort_kwargs("medium"), {"reasoning_effort": "high"})
        self.assertEqual(F.effort_kwargs("high"), {"reasoning_effort": "high"})
        self.assertEqual(F.effort_kwargs("off"), {"enable_thinking": False})
        self.assertEqual(F.budget_effort(4096), {"reasoning_effort": "high"})   # not the rejected 'medium'
        self.assertEqual(F.budget_effort(1000), {"reasoning_effort": "low"})

    def test_flash_next_vocabulary_unchanged(self):
        F.use_template_efforts(("low", "medium", "xhigh"))
        self.assertEqual(F.EFFORT["high"], "xhigh")       # Flash-Next: high means xhigh, as before
        self.assertEqual(F.EFFORT["medium"], "medium")
        self.assertEqual(F.effort_kwargs("high"), {"reasoning_effort": "xhigh"})
        self.assertEqual(F.effort_kwargs("medium"), {"reasoning_effort": "medium"})

    def test_empty_detection_keeps_the_family_default(self):
        F.use_family(None)
        before = dict(F.EFFORT)
        F.use_template_efforts(())
        self.assertEqual(F.EFFORT, before)

    def test_unknown_word_is_still_a_400(self):
        F.use_template_efforts(("off", "low", "high", "xhigh"))
        with self.assertRaises(ValueError):
            F.effort_kwargs("bogus")


if __name__ == "__main__":
    unittest.main()
