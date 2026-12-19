"""`prompt_cache_key` never routes a request to a slot.  Codex sends one on every request, for every model; a slot is chosen by what it holds of the prompt (StrataEngine.pick_slot) and
by nothing a client writes.  An earlier version let the key break ties; the review found that it won ties with no shared tokens, kept pointing at a slot another request had reused, and
overrode Inkling's slot-0 drafter preference and the group hole-filling, so it was taken out.  These tests pin the five situations it got wrong: the rules' own choice stands."""
from __future__ import annotations

import inspect
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve.server import StrataEngine  # noqa: E402


def engine(batch=3, groups=1, gs=0):
    e = object.__new__(StrataEngine)
    e.batch = batch
    e.slot_order = list(range(batch))
    e.slot_busy = [False] * batch
    e.slot_held = [[] for _ in range(batch)]
    e.slot_prompt = [[] for _ in range(batch)]
    e.slot_used = [0.0] * batch
    e.slot_gs = gs
    e.slot_groups = groups
    e.slot_group = [0] * batch
    e.info = {}
    return e


class NoKeyRouting(unittest.TestCase):
    def test_pick_slot_takes_no_key_and_nothing_remembers_one(self):
        self.assertEqual(list(inspect.signature(StrataEngine.pick_slot).parameters), ["self", "prompt", "patience_until"])
        for gone in ("note_cache_key", "cache_key_of", "_pick_slot"):
            self.assertFalse(hasattr(StrataEngine, gone), gone)

    def test_a_tie_and_zero_shared_tokens_are_the_rules_choice(self):
        e = engine()
        self.assertEqual(e.pick_slot([1, 2, 3]), 0)                          # nothing held anywhere: the first slot
        e.slot_held[2] = [9, 9, 9]                                          # a slot with something else in it is not touched for a request that shares nothing with it
        self.assertEqual(e.pick_slot([1, 2, 3]), 0)

    def test_the_longest_held_start_wins_and_a_slot_another_conversation_reused_is_not_this_ones(self):
        e = engine()
        e.slot_held[1] = [1, 2, 3, 4]
        self.assertEqual(e.pick_slot([1, 2, 3, 4, 5]), 1)
        e.slot_held[1] = [7, 7, 7, 7]                                       # another conversation took slot 1 over: it holds nothing of this prompt now
        self.assertEqual(e.pick_slot([1, 2, 3, 4, 5]), 0)

    def test_inkling_keeps_its_slot_zero_preference(self):
        e = engine()
        e.inkling_engine = True
        e.info = {"drafting": "dflash2"}
        e.slot_held[2] = [1, 2]                                             # a short held start: the drafter's slot 0 still wins (SLOT0_PREFIX_MAX)
        self.assertEqual(e.pick_slot([1, 2, 3]), 0)

    def test_pipelined_groups_fill_the_hole_first(self):
        e = engine(batch=4, groups=2, gs=2)
        e.slot_order = [0, 2, 1, 3]
        e.slot_busy = [False, True, False, False]
        e.slot_group = [0, 0, 1, 1]
        # slot 0 sits below the busy slot 1 of its group: filling that hole costs no extra row, whatever else the request shares
        e.slot_held[3] = [1, 2, 3]
        self.assertEqual(e.pick_slot([1, 2, 3, 4]), 0)


if __name__ == "__main__":
    unittest.main()
