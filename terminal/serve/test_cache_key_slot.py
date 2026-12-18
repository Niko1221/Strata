"""`prompt_cache_key` as a slot-routing hint (StrataEngine.pick_slot / cache_key_of / note_cache_key), no engine needed.  The key only breaks ties: a request still reads from the slot whose
held tokens share the longest start with its prompt, and a key is never a way to read another conversation's cache."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve.server import StrataEngine  # noqa: E402


def engine(batch=3):
    e = object.__new__(StrataEngine)
    e.batch = batch
    e.slot_order = list(range(batch))
    e.slot_busy = [False] * batch
    e.slot_held = [[] for _ in range(batch)]
    e.slot_used = [0.0] * batch
    e.slot_gs = 0
    e.slot_groups = 1
    e.slot_group = [0] * batch
    return e


class CacheKeySlot(unittest.TestCase):
    def test_the_key_is_a_short_digest_or_none(self):
        k = StrataEngine.cache_key_of({"prompt_cache_key": "conv-1"})
        self.assertEqual(len(k), 16)
        self.assertEqual(k, StrataEngine.cache_key_of({"prompt_cache_key": "conv-1"}))
        self.assertNotEqual(k, StrataEngine.cache_key_of({"prompt_cache_key": "conv-2"}))
        for bad in (None, {}, {"prompt_cache_key": ""}, {"prompt_cache_key": 5}, {"prompt_cache_key": ["a"]}):
            self.assertIsNone(StrataEngine.cache_key_of(bad))
        self.assertIsNone(StrataEngine.cache_key_of("not a dict"))

    def test_the_same_key_goes_back_to_its_slot_when_it_is_free_and_nothing_else_is_longer(self):
        e = engine()
        key = StrataEngine.cache_key_of({"prompt_cache_key": "chat-A"})
        self.assertEqual(e.pick_slot([1, 2, 3], key=key), 0)               # nothing held anywhere: the usual rule (the first slot)
        e.note_cache_key(key, 2)                                            # the key was last served by slot 2
        self.assertEqual(e.pick_slot([1, 2, 3], key=key), 2)                # free, and not worse than the slot the rules chose
        self.assertEqual(e.pick_slot([1, 2, 3]), 0)                        # no key: the rules as before
        e.slot_busy[2] = True
        self.assertEqual(e.pick_slot([1, 2, 3], key=key), 0)                # busy: never waited for

    def test_a_longer_held_start_wins_over_the_key(self):
        e = engine()
        key = StrataEngine.cache_key_of({"prompt_cache_key": "chat-A"})
        e.note_cache_key(key, 2)
        e.slot_held[1] = [1, 2, 3, 4]                                       # slot 1 holds this very conversation's start
        self.assertEqual(e.pick_slot([1, 2, 3, 4, 5], key=key), 1)          # the key does not steal it away: the cache is the prompt's, not the key's

    def test_the_memory_of_keys_is_bounded_and_recent_first(self):
        e = engine()
        for i in range(StrataEngine.CACHE_KEYS_MAX + 10):
            e.note_cache_key(f"k{i}", i % 3)
        slots = e.__dict__["cache_key_slots"]
        self.assertEqual(len(slots), StrataEngine.CACHE_KEYS_MAX)
        self.assertNotIn("k0", slots)
        self.assertIn(f"k{StrataEngine.CACHE_KEYS_MAX + 9}", slots)
        e.note_cache_key(None, 1)                                           # no key: nothing remembered


if __name__ == "__main__":
    unittest.main()
