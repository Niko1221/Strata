"""#7241 / REPROC: serve's slot choice for Inkling-2-Mini must use the position where the ENGINE takes its prompt-end checkpoint.

With `--tail-role-token` (the app writes "effort_position": "end" for every model) a request at a non-default thinking level ends with a level turn
(`<|message_system|>...Thinking effort level: X<|end_message|>`); the engine puts the checkpoint one token in front of that turn (ink_serve.h
`prompt_ckpt_position`), because the next request's history does not carry the old level turn.  `_slot_prefix` used prompt_len - 1, found no held
prefix in the chat's slot for such a prompt, and sent the follow-up to another slot: a full re-read at step 2 and after every answer that was not an
exact continuation of the held stream (measured on an RTX 3060, two slots, medium level: 0 of 11,151 cached, 29 s).

    python -m pytest serve/test_inkling_ckpt_position.py
"""
from __future__ import annotations

import sys
import types
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from serve import inkling_dialect as D  # noqa: E402
from serve import server  # noqa: E402

TAIL = 200002        # the id of <|message_system|> (the engine's --tail-role-token)
OTHER = 7            # any other token


def head(n=40):
    """a prompt head: more than 16 tokens, with a system turn at the very start (not a tail: it is within the first 16)"""
    return [TAIL] + [1000 + i for i in range(n - 1)]


def level_turn(level_id):
    return [TAIL, 300, 301, 302, level_id, 303]       # <|message_system|> <|content_text|> Thinking effort level: X <|end_message|> (toy ids)


class CkptPosition(unittest.TestCase):
    """The engine's rule (ink_serve.h): prompt_len - 1, or one token in front of a TAIL token that starts within the last 64 tokens after the first 16."""

    def test_without_a_tail_token_it_is_the_last_tokens_place(self):
        ids = head() + [5, 6, 7]
        self.assertEqual(D.ckpt_position(ids, -1), len(ids) - 1)
        self.assertEqual(D.ckpt_position(ids, None), len(ids) - 1)

    def test_a_prompt_with_no_trailing_turn_is_the_default_position(self):
        ids = head() + [5, 6, 7, 8]
        self.assertEqual(D.ckpt_position(ids, TAIL), len(ids) - 1)

    def test_a_trailing_level_turn_moves_it_in_front_of_that_turn(self):
        ids = head() + [5, 6, 7, 8] + level_turn(401)
        start = len(ids) - len(level_turn(401))
        self.assertEqual(D.ckpt_position(ids, TAIL), start - 1)

    def test_the_last_tail_token_wins_and_one_beyond_64_tokens_does_not_count(self):
        ids = head() + [5] * 10 + level_turn(401) + [6] * 3 + level_turn(402)
        self.assertEqual(D.ckpt_position(ids, TAIL), len(ids) - len(level_turn(402)) - 1)
        far = head() + level_turn(401) + [OTHER] * 70
        self.assertEqual(D.ckpt_position(far, TAIL), len(far) - 1, "a turn that starts more than 64 tokens from the end is no tail")

    def test_a_system_turn_within_the_first_16_tokens_is_no_tail(self):
        ids = [OTHER] * 3 + [TAIL] + [OTHER] * 10          # starts at index 3
        self.assertEqual(D.ckpt_position(ids, TAIL), len(ids) - 1)

    def test_the_tail_token_of_the_engine_arguments(self):
        self.assertEqual(D.tail_role_token_of(["--native", "m", "--tail-role-token", "200002"]), 200002)
        self.assertEqual(D.tail_role_token_of(["--native", "m"]), -1)
        self.assertEqual(D.tail_role_token_of(["--tail-role-token"]), -1)
        self.assertEqual(D.tail_role_token_of(["--tail-role-token", "x"]), -1)


def slot_prefix(held, prompt_of_slot, new_prompt, tail):
    """serve's StrataEngine._slot_prefix for an Inkling engine, on a stand-in with the one slot's state."""
    eng = types.SimpleNamespace(slot_held=[list(held)], slot_prompt=[list(prompt_of_slot)], inkling_engine=True, tail_role_token=tail)
    return server.StrataEngine._slot_prefix(eng, 0, list(new_prompt), {})


class SlotPrefix(unittest.TestCase):
    def conversation(self, level_id):
        """request 1 (history H1 + the level turn) and its answer, then request 2 (H1 + answer + a tool result, then the level turn again)."""
        h1 = head() + [11, 12, 13, 14]
        answer = [21, 22, 23]
        p1 = h1 + (level_turn(level_id) if level_id else [])
        held = p1 + answer                                   # what slot 0 holds after request 1: the prompt and what it decoded
        p2 = h1 + [31, 32, 33] + [41, 42, 43, 44] + (level_turn(level_id) if level_id else [])   # the history re-rendered (without the old level turn)
        return p1, held, p2, h1

    def test_default_level_continues_the_held_stream_or_the_checkpoint(self):
        # no level turn: the next prompt is the held stream plus more, or (when the re-rendered answer differs) the prompt-end checkpoint
        p1, held, _, _ = self.conversation(None)
        exact = held + [41, 42]
        self.assertEqual(slot_prefix(held, p1, exact, TAIL), len(held))
        differs = p1 + [31, 32, 33] + [41, 42]
        self.assertEqual(slot_prefix(held, p1, differs, TAIL), len(p1) - 1)
        self.assertEqual(slot_prefix(held, p1, differs, -1), len(p1) - 1, "an engine without --tail-role-token: the same")

    def test_a_trailing_level_turn_finds_the_chats_slot(self):
        p1, held, p2, h1 = self.conversation(401)
        want = len(h1) - 1                                  # the checkpoint: one token in front of the level turn, which starts right after h1
        self.assertEqual(slot_prefix(held, p1, p2, TAIL), want, "the history up to the old level turn is the held prefix")
        self.assertGreater(want, len(head()))
        # the old rule (prompt_len - 1) found nothing here: that was the bug
        self.assertEqual(slot_prefix(held, p1, p2, -1), 0)

    def test_a_request_at_another_level_still_finds_it(self):
        p1, held, _, h1 = self.conversation(401)
        p2_other_level = h1 + [31, 32, 33] + level_turn(402)       # the same history, asked at another level
        self.assertEqual(slot_prefix(held, p1, p2_other_level, TAIL), len(h1) - 1)

    def test_an_unrelated_prompt_has_no_prefix(self):
        p1, held, _, _ = self.conversation(401)
        title = [TAIL] + [900 + i for i in range(30)] + level_turn(403)
        self.assertEqual(slot_prefix(held, p1, title, TAIL), 0)

    def test_an_empty_slot_has_none(self):
        self.assertEqual(slot_prefix([], [], head() + [1, 2], TAIL), 0)


if __name__ == "__main__":
    unittest.main()
