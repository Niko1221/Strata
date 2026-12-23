"""STRATA_HY4_REPLY_REUSE=1: a finished reply comes back in the next prompt with the tokens the engine generated, when its text is exactly the same.

A reply is not always cut into tokens the way the tokenizer cuts its text, so the next turn's prompt can part from what the engine holds in the middle of an old reply
although not one character changed.  The rule tested here: put the generated tokens back only for identical text; one changed space keeps the prompt as encoded.

    python -m pytest serve/test_hy4_reply_reuse.py
"""
from __future__ import annotations

import json
import os
import sys
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "serve"))
sys.path.insert(0, str(ROOT))
import test_hy4_serve_e2e as E2E  # noqa: E402  (its TestCase stays in its module: nothing of it runs twice)
from serve.server import Service  # noqa: E402

END = 0


class Toy:
    """id -> text; two ids can spell what one other id spells."""
    TEXT = {END: b"", 1: b"<user>", 2: b"<reply>", 3: b"h", 4: b"ello", 5: b"hello", 6: b" ", 7: b"a", 8: b"b", 9: b"a b", 10: b"ab", 11: b'"', 12: b"bye", 13: b"\n",
            14: b"\xc3", 15: b"\xa9", 16: b"\xa8", 17: b"\xc3\xa9", 18: b"\xa9"}   # 14 + 15 = 17 = e-acute, 14 + 16 = e-grave; 18 spells what 15 does

    def decode(self, ids, errors="replace"):
        return b"".join(self.TEXT[i] for i in ids).decode("utf-8", errors)


def service(*held):
    s = Service.__new__(Service)
    s.tok, s.stop_ids, s._hy4_prev = Toy(), {END}, []
    for prompt, reply in held:
        s._hy4_remember(prompt, reply)
    return s


class Splice(unittest.TestCase):
    def test_the_same_text_in_other_tokens_gets_the_generated_tokens_back(self):
        s = service(([1, 7, END, 2], [3, 4, END]))
        self.assertEqual(s._hy4_splice_reply([1, 7, END, 2, 5, END, 1, 8, END, 2]), [1, 7, END, 2, 3, 4, END, 1, 8, END, 2])

    def test_a_space_removed_inside_a_string_is_not_put_back(self):
        # the engine wrote "a b"; the client sent back "ab": the model must read what the client sent
        s = service(([1, 7, END, 2], [11, 9, 11, END]))
        sent = [1, 7, END, 2, 11, 10, 11, END, 1, 8, END, 2]
        self.assertEqual(s._hy4_splice_reply(sent), sent)

    def test_a_space_or_a_line_end_added_or_removed_anywhere_keeps_the_prompt(self):
        for sent_reply in ([5, 6, END], [6, 5, END], [5, 13, END], [3, 6, 4, END]):
            s = service(([1, 7, END, 2], [3, 4, END]))
            sent = [1, 7, END, 2, *sent_reply, 1, 8, END, 2]
            self.assertEqual(s._hy4_splice_reply(sent), sent, sent_reply)

    def test_two_characters_that_part_inside_their_bytes_are_not_the_same(self):
        # e-acute was generated and e-grave came back: they share their first byte, and each second byte alone decodes to the same U+FFFD
        s = service(([1, 7, END, 2], [14, 15, END]))
        sent = [1, 7, END, 2, 14, 16, END, 1, 8, END, 2]
        self.assertEqual(s._hy4_splice_reply(sent), sent)
        self.assertEqual(s._hy4_splice_reply([1, 7, END, 2, 14, 18, END, 1]), [1, 7, END, 2, 14, 15, END, 1])   # the same byte in another token
        self.assertEqual(s._hy4_splice_reply([1, 7, END, 2, 17, END, 1]), [1, 7, END, 2, 14, 15, END, 1])

    def test_the_text_of_the_result_is_always_the_text_that_was_sent(self):
        held = ([1, 7, END, 2, 3, 4, END, 1, 8, END, 2], [3, 4, 6, 7, 6, 8, END])
        for second in ([5, 6, 9, END], [5, 6, 10, END], [12, END]):
            s = service(held)
            sent = [1, 7, END, 2, 5, END, 1, 8, END, 2, *second, 1, 7, END, 2]
            self.assertEqual(s.tok.decode(s._hy4_splice_reply(sent)), s.tok.decode(sent))

    def test_two_replies_and_a_changed_one_after_a_good_one(self):
        s = service(([1, 7, END, 2, 3, 4, END, 1, 8, END, 2], [3, 4, END]))
        self.assertEqual(s._hy4_splice_reply([1, 7, END, 2, 5, END, 1, 8, END, 2, 5, END, 1]), [1, 7, END, 2, 3, 4, END, 1, 8, END, 2, 3, 4, END, 1])
        self.assertEqual(s._hy4_splice_reply([1, 7, END, 2, 5, END, 1, 8, END, 2, 12, END, 1]), [1, 7, END, 2, 3, 4, END, 1, 8, END, 2, 12, END, 1])

    def test_another_conversation_is_left_alone(self):
        s = service(([1, 7, END, 2], [3, 4, END]))
        self.assertEqual(s._hy4_splice_reply([1, 8, END, 2, 5, END, 1]), [1, 8, END, 2, 5, END, 1])

    def test_a_reply_without_its_end_is_not_matched(self):
        s = service(([1, 7, END, 2], [3, 4]))
        self.assertEqual(s._hy4_splice_reply([1, 7, END, 2, 5, END, 1]), [1, 7, END, 2, 5, END, 1])

    def test_the_list_keeps_the_newest_six_and_a_longer_turn_replaces_its_start(self):
        s = service(([1, 7, END, 2], [3, 4, END]))
        s._hy4_remember([1, 7, END, 2, 3, 4, END, 1, 8, END, 2], [12, END])
        self.assertEqual(len(s._hy4_prev), 1)
        for i in range(9):
            s._hy4_remember([1, *[7] * i, 8, END, 2], [12, END])
        self.assertEqual(len(s._hy4_prev), 6)


class TwoTurns(unittest.TestCase):
    """The real serve process and the real template: what the engine is sent on the second turn."""
    setUpClass = classmethod(E2E.Hy4Serve.setUpClass.__func__)
    tearDownClass = classmethod(E2E.Hy4Serve.tearDownClass.__func__)
    stop = classmethod(E2E.Hy4Serve.stop.__func__)
    ids_of, start, call, gens = E2E.Hy4Serve.ids_of, E2E.Hy4Serve.start, E2E.Hy4Serve.call, E2E.Hy4Serve.gens

    def second_prompt(self, setting: str, sent_back: str, thinking: bool = False) -> tuple[list[int], list[int]]:
        # "hello" is one token of this vocabulary; the engine spells it letter by letter
        generated = self.ids_of("plan</think:opensource>") if thinking else []
        generated += [i for letter in "hello you" for i in self.ids_of(letter)] + [self.end_id]
        self.assertNotEqual(self.ids_of("hello"), [i for letter in "hello" for i in self.ids_of(letter)])
        with mock.patch.dict(os.environ, {"STRATA_HY4_REPLY_REUSE": setting}):
            self.start([generated, self.ids_of(("ok</think:opensource>" if thinking else "") + "Fine." + E2E.END)])
        body = {"max_tokens": 100, **({} if thinking else {"reasoning_effort": "none"})}
        first = [{"role": "user", "content": "hi"}]
        status, data = self.call("/v1/chat/completions", {"messages": first, **body})
        self.assertEqual(status, 200, data)
        self.assertEqual(json.loads(data)["choices"][0]["message"]["content"], "hello you")
        reply = {"role": "assistant", "content": sent_back, **({"reasoning_content": "plan"} if thinking else {})}
        status, data = self.call("/v1/chat/completions", {"messages": first + [reply, {"role": "user", "content": "more"}], **body})
        self.assertEqual(status, 200, data)
        prompts = [[int(x) for x in g.split()[-1].split(",")] for g in self.gens()]
        self.assertEqual(len(prompts), 2)
        return prompts[0] + generated, prompts[1]

    def test_on_the_second_prompt_continues_what_the_engine_holds(self):
        held, sent = self.second_prompt("1", "hello you")
        self.assertEqual(sent[:len(held)], held)

    def test_on_a_changed_space_is_sent_as_the_client_wrote_it(self):
        held, sent = self.second_prompt("1", "helloyou")
        self.assertNotEqual(sent[:len(held)], held)
        self.assertIn("helloyou", self.tk.decode(sent))
        self.assertNotIn("hello you", self.tk.decode(sent))

    def test_on_thinking_the_template_drops_is_not_put_back(self):
        held, sent = self.second_prompt("1", "hello you", thinking=True)
        self.assertNotEqual(sent[:len(held)], held)
        self.assertNotIn("plan", self.tk.decode(sent))

    def test_off_is_the_default_and_changes_nothing(self):
        held, sent = self.second_prompt("0", "hello you")
        self.assertNotEqual(sent[:len(held)], held)
        self.assertIn("hello you", self.tk.decode(sent))


if __name__ == "__main__":
    unittest.main()
