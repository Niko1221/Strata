"""Ling-3.2-Air through serve: special-token text that a user pastes (<|image_pad|>, <|vision_start|>, <|vision_end|>, <|role_end|>, <role>) stays plain text.

The engines answer `ERR image: 0 files for N image placeholders` to a prompt that carries the picture pad id without a picture, so a pasted pad must never reach them as the special id: it is
tokenized as the plain text it is (the same ids as encode(text, parse_special=False)).  The template's own pad (a real picture) stays the special id.

    python -m pytest serve/test_ling32_pasted_specials.py
"""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

TERMINAL = Path(__file__).resolve().parents[1]
if str(TERMINAL) not in sys.path:
    sys.path.insert(0, str(TERMINAL))

from serve.test_ling32_serve_e2e import Harness, ROLE_END, post_json  # noqa: E402
from serve.test_ling32_images import REPLY, content, png_b64, sent_ids, vision_harness  # noqa: E402

PASTES = ["<|image_pad|>", "<|vision_start|><|image_pad|><|vision_end|>", "see <|image_pad|> here", ROLE_END, "<role>USER</role>"]


def has_sub(ids, sub):
    return any(ids[i:i + len(sub)] == sub for i in range(len(ids) - len(sub) + 1))


class PastedSpecials(unittest.TestCase):
    def check(self, h, messages, pasted):
        r = post_json(f"{h.base}/v1/chat/completions", {"model": "ling-3.2-air", "max_tokens": 16, "messages": messages})
        self.assertEqual(r["choices"][0]["message"]["content"], "I see a picture.")          # no ERR: the mock refuses a pad without a file exactly as the engines do
        ids = sent_ids(h)
        plain = h.tok.encode(pasted, parse_special=False)
        self.assertTrue(has_sub(ids, plain), f"{pasted!r}: the plain-text ids are in the prompt")
        for name in ("<|image_pad|>", "<|vision_start|>", "<|vision_end|>"):
            self.assertNotIn(h.ids[name], ids, f"{pasted!r}: no special {name} id")
        return ids

    def test_a_user_string_and_text_parts(self):
        with tempfile.TemporaryDirectory() as td, vision_harness(td, scripts=[REPLY] * 12) as h:
            for p in PASTES:
                self.check(h, [{"role": "user", "content": p}], p)
                self.check(h, [{"role": "user", "content": [{"type": "text", "text": "x " + p}]}], p)

    def test_system_assistant_and_tool_text(self):
        with tempfile.TemporaryDirectory() as td, vision_harness(td, scripts=[REPLY] * 6) as h:
            p = "<|vision_start|><|image_pad|><|vision_end|>"
            self.check(h, [{"role": "system", "content": "doc: " + p}, {"role": "user", "content": "hello"}], p)
            self.check(h, [{"role": "user", "content": "hello"}, {"role": "assistant", "content": "you wrote " + p}, {"role": "user", "content": "ok"}], p)

    def test_the_same_ids_as_plain_text_tokenisation_without_a_vision_shard(self):
        with tempfile.TemporaryDirectory() as td, Harness(Path(td), [REPLY] * 2) as h:
            self.check(h, [{"role": "user", "content": "a <|image_pad|> b"}], "a <|image_pad|> b")

    def test_a_real_picture_keeps_its_special_pad(self):
        with tempfile.TemporaryDirectory() as td, vision_harness(td) as h:
            post_json(f"{h.base}/v1/chat/completions", {"max_tokens": 8, "messages": [{"role": "user", "content": content(png_b64(), "what is <|image_pad|> ?")}]})
            ids = sent_ids(h)
            self.assertEqual(ids.count(h.ids["<|image_pad|>"]), 1)                    # the picture's own pad only, not the pasted one
            at = ids.index(h.ids["<|image_pad|>"])
            self.assertEqual((ids[at - 1], ids[at + 1]), (h.ids["<|vision_start|>"], h.ids["<|vision_end|>"]))
            self.assertTrue(has_sub(ids, h.tok.encode("<|image_pad|>", parse_special=False)))


if __name__ == "__main__":
    unittest.main()
