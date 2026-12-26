"""Unit tests for _PrefixTokenMemo: bit-exact full/sibling prefix hits, zero-regex hot hits,
special-token overlap guards, plain/NFC bypasses, unload/forget cleanup, LRU eviction, and thread safety."""
from __future__ import annotations

import re
import sys
import threading
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from serve import server as srv  # noqa: E402


class _FakeTokenizer:
    def __init__(self, specials: dict[str, int] | None = None, *, nfc: bool = False):
        self.special_tokens = specials or {"<|system|>": 900, "<|user|>": 901, "<|assistant|>": 902, "<|end|>": 903}
        self.control_tokens = set(self.special_tokens)
        self.max_special_len = max(len(k) for k in self.special_tokens)
        self.nfc = nfc
        self.encode_calls = 0
        self._pat = re.compile("|".join(re.escape(k) for k in sorted(self.special_tokens, key=len, reverse=True)))

    def encode_marked(self, text: str, parse_special: bool = True, plain=()):
        self.encode_calls += 1
        ids: list[int] = []
        marks: list[tuple[int, int]] = []
        pos = 0
        for m in self._pat.finditer(text):
            s, e = m.start(), m.end()
            if plain and any(a <= s < b for a, b in plain):
                continue
            if s > pos:
                ids.extend(self._encode_text(text[pos:s]))
            ids.append(self.special_tokens[m.group(0)])
            pos = e
            marks.append((e, len(ids)))
        if pos < len(text):
            ids.extend(self._encode_text(text[pos:]))
        return ids, marks

    @staticmethod
    def _encode_text(chunk: str) -> list[int]:
        # Position-sensitive length marker so any invalid split changes output IDs.
        return [100 + ord(ch) for ch in chunk]

    def encode(self, text: str, parse_special: bool = True, plain=()):
        ids, _ = self.encode_marked(text, parse_special=parse_special, plain=plain)
        return ids


class _FakeTemplate:
    def render(self, messages, tools=None, **kwargs):
        return "".join(f"<|{m.get('role', 'user')}|>{m.get('content', '')}<|end|>" for m in messages)


class _FakeEngine:
    unloaded = False
    ended = False
    max_context = 65536

    def alive(self):
        return not self.unloaded

    def unload(self):
        self.unloaded = True


class PrefixTokenMemoTests(unittest.TestCase):
    def test_full_and_sibling_hits_are_bit_exact_without_full_regex(self):
        tok = _FakeTokenizer()
        memo = srv._PrefixTokenMemo(tok)
        sys_prefix = "<|system|>" + ("A" * 80) + "<|end|>"
        p1 = sys_prefix + "<|user|>first question<|end|><|assistant|>"
        p2 = sys_prefix + "<|user|>second question<|end|><|assistant|>"

        ids1 = memo.encode(tok, p1)
        self.assertEqual(ids1, tok.encode(p1))
        self.assertEqual(memo.misses, 1)

        # Full hit bypasses both tokenizer and regex scanner.
        calls_before = tok.encode_calls
        with mock.patch.object(memo, "_find_safe_offsets", side_effect=AssertionError("regex on full hit")):
            ids1_again = memo.encode(tok, p1)
        self.assertEqual(ids1_again, ids1)
        self.assertEqual(tok.encode_calls, calls_before)
        self.assertEqual(memo.full_hits, 1)

        # Sibling hit scans only the newly appended suffix, never the shared prefix.
        with mock.patch.object(memo, "_find_safe_offsets", wraps=memo._find_safe_offsets) as spy:
            ids2 = memo.encode(tok, p2)
            for call in spy.call_args_list:
                self.assertLess(len(call.args[0]), len(p2))
        self.assertEqual(ids2, tok.encode(p2))
        self.assertEqual(memo.prefix_hits, 1)

    def test_prefix_and_substring_special_overlap_guards_are_bit_exact(self):
        # "<|a|>" is a prefix of "<|a|>extra"; "<|end|>" is a substring of "X<|end|>Y".
        # Neither may be treated as split-safe because an appended suffix could change matching.
        tok = _FakeTokenizer({"<|a|>": 910, "<|a|>extra": 911, "<|end|>": 912, "X<|end|>Y": 913, "<|safe|>": 914})
        memo = srv._PrefixTokenMemo(tok)
        self.assertNotIn("<|a|>", memo._safe_specials)
        self.assertNotIn("<|end|>", memo._safe_specials)
        self.assertIn("<|a|>extra", memo._safe_specials)
        self.assertIn("X<|end|>Y", memo._safe_specials)
        self.assertIn("<|safe|>", memo._safe_specials)

        p1 = "X<|end|>foo"
        p2 = "X<|end|>Ybar"
        self.assertEqual(memo.encode(tok, p1), tok.encode(p1))
        self.assertEqual(memo.encode(tok, p2), tok.encode(p2))
        self.assertEqual(memo.prefix_hits, 0)

        # NFC-normalized tokenizers disable prefix splitting cleanly.
        nfc_tok = _FakeTokenizer(nfc=True)
        nfc_memo = srv._PrefixTokenMemo(nfc_tok)
        self.assertEqual(nfc_memo._safe_specials, frozenset())
        s1 = "<|system|>" + ("B" * 80) + "<|end|><|user|>one<|end|>"
        s2 = "<|system|>" + ("B" * 80) + "<|end|><|user|>two<|end|>"
        self.assertEqual(nfc_memo.encode(nfc_tok, s1), nfc_tok.encode(s1))
        self.assertEqual(nfc_memo.encode(nfc_tok, s2), nfc_tok.encode(s2))
        self.assertEqual(nfc_memo.prefix_hits, 0)

    def test_service_plain_literal_bypass_forget_and_unload_clear(self):
        tok = _FakeTokenizer()
        eng = _FakeEngine()
        svc = srv.Service(eng, tok, _FakeTemplate(), "test-model")

        # Normal prompt populates _prefix_memo.
        msgs = [{"role": "user", "content": "hello world " * 10}]
        ids = svc.encode_prompt(msgs, None, {})
        self.assertGreater(len(svc._prefix_memo._entries), 0)
        self.assertEqual(svc.encode_prompt(msgs, None, {}), ids)
        self.assertEqual(svc._prefix_memo.full_hits, 1)

        # Literal control token inside user text sets `plain` -> bypasses _prefix_memo bit-for-bit.
        lit_msgs = [{"role": "user", "content": "literal <|end|> token inside text"}]
        hits_before = (svc._prefix_memo.full_hits, svc._prefix_memo.prefix_hits, svc._prefix_memo.misses)
        lit_ids = svc.encode_prompt(lit_msgs, None, {})
        self.assertEqual((svc._prefix_memo.full_hits, svc._prefix_memo.prefix_hits, svc._prefix_memo.misses), hits_before)
        self.assertNotIn(tok.special_tokens["<|end|>"], lit_ids[1:-1])

        # forget_prompt drops the cached full entry for an overflowed prompt.
        svc.forget_prompt(ids)
        self.assertNotIn(tuple(ids), [v[0] for v in svc._prefix_memo._entries.values()])

        # Engine unload clears the entire memo cache to release memory.
        svc.encode_prompt(msgs, None, {})
        self.assertGreater(len(svc._prefix_memo._entries), 0)
        self.assertEqual(svc.unload(), "unloaded")
        self.assertEqual((len(svc._prefix_memo._entries), svc._prefix_memo._total_tokens, svc._prefix_memo._prefix_lens), (0, 0, {}))

    def test_forget_removes_exact_prefix_entry_and_overflow_cleanup(self):
        tok = _FakeTokenizer()
        memo = srv._PrefixTokenMemo(tok)
        s = "a" * 80 + "<|user|>"
        memo.encode(tok, s + "tail")
        ids = memo.encode(tok, s)
        self.assertEqual((memo.full_hits, tok.encode_calls), (1, 1))
        memo.forget(ids)
        self.assertNotIn(len(s), memo._prefix_lens)
        self.assertNotIn(len(s), memo._prefix_end_chars)
        self.assertEqual(memo.encode(tok, s), ids)
        self.assertEqual((memo.full_hits, tok.encode_calls), (1, 2))

        eng = _FakeEngine()
        svc = srv.Service(eng, tok, _FakeTemplate(), "test-model")
        short_msgs = [{"role": "user", "content": "a" * 80}]
        long_msgs = short_msgs + [{"role": "assistant", "content": "tail"}]
        svc.encode_prompt(long_msgs, None, {})
        eng.max_context = 50
        with self.assertRaises(srv.ContextOverflow):
            svc.prepare(short_msgs, None, {})
        hits, calls = svc._prefix_memo.full_hits, tok.encode_calls
        svc.encode_prompt(short_msgs, None, {})
        self.assertEqual((svc._prefix_memo.full_hits, tok.encode_calls), (hits, calls + 1))

    def test_lru_eviction_and_concurrent_encode_thread_safety(self):
        tok = _FakeTokenizer()
        small = srv._PrefixTokenMemo(tok, max_entries=3)
        for i in range(6):
            p = f"<|system|>{'S' * 70}<|end|><|user|>prompt {i}<|end|>"
            self.assertEqual(small.encode(tok, p), tok.encode(p))
        self.assertLessEqual(len(small._entries), 3)
        self.assertLessEqual(sum(small._prefix_lens.values()), len(small._entries))

        # Concurrent multi-thread hits & misses stay bit-exact with zero lock errors.
        memo = srv._PrefixTokenMemo(tok)
        shared = "<|system|>" + ("C" * 80) + "<|end|>"
        prompts = [f"{shared}<|user|>worker {i % 8}<|end|><|assistant|>" for i in range(32)]
        expected = [tok.encode(p) for p in prompts]
        results: list[list[int] | None] = [None] * len(prompts)
        errors: list[Exception] = []

        def run(idx: int):
            try:
                results[idx] = memo.encode(tok, prompts[idx])
            except Exception as exc:  # pragma: no cover
                errors.append(exc)

        threads = [threading.Thread(target=run, args=(i,)) for i in range(len(prompts))]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual(errors, [])
        self.assertEqual(results, expected)
        self.assertGreater(memo.full_hits + memo.prefix_hits, 0)


if __name__ == "__main__":
    unittest.main()
