"""Tests for opt-in STRATA_PROMPT_ENCODE_CACHE and stripe unread estimator (default OFF).

    python -m unittest serve.test_prompt_encode_cache
"""
from __future__ import annotations

import os
import unittest
from pathlib import Path
from unittest import mock

from serve import frontend, server
from serve.server_parts import base


class _FakeTokenizer:
    """Deterministic char-and-special tokenizer supporting encode_marked() for PromptEncoder."""

    def __init__(self):
        self.max_special_len = 16
        self._specials = ("<|im_start|>", "<|im_end|>", "<think>", "</think>")

    def _tokenize(self, text: str, parse_special: bool, plain=()):
        plain = sorted((a, b) for a, b in plain if b > a)
        ids: list[int] = []
        marks: list[tuple[int, int]] = []
        i, p_idx, n = 0, 0, len(text)
        while i < n:
            while p_idx < len(plain) and plain[p_idx][1] <= i:
                p_idx += 1
            in_plain = p_idx < len(plain) and plain[p_idx][0] <= i < plain[p_idx][1]
            if parse_special and not in_plain:
                matched = None
                for sid, tok in enumerate(self._specials):
                    if text.startswith(tok, i):
                        matched = (500 + sid, tok)
                        break
                if matched is not None:
                    ids.append(matched[0])
                    i += len(matched[1])
                    marks.append((i, len(ids)))
                    continue
            ids.append(ord(text[i]))
            i += 1
        return ids, marks

    def encode(self, text: str, parse_special: bool = True, plain=()):
        return self._tokenize(text, parse_special, plain)[0]

    def encode_marked(self, text: str, parse_special: bool = True, plain=()):
        return self._tokenize(text, parse_special, plain)


def _make_service(template_path: Path | None = None) -> server.Service:
    tpl_path = template_path or (Path(__file__).resolve().parent / "chat_template.jinja")
    tok = _FakeTokenizer()
    eng = server.StrataEngine.__new__(server.StrataEngine)
    eng.args = []
    eng.batch = 4
    eng.slot_held = [[] for _ in range(4)]
    eng.slot_cv = server.threading.Condition()
    eng.TURN_ID = 248045
    eng.BRANCH_BOUNDARY_MIN = 8192
    svc = server.Service(eng, tok, frontend.ChatTemplate(tpl_path))
    return svc


class PromptEncodeCacheTests(unittest.TestCase):
    def _env(self, **overrides):
        env = {
            k: v
            for k, v in os.environ.items()
            if k not in ("STRATA_PROMPT_ENCODE_CACHE", "STRATA_PROMPT_ENCODER_KEEP")
        }
        env.update(overrides)
        return mock.patch.dict(os.environ, env, clear=True)

    def test_default_off_and_keep_scaling(self):
        with self._env(), mock.patch.object(base, "_total_ram_gib", return_value=128.0):
            self.assertFalse(base._prompt_encode_cache_enabled())
            self.assertEqual(base._prompt_encoder_keep(None, for_serve=True), 4)
            self.assertEqual(base._prompt_encoder_keep(24, for_serve=True), 24)
        with self._env(STRATA_PROMPT_ENCODE_CACHE="1"), mock.patch.object(base, "_total_ram_gib", return_value=128.0):
            self.assertTrue(base._prompt_encode_cache_enabled())
            self.assertEqual(base._prompt_encoder_keep(None, for_serve=True), 128)
            self.assertEqual(base._prompt_encoder_keep(24, for_serve=True), 128)
        with self._env(STRATA_PROMPT_ENCODER_KEEP="48"):
            self.assertEqual(base._prompt_encoder_keep(None, for_serve=True), 48)
        # Lazy prefix-split detection does not run while default OFF.
        with self._env():
            svc = _make_service()
            self.assertIsNone(svc.template._prefix_split_ok)
            msgs = [{"role": "user", "content": "hi"}]
            ids_off = svc.encode_prompt(msgs, None, {})
            self.assertIsNone(svc.template._prefix_split_ok)
            self.assertEqual(len(svc._encode_cache), 0)
            self.assertTrue(ids_off)

    def test_encode_prompt_parity_edge_cases_and_isolation(self):
        tools_a = [{
            "type": "function",
            "function": {"name": "read", "parameters": {"type": "object", "properties": {"p": {"type": "string"}}}},
        }]
        tools_b = [{
            "type": "function",
            "function": {"name": "write", "parameters": {"type": "object", "properties": {"p": {"type": "string"}}}},
        }]
        base_msgs = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "hello <think>fake</think> <|im_start|>"},
            {"role": "assistant", "content": "<think>ok</think>reply"},
        ]
        cases = [
            # Multi-turn growth + literal tags
            (base_msgs + [{"role": "user", "content": "next turn"}], tools_a, {}),
            # Edge case 1: explicit add_generation_prompt=False
            (base_msgs + [{"role": "user", "content": "no gen"}], tools_a, {"add_generation_prompt": False}),
            # Edge case 2: falsy preserve_thinking=0
            (base_msgs + [{"role": "user", "content": "pt0"}], tools_a, {"preserve_thinking": 0}),
            # Edge case 3: tool definition change isolates cache entry
            (base_msgs + [{"role": "user", "content": "next turn"}], tools_b, {}),
            # Edge case 4: thinking toggle & store=False
            (base_msgs + [{"role": "user", "content": "next turn"}], tools_a, {"enable_thinking": False}),
            # Edge case 5: unserializable object falls back cleanly
            (base_msgs + [{"role": "user", "content": "obj"}], tools_a, {"extra_obj": object()}),
        ]

        with self._env():
            svc_off = _make_service()
            expected = [svc_off.encode_prompt(m, t, kw, store=True) for m, t, kw in cases]

        with self._env(STRATA_PROMPT_ENCODE_CACHE="1"):
            svc_on = _make_service()
            # Seed base_msgs first so follow-ups exercise the prefix-split path.
            svc_on.encode_prompt(base_msgs, tools_a, {}, store=True)
            for (m, t, kw), exp in zip(cases, expected):
                got = svc_on.encode_prompt(m, t, kw, store=False)
                self.assertEqual(got, exp, f"mismatch for kw={kw}")
                got2 = svc_on.encode_prompt(m, t, kw, store=True)
                self.assertEqual(got2, exp, f"mismatch on repeat for kw={kw}")

            # Direct anchor_parts/render_tail guards reject tools and add_generation_prompt overrides.
            self.assertIsNone(svc_on.template.anchor_parts(tools=tools_a))
            self.assertIsNone(svc_on.template.anchor_parts(add_generation_prompt=False))
            self.assertIsNone(svc_on.template.render_tail([{"role": "user", "content": "x"}], tools=tools_a))

            # Cross-session isolation: Session Sa and Session Sb sharing system header stay distinct.
            sa = [{"role": "system", "content": "shared"}, {"role": "user", "content": "session A secret"}]
            sb = [{"role": "system", "content": "shared"}, {"role": "user", "content": "session B secret"}]
            with self._env():
                ref = _make_service()
                exp_a = ref.encode_prompt(sa, tools_a, {})
                exp_b = ref.encode_prompt(sb, tools_a, {})
            got_a = svc_on.encode_prompt(sa, tools_a, {})
            got_b = svc_on.encode_prompt(sb, tools_a, {})
            self.assertEqual(got_a, exp_a)
            self.assertEqual(got_b, exp_b)
            self.assertNotEqual(got_a, got_b)

            # forget_prompt removes matching entry from _encode_cache.
            before = len(svc_on._encode_cache)
            svc_on.forget_prompt(got_a)
            self.assertLess(len(svc_on._encode_cache), before)

    def test_canonical_digest_nan_inf_and_is_re_safe(self):
        d_none, _ = frontend._canonical_digest({"x": None})
        d_nan, _ = frontend._canonical_digest({"x": float("nan")})
        d_inf, _ = frontend._canonical_digest({"x": float("inf")})
        d_ninf, _ = frontend._canonical_digest({"x": float("-inf")})
        self.assertEqual(len({d_none, d_nan, d_inf, d_ninf}), 4)
        self.assertIsNone(frontend._canonical_digest({"x": object()})[0])

        # Substring, partial overlap, and mark-char overlap must be flagged unsafe.
        self.assertFalse(frontend._is_re_safe(["ab", "abc"], {"ab": "\x01", "abc": "\x02"}))
        self.assertFalse(frontend._is_re_safe(["ab", "bc"], {"ab": "\x01", "bc": "\x02"}))
        self.assertFalse(frontend._is_re_safe(["ab"], {"ab": "a"}))
        self.assertTrue(frontend._is_re_safe(["<t1>", "<t2>"], {"<t1>": "\ue000", "<t2>": "\ue001"}))

    def test_vision_counter_template_disables_prefix_split(self):
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            tpl_p = Path(td) / "vision_counter.jinja"
            tpl_p.write_text(
                "{% set img_count = namespace(v=0) %}"
                "{% for m in messages %}"
                "{% if m['content'] is iterable and m['content'] is not string %}"
                "{% for p in m['content'] %}{% if p['type'] == 'image' %}"
                "{% set img_count.v = img_count.v + 1 %}IMG{{ img_count.v }}"
                "{% else %}{{ p.get('text', '') }}{% endif %}{% endfor %}"
                "{% else %}{{ m['content'] }}{% endif %}{% endfor %}"
                "{% if add_generation_prompt %}GEN{% endif %}",
                encoding="utf-8",
            )
            tpl = frontend.ChatTemplate(tpl_p)
            self.assertFalse(tpl._ensure_prefix_split())

    def test_stripe_fast_lcp_and_est_unread_match_exact_binary_search(self):
        svc = _make_service()
        eng = svc.engine
        h0 = list(range(1, 2001))
        eng.slot_held[0] = h0
        # Divergence inside block 0, block 2 boundary, and exact prefix.
        prompts = [
            list(range(1, 300)) + [99999] + list(range(301, 2001)),
            list(range(1, 1025)) + [88888] + list(range(1026, 2200)),
            list(range(1, 2001)) + [77777, 77778],
            [42] * 700,
        ]
        for p in prompts:
            with self._env():
                ref = eng._slot_agree(0, p, {})
            with self._env(STRATA_PROMPT_ENCODE_CACHE="1"):
                got = eng._slot_agree(0, p, {})
            self.assertEqual(got, ref)
            expected_unread = max(1, len(p) - min(ref, len(p) - 1))
            self.assertEqual(eng._est_unread(len(p), p), expected_unread)


if __name__ == "__main__":
    unittest.main()
