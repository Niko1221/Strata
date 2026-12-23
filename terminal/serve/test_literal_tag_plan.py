"""Tests for cached compiled regex plans in literal tag marking/unmarking.

    python -m unittest serve.test_literal_tag_plan
"""
from __future__ import annotations

import copy
import re
import unittest

from serve import frontend


def _ref_mark(text: str, tags: dict[str, str]) -> str:
    for tag, mark in tags.items():
        text = text.replace(tag, mark)
    return text


def _ref_mark_deep(v, tags: dict[str, str]):
    if isinstance(v, str):
        return _ref_mark(v, tags)
    if isinstance(v, dict):
        return {k: _ref_mark_deep(x, tags) for k, x in v.items()}
    if isinstance(v, list):
        return [_ref_mark_deep(x, tags) for x in v]
    return v


def _ref_has_tag(v, tags: dict[str, str]) -> bool:
    if isinstance(v, str):
        return any(tag in v for tag in tags)
    if isinstance(v, dict):
        return any(_ref_has_tag(x, tags) for x in v.values())
    if isinstance(v, list):
        return any(_ref_has_tag(x, tags) for x in v)
    return False


def _ref_mark_json_literals(value, tags: dict[str, str]):
    def has(v):
        if isinstance(v, str):
            return any(tag in v for tag in tags)
        if isinstance(v, dict):
            return any(has(k) or has(x) for k, x in v.items())
        if isinstance(v, list):
            return any(has(x) for x in v)
        return False

    def mark(v):
        if isinstance(v, str):
            return _ref_mark(v, tags)
        if isinstance(v, dict):
            return {mark(k): mark(x) for k, x in v.items()}
        if isinstance(v, list):
            return [mark(x) for x in v]
        return v

    return (mark(value), True) if has(value) else (value, False)


def _ref_unmark_think_literals(prompt: str, tags: dict[str, str]):
    marks = {v: k for k, v in tags.items()}
    mark_re = re.compile("|".join(map(re.escape, marks)))
    out, spans, pos, n = [], [], 0, 0
    for m in mark_re.finditer(prompt):
        out.append(prompt[pos:m.start()])
        n += m.start() - pos
        tag = marks[m.group(0)]
        out.append(tag)
        spans.append((n, n + len(tag)))
        n += len(tag)
        pos = m.end()
    out.append(prompt[pos:])
    return "".join(out), spans


class LiteralTagPlanTests(unittest.TestCase):
    def test_is_re_safe_guards_overlaps_substrings_and_mark_collisions(self):
        std_tags = frontend.literal_tags(["<|im_start|>", "<|im_end|>", "<|endoftext|>", "<|file_sep|>"])
        self.assertTrue(frontend._tags_plan(std_tags).re_safe)
        self.assertTrue(frontend._tags_plan(frontend.LITERAL_TAGS).re_safe)

        # Substring tag -> must fall back to sequential str.replace.
        sub_tags = {"<|foo|bar|>": "\uE001", "<|foo|>": "\uE002", "<|foo": "\uE003"}
        self.assertFalse(frontend._tags_plan(sub_tags).re_safe)
        self.assertEqual(frontend._mark_deep("<|foo|bar|> <|foo|> <|foo", sub_tags),
                         _ref_mark("<|foo|bar|> <|foo|> <|foo", sub_tags))

        # Boundary overlap where dict order differs from left-to-right regex match ("bc" before "ab" on "abc").
        overlap_tags = {"bc": "\uE001", "ab": "\uE002"}
        self.assertFalse(frontend._tags_plan(overlap_tags).re_safe)
        self.assertEqual(frontend._mark_deep("abc", overlap_tags), _ref_mark("abc", overlap_tags))
        self.assertEqual(frontend._mark_deep("abc", overlap_tags), "a\uE001")

        # Mark emitting a character contained in another tag -> must fall back to sequential replace.
        chain_tags = {"aa": "b", "bc": "Z"}
        self.assertFalse(frontend._tags_plan(chain_tags).re_safe)
        self.assertEqual(frontend._mark_deep("aac", chain_tags), _ref_mark("aac", chain_tags))
        self.assertEqual(frontend._mark_deep("aac", chain_tags), "Z")

        # Empty key or empty tags dict -> safe fallback, no exception.
        empty_tags: dict[str, str] = {}
        self.assertIsNone(frontend._tags_plan(empty_tags).tags_re)
        self.assertEqual(frontend.mark_think_literals([{"role": "user", "content": "hi"}], None, empty_tags),
                         ([{"role": "user", "content": "hi"}], None, False))
        self.assertEqual(frontend.unmark_think_literals("hi", empty_tags), ("hi", []))

        empty_key = {"": "X", "<think>": "\uE001"}
        self.assertIsNone(frontend._tags_plan(empty_key).tags_re)
        self.assertEqual(frontend._mark_deep("a<think>b", empty_key), _ref_mark("a<think>b", empty_key))

    def test_mark_and_unmark_exact_parity_across_roles_tools_and_controls(self):
        tags = frontend.literal_tags([
            "<|im_start|>", "<|im_end|>", "<|endoftext|>",
            "<|fim_prefix|>", "<|fim_middle|>", "<|fim_suffix|>",
        ])
        messages = [
            {"role": "system", "content": "Plain system prompt without control tags."},
            {"role": "user", "content": "Quote <think>x</think> and <|im_start|> and <tool_call>"},
            {"role": "user", "content": "<tool_response>inner <think>t</think> and <|im_end|></tool_response>"},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "<tool_response>part1 <|im_start|>"},
                    {"type": "text", "text": "middle </think>"},
                    {"type": "text", "text": "part3</tool_response>"},
                ],
            },
            {
                "role": "assistant",
                "reasoning_content": "thought with <tool_call> and <|im_end|>",
                "content": "<think>inline <think>inner</think> reply <tool_call>kept</tool_call> <|endoftext|>",
            },
        ]
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "inspect",
                    "description": "Mentions <|fim_prefix|> and </tool_response>",
                    "parameters": {"type": "object", "properties": {"<|im_start|>": {"type": "string"}}},
                },
            }
        ]

        # Clean messages return identical object references with changed=False.
        clean_msgs = [{"role": "user", "content": "hello world"}]
        out_m, out_t, changed = frontend.mark_think_literals(clean_msgs, None, tags)
        self.assertIs(out_m, clean_msgs)
        self.assertIsNone(out_t)
        self.assertFalse(changed)

        # Marked messages preserve assistant inline <think>, assistant tool tags, user <tool_response>, and round-trip.
        marked_m, marked_t, changed = frontend.mark_think_literals(copy.deepcopy(messages), copy.deepcopy(tools), tags)
        self.assertTrue(changed)
        self.assertTrue(marked_m[2]["content"].startswith("<tool_response>"))
        self.assertTrue(marked_m[2]["content"].endswith("</tool_response>"))
        self.assertIn("<tool_call>", marked_m[4]["content"])
        self.assertNotIn("<tool_call>", marked_m[4]["reasoning_content"])
        self.assertTrue(marked_m[4]["content"].startswith("<think>"))

        # unmark_think_literals matches reference implementation exactly.
        joined = "\n".join(
            [m["content"] if isinstance(m["content"], str) else "".join(p["text"] for p in m["content"]) for m in marked_m]
            + [marked_m[4]["reasoning_content"], marked_t[0]["function"]["description"]]
        )
        self.assertEqual(frontend.unmark_think_literals(joined, tags), _ref_unmark_think_literals(joined, tags))

        # mark_json_literals marks both dict keys and string values identically to reference.
        self.assertEqual(frontend.mark_json_literals(tools, tags), _ref_mark_json_literals(tools, tags))
        self.assertEqual(frontend.mark_json_literals({"k": "plain"}, tags), ({"k": "plain"}, False))

        # Multi-char mark values (non-PUA) also work cleanly in unmark_think_literals.
        multi_mark = {"<think>": "<<M1>>", "</think>": "<<M2>>"}
        self.assertEqual(
            frontend.unmark_think_literals("a <<M1>> b <<M2>> c", multi_mark),
            _ref_unmark_think_literals("a <<M1>> b <<M2>> c", multi_mark),
        )


if __name__ == "__main__":
    unittest.main()
