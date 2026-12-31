"""Unit tests for Strata v0.2.45 Lane 1 serve/tool-call/vision fixes."""

from __future__ import annotations

import collections
import threading
import time
import types
import unittest

from serve import frontend, muse_dialect, structured
from serve.server import Service, Vision
from serve.server_parts.core import ToolMarkupHold, dead_markup_tail, markup_names, tool_retry_note


class ServeFixesTests(unittest.TestCase):
    def test_pr11651_has_tag_regex_cache_and_escape(self):
        tags = {"<|x|>": "<|x|>", "a.b": "a.b"}
        self.assertTrue(frontend._has_tag("pre<|x|>post", tags))
        self.assertTrue(frontend._has_tag({"text": ["none", "a.b"]}, tags))
        self.assertFalse(frontend._has_tag("aXb", tags))

    def test_pr11650_encode_serialization_threadsafe(self):
        svc = Service.__new__(Service)
        svc._encode_lock = threading.Lock()
        svc._encode_pending_lock = threading.Lock()
        svc.engine = types.SimpleNamespace(_encode_pending=0, _encode_pending_lock=threading.Lock())
        guard = threading.Lock()
        state = {"active": 0, "max_active": 0, "max_pending": 0, "seen": 0}

        def locked(messages, tools, kwargs, store=True):
            with guard:
                state["active"] += 1
                state["seen"] += 1
                state["max_active"] = max(state["max_active"], state["active"])
                state["max_pending"] = max(state["max_pending"], svc.engine._encode_pending)
            time.sleep(0.03)
            with guard:
                state["active"] -= 1
            return [len(messages)], False

        svc._encode_prompt_locked = locked
        barrier = threading.Barrier(4)
        threads = [threading.Thread(target=lambda: (barrier.wait(), svc.encode_prompt([{"role": "user", "content": "x"}], [], {})))
                   for _ in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual(state["seen"], 4)
        self.assertEqual(state["max_active"], 1)
        self.assertGreaterEqual(state["max_pending"], 2)
        self.assertEqual(svc.engine._encode_pending, 0)

    def test_11655_vision_image_token_budget_alias(self):
        self.assertEqual(Vision.token_limit({"image_token_budget": 2048, "max_tokens": 300}), 2048)
        self.assertEqual(Vision.token_limit({"max_tokens": 1024}), 1024)

    def test_11587_and_11596_markup_hold_and_dead_tail(self):
        # Mid-line <tool_call> (#11596)
        mid = "Let me run it.<tool_call>\n<function=powersshell>\n</function>\n</tool_call>"
        self.assertIsNotNone(dead_markup_tail(mid))
        hold = ToolMarkupHold(True)
        evs = hold.push([frontend.Event("content", mid)])
        self.assertEqual([e.text for e in evs], ["Let me run it."])
        self.assertTrue(bool(hold.held))
        self.assertTrue(hold.text.startswith("<tool_call>"))

        # NemoChonk malformed [TOOL_CALLS] (#11587)
        bad_nemo = '[TOOL_CALLS]todo[ARGS]{"action": "create", "tasks": [{"a": 1}}, {"b": 2}]}'
        self.assertIsNotNone(dead_markup_tail(bad_nemo))
        self.assertEqual(markup_names(bad_nemo), ["todo"])
        note = tool_retry_note("unreadable", [], ["todo"], None, form="nemochonk")
        self.assertIn("[TOOL_CALLS]TOOL_NAME[ARGS]", note)

    def test_11406_unique_prefix_boundary_alias(self):
        tools = [
            {"name": "read_file", "parameters": {"type": "object", "properties": {}}},
            {"name": "write_file", "parameters": {"type": "object", "properties": {}}},
            {"name": "write_note", "parameters": {"type": "object", "properties": {}}},
        ]
        p = frontend.OutputParser(thinking=False, tools=tools)
        self.assertEqual(p.aliases.get("read"), "read_file")
        # Ambiguous prefix (`write` matches write_file and write_note) must NOT alias.
        self.assertIsNone(p.aliases.get("write"))

    def test_a23_string_or_object_array_not_flattened(self):
        prop_union = {"type": "array", "items": {"type": ["string", "object"]}}
        self.assertFalse(frontend.is_string_array(prop_union))
        prop_anyof = {"type": "array", "items": {"anyOf": [{"type": "string"}, {"type": "object"}]}}
        self.assertFalse(frontend.is_string_array(prop_anyof))
        prop_str = {"type": "array", "items": {"type": "string"}}
        self.assertTrue(frontend.is_string_array(prop_str))

    def test_a23_structured_directive_at_end(self):
        msgs = [{"role": "system", "content": "sys"}, {"role": "user", "content": "hello"}]
        out, _ = structured.prepare_format({"type": "json_schema", "directive_position": "end",
                                            "json_schema": {"name": "resp", "schema": {"type": "object"}}}, msgs)
        self.assertEqual(out[0]["content"], "sys")
        self.assertIn("OUTPUT FORMAT REQUIREMENT", out[1]["content"])

    def test_11466_and_11656_turn_digest_and_preserve_false(self):
        import threading
        svc = Service.__new__(Service)
        svc.turn_reasoning = collections.OrderedDict()
        svc.reasoning_lock = threading.Lock()
        svc.tok = types.SimpleNamespace(decode=lambda ids: "")
        m1 = [{"role": "user", "content": "run"},
              {"role": "assistant", "content": "ok", "tool_calls": [{"function": {"name": "mkdir", "arguments": {}}}]},
              {"role": "tool", "content": ""}]
        d1 = svc._turn_digests(m1)
        svc._remember_reasoning([1, 2], True, "done1", [], "think-after-empty", thread=d1[-1])
        m2 = [*m1, {"role": "assistant", "content": "done1"}]
        svc._restore_reasoning(m2, preserve=True)
        self.assertEqual(m2[-1].get("reasoning_content"), "think-after-empty")

        # preserve=False must NOT inject reasoning into closed assistant turn before last user turn.
        m3 = [{"role": "user", "content": "q1"},
              {"role": "assistant", "content": "done1"},
              {"role": "user", "content": "q2"}]
        d3 = svc._turn_digests(m3[:1])
        svc._remember_reasoning([1, 2], True, "done1", [], "think-q1", thread=d3[-1])
        svc._restore_reasoning(m3, preserve=False)
        self.assertNotIn("reasoning_content", m3[1])

    def test_11594_reasoning_budget_by_effort(self):
        svc = Service.__new__(Service)
        svc.reasoning_budget_tokens = 0
        svc.reasoning_budget_configured = False
        svc.reasoning_budget_by_effort = {"low": 4096, "high": 0}
        self.assertEqual(svc.reasoning_budget({"strata_effort": "low"}), 4096)
        self.assertIsNone(svc.reasoning_budget({"strata_effort": "high"}))
        # Explicit request budget wins.
        self.assertEqual(svc.reasoning_budget({"strata_effort": "low", "reasoning_budget_tokens": 1024}), 1024)

    def test_11397_muse_atem_unclosed_complete_json(self):
        block = '<atem:invoke name="edit"><atem:parameter name="edits">[{"old": "a", "new": "b"}]'
        calls = muse_dialect.calls_in(block)
        self.assertEqual(len(calls), 1)
        self.assertIn("edit", calls[0])
        # Truncated JSON must still be rejected.
        bad = '<atem:invoke name="edit"><atem:parameter name="edits">[{"old": "a"'
        self.assertEqual(muse_dialect.calls_in(bad), [])


if __name__ == "__main__":
    unittest.main()
