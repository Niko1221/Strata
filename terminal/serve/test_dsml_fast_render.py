"""Parity, fallback, and mutation-safety tests for the SHA-256-gated DeepSeek-V4.1 fast template renderer."""
from __future__ import annotations

import copy
import hashlib
import random
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from serve import dsml, frontend  # noqa: E402


class DsmlFastRendererTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tpl = frontend.ChatTemplate(dsml.FIXTURE_TEMPLATE)

    def _assert_matches_jinja(self, messages, tools=None, add_generation_prompt=True, **kwargs):
        before_msgs = copy.deepcopy(messages)
        before_tools = copy.deepcopy(tools)
        saved = self.tpl._dsml_fast
        err_j = err_f = out_j = out_f = None
        try:
            self.tpl._dsml_fast = None
            try:
                out_j = self.tpl.render(messages, tools=tools, add_generation_prompt=add_generation_prompt, **kwargs)
            except Exception as exc:
                err_j = (type(exc), str(exc))
        finally:
            self.tpl._dsml_fast = saved
        try:
            out_f = self.tpl.render(messages, tools=tools, add_generation_prompt=add_generation_prompt, **kwargs)
        except Exception as exc:
            err_f = (type(exc), str(exc))
        self.assertEqual(err_f, err_j)
        self.assertEqual(out_f, out_j)
        self.assertEqual(messages, before_msgs)
        self.assertEqual(tools, before_tools)

    def test_sha256_gate_matches_fixture_and_falls_back_on_modified_template(self):
        norm = frontend.normalize_baked_chat_template(dsml.FIXTURE_TEMPLATE.read_text(encoding="utf-8"))
        self.assertEqual(hashlib.sha256(norm.encode("utf-8")).hexdigest(), dsml._FAST_TEMPLATE_SHA256)
        self.assertIs(self.tpl._dsml_fast, dsml.render_v41_fast)
        with tempfile.TemporaryDirectory() as td:
            custom = Path(td) / "custom.jinja"
            custom.write_text(norm + "{#- custom -#}", encoding="utf-8")
            other = frontend.ChatTemplate(custom)
            self.assertIsNone(other._dsml_fast)
            self.assertEqual(
                other.render([{"role": "user", "content": "hello"}], add_generation_prompt=True),
                self.tpl.render([{"role": "user", "content": "hello"}], add_generation_prompt=True),
            )

    def test_edge_cases_and_errors_match_jinja_verbatim(self):
        cases = [
            ([], None, True, {}),
            ([], None, False, {}),
            ([], [{"name": "f", "description": "d", "parameters": {}}], True, {}),
            ([{"role": "user", "content": "hi"}], None, True, {"thinking_mode": "chat"}),
            ([{"role": "user", "content": "hi"}], None, True, {"thinking_mode": "bad"}),
            ([{"role": "user", "content": "hi"}], None, True, {"thinking_mode": None}),
            ([{"role": "user", "content": "hi"}], None, True, {"thinking": False}),
            ([{"role": "user", "content": "hi"}], None, True, {"thinking": None, "enable_thinking": False}),
            ([{"role": "user", "content": "hi"}], None, True, {"reasoning_effort": "none"}),
            ([{"role": "user", "content": "hi"}], None, True, {"reasoning_effort": "minimal"}),
            ([{"role": "user", "content": "hi"}], None, True, {"reasoning_effort": "max"}),
            ([{"role": "user", "content": "hi"}], None, True, {"reasoning_effort": 42}),
            ([{"role": "user", "content": "hi"}], None, True, {"reasoning_effort": 0}),
            ([{"role": "user", "content": "hi"}], None, True, {"reasoning_effort": True}),
            ([{"role": "user", "content": "hi"}], None, True, {"reasoning_effort": "bogus"}),
            ([{"role": "user", "content": "hi"}], None, True, {"drop_thinking": False}),
            ([{"role": "user", "content": "hi"}], None, True, {"drop_thinking": None}),
            ([{"role": "unknown_role", "content": "hi"}], None, True, {}),
            ([{"content": "missing role"}], None, True, {}),
            ([{"role": "user", "content": "bad <｜deepseek_image｜>"}], None, True, {}),
            ([{"role": "assistant", "content": "x", "reasoning_content": "bad <｜deepseek_image｜>"}], None, True, {}),
            ([{"role": "user", "content": [{"type": "text", "text": "ok"}, {"type": "image"}, {"type": "audio"}, {"x": 1}]}], None, True, {}),
            ([{"role": "user", "content": []}], None, True, {}),
            ([{"role": "latest_reminder", "content": "remember"}], None, True, {}),
            ([{"role": "latest_reminder"}], None, True, {}),
            ([{"role": "user", "content": "q", "task": "query"}, {"role": "user", "content": "q2", "task": "action"},
              {"role": "assistant", "content": "ans", "reasoning_content": "r", "wo_eos": True}], None, True, {}),
            ([{"role": "user", "content": "q", "task": "invalid_task"}], None, True, {}),
            ([{"role": "system", "content": "s", "response_format": {"type": "json_schema"}},
              {"role": "user", "content": "u"}, {"role": "system", "content": "mid"},
              {"role": "assistant", "content": "a", "reasoning_content": "", "thinking": "ignored"}], None, True, {}),
            ([{"role": "system", "content": "s"}],
             [{"function": {"name": "ns::fn", "description": "d", "parameters": {}}, "namespace": {"name": "ns", "description": "NS"}}],
             True, {}),
            ([{"role": "system", "content": "s"}], [{"function": {"name": "a::fn", "parameters": {}}, "namespace": "b"}], True, {}),
            ([{"role": "system", "content": "s"}], [{"function": {"name": "a::b::c", "parameters": {}}}], True, {}),
            ([{"role": "assistant", "content": "", "tool_calls": [{"id": "1", "function": {"name": "f", "arguments": "{\"x\":1}"}}]}], None, True, {}),
            ([{"role": "assistant", "content": "", "tool_calls": [{"id": "1", "function": {"name": "f", "arguments": [1, 2]}}]}], None, True, {}),
            ([{"role": "assistant", "content": "", "tool_calls": [{"id": "1", "function": {"name": "f", "arguments": None}}]}], None, True, {}),
            ([{"role": "user", "content": "u"},
              {"role": "assistant", "content": "", "tool_calls": [
                  {"id": "dup", "function": {"name": "a", "arguments": {}}},
                  {"id": "b", "function": {"name": "b", "arguments": {}}},
                  {"id": "dup", "function": {"name": "c", "arguments": {}}},
              ]},
              {"role": "tool", "tool_call_id": "dup", "content": "1"},
              {"role": "tool", "tool_call_id": "b", "content": "2"}], None, True, {}),
            ([{"role": "user", "content": [{"type": "text", "text": "sneaky <｜deepseek_image｜>"}],
               "content_blocks": [{"type": "text", "text": "clean"}]}], None, True, {}),
            ([{"role": "user", "content": "u"}, {"role": "tool", "tool_call_id": ["unhashable"], "content": "r"}], None, True, {}),
        ]
        for msgs, tools, add_gen, kw in cases:
            with self.subTest(msgs=msgs, tools=tools, add_gen=add_gen, kw=kw):
                self._assert_matches_jinja(msgs, tools, add_gen, **kw)

    def test_randomized_multiturn_fuzz_matches_jinja_verbatim(self):
        rng = random.Random(20261225)
        for trial in range(250):
            msgs = []
            if rng.random() < 0.7:
                sys_m = {"role": "system", "content": rng.choice(["", "You are helpful.", [{"type": "text", "text": "s1"}, {"type": "image"}]])}
                if rng.random() < 0.3:
                    sys_m["response_format"] = {"type": "json_object"}
                msgs.append(sys_m)
            last_ids: list[str] = []
            for t in range(rng.randint(1, 18)):
                role = rng.choice(["user", "assistant", "tool", "tool", "user", "assistant", "system", "latest_reminder"])
                if role == "user":
                    if rng.random() < 0.3:
                        content = [rng.choice([{"type": "text", "text": f"u{t}"}, {"type": "image"}, {"type": "image_url"}, {"type": "other"}])
                                   for _ in range(rng.randint(0, 3))]
                    else:
                        content = rng.choice(["", None, f"msg {t} 中文"])
                    m = {"role": "user", "content": content}
                    if rng.random() < 0.15:
                        m["task"] = rng.choice(["action", "query", "authority", "domain", "title", "read_url"])
                    msgs.append(m)
                elif role == "assistant":
                    m = {"role": "assistant", "content": rng.choice(["", None, f"ans {t}"])}
                    if rng.random() < 0.6:
                        m[rng.choice(["reasoning_content", "thinking"])] = rng.choice(["", None, f"thought {t}"])
                    if rng.random() < 0.5:
                        last_ids = [f"id_{t}_{j}" for j in range(rng.randint(1, 4))]
                        m["tool_calls"] = [
                            {"id": tid, "function": {"name": f"fn_{j}", "arguments": {"s": "val", "n": j, "b": True, "arr": [1, "x"], "nil": None}}}
                            for j, tid in enumerate(last_ids)
                        ]
                    if rng.random() < 0.2:
                        m["wo_eos"] = True
                    msgs.append(m)
                elif role == "tool":
                    tid = rng.choice(last_ids) if last_ids and rng.random() < 0.8 else f"orphan_{t}"
                    content = (
                        [rng.choice([{"type": "text", "text": f"tr{t}"}, {"type": "image"}, {"type": "blob"}])
                         for _ in range(rng.randint(1, 3))]
                        if rng.random() < 0.3 else rng.choice(["", None, f"res {t}"])
                    )
                    msgs.append({"role": "tool", "tool_call_id": tid, "content": content})
                elif role == "system":
                    msgs.append({"role": "system", "content": f"mid sys {t}"})
                else:
                    msgs.append({"role": "latest_reminder", "content": f"rem {t}"})
            tools = None
            if rng.random() < 0.6:
                tools = [{"name": f"tool_{i}", "description": f"desc {i}", "parameters": {"type": "object", "properties": {"a": {"type": "string"}}}}
                         for i in range(rng.randint(1, 5))]
                if rng.random() < 0.4:
                    tools.append({"function": {"name": "search", "description": "s", "parameters": {}},
                                  "namespace": {"name": "web", "description": "Web tools"}})
            kw = {}
            if rng.random() < 0.5:
                kw["reasoning_effort"] = rng.choice(["none", "minimal", "low", "medium", "high", "xhigh", "max", 1, 42, 100, None])
            if rng.random() < 0.4:
                kw["drop_thinking"] = rng.choice([True, False])
            if rng.random() < 0.3:
                kw[rng.choice(["thinking", "enable_thinking"])] = rng.choice([True, False, None])
            with self.subTest(trial=trial):
                self._assert_matches_jinja(msgs, tools, rng.choice([True, False]), **kw)

    def test_long_agent_history_matches_jinja(self):
        tools = [{"name": f"tool_{i}", "description": "desc", "parameters": {"type": "object", "properties": {"a": {"type": "string"}}}}
                 for i in range(12)]
        msgs = [{"role": "system", "content": "You are a coding agent."}]
        for i in range(300):
            msgs.append({"role": "user", "content": f"step {i}"})
            msgs.append({"role": "assistant", "content": f"ok {i}", "reasoning_content": f"plan {i}",
                         "tool_calls": [{"id": f"c{i}", "function": {"name": f"tool_{i % 12}", "arguments": {"a": f"v{i}"}}}]})
            msgs.append({"role": "tool", "tool_call_id": f"c{i}", "content": f"out {i}"})
        msgs.append({"role": "user", "content": "done"})
        self._assert_matches_jinja(msgs, tools, True)


if __name__ == "__main__":
    unittest.main()
