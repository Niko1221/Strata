"""serve/test_tool_routing.py - opt-in per-turn MCP server routing (serve/tool_route.py).

    python -m unittest serve.test_tool_routing -v
"""
from __future__ import annotations

import collections
import os
import sys
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from serve import mcp as mcp_mod  # noqa: E402
from serve import tool_route  # noqa: E402

SERVERS = ("filesystem", "python", "math", "grep", "memory", "playwright")


def _msg(role, content):
    return {"role": role, "content": content}


def _hub(server_names=SERVERS, settings=None) -> mcp_mod.McpHub:
    """An McpHub without __init__ so no MCP subprocess or thread is ever started."""
    hub = mcp_mod.McpHub.__new__(mcp_mod.McpHub)
    hub.media_dir = None
    hub.settings = {**mcp_mod.DEFAULTS, **(settings or {})}
    hub.servers = {}
    hub.threads = []
    for sname in server_names:
        tools = [
            {"name": "read_a", "description": f"{sname} read_a", "inputSchema": {"type": "object"}},
            {"name": "write_b", "description": f"{sname} write_b", "inputSchema": {"type": "object"}},
        ]
        hub.servers[sname] = SimpleNamespace(name=sname, status="ready", tools=tools)
    hub._routes = {}
    hub._route_state = collections.OrderedDict()
    hub._route_lock = threading.Lock()
    hub._last_route = None
    return hub


class _BoomList(list):
    def __reversed__(self):
        raise RuntimeError("synthetic failure in message scan")


class ToolRoutePureTests(unittest.TestCase):
    def test_chinese_greetings_offer_nothing(self):
        for text in ("你好", "您好", "谢谢，辛苦了", "早上好呀"):
            self.assertEqual(tool_route.pick(SERVERS, [_msg("user", text)], "auto", collections.OrderedDict()), set())

    def test_english_greetings_offer_nothing(self):
        for text in ("hello", "thank you", "good morning"):
            self.assertEqual(tool_route.pick(SERVERS, [_msg("user", text)], "auto", collections.OrderedDict()), set())

    def test_greeting_words_plus_task_keep_tools(self):
        got = tool_route.pick(SERVERS, [_msg("user", "你好，帮我看看这个文件")], "auto", collections.OrderedDict())
        self.assertIn("filesystem", got)
        self.assertNotIn("playwright", got)

    def test_playwright_keyword_gates(self):
        got = tool_route.pick(SERVERS, [_msg("user", "帮我打开 https://example.com 截图")], "auto", collections.OrderedDict())
        self.assertIn("playwright", got)
        self.assertIn("filesystem", got)
        self.assertNotIn("memory", got)

    def test_memory_keyword_gates(self):
        got = tool_route.pick(SERVERS, [_msg("user", "请记住这个数字 42")], "auto", collections.OrderedDict())
        self.assertIn("memory", got)
        self.assertNotIn("playwright", got)

    def test_new_non_niche_server_defaults_on(self):
        names = list(SERVERS) + ["acme_extra"]
        got = tool_route.pick(names, [_msg("user", "check the python code")], "auto", collections.OrderedDict())
        self.assertIn("acme_extra", got)
        self.assertIn("grep", got)

    def test_off_mode_returns_none(self):
        self.assertIsNone(tool_route.pick(SERVERS, [_msg("user", "你好")], "off", collections.OrderedDict()))

    def test_none_or_empty_messages_return_none(self):
        self.assertIsNone(tool_route.pick(SERVERS, None, "auto", None))
        self.assertIsNone(tool_route.pick(SERVERS, [], "auto", None))

    def test_exception_returns_none(self):
        self.assertIsNone(tool_route.pick(SERVERS, _BoomList([_msg("user", "hi")]), "auto", None))

    def test_block_list_content_text_joined(self):
        content = [{"type": "image_url", "image_url": {"url": "data:image/png;base64,xx"}},
                   {"type": "text", "text": "打开网页截图"}]
        got = tool_route.pick(SERVERS, [_msg("user", content)], "auto", collections.OrderedDict())
        self.assertIn("playwright", got)


class SessionStickinessTests(unittest.TestCase):
    def test_text_only_turn_does_not_lose_servers(self):
        state = collections.OrderedDict()
        t1 = [_msg("user", "打开 https://example.com 截图")]
        t2 = t1 + [_msg("assistant", "已经打开了"), _msg("user", "谢谢")]
        t3 = t2 + [_msg("assistant", "不客气"), _msg("user", "你好")]
        r1 = tool_route.pick(SERVERS, t1, "auto", state)
        self.assertIn("playwright", r1)
        r2 = tool_route.pick(SERVERS, t2, "auto", state)
        self.assertIn("playwright", r2)
        self.assertTrue(r1 <= r2)
        r3 = tool_route.pick(SERVERS, t3, "auto", state)
        self.assertIn("playwright", r3)
        self.assertTrue(r2 <= r3)
        self.assertEqual(tool_route._session_key(t1), tool_route._session_key(t2))

    def test_system_prompt_key_stable(self):
        state = collections.OrderedDict()
        sysm = _msg("system", "you are helpful")
        t1 = [sysm, _msg("user", "打开网页截图")]
        t2 = t1 + [_msg("assistant", "ok"), _msg("user", "谢谢")]
        tool_route.pick(SERVERS, t1, "auto", state)
        got = tool_route.pick(SERVERS, t2, "auto", state)
        self.assertIn("playwright", got)
        self.assertEqual(tool_route._session_key(t1), tool_route._session_key(t2))

    def test_shared_prefix_union_never_shrinks(self):
        state = collections.OrderedDict()
        a = [_msg("user", "打开 https://example.com 截图")]
        b = [_msg("user", "打开 https://example.com 截图")]  # identical first 80 chars share a key
        b = b + [_msg("user", "顺便记住数字 42")]
        tool_route.pick(SERVERS, a, "auto", state)
        got_b = tool_route.pick(SERVERS, b, "auto", state)
        self.assertTrue({"playwright", "memory"} <= got_b)
        # A subsequent pure greeting on a fresh key keeps its own empty result
        c = [_msg("user", "另一个全新的问题寒暄：你好")]
        self.assertIsNotNone(tool_route.pick(SERVERS, c, "auto", state))

    def test_used_tools_history_not_treated_as_pure_greeting(self):
        msgs = [_msg("user", "查一下"), {"role": "assistant", "content": None, "tool_calls": [{"id": "x"}]},
                _msg("tool", "result"), _msg("user", "谢谢")]
        got = tool_route.pick(SERVERS, msgs, "auto", collections.OrderedDict())
        self.assertTrue(got and "filesystem" in got)


class HubTemplateToolsTests(unittest.TestCase):
    def test_default_settings_opt_out_all_tools(self):
        hub = _hub()
        self.assertEqual(mcp_mod.DEFAULTS["tool_routing"], "off")
        out = hub.template_tools(messages=[_msg("user", "你好")])
        self.assertEqual(len(out), 12)  # 6 servers x 2 synthetic tools

    def test_settings_from_parses_tool_routing(self):
        sf = mcp_mod.settings_from
        self.assertEqual(sf({"mcp": {"tool_routing": "auto"}}), {"tool_routing": "auto"})
        self.assertEqual(sf({"mcp": {"tool_routing": "OFF", "max_rounds": 12}}), {"tool_routing": "off", "max_rounds": 12})
        self.assertEqual(sf({}), {})
        for bad in ("weird", True, 123):
            with self.assertRaises(SystemExit):
                sf({"mcp": {"tool_routing": bad}})

    def test_hub_from_settings_parses_config_end_to_end(self):
        cfg = {"mcp": {"tool_routing": "auto", "max_rounds": 20}}
        settings = mcp_mod.settings_from(cfg)
        hub = _hub(settings=settings)
        self.assertEqual(hub.template_tools(messages=[_msg("user", "你好")]), [])

    def test_auto_mode_filters_greeting(self):
        hub = _hub(settings={"tool_routing": "auto"})
        self.assertEqual(hub.template_tools(messages=[_msg("user", "你好")]), [])

    def test_auto_mode_filters_niche_and_logs(self):
        hub = _hub(settings={"tool_routing": "auto"})
        out = hub.template_tools(messages=[_msg("user", "请看一下代码文件"), _msg("user", "看一下代码风格")])
        names = {t["name"] for t in out}
        self.assertFalse(any(n.startswith("playwright__") or n.startswith("memory__") for n in names))
        self.assertTrue(any(n.startswith("grep__") for n in names))

    def test_env_overrides_setting(self):
        hub = _hub(settings={"tool_routing": "auto"})
        with patch.dict(os.environ, {"STRATA_TOOL_ROUTING": "off"}):
            self.assertEqual(len(hub.template_tools(messages=[_msg("user", "你好")])), 12)
        hub2 = _hub(settings={"tool_routing": "off"})
        with patch.dict(os.environ, {"STRATA_TOOL_ROUTING": "auto"}):
            self.assertEqual(hub2.template_tools(messages=[_msg("user", "你好")]), [])

    def test_none_messages_returns_all_even_in_auto(self):
        hub = _hub(settings={"tool_routing": "auto"})
        self.assertEqual(len(hub.template_tools(messages=None)), 12)
        self.assertEqual(len(hub.template_tools()), 12)

    def test_exclude_still_wins(self):
        hub = _hub(settings={"tool_routing": "auto"})
        full = hub.template_tools(exclude={"grep__read_a"}, messages=[_msg("user", "grep the code")])
        self.assertFalse(any(t["name"] == "grep__read_a" for t in full))

    def test_max_sessions_lru_bound(self):
        state = collections.OrderedDict()
        for i in range(100):
            tool_route.pick(SERVERS, [_msg("user", f"unique task {i}")], "auto", state)
        self.assertEqual(len(state), tool_route.MAX_SESSIONS)

    def test_concurrent_hub_access_bounded_and_safe(self):
        hub = _hub(settings={"tool_routing": "auto"})
        errors = []

        def worker(tid):
            try:
                for k in range(60):
                    hub.template_tools(messages=[_msg("user", f"session {tid}-{k % 10} inspect files")])
            except Exception as exc:  # pragma: no cover - surfaced via assert
                errors.append(exc)

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(30)
        self.assertEqual(errors, [])
        self.assertLessEqual(len(hub._route_state), tool_route.MAX_SESSIONS)


if __name__ == "__main__":
    unittest.main()
