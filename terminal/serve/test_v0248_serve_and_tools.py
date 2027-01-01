"""Wave-1 serve & tool-calling regression tests for v0.2.48: Q4-72 (#11031, #11596, #9673, #11406), #12108/#11813, #12048, B16 (#12138)."""
from __future__ import annotations

import hashlib
import io
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

TERMINAL = Path(__file__).resolve().parents[1]
if str(TERMINAL) not in sys.path:
    sys.path.insert(0, str(TERMINAL))

from serve import frontend, nemochonk_dialect, nemochonk_images, server  # noqa: E402
from serve.server_parts.core import ToolMarkupHold  # noqa: E402


class TestQ472ToolCalling(unittest.TestCase):
    def test_11031_object_array_not_flattened_when_schema_allows_object(self):
        schema = {
            "name": "manage_connections",
            "parameters": {
                "type": "object",
                "required": ["connections"],
                "properties": {
                    "connections": {
                        "type": "array",
                        "items": {"anyOf": [{"type": "string"}, {"type": "object"}]},
                    }
                },
            },
        }
        body = '<function=manage_connections>\n<parameter=connections>\n[{"name": "x", "mcp": true}]\n</parameter>\n</function>'
        notes = []
        call = frontend.parse_tool_call(body, schema, notes)
        self.assertEqual(call.arguments, {"connections": [{"name": "x", "mcp": True}]})
        self.assertEqual(notes, [])

    def test_11596_midline_tool_call_held_by_markup_hold(self):
        hold = ToolMarkupHold(armed=True)
        evs = hold.push([frontend.Event("content", "Check shortcut.<tool_call>\n<function=powersshell>\n<parameter=command>\nx\n</parameter>\n</function>\n</tool_call>")])
        self.assertEqual("".join(e.text for e in evs if e.kind == "content"), "Check shortcut.")
        self.assertIn("<tool_call>", hold.text)
        self.assertIn("powersshell", hold.text)

    def test_9673_tool_search_alias_to_tool_search_tool_with_spaces(self):
        tools = [{
            "name": "tool_search_tool",
            "parameters": {"type": "object", "properties": {"query": {"type": "string"}}},
        }]
        p = frontend.OutputParser(thinking=False, tools=tools, recover=True, declared_only=True)
        evs = p.feed("<tool_call> <function=tool_search> <parameter=query> browser snapshot </parameter> </function> </tool_call>")
        evs += p.finish("stop")
        calls = [e.call for e in evs if e.kind == "tool_call"]
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0].name, "tool_search_tool")
        self.assertEqual(calls[0].arguments.get("query").strip(), "browser snapshot")

    def test_11406_exec_command_equals_cmd_recovers(self):
        tools = [{
            "name": "exec_command",
            "parameters": {"type": "object", "properties": {"cmd": {"type": "string"}}},
        }]
        p = frontend.OutputParser(thinking=False, tools=tools, recover=True, declared_only=True)
        evs = p.feed("<tool_call>\n<function=exec_command=cmd>\n<parameter=cmd>\nls\n</parameter>\n</function>\n</tool_call>")
        evs += p.finish("stop")
        calls = [e.call for e in evs if e.kind == "tool_call"]
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0].name, "exec_command")


class TestQueueProgress12108(unittest.TestCase):
    def test_queued_ping_does_not_leak_active_prompt_progress(self):
        tok = server.ByteTokenizer()
        eng = server.MockEngine(tok, "hi", max_context=4096)
        svc = server.Service(eng, tok, frontend.ChatTemplate(TERMINAL / "serve/chat_template.jinja"))
        fake_pp = {"total": 20007, "cache": 0, "processed": 20007, "time_ms": 500}
        fake_run = [
            ("ping", "queued"),
            ("ping", None),
            ("event", frontend.Event("content", "ok")),
            ("done", {"finish": "stop", "prompt_tokens": 5, "completion_tokens": 1}),
        ]
        with mock.patch.object(server, "prompt_progress", return_value=fake_pp):
            chunks = list(server.openai_chunks(svc, {"return_progress": True}, [1, 2], False, None, 10, threading.Event(), run=fake_run))
        # First ping ("queued") MUST yield None (SSE keep-alive comment only, NOT another request's prompt_progress).
        self.assertIsNone(chunks[0])
        # Second ping (None = admitted PP line) yields role chunk + prompt_progress chunk.
        pp_chunks = [c for c in chunks if isinstance(c, dict) and "prompt_progress" in c]
        self.assertEqual(len(pp_chunks), 1)
        self.assertEqual(pp_chunks[0]["prompt_progress"], fake_pp)


class TestDynamicVisionCache12048(unittest.TestCase):
    def test_configurable_cache_images_honored_by_batch_and_direct_encode(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            v = server.Vision.__new__(server.Vision)
            v.dir, v.lock, v.cache, v.cache_batches = root, threading.RLock(), {}, 0
            v.cache_limit = 81
            v._evicted_keys = set()
            v._last_evict_warn = 0.0
            v.stopped = False

            class FakePipe:
                def __init__(self):
                    self.calls = 0
                    self.ans = ""

                def write(self, line):
                    _, img, out = line.split()
                    self.calls += 1
                    (root / out).write_bytes(hashlib.sha256((root / img).read_bytes()).digest())
                    self.ans = "OK 1 1 1 0\n"

                def flush(self):
                    pass

                def readline(self):
                    return self.ans

            pipe = FakePipe()
            v.proc = SimpleNamespace(stdin=pipe, stdout=pipe, poll=lambda: None)
            pics = [b"\x89PNG\r\n\x1a\n" + i.to_bytes(4, "big") for i in range(81)]
            with v.batch():
                for p in pics[:80]:
                    v.encode(p)
            self.assertEqual(len(v.cache), 80)
            self.assertEqual(pipe.calls, 80)
            # Direct encode of 81st image must NOT shrink cache back to 64!
            v.encode(pics[80])
            self.assertEqual(len(v.cache), 81)
            self.assertEqual(pipe.calls, 81)
            # Re-encoding image 0 hits cache (0 new encoder calls)
            v.encode(pics[0])
            self.assertEqual(pipe.calls, 81)
            # Adding 82nd image evicts oldest (pics[1], since pics[0] was touched); re-encoding pics[1] logs hint
            pic82 = b"\x89PNG\r\n\x1a\n" + (999).to_bytes(4, "big")
            v.encode(pic82)
            self.assertEqual(len(v.cache), 81)
            buf = io.StringIO()
            with mock.patch("sys.stdout", buf):
                v.encode(pics[1])
            self.assertIn("cache_images", buf.getvalue())


class TestNemochonkServeImageOrder11882(unittest.TestCase):
    def test_images_stay_in_message_order_in_prompt_template(self):
        tpl = frontend.ChatTemplate(TERMINAL / "data" / "nemochonk-chat_template.jinja")
        msgs = [
            {"role": "user", "content": [{"type": "image", "source": "a"}, {"type": "text", "text": "first"}]},
            {"role": "assistant", "content": "noted"},
            {"role": "user", "content": [{"type": "image", "source": "b"}, {"type": "text", "text": "second"}]},
        ]
        rendered = tpl.render(nemochonk_dialect.prepare_messages(msgs), **nemochonk_dialect.template_kwargs({}))
        i1 = rendered.find("[IMG]")
        i_first = rendered.find("first")
        i2 = rendered.find("[IMG]", i1 + 5)
        i_second = rendered.find("second")
        self.assertTrue(0 <= i1 < i_first < i2 < i_second, rendered)


class TestNemochonkThinkFirst12044(unittest.TestCase):
    def test_prefill_absorbs_redundant_leading_think_and_no_double_append(self):
        with mock.patch.object(nemochonk_dialect, "THINK_FIRST", True):
            post_tool = "[TOOL_RESULTS]ok[/TOOL_RESULTS]"
            rendered = nemochonk_dialect.finish_prompt(post_tool, [{"role": "tool", "content": "ok"}], {"reasoning_effort": "high"})
            self.assertEqual(rendered, post_tool + "[THINK]")
            self.assertEqual(nemochonk_dialect.finish_prompt(rendered, [{"role": "tool", "content": "ok"}], {"reasoning_effort": "high"}), rendered)
        p = frontend.NemochonkOutputParser(thinking=True)
        p.open_thinking()
        evs = p.feed("[THI") + p.feed("NK]Checking result.[/THINK]Done.") + p.finish("stop")
        reasoning = "".join(e.text for e in evs if e.kind == "reasoning")
        content = "".join(e.text for e in evs if e.kind == "content")
        self.assertEqual(reasoning, "Checking result.")
        self.assertEqual(content, "Done.")


if __name__ == "__main__":
    unittest.main()
