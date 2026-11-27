"""serve/test_agent_loop.py - MOD_PLAN A38 (serve/agent_loop.py): the per-request behaviour counters in the turn log and
the oldString states they count.  Mock engines, no GPU.

    python -m unittest serve.test_agent_loop -v
"""
from __future__ import annotations

import json
import sys
import tempfile
import threading
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve import agent_loop as AL  # noqa: E402
from serve import loop_guard as LG  # noqa: E402
from serve.frontend import openai_to_messages  # noqa: E402
from serve.test_loop_guard import ScriptEngine, Server, Tok  # noqa: E402

SRC = "def parse(x):\n    items = x.split(',')\n    return [i.strip() for i in items]\n"


def numbered(text: str, style: str = "opencode") -> str:
    """A read tool's output: the file's lines with line numbers (opencode's two forms, Claude Code's)."""
    lines = text.split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    if style == "opencode":
        body = "\n".join(f"{i + 1:05d}| {ln}" for i, ln in enumerate(lines))
        return f"<file>\n{body}\n\n(End of file - total {len(lines)} lines)\n</file>"
    if style == "new":
        body = "\n".join(f"{i + 1}: {ln}" for i, ln in enumerate(lines))
        return f"<path>/w/p.py</path>\n<type>file</type>\n<content>\n{body}\n</content>"
    return "\n".join(f"{i + 1:6d}→{ln}" for i, ln in enumerate(lines))


class Conv:
    """A Chat Completions conversation: rounds of (name, arguments, result), one call a round."""

    def __init__(self, user="make the parser accept trailing commas"):
        self.msgs = [{"role": "user", "content": user}]
        self.n = 0
        self.names = set()

    def call(self, name, args, result="ok"):
        cid = f"c{self.n}"
        self.n += 1
        self.names.add(name)
        self.msgs.append({"role": "assistant", "content": "", "tool_calls": [
            {"id": cid, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}]})
        self.msgs.append({"role": "tool", "tool_call_id": cid, "content": result})
        return self

    def read(self, path, text=SRC, style="opencode"):
        return self.call("read", {"filePath": path}, numbered(text, style))

    def edit(self, path, old, new="x", result="Edit applied successfully."):
        return self.call("edit", {"filePath": path, "oldString": old, "newString": new}, result)

    def bash(self, cmd, result="ok"):
        return self.call("bash", {"command": cmd}, result)

    def user(self, text):
        self.msgs.append({"role": "user", "content": text})
        return self

    def req(self):
        names = sorted(self.names | {"bash", "edit", "read"})
        return {"messages": [dict(m) for m in self.msgs],
                "tools": [{"type": "function", "function": {"name": n, "parameters": {}}} for n in names]}

    def template(self):
        return openai_to_messages(self.req())[0]

    def counters(self):
        return AL.counters(self.template())


class Counters(unittest.TestCase):
    def test_no_tool_call_no_counters(self):
        self.assertIsNone(AL.counters(Conv().template()))
        self.assertIsNone(AL.counters([]))

    def test_kinds_and_streaks_are_exact(self):
        c = (Conv().read("a.py").read("b.py").edit("a.py", "items").edit("b.py", "x")
             .bash("pytest -q").edit("a.py", "i.strip").read("c.py").read("d.py").read("e.py")).counters()
        self.assertEqual((c["tool_calls"], c["rounds"], c["edits"], c["checks"], c["reads"], c["other"]),
                         (9, 9, 3, 1, 5, 0))
        self.assertEqual((c["edits_since_check"], c["reads_since_edit"]), (1, 3))
        self.assertEqual((c["max_edits_since_check"], c["max_reads_since_edit"]), (2, 3))
        self.assertEqual(c["files_edited"], 2)
        self.assertEqual(c["ends_unchecked"], 1)

    def test_it_agrees_with_the_item_33_streaks(self):
        conv = Conv()
        for i in range(5):
            conv.read("a.py").edit("a.py", "items")
        conv.bash("make -j4").edit("a.py", "items").edit("a.py", "items")
        msgs = conv.template()
        b, c = LG.behaviour(msgs, 100, 100), AL.counters(msgs)
        self.assertEqual((c["edits_since_check"], c["reads_since_edit"]), (b.edits, b.reads))

    def test_a_check_ends_the_streak_and_the_turn_starts_over(self):
        c = Conv().edit("a.py", "items").bash("python -m pytest tests").counters()
        self.assertEqual((c["edits_since_check"], c["ends_unchecked"]), (0, 0))
        conv = Conv().edit("a.py", "items").edit("a.py", "i.strip")
        self.assertEqual(conv.counters()["edits"], 2)
        conv.user("now the docs").read("README.md")                # a new user message: the turn's counts start over
        c = conv.counters()
        self.assertEqual((c["edits"], c["reads"], c["tool_calls"], c["edits_since_check"]), (0, 1, 1, 0))
        conv2 = Conv().edit("a.py", "items").user("continue").edit("a.py", "i.strip")   # (a bare "continue" does not)
        self.assertEqual(conv2.counters()["edits"], 2)

    def test_doc_edits_are_not_code_edits(self):
        c = Conv().read("README.md", "# t\n").edit("README.md", "# t", "# title").counters()
        self.assertEqual((c["edits_since_check"], c["code_edits_since_check"], c["ends_unchecked"]), (1, 0, 0))
        c = Conv().read("a.py").edit("a.py", "items").edit("NOTES.md", "x").counters()
        self.assertEqual((c["code_edits_since_check"], c["ends_unchecked"]), (1, 1))

    def test_a_request_that_does_not_end_with_a_tool_result_is_not_mid_loop(self):
        conv = Conv().read("a.py").edit("a.py", "items")
        conv.msgs.append({"role": "assistant", "content": "done"})
        self.assertEqual(AL.counters(conv.template())["ends_unchecked"], 0)

    def test_edits_on_a_file_that_was_never_read(self):
        c = Conv().edit("a.py", "items").read("b.py").edit("b.py", "items").counters()
        self.assertEqual(c["edits_unread"], 1)
        # a write created the file: an edit after it is not "unread"
        c = Conv().call("write", {"filePath": "n.py", "content": SRC}).edit("n.py", "items").counters()
        self.assertEqual(c["edits_unread"], 0)
        # the read may come from an earlier user turn of the same conversation
        c = Conv().read("a.py").user("again").edit("a.py", "items").counters()
        self.assertEqual(c["edits_unread"], 0)

    def test_claude_code_names_and_arguments(self):
        conv = Conv()
        conv.call("Read", {"file_path": "/w/a.py"}, numbered(SRC, "cc"))
        conv.call("Edit", {"file_path": "/w/a.py", "old_string": "items = x.split(',')", "new_string": "y"})
        conv.call("Edit", {"file_path": "/w/a.py", "old_string": "nope nope", "new_string": "y"})
        c = conv.counters()
        self.assertEqual((c["edits"], c["edit_old_exact"], c["edit_old_miss"], c["edits_unread"]), (2, 1, 1, 0))


class OldString(unittest.TestCase):
    def test_states(self):
        k = [AL.known_text(numbered(SRC))]
        self.assertEqual(AL.edit_old_state("items = x.split(',')", k), "exact")
        self.assertEqual(AL.edit_old_state("    items = x.split(',')\n    return [i.strip()", k), "exact")
        self.assertEqual(AL.edit_old_state("items  =  x.split(',')", k), "loose")           # only white space differs
        self.assertEqual(AL.edit_old_state("items = x.split(';')", k), "miss")
        self.assertEqual(AL.edit_old_state("items", []), "unknown")                          # never read

    def test_line_numbers_are_not_part_of_the_file(self):
        for style in ("opencode", "new", "cc"):
            text = AL.known_text(numbered(SRC, style))
            self.assertIn("def parse(x):\n    items = x.split(',')\n    return", text, style)
            self.assertNotIn("00001", text)
        # a multi-line oldString crosses the line numbers of the read output
        conv = Conv().read("a.py", style="opencode").edit("a.py", "def parse(x):\n    items = x.split(',')")
        self.assertEqual(conv.counters()["edit_old_exact"], 1)

    def test_a_file_line_that_looks_like_a_line_number_keeps_its_own_digits(self):
        # the read tool's prefix comes off once per line; the file's own "10: 'a'," line is not another prefix
        src = "table = {\n    10: 'a',\n    20: 'b',\n}\n"
        for style in ("opencode", "new", "cc"):
            text = AL.known_text(numbered(src, style))
            self.assertIn("    10: 'a',\n    20: 'b',", text, style)
            self.assertEqual(AL.edit_old_state("    10: 'a',\n    20: 'b',", [text]), "exact", style)

    def test_miss_loose_unknown_counted_and_the_failure_seen(self):
        fail = "Error: Could not find oldString in the file. It must match exactly, including whitespace."
        c = (Conv().read("a.py").edit("a.py", "return [i.strip() for i in items]").edit("a.py", "return  [i.strip()")
             .edit("a.py", "return [j.strip() for j in items]", result=fail).edit("b.py", "anything")).counters()
        self.assertEqual((c["edit_old_exact"], c["edit_old_loose"], c["edit_old_miss"], c["edit_old_unknown"]),
                         (1, 1, 1, 1))
        self.assertEqual(c["edit_failed"], 1)
        self.assertEqual((c["last_round_old_miss"], c["last_round_failed"]), (0, 0))        # the last round was b.py
        c = Conv().read("a.py").edit("a.py", "return [j.strip() for j in items]", result=fail).counters()
        self.assertEqual((c["last_round_old_miss"], c["last_round_failed"]), (1, 1))

    def test_text_the_conversation_wrote_into_the_file_is_known(self):
        c = (Conv().read("a.py").edit("a.py", "items = x.split(',')", "parts = x.rstrip(',').split(',')")
             .edit("a.py", "parts = x.rstrip(',').split(',')", "z")).counters()
        self.assertEqual((c["edit_old_exact"], c["edit_old_miss"]), (2, 0))
        # a failed edit wrote nothing
        fail = "Error: Could not find oldString in the file."
        c = (Conv().read("a.py").edit("a.py", "items = x.split(',')", "NEWTEXT", result=fail)
             .edit("a.py", "NEWTEXT")).counters()
        self.assertEqual(c["edit_old_miss"], 1)
        # a write replaces what was read before
        c = (Conv().read("a.py").call("write", {"filePath": "a.py", "content": "print(1)\n"})
             .edit("a.py", "items = x.split(',')")).counters()
        self.assertEqual(c["edit_old_miss"], 1)

    def test_a_file_never_read_stays_unknown(self):
        c = Conv().edit("a.py", "items").edit("a.py", "other text").counters()
        self.assertEqual((c["edit_old_unknown"], c["edit_old_miss"], c["edits_unread"]), (2, 0, 2))

    def test_multiedit(self):
        conv = Conv().read("a.py")
        conv.call("multiedit", {"filePath": "a.py", "edits": [{"oldString": "items", "newString": "q"},
                                                              {"oldString": "not there", "newString": "q"}]})
        c = conv.counters()
        self.assertEqual((c["edits"], c["edit_old_exact"], c["edit_old_miss"]), (1, 1, 1))

    def test_settings(self):
        self.assertFalse(AL.settings({}).active)
        self.assertFalse(AL.settings({"STRATA_AGENT_COUNTERS": "0"}).active)
        self.assertTrue(AL.settings({"STRATA_AGENT_COUNTERS": "1"}).counters)


class ServerSide(unittest.TestCase):
    """The wiring in Service.prepare / run / the turn log, against the mock engines."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def svc(self, engine, **env):
        svc = Server().service(engine)
        svc.agent_loop = AL.settings(env)
        return svc

    def prepare(self, svc, conv):
        msgs, tools, kw = openai_to_messages(conv.req())
        req = {}
        ids, thinking, max_new = svc.prepare(msgs, tools, kw, 2000, req=req)
        return req, ids, thinking, max_new, tools

    def test_default_is_untouched(self):
        svc = self.svc(ScriptEngine(Tok(), "done"))
        self.assertFalse(svc.agent_loop.active)
        req, *_ = self.prepare(svc, Conv().read("a.py").edit("a.py", "items"))
        self.assertFalse([k for k in req if k.startswith("_agent")])
        self.assertNotIn("agent_loop", svc.metrics())
        self.assertNotIn("agent_loop", svc.prometheus())

    def test_counters_go_to_the_turn_log_only_when_asked(self):
        for on in (True, False):
            svc = self.svc(ScriptEngine(Tok(), "done"), STRATA_AGENT_COUNTERS="1" if on else "")
            svc.turn_log = str(Path(self.tmp.name) / f"turns-{on}.jsonl")
            conv = Conv().read("a.py").edit("a.py", "nope nope").edit("b.py", "x")
            req, ids, thinking, max_new, tools = self.prepare(svc, conv)
            list(svc.run(ids, thinking, tools, max_new, req, threading.Event()))
            rec = json.loads(Path(svc.turn_log).read_text().splitlines()[-1])
            if on:
                self.assertEqual((rec["agent"]["edits"], rec["agent"]["edits_unread"], rec["agent"]["edit_old_miss"],
                                  rec["agent"]["reads"]), (2, 1, 1, 1))
                self.assertEqual(svc.metrics()["agent_loop"]["counted"], 1)
                self.assertIn("strata:agent_loop_counted_total 1", svc.prometheus())
            else:
                self.assertNotIn("agent", rec)


if __name__ == "__main__":
    unittest.main()
