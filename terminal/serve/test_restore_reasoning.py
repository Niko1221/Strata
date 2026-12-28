"""serve/test_restore_reasoning.py - an answer sent back without its thinking gets the thinking this server wrote for it
(mock engine, no GPU).

The template keeps a turn's thinking (preserve_thinking), and OpenAI chat clients drop reasoning_content from the
history, so the next prompt left the conversation cache at that turn and the whole answer was read again.

    python -m unittest serve.test_restore_reasoning -v
"""
from __future__ import annotations

import json
import re
import sys
import unittest
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve.frontend import ChatTemplate  # noqa: E402
from serve.server import ByteTokenizer, MockEngine, Service, serve  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


class RestoreReasoning(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tok = ByteTokenizer()
        cls.engine = MockEngine(cls.tok, "<think>\nmy private plan\n</think>\n\nthe answer", max_context=8192)
        cls.svc = Service(cls.engine, cls.tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        cls.httpd = serve(cls.svc, port=0)
        cls.base = f"http://127.0.0.1:{cls.httpd.server_address[1]}"

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()

    def setUp(self):
        self.svc.recent_reasoning.clear()

    def chat(self, messages, stream=False):
        req = urllib.request.Request(self.base + "/v1/chat/completions",
                                     data=json.dumps({"messages": messages, "stream": stream}).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=30) as r:
            r.read()
        return self.tok.decode(self.engine.last_prompt)

    def test_dropped_thinking_comes_back(self):
        for stream in (False, True):
            with self.subTest(stream=stream):
                self.svc.recent_reasoning.clear()
                self.chat([{"role": "user", "content": "q1"}], stream)
                prompt = self.chat([{"role": "user", "content": "q1"}, {"role": "assistant", "content": "the answer"},
                                    {"role": "user", "content": "q2"}], stream)
                self.assertIn("<think>\nmy private plan\n</think>\n\nthe answer", prompt)

    def test_client_thinking_and_unknown_answers_stay(self):
        self.chat([{"role": "user", "content": "q1"}])
        prompt = self.chat([{"role": "user", "content": "q1"},
                            {"role": "assistant", "content": "the answer", "reasoning_content": "theirs"},
                            {"role": "user", "content": "q2"}])
        self.assertIn("<think>\ntheirs\n</think>\n\nthe answer", prompt)
        prompt = self.chat([{"role": "user", "content": "q1"}, {"role": "assistant", "content": "another answer"},
                            {"role": "user", "content": "q2"}])
        self.assertIn("<think>\n\n</think>\n\nanother answer", prompt)


class RestoreReasoningSameAnswer(unittest.TestCase):
    """Two replies with the same answer and different thinking: each turn of the history gets its own back (one key
    for both gave the older turn the newer thinking, and the prompt left the cache at the older turn)."""

    @classmethod
    def setUpClass(cls):
        cls.tok = ByteTokenizer()
        cls.engine = MockEngine(cls.tok, ["<think>\nplan one\n</think>\n\nok", "<think>\nplan two\n</think>\n\nok"],
                                max_context=8192)
        cls.svc = Service(cls.engine, cls.tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        cls.httpd = serve(cls.svc, port=0)
        cls.base = f"http://127.0.0.1:{cls.httpd.server_address[1]}"

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()

    def setUp(self):
        self.svc.recent_reasoning.clear()
        self.engine.turns, self.engine.script = 0, self.engine.scripts[0]

    def chat(self, messages):
        req = urllib.request.Request(self.base + "/v1/chat/completions", data=json.dumps({"messages": messages}).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=30) as r:
            r.read()
        return self.tok.decode(self.engine.last_prompt)

    def test_each_turn_gets_its_own_thinking(self):
        u = lambda s: {"role": "user", "content": s}
        ok = {"role": "assistant", "content": "ok"}
        self.chat([u("first question")])
        self.chat([u("first question"), ok, u("second question")])
        prompt = self.chat([u("first question"), ok, u("second question"), ok, u("third question")])
        one, two = prompt.index("plan one"), prompt.index("plan two")
        self.assertLess(prompt.index("first question"), one)
        self.assertLess(one, prompt.index("second question"))
        self.assertLess(prompt.index("second question"), two)

    def test_a_turn_without_its_own_thinking_gets_none(self):
        u = lambda s: {"role": "user", "content": s}
        ok = {"role": "assistant", "content": "ok"}
        self.chat([u("question x")])   # this reply's thinking is remembered with "question x" before it
        prompt = self.chat([u("question y"), ok, u("question z")])   # an "ok" that no reply here wrote
        self.assertNotIn("plan", prompt)


class RestoreReasoningSameMessage(unittest.TestCase):
    """The same message comes again and gets the same answer with other thinking: a user who says "go on", an agent that
    calls a tool again with the same result.  A turn's thinking stays what it was when the turn was written."""

    def setUp(self):
        self.tok = ByteTokenizer()
        self.engine = MockEngine(self.tok, "x", max_context=1 << 20)
        self.svc = Service(self.engine, self.tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        self.httpd = serve(self.svc, port=0)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        self.end = self.engine.script[-1:]

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()

    def chat(self, messages, plan, answer):
        """One request; the reply thinks `plan`.  -> the plans in its prompt's history, in order."""
        self.engine.script = self.engine.scripts[0] = self.tok.encode(f"<think>\n{plan}\n</think>\n\n{answer}", parse_special=True) + self.end
        req = urllib.request.Request(self.base + "/v1/chat/completions", data=json.dumps({"messages": messages}).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=60) as r:
            self.message = json.loads(r.read())["choices"][0]["message"]
        return re.findall(r"plan [a-z]?\d+", self.tok.decode(self.engine.last_prompt))

    def test_the_same_answer_many_times(self):
        """40 times, more than the 32 replies kept for one answer."""
        history = [{"role": "user", "content": "go on"}]
        for k in range(41):
            self.assertEqual(self.chat(history, f"plan {k}", "same"), [f"plan {j}" for j in range(k)])
            history += [{"role": "assistant", "content": "same"}, {"role": "user", "content": "go on"}]

    def test_a_long_result_in_two_conversations_that_alternate(self):
        """The message is longer than the prompt's end that is kept with a reply; only the start of the two differs."""
        long = "clean tree " * 300
        history = {c: [{"role": "user", "content": f"watch {c}"}, {"role": "assistant", "content": f"watching {c}"},
                       {"role": "user", "content": long}] for c in "ab"}
        for k in range(6):
            for c in "ab":
                self.assertEqual(self.chat(history[c], f"plan {c}{k}", "same"), [f"plan {c}{j}" for j in range(k)])
                history[c] += [{"role": "assistant", "content": "same"}, {"role": "user", "content": long}]

    def test_a_turn_that_had_no_thinking_gets_none(self):
        go, same = {"role": "user", "content": "go on"}, {"role": "assistant", "content": "same"}
        self.chat([go], "plan 0", "same")
        self.assertEqual(self.chat([go, same, go], "", "same"), ["plan 0"])
        self.assertEqual(self.chat([go, same, go, same, go], "plan 2", "same"), ["plan 0"])
        self.assertEqual(self.chat([go, same, go, same, go, same, go], "plan 3", "same"), ["plan 0", "plan 2"])

    def test_a_system_message_may_change(self):
        go, same = {"role": "user", "content": "go on"}, {"role": "assistant", "content": "same"}
        day = lambda d, *m: [{"role": "system", "content": f"Today is day {d}."}, *m]
        self.chat(day(1, go), "plan 0", "same")
        self.assertEqual(self.chat(day(1, go, same, go), "plan 1", "same"), ["plan 0"])
        self.assertEqual(self.chat(day(2, go, same, go, same, go), "plan 2", "same"), ["plan 0", "plan 1"])

    def test_a_client_that_sends_the_thinking_back(self):
        """It also changes an earlier message, so no turn is found by the conversation.  A turn it sends without thinking had
        none; the turns before its first one with thinking are still looked up by their answer."""
        u = lambda s: {"role": "user", "content": s}
        a = lambda s, plan=None: {"role": "assistant", "content": s, **({"reasoning_content": plan} if plan else {})}
        self.chat([u("start")], "plan 0", "begun")
        self.chat([u("start"), a("begun", "plan 0"), u("(no output)")], "", "same")
        self.chat([u("start"), a("begun", "plan 0"), u("(no output)"), a("same"), u("<result>(no output)</result>")], "plan 2", "same")
        turns = [u("(no output)"), a("same"), u("<result>(no output)</result>"), a("same", "plan 2"), u("next")]
        self.assertEqual(self.chat([u("changed"), a("begun", "plan 0"), *turns], "plan 3", "done"), ["plan 0", "plan 2"])
        self.assertEqual(self.chat([u("new"), u("start"), a("begun"), u("next"), a("done", "plan 3"), u("more")], "plan 4", "end"),
                         ["plan 0", "plan 3"])


class RestoreReasoningToolCall(unittest.TestCase):
    """A tool-call turn has no answer text: its thinking is found by the call (name and arguments)."""
    TOOLS = [{"type": "function", "function": {"name": "get", "description": "d",
                                               "parameters": {"type": "object", "properties": {"q": {"type": "string"}}}}}]

    @classmethod
    def setUpClass(cls):
        cls.tok = ByteTokenizer()
        cls.engine = MockEngine(cls.tok, "<think>\nplan the call\n</think>\n\n<tool_call>\n<function=get>\n<parameter=q>\nx\n"
                                         "</parameter>\n</function>\n</tool_call>", max_context=8192)
        cls.svc = Service(cls.engine, cls.tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        cls.httpd = serve(cls.svc, port=0)
        cls.base = f"http://127.0.0.1:{cls.httpd.server_address[1]}"

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()

    def chat(self, messages):
        req = urllib.request.Request(self.base + "/v1/chat/completions",
                                     data=json.dumps({"messages": messages, "tools": self.TOOLS}).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=30) as r:
            body = json.loads(r.read())
        return body, self.tok.decode(self.engine.last_prompt)

    def test_tool_call_turn_gets_its_thinking(self):
        body, _ = self.chat([{"role": "user", "content": "find x"}])
        calls = body["choices"][0]["message"]["tool_calls"]
        _, prompt = self.chat([{"role": "user", "content": "find x"},
                               {"role": "assistant", "content": None, "tool_calls": calls},
                               {"role": "tool", "tool_call_id": calls[0]["id"], "content": "x is 1"}])
        self.assertIn("<think>\nplan the call\n</think>", prompt)


if __name__ == "__main__":
    unittest.main()
