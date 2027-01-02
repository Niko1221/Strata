"""serve/test_tool_turns.py - a merged tool turn is rendered as the steps this server wrote, and as sent when that is not
proven (serve/tool_turns.py; mock engine, no GPU).

    python -m unittest serve.test_tool_turns -v
"""
from __future__ import annotations

import contextlib
import copy
import io
import json
import os
import sys
import threading
import unittest
import urllib.request
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve import tool_turns  # noqa: E402
from serve.frontend import ChatTemplate  # noqa: E402
from serve.server import ByteTokenizer, MockEngine, Service, serve  # noqa: E402

TEMPLATE = Path(__file__).with_name("chat_template.jinja")
PARAMETERS = {"type": "object", "properties": {"path": {"type": "string"}, "line": {"type": "integer"}}}
TOOLS = [{"type": "function", "function": {"name": "read", "description": "Read a file.", "parameters": PARAMETERS}}]
SWITCH = "STRATA_TOOL_TURN_RESTORE"


def call(path, line=1):
    return f"<tool_call>\n<function=read>\n<parameter=path>\n{path}\n</parameter>\n<parameter=line>\n{line}\n</parameter>\n</function>\n</tool_call>"


def reply(thought, text, *paths):
    """What the model writes after the prompt's `<think>`."""
    return f"{thought}\n</think>\n\n" + (text + "\n\n" if text and paths else text) + "\n".join(call(p, k + 1) for k, p in enumerate(paths))


STEPS = [reply("plan one", "First a.", "a.txt"), reply("plan two", "", "b.txt"), reply("plan three", "Now c.", "c.txt")]
ASK = {"role": "user", "content": "Read the files."}


def merge(history, joint="", thinking=False):
    """The assistant messages of `history` and their results as one turn, the way such a client sends them."""
    said = [m for m in history if m["role"] == "assistant"]
    turn = {"role": "assistant", "content": joint.join(m["content"] for m in said if m.get("content")),
            "tool_calls": [c for m in said for c in m["tool_calls"]]}
    if thinking:
        turn["reasoning_content"] = joint.join(m["reasoning_content"] for m in said)
    return copy.deepcopy([m for m in history if m["role"] == "user"] + [turn] + [m for m in history if m["role"] == "tool"])


class Server(unittest.TestCase):
    def setUp(self):
        env = mock.patch.dict(os.environ, {SWITCH: "1"})
        env.start()
        self.addCleanup(env.stop)
        self.tok = ByteTokenizer()
        self.engine = MockEngine(self.tok, "ok", max_context=1 << 20)
        self.svc = Service(self.engine, self.tok, ChatTemplate(TEMPLATE))
        self.httpd = serve(self.svc, port=0)
        self.addCleanup(self.httpd.server_close)
        self.addCleanup(self.httpd.shutdown)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        self.out = io.StringIO()

    def post(self, path, body, script="ok"):
        """-> the answer; the prompt the engine got is in self.prompt, what it then holds in self.cached."""
        ids = self.tok.encode(script, parse_special=True)
        self.engine.script = self.engine.scripts[0] = ids + self.engine.script[-1:]
        req = urllib.request.Request(self.base + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
        with contextlib.redirect_stdout(self.out), urllib.request.urlopen(req, timeout=60) as r:
            answer = json.loads(r.read())
        self.prompt = self.tok.decode(self.engine.last_prompt)
        self.cached = self.tok.decode(self.engine.last_prompt + ids)
        return answer

    def chat(self, messages, script="ok", **extra):
        return self.post("/v1/chat/completions", {"messages": messages, "tools": TOOLS, **extra}, script)["choices"][0]["message"]

    def as_sent(self, messages, **extra):
        with mock.patch.object(self.svc, "tool_turns", None), mock.patch.dict(os.environ, {SWITCH: ""}):
            self.chat(messages, **extra)
        return self.prompt

    def session(self, steps=STEPS, ask=ASK, result="text of {}", **extra):
        """The agent's own run, one reply at a time.  -> its history"""
        history = [ask]
        for script in steps:
            m = self.chat(history, script, **extra)
            self.assertTrue(m.get("tool_calls"), m)
            history.append({k: m[k] for k in ("role", "content", "reasoning_content", "tool_calls") if m.get(k)})
            history += [{"role": "tool", "tool_call_id": c["id"], "content": result.format(json.loads(c["function"]["arguments"])["path"])}
                        for c in m["tool_calls"]]
        return history

    def restored(self):
        return self.svc.totals.get("tool_turns_restored", 0)

    def assert_restored(self, merged, history, **extra):
        self.chat(history, **extra)
        want, before = self.prompt, self.restored()
        self.assertNotEqual(self.as_sent(merged, **extra), want)
        self.chat(merged, **extra)
        self.assertEqual(self.prompt, want)
        self.assertEqual(self.restored(), before + 1)

    def assert_as_sent(self, merged, **extra):
        want, before = self.as_sent(merged, **extra), self.restored()
        self.chat(merged, **extra)
        self.assertEqual(self.prompt, want)
        self.assertEqual(self.restored(), before)


class Restored(Server):
    def test_the_prompt_is_the_step_by_step_one_and_continues_the_cache(self):
        history = self.session()
        cached = self.cached
        for joint in ("", "\n", "\n\n"):
            for thinking in (False, True):
                with self.subTest(joint=joint, thinking=thinking):
                    self.assert_restored(merge(history, joint, thinking), history)
        self.assertTrue(self.prompt.startswith(cached), "the prompt leaves what the engine holds")
        self.assertEqual(self.prompt.count("<tool_call>\n<function=read>"), 3)
        said = self.out.getvalue()
        self.assertIn("1 merged tool turn(s) of the history rendered as the 3 steps", said)
        self.assertNotIn("a.txt", said)
        with urllib.request.urlopen(self.base + "/metrics/prometheus", timeout=30) as r:
            self.assertIn(f"strata:tool_turns_restored_total {self.restored()}", r.read().decode())

    def test_rewritten_ids_and_results_in_another_order(self):
        history = self.session()
        merged = merge(history)
        for n, (c, r) in enumerate(zip(merged[1]["tool_calls"], merged[2:])):
            c["id"] = r["tool_call_id"] = f"client-{n}"
        merged[2:] = reversed(merged[2:])
        self.assert_restored(merged, history)

    def test_error_results_and_a_new_last_result(self):
        history = self.session(result="Error: {} not found")
        history[-1]["content"] = "Error: timed out"         # no reply followed this one: it is what the request says
        self.assert_restored(merge(history), history)

    def test_a_step_with_parallel_calls_stays_one_step(self):
        history = self.session([reply("p1", "", "a", "b"), reply("p2", "", "c"), reply("p3", "", "d", "e")])
        self.assert_restored(merge(history), history)

    def test_later_turns_follow_the_restored_history(self):
        first = self.session(STEPS[:2])
        answer = self.chat(merge(first), "sum up\n</think>\n\nBoth read.")
        again = {"role": "user", "content": "And now?"}
        history = first + [{"role": "assistant", "content": answer["content"]}, again]
        merged = merge(first) + history[-2:]
        self.assert_restored(merged, history)
        self.assertIn("sum up", self.prompt)                # the reply to the merged request has its own thinking back
        more = self.chat(merged, STEPS[2])
        tail = [{"role": "assistant", "content": more["content"], "tool_calls": more["tool_calls"]},
                {"role": "tool", "tool_call_id": more["tool_calls"][0]["id"], "content": "c"}]
        self.assert_restored(merged + tail, history + tail)

    def test_two_conversations_at_once(self):
        other = {"role": "user", "content": "Another chat."}
        one, two = self.session(), self.session(ask=other, steps=STEPS[:2])
        self.assert_restored(merge(one), one)
        self.assert_restored(merge(two), two)
        self.assert_as_sent([other] + merge(one)[1:])       # the steps of one chat prove nothing in the other

    def test_anthropic_messages(self):
        tools = [{"name": "read", "description": "Read a file.", "input_schema": PARAMETERS}]
        history = [ASK]

        def send(messages, script="ok"):
            return self.post("/v1/messages", {"messages": messages, "tools": tools, "max_tokens": 4000}, script)["content"]
        for script in STEPS:
            blocks = send(history, script)
            history += [{"role": "assistant", "content": blocks},
                        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": b["id"], "content": "r " + b["input"]["path"]}
                                                     for b in blocks if b["type"] == "tool_use"]}]
        send(history)
        want = self.prompt
        send([ASK, *({"role": role, "content": [b for m in history[1:] if m["role"] == role for b in m["content"]]}
                     for role in ("assistant", "user"))])
        self.assertEqual((self.prompt, self.restored()), (want, 1))

    def test_responses(self):
        tools = [{"type": "function", "name": "read", "description": "Read a file.", "parameters": PARAMETERS}]
        history = [{"type": "message", **ASK}]

        def send(items, script="ok"):
            return self.post("/v1/responses", {"input": items, "tools": tools, "store": False}, script)["output"]
        for script in STEPS[:2]:         # (a second text would be a message of its own here)
            out = [i for i in send(history, script) if i["type"] != "reasoning"]
            history += out + [{"type": "function_call_output", "call_id": i["call_id"], "output": "r " + i["arguments"]}
                              for i in out if i["type"] == "function_call"]
        send(history)
        want = self.prompt
        send([i for kind in ("message", "function_call", "function_call_output") for i in history if i["type"] == kind])
        self.assertEqual((self.prompt, self.restored()), (want, 1))


class AsSent(Server):
    def test_a_parallel_answer(self):
        self.assert_as_sent(self.session([reply("p", "Both.", "a", "b")]))

    def test_a_history_that_fits_two_ways(self):
        """The first reply was written again with both calls: the merged turn may be either."""
        history = self.session([reply("p1", "", "a"), reply("p2", "", "a")])
        merged = merge(history)
        self.assert_restored(merged, history)
        self.chat([ASK], reply("p3", "", "a", "a"))
        merged[1]["tool_calls"][1]["function"]["arguments"] = json.dumps({"path": "a", "line": 2})
        self.assert_as_sent(merged)
        self.chat([ASK], "p4\n</think>\n\n" + call("a") + "\n" + call("a"))
        self.assert_as_sent(merge(history))

    def test_anything_changed_missing_or_added(self):
        history = self.session()
        good = merge(history, thinking=True)

        def case(name, change):
            merged = copy.deepcopy(good)
            change(merged, merged[1], merged[1]["tool_calls"])
            with self.subTest(name):
                self.assert_as_sent(merged)
        case("arguments", lambda m, t, c: c[1]["function"].update(arguments='{"path": "x", "line": 1}'))
        case("last call's arguments", lambda m, t, c: c[2]["function"].update(arguments='{"path": "x", "line": 1}'))
        case("call name", lambda m, t, c: c[0]["function"].update(name="write"))
        case("calls in another order", lambda m, t, c: c.reverse())
        case("an earlier result", lambda m, t, c: m[2].update(content="[old result removed]"))
        case("results swapped", lambda m, t, c: (m[2].update(content="text of b.txt"), m[3].update(content="text of a.txt")))
        case("the user's words", lambda m, t, c: m[0].update(content="Read them."))
        case("a system prompt", lambda m, t, c: m.insert(0, {"role": "system", "content": "Be brief."}))
        case("text changed", lambda m, t, c: t.update(content=t["content"].replace("First", "Then")))
        case("text dropped", lambda m, t, c: t.update(content=""))
        case("text added", lambda m, t, c: t.update(content=t["content"] + " Done."))
        case("thinking of one step only", lambda m, t, c: t.update(reasoning_content="plan three"))
        case("a result missing", lambda m, t, c: m.pop())
        case("a result too many", lambda m, t, c: m.append(dict(m[-1], tool_call_id="more")))
        case("a call and its result missing", lambda m, t, c: (c.pop(1), m.pop(3)))
        case("a call repeated", lambda m, t, c: (c.append(dict(c[2], id="again")), m.append(dict(m[4], tool_call_id="again"))))
        case("no ids", lambda m, t, c: [x.pop("id") for x in c] and [r.pop("tool_call_id") for r in m[2:]])
        case("one id twice", lambda m, t, c: (c[1].update(id=c[0]["id"]), m[3].update(tool_call_id=c[0]["id"])))
        case("an unknown id", lambda m, t, c: m[4].update(tool_call_id="unknown"))
        case("a user message between the results", lambda m, t, c: m.insert(3, ASK))
        self.assert_restored(good, history)

    def test_another_user_other_tools_and_a_restart(self):
        history = self.session(user="one")
        merged = merge(history)
        self.assert_as_sent(merged, user="two")
        self.assert_as_sent(merged)
        self.assert_as_sent(merged, user="one", tools=TOOLS + [{"type": "function", "function": {"name": "write", "parameters": PARAMETERS}}])
        self.assert_restored(merged, history, user="one")
        self.svc.tool_turns = tool_turns.ToolTurns(self.svc._digest_message, self.svc._answer_key)      # a restart: nothing known
        self.assert_as_sent(merged, user="one")

    def test_off_by_default(self):
        for value in (None, "", "0"):
            with self.subTest(value), mock.patch.dict(os.environ):
                os.environ.pop(SWITCH)
                if value is not None:
                    os.environ[SWITCH] = value
                svc = Service(self.engine, self.tok, ChatTemplate(TEMPLATE))
                self.assertIsNone(svc.tool_turns)
                with mock.patch.object(svc, "_encode_prompt", side_effect=lambda m, *a, **k: seen.append(m) or ([1], False)):
                    from serve.frontend import openai_to_messages
                    seen, history = [], merge(self.session())
                    messages, tools, kwargs = openai_to_messages({"messages": history, "tools": TOOLS})
                    before = copy.deepcopy(messages)
                    svc.prepare(messages, tools, kwargs, 16)
                self.assertEqual(seen, [before])
                self.assertEqual(set(before[1]), {"role", "content", "tool_calls"})


class Table(unittest.TestCase):
    def setUp(self):
        self.turns = tool_turns.ToolTurns(Service._digest_message, Service._answer_key)

    @staticmethod
    def calls(*names):
        return [{"function": {"name": n, "arguments": {}}} for n in names]

    def test_bounded_and_without_text(self):
        self.turns.MAX = 10
        for n in range(50):
            self.turns.remember(b"%d" % n, f"secret {n}", self.calls("secret"), "secret")
        self.assertEqual(list(self.turns._after), [b"%d" % n for n in range(40, 50)])
        self.assertNotIn("secret", repr(self.turns._after))
        self.turns.remember(None, "x", self.calls("a"), "")         # no conversation known: not kept
        self.turns.remember(b"y", "x", [], "")                      # no calls: not kept
        self.assertEqual(len(self.turns._after), 10)

    def test_too_many_replies_after_one_prefix_are_no_evidence(self):
        for n in range(tool_turns.ToolTurns.MAX_REPLIES + 3):
            self.turns.remember(b"p", f"{n}", self.calls("a"), "")
        self.assertEqual(self.turns._replies(b"p"), [])

    def test_thinking_written_two_ways_is_not_used(self):
        for thought in ("one", "two", "two"):
            self.turns.remember(b"p", "x", self.calls("a"), thought)
        (_, reply), = self.turns._replies(b"p")
        self.assertIsNone(reply.thinking)

    def test_a_field_it_does_not_know_keeps_the_turn(self):
        turn = {"role": "assistant", "content": "", "tool_calls": self.calls("a", "b"), tool_turns.PAIRED: True, "added_tools": []}
        messages = [turn, {"role": "tool", "content": "1"}, {"role": "tool", "content": "2"}]
        self.assertEqual(self.turns.restore(messages, tool_turns.hashlib.blake2b(digest_size=16)), (0, 0))
        self.assertEqual(messages[0], {"role": "assistant", "content": "", "tool_calls": self.calls("a", "b"), "added_tools": []})

    def test_long_turns_and_threads(self):
        """Eight conversations of 200 steps, written and restored at the same time."""
        failed = []

        def conversation(k):
            try:
                h = tool_turns.hashlib.blake2b(b"%d" % k, digest_size=16)
                start, steps = h.copy(), []
                for n in range(200):
                    self.turns.remember(h.digest(), f"t{n} ", self.calls(f"f{n}"), "")
                    steps += [{"role": "assistant", "content": f"t{n} ", "tool_calls": self.calls(f"f{n}")}, {"role": "tool", "content": f"r{k} {n}"}]
                    for m in steps[-2:]:
                        Service._digest_message(h, m)
                merged = [{"role": "assistant", "content": "".join(m["content"] for m in steps[::2]), tool_turns.PAIRED: True,
                           "tool_calls": [c for m in steps[::2] for c in m["tool_calls"]]}, *steps[1::2]]
                if self.turns.restore(merged, start) != (1, 200) or merged != steps:
                    failed.append(k)
            except Exception as e:                      # noqa: BLE001 - reported by the test's own thread
                failed.append(e)
        threads = [threading.Thread(target=conversation, args=(k,)) for k in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual(failed, [])


class Configure(unittest.TestCase):
    def test_the_run_configs_env_switches_it_on_and_off(self):
        svc = type("Svc", (), {"_digest_message": staticmethod(lambda h, m: None), "_answer_key": staticmethod(lambda c, t: c)})()
        self.addCleanup(setattr, tool_turns, "_ON", None)
        said = []
        with mock.patch.dict(os.environ, {SWITCH: "0"}):        # the process's environment says off, the config on
            tool_turns.configure(svc, {SWITCH: "1"}, say=said.append)
            self.assertTrue(tool_turns.enabled())
            self.assertIsInstance(svc.tool_turns, tool_turns.ToolTurns)
            self.assertEqual(len(said), 1)
            tool_turns.configure(svc, {}, say=said.append)
            self.assertFalse(tool_turns.enabled())
            self.assertIsNone(svc.tool_turns)
            self.assertEqual(len(said), 1)


if __name__ == "__main__":
    unittest.main()
