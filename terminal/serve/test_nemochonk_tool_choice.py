"""Forced `tool_choice` ("required" / named tool) for Mistral 5 NemoChonk (Tekken v15).

    python -m unittest serve/test_nemochonk_tool_choice.py
"""
from __future__ import annotations

import sys
import threading
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from serve import nemochonk_dialect  # noqa: E402
from serve.frontend import forced_call  # noqa: E402
from serve.server import ByteTokenizer, Service  # noqa: E402


TOOLS = [
    {
        "name": "get_weather",
        "description": "Get weather for a city",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
    },
    {
        "name": "get_time",
        "description": "Get local time for a city",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
    },
]


class NemochonkTokenizer(ByteTokenizer):
    SPECIALS = [
        "<s>",
        "</s>",
        "[INST]",
        "[/INST]",
        "[SYSTEM_PROMPT]",
        "[/SYSTEM_PROMPT]",
        "[AVAILABLE_TOOLS]",
        "[/AVAILABLE_TOOLS]",
        "[MODEL_SETTINGS]",
        "[/MODEL_SETTINGS]",
        "[THINK]",
        "[/THINK]",
        "[TOOL_CALLS]",
        "[ARGS]",
        "[TOOL_RESULTS]",
        "[/TOOL_RESULTS]",
    ]
    special_ids = {"bos": 256, "eos": 257}


class ScriptedNemochonkEngine:
    nemochonk_engine = True
    batch = 0
    can_hold = False
    can_hold_batch = False
    max_context = 65536

    def __init__(self, tok: NemochonkTokenizer, responder):
        self.tok = tok
        self.responder = responder
        self.last = {}
        self.prompts: list[str] = []

    def generate(self, ids, max_new, sampling, cancel, embeddings=None):
        prompt_text = self.tok.decode(list(ids))
        self.prompts.append(prompt_text)
        reply = self.responder(prompt_text, len(self.prompts))
        out = self.tok.encode(reply, parse_special=True)
        for t in out[:max_new]:
            if cancel.is_set():
                break
            yield t
        self.last = {"finish": "stop", "prompt": len(ids), "gen": len(out[:max_new])}


def _make_service(responder, *, call_set_family: bool = True) -> tuple[Service, ScriptedNemochonkEngine, NemochonkTokenizer]:
    tok = NemochonkTokenizer()
    eng = ScriptedNemochonkEngine(tok, responder)
    svc = Service(eng, tok, None, "nemochonk-test")
    if call_set_family:
        svc.set_family("nemochonk")
    return svc, eng, tok


def _collect(svc: Service, messages, tools, kwargs, tool_choice, *, sampling=None):
    force = svc.force_text(forced_call(tool_choice, tools))
    ids, thinking, max_new = svc.prepare(messages, tools, kwargs, max_new=256, force=force)
    events = []
    done = None
    for kind, payload in svc.run(ids, thinking, tools, max_new, sampling or {"temperature": 0.0}, threading.Event(), force=force):
        if kind == "event":
            events.append(payload)
        elif kind == "done":
            done = payload
    reasoning = "".join(e.text for e in events if e.kind == "reasoning" and e.text)
    content = "".join(e.text for e in events if e.kind == "content" and e.text)
    calls = [e.call for e in events if e.kind == "tool_call"]
    return reasoning, content, calls, done


class TestNemochonkToolChoice(unittest.TestCase):
    def test_to_nemochonk_force_translation(self):
        self.assertIsNone(nemochonk_dialect.to_nemochonk_force(None))
        self.assertEqual(nemochonk_dialect.to_nemochonk_force(""), "")
        self.assertEqual(
            nemochonk_dialect.to_nemochonk_force("<tool_call>\n<function=get_weather>\n"),
            "[TOOL_CALLS]get_weather[ARGS]",
        )
        self.assertEqual(
            nemochonk_dialect.to_nemochonk_force("<tool_call>\n"),
            "[TOOL_CALLS]",
        )

    def test_named_tool_without_thinking(self):
        def responder(prompt, pass_n):
            self.assertEqual(pass_n, 1)
            self.assertTrue(prompt.endswith("[/INST][THINK][/THINK][TOOL_CALLS]get_weather[ARGS]"), prompt)
            self.assertNotIn("<tool_call>", prompt)
            return '{"city": "Paris"}</s>'

        svc, eng, _ = _make_service(responder)
        reasoning, content, calls, _ = _collect(
            svc,
            [{"role": "user", "content": "Weather in Paris?"}],
            TOOLS,
            {"enable_thinking": False},
            {"type": "function", "function": {"name": "get_weather"}},
        )
        self.assertEqual(len(eng.prompts), 1)
        self.assertEqual(reasoning, "")
        self.assertEqual(content, "")
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0].name, "get_weather")
        self.assertEqual(calls[0].arguments, {"city": "Paris"})

    def test_required_two_tools_without_thinking(self):
        def responder(prompt, pass_n):
            self.assertEqual(pass_n, 1)
            self.assertTrue(prompt.endswith("[/INST][THINK][/THINK][TOOL_CALLS]"), prompt)
            self.assertNotIn("<tool_call>", prompt)
            return 'get_time[ARGS]{"city": "Lyon"}</s>'

        svc, eng, _ = _make_service(responder, call_set_family=False)
        reasoning, content, calls, _ = _collect(
            svc,
            [{"role": "user", "content": "Time in Lyon?"}],
            TOOLS,
            {"enable_thinking": False},
            "required",
        )
        self.assertEqual(len(eng.prompts), 1)
        self.assertEqual(reasoning, "")
        self.assertEqual(content, "")
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0].name, "get_time")
        self.assertEqual(calls[0].arguments, {"city": "Lyon"})

    def test_named_tool_with_thinking_waits_for_think_close(self):
        def responder(prompt, pass_n):
            if pass_n == 1:
                self.assertNotIn("<tool_call>", prompt)
                return "[THINK]Checking city first.[/THINK]I will call weather.</s>"
            self.assertEqual(pass_n, 2)
            # Must cut right after [/THINK] and append [TOOL_CALLS]get_weather[ARGS] with no Qwen blank line.
            self.assertTrue(prompt.endswith("[THINK]Checking city first.[/THINK][TOOL_CALLS]get_weather[ARGS]"), prompt)
            self.assertNotIn("<tool_call>", prompt)
            return '{"city": "Paris"}</s>'

        svc, eng, _ = _make_service(responder)
        reasoning, content, calls, _ = _collect(
            svc,
            [{"role": "user", "content": "Weather in Paris?"}],
            TOOLS,
            {"reasoning_effort": "low"},
            {"type": "function", "function": {"name": "get_weather"}},
        )
        self.assertEqual(len(eng.prompts), 2)
        self.assertEqual(reasoning, "Checking city first.")
        self.assertEqual(content, "")
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0].name, "get_weather")
        self.assertEqual(calls[0].arguments, {"city": "Paris"})

    def test_required_with_thinking_waits_for_think_close(self):
        def responder(prompt, pass_n):
            if pass_n == 1:
                return "[THINK]Need current time.[/THINK]Let me check.</s>"
            self.assertEqual(pass_n, 2)
            self.assertTrue(prompt.endswith("[THINK]Need current time.[/THINK][TOOL_CALLS]"), prompt)
            self.assertNotIn("<tool_call>", prompt)
            return 'get_time[ARGS]{"city": "Bordeaux"}</s>'

        svc, eng, _ = _make_service(responder)
        reasoning, content, calls, _ = _collect(
            svc,
            [{"role": "user", "content": "Time in Bordeaux?"}],
            TOOLS,
            {"reasoning_effort": "low"},
            "required",
        )
        self.assertEqual(len(eng.prompts), 2)
        self.assertEqual(reasoning, "Need current time.")
        self.assertEqual(content, "")
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0].name, "get_time")
        self.assertEqual(calls[0].arguments, {"city": "Bordeaux"})

    def test_required_with_thinking_and_self_initiated_call(self):
        def responder(prompt, pass_n):
            self.assertEqual(pass_n, 1)
            return '[TOOL_CALLS]get_weather[ARGS]{"city": "Nice"}</s>'

        svc, eng, _ = _make_service(responder)
        reasoning, content, calls, _ = _collect(
            svc,
            [{"role": "user", "content": "Weather in Nice?"}],
            TOOLS,
            {"reasoning_effort": "low"},
            "required",
        )
        self.assertEqual(len(eng.prompts), 1)
        self.assertEqual(reasoning, "")
        self.assertEqual(content, "")
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0].name, "get_weather")
        self.assertEqual(calls[0].arguments, {"city": "Nice"})

    def test_named_tool_with_thinking_budget_wrap_up(self):
        def responder(prompt, pass_n):
            if pass_n == 1:
                return "[THINK]" + ("long reasoning " * 20) + "[/THINK]Never reached.</s>"
            self.assertEqual(pass_n, 2)
            self.assertIn("[/THINK]", prompt)
            self.assertTrue(prompt.endswith("[TOOL_CALLS]get_weather[ARGS]"), prompt)
            self.assertNotIn("<tool_call>", prompt)
            return '{"city": "Paris"}</s>'

        svc, eng, _ = _make_service(responder)
        reasoning, content, calls, _ = _collect(
            svc,
            [{"role": "user", "content": "Weather in Paris?"}],
            TOOLS,
            {"reasoning_effort": "low"},
            {"type": "function", "function": {"name": "get_weather"}},
            sampling={"temperature": 0.0, "reasoning_budget_tokens": 20},
        )
        self.assertEqual(len(eng.prompts), 2)
        self.assertTrue(reasoning.startswith("long reasoning"))
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0].name, "get_weather")
        self.assertEqual(calls[0].arguments, {"city": "Paris"})

    def test_set_family_wires_force_text_without_nemochonk_engine_flag(self):
        tok = NemochonkTokenizer()
        eng = type("GenericEngine", (), {"max_context": 65536, "batch": 0})()
        svc = Service(eng, tok, None, "nemochonk-test")
        svc.set_family("nemochonk")
        self.assertEqual(
            svc.force_text(forced_call({"type": "function", "function": {"name": "get_weather"}}, TOOLS)),
            "[TOOL_CALLS]get_weather[ARGS]",
        )
        self.assertEqual(svc.force_text(forced_call("required", TOOLS)), "[TOOL_CALLS]")


if __name__ == "__main__":
    unittest.main()
