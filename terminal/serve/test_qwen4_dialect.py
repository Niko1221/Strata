"""Qwen4-35B-A3B's chat protocol (serve/qwen4_dialect.py): the vendored template rendered by serve's ChatTemplate against the strings the reference encoder
(tests/data/qwen4/encoding_qwen4.py, Apache-2.0) wrote into golden.json, the effort words, and the parser on the template's tool-call form.  No tokenizer file needed."""
from __future__ import annotations

import copy
import importlib.util
import json
import sys
import unittest
from pathlib import Path

TERMINAL = Path(__file__).resolve().parents[1]
for p in (TERMINAL, TERMINAL / "tools"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from serve import qwen4_dialect as D
from serve.frontend import ChatTemplate, OutputParser

DATA = TERMINAL / "tests" / "data" / "qwen4"
GOLDEN = json.loads((DATA / "golden.json").read_text(encoding="utf-8"))
sys.path.insert(0, str(TERMINAL / "tools"))
import qwen4_tok_intake as T  # noqa: E402

CASES = {name: (msgs, tools, kw) for name, msgs, tools, kw in T.CASES}


class Template(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ct = ChatTemplate(DATA / "chat_template.jinja")

    def test_is_the_qwen4_template(self):
        self.assertTrue(D.is_qwen4_template(self.ct.source))
        self.assertFalse(D.is_qwen4_template((TERMINAL / "serve" / "chat_template.jinja").read_text(encoding="utf-8")))

    def test_every_golden_case_renders_the_reference_string(self):
        for name, gold in GOLDEN.items():
            msgs, tools, kw = CASES[name]
            with self.subTest(name):
                self.assertEqual(self.ct.render(copy.deepcopy(msgs), copy.deepcopy(tools), add_generation_prompt=True, **kw), gold["string"])

    def test_generation_prompt_tails(self):
        u = [{"role": "user", "content": "hi"}]
        on = self.ct.render(u, add_generation_prompt=True)
        off = self.ct.render(u, add_generation_prompt=True, enable_thinking=False)
        self.assertTrue(on.startswith("<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n"))
        self.assertTrue(on.endswith("<|im_start|>assistant\n<think>"))
        self.assertTrue(off.endswith("<|im_start|>assistant\n<think></think>"))
        self.assertIn("Reasoning effort is set to off.", off)

    def test_the_template_raises_on_words_it_does_not_know(self):
        u = [{"role": "user", "content": "hi"}]
        for kw in ({"reasoning_effort": "medium"}, {"reasoning_effort": "max"}, {"enable_thinking": False, "reasoning_effort": "low"}):
            with self.subTest(kw), self.assertRaises(Exception):
                self.ct.render(u, add_generation_prompt=True, **kw)

    def test_dialect_kwargs_never_raise(self):
        u = [{"role": "user", "content": "hi"}]
        for kw in ({"reasoning_effort": "medium"}, {"reasoning_effort": "max"}, {"reasoning_effort": "off"}, {"enable_thinking": False, "reasoning_effort": "low"},
                   {"enable_thinking": True, "reasoning_effort": "off"}, {"reasoning_effort": "xhigh"}):
            with self.subTest(kw):
                self.ct.render(u, add_generation_prompt=True, **D.template_kwargs(kw))


class Efforts(unittest.TestCase):
    def test_client_words(self):
        self.assertEqual(D.effort_kwargs("high"), {"reasoning_effort": "high"})      # not xhigh, unlike Flash-Next
        self.assertEqual(D.effort_kwargs("medium"), {"reasoning_effort": "high"})
        self.assertEqual(D.effort_kwargs("max"), {"reasoning_effort": "xhigh"})
        self.assertEqual(D.effort_kwargs("low"), {"reasoning_effort": "low"})
        self.assertEqual(D.effort_kwargs("none"), {"enable_thinking": False})
        self.assertEqual(D.effort_kwargs(False), {"enable_thinking": False})
        self.assertEqual(D.effort_kwargs(None), {})
        with self.assertRaises(ValueError):
            D.effort_kwargs("bogus")

    def test_thinking_enabled_matches_the_prompt(self):
        ct = ChatTemplate(DATA / "chat_template.jinja")
        u = [{"role": "user", "content": "hi"}]
        for kw in ({}, {"reasoning_effort": "low"}, {"reasoning_effort": "off"}, {"enable_thinking": False}, {"enable_thinking": True}):
            with self.subTest(kw):
                prompt = ct.render(u, add_generation_prompt=True, **kw)
                self.assertEqual(D.thinking_enabled(kw), not prompt.endswith("</think>"))


class Parser(unittest.TestCase):
    TOOLS = [t["function"] for t in T._TOOLS]

    def parse(self, text):
        p = OutputParser(thinking=True, tools=self.TOOLS)
        return p.feed(text) + p.finish()

    def test_reasoning_then_call(self):
        ev = self.parse("Need weather.</think>\n\n<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n<parameter=days>\n3\n</parameter>\n</function>\n</tool_call>")
        self.assertEqual("".join(e.text for e in ev if e.kind == "reasoning"), "Need weather.")
        calls = [e.call for e in ev if e.kind == "tool_call"]
        self.assertEqual([(c.name, c.arguments) for c in calls], [("get_weather", {"city": "Paris", "days": 3})])

    def test_digits_stay_a_string_where_the_schema_says_string(self):
        ev = self.parse("x</think><tool_call>\n<function=get_weather>\n<parameter=city>\n75001\n</parameter>\n</function>\n</tool_call>")
        self.assertEqual([e.call.arguments for e in ev if e.kind == "tool_call"], [{"city": "75001"}])       # the reference encoder returns int 75001; the HF compat note says string


if __name__ == "__main__":
    unittest.main()
