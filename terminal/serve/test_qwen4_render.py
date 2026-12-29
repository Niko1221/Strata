"""Qwen4-35B-A3B through serve: the vendored chat template (tests/data/qwen4/chat_template.jinja) rendered by serve's own paths (frontend.ChatTemplate, frontend.effort_kwargs and
thinking_enabled under the family "qwen4", Service.render_prompt), for the levels off / low / high / xhigh, the words that would make the template raise (medium, max, a conflicting pair),
the stop ids and the model card's sampling.  Another family's words are checked unchanged.  No engine, no tokenizer.

    python -m pytest serve/test_qwen4_render.py
"""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

TERMINAL = Path(__file__).resolve().parents[1]
if str(TERMINAL) not in sys.path:
    sys.path.insert(0, str(TERMINAL))

from serve import frontend as FE  # noqa: E402
from serve import qwen4_dialect as D  # noqa: E402
from serve import server  # noqa: E402
from serve.server_parts import http_api  # noqa: E402

DATA = TERMINAL / "tests" / "data" / "qwen4"
GOLDEN = json.loads((DATA / "golden.json").read_text(encoding="utf-8"))
USER = [{"role": "user", "content": "What is the weather in Paris?"}]


class Qwen4Family(unittest.TestCase):
    """The module state of frontend (use_family) is set for the test and put back."""

    @classmethod
    def setUpClass(cls):
        cls.ct = FE.ChatTemplate(DATA / "chat_template.jinja")

    def setUp(self):
        FE.use_family("qwen4")
        self.addCleanup(FE.use_family, None)

    def render(self, **kw):
        """The prompt as serve renders it: Service.render_prompt makes the kwargs safe for the template (it raises on medium / max and on a conflicting pair)."""
        svc = object.__new__(server.Service)
        svc.hy4, svc.template, svc.stop_ids, svc.family = False, self.ct, set(), "qwen4"
        return svc.render_prompt(USER, None, kw)

    def request(self, word):
        """A client's reasoning effort word -> the prompt serve renders for it."""
        return self.render(**FE.effort_kwargs(word))


class Levels(Qwen4Family):
    def test_the_template_is_recognised_and_the_other_templates_are_not(self):
        self.assertTrue(self.ct._is_qwen4)
        self.assertFalse(FE.ChatTemplate(TERMINAL / "serve" / "chat_template.jinja")._is_qwen4)

    def test_a_request_with_no_level_is_the_templates_default_high(self):
        self.assertEqual(self.render(), GOLDEN["plain"]["string"])
        self.assertTrue(FE.thinking_enabled({}))

    def test_each_level_renders_the_reference_string(self):
        self.assertEqual(self.request("xhigh"), GOLDEN["effort_xhigh"]["string"])
        self.assertEqual(self.request("low"), GOLDEN["effort_low"]["string"])
        self.assertEqual(self.request("high"), GOLDEN["plain"]["string"])               # high is high here (Flash-Next's map sent it to xhigh)
        self.assertEqual(self.request("off"), GOLDEN["effort_off"]["string"])
        self.assertTrue(self.request("off").endswith("<think></think>"))               # off: the tail closes the thinking
        for level in ("xhigh", "low", "high"):
            self.assertTrue(self.request(level).endswith("<think>"), level)            # on: the tail opens it

    def test_the_words_clients_use_map_to_the_four_levels(self):
        for word, want in (("none", "off"), ("minimal", "off"), ("disabled", "off"), ("medium", "high"), ("max", "xhigh"), ("maximum", "xhigh"), ("XHIGH", "xhigh")):
            self.assertIn(f"Reasoning effort is set to {want}.", self.request(word), word)
        self.assertIn("Reasoning effort is set to off.", self.render(**FE.effort_kwargs(False)))
        with self.assertRaises(ValueError):
            FE.effort_kwargs("turbo")

    def test_a_kwargs_pair_that_would_raise_is_made_safe(self):
        self.assertEqual(self.render(reasoning_effort="medium"), GOLDEN["plain"]["string"])                  # medium would raise in the template
        self.assertIn("xhigh", self.render(reasoning_effort="max"))
        off = self.render(enable_thinking=False, reasoning_effort="high")                                    # the pair conflicts: thinking off wins
        self.assertEqual(off, GOLDEN["effort_off"]["string"])
        self.assertEqual(self.render(enable_thinking=True, reasoning_effort="off"), GOLDEN["effort_off"]["string"])               # the word off is thinking off
        self.assertEqual(self.render(reasoning_effort="off"), GOLDEN["effort_off"]["string"])
        self.assertEqual(self.render(enable_thinking=False), GOLDEN["thinking_false"]["string"])
        self.assertEqual(self.render(enable_thinking=True), GOLDEN["thinking_true"]["string"])

    def test_the_parser_starts_in_reasoning_only_when_the_prompt_ends_inside_think(self):
        for kw, want in (({}, True), ({"reasoning_effort": "low"}, True), ({"reasoning_effort": "xhigh"}, True), ({"enable_thinking": False}, False),
                         ({"reasoning_effort": "off"}, False), ({"reasoning_effort": "none"}, False), ({"reasoning_effort": "medium"}, True),
                         ({"enable_thinking": True, "reasoning_effort": "off"}, False)):
            self.assertEqual(FE.thinking_enabled(kw), want, kw)

    def test_the_tools_and_history_cases_render_through_serve_too(self):
        msgs = [{"role": "user", "content": "What is the weather in Paris?"}, {"role": "assistant", "content": "Sunny.", "reasoning_content": "Look it up."},
                {"role": "user", "content": "And Rome?"}]
        svc = object.__new__(server.Service)
        svc.hy4, svc.template, svc.stop_ids, svc.family = False, self.ct, set(), "qwen4"
        self.assertEqual(svc.render_prompt(msgs, None, {}), GOLDEN["history_reasoning"]["string"])
        self.assertEqual(svc.render_prompt(msgs, None, {"preserve_thinking": False}), GOLDEN["history_reasoning_nopreserve"]["string"])
        tools = [{"type": "function", "function": {"name": "search", "description": "Search.", "parameters": {"type": "object", "properties": {"q": {"type": "string"}}}}}]
        rendered = self.ct.render(USER, tools=tools)                                      # (the raw template: the tool block is the Qwen3-coder XML form)
        self.assertIn("<tool_call>\n<function={function-name}>", rendered)
        self.assertTrue(rendered.startswith("<|im_start|>system\nReasoning effort is set to high.\n\n# Tools"))


class ServiceHooks(Qwen4Family):
    def service(self):
        svc = object.__new__(server.Service)
        svc.hy4 = False
        svc.template = self.ct
        svc.stop_ids = {248046}
        svc.family = None
        return svc

    def test_tail_keeps_one_level_after_the_same_tool_history(self):
        svc = self.service()
        svc.family, svc.effort_end = "qwen4", True
        messages = [{"role": "system", "content": "Handle orders."}, {"role": "user", "content": "R" * 8200}]
        tools = [{"type": "function", "function": {"name": "search", "parameters": {"type": "object", "properties": {}}}}]
        for tools_arg in (None, tools):
            reference = self.ct.render(messages, tools=tools_arg, add_generation_prompt=False)
            head = "<|im_start|>system\nReasoning effort is set to high."
            history = (reference.replace(head + "\n\n", "<|im_start|>system\n", 1) if tools_arg else
                       reference.removeprefix(head + "<|im_end|>\n"))
            for level in D.EFFORTS:
                with self.subTest(level=level, tools=bool(tools_arg)):
                    kw = D.effort_kwargs(level)
                    prompt = svc.render_prompt(messages, tools_arg, kw)
                    if level == "off":
                        self.assertEqual(prompt, self.ct.render(messages, tools=tools_arg, **kw))
                    else:
                        directive = f"<|im_start|>system\nReasoning effort is set to {level}.<|im_end|>\n"
                        self.assertEqual(prompt, history + directive + "<|im_start|>assistant\n<think>")

    def test_tail_leaves_other_prompts_byte_identical(self):
        svc = self.service()
        svc.family = "qwen4"
        long = [{"role": "user", "content": "Reference. " * 900}]
        image = {"role": "user", "content": [{"type": "image", "image": "a.png"}]}
        for messages, enabled in ((long, False), (USER, True), (long + [image], True),
                                  (long + [{"role": "assistant", "content": "Continue me"}], True)):
            svc.effort_end = enabled
            for level in D.EFFORTS:
                kw = D.effort_kwargs(level)
                self.assertEqual(svc.render_prompt(messages, None, kw), self.ct.render(messages, **kw))

    def test_short_pinned_head_uses_the_full_prompts_header_choice(self):
        svc = self.service()
        svc.family, svc.effort_end, svc.inkling = "qwen4", True, False
        svc.tok, svc.literals = server.ByteTokenizer(), ()
        first = {"role": "system", "content": "Answer in digits."}
        for n in (10, 8500):
            messages = [first, {"role": "user", "content": "a" * n}]
            kw = D.effort_kwargs("low")
            prompt = svc.render_prompt(messages, None, kw)
            ids = svc.tok.encode(prompt, parse_special=True)
            pin = svc.resolve_prefix({"messages": 1}, messages, None, kw, ids)
            self.assertEqual(svc.tok.decode(ids[:pin["tokens"]]), prompt.split("<|im_start|>user")[0])

    def test_render_prompt_goes_through_the_dialect_for_the_family(self):
        svc = self.service()
        svc.set_family("qwen4")
        self.assertEqual(svc.family, "qwen4")
        self.assertEqual(svc.render_prompt(USER, None, {"reasoning_effort": "xhigh"}), GOLDEN["effort_xhigh"]["string"])
        self.assertEqual(svc.render_prompt(USER, None, {"reasoning_effort": "medium"}), GOLDEN["plain"]["string"])
        self.assertEqual(svc.render_prompt(USER, None, {"enable_thinking": False}), GOLDEN["effort_off"]["string"])
        self.assertEqual(svc.render_prompt(USER, None, {}), GOLDEN["plain"]["string"])

    def test_the_stop_ids_are_im_end_and_endoftext(self):
        svc = self.service()
        svc.set_family("qwen4")
        self.assertEqual(svc.stop_ids, {248046, 248044})
        self.assertEqual(D.EOS_IDS, (248046, 248044))

    def test_the_model_card_sampling_follows_the_thinking_state(self):
        thinking = http_api.model_card_sampling("qwen4exp_q4_lite", True)
        instruct = http_api.model_card_sampling("qwen4exp_q4_lite", False)
        self.assertEqual(thinking, {"temperature": 1.0, "top_p": 0.95, "top_k": 20})
        self.assertEqual(instruct, {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "presence_penalty": 1.5})
        for key, value in D.SAMPLING_THINKING.items():
            if key in thinking:
                self.assertEqual(thinking[key], value)
        for key, value in D.SAMPLING_NON_THINKING.items():
            if key in instruct:
                self.assertEqual(instruct[key], value)
        self.assertEqual(http_api.model_card_sampling("qwen4exp_q4_lite", False, greedy=True), {"temperature": 0.7, "top_p": 0.8, "top_k": 20})      # a greedy request keeps no penalty
        self.assertEqual(http_api.default_model_name({"arch": "qwen4exp_q4_lite"}), "qwen4-35b-a3b")

    def test_flash_next_words_are_untouched(self):
        FE.use_family(None)
        self.assertEqual(FE.effort_kwargs("high"), {"reasoning_effort": "xhigh"})
        self.assertEqual(FE.effort_kwargs("medium"), {"reasoning_effort": "medium"})
        self.assertEqual(FE.effort_kwargs("none"), {"enable_thinking": False})
        self.assertEqual(http_api.model_card_sampling("qwen4exp", True), {"temperature": 1.0, "top_p": 0.95, "top_k": 20})
        svc = self.service()
        svc.set_family(None)
        self.assertEqual(svc.stop_ids, {248046})


if __name__ == "__main__":
    unittest.main()
