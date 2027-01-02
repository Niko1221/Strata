"""serve/test_custom_template_kwargs.py - a model's own chat template (embedded in its GGUF, e.g. the Sharp Qwen4 template of
Nail GGUFs) takes switches such as `terse: false`; they reach the template through `chat_template_kwargs` (mock, no GPU).

    python -m unittest serve.test_custom_template_kwargs -v
"""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve import frontend  # noqa: E402
from serve.frontend import ChatTemplate, custom_template_kwargs, openai_to_messages  # noqa: E402

TEMPLATE = ("{%- for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{%- endfor %}"
            "{%- if terse is not defined or terse %}\nBE TERSE{%- endif %}\n<|im_start|>assistant\n")


class CustomTemplateKwargs(unittest.TestCase):
    def setUp(self):
        self._family = frontend._FAMILY
        frontend._FAMILY = "qwen4"

    def tearDown(self):
        frontend._FAMILY = self._family

    def test_plain_values_pass_and_owned_names_do_not(self):
        got = custom_template_kwargs({"terse": False, "preserve_thinking": True, "preserve_reasoning": False, "n": 3, "style": "x",
                                      "messages": 1, "tools": 1, "add_generation_prompt": False,
                                      "enable_thinking": False, "reasoning_effort": "low", "bad-name": 1,
                                      "obj": {"a": 1}, "lst": [1]})
        self.assertEqual(got, {"terse": False, "n": 3, "style": "x"})

    def test_request_reaches_the_template(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "chat_template.jinja"
            path.write_text(TEMPLATE, encoding="utf-8")
            tpl = ChatTemplate(path)
            for ctk, terse in (({}, True), ({"terse": True}, True), ({"terse": False}, False)):
                msgs, tools, kwargs = openai_to_messages({"messages": [{"role": "user", "content": "hi"}],
                                                          "chat_template_kwargs": ctk})
                self.assertEqual("BE TERSE" in tpl.render(msgs, tools=tools, **kwargs), terse, ctk)

    def test_thinking_off_keeps_custom_switch(self):
        _, _, kwargs = openai_to_messages({"messages": [{"role": "user", "content": "hi"}],
                                           "chat_template_kwargs": {"enable_thinking": False, "terse": False}})
        self.assertEqual(kwargs.get("terse"), False)
        self.assertIs(kwargs.get("enable_thinking"), False)

    def test_other_families_untouched(self):
        frontend._FAMILY = "hy4"
        _, _, kwargs = openai_to_messages({"messages": [{"role": "user", "content": "hi"}],
                                           "chat_template_kwargs": {"terse": False}})
        self.assertNotIn("terse", kwargs)


if __name__ == "__main__":
    unittest.main()
