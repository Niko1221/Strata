"""The prompt serve renders for NemoChonk-Nano-95B-A7B against mistral_common 1.13's own Tekken v15 rendering (tests/data/nemochonk/mistral_common_render.json: ten cases made by
`MistralTokenizer.from_file(tekken.json).encode_chat_completion(...)`: system + user, the three effort levels, tools, multi-turn, thinking history, one and two tool rounds, unicode).  No tokenizer file
needed: the text is compared (the ids are compared in test_nemochonk_tokenizer.py)."""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

TERMINAL = Path(__file__).resolve().parents[1]
if str(TERMINAL) not in sys.path:
    sys.path.insert(0, str(TERMINAL))
if str(TERMINAL / "tools") not in sys.path:
    sys.path.insert(0, str(TERMINAL / "tools"))

from serve import frontend, nemochonk_dialect as D
from serve.frontend import ChatTemplate

DATA = TERMINAL / "tests" / "data" / "nemochonk"
GOLDEN = json.loads((DATA / "mistral_common_render.json").read_text(encoding="utf-8"))


class RenderAgainstMistralCommon(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        frontend.use_family("nemochonk")
        cls.t = ChatTemplate(DATA / "chat_template.jinja")

    @classmethod
    def tearDownClass(cls):
        frontend.use_family(None)

    def test_every_case_is_the_same_text(self):
        names = [n for n in GOLDEN if n != "effort_none"]
        self.assertGreaterEqual(len(names), 9)
        for name in names:
            case = GOLDEN[name]
            got = self.t.render(case["messages"], tools=case["tools"], reasoning_effort=case["effort"])
            self.assertEqual(got, case["text"], name)

    def test_the_default_effort_is_high_as_mistral_commons_is(self):
        # mistral_common renders `high` for a request that names none (the golden case `effort_none` is exactly that)
        case = GOLDEN["effort_none"]
        self.assertEqual(self.t.render(case["messages"]), case["text"])
        self.assertEqual(D.render_v15_prompt(case["messages"], None, "high"), case["text"])

    def test_render_v15_prompt_is_the_same_text(self):
        for name, case in GOLDEN.items():
            if name == "effort_none":
                continue
            self.assertEqual(D.render_v15_prompt(case["messages"], case["tools"], case["effort"]), case["text"], name)

    def test_none_has_no_settings_block(self):
        text = D.render_v15_prompt([{"role": "user", "content": "Hi"}], None, "none")
        self.assertEqual(text, "<s>[INST]Hi[/INST][THINK][/THINK]")
        self.assertNotIn("MODEL_SETTINGS", text)

    def test_tool_arguments_given_as_a_json_string_are_written_in_mistral_commons_form(self):
        msgs = [{"role": "user", "content": "go"}, {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "f", "arguments": '{"a":1}'}}]}]
        self.assertIn('[TOOL_CALLS]f[ARGS]{"a": 1}</s>', self.t.render(msgs))     # parsed and written again with json.dumps separators (test_nemochonk_format.HistoryArgumentsTest)

    def test_a_system_message_in_a_list_of_parts(self):
        msgs = [{"role": "system", "content": [{"type": "text", "text": "Be "}, {"type": "text", "text": "terse."}]}, {"role": "user", "content": "x"}]
        self.assertTrue(self.t.render(msgs).startswith("<s>[SYSTEM_PROMPT]Be terse.[/SYSTEM_PROMPT]"))

    def test_an_image_part_is_one_img_token(self):
        msgs = [{"role": "user", "content": [{"type": "text", "text": "what is it? "}, {"type": "image_url", "image_url": {"url": "x"}}]}]
        self.assertIn("[INST]what is it? [IMG][/INST]", self.t.render(msgs))


if __name__ == "__main__":
    unittest.main()
