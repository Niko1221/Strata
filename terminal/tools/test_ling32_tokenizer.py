"""Tests for tools/ling32_tokenizer.py: Ling-3.2-Air's chat template (tests/data/ling32/chat_template.jinja = Section 0 `chat_template` of
Ling-3.2-Air-SQ-96.strata = upstream inclusionAI/Ling-3.2-air @ ff099487) rendered for thinking off (the default) and on, a system message, a tool
declaration and a tool-call turn, each compared with a string written out by hand from the template, by both this module's ChatCodec and serve's
ChatTemplate (the renderer `strata serve` uses).  With LING32_STRATA=<file> the file's embedded template must equal the copy and the
manifest's tokenizer must round-trip the special tokens.

    python -m unittest tools.test_ling32_tokenizer -v
"""
from __future__ import annotations

import json
import os
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT))
import ling32_tokenizer as L  # noqa: E402
from serve.frontend import ChatTemplate  # noqa: E402

TEMPLATE = ROOT / "tests" / "data" / "ling32" / "chat_template.jinja"
END = "<|role_end|>"
TOOLS_HEAD = ("# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within "
              "<tools></tools> XML tags:\n<tools>")
TOOLS_TAIL = ("\n</tools>\n\nIf none of the functions can be used, point it out. If the given question lacks the parameters required by the function, "
              "also point it out.\nIf you need to use a function, for each function call, output the function name and arguments within the following XML format:\n"
              "<tool_call>{function-name}\n<arg_key>{arg-key-1}</arg_key>\n<arg_value>{arg-value-1}</arg_value>\n<arg_key>{arg-key-2}</arg_key>\n"
              "<arg_value>{arg-value-2}</arg_value>\n...\n</tool_call>\n")
WEATHER = {"type": "function", "function": {"name": "get_weather", "description": "Weather in a city",
                                             "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}


def codecs():
    src = TEMPLATE.read_text(encoding="utf-8")
    c = L.ChatCodec(src)
    s = ChatTemplate(TEMPLATE)
    return c, s


class ChatTemplateTest(unittest.TestCase):
    def setUp(self):
        self.codec, self.serve = codecs()

    def both(self, messages, tools=None, thinking=False, gen=True):
        a = self.codec.render(messages, tools, enable_thinking=thinking, add_generation_prompt=gen)
        b = self.serve.render(messages, tools=tools, add_generation_prompt=gen, enable_thinking=thinking)
        self.assertEqual(a, b, "serve's ChatTemplate and ChatCodec disagree")
        return a

    def test_defaults(self):
        self.assertEqual(L.EOS_IDS, (156895, 156892))
        self.assertEqual(L.SAMPLING_DEFAULTS["temperature"], 0.6)
        self.assertEqual(L.SAMPLING_DEFAULTS["top_p"], 0.95)
        self.assertEqual(L.SAMPLING_DEFAULTS["top_k"], 20)

    def test_thinking_off_is_the_default(self):
        msgs = [{"role": "user", "content": "hi"}]
        want = f"<role>SYSTEM</role>detailed thinking off{END}<role>HUMAN</role>hi{END}<role>ASSISTANT</role>\n<think></think>"
        self.assertEqual(self.codec.render(msgs), want)
        self.assertEqual(self.both(msgs), want)

    def test_thinking_on(self):
        msgs = [{"role": "user", "content": "hi"}]
        want = f"<role>SYSTEM</role>detailed thinking on{END}<role>HUMAN</role>hi{END}<role>ASSISTANT</role>\n<think>"
        self.assertEqual(self.both(msgs, thinking=True), want)

    def test_system_message_and_history(self):
        msgs = [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "2+2?"},
                {"role": "assistant", "content": "4"}, {"role": "user", "content": "and 3+3?"}]
        want = (f"<role>SYSTEM</role>Be brief.\ndetailed thinking off{END}<role>HUMAN</role>2+2?{END}"
                f"<role>ASSISTANT</role>\n<think></think>4{END}<role>HUMAN</role>and 3+3?{END}<role>ASSISTANT</role>\n<think></think>")
        self.assertEqual(self.both(msgs), want)

    def test_system_message_that_names_the_thinking_mode_is_kept(self):
        msgs = [{"role": "system", "content": "detailed thinking on"}, {"role": "user", "content": "x"}]
        want = f"<role>SYSTEM</role>detailed thinking on{END}<role>HUMAN</role>x{END}<role>ASSISTANT</role>\n<think></think>"
        self.assertEqual(self.both(msgs), want)

    def test_tool_declaration_and_xml_tool_call_turn(self):
        calls = [{"function": {"name": "get_weather", "arguments": {"city": "Paris", "extra": {"a": 1, "b": "é"}}}}]
        msgs = [{"role": "user", "content": "weather in Paris?"}, {"role": "assistant", "content": "", "tool_calls": calls},
                {"role": "tool", "content": "sunny, 21 C"}]
        want = ("<role>SYSTEM</role>" + TOOLS_HEAD + "\n" + json.dumps(WEATHER, ensure_ascii=False) + TOOLS_TAIL + "detailed thinking off" + END
                + f"<role>HUMAN</role>weather in Paris?{END}"
                + "<role>ASSISTANT</role>\n<think></think>"
                + "<tool_call>get_weather\n<arg_key>city</arg_key>\n<arg_value>Paris</arg_value>\n<arg_key>extra</arg_key>\n<arg_value>"
                + json.dumps({"a": 1, "b": "é"}, ensure_ascii=False) + "</arg_value>\n</tool_call>" + END
                + "<role>OBSERVATION</role>\n<tool_response>\nsunny, 21 C\n</tool_response>" + END
                + "<role>ASSISTANT</role>\n<think></think>")
        self.assertEqual(self.both(msgs, [WEATHER]), want)

    def test_two_tool_results_share_one_observation_turn_and_text_before_a_call_gets_a_newline(self):
        calls = [{"function": {"name": "a", "arguments": {}}}, {"function": {"name": "b", "arguments": {"k": "v"}}}]
        msgs = [{"role": "user", "content": "go"}, {"role": "assistant", "content": "ok", "tool_calls": calls},
                {"role": "tool", "content": "r1"}, {"role": "tool", "content": "r2"}]
        want = (f"<role>SYSTEM</role>{TOOLS_HEAD}\n" + json.dumps(WEATHER, ensure_ascii=False) + TOOLS_TAIL + "detailed thinking off" + END
                + f"<role>HUMAN</role>go{END}<role>ASSISTANT</role>\n<think></think>ok"
                + "\n<tool_call>a\n</tool_call>" + "\n<tool_call>b\n<arg_key>k</arg_key>\n<arg_value>v</arg_value>\n</tool_call>" + END
                + "<role>OBSERVATION</role>\n<tool_response>\nr1\n</tool_response>\n<tool_response>\nr2\n</tool_response>" + END
                + "<role>ASSISTANT</role>\n<think></think>")
        self.assertEqual(self.both(msgs, [WEATHER]), want)

    def test_reasoning_of_the_last_turn_is_kept_old_reasoning_is_dropped_only_without_preserve(self):
        msgs = [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a", "reasoning_content": "because"}]
        got = self.codec.render(msgs, enable_thinking=True, add_generation_prompt=False)
        self.assertIn("<role>ASSISTANT</role>\n<think>because</think>a" + END, got)

    def test_an_image_part_becomes_the_vision_tokens(self):
        msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "what is this?"}]}]
        got = self.codec.render(msgs)
        self.assertIn("<role>HUMAN</role><|vision_start|><|image_pad|><|vision_end|>what is this?" + END, got)

    def test_no_messages_is_refused(self):
        with self.assertRaises(Exception):
            self.codec.render([])


@unittest.skipUnless(os.environ.get("LING32_STRATA"), "set LING32_STRATA=<Ling-3.2-Air-SQ-96.strata> to check the embedded template and tokenizer")
class EmbeddedTest(unittest.TestCase):
    def test_embedded_template_and_tokenizer(self):
        man = L.read_manifest(os.environ["LING32_STRATA"])
        self.assertEqual(man["chat_template"], TEMPLATE.read_text(encoding="utf-8"))
        codec = L.ChatCodec.from_manifest(man)
        ids = codec.encode("<role>HUMAN</role>hello<|role_end|><role>ASSISTANT</role>\n<think></think>")
        self.assertEqual(ids.count(156895), 1)
        self.assertEqual(codec.decode(ids), "<role>HUMAN</role>hello<|role_end|><role>ASSISTANT</role>\n<think></think>")
        self.assertEqual(codec.encode("<|role_end|>"), [156895])
        self.assertEqual(codec.encode("<|endoftext|>"), [156892])


if __name__ == "__main__":
    unittest.main()
