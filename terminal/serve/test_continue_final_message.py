"""`continue_final_message`: the last assistant turn is left open; everything else renders as before."""
import unittest
from pathlib import Path

from serve.frontend import ChatTemplate, openai_to_messages
from serve.server import ByteTokenizer, MockEngine, Service

TH = [{"role": "system", "content": "You are a helpful assistant."},
      {"role": "user", "content": "วันนี้กินอะไรดี"},
      {"role": "assistant", "content": "ข้าวมันไก่ไหมคะ"},
      {"role": "user", "content": "ถ้าฝนตกล่ะ"}]
TOOLS = [{"name": "run", "description": "d", "parameters": {"type": "object", "properties": {"c": {"type": "string"}}}}]
TOOL_TURN = [{"role": "user", "content": "ls"},
             {"role": "assistant", "content": "Running.", "tool_calls": [{"function": {"name": "run", "arguments": {"c": "ls"}}}]},
             {"role": "tool", "content": "a.txt"},
             {"role": "user", "content": "thanks"}]


class ContinueFinalMessage(unittest.TestCase):
    def setUp(self):
        self.t = ChatTemplate(Path(__file__).with_name("chat_template.jinja"))
        tok = ByteTokenizer()
        self.svc = Service(MockEngine(tok, "ok"), tok, self.t)

    def test_without_flag_prompt_is_unchanged(self):
        cases = [(TH, None), (TH[:2], None), (TH + [{"role": "assistant", "content": "ได้ค่ะ"}], None),
                 (TOOL_TURN, TOOLS), (TOOL_TURN + [{"role": "assistant", "content": "ok"}], TOOLS)]
        for msgs, tools in cases:
            for extra in ({}, {"enable_thinking": False}):
                want = self.t.template.render(messages=msgs, tools=tools, add_generation_prompt=True, **extra)
                self.assertEqual(self.t.render(msgs, tools, **extra), want)
                self.assertEqual(self.t.render(msgs, tools, continue_final_message=False, **extra), want)
                self.assertEqual(self.svc.render_prompt(msgs, tools, dict(extra)), want)
        m, tools, kw = openai_to_messages({"messages": TH, "continue_final_message": False})
        self.assertNotIn("continue_final_message", kw)

    def test_flag_leaves_turn_open(self):
        msgs = TH + [{"role": "assistant", "content": "ได้ค่ะ"}]
        for kw in ({}, {"enable_thinking": False}, {"enable_thinking": True}):
            out = self.t.render(msgs, None, continue_final_message=True, **kw)
            self.assertTrue(out.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\nได้ค่ะ"), out[-80:])
            self.assertEqual(out.rsplit("<|im_start|>assistant", 1)[1].count("<think>"), 1)  # none after the prefill
            closed = self.t.render(msgs, None, add_generation_prompt=False, **kw)
            self.assertTrue(closed.startswith(out))        # same prefix up to the final content
            self.assertEqual(self.svc.render_prompt(msgs, None, {"continue_final_message": True, **kw}), out)
        self.svc.effort_end = True                          # no effort turn after an open turn
        self.assertTrue(self.svc.render_prompt(msgs, None, {"continue_final_message": True, "enable_thinking": False})
                        .endswith("ได้ค่ะ"))

    def test_parse_and_thinking_flag(self):
        body = {"messages": TH + [{"role": "assistant", "content": "ได้ค่ะ"}], "continue_final_message": True}
        m, tools, kw = openai_to_messages(body)
        self.assertIs(kw["continue_final_message"], True)
        ids, thinking, _ = self.svc.prepare(m, tools, kw)
        self.assertFalse(thinking)
        self.assertTrue(self.svc.tok.decode(ids).endswith("ได้ค่ะ"))
        with self.assertRaises(ValueError):
            openai_to_messages({**body, "continue_final_message": "yes"})

    def test_bad_last_message_is_a_400(self):
        bad = [TH, TH[:3] + [{"role": "assistant", "content": ""}], TH[:3] + [{"role": "assistant", "content": "  \n"}],
               TOOL_TURN[:2], [{"role": "user", "content": "hi"}]]
        for msgs in bad:
            m, tools, kw = openai_to_messages({"messages": msgs, "tools": [{"type": "function", "function": TOOLS[0]}],
                                               "continue_final_message": True})
            with self.subTest(last=msgs[-1]):
                with self.assertRaises(ValueError):
                    self.svc.prepare(m, tools, kw)


if __name__ == "__main__":
    unittest.main()
