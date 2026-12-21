"""continue_final_message (vLLM's name, opt-in): the last message is an unfinished reply and the model goes on from its
last character.  Checked through serve's own paths (frontend.openai_to_messages, Service.render_prompt and
Service.render_continuation) with the bundled Qwen template and the vendored Qwen4-35B-A3B template: the thinking goes
on inside the open thinking block, the answer goes on after the closed one, the prompt is the template's own text up
to that character, and a request without the option renders as before.  No engine, no tokenizer.

    python -m pytest serve/test_continue_final_message.py
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

TERMINAL = Path(__file__).resolve().parents[1]
if str(TERMINAL) not in sys.path:
    sys.path.insert(0, str(TERMINAL))

from serve import frontend as FE  # noqa: E402
from serve import server  # noqa: E402

USER = {"role": "user", "content": "Count from 1 to 10."}


def request(*messages, **fields):
    return {"messages": [USER, *messages], **fields}


class Base(unittest.TestCase):
    TEMPLATE = TERMINAL / "serve" / "chat_template.jinja"
    FAMILY = None

    @classmethod
    def setUpClass(cls):
        cls.ct = FE.ChatTemplate(cls.TEMPLATE)

    def setUp(self):
        FE.use_family(self.FAMILY)
        self.addCleanup(FE.use_family, None)

    def svc(self):
        s = object.__new__(server.Service)
        s.hy4, s.template, s.stop_ids, s.family, s.inkling, s.effort_end = False, self.ct, set(), self.FAMILY, False, False
        return s

    def prompt(self, req):
        """The text serve's encode_prompt renders for an OpenAI request (before tokenizing)."""
        messages, tools, kwargs = FE.openai_to_messages(req)
        svc = self.svc()
        if FE.continuation_of(messages):
            return svc.render_continuation(messages, tools, kwargs)
        return svc.render_prompt(messages, tools, kwargs)

    def new_reply(self):
        """The prompt for a fresh reply to USER: the template's generation prompt (thinking on)."""
        return self.prompt(request())


class QwenTemplate(Base):
    def test_without_the_option_nothing_changes(self):
        req = request({"role": "assistant", "content": "1, 2, 3,"})
        messages, _, _ = FE.openai_to_messages(req)
        self.assertNotIn(FE.CONTINUE_KEY, messages[-1])
        self.assertIsNone(FE.continuation_of(messages))
        self.assertEqual(self.prompt(req), self.svc().render_prompt(messages, None, {}))

    def test_the_thinking_goes_on_inside_the_open_thinking_block(self):
        partial = "The user wants a count. Wait, should it start at 0? "
        got = self.prompt(request({"role": "assistant", "content": "", "reasoning_content": partial},
                                  continue_final_message=True))
        self.assertEqual(got, self.new_reply() + partial)       # the fresh reply's opening, then the thinking so far
        self.assertTrue(got.endswith("Wait, should it start at 0? "))   # its last character kept, trailing space too

    def test_the_answer_goes_on_after_the_closed_thinking(self):
        got = self.prompt(request({"role": "assistant", "content": "1, 2, 3,", "reasoning_content": "Count up."},
                                  continue_final_message=True))
        self.assertTrue(got.endswith("Count up.\n</think>\n\n1, 2, 3,"), got[-60:])
        finished = self.prompt(request({"role": "assistant", "content": "1, 2, 3,", "reasoning_content": "Count up."}))
        self.assertTrue(finished.startswith(got))                # the same text as the finished turn, cut at the reply's end

    def test_continuation_of_says_what_goes_on(self):
        for content, reasoning, want in (("1, 2,", None, "answer"), ("1, 2,", "r", "answer"), ("", "r", "reasoning")):
            m = {"role": "assistant", "content": content, **({"reasoning_content": reasoning} if reasoning else {})}
            messages, _, _ = FE.openai_to_messages(request(m, continue_final_message=True))
            self.assertEqual(FE.continuation_of(messages), want)

    def test_vllms_add_generation_prompt_false_is_accepted_with_it(self):
        m = {"role": "assistant", "content": "1, 2,"}
        self.assertEqual(self.prompt(request(m, continue_final_message=True, add_generation_prompt=False)),
                         self.prompt(request(m, continue_final_message=True)))

    def test_malformed_requests_are_400s(self):
        bad = [
            request(continue_final_message=True),                                                # last is the user's
            request({"role": "assistant", "content": "1,"}, continue_final_message="yes"),
            request({"role": "assistant", "content": "1,"}, continue_final_message=True, add_generation_prompt=True),
            request({"role": "assistant", "content": "1,"}, continue_final_message=0),          # not a boolean
            request({"role": "assistant", "content": "1,"}, continue_final_message=0.0),
            request({"role": "assistant", "content": "1,"}, continue_final_message=1),
            request({"role": "assistant", "content": ""}, continue_final_message=True),         # nothing to go on from
            request({"role": "assistant", "content": "",
                     "tool_calls": [{"function": {"name": "f", "arguments": {}}}]}, continue_final_message=True),
        ]
        for req in bad:
            with self.assertRaises(ValueError, msg=str(req)):
                FE.openai_to_messages(req)

    def test_add_generation_prompt_is_ignored_without_the_option(self):
        # as on main: a client that already sends add_generation_prompt (either value) sees no change
        m = {"role": "assistant", "content": "1,"}
        plain = self.prompt(request(m))
        self.assertEqual(self.prompt(request(m, add_generation_prompt=False)), plain)
        self.assertEqual(self.prompt(request(m, add_generation_prompt=True)), plain)
        self.assertEqual(self.prompt(request(m, add_generation_prompt=False, continue_final_message=False)), plain)

    def test_thinking_cannot_go_on_with_thinking_off(self):
        req = request({"role": "assistant", "content": "", "reasoning_content": "Hmm"}, continue_final_message=True,
                      chat_template_kwargs={"enable_thinking": False})
        with self.assertRaises(ValueError):
            self.prompt(req)

    def test_the_mark_in_a_message_is_refused(self):
        req = request({"role": "assistant", "content": "1, " + server.Service.CONTINUE_MARK},
                      continue_final_message=True)
        with self.assertRaises(ValueError):
            self.prompt(req)


class Qwen4Template(Base):
    TEMPLATE = TERMINAL / "tests" / "data" / "qwen4" / "chat_template.jinja"
    FAMILY = "qwen4"

    def test_the_thinking_goes_on_inside_the_open_thinking_block(self):
        partial = "Counting is easy. Hmm, actually, "
        got = self.prompt(request({"role": "assistant", "content": "", "reasoning_content": partial},
                                  continue_final_message=True))
        self.assertEqual(got, self.new_reply() + partial)

    def test_the_answer_goes_on_after_the_closed_thinking(self):
        got = self.prompt(request({"role": "assistant", "content": "1, 2, 3,", "reasoning_content": "Count up."},
                                  continue_final_message=True))
        self.assertTrue(got.endswith("<think>Count up.</think>1, 2, 3,"), got[-60:])

    def test_without_the_option_nothing_changes(self):
        req = request({"role": "assistant", "content": "1, 2, 3,"})
        messages, _, kw = FE.openai_to_messages(req)
        self.assertEqual(self.prompt(req), self.svc().render_prompt(messages, None, kw))


if __name__ == "__main__":
    unittest.main()
