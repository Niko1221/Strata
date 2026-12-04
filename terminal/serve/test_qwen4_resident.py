"""Qwen4 on strata-q4-lite: a client that sends its history back without the reasoning (DevMind, most OpenAI clients) still continues what the engine holds
(qwen4_dialect.splice_resident, Service._q4s_resume_ids).  The engine reuses its KV / GDN state only for a prompt that extends its resident tokens exactly
(engine/src/q4lite/q4_serve.hpp), so without this every turn of an agent conversation was read again from token 0.  No engine, no tokenizer: a toy vocabulary.

    python -m unittest serve.test_qwen4_resident
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

TERMINAL = Path(__file__).resolve().parents[1]
if str(TERMINAL) not in sys.path:
    sys.path.insert(0, str(TERMINAL))

from serve import qwen4_dialect as D  # noqa: E402
from serve import server  # noqa: E402

S, E, T, TE, A, NL, SYS, USR, TOOL = 1, 2, 3, 4, 5, 6, 7, 8, 9      # <|im_start|> <|im_end|> <think> </think> "assistant\n" "\n" "system\n" "user\n" "tool\n"
WORDS = {S: "<|im_start|>", E: "<|im_end|>", T: "<think>", TE: "</think>", A: "assistant\n", NL: "\n", SYS: "system\n", USR: "user\n", TOOL: "tool\n"}
W = {}                                                               # word -> id (10 and up)


def w(*words):
    out = []
    for x in words:
        if x not in W:
            W[x] = 10 + len(W)
            WORDS[W[x]] = x
        out.append(W[x])
    return out


def decode(ids):
    return "".join(WORDS[i] for i in ids)


def splice(prompt, resident):
    return D.splice_resident(prompt, resident, im_start=S, im_end=E, think_end=TE, assistant=[A], decode=decode)


HEAD = [S, SYS] + w("effort xhigh") + [E, NL, S, USR] + w("read it") + [E, NL, S, A, T]       # the first request's prompt ends in <think>
REPLY = w("I should", " call read.") + [TE] + w("<tool_call>read</tool_call>") + [E]         # what the engine made (reasoning, then the call)
SENT = [TE] + w("<tool_call>read</tool_call>") + [E]                                           # the same turn as the template renders it without reasoning
RESULT = [NL, S, TOOL] + w("file text") + [E, NL, S, A, T]


class Splice(unittest.TestCase):
    def test_a_turn_sent_back_without_its_reasoning_takes_the_engines_tokens(self):
        resident = HEAD + REPLY
        prompt = HEAD + SENT + RESULT
        out = splice(prompt, resident)
        self.assertEqual(out, resident + RESULT)
        self.assertEqual(out[:len(resident)], resident)

    def test_a_prompt_that_already_extends_the_resident_tokens_is_unchanged(self):
        resident = HEAD + REPLY
        prompt = resident + RESULT
        self.assertIs(splice(prompt, resident), prompt)

    def test_every_earlier_turn_is_put_back_on_later_requests(self):
        reply2 = w("Now", " answer.") + [TE] + w("It is calc.py") + [E]
        resident = HEAD + REPLY + RESULT + reply2                    # the second request was spliced: it held the first reply's reasoning too
        prompt = HEAD + SENT + RESULT + [TE] + w("It is calc.py") + [E, NL, S, USR] + w("thanks") + [E, NL, S, A, T]
        out = splice(prompt, resident)
        self.assertEqual(out, resident + [NL, S, USR] + w("thanks") + [E, NL, S, A, T])

    def test_whitespace_around_the_answer_does_not_matter(self):
        resident = HEAD + w("think") + [TE] + w("\n\nThe answer", "\n") + [E]
        prompt = HEAD + [TE] + w("The answer") + [E] + RESULT
        self.assertEqual(splice(prompt, resident), resident + RESULT)

    def test_a_call_whose_arguments_come_back_in_another_order_is_the_same_reply(self):
        made = "<tool_call>\n<function=read_file>\n<parameter=end_line>\n120\n</parameter>\n<parameter=filename>\nq.hpp\n</parameter>\n</function>\n</tool_call>"
        sent = "<tool_call>\n<function=read_file>\n<parameter=filename>\nq.hpp\n</parameter>\n<parameter=end_line>\n120\n</parameter>\n</function>\n</tool_call>"
        resident = HEAD + w("think") + [TE] + w(made) + [E]
        prompt = HEAD + [TE] + w(sent) + [E] + RESULT
        self.assertEqual(splice(prompt, resident), resident + RESULT)
        other = sent.replace("120", "121")
        prompt = HEAD + [TE] + w(other) + [E] + RESULT
        self.assertIs(splice(prompt, resident), prompt)

    def test_an_edited_reply_is_read_again(self):
        resident = HEAD + REPLY
        prompt = HEAD + [TE] + w("<tool_call>run</tool_call>") + [E] + RESULT
        self.assertIs(splice(prompt, resident), prompt)

    def test_another_system_prompt_is_read_again(self):
        resident = HEAD + REPLY
        prompt = [S, SYS] + w("effort low") + HEAD[3:] + SENT + RESULT
        self.assertIs(splice(prompt, resident), prompt)

    def test_a_parting_outside_an_assistant_turn_is_read_again(self):
        resident = HEAD + REPLY + RESULT
        prompt = HEAD + SENT + [NL, S, TOOL] + w("other text") + [E, NL, S, A, T]
        self.assertIs(splice(prompt, resident), prompt)

    def test_a_reply_the_engine_ended_without_im_end_is_a_prefix(self):
        resident = HEAD + w("I should", " call read.") + [TE] + w("<tool_call>read</tool_call>")      # stopped before <|im_end|>
        prompt = HEAD + SENT + RESULT
        self.assertEqual(splice(prompt, resident), resident + [E] + RESULT)

    def test_a_reply_still_thinking_is_read_again(self):
        resident = HEAD + w("I should")
        prompt = HEAD + SENT + RESULT
        self.assertIs(splice(prompt, resident), prompt)

    def test_nothing_held(self):
        prompt = HEAD + SENT
        self.assertIs(splice(prompt, []), prompt)
        self.assertIs(splice(prompt, None), prompt)


class FakeTok:
    def encode(self, text, parse_special=True):
        return {"<|im_start|>": [S], "<|im_end|>": [E], "</think>": [TE], "assistant\n": [A]}[text]

    def decode(self, ids):
        return decode(ids)


class Engine:
    q4s_engine = True
    max_context = 262144

    def __init__(self, resident):
        self.proc = object()
        self.q4s_resident = (self.proc, resident)


class Service(unittest.TestCase):
    def svc(self, family="qwen4", engine=None):
        svc = object.__new__(server.Service)
        svc.family, svc.tok, svc.engine = family, FakeTok(), engine
        return svc

    def test_qwen4_on_strata_q4_lite_continues_the_engines_tokens(self):
        resident = HEAD + REPLY
        self.assertEqual(self.svc(engine=Engine(resident))._q4s_resume_ids(HEAD + SENT + RESULT, {}), resident + RESULT)

    def test_other_families_and_engines_are_unchanged(self):
        prompt = HEAD + SENT + RESULT
        self.assertIs(self.svc(family=None, engine=Engine(HEAD + REPLY))._q4s_resume_ids(prompt, {}), prompt)
        eng = Engine(HEAD + REPLY)
        eng.q4s_engine = False
        self.assertIs(self.svc(engine=eng)._q4s_resume_ids(prompt, {}), prompt)

    def test_a_restarted_engine_or_preserve_thinking_false_is_unchanged(self):
        prompt = HEAD + SENT + RESULT
        eng = Engine(HEAD + REPLY)
        eng.proc = object()                                          # another process than the one that holds the tokens
        self.assertIs(self.svc(engine=eng)._q4s_resume_ids(prompt, {}), prompt)
        self.assertIs(self.svc(engine=Engine(HEAD + REPLY))._q4s_resume_ids(prompt, {"preserve_thinking": False}), prompt)

    def test_no_room_left_reads_the_prompt_again(self):
        eng = Engine(HEAD + REPLY)
        eng.max_context = len(HEAD + REPLY + RESULT) + server.CTX_SLACK
        prompt = HEAD + SENT + RESULT
        self.assertIs(self.svc(engine=eng)._q4s_resume_ids(prompt, {}), prompt)


if __name__ == "__main__":
    unittest.main()
