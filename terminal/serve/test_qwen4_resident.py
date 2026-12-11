"""Qwen4 on strata-q4-lite: a client that sends its history back without the reasoning (DevMind, most OpenAI clients) still continues what the engine holds
(qwen4_dialect.splice_resident, Service._q4s_resume_ids).  The engine reuses its KV / GDN state only for a prompt that extends its resident tokens exactly
(engine/src/q4lite/q4_serve.hpp), so without this every turn of an agent conversation was read again from token 0.  No engine, no tokenizer: a toy vocabulary.

    python -m unittest serve.test_qwen4_resident
"""
from __future__ import annotations

import io
import sys
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace

TERMINAL = Path(__file__).resolve().parents[1]
if str(TERMINAL) not in sys.path:
    sys.path.insert(0, str(TERMINAL))

from serve import qwen4_dialect as D  # noqa: E402
from serve import server  # noqa: E402


_REUSE = None


def setUpModule():          # the reuse check is opt-in (server.qwen4_reuse_on): on for these tests, as it was before the switch
    global _REUSE
    from unittest import mock as _mock
    _REUSE = _mock.patch.dict("os.environ", {"STRATA_QWEN4_REUSE": "1"})
    _REUSE.start()


def tearDownModule():
    _REUSE.stop()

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


def why(prompt, resident, user=None):
    return D.splice_resident_why(prompt, resident, im_start=S, im_end=E, think_end=TE, assistant=[A], decode=decode, user=user)[1]


def splice_u(prompt, resident):
    return D.splice_resident(prompt, resident, im_start=S, im_end=E, think_end=TE, assistant=[A], decode=decode, user=[USR])




HEAD = [S, SYS] + w("effort xhigh") + [E, NL, S, USR] + w("read it") + [E, NL, S, A, T]       # the first request's prompt ends in <think>
REPLY = w("I should", " call read.") + [TE] + w("<tool_call>read</tool_call>") + [E]         # what the engine made (reasoning, then the call)
SENT = [TE] + w("<tool_call>read</tool_call>") + [E]                                           # the same turn as the template renders it without reasoning
RESULT = [NL, S, TOOL] + w("file text") + [E, NL, S, A, T]


class Splice(unittest.TestCase):
    def test_equal_input_turn_with_an_alternate_tokenization(self):
        for role in (USR, TOOL, SYS):
            resident = [S, role] + w("a", "b") + [E, NL, S, A, T] + REPLY
            prompt = [S, role] + w("ab") + [E, NL, S, A, T] + SENT + RESULT
            self.assertEqual(splice(prompt, resident), resident + RESULT)
            prompt[2] = w("a b")[0]
            self.assertIs(splice(prompt, resident), prompt)

    def test_edit_to_whitespace_inside_answer_is_not_a_cache_hit(self):
        resident = HEAD + w("think") + [TE] + w("a b") + [E]
        prompt = HEAD + [TE] + w("ab") + [E] + RESULT
        self.assertIs(splice(prompt, resident), prompt)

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
        self.assertEqual(why(prompt, []), "nothing held")

    def test_an_answer_that_quotes_the_closing_tag_is_compared_from_the_first_one(self):
        resident = HEAD + w("think") + [TE] + w("Write the ") + [TE] + w(" tag.") + [E]          # the answer itself has a literal </think>
        same = HEAD + [TE] + w("Write the ") + [TE] + w(" tag.") + [E] + RESULT
        self.assertEqual(splice(same, resident), resident + RESULT)
        edited = HEAD + [TE] + w("Write a ") + [TE] + w(" tag.") + [E] + RESULT                 # the client changed the text BEFORE the literal tag
        self.assertIs(splice(edited, resident), edited)
        self.assertIn("sent back changed", why(edited, resident))

    def test_a_reply_the_client_prefills_is_read_again(self):
        resident = HEAD + REPLY
        prompt = HEAD + [TE] + w("<tool_call>")                       # the last assistant turn is the client's prefill: no <|im_end|> after the parting
        self.assertIs(splice(prompt, resident), prompt)
        self.assertIn("prefills", why(prompt, resident))

    def test_a_client_copy_without_the_closing_tag_is_read_again(self):
        resident = HEAD + REPLY
        prompt = HEAD + w("<tool_call>read</tool_call>") + [E] + RESULT
        self.assertIs(splice(prompt, resident), prompt)
        self.assertIn("without </think> (client)", why(prompt, resident))

    def test_the_reason_names_the_turn_they_part_in(self):
        resident = HEAD + REPLY + RESULT
        prompt = HEAD + SENT + [NL, S, TOOL] + w("other text") + [E, NL, S, A, T]
        self.assertIn("in a tool turn", why(prompt, resident))
        self.assertEqual(why(HEAD + SENT + RESULT, HEAD + REPLY), "1 reply turn(s) put back")
        self.assertEqual(why(HEAD + REPLY + RESULT, HEAD + REPLY), "extends what is held")



class MovedUserTurn(unittest.TestCase):
    """DevMind sends its scratchpad as a user message right before the LAST message of every request, so it moves on every turn (job-22: zero reuse).  A held user turn
    the client sent again, word for word, once further on, stays where the engine holds it; the client's turns are all there, once each."""
    BASE = [S, SYS] + w("effort xhigh") + [E, NL, S, USR] + w("the task") + [E, NL]
    PAD = [S, USR] + w("--- CURRENT SCRATCHPAD ---\nnotes\n---") + [E, NL]
    GEN = [S, A, T]

    def tool(self, text):
        return [S, TOOL] + w(text) + [E, NL]

    def made(self, call):
        return w("reasoning about " + call) + [TE] + w(f"<tool_call>{call}</tool_call>") + [E]

    def sent(self, call):
        return [S, A, T, TE] + w(f"<tool_call>{call}</tool_call>") + [E, NL]

    def test_the_scratchpad_the_client_moves_on_every_request_stays_where_it_was(self):
        r1 = self.tool("result one")
        resident = self.BASE + self.PAD + r1 + self.GEN + self.made("a")             # request 1: the scratchpad before its last message, and the reply
        r2 = self.tool("result two")
        prompt = self.BASE + r1 + self.sent("a") + self.PAD + r2 + self.GEN          # request 2: the client moved it before ITS last message
        out = splice_u(prompt, resident)
        self.assertEqual(out, resident + [NL] + r2 + self.GEN)
        self.assertEqual(sorted(out), sorted(prompt + w("reasoning about a")))   # every turn of the client's once (the reply's reasoning added), nothing else
        self.assertIn("1 user turn(s) the client moved kept where they were", why(prompt, resident, [USR]))
        resident2 = out + self.made("b")                                            # request 3: moved again, both replies sent back without reasoning
        r3 = self.tool("result three")
        prompt3 = self.BASE + r1 + self.sent("a") + r2 + self.sent("b") + self.PAD + r3 + self.GEN
        self.assertEqual(splice_u(prompt3, resident2), resident2 + [NL] + r3 + self.GEN)

    def test_a_changed_scratchpad_is_read_again(self):
        resident = self.BASE + self.PAD + self.tool("result one") + self.GEN + self.made("a")
        pad2 = [S, USR] + w("--- CURRENT SCRATCHPAD ---\nnew notes\n---") + [E, NL]
        prompt = self.BASE + self.tool("result one") + self.sent("a") + pad2 + self.tool("result two") + self.GEN
        self.assertIs(splice_u(prompt, resident), prompt)
        self.assertIn("in a tool turn where the engine holds a user turn", why(prompt, resident, [USR]))

    def test_a_turn_the_client_dropped_is_never_put_back(self):
        note = [S, USR] + w("one-shot harness note") + [E, NL]
        resident = self.BASE + note + self.tool("result one") + self.GEN + self.made("a")
        prompt = self.BASE + self.tool("result one") + self.sent("a") + self.tool("result two") + self.GEN
        self.assertIs(splice_u(prompt, resident), prompt)

    def test_two_copies_further_on_are_read_again(self):
        resident = self.BASE + self.PAD + self.tool("result one") + self.GEN + self.made("a")
        prompt = self.BASE + self.tool("result one") + self.sent("a") + self.PAD + self.tool("result two") + self.PAD + self.GEN
        self.assertIs(splice_u(prompt, resident), prompt)

    def test_other_roles_and_no_user_mark_are_left_alone(self):
        resident = self.BASE + self.PAD + self.tool("result one") + self.GEN + self.made("a")
        prompt = self.BASE + self.tool("result one") + self.sent("a") + self.PAD + self.tool("result two") + self.GEN
        self.assertIs(splice(prompt, resident), prompt)                            # user=None: as before
        moved_tool = self.BASE + self.tool("x") + self.tool("result one") + self.GEN + self.made("a")
        prompt = self.BASE + self.tool("result one") + self.sent("a") + self.tool("x") + self.GEN
        self.assertIs(splice_u(prompt, moved_tool), prompt)                       # only a user turn moves


class SameCalls(unittest.TestCase):
    """A reply turn whose text the client sends back changed while its tool calls are the same (qwen4_dialect.calls_differ, read_calls): today's log had 8 refusals
    "in a reply the client sent back changed", 7 of them a zero-argument call the model closed twice (`</function></function>`) or a Python `False` that DevMind's
    JSON arguments send back as `false`.  The client's copy here is made the way the client gets it: serve's own parser reads the engine's answer into tool calls
    (the request's tools, recovery on, as Service._run), their arguments go through JSON, and the REAL Qwen4 template renders them."""
    TOOLS = [{"name": "run_build", "description": "build", "parameters": {"type": "object", "properties": {}}},
             {"name": "list_files", "description": "list", "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "recursive": {"type": ["boolean", "null"]}}}},
             {"name": "read_file", "description": "read", "parameters": {"type": "object", "properties": {"filename": {"type": "string"},
                                                                                               "end_line": {"type": ["integer", "null"]}, "label": {"type": "string"}}}},
             {"name": "grep_file", "description": "grep", "parameters": {"type": "object", "properties": {"filename": {"type": "string"}, "pattern": {"type": "string"},
                                                                                               "end_line": {"type": ["integer", "null"]}}}},
             {"name": "run_shell", "description": "shell", "parameters": {"type": "object", "properties": {"command": {"type": "string"}}}}]
    DOUBLE = "<tool_call>\n<function=run_build>\n</function>\n</function>\n</tool_call>"           # 5 of the 8: a zero-argument call closed twice
    LIST = "<tool_call>\n<function=list_files>\n<parameter=path>\nC:/src\n</parameter>\n<parameter=recursive>\nFalse\n</parameter>\n</function>\n</tool_call>"

    @classmethod
    def setUpClass(cls):
        from serve import frontend as FE
        cls.FE = FE
        cls.ct = FE.ChatTemplate(TERMINAL / "tests" / "data" / "qwen4" / "chat_template.jinja")

    def reader(self, text):
        return D.read_calls(text, self.FE.OutputParser, self.TOOLS, True)

    def client_copy(self, held):
        """The answer as the client sends it back: serve's tool calls from `held`, their arguments through JSON, rendered by the real template (its `</think>` to `<|im_end|>`)."""
        import json
        parser = self.FE.OutputParser(thinking=False, tools=self.TOOLS, recover=True, declared_only=True)
        events = parser.feed(held) + parser.finish("stop")
        calls = [{"id": f"c{n}", "type": "function", "function": {"name": e.call.name, "arguments": json.loads(json.dumps(e.call.arguments))}}
                 for n, e in enumerate(x for x in events if x.kind == "tool_call")]
        prose = "".join(e.text for e in events if e.kind == "content")
        self.FE.use_family("qwen4")
        self.addCleanup(self.FE.use_family, None)
        text = self.ct.render([{"role": "user", "content": "go"}, {"role": "assistant", "content": prose, "tool_calls": calls}], tools=None, add_generation_prompt=False)
        turn = text[text.index("<|im_start|>assistant\n"):]
        return turn[turn.index("</think>") + len("</think>"):turn.index("<|im_end|>")]

    def turns(self, made, sent):
        resident = HEAD + w("think") + [TE] + w(made) + [E]
        return HEAD + [TE] + w(sent) + [E] + RESULT, resident

    def splice(self, prompt, resident, calls=True):
        return D.splice_resident_why(prompt, resident, im_start=S, im_end=E, think_end=TE, assistant=[A], decode=decode, calls=self.reader if calls else None)

    def assert_put_back(self, made, sent, by_calls=1):
        prompt, resident = self.turns(made, sent)
        out, reason = self.splice(prompt, resident)
        self.assertEqual(out, resident + RESULT, reason)
        self.assertEqual(reason, f"1 reply turn(s) put back ({by_calls} matched by their tool calls)" if by_calls else "1 reply turn(s) put back")

    def assert_read_again(self, made, sent, words):
        prompt, resident = self.turns(made, sent)
        out, reason = self.splice(prompt, resident)
        self.assertIs(out, prompt)
        self.assertIn("sent back changed", reason)
        self.assertIn(words, reason)

    def test_a_zero_argument_call_closed_twice_is_the_same_reply(self):
        sent = self.client_copy(self.DOUBLE)
        self.assertEqual(sent, "<tool_call>\n<function=run_build>\n</function>\n</tool_call>")        # what the log shows the client sent
        self.assert_put_back(self.DOUBLE, sent)
        prompt, resident = self.turns(self.DOUBLE, sent)
        out, reason = self.splice(prompt, resident, calls=False)                                       # by the text alone (no tools): read again, as before
        self.assertIs(out, prompt)
        self.assertNotIn("run_build", reason)

    def test_a_python_false_sent_back_as_json_false_is_the_same_reply(self):
        sent = self.client_copy(self.LIST)
        self.assertIn("<parameter=recursive>\nfalse\n</parameter>", sent)
        self.assert_put_back(self.LIST, sent)
        self.assert_put_back(self.LIST.replace("False", "True"), sent.replace("false", "true"))
        self.assert_read_again(self.LIST, sent.replace("false", "true"), "the arguments of list_files differ")

    def test_numbers_compare_by_value_and_never_equal_a_string_or_a_boolean(self):
        # The template writes a JSON number 120 and a JSON string "120" both as `120`, and the parser reads both by the tool's declared type, so 120 against
        # "120" never shows up as a text difference.  What can: the model's own spelling of a declared integer (120.0, +120), which the client gets as a number.
        made = "<tool_call>\n<function=read_file>\n<parameter=filename>\nq.hpp\n</parameter>\n<parameter=end_line>\n120.0\n</parameter>\n</function>\n</tool_call>"
        sent = made.replace("120.0", "120")
        self.assert_put_back(made, sent)
        self.assert_put_back(made.replace("120.0", "+120"), sent)
        self.assert_read_again(made, made.replace("120.0", "121"), "the arguments of read_file differ")
        label = "<tool_call>\n<function=read_file>\n<parameter=filename>\nq.hpp\n</parameter>\n<parameter=label>\n120.0\n</parameter>\n</function>\n</tool_call>"
        self.assert_read_again(label, label.replace("120.0", "120"), "the arguments of read_file differ")     # a declared string: exactly
        self.assertFalse(D._same_value(120, "120"))
        self.assertFalse(D._same_value(True, 1))
        self.assertFalse(D._same_value(0, False))
        self.assertTrue(D._same_value({"a": [1, 2.0, None]}, {"a": [1.0, 2, None]}))

    def test_a_changed_argument_value_is_read_again(self):
        sent = self.client_copy(self.LIST)
        self.assert_read_again(self.LIST, sent.replace("C:/src", "C:/other"), "the arguments of list_files differ")
        self.assert_read_again(self.LIST, sent.replace("C:/src", "C:/src "), "the arguments of list_files differ")     # strings exactly
        dropped = "<tool_call>\n<function=list_files>\n<parameter=path>\nC:/src\n</parameter>\n</function>\n</tool_call>"
        self.assert_read_again(self.LIST, dropped, "the arguments of list_files differ")

    def test_a_different_function_is_read_again(self):
        self.assert_read_again(self.DOUBLE, "<tool_call>\n<function=run_shell>\n</function>\n</tool_call>", "the calls differ (run_build held, run_shell client)")

    def test_a_garbled_held_call_is_read_again(self):
        made = "<tool_call>\n<function=grep_file>\n</</br></parameter>\n<parameter=filename>\nq.cs\n</parameter>\n<parameter=pattern>\nfoo\n</parameter>\n</function>\n</tool_call>"
        sent = self.client_copy(made)                                    # serve read the call out of it: the client got the repair, not what the engine holds
        self.assertNotIn("</br>", sent)
        self.assert_read_again(made, sent, "a held call is garbled")
        self.assert_read_again(made, sent.replace("<parameter=pattern>", "<parameter=end_line>\n560\n</parameter>\n<parameter=pattern>"), "a held call is garbled")

    def test_two_calls_in_one_turn(self):
        made = self.LIST + self.DOUBLE
        sent = self.client_copy(made)
        self.assertEqual(sent.count("<tool_call>"), 2)
        self.assert_put_back(made, sent)
        self.assert_read_again(made, sent.replace("C:/src", "C:/x"), "the arguments of list_files differ")     # one of the two changed
        self.assert_read_again(made, self.client_copy(self.LIST), "the calls differ")                         # one of the two left out
        self.assert_read_again(made, self.client_copy(self.DOUBLE + self.LIST), "the calls differ")            # another order

    def test_a_second_call_written_with_a_parameter_opener_is_the_call_serve_read(self):
        # the 17:11:18 line: held 'n=run_build></function><parameter=run_shell><par', client 'n=run_build></function></tool_call><tool_call><f'
        made = "<tool_call>\n<function=run_build>\n</function>\n<parameter=run_shell>\n<parameter=command>\ndotnet test\n</parameter>\n</function>\n</tool_call>"
        sent = self.client_copy(made)
        self.assertEqual(sent, "<tool_call>\n<function=run_build>\n</function>\n</tool_call><tool_call>\n<function=run_shell>\n<parameter=command>\ndotnet test\n</parameter>\n</function>\n</tool_call>")
        self.assert_put_back(made, sent)

    def test_the_prose_around_the_calls_still_counts(self):
        made = "Building now.\n\n" + self.DOUBLE
        sent = self.client_copy(made)
        self.assert_put_back(made, sent)
        self.assert_read_again(made, sent.replace("Building now.", "Building later."), "the text around its calls differs")
        self.assert_read_again("Just text.", "Just text!", "no tool call to compare")

    def test_a_turn_equal_as_text_is_not_counted_as_matched_by_calls(self):
        sent = "<tool_call>\n<function=run_build>\n</function>\n</tool_call>"
        self.assert_put_back(sent, sent, by_calls=0)

    def test_the_service_reads_the_calls_with_the_requests_tools(self):
        sent = self.client_copy(self.DOUBLE)
        prompt, resident = self.turns(self.DOUBLE, sent)
        svc = object.__new__(server.Service)
        svc.family, svc.tok, svc.engine = "qwen4", FakeTok(), Engine(resident)
        self.assertEqual(svc._q4s_resume_ids(prompt, {}, tools=self.TOOLS), resident + RESULT)
        self.assertIn("(1 matched by their tool calls)", svc.engine.q4s_why[1])
        svc.engine = Engine(resident)
        self.assertIs(svc._q4s_resume_ids(prompt, {}), prompt)                                         # no tools: by the text, as before
        self.assertIs(svc._q4s_resume_ids(prompt, {}, tools=[{"name": "other", "parameters": {}}]), prompt)   # run_build not declared: no call, text


class FakeTok:

    def encode(self, text, parse_special=True):
        return {"<|im_start|>": [S], "<|im_end|>": [E], "</think>": [TE], "assistant\n": [A], "user\n": [USR]}[text]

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
        self.assertIn("too little room", eng.q4s_why[1])

    def test_the_room_check_lets_a_prompt_that_fits_through(self):
        prompt, out = HEAD + SENT + RESULT, HEAD + REPLY + RESULT
        fits = [ctx for ctx in range(len(out), len(out) + 400) if len(out) <= ctx - server.CTX_SLACK - server.fit_floor(ctx)]
        ctx = fits[0]                                                # the smallest context the spliced prompt fits: spliced there, read again one below
        eng = Engine(HEAD + REPLY)
        eng.max_context = ctx
        self.assertEqual(self.svc(engine=eng)._q4s_resume_ids(prompt, {}), out)
        eng = Engine(HEAD + REPLY)
        eng.max_context = ctx - 1
        self.assertIs(self.svc(engine=eng)._q4s_resume_ids(prompt, {}), prompt)

    def test_a_tokenizer_without_single_token_marks_leaves_the_prompt(self):
        class TwoTok(FakeTok):
            def encode(self, text, parse_special=True):
                return [S, S] if text == "<|im_start|>" else super().encode(text)
        svc = self.svc(engine=Engine(HEAD + REPLY))
        svc.tok = TwoTok()
        prompt = HEAD + SENT + RESULT
        self.assertIs(svc._q4s_resume_ids(prompt, {}), prompt)
        self.assertEqual(svc._q4s_marks, ())                          # worked out once, kept
        self.assertIn("single-token", svc.engine.q4s_why[1])


class Record(unittest.TestCase):
    """StrataEngine.generate records what strata-q4-lite holds after a request (q4s_resident): the prompt and every token it made, also those made after a STOP;
    nothing when the request ends in ERR, non-finite logits or the engine's end, and nothing for a picture or prefill-only request."""

    def engine(self, *lines, q4s=True):
        eng = object.__new__(server.StrataEngine)
        eng.lines = __import__("queue").Queue()
        for line in lines:
            eng.lines.put(line)
        eng.proc = SimpleNamespace(stdin=io.StringIO())
        eng.alive = lambda: True
        eng.silence_s, eng.can_stop, eng.last = 0, True, None
        eng.q4s_engine = q4s
        eng.q4s_resident = ("before", [9])
        eng.exit_code = lambda proc=None: None
        eng._crash_tail = lambda: ""
        return eng

    def run_all(self, eng, ids=(1, 2, 3), **kw):
        return list(eng.generate(list(ids), 10, {}, threading.Event(), **kw))

    def test_the_prompt_and_the_tokens_made(self):
        eng = self.engine("T 5", "T 6", "DONE 2 3 1.0 2.0 stop 0 0 0 0 0")
        self.assertEqual(self.run_all(eng), [5, 6])
        self.assertEqual(eng.q4s_resident, (eng.proc, [1, 2, 3, 5, 6]))

    def test_other_engines_record_nothing(self):
        eng = self.engine("T 5", "DONE 1 3 1.0 2.0 stop 0 0 0 0 0", q4s=False)
        self.run_all(eng)
        self.assertIsNone(eng.q4s_resident)

    def test_an_err_leaves_nothing_known(self):
        eng = self.engine("T 5", "ERR forward: boom")
        with self.assertRaises(ValueError):
            self.run_all(eng)
        self.assertIsNone(eng.q4s_resident)

    def test_non_finite_logits_leave_nothing_known(self):
        eng = self.engine("T 5", "DONE 1 3 1.0 2.0 nonfinite 0 0 0 0 0")
        with self.assertRaises(server.EngineNonFinite):
            self.run_all(eng)
        self.assertIsNone(eng.q4s_resident)

    def test_the_engines_end_leaves_nothing_known(self):
        eng = self.engine("T 5", None)
        with self.assertRaises(server.EngineDied):
            self.run_all(eng)
        self.assertIsNone(eng.q4s_resident)

    def test_the_tokens_made_after_a_stop_are_held_too(self):
        eng = self.engine("T 5", "T 6", "T 7", "DONE 3 3 1.0 2.0 cancel 0 0 0 0 0")
        gen = eng.generate([1, 2, 3], 10, {}, threading.Event())
        self.assertEqual(next(gen), 5)
        gen.close()                                                   # the consumer stops: STOP, then the engine's 6 and 7 are read to its DONE
        self.assertIn("STOP", eng.proc.stdin.getvalue())
        self.assertEqual(eng.q4s_resident, (eng.proc, [1, 2, 3, 5, 6, 7]))

    def test_the_engines_end_after_a_stop_leaves_nothing_known(self):
        eng = self.engine("T 5", "T 6", None)
        gen = eng.generate([1, 2, 3], 10, {}, threading.Event())
        next(gen)
        gen.close()
        self.assertIsNone(eng.q4s_resident)

    def test_a_picture_or_prefill_only_request_records_nothing(self):
        eng = self.engine("T 5", "DONE 1 3 1.0 2.0 stop 0 0 0 0 0")
        self.run_all(eng, embeddings="pics.bin")
        self.assertIsNone(eng.q4s_resident)
        eng = self.engine("DONE 0 3 1.0 0.0 length 0 0 0 0 0")
        list(eng.generate([1, 2, 3], 0, {}, threading.Event(), prefill_only=True))
        self.assertIsNone(eng.q4s_resident)

    def test_the_log_line_says_what_was_resumed_and_why(self):
        eng = self.engine("RESUME 2", "T 5", "DONE 1 3 1.0 2.0 stop 0 0 2 0 0")
        eng.log = io.StringIO()
        eng.q4s_why = (3, "1 reply turn(s) put back")
        self.run_all(eng)
        line = eng.log.getvalue()
        self.assertIn("qwen4 reuse: 2 of 3 prompt tokens resumed, 1 read, 1 made; 1 reply turn(s) put back", line)
        self.assertIsNone(eng.q4s_why)                                # used once
        eng.lines.put("T 5")
        eng.lines.put("DONE 1 3 1.0 2.0 stop 0 0 0 0 0")
        eng.q4s_why = (900, "another request's reason")              # decided for another prompt (a request still being prepared): not this one's
        self.run_all(eng)
        self.assertIn("no reason recorded for this prompt", eng.log.getvalue().splitlines()[-1])
        eng = self.engine("T 5", "DONE 1 3 1.0 2.0 stop 0 0 0 0 0", q4s=False)
        eng.log = io.StringIO()
        self.run_all(eng)
        self.assertEqual(eng.log.getvalue(), "")                       # other engines: no line



if __name__ == "__main__":
    unittest.main()
