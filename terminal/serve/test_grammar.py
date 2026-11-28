"""serve/test_grammar.py - pancake --grammar on (TEST_LEDGER.md T-315): the request's grammar key (serve/grammar.py) and the
engine's side of it in StrataEngine (READY ... grammar, the GEN key, a grammar the engine cannot build).  A fake engine
process, no GPU.

    python -m pytest -q serve/test_grammar.py
"""
from __future__ import annotations

import json
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

TERMINAL = Path(__file__).resolve().parents[1]
if str(TERMINAL) not in sys.path:
    sys.path.insert(0, str(TERMINAL))

from serve import grammar  # noqa: E402
from serve import server  # noqa: E402
from serve.server import StrataEngine  # noqa: E402

SCHEMA = {"type": "object", "properties": {"path": {"type": "string"}, "mode": {"enum": ["r", "w"]}}, "required": ["path"]}
OPENAI = [{"type": "function", "function": {"name": "read", "description": "Read a file.", "parameters": SCHEMA}}]


class Spec(unittest.TestCase):
    def test_tools_go_as_function_objects_with_name_and_parameters_only(self):
        spec = grammar.grammar_spec(OPENAI, None, None)
        self.assertEqual(spec, {"kind": "tools", "tool_choice": "auto",
                                "tools": [{"type": "function", "function": {"name": "read", "parameters": SCHEMA}}]})
        # the template's / Responses' flat shape and Anthropic's input_schema read the same
        flat = grammar.grammar_spec([{"name": "read", "description": "d", "parameters": SCHEMA}], "auto", None)
        anth = grammar.grammar_spec([{"name": "read", "description": "d", "input_schema": SCHEMA}], "auto", None)
        self.assertEqual(flat["tools"], spec["tools"])
        self.assertEqual(anth["tools"], spec["tools"])
        # a function without arguments keeps no parameters key (the engine then allows none)
        self.assertEqual(grammar.grammar_spec([{"name": "now"}], None, None)["tools"],
                         [{"type": "function", "function": {"name": "now"}}])

    def test_tool_choice_as_the_engine_reads_it(self):
        named = {"type": "function", "function": {"name": "read"}}
        self.assertEqual(grammar.grammar_spec(OPENAI, named, None)["tool_choice"], named)
        self.assertEqual(grammar.grammar_spec(OPENAI, {"type": "tool", "name": "read"}, None)["tool_choice"],
                         {"type": "tool", "name": "read"})
        self.assertEqual(grammar.grammar_spec(OPENAI, "required", None)["tool_choice"], "required")
        # a name that is none of the tools would leave the engine an empty list: "auto", as forced_call answers it
        self.assertEqual(grammar.grammar_spec(OPENAI, {"type": "function", "function": {"name": "gone"}}, None)["tool_choice"], "auto")
        self.assertEqual(grammar.grammar_spec(OPENAI, {"type": "function", "name": "gone"}, None)["tool_choice"], "auto")
        self.assertIsNone(grammar.grammar_spec(OPENAI, "none", None))

    def test_no_tool_grammar_where_it_would_refuse_a_call_the_server_takes(self):
        self.assertIsNone(grammar.grammar_spec(OPENAI, None, None, xml_calls=False))          # a JSON-form template
        self.assertIsNone(grammar.grammar_spec(OPENAI, None, None, any_name=True))            # deferred / undeclared calls
        history = OPENAI + [{"name": "old_tool", "parameters": {"type": "object", "properties": {}}}]
        self.assertIsNone(grammar.grammar_spec(OPENAI, None, None, parser_tools=history))     # #4663: a name the history called
        self.assertIsNotNone(grammar.grammar_spec(OPENAI, None, None, parser_tools=OPENAI))
        for params in ({"type": "object", "additionalProperties": True}, {"type": "object", "additionalProperties": {"type": "string"}},
                       {"type": "object", "patternProperties": {"^x": {}}}):
            self.assertIsNone(grammar.grammar_spec([{"name": "any", "parameters": params}], None, None), params)
        for params in ({"type": "object"}, {"type": "object", "properties": {}},
                       {"type": "object", "properties": {"a": {"type": "string"}}, "additionalProperties": True}):
            self.assertIsNotNone(grammar.grammar_spec([{"name": "f", "parameters": params}], None, None), params)
        self.assertIsNone(grammar.grammar_spec([{"description": "no name"}], None, None))

    def test_response_formats(self):
        fmt = {"type": "json_schema", "json_schema": {"name": "x", "schema": SCHEMA}}
        self.assertEqual(grammar.grammar_spec(None, None, fmt), {"kind": "json_schema", "schema": SCHEMA})
        self.assertEqual(grammar.grammar_spec(None, None, {"type": "json_object"}), {"kind": "json_object"})
        self.assertIsNone(grammar.grammar_spec(None, None, {"type": "text"}))
        self.assertIsNone(grammar.grammar_spec(None, None, None))
        self.assertIsNone(grammar.grammar_spec([], None, None))
        # tools offered: the tool grammar (a JSON grammar from the first token would refuse every call)
        self.assertEqual(grammar.grammar_spec(OPENAI, None, fmt)["kind"], "tools")
        self.assertIsNone(grammar.grammar_spec(OPENAI, None, fmt, xml_calls=False))

    def test_attach_follows_the_engine(self):
        class On:
            grammar = True

        class Off:
            grammar = False

        req = {"tools": OPENAI, grammar.REQUEST_KEY: {"kind": "json_object"}}   # a client's own value never goes on
        self.assertNotIn(grammar.REQUEST_KEY, grammar.attach(req, Off(), OPENAI, None))
        self.assertNotIn(grammar.REQUEST_KEY, grammar.attach({"tools": OPENAI}, object(), OPENAI, None))
        self.assertEqual(grammar.attach({"tool_choice": "required"}, On(), OPENAI, None)[grammar.REQUEST_KEY]["tool_choice"], "required")
        self.assertNotIn(grammar.REQUEST_KEY, grammar.attach({}, On(), None, None))
        self.assertTrue(grammar.enabled(On()))
        self.assertFalse(grammar.enabled(Off()))


class Key(unittest.TestCase):
    def test_engine_key_is_one_ascii_token(self):
        key = grammar.engine_key({"kind": "json_schema", "schema": {"enum": ["a b", "é", "x\ny"]}})
        self.assertTrue(key.startswith(" grammar="))
        self.assertNotIn(" ", key[1:])
        self.assertNotIn("\n", key)
        self.assertTrue(key.isascii())
        self.assertEqual(json.loads(key[len(" grammar="):])["schema"]["enum"], ["a b", "é", "x\ny"])
        self.assertEqual(grammar.engine_key(None), "")
        self.assertEqual(grammar.engine_key({}), "")

    def test_strip_key(self):
        key = grammar.engine_key({"kind": "json_object"})
        self.assertEqual(grammar.strip_key(f"GEN 8 temperature=0.5{key} seed=3 1,2,3\n"), "GEN 8 temperature=0.5 seed=3 1,2,3\n")
        self.assertEqual(grammar.strip_key(f"GEN 8{key} 1,2,3\n"), "GEN 8 1,2,3\n")
        self.assertIsNone(grammar.strip_key("GEN 8 temperature=0.5 1,2,3\n"))

    def test_sampling_keys_carry_the_grammar_last_and_nothing_else_changes(self):
        base = {"temperature": 0.5, "top_k": 20, "logit_bias": None}
        plain = StrataEngine.sampling_keys(dict(base))
        spec = {"kind": "json_object"}
        self.assertEqual(StrataEngine.sampling_keys({**base, grammar.REQUEST_KEY: spec}), plain + ' grammar={"kind":"json_object"}')
        self.assertNotIn("grammar=", plain)
        self.assertNotIn("grammar=", StrataEngine.sampling_keys({**base, "strata_grammar": spec}))    # (the fork's name: not read)
        # Hy4-Flash and Inkling engines never get it
        self.assertNotIn("grammar=", StrataEngine.sampling_keys({**base, grammar.REQUEST_KEY: spec}, hy4=True))
        self.assertNotIn("grammar=", StrataEngine.sampling_keys({**base, grammar.REQUEST_KEY: spec}, inkling=True))


class Passes(unittest.TestCase):
    OPEN, CLOSE = 900, 901

    def test_engine_thinking_reads_the_last_16_tokens_as_the_engine_does(self):
        think = (self.OPEN, self.CLOSE)
        self.assertTrue(grammar.engine_thinking([1, self.OPEN, 5], *think))
        self.assertFalse(grammar.engine_thinking([1, self.OPEN, 5, self.CLOSE, 6, 6], *think))
        self.assertFalse(grammar.engine_thinking([self.OPEN] + [5] * 16, *think))       # out of its sight
        self.assertTrue(grammar.engine_thinking([self.OPEN] + [5] * 15, *think))
        self.assertFalse(grammar.engine_thinking([1, 2, 3], *think))
        self.assertFalse(grammar.engine_thinking([1, self.OPEN], None, None))            # a tokenizer without the tags

    def test_pass_keeps(self):
        think = (self.OPEN, self.CLOSE)
        tools, js = {"kind": "tools"}, {"kind": "json_schema"}
        self.assertTrue(grammar.pass_keeps(js, [1, self.OPEN, 5], think, reasoning=True, answered=False))
        self.assertTrue(grammar.pass_keeps(js, [1, self.CLOSE, 5], think, reasoning=False, answered=False))
        # a pass deep in the thinking: the engine would take it for the answer
        self.assertFalse(grammar.pass_keeps(js, [self.OPEN] + [5] * 40, think, reasoning=True, answered=False))
        self.assertFalse(grammar.pass_keeps(tools, [self.OPEN] + [5] * 40, think, reasoning=True, answered=False))
        # a JSON answer already begun would start again at its root; a tool grammar waits for the next <tool_call>
        self.assertFalse(grammar.pass_keeps(js, [1, self.CLOSE, 5], think, reasoning=False, answered=True))
        self.assertTrue(grammar.pass_keeps(tools, [1, self.CLOSE, 5], think, reasoning=False, answered=True))

    def test_think_ids(self):
        class Tok:
            def encode(self, text, parse_special=False):
                return {"<think>": [7], "</think>": [8, 9]}[text]

        self.assertEqual(grammar.think_ids(Tok()), (7, None))
        self.assertEqual(grammar.think_ids(object()), (None, None))


FAKE = r'''import sys
args = sys.argv[1:]
ready = args[args.index("--ready") + 1]
log = open(args[args.index("--log") + 1], "a", encoding="utf-8")
if "--batch" in args:
    print("INFO batch_slots=" + args[args.index("--batch") + 1], flush=True)
print(ready, flush=True)
for line in sys.stdin:
    line = line.strip()
    if line.startswith("QUIT"):
        break
    if not line.startswith("GEN "):
        continue
    log.write(line + "\n")
    log.flush()
    if '"kind":"refused"' in line:          # as generate.cpp does with a grammar it cannot build: ERR, no T and no DONE
        print("ERR grammar: grammar: unknown kind 'refused'", flush=True)
        continue
    print("T 5", flush=True)
    print("T 6", flush=True)
    print("DONE 2 5 1 1 stop 0 0 0", flush=True)
'''


class FakeEngine(unittest.TestCase):
    def engine(self, ready="READY 4096 stop hold holdb grammar", extra=()):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        script, log = Path(tmp.name) / "engine.py", Path(tmp.name) / "gen.log"
        script.write_text(FAKE, encoding="utf-8")
        real_popen = server.subprocess.Popen
        with mock.patch.object(server.subprocess, "Popen", lambda cmd, **kw:
                               real_popen([sys.executable, str(script), *cmd[1:]], **kw)):
            eng = StrataEngine("strata", ["--ready", ready, "--log", str(log), *extra])
        self.addCleanup(eng.close)
        return eng, log

    @staticmethod
    def ask(eng, sampling):
        return list(t for t in eng.generate([1, 2, 3], 8, sampling, threading.Event()) if t is not None)

    def test_ready_says_whether_the_engine_holds_grammars(self):
        eng, _ = self.engine()
        self.assertTrue(eng.grammar)
        self.assertTrue(eng.can_hold)
        plain, _ = self.engine("READY 4096 stop hold holdb")      # upstream's line, and --grammar off
        self.assertFalse(plain.grammar)
        lazy = StrataEngine("strata", ["--grammar", "on"], lazy=True)   # not started: nothing said yet
        self.assertFalse(lazy.grammar)

    def test_batch_slots_take_no_grammar(self):
        eng, _ = self.engine(extra=("--batch", "2"))
        self.assertEqual(eng.batch, 2)
        self.assertFalse(eng.grammar)

    def test_the_key_rides_the_gen_line_and_only_when_set(self):
        eng, log = self.engine()
        spec = {"kind": "tools", "tools": OPENAI, "tool_choice": "auto"}
        self.assertEqual(self.ask(eng, {grammar.REQUEST_KEY: spec}), [5, 6])
        self.assertEqual(self.ask(eng, {}), [5, 6])
        first, second = log.read_text(encoding="utf-8").splitlines()
        self.assertEqual(first, "GEN 8" + grammar.engine_key(spec) + " 1,2,3")
        self.assertEqual(second, "GEN 8 1,2,3")

    def test_a_grammar_the_engine_cannot_build_is_sent_again_without_it(self):
        eng, log = self.engine()
        with mock.patch("builtins.print") as said:
            self.assertEqual(self.ask(eng, {"temperature": 0.5, grammar.REQUEST_KEY: {"kind": "refused"}}), [5, 6])
        self.assertTrue(any("refused this request's grammar" in str(c) for c in said.call_args_list))
        self.assertEqual(self.ask(eng, {}), [5, 6])                  # the next request is in step
        lines = log.read_text(encoding="utf-8").splitlines()
        self.assertEqual(lines, ['GEN 8 temperature=0.5 grammar={"kind":"refused"} 1,2,3', "GEN 8 temperature=0.5 1,2,3",
                                 "GEN 8 1,2,3"])

    def test_a_request_without_a_key_takes_no_grammar_step(self):
        eng, _ = self.engine()
        gen = eng.generate([1, 2, 3], 8, {"temperature": 0.5}, threading.Event())
        with mock.patch.object(grammar, "strip_key", side_effect=AssertionError("called for a request without a grammar")):
            self.assertEqual([t for t in gen if t is not None], [5, 6])


if __name__ == "__main__":
    unittest.main()
