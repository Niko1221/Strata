"""NemoChonk's tools and response schema in the prompt, against mistral_common 1.13.1's Tekken v15 (tests/data/nemochonk/mistral_common_render2.json, made by
`MistralTokenizer.from_file(tekken.json).encode_chat_completion(ChatCompletionRequest(messages, tools, reasoning_effort, response_format))`).

What mistral_common writes, and what serve must write to match (serve hands the template the BARE function dicts of the OpenAI tools, frontend.openai_to_messages, so it used to write
`[AVAILABLE_TOOLS][{"name": ...}]` where the model was trained on `[{"type": "function", "function": {"name", "description", "parameters"}}]`):
  * tools: wrapped, keys in the order name / description / parameters, `description` "" when missing, `strict` dropped;
  * a response schema: `[MODEL_SETTINGS]{"json_schema": <the client's schema as written>, "reasoning_effort": "high"}[/MODEL_SETTINGS]` (top-level keys sorted, nested order kept, json.dumps
    separators, no ASCII escaping); `json_object` is {"anyOf": [{"type": "object"}, {"type": "array"}]}; name / description / strict are not part of it.
No tokenizer file is needed for the text; the ids are compared when the pack's tokenizer.json is here (test_nemochonk_tokenizer.py finds it)."""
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
from serve.frontend import ChatTemplate, mark_json_literals
from serve.structured import format_schema, prepare_format

DATA = TERMINAL / "tests" / "data" / "nemochonk"
GOLDEN = json.loads((DATA / "mistral_common_render2.json").read_text(encoding="utf-8"))
TEMPLATE = DATA / "chat_template.jinja"


def bare(tools):
    """What serve's OpenAI front end gives the template: the function dicts unwrapped."""
    return [t.get("function", t) if t.get("type") == "function" else t for t in tools] if tools else None


class GoldenTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        frontend.use_family("nemochonk")
        cls.t = ChatTemplate(TEMPLATE)

    @classmethod
    def tearDownClass(cls):
        frontend.use_family(None)

    def render(self, case):
        rf = case["response_format"]
        kw = {"reasoning_effort": case["effort"]}
        if rf:
            kw["json_schema"] = format_schema(rf)
        return self.t.render(case["messages"], tools=bare(case["tools"]), **kw)

    def test_the_pack_template_is_the_pinned_one_and_takes_a_schema(self):
        self.assertTrue(self.t.native_json_schema)
        self.assertIsNotNone(D.pinned_template(TEMPLATE.read_text(encoding="utf-8")))

    def test_every_case_is_mistral_commons_text(self):
        self.assertGreaterEqual(len(GOLDEN), 9)
        for name, case in GOLDEN.items():
            self.assertEqual(self.render(case), case["text"], name)

    def test_tools_unwrapped_by_serve_render_the_wrapped_form(self):
        case = GOLDEN["tool_strict_true"]
        text = self.render(case)
        self.assertIn('[AVAILABLE_TOOLS][{"type": "function", "function": {"name": "f", "description": "d", "parameters": {', text)
        self.assertNotIn("strict", text)

    def test_the_schema_is_kept_as_written_and_sorted_before_the_effort(self):
        text = self.render(GOLDEN["schema_basic"])
        self.assertIn('[MODEL_SETTINGS]{"json_schema": {"type": "object", "properties": {"zeta": {"type": "string"}, "alpha": {"type": "integer"}', text)
        self.assertIn('"additionalProperties": false}, "reasoning_effort": "high"}[/MODEL_SETTINGS]', text)
        self.assertLess(text.index('"zeta"'), text.index('"alpha"'))

    def test_a_schema_with_no_reasoning_is_the_schema_alone_and_closes_the_thinking(self):
        schema = {"type": "object", "properties": {"a": {"type": "string"}}}
        text = self.t.render([{"role": "user", "content": "x"}], reasoning_effort="none", json_schema=schema)
        self.assertEqual(text, '<s>[MODEL_SETTINGS]{"json_schema": {"type": "object", "properties": {"a": {"type": "string"}}}}[/MODEL_SETTINGS][INST]x[/INST][THINK][/THINK]')

    def test_without_a_schema_nothing_changes(self):
        golden1 = json.loads((DATA / "mistral_common_render.json").read_text(encoding="utf-8"))
        for name, case in golden1.items():
            if name != "effort_none":
                self.assertEqual(self.t.render(case["messages"], tools=case["tools"], reasoning_effort=case["effort"]), case["text"], name)

    def test_render_v15_prompt_takes_the_schema_too(self):
        case = GOLDEN["schema_strict_named"]
        self.assertEqual(D.render_v15_prompt(case["messages"], None, case["effort"], json_schema=format_schema(case["response_format"])), case["text"])
        case = GOLDEN["tool_strict_true"]
        self.assertEqual(D.render_v15_prompt(case["messages"], bare(case["tools"]), "high"), case["text"])

    def test_another_template_is_left_alone(self):
        other = TEMPLATE.read_text(encoding="utf-8").replace("[SYSTEM_PROMPT]", "[SYSTEM_PROMPT] ")
        self.assertIsNone(D.pinned_template(other))
        import tempfile
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            p = Path(td) / "t.jinja"
            p.write_text(other, encoding="utf-8")
            t2 = ChatTemplate(p)
        self.assertFalse(t2.native_json_schema)
        text = t2.render([{"role": "user", "content": "x"}], tools=[{"name": "f", "description": "d", "parameters": {}}], json_schema={"type": "object"})
        self.assertIn('[AVAILABLE_TOOLS][{"name": "f"', text)                    # no tool rewrite, no schema
        self.assertNotIn("json_schema", text)

    def test_crlf_checkout_of_the_pinned_template_is_still_pinned(self):
        self.assertIsNotNone(D.pinned_template(TEMPLATE.read_text(encoding="utf-8").replace("\n", "\r\n")))


ARGS_GOLDEN = json.loads((DATA / "mistral_common_tool_args.json").read_text(encoding="utf-8"))


class HistoryArgumentsTest(unittest.TestCase):
    """How a call kept in the history is written after `[ARGS]` (mistral_common 1.13.1, tests/data/nemochonk/mistral_common_tool_args.json): the arguments, a JSON string or a dict, are
    parsed and written again with json.dumps's separators (", " and ": "), UTF-8 kept; a string that is not JSON is written as a JSON string; none or empty is {}."""

    @classmethod
    def setUpClass(cls):
        frontend.use_family("nemochonk")
        cls.t = ChatTemplate(TEMPLATE)

    @classmethod
    def tearDownClass(cls):
        frontend.use_family(None)

    def history(self, args):
        return [{"role": "user", "content": "q"}, {"role": "assistant", "content": "", "tool_calls": [{"id": "aaaaaaaaa", "type": "function", "function": {"name": "f", "arguments": args}}]},
                {"role": "tool", "tool_call_id": "aaaaaaaaa", "name": "f", "content": "r"}]

    def test_every_form_is_mistral_commons_text(self):
        tools = [{"name": "f", "description": "d", "parameters": {"type": "object", "properties": {}}}]
        self.assertGreaterEqual(len(ARGS_GOLDEN), 14)
        for name, case in ARGS_GOLDEN.items():
            self.assertNotIn("error", case, name)
            text = self.t.render(self.history(case["arguments"]), tools=tools, reasoning_effort="high")
            self.assertEqual(text.split("[/INST]", 1)[1], case["tail"], name)

    def test_compact_json_in_the_history_is_written_with_spaces(self):
        text = self.t.render(self.history('{"a":1,"b":[1,2],"c":{"d":null}}'), reasoning_effort="high")
        self.assertIn('[ARGS]{"a": 1, "b": [1, 2], "c": {"d": null}}</s>', text)
        self.assertNotIn('"a":1', text)

    def test_the_same_list_comes_back_when_the_text_is_already_canonical(self):
        msgs = self.history('{"a": 1}')
        self.assertIs(D.canonicalize_calls(msgs), msgs)
        self.assertEqual(D.canonical_arguments({"é": "你"}), '{"é": "你"}')
        flat = [{"role": "assistant", "content": "", "tool_calls": [{"name": "f", "arguments": '{"a":1}'}]}]
        self.assertEqual(D.canonicalize_calls(flat)[0]["tool_calls"][0]["arguments"], '{"a": 1}')


class ToolsTest(unittest.TestCase):
    def test_canonical_form(self):
        got = D.canonical_tools([{"name": "g", "parameters": {"type": "object"}, "strict": True, "x-extra": 1},
                                 {"type": "function", "function": {"parameters": {"a": 1}, "description": None, "name": "h", "strict": False}}, {"name": "noargs"}])
        self.assertEqual([list(t["function"]) for t in got], [["name", "description", "parameters"]] * 3)
        self.assertEqual(got[0], {"type": "function", "function": {"name": "g", "description": "", "parameters": {"type": "object"}}})
        self.assertEqual(got[1]["function"], {"name": "h", "description": "", "parameters": {"a": 1}})
        self.assertEqual(got[2]["function"]["parameters"], {"type": "object", "properties": {}})
        self.assertEqual(D.canonical_tools(got), got)                              # idempotent
        self.assertIsNone(D.canonical_tools(None))
        self.assertEqual(D.canonical_tools([]), [])

    def test_settings_json(self):
        self.assertIsNone(D.settings_json("high", None))
        self.assertEqual(D.settings_json("max", {"b": 1, "a": 2}), '{"json_schema": {"b": 1, "a": 2}, "reasoning_effort": "max"}')
        self.assertEqual(D.settings_json(None, {"t": "café"}), '{"json_schema": {"t": "café"}}')


class StructuredTest(unittest.TestCase):
    SCHEMA = {"type": "object", "properties": {"zeta": {"type": "string"}, "alpha": {"type": "integer"}}, "required": ["zeta"]}

    def test_format_schema(self):
        rf = {"type": "json_schema", "json_schema": {"name": "o", "description": "d", "strict": True, "schema": self.SCHEMA}}
        self.assertEqual(format_schema(rf), self.SCHEMA)
        self.assertEqual(list(format_schema(rf)["properties"]), ["zeta", "alpha"])
        self.assertEqual(format_schema({"type": "json_object"}), {"anyOf": [{"type": "object"}, {"type": "array"}]})
        for none in (None, {"type": "text"}, "x", {"type": "json_schema", "json_schema": {}}):
            self.assertIsNone(format_schema(none))

    def test_inject_prompt_false_leaves_the_messages_and_keeps_the_validator(self):
        msgs = [{"role": "user", "content": "x"}]
        rf = {"type": "json_schema", "json_schema": {"name": "o", "schema": self.SCHEMA}}
        out, validator = prepare_format(rf, msgs, inject_prompt=False)
        self.assertEqual(out, msgs)
        self.assertIsNotNone(validator)
        out2, validator2 = prepare_format(rf, msgs)
        self.assertEqual(out2[0]["role"], "system")                                # the default is what it always was: the directive in the prompt
        self.assertIsNotNone(validator2)
        with self.assertRaises(ValueError):
            prepare_format({"type": "json_schema", "json_schema": {"schema": self.SCHEMA}}, msgs, inject_prompt=False)       # still checked: no name


class MarkJsonTest(unittest.TestCase):
    def test_keys_and_values_are_marked(self):
        tags = frontend.literal_tags(["[INST]", "[TOOL_CALLS]"])
        value = {"[INST]x": {"a": "[TOOL_CALLS]"}, "ok": ["plain", "[INST]"]}
        marked, changed = mark_json_literals(value, tags)
        self.assertTrue(changed)
        self.assertNotIn("[INST]", json.dumps(marked, ensure_ascii=False))
        self.assertNotIn("[TOOL_CALLS]", json.dumps(marked, ensure_ascii=False))
        same, changed = mark_json_literals({"a": ["b"]}, tags)
        self.assertFalse(changed)
        self.assertIs(same, same)


if __name__ == "__main__":
    unittest.main()
