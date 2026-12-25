"""serve/grammar.py: which requests carry a grammar key, and the tool_choice it sends.  No model, engine or network."""
import unittest

from serve import grammar

TOOL = {"type": "function", "function": {"name": "run", "parameters": {"type": "object",
                                                                      "properties": {"cmd": {"type": "string"}}}}}


def spec(choice=None, params=None):
    tool = TOOL if params is None else {"type": "function", "function": {"name": "run", "parameters": params}}
    return grammar.grammar_spec([tool], choice, None)


class ToolChoice(unittest.TestCase):
    def test_every_shape_of_auto_forces_nothing(self):
        for choice in (None, "auto", {"type": "auto"}, {"type": "allowed_tools", "mode": "auto"},
                       {"type": "function", "function": {"name": "other"}}):
            self.assertEqual(spec(choice)["tool_choice"], "auto", choice)

    def test_required_named_and_none(self):
        self.assertEqual(spec({"type": "any"})["tool_choice"], "required")
        self.assertEqual(spec({"type": "tool", "name": "run"})["tool_choice"],
                         {"type": "function", "function": {"name": "run"}})
        self.assertIsNone(spec({"type": "none"}))


class Parameters(unittest.TestCase):
    def test_only_one_plain_object_is_held(self):
        props = {"cmd": {"type": "string"}}
        for params in ({"$ref": "#/$defs/A"}, {"anyOf": [{"type": "object"}]}, {"type": ["object", "null"]},
                       {"type": "object", "properties": props, "additionalProperties": True},
                       {"type": "object", "patternProperties": {"x": {}}}):
            self.assertIsNone(spec(params=params), params)
        for params in ({"type": "object"}, {"type": "object", "properties": props, "additionalProperties": False}):
            self.assertIsNotNone(spec(params=params), params)


if __name__ == "__main__":
    unittest.main()
