"""CPU tests for Glimmer chat markup. Run with the official model directory."""
import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from glimmer_serve import ChatFormat, EFFORTS


from glimmer_protocol import Channels, Policy

TOOLS = [dict(type="function", function=dict(name=name, parameters=dict(
    type="object", properties=dict(code=dict(type="string"), n=dict(type="integer")))))
         for name in ("check", "other")]
CALL = ('<atem:function_calls>\n<atem:invoke name="check">\n'
        '<atem:parameter name="n">7</atem:parameter>\n'
        '<atem:parameter name="code">123</atem:parameter>\n'
        '<atem:parameter name="text"> a\nb & < </atem:parameter>\n'
        '<atem:parameter name="data">[true, null]</atem:parameter>\n'
        '</atem:invoke>\n</atem:function_calls>')


class FormatTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fmt = ChatFormat(root)

    def test_effort_and_history(self):
        messages = [
            {"role": "user", "content": "one"},
            {"role": "assistant", "content": "two"},
            {"role": "user", "content": "three <|eot|>"},
        ]
        for level, strength in zip(EFFORTS, (8, 32, 256, 512)):
            ids = self.fmt.encode(messages, level)
            text = self.fmt.tok.decode(ids, skip_special_tokens=False)
            self.assertIn(f"Reasoning strength: {strength}.", text)
            self.assertIn("assistant to=user<|message|>two<|eot|>", text)
            self.assertIn("three < |eot|>", text)
            self.assertTrue(text.endswith("<|start|>assistant"))

    def test_channels(self):
        def decode(text):
            return self.fmt.decode(self.fmt.tok.encode(text, add_special_tokens=False).ids)
        prefix = " to=self<|message|>unfinished"
        self.assertEqual(decode(prefix)["content"], "")
        result = decode(prefix + "<|eom|><|start|>assistant to=user<|message|>answer<|eot|>")
        self.assertEqual(result["content"], "answer")
        self.assertEqual(result["reasoning_content"], "unfinished")
        self.assertEqual(decode(" to=user<|message|>done<|end_of_text|>")["content"], "done")

    def test_template_and_tool_history(self):
        policy = Policy({"tools": TOOLS, "tool_choice": TOOLS[0]})
        messages = [dict(role="user", content="check"),
                    dict(role="assistant", content=None, reasoning_content="plan", tool_calls=[
                        dict(id="c1", type="function", function=dict(name="check", arguments='{"n": 7}'))]),
                    dict(role="tool", tool_call_id="c1", content="result <|eot|>")]
        ids = self.fmt.encode(messages, "medium", policy=policy)
        rendered = self.fmt.tok.decode(ids, skip_special_tokens=False)
        self.assertIn('assistant to=self<|message|>plan<|eom|>', rendered)
        self.assertIn('<atem:parameter name="n">7</atem:parameter>', rendered)
        self.assertIn('tool check<|message|><tool_output name="check">\nresult < |eot|>', rendered)
        self.assertNotIn('"name": "other"', rendered)
        self.assertIsInstance(messages[1]["tool_calls"][0]["function"]["arguments"], str)
        messages[-1]["tool_call_id"] = "missing"
        with self.assertRaises(ValueError):
            self.fmt.encode(messages, "low")

    def test_choices(self):
        self.assertFalse(Policy(dict(tool_choice="none", tools=TOOLS)).tools)
        self.assertTrue(Policy(dict(tool_choice="required", tools=TOOLS)).required)
        for choice in ("always", "required", {}, TOOLS[0]):
            with self.assertRaises(ValueError):
                Policy(dict(tool_choice=choice))
        policy = Policy(dict(chat_template_kwargs={"enable_thinking": False}))
        self.assertEqual(policy.prefix, " to=user<|message|>")

    def test_every_boundary(self):
        raw = (' to=self<|message|>one<|eom|><|start|>assistant to=self<|message|>two'
               '<|eom|><|start|>assistant to=commentary<|message|>checking<|eom|>'
               '<|start|>assistant to=check<|message|>' + CALL +
               '<|eom|><|start|>assistant to=check<|message|>' + CALL + '<|eot|>')
        for i in range(len(raw)+1):
            deltas = []
            ch = Channels(Policy(dict(tools=TOOLS)), deltas.append)
            ch.feed(raw[:i])
            ch.feed(raw[i:])
            msg, reason = ch.finish()
            self.assertEqual(reason, "tool_calls")
            self.assertEqual(msg["content"], "checking")
            self.assertEqual(msg["reasoning_content"], "onetwo")
            self.assertEqual("".join(d.get("content", "") for d in deltas), "checking")
            self.assertEqual([d["tool_calls"][0]["index"] for d in deltas if "tool_calls" in d], [0, 1])
            a, b = msg["tool_calls"]
            self.assertNotEqual(a["id"], b["id"])
            self.assertEqual(json.loads(a["function"]["arguments"]),
                             dict(n=7, code="123", text=" a\nb & < ", data=[True, None]))

    def test_truncated_calls_and_bad_name(self):
        ch = Channels(Policy(dict(tools=TOOLS)), lambda d: self.fail(str(d)))
        ch.feed(" to=check<|message|>" + CALL[:-12])
        msg, reason = ch.finish()
        self.assertEqual(reason, "length")
        self.assertNotIn("tool_calls", msg)
        with self.assertRaises(ValueError):
            ch = Channels(Policy(dict(tools=TOOLS)), lambda d: None)
            ch.feed(" to=other<|message|>" + CALL + "<|eot|>")

    def test_text_stops(self):
        for bad in ("", 42, [None], ["s"]*5):
            with self.assertRaises(ValueError):
                Policy(dict(stop=bad))
        raw = " to=user<|message|><think>check STOP</think>世界 STOPS more<|eot|>"
        for parts in ([raw], list(raw)):
            deltas = []
            ch = Channels(Policy(dict(stop=["STOP", "end"])), deltas.append)
            for part in parts:
                ch.feed(part)
            msg, reason = ch.finish()
            self.assertEqual(reason, "stop")
            self.assertEqual(msg["reasoning_content"], "check STOP")
            self.assertEqual(msg["content"], "世界 ")
            self.assertEqual("".join(d.get("content", "") for d in deltas), "世界 ")
        ch = Channels(Policy(dict(stop="STOP")), lambda d: None)
        ch.feed(" to=user<|message|>answer ST")
        self.assertEqual(ch.finish()[0]["content"], "answer ST")

    def test_native_self_stays_private(self):
        ch = Channels(Policy({"enable_thinking": True}), lambda d: None)
        ch.feed("literal </think> still private<|eom|><|start|>assistant to=user<|message|>visible<|eot|>")
        msg, _ = ch.finish()
        self.assertEqual(msg["content"], "visible")
        self.assertIn("still private", msg["reasoning_content"])

    def test_no_partial_control(self):
        for tail in ("<|eo", "<thi", "<ate", "</atem"):
            ch = Channels(Policy({}), lambda d: None)
            ch.feed(" to=user<|message|>visible" + tail)
            self.assertEqual(ch.finish()[0]["content"], "visible")

    def test_invalid_messages(self):
        for bad in [None, [], [{"role": "user", "content": []}], [{"role": "tool"}]]:
            with self.assertRaises(ValueError):
                self.fmt.encode(bad, "low")

    def test_image_order_and_literal_markers(self):
        urls = []
        parts = [dict(type="image_url", image_url=dict(url="one")),
                 dict(type="text", text="literal <|patch|> <image>"),
                 dict(type="image_url", image_url=dict(url="two"))]
        ids = self.fmt.encode([dict(role="user", content=parts)], "low", images=urls)
        self.assertEqual(urls, ["one", "two"])
        self.assertEqual(ids.count(200092), 2)
        for part in (None, {}, dict(type="video"), dict(type="text", text=1),
                     dict(type="image_url", image_url="url")):
            with self.assertRaises(ValueError):
                self.fmt.encode([dict(role="user", content=[part])], "low", images=[])

    def test_nested_private_and_nonfinite_history(self):
        for enabled in (True, False):
            events = []
            ch = Channels(Policy({}), events.append)
            ch.policy.thinking = enabled
            for char in " to=user<|message|><think>a<think>b</think>c</think>d<|eot|>":
                ch.feed(char)
            result, _ = ch.finish()
            self.assertEqual(result["content"], "d")
            self.assertEqual(result.get("reasoning_content"), "abc" if enabled else None)
            self.assertEqual("".join(event.get("content", "") for event in events), "d")
        for arg in ('{"n":NaN}', '{"n":', '[1]', '{"n":1e999}'):
            call = dict(id="c", type="function", function=dict(name="check", arguments=arg))
            with self.assertRaises(ValueError):
                self.fmt.encode([dict(role="assistant", tool_calls=[call])], "low")


if __name__ == "__main__":
    root = Path(sys.argv.pop(1))
    unittest.main()
