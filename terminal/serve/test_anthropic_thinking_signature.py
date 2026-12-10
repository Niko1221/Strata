"""#8535: each thinking block on /v1/messages has a signature that is not empty.

Strict Anthropic clients (pi-ai) drop a thinking block that has an empty signature, and send its text back as plain
text. Then the model sees its own chain of thought as an answer after an empty thinking span, and it stops thinking.

    python -m pytest serve/test_anthropic_thinking_signature.py
"""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

TERMINAL = Path(__file__).resolve().parents[1]
if str(TERMINAL) not in sys.path:
    sys.path.insert(0, str(TERMINAL))

from serve.frontend import anthropic_to_messages  # noqa: E402
from serve.server_parts.anthropic_api import anthropic_collect  # noqa: E402
from serve.test_inkling_serve_e2e import _MockServerHarness, _post_json, _post_sse  # noqa: E402

SCRIPT = ("<|message_model|><|content_thinking|>Two plus two is four.<|end_message|>"
          "<|message_model|><|content_text|>The answer is 4.<|end_message|><|content_model_end_sampling|>")
MODEL = "inkling-2-mini-sq-20"
ASK = {"model": MODEL, "max_tokens": 200, "messages": [{"role": "user", "content": "2+2?"}],
       "thinking": {"type": "enabled", "budget_tokens": 5000}}


def message_start():
    return "message_start", {"type": "message_start", "message": {
        "id": "msg_1", "type": "message", "role": "assistant", "model": "m", "content": [],
        "stop_reason": None, "stop_sequence": None, "usage": {"input_tokens": 3, "output_tokens": 0}}}


def message_end():
    return [("message_delta", {"type": "message_delta", "delta": {"stop_reason": "end_turn", "stop_sequence": None},
                               "usage": {"output_tokens": 5}}),
            ("message_stop", {"type": "message_stop"})]


class CollectKeepsTheSignature(unittest.TestCase):
    def test_a_signature_delta_sets_the_signature_of_its_thinking_block(self):
        events = [message_start(),
                  ("content_block_start", {"type": "content_block_start", "index": 0,
                                           "content_block": {"type": "thinking", "thinking": "", "signature": ""}}),
                  ("content_block_delta", {"type": "content_block_delta", "index": 0,
                                           "delta": {"type": "thinking_delta", "thinking": "Two plus two is four."}}),
                  ("content_block_delta", {"type": "content_block_delta", "index": 0,
                                           "delta": {"type": "signature_delta", "signature": "abc"}}),
                  ("content_block_stop", {"type": "content_block_stop", "index": 0}),
                  ("content_block_start", {"type": "content_block_start", "index": 1,
                                           "content_block": {"type": "text", "text": ""}}),
                  ("content_block_delta", {"type": "content_block_delta", "index": 1,
                                           "delta": {"type": "text_delta", "text": "4"}}),
                  ("content_block_stop", {"type": "content_block_stop", "index": 1}),
                  *message_end()]
        msg = anthropic_collect(events)
        self.assertEqual(msg["content"], [{"type": "thinking", "thinking": "Two plus two is four.", "signature": "abc"},
                                          {"type": "text", "text": "4"}])


class TheServerSignsEachThinkingBlock(unittest.TestCase):
    def run_with(self, fn, replies=1):
        with tempfile.TemporaryDirectory() as td:
            with _MockServerHarness(Path(td), [SCRIPT] * replies, parallel=1) as h:
                return fn(h, f"http://127.0.0.1:{h.port}")

    def test_a_reply_has_a_signature_that_is_not_empty(self):
        def go(h, base):
            blocks = _post_json(f"{base}/v1/messages", ASK)["content"]
            self.assertEqual([b["type"] for b in blocks], ["thinking", "text"])
            self.assertEqual(blocks[0]["thinking"], "Two plus two is four.")
            self.assertIsInstance(blocks[0]["signature"], str)
            self.assertTrue(blocks[0]["signature"].strip())
        self.run_with(go)

    def test_a_stream_sends_a_signature_delta_before_the_thinking_block_stops(self):
        def go(h, base):
            events = _post_sse(f"{base}/v1/messages", ASK)
            start = next(e for e in events if e["type"] == "content_block_start" and e["content_block"]["type"] == "thinking")
            self.assertTrue(start["content_block"]["signature"].strip())
            mine = [e for e in events if e.get("index") == start["index"]]
            self.assertEqual(mine[-1]["type"], "content_block_stop")
            last = mine[-2]
            self.assertEqual(last["type"], "content_block_delta")
            self.assertEqual(last["delta"]["type"], "signature_delta")
            self.assertTrue(last["delta"]["signature"].strip())
            self.assertEqual(sum(1 for e in events if e.get("delta", {}).get("type") == "signature_delta"), 1)
            self.assertEqual("".join(e["delta"].get("thinking", "") for e in mine if e["type"] == "content_block_delta"),
                             "Two plus two is four.")
        self.run_with(go)

    def test_a_thinking_block_sent_back_reaches_the_model_as_reasoning(self):
        def go(h, base):
            reply = _post_json(f"{base}/v1/messages", ASK)["content"]      # sent back as it came, the signature too
            call = {"type": "tool_use", "id": "call_1", "name": "bash", "input": {"command": "cat config.json"}}
            messages, _, _ = anthropic_to_messages({"messages": [
                {"role": "user", "content": "2+2?"},
                {"role": "assistant", "content": [*reply, call]},
                {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "call_1", "content": "{}"}]},
            ]})
            turn = next(m for m in messages if m["role"] == "assistant")
            self.assertEqual(turn["reasoning_content"], "Two plus two is four.")
            self.assertEqual(turn["content"], "The answer is 4.")
            self.assertEqual(turn["tool_calls"][0]["function"]["name"], "bash")
        self.run_with(go)


if __name__ == "__main__":
    unittest.main()
