"""#8535: each thinking block on /v1/messages has a signature that is not empty.

Strict Anthropic clients (pi-ai) drop a thinking block that has an empty signature, and send its text back as plain
text. Then the model sees its own chain of thought as an answer after an empty thinking span, and it stops thinking.

    python -m pytest serve/test_anthropic_thinking_signature.py
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

TERMINAL = Path(__file__).resolve().parents[1]
if str(TERMINAL) not in sys.path:
    sys.path.insert(0, str(TERMINAL))

from serve.server_parts.anthropic_api import anthropic_collect  # noqa: E402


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


if __name__ == "__main__":
    unittest.main()
