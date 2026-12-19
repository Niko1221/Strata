"""Mistral v15 prompt rendering in `Service.resolve_prefix()` (`strata_prefix`).

    python -m unittest serve/test_nemochonk_strata_prefix.py
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from serve import nemochonk_dialect  # noqa: E402
from serve.server import ByteTokenizer, Service  # noqa: E402


TOOLS = [
    {
        "name": "get_weather",
        "description": "Get weather",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
    }
]


class NemochonkTokenizer(ByteTokenizer):
    SPECIALS = [
        "<s>",
        "</s>",
        "[INST]",
        "[/INST]",
        "[SYSTEM_PROMPT]",
        "[/SYSTEM_PROMPT]",
        "[AVAILABLE_TOOLS]",
        "[/AVAILABLE_TOOLS]",
        "[MODEL_SETTINGS]",
        "[/MODEL_SETTINGS]",
        "[THINK]",
        "[/THINK]",
        "[TOOL_CALLS]",
        "[ARGS]",
    ]
    special_ids = {"bos": 256, "eos": 257}


class DummyEngine:
    nemochonk_engine = True
    batch = 0
    can_hold = False
    can_hold_batch = False
    max_context = 65536


class TestNemochonkStrataPrefix(unittest.TestCase):
    def _service(self):
        tok = NemochonkTokenizer()
        svc = Service(DummyEngine(), tok, None, "nemochonk-test")
        svc.set_family("nemochonk")
        return svc, tok

    def test_resolve_prefix_messages_uses_v15_renderer(self):
        svc, tok = self._service()
        msgs = [
            {"role": "system", "content": "Shared system context."},
            {"role": "user", "content": "Long document " + ("x" * 300)},
            {"role": "assistant", "content": "Understood."},
            {"role": "user", "content": "Question?"},
        ]
        kw = {"reasoning_effort": "low"}
        full_ids = svc.encode_prompt(msgs, TOOLS, kw)
        res = svc.resolve_prefix({"messages": 2}, msgs, TOOLS, kw, full_ids, has_images=False)
        head_text = nemochonk_dialect.render_v15_prompt(
            msgs[:2], tools=TOOLS, reasoning_effort="low", add_generation_prompt=False
        )
        self.assertEqual(res.get("tokens"), len(tok.encode(head_text, parse_special=True)))

    def test_resolve_prefix_message_chars_uses_v15_renderer(self):
        svc, tok = self._service()
        doc = "Shared prefix paragraph. " * 20
        msgs = [
            {"role": "system", "content": "System prompt."},
            {"role": "user", "content": doc + "Now answer question 1."},
        ]
        kw = {"enable_thinking": False}
        full_ids = svc.encode_prompt(msgs, TOOLS, kw)
        res = svc.resolve_prefix({"message": 1, "chars": len(doc)}, msgs, TOOLS, kw, full_ids, has_images=False)
        prefix_n = res.get("tokens")
        self.assertIsNotNone(prefix_n)
        decoded_prefix = tok.decode(full_ids[:prefix_n])
        self.assertTrue(decoded_prefix.endswith(doc), decoded_prefix[-60:])
        self.assertNotIn("Now answer question 1.", decoded_prefix)

    def test_resolve_prefix_with_json_schema_literal_tags(self):
        svc, _ = self._service()
        schema = {
            "type": "object",
            "properties": {"[INST]field": {"type": "string"}},
        }
        msgs = [
            {"role": "system", "content": "Extract JSON."},
            {"role": "user", "content": "Document body " + ("a" * 200)},
            {"role": "assistant", "content": '{"ok": true}'},
            {"role": "user", "content": "Follow up."},
        ]
        kw = {"reasoning_effort": "low", "json_schema": schema}
        full_ids = svc.encode_prompt(msgs, None, kw)
        res = svc.resolve_prefix({"messages": 2}, msgs, None, kw, full_ids, has_images=False)
        self.assertGreater(res.get("tokens", 0), 200)


if __name__ == "__main__":
    unittest.main()
