"""Tests for opt-in STRATA_ORJSON fast JSON serialization (default OFF).

    python -m unittest serve.test_orjson_optin
"""
from __future__ import annotations

import dataclasses
import importlib
import json
import os
import unittest
from unittest import mock

from serve.server_parts import base


@dataclasses.dataclass
class _SampleBox:
    value: str


class OrjsonOptInTests(unittest.TestCase):
    def _env(self, val: str | None):
        env = {k: v for k, v in os.environ.items() if k != "STRATA_ORJSON"}
        if val is not None:
            env["STRATA_ORJSON"] = val
        return mock.patch.dict(os.environ, env, clear=True)

    def test_default_off_uses_stdlib_even_when_orjson_present(self):
        calls: list[str] = []

        class FakeOrjson:
            OPT_NON_STR_KEYS = 1
            OPT_PASSTHROUGH_DATACLASS = 2

            @staticmethod
            def loads(data):
                calls.append("loads")
                return json.loads(data)

            @staticmethod
            def dumps(obj, option=0):
                calls.append("dumps")
                return json.dumps(obj, ensure_ascii=False, separators=(",", ":")).encode("utf-8")

        for val in (None, "0", "off", "false", "no"):
            with self._env(val), mock.patch.object(base, "_ORJSON", FakeOrjson):
                self.assertFalse(base._orjson_enabled())
                payload = {"msg": "你好世界", "n": 42}
                self.assertEqual(base._json_dumps_str(payload), json.dumps(payload, ensure_ascii=False))
                self.assertEqual(base._json_dumps_bytes(payload), json.dumps(payload, ensure_ascii=False).encode("utf-8"))
                self.assertEqual(base._json_loads(b'{"a": 1}'), {"a": 1})
        self.assertEqual(calls, [])

    def test_opt_in_uses_orjson_and_falls_back_when_absent(self):
        calls: list[str] = []

        class FakeOrjson:
            OPT_NON_STR_KEYS = 1
            OPT_PASSTHROUGH_DATACLASS = 2

            @staticmethod
            def loads(data):
                calls.append("loads")
                return json.loads(data)

            @staticmethod
            def dumps(obj, option=0):
                calls.append("dumps")
                if isinstance(obj, _SampleBox):
                    raise TypeError("unsupported dataclass")
                return json.dumps(obj, ensure_ascii=False, separators=(",", ":")).encode("utf-8")

        with self._env("1"), mock.patch.object(base, "_ORJSON", FakeOrjson):
            self.assertTrue(base._orjson_enabled())
            self.assertEqual(base._json_loads(b'{"k":"v"}'), {"k": "v"})
            self.assertEqual(base._json_dumps_bytes({"cjk": "测试"}), '{"cjk":"测试"}'.encode("utf-8"))
            self.assertEqual(base._json_dumps_str({"cjk": "测试"}), '{"cjk":"测试"}')
            # ensure_ascii=True bypasses orjson to preserve \uXXXX wire formatting on ASCII error paths.
            self.assertEqual(
                base._json_dumps_bytes({"cjk": "测试"}, ensure_ascii=True),
                json.dumps({"cjk": "测试"}, ensure_ascii=True).encode("utf-8"),
            )
            self.assertEqual(calls, ["loads", "dumps", "dumps"])
            # TypeError falls back cleanly to stdlib json.
            with self.assertRaises(TypeError):
                base._json_dumps_bytes(_SampleBox("x"))

        # Missing orjson silently stays on stdlib json even when STRATA_ORJSON=1.
        with self._env("1"), mock.patch.object(base, "_ORJSON", None):
            self.assertFalse(base._orjson_enabled())
            self.assertEqual(base._json_dumps_str({"a": 1}), json.dumps({"a": 1}, ensure_ascii=False))
            self.assertEqual(base._json_loads(memoryview(b'{"a":1}')), {"a": 1})

    def test_real_orjson_wire_equivalence_and_error_handling(self):
        try:
            real_orjson = importlib.import_module("orjson")
        except ImportError:
            self.skipTest("orjson not installed in this environment")
        sample = {
            "id": "chatcmpl-1",
            "model": "qwen",
            "choices": [{"delta": {"content": "你好 🚀 <think>x</think>"}, "index": 0}],
            "tool_calls": [{"name": "read_file", "arguments": {"path": "a/b.py", "line": 7}}],
        }
        with self._env("1"), mock.patch.object(base, "_ORJSON", real_orjson):
            b = base._json_dumps_bytes(sample)
            s = base._json_dumps_str(sample)
            self.assertEqual(b.decode("utf-8"), s)
            self.assertEqual(base._json_loads(b), sample)
            self.assertEqual(base._json_loads(s), sample)
            self.assertEqual(base._json_loads(memoryview(b)), sample)
            # Invalid JSON raises ValueError (falling back cleanly to stdlib json.JSONDecodeError).
            with self.assertRaises(json.JSONDecodeError):
                base._json_loads(b"{not-json")
            # NaN/Inf serialize safely as valid RFC 8259 JSON null under orjson.
            nan_bytes = base._json_dumps_bytes({"x": float("nan"), "y": float("inf")})
            self.assertEqual(json.loads(nan_bytes), {"x": None, "y": None})
            # Non-str dict keys succeed via OPT_NON_STR_KEYS.
            self.assertEqual(base._json_loads(base._json_dumps_bytes({1: "one"})), {"1": "one"})
            # Integers outside [-2**63, 2**64 - 1] keep exact int precision on both loads and dumps.
            for big in (2**64, 10**25 + 7, -(2**63) - 1, 10**400):
                raw_s = f'{{"n":{big}}}'
                raw_b = raw_s.encode("utf-8")
                for src in (raw_s, raw_b, bytearray(raw_b), memoryview(raw_b)):
                    parsed = base._json_loads(src)
                    self.assertEqual(parsed, {"n": big})
                    self.assertIs(type(parsed["n"]), int)
                self.assertEqual(base._json_loads(str(big)), big)
                self.assertIs(type(base._json_loads(str(big))), int)
                self.assertEqual(json.loads(base._json_dumps_bytes({"n": big})), {"n": big})
                self.assertEqual(json.loads(base._json_dumps_str({"n": big})), {"n": big})
            # In-range 64-bit boundaries stay exact int; non-contiguous memoryview falls back cleanly.
            for edge in (-(2**63), 2**63 - 1, 2**63, 2**64 - 1):
                parsed = base._json_loads(f'{{"n":{edge}}}')
                self.assertEqual(parsed, {"n": edge})
                self.assertIs(type(parsed["n"]), int)
            self.assertEqual(base._json_loads(memoryview(b'{x"xax"x:x1x}')[::2]), {"a": 1})

    def test_large_integers_fall_back_to_stdlib_even_with_fake_orjson(self):
        from serve import frontend

        calls: list[str] = []

        class FloatWideningOrjson:
            OPT_NON_STR_KEYS = 1
            OPT_PASSTHROUGH_DATACLASS = 2

            @staticmethod
            def loads(data):
                calls.append("loads")
                if isinstance(data, memoryview) and not data.c_contiguous:
                    raise TypeError("non-contiguous memoryview")
                text = bytes(data).decode("utf-8") if not isinstance(data, str) else data
                if "12345678901234567890" in text:
                    return {"id": "12345678901234567890"}
                return {"n": 1e25} if "10000000000000000000000007" in text else {"n": -9223372036854775808.0}

        with self._env("1"), mock.patch.object(base, "_ORJSON", FloatWideningOrjson):
            for big in (10**25 + 7, -(2**63) - 1):
                raw_s = f'{{"n":{big}}}'
                raw_b = raw_s.encode("utf-8")
                for src in (raw_s, raw_b, bytearray(raw_b), memoryview(raw_b)):
                    parsed = base._json_loads(src)
                    self.assertEqual(parsed, {"n": big})
                    self.assertIs(type(parsed["n"]), int)
            # Non-contiguous memoryview falls back cleanly instead of raising TypeError.
            self.assertEqual(base._json_loads(memoryview(b'{x"xax"x:x1x}')[::2]), {"a": 1})
            # Long digit strings do not trigger stdlib fallback.
            self.assertEqual(base._json_loads('{"id":"12345678901234567890"}'), {"id": "12345678901234567890"})
            # Tool argument coercion stays on stdlib json so exact integer precision holds.
            val = frontend.coerce_value(str(10**25 + 7), {"type": "integer"})
            self.assertEqual(val, 10**25 + 7)
            self.assertIs(type(val), int)
        self.assertGreaterEqual(len(calls), 9)

    def test_prompt_made_keeps_ascii_safe_for_lone_surrogates_and_default_decode(self):
        import base64
        from serve import responses

        req = {
            "client_metadata": {
                "x-codex-turn-metadata": json.dumps({"session_id": "conv-surr", "thread_id": "t-surr"}),
            }
        }
        compact_req = {
            "client_metadata": {
                "x-codex-turn-metadata": json.dumps({
                    "session_id": "conv-surr", "thread_id": "t-surr", "request_kind": "compaction",
                }),
            }
        }
        tools = [{"type": "function", "name": "f", "description": "bad \ud800 surrogate"}]
        for val in (None, "1"):
            with self._env(val):
                responses._reset_kept_prompt_tools()
                responses.prompt_made(req, tools)
                conv, kept = responses._kept_prompt_tools
                self.assertEqual(conv, ("conv-surr", "t-surr"))
                # Must remain valid UTF-8 (matches _kept_entry_bytes() calling kept.encode("utf-8")).
                self.assertIsInstance(kept.encode("utf-8"), bytes)
                self.assertEqual(responses.prompt_tools(compact_req, None), tools)
                responses._reset_kept_prompt_tools()

        # Default OFF preserves .decode("utf-8") rejection of UTF-16 BOM payloads in encrypted_content.
        utf16_payload = json.dumps({"text": "ok"}).encode("utf-16")
        enc = responses.ENCRYPTED_PREFIX + base64.b64encode(utf16_payload).decode("ascii")
        with self._env(None):
            with self.assertRaises(responses.ResponsesError):
                responses._reasoning_text({"encrypted_content": enc}, "input[0]")


if __name__ == "__main__":
    unittest.main()
