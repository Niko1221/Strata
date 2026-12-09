"""Unit and HTTP integration tests for looped-adapter LoopCD <think> gating and per-request loop_passes controls.

    python -m unittest serve.test_loop_controls -v
"""
import http.client
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from serve.frontend import ChatTemplate
from serve.server import (
    ByteTokenizer,
    MockEngine,
    Service,
    StrataEngine,
    check_request_sampling,
    loop_think_id_args,
    sampling_defaults_from_config,
    serve,
)
from strata_control import user_args

ROOT = Path(__file__).resolve().parent.parent


class RecordingMockEngine(MockEngine):
    def __init__(self, tok, text="Hello from mock.", *, loaded_loop_passes: int = 2):
        super().__init__(tok, text, max_context=4096)
        self.info = {"loop_passes": loaded_loop_passes}
        self.seen_sampling: list[dict] = []

    def generate(self, prompt_ids, max_new, sampling=None, cancel=None, embeddings=None):
        self.seen_sampling.append(dict(sampling or {}))
        return super().generate(prompt_ids, max_new, sampling=sampling, cancel=cancel, embeddings=embeddings)


class LoopSamplingKeysAndValidation(unittest.TestCase):
    def test_sampling_keys_serialization_and_family_stripping(self):
        s = {"loop_passes": 1, "loop_cd_omega": 0.5, "loop_cd_thinking": True}
        toks = StrataEngine.sampling_keys(s).split()
        self.assertIn("loop_passes=1", toks)
        self.assertIn("loop_cd_omega=0.5", toks)
        self.assertIn("loop_cd_thinking=1", toks)

        toks_off = StrataEngine.sampling_keys({"loop_passes": 2, "loop_cd_omega": 0.0, "loop_cd_thinking": False}).split()
        self.assertIn("loop_passes=2", toks_off)
        self.assertIn("loop_cd_omega=0.0", toks_off)
        self.assertIn("loop_cd_thinking=0", toks_off)

        # Absent fields emit nothing (backwards-compatible).
        self.assertEqual(StrataEngine.sampling_keys({}), "")

        # Non-Flash-Next engines strip Flash-Next-only loop keys.
        for kw in ({"hy4": True}, {"inkling": True}):
            stripped = StrataEngine.sampling_keys(s, **kw)
            self.assertNotIn("loop_passes", stripped)
            self.assertNotIn("loop_cd_omega", stripped)
            self.assertNotIn("loop_cd_thinking", stripped)

    def test_check_request_sampling_valid_and_invalid(self):
        req = {"loop_passes": "2", "loop_cd_omega": "0.75", "loop_cd_thinking": True}
        check_request_sampling(req)
        self.assertEqual(req["loop_passes"], 2)
        self.assertEqual(req["loop_cd_omega"], 0.75)
        self.assertIs(req["loop_cd_thinking"], True)

        for bad, field in (
            ({"loop_passes": 0}, "loop_passes"),
            ({"loop_passes": -1}, "loop_passes"),
            ({"loop_passes": 1.5}, "loop_passes"),
            ({"loop_passes": True}, "loop_passes"),
            ({"loop_passes": "abc"}, "loop_passes"),
            ({"loop_cd_omega": float("nan")}, "loop_cd_omega"),
            ({"loop_cd_omega": float("inf")}, "loop_cd_omega"),
            ({"loop_cd_omega": True}, "loop_cd_omega"),
            ({"loop_cd_omega": "nope"}, "loop_cd_omega"),
            ({"loop_cd_thinking": 1}, "loop_cd_thinking"),
            ({"loop_cd_thinking": "true"}, "loop_cd_thinking"),
        ):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError) as ctx:
                    check_request_sampling(dict(bad))
                self.assertTrue(str(ctx.exception).startswith(field + ":"), str(ctx.exception))

    def test_sampling_defaults_from_config(self):
        cleaned = sampling_defaults_from_config(
            {"sampling": {"loop_passes": 1, "loop_cd_omega": 0.25, "loop_cd_thinking": True}}
        )
        self.assertEqual(cleaned, {"loop_passes": 1, "loop_cd_omega": 0.25, "loop_cd_thinking": True})
        for bad in (
            {"loop_passes": 0},
            {"loop_passes": True},
            {"loop_passes": 1.5},
            {"loop_cd_omega": float("inf")},
            {"loop_cd_omega": False},
            {"loop_cd_thinking": "yes"},
        ):
            with self.subTest(bad=bad):
                with self.assertRaises(SystemExit):
                    sampling_defaults_from_config({"sampling": bad})

    def test_loop_think_id_args(self):
        class FakeTok:
            def encode(self, text, parse_special=False):
                if parse_special and text == "<think>":
                    return [248068]
                if parse_special and text == "</think>":
                    return [248069]
                return [1, 2]

        with tempfile.TemporaryDirectory() as d:
            new_exe = Path(d) / "strata-new"
            old_exe = Path(d) / "strata-old"
            new_exe.write_bytes(b"ELF --loop-adapter --loop-cd-thinking --loop-cd-think-ids")
            old_exe.write_bytes(b"ELF --loop-adapter --loop-cd-omega")

            # No loop adapter configured -> empty args.
            self.assertEqual(loop_think_id_args({"args": ["--serve"]}, str(new_exe), FakeTok()), [])

            # With --loop-adapter -> injects tokenizer's <think>/<\/think> IDs automatically.
            self.assertEqual(
                loop_think_id_args({"args": ["--loop-adapter", "a.safetensors"]}, str(new_exe), FakeTok()),
                ["--loop-cd-think-ids", "248068", "248069"],
            )
            # Config "loop_cd_thinking": true adds both flags when missing from args.
            self.assertEqual(
                loop_think_id_args(
                    {"args": ["--loop-adapter", "a.safetensors"], "loop_cd_thinking": True},
                    str(new_exe),
                    FakeTok(),
                ),
                ["--loop-cd-thinking", "--loop-cd-think-ids", "248068", "248069"],
            )
            # Explicit --loop-cd-think-ids in args or user_args is preserved without duplicates.
            self.assertEqual(
                loop_think_id_args(
                    {"args": ["--loop-adapter", "a.safetensors"], "user_args": ["--loop-cd-think-ids", "10", "11"]},
                    str(new_exe),
                    FakeTok(),
                ),
                [],
            )
            # Older binary without flags skips cleanly.
            with mock.patch("builtins.print"):
                self.assertEqual(
                    loop_think_id_args(
                        {"args": ["--loop-adapter", "a.safetensors"], "loop_cd_thinking": True},
                        str(old_exe),
                        FakeTok(),
                    ),
                    [],
                )
            # Tokenizer without single special tokens skips --loop-cd-think-ids cleanly.
            self.assertEqual(
                loop_think_id_args({"args": ["--loop-adapter", "a.safetensors"]}, str(new_exe), ByteTokenizer()),
                [],
            )
            # Non-bool loop_cd_thinking in config raises ValueError.
            with self.assertRaises(ValueError):
                loop_think_id_args({"loop_cd_thinking": "yes"}, str(new_exe), FakeTok())

    def test_user_args_retains_loop_cd_thinking_flags(self):
        self.assertIn("--loop-cd-thinking", user_args.USER_KEPT_FLAGS)
        self.assertIn("--loop-cd-think-ids", user_args.USER_KEPT_FLAGS)
        self.assertEqual(
            user_args.set_flag([], "--loop-cd-think-ids", "248068 248069"),
            ["--loop-cd-think-ids", "248068", "248069"],
        )


class LoopHttpIntegration(unittest.TestCase):
    def setUp(self):
        self.tok = ByteTokenizer()
        self.engine = RecordingMockEngine(self.tok, "Hello.", loaded_loop_passes=2)
        self.svc = Service(self.engine, self.tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        self.httpd = serve(self.svc, port=0)
        self.port = self.httpd.server_address[1]

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()

    def post(self, path, body):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=20)
        try:
            c.request("POST", path, body=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
            r = c.getresponse()
            return r.status, json.loads(r.read() or b"{}")
        finally:
            c.close()

    def test_per_request_loop_overrides_on_all_three_routes(self):
        for path, body in (
            (
                "/v1/chat/completions",
                {
                    "messages": [{"role": "user", "content": "hi"}],
                    "max_tokens": 8,
                    "loop_passes": 1,
                    "loop_cd_omega": 0.5,
                    "loop_cd_thinking": True,
                },
            ),
            (
                "/v1/responses",
                {
                    "model": "m",
                    "input": "hi",
                    "store": False,
                    "max_output_tokens": 8,
                    "loop_passes": 2,
                    "loop_cd_omega": 0.25,
                    "loop_cd_thinking": False,
                },
            ),
            (
                "/v1/messages",
                {
                    "messages": [{"role": "user", "content": "hi"}],
                    "max_tokens": 8,
                    "loop_passes": 1,
                    "loop_cd_omega": 0.0,
                    "loop_cd_thinking": True,
                },
            ),
        ):
            with self.subTest(path=path):
                code, out = self.post(path, body)
                self.assertEqual(code, 200, out)
                seen = self.engine.seen_sampling[-1]
                self.assertEqual(seen["loop_passes"], body["loop_passes"])
                self.assertEqual(seen["loop_cd_omega"], body["loop_cd_omega"])
                self.assertIs(seen["loop_cd_thinking"], body["loop_cd_thinking"])

    def test_invalid_loop_passes_returns_400_on_all_routes(self):
        for path, body in (
            ("/v1/chat/completions", {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 8, "loop_passes": 3}),
            ("/v1/responses", {"model": "m", "input": "hi", "store": False, "max_output_tokens": 8, "loop_passes": 3}),
            ("/v1/messages", {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 8, "loop_passes": 3}),
        ):
            with self.subTest(path=path):
                with mock.patch("builtins.print"):
                    code, out = self.post(path, body)
                self.assertEqual(code, 400, out)
                self.assertIn("loop_passes", json.dumps(out))

    def test_unloaded_adapter_rejects_loop_passes_gt_1_and_allows_1(self):
        self.engine.info = {"loop_passes": 0}
        code, out = self.post(
            "/v1/chat/completions",
            {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 8, "loop_passes": 1},
        )
        self.assertEqual(code, 200, out)
        with mock.patch("builtins.print"):
            code2, out2 = self.post(
                "/v1/chat/completions",
                {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 8, "loop_passes": 2},
            )
        self.assertEqual(code2, 400, out2)
        self.assertIn("loop_passes", json.dumps(out2))

    def test_loop_direct_t1_auto_routing_and_override(self):
        # Default (loop_direct_t1=False): non-thinking request does not inject loop_passes=1.
        code, _ = self.post(
            "/v1/chat/completions",
            {
                "messages": [{"role": "user", "content": "hi"}],
                "max_tokens": 8,
                "chat_template_kwargs": {"enable_thinking": False},
            },
        )
        self.assertEqual(code, 200)
        self.assertNotIn("loop_passes", self.engine.seen_sampling[-1])

        # Enabled (loop_direct_t1=True): non-thinking routes to loop_passes=1 on all three APIs.
        self.svc.loop_direct_t1 = True
        for path, body in (
            (
                "/v1/chat/completions",
                {
                    "messages": [{"role": "user", "content": "hi"}],
                    "max_tokens": 8,
                    "chat_template_kwargs": {"enable_thinking": False},
                },
            ),
            (
                "/v1/responses",
                {"model": "m", "input": "hi", "store": False, "max_output_tokens": 8, "reasoning": {"effort": "none"}},
            ),
            (
                "/v1/messages",
                {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 8, "thinking": {"type": "disabled"}},
            ),
        ):
            with self.subTest(auto_t1=path):
                code, out = self.post(path, body)
                self.assertEqual(code, 200, out)
                self.assertEqual(self.engine.seen_sampling[-1].get("loop_passes"), 1)

        # Thinking request keeps loaded looped depth (does not force loop_passes=1).
        code, _ = self.post(
            "/v1/chat/completions",
            {
                "messages": [{"role": "user", "content": "hi"}],
                "max_tokens": 8,
                "chat_template_kwargs": {"enable_thinking": True},
            },
        )
        self.assertEqual(code, 200)
        self.assertNotIn("loop_passes", self.engine.seen_sampling[-1])

        # Explicit loop_passes=2 on a non-thinking request overrides loop_direct_t1.
        code, _ = self.post(
            "/v1/chat/completions",
            {
                "messages": [{"role": "user", "content": "hi"}],
                "max_tokens": 8,
                "chat_template_kwargs": {"enable_thinking": False},
                "loop_passes": 2,
            },
        )
        self.assertEqual(code, 200)
        self.assertEqual(self.engine.seen_sampling[-1].get("loop_passes"), 2)


if __name__ == "__main__":
    unittest.main()
