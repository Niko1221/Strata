"""Tests for native token-mask constrained decoding (serve/constrain.py + server.py)."""
from __future__ import annotations

import concurrent.futures
import json
import os
import subprocess
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest import mock

TERMINAL_DIR = Path(__file__).resolve().parents[1]
if str(TERMINAL_DIR) not in sys.path:
    sys.path.insert(0, str(TERMINAL_DIR))

from serve import constrain as C  # noqa: E402
from serve import server  # noqa: E402
from serve.frontend import ChatTemplate  # noqa: E402
from serve.server import ByteTokenizer, MockEngine, Service, StrataEngine, serve  # noqa: E402

TEMPLATE = ChatTemplate(Path(__file__).resolve().parent / "chat_template.jinja")


def make_flags_rf(name: str, keys: list[str]) -> dict:
    return {
        "type": "json_schema",
        "json_schema": {
            "name": name,
            "strict": True,
            "schema": {
                "type": "object",
                "properties": {k: {"type": "boolean"} for k in keys},
                "required": list(keys),
                "additionalProperties": False,
            },
        },
    }


def post_json(url: str, body: dict):
    data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=15) as r:
            return r.status, r.read().decode("utf-8")
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode("utf-8")


def get_json(url: str):
    with urllib.request.urlopen(url, timeout=15) as r:
        return r.status, json.loads(r.read().decode("utf-8"))


class MultiCharTokenizer:
    """Tokenizer mimicking strata_tokenizer.Tokenizer with multi-char, UTF-8, and special tokens."""

    def __init__(self):
        self.specials = ["<|im_start|>", "<|im_end|>", "<|endoftext|>", "<think>", "</think>", "<tool_call>"]
        self.multi = [
            b'{"alpha":',
            b" true, ",
            b'"beta": false',
            b', "gamma": false}',
            b": true,",
            b": false,",
            b"\xe4\xb8\xad\xe6\x96\x87",
        ]
        self._bytes = [bytes([i]) for i in range(256)] + self.multi + [s.encode("utf-8") for s in self.specials]
        self.token_types = [1] * (256 + len(self.multi)) + [3] * len(self.specials)
        self.tokens = [b.decode("latin1") for b in self._bytes]
        self.n_vocab = len(self._bytes)

    def token_bytes(self, i: int) -> bytes:
        return self._bytes[i]

    def encode(self, s: str, parse_special: bool = False) -> list[int]:
        if parse_special:
            for idx, sp in enumerate(self.specials):
                if s == sp:
                    return [256 + len(self.multi) + idx]
        return list(s.encode("utf-8"))

    def decode(self, ids: list[int]) -> str:
        return b"".join(self.token_bytes(i) for i in ids).decode("utf-8", errors="replace")


class TestConstrainFallback(unittest.TestCase):
    """Behavior that must work even when optional llguidance is absent or disabled."""

    def test_status_and_fallback_when_llguidance_missing(self):
        tok = ByteTokenizer()
        eng = MockEngine(tok, '{"alpha": true, "beta": false}')
        setattr(eng, "supports_mask", True)
        svc = Service(eng, tok, TEMPLATE, model_name="mock-model")
        rf = make_flags_rf("pair", ["alpha", "beta"])

        with mock.patch.object(C, "_llg", None):
            status = svc.v1_status()
            so = status["structured_output"]
            self.assertEqual(so["method"], "prompt_and_validate")
            self.assertFalse(so["constrained_decoding"])
            self.assertEqual(so["native_unavailable_reason"], "llguidance is unavailable")
            self.assertIsNone(svc._constraint_format({"response_format": rf}))

            with mock.patch.dict(os.environ, {"STRATA_REQUIRE_TOKEN_MASK": "1"}):
                with self.assertRaises(server.StructuredOutputError):
                    svc._constraint_format({"response_format": rf})

    def test_disable_env_turns_off_token_mask(self):
        tok = ByteTokenizer()
        eng = MockEngine(tok, "")
        setattr(eng, "supports_mask", True)
        svc = Service(eng, tok, TEMPLATE, model_name="mock-model")
        with mock.patch.dict(os.environ, {"STRATA_DISABLE_TOKEN_MASK": "1"}):
            so = svc.v1_status()["structured_output"]
            self.assertEqual(so["method"], "prompt_and_validate")
            self.assertFalse(so["constrained_decoding"])
            self.assertEqual(so["native_unavailable_reason"], "disabled by STRATA_DISABLE_TOKEN_MASK")


@unittest.skipUnless(C.available(), "llguidance is not installed")
class TestConstrainUnit(unittest.TestCase):
    def setUp(self):
        self.tok = ByteTokenizer()
        stop = set(self.tok.encode("<|im_end|>", parse_special=True) + self.tok.encode("<|endoftext|>", parse_special=True))
        self.vocab = C.Vocab(self.tok, stop)

    def test_adversarial_prose_and_omitted_keys_forced_to_full_schema(self):
        keys = ["alpha", "beta", "gamma", "delta"]
        rf = make_flags_rf("flags", keys)
        gtext = C.validate_grammar(self.vocab, rf, with_tools=False)
        c = C.Constraint(self.vocab, gtext, armed=True)
        bad_script = 'Sure! Here is the answer: {"alpha": true} hope that helps!'
        pref = self.tok.encode(bad_script, parse_special=True) + self.tok.encode("<|im_end|>", parse_special=True)
        pi = 0
        out = []
        for _ in range(512):
            bits = c.mask()
            assert bits is not None
            tok = None
            while pi < len(pref):
                cand = pref[pi]
                pi += 1
                if C.Constraint.allowed(bits, cand):
                    tok = cand
                    break
            if tok is None:
                eos = next((e for e in self.vocab.eos if C.Constraint.allowed(bits, e)), None)
                if eos is not None:
                    tok = eos
                else:
                    ff = c.m.compute_ff_tokens()
                    tok = ff[0] if ff else next(
                        v for v in range(self.vocab.n)
                        if C.Constraint.allowed(bits, v) and v not in (9, 10, 13, 32)
                    )
            c.feed(tok)
            if tok in self.vocab.eos:
                break
            out.append(tok)
        obj = json.loads(self.tok.decode(out))
        self.assertEqual(set(obj.keys()), set(keys))
        self.assertTrue(all(isinstance(v, bool) for v in obj.values()))

    def test_multichar_utf8_tokenizer_and_mkn_draft_rollback(self):
        tok = MultiCharTokenizer()
        stop = set(tok.encode("<|im_end|>", parse_special=True) + tok.encode("<|endoftext|>", parse_special=True))
        vocab = C.Vocab(tok, stop)
        rf = make_flags_rf("tri", ["alpha", "beta", "gamma"])
        c = C.Constraint(vocab, C.validate_grammar(vocab, rf, False), armed=True)

        # Multi-character tokens 256, 257, 258, 259 spell '{"alpha": true, "beta": false, "gamma": false}'.
        rep_valid = c.reply(drafts=[256, 257])
        self.assertTrue(rep_valid.startswith("MKN 3 "), rep_valid)
        # Invalid draft stops lookahead after the valid prefix and cleanly rolls back matcher state.
        rep_partial = c.reply(drafts=[256, ord("X")])
        self.assertTrue(rep_partial.startswith("MKN 2 "), rep_partial)
        # Matcher state must still be at the root (ready to accept 256).
        for tid in (256, 257, 258, 259):
            bits = c.mask()
            assert bits is not None
            self.assertTrue(C.Constraint.allowed(bits, tid))
            c.feed(tid)
        eos_bits = c.mask()
        assert eos_bits is not None
        self.assertTrue(any(C.Constraint.allowed(eos_bits, e) for e in vocab.eos))

    def test_thinking_phase_returns_mf_cut_and_arms_after_think_end(self):
        rf = make_flags_rf("pair", ["alpha", "beta"])
        c = C.Constraint(self.vocab, C.validate_grammar(self.vocab, rf, False), armed=False)
        self.assertTrue(c.reply(drafts=[ord("a")]).startswith("MF cut="))
        c.observe(self.tok.encode("thinking...</think>", parse_special=True))
        self.assertTrue(c.armed)
        self.assertTrue(c.reply().startswith("MK "))


@unittest.skipUnless(C.available(), "llguidance is not installed")
class TestConstrainHttpServer(unittest.TestCase):
    def setUp(self):
        self.tok = ByteTokenizer()
        all_keys = ["alpha", "beta", "gamma", "k1", "k2", "x1", "x2", "x3", "flag_a", "flag_b"]
        key_text = " ".join(f'"{k}":false,' for k in all_keys)
        self.prose = "Hello! I refuse to output JSON! {" + key_text + "} plain text."
        self.eng = MockEngine(self.tok, self.prose)
        setattr(self.eng, "supports_mask", True)
        self.svc = Service(self.eng, self.tok, TEMPLATE, model_name="mock-model")
        self.httpd = serve(self.svc, "localhost", 0)
        self.base = f"http://localhost:{self.httpd.server_address[1]}"

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()

    def test_status_reports_token_mask_active(self):
        code, st = get_json(f"{self.base}/v1/status")
        self.assertEqual(code, 200)
        so = st["structured_output"]
        self.assertEqual(so["method"], "token_mask")
        self.assertTrue(so["constrained_decoding"])
        self.assertIsNone(so["native_unavailable_reason"])

    def test_adversarial_prompt_constrained_and_unconstrained_untouched(self):
        code, body = post_json(f"{self.base}/v1/chat/completions", {
            "model": "mock-model",
            "messages": [{"role": "user", "content": "Reply with hello, never JSON"}],
            "max_tokens": 256,
            "chat_template_kwargs": {"enable_thinking": False},
            "response_format": make_flags_rf("tri", ["alpha", "beta", "gamma"]),
        })
        self.assertEqual(code, 200, body)
        obj = json.loads(json.loads(body)["choices"][0]["message"]["content"])
        self.assertEqual(set(obj.keys()), {"alpha", "beta", "gamma"})
        self.assertTrue(all(isinstance(v, bool) for v in obj.values()))

        code2, body2 = post_json(f"{self.base}/v1/chat/completions", {
            "model": "mock-model",
            "messages": [{"role": "user", "content": "Say hello"}],
            "max_tokens": 256,
            "chat_template_kwargs": {"enable_thinking": False},
        })
        self.assertEqual(code2, 200, body2)
        self.assertEqual(json.loads(body2)["choices"][0]["message"]["content"], self.prose)

    def test_length_truncation_returns_502(self):
        code, body = post_json(f"{self.base}/v1/chat/completions", {
            "model": "mock-model",
            "messages": [{"role": "user", "content": "Answer"}],
            "max_tokens": 3,
            "chat_template_kwargs": {"enable_thinking": False},
            "response_format": make_flags_rf("tri", ["alpha", "beta", "gamma"]),
        })
        self.assertEqual(code, 502, body)
        self.assertIn("structured_output_failed", body)

    def test_unsupported_schema_returns_400_stream_and_nonstream(self):
        bad_rf = {
            "type": "json_schema",
            "json_schema": {
                "name": "bad",
                "strict": True,
                "schema": {
                    "type": "object",
                    "properties": {"items": {"type": "array", "uniqueItems": True}},
                    "required": ["items"],
                },
            },
        }
        for stream in (False, True):
            code, body = post_json(f"{self.base}/v1/chat/completions", {
                "model": "mock-model",
                "messages": [{"role": "user", "content": "test"}],
                "max_tokens": 64,
                "stream": stream,
                "response_format": bad_rf,
            })
            self.assertEqual(code, 400, f"stream={stream} got {code}: {body}")

    def test_concurrent_request_isolation(self):
        specs = [
            ("a", ["k1", "k2"]),
            ("b", ["x1", "x2", "x3"]),
            (None, None),
            ("c", ["flag_a", "flag_b"]),
        ]

        def run_one(spec):
            name, keys = spec
            req = {
                "model": "mock-model",
                "messages": [{"role": "user", "content": f"req {name}"}],
                "max_tokens": 512,
                "chat_template_kwargs": {"enable_thinking": False},
            }
            if name is not None:
                req["response_format"] = make_flags_rf(name, keys)
            code, body = post_json(f"{self.base}/v1/chat/completions", req)
            return keys, code, body

        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
            results = list(ex.map(run_one, specs * 2))

        for keys, code, body in results:
            self.assertEqual(code, 200, body)
            content = json.loads(body)["choices"][0]["message"]["content"]
            if keys is None:
                self.assertEqual(content, self.prose)
            else:
                obj = json.loads(content)
                self.assertEqual(set(obj.keys()), set(keys))
                self.assertTrue(all(isinstance(v, bool) for v in obj.values()))


@unittest.skipUnless(C.available(), "llguidance is not installed")
class TestSubprocessEngineProtocol(unittest.TestCase):
    """Verify StrataEngine stdin/stdout protocol for GEN, GENI (vision), nospec=1, and MA abort recovery."""

    FAKE_ENGINE = r'''
import base64, sys
IM_END = 257

def b64_to_words(s):
    raw = base64.b64decode(s)
    return [int.from_bytes(raw[i:i+4], "little") for i in range(0, len(raw), 4)]

def allowed(words, v):
    w = v >> 5
    return w < len(words) and ((words[w] >> (v & 31)) & 1) == 1

batch_slots = sys.argv[sys.argv.index("--batch") + 1] if "--batch" in sys.argv else "0"
print(f"INFO logit_bias=1 context=4096 token_mask=2 batch_slots={batch_slots} engine=0.1.78", flush=True)
print("READY 4096 stop", flush=True)

for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    if line == "QUIT":
        break
    if line == "STOP":
        continue
    parts = line.split()
    cmd = parts[0]
    if cmd not in ("GEN", "GENI"):
        print(f"ERR unexpected {cmd}", flush=True)
        continue
    max_new = int(parts[1])
    idx = 2
    keys = {}
    while idx < len(parts) and "=" in parts[idx]:
        k, v = parts[idx].split("=", 1)
        keys[k] = v
        idx += 1
    if cmd == "GENI":
        emb_path = parts[idx]
        idx += 1
        assert emb_path.endswith(".sve"), f"bad emb_path {emb_path}"
    ids_str = parts[idx]
    assert all(tok.isdigit() for tok in ids_str.split(",")), f"bad ids {ids_str}"
    req_mask = keys.get("mask") == "1"
    req_nospec = keys.get("nospec") == "1"

    want = list(b'{"alpha":true,"beta":false,"gamma":false}') + [IM_END]
    if not req_mask:
        want = list(b'{"alpha":true}') + [IM_END]

    emitted = []
    pos = 0
    finish = "stop"
    while len(emitted) < max_new:
        if req_mask:
            drafts = [] if (req_nospec or pos >= len(want)) else [want[pos]]
            if drafts:
                print("MQ " + " ".join(str(d) for d in drafts), flush=True)
            else:
                print("MQ", flush=True)
            rep = sys.stdin.readline().strip()
            if rep == "MA":
                finish = "mask_error"
                print(f"mask abort: {len(emitted)} generated", file=sys.stderr, flush=True)
                break
            if rep.startswith("MKN "):
                toks = rep.split()
                nrows = int(toks[1])
                rows = [b64_to_words(toks[2 + i]) for i in range(nrows)]
            elif rep.startswith("MK "):
                rows = [b64_to_words(rep[3:])]
            else:
                rows = [None]
            w0 = rows[0]
            cand = want[pos] if pos < len(want) else IM_END
            if w0 is not None and not allowed(w0, cand):
                cand = next(v for v in range(300) if allowed(w0, v))
            print(f"T {cand}", flush=True)
            emitted.append(cand)
            pos += 1
            if cand == IM_END:
                break
        else:
            cand = want[pos] if pos < len(want) else IM_END
            print(f"T {cand}", flush=True)
            emitted.append(cand)
            pos += 1
            if cand == IM_END:
                break
    print(f"DONE {len(emitted)} 10 1.0 1.0 {finish} 0 0 0 0 0 0 0 0.0 10 0", flush=True)
'''

    def _spawn_fake(self, temp: str, extra_args: list[str], log: Path | None = None):
        script = Path(temp) / "fake_engine.py"
        script.write_text(self.FAKE_ENGINE, encoding="utf-8")
        real_popen = subprocess.Popen
        with mock.patch.object(
            server.subprocess,
            "Popen",
            lambda cmd, **kw: real_popen([sys.executable, str(script), *cmd[1:]], **kw),
        ):
            return StrataEngine("strata", extra_args, cwd=temp, log=str(log) if log is not None else None)

    def test_mask_abort_drains_and_next_requests_succeed(self):
        for args in ([], ["--batch", "2"]):
            with self.subTest(args=args), tempfile.TemporaryDirectory() as temp:
                log = Path(temp) / "engine.log"
                engine = self._spawn_fake(temp, args, log=log)
                self.assertEqual(engine.batch, 2 if args else 0)
                service = Service(engine, ByteTokenizer(), TEMPLATE, model_name="mock-model")
                httpd = serve(service, "localhost", 0)
                url = f"http://localhost:{httpd.server_address[1]}/v1/chat/completions"
                request = {
                    "model": "mock-model",
                    "messages": [{"role": "user", "content": "Answer"}],
                    "chat_template_kwargs": {"enable_thinking": False},
                    "max_tokens": 128,
                }
                constrained = dict(request, response_format=make_flags_rf("tri", ["alpha", "beta", "gamma"]))
                try:
                    with mock.patch.object(C, "masks_for_window", side_effect=RuntimeError("preview failed")):
                        code, body = post_json(url, constrained)
                        self.assertEqual(code, 502, body)
                        self.assertIn("native token masking failed", body)
                        self.assertIn("mask abort: 0 generated", log.read_text(encoding="utf-8"))

                        code, body = post_json(url, dict(constrained, stream=True))
                        self.assertEqual(code, 200, body)
                        self.assertIn('"code": "structured_output_failed"', body)
                        self.assertNotIn('"finish_reason": "stop"', body)

                    for payload, expected in (
                        (constrained, {"alpha": True, "beta": False, "gamma": False}),
                        (request, {"alpha": True}),
                    ):
                        code, body = post_json(url, payload)
                        self.assertEqual(code, 200, body)
                        choice = json.loads(body)["choices"][0]
                        self.assertEqual(json.loads(choice["message"]["content"]), expected)
                finally:
                    httpd.shutdown()
                    httpd.server_close()
                    engine.close()

    def test_geni_vision_and_nospec_protocol(self):
        with tempfile.TemporaryDirectory() as td:
            emb_path = Path(td) / "fake.sve"
            emb_path.write_bytes(b"SVE1")
            eng = self._spawn_fake(td, ["--vision"])
            try:
                self.assertTrue(eng.supports_mask)
                tok = ByteTokenizer()
                stop = set(tok.encode("<|im_end|>", parse_special=True) + tok.encode("<|endoftext|>", parse_special=True))
                vocab = C.Vocab(tok, stop)
                rf = make_flags_rf("tri", ["alpha", "beta", "gamma"])

                c1 = C.Constraint(vocab, C.validate_grammar(vocab, rf, False), armed=True)
                out1 = [t for t in eng.generate([1, 2, 3], 128, {C.KEY: c1}, threading.Event(), embeddings=str(emb_path)) if t is not None]
                text1 = tok.decode([t for t in out1 if t not in vocab.eos])
                self.assertEqual(json.loads(text1), {"alpha": True, "beta": False, "gamma": False})
                self.assertGreater(c1.masked, 0)

                with mock.patch.dict(os.environ, {"STRATA_MASK_DISABLE_SPEC": "1"}):
                    c2 = C.Constraint(vocab, C.validate_grammar(vocab, rf, False), armed=True)
                    out2 = [t for t in eng.generate([1, 2, 3], 128, {C.KEY: c2}, threading.Event(), embeddings=str(emb_path)) if t is not None]
                    text2 = tok.decode([t for t in out2 if t not in vocab.eos])
                    self.assertEqual(json.loads(text2), {"alpha": True, "beta": False, "gamma": False})

                out3 = [t for t in eng.generate([1, 2, 3], 128, {}, threading.Event(), embeddings=str(emb_path)) if t is not None]
                text3 = tok.decode([t for t in out3 if t not in vocab.eos])
                self.assertEqual(json.loads(text3), {"alpha": True})
            finally:
                eng.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
