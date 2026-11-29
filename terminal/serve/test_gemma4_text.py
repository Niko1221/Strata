"""serve/test_gemma4_text.py - Gemma 4 text profile: dialect, template, Service, native engine.

Covers plan Task 5.1-5.3 from the product side: the real `tokenizer.json`
(google/gemma-4-26B-A4B-it) behind serve/gemma4_dialect.py, the real
`tokenizer.chat_template` from the GGUF's metadata, and Service driving a
virtual native subprocess (a fake `strata-gemma4-metal` speaking the GEN
line protocol).  No real model, no skips: every fixture here is used.

    PYTHONPATH=terminal python -m pytest serve/test_gemma4_text.py -q
"""
from __future__ import annotations

import http.client
import json
import os
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

TERMINAL = Path(__file__).resolve().parents[1]
if str(TERMINAL) not in sys.path:
    sys.path.insert(0, str(TERMINAL))
if str(TERMINAL / "tools") not in sys.path:
    sys.path.insert(0, str(TERMINAL / "tools"))

from serve import gemma4_dialect  # noqa: E402
from serve.frontend import ChatTemplate  # noqa: E402
from serve.server import MockEngine, Service, serve  # noqa: E402

HF_TOKDIR = Path("/Volumes/Samsung980/hf-home/hub/models--google--gemma-4-26B-A4B-it"
                 "/snapshots/4d7ae4984b7db7de8f8457170b3f1a419ee76d52")
GGUF_GLOB = ("../Samsung980/hf-home/hub/models--unsloth--gemma-4-26B-A4B-it-GGUF"
             "/snapshots/*/gemma-4-26B-A4B-it-UD-Q4_K_S.gguf")
ASSETS = Path("/Volumes/Samsung970EVOPlus/dev-projects/strata-gemma4-assets")

SINGLE = [{"role": "user", "content": "Reply with just the integer: 7 + 5."}]
MULTI = [{"role": "user", "content": "What is 7 + 5? Answer with just the integer."},
         {"role": "assistant", "content": "12"},
         {"role": "user", "content": "And 12 + 1? Same format."}]

#: Rendered with the GGUF's own chat_template.jinja (bos_token="<bos>",
#: thinking off, tools=None).  Pinned: a template change must update these.
GOLDEN_SINGLE = ("<bos><|turn>user\nReply with just the integer: 7 + 5.<turn|>\n"
                 "<|turn>model\n<|channel>thought\n<channel|>")
GOLDEN_MULTI = ("<bos><|turn>user\nWhat is 7 + 5? Answer with just the integer.<turn|>\n"
                "<|turn>model\n12<turn|>\n<|turn>user\nAnd 12 + 1? Same format.<turn|>\n"
                "<|turn>model\n<|channel>thought\n<channel|>")

FAKE_ENGINE = r"""
import json, sys
def say(s):
    sys.stdout.write(s + "\n")
    sys.stdout.flush()
args = sys.argv[1:]
scripts = []
if "--script" in args:
    data = json.loads(open(args[args.index("--script") + 1], encoding="utf-8").read())
    scripts = data if data and isinstance(data[0], list) else [data]
say("READY 8192 stop")
n = 0
for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    if line.startswith("STOP"):
        continue
    if line.startswith("QUIT"):
        break
    if not line.startswith("GEN "):
        say("ERR bad line")
        continue
    parts = line.split()
    max_new = int(parts[1])
    prompt_n = len(parts[-1].split(","))
    cur = scripts[min(n, len(scripts) - 1)] if scripts else []
    n += 1
    sent = cur[:max_new]
    for t in sent:
        say(f"T {t}")
    say(f"DONE {len(sent)} {prompt_n} 10.0 5.0 length")
"""


def _gguf_path() -> Path:
    cands = sorted(Path(__file__).resolve().parents[1].glob(GGUF_GLOB))
    if not cands:
        raise AssertionError(f"the Gemma GGUF is missing ({GGUF_GLOB}); no skip: fetch it first")
    return cands[0]


def _template_text() -> str:
    sidecar = ASSETS / "tokenizer" / "chat_template.jinja"
    if sidecar.is_file():
        return sidecar.read_text(encoding="utf-8")
    from gguf_reader import GGUFFile
    got = GGUFFile(_gguf_path()).metadata.get("tokenizer.chat_template")
    if not got:
        raise AssertionError("the GGUF has no tokenizer.chat_template; no skip: fetch the pinned GGUF first")
    return got


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class Gemma4Fixtures(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not (HF_TOKDIR / "tokenizer.json").is_file():
            raise AssertionError(f"the real tokenizer.json is missing ({HF_TOKDIR}); no skip: fetch it first")
        cls.tmp = tempfile.TemporaryDirectory()
        cls.dir = Path(cls.tmp.name)
        (cls.dir / "chat_template.jinja").write_text(_template_text(), encoding="utf-8")
        cls.tok = gemma4_dialect.Gemma4Tokenizer(HF_TOKDIR)
        cls.template = ChatTemplate(cls.dir / "chat_template.jinja")
        assert cls.template._is_gemma4, "the fixture template is not detected as Gemma's"

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def service(self, script: str | list) -> Service:
        svc = Service(MockEngine(self.tok, script), self.tok, self.template,
                      model_name="gemma-4-26b-a4b-it")
        svc.model_arch = "gemma4"
        svc.set_family("gemma4")
        return svc


class TestGemma4Dialect(Gemma4Fixtures):
    def test_special_ids(self):
        self.assertEqual(self.tok.special_ids, {"bos": 2, "eos": 1, "pad": 0})

    def test_model_name_default(self):
        self.assertEqual(gemma4_dialect.default_model_name({}), "gemma-4-26b-a4b-it")
        self.assertEqual(gemma4_dialect.default_model_name({"arch": "gemma4"}), "gemma-4-26b-a4b-it")
        self.assertEqual(gemma4_dialect.default_model_name({"model_name": "custom"}), "custom")

    def test_control_tokens_cover_the_template_markers(self):
        controls = self.tok.control_tokens
        for marker in ("<bos>", "<eos>", "<pad>", "<|turn>", "<turn|>",
                       "<|think|>", "<|channel>", "<channel|>",
                       "<|tool_call>", "<tool_call|>", "<|tool_response>", "<tool_response|>"):
            self.assertIn(marker, controls, marker)

    def test_end_ids(self):
        self.assertEqual(gemma4_dialect.end_ids(self.tok), {1, 106})

    def test_round_trips(self):
        for text in ("Hello, world!", "Reply with just the integer: 7 + 5.",
                     "正體中文：你好世界！", "emoji split: \U0001F600 ok",
                     "a<turn|>b", "<bos> leading text"):
            ids = self.tok.encode(text, parse_special=True)
            self.assertEqual(self.tok.decode(ids), text, text)

    def test_no_specials_without_parse_special(self):
        ids = self.tok.encode("<turn|><bos> hi", parse_special=False)
        self.assertNotIn(1, ids)
        self.assertNotIn(2, ids)
        self.assertNotIn(106, ids)
        self.assertEqual(self.tok.decode(ids), "<turn|><bos> hi")

    def test_plain_spans_protect_user_markers(self):
        text = "say <turn|> out loud"
        ids = self.tok.encode(text, parse_special=True)
        self.assertIn(106, ids)
        start = text.index("<turn|>")
        plain = self.tok.encode(text, parse_special=True, plain=[(start, start + len("<turn|>"))])
        self.assertNotIn(106, plain)
        self.assertEqual(self.tok.decode(plain), text)

    def test_token_bytes_feed_the_incremental_decoder(self):
        import codecs
        ids = self.tok.encode("正體中文\U0001F600", parse_special=True)
        inc = codecs.getincrementaldecoder("utf-8")(errors="replace")
        out = "".join(inc.decode(self.tok.token_bytes(i)) for i in ids)
        self.assertEqual(out, "正體中文\U0001F600")

    def test_byte_fallback_token(self):
        raw = self.tok._tok
        bid = raw.token_to_id("<0xE4>")
        self.assertIsNotNone(bid)
        self.assertEqual(self.tok.token_bytes(bid), b"\xe4")


class TestGemma4Template(Gemma4Fixtures):
    def test_single_turn_golden(self):
        self.assertEqual(self.template.render(SINGLE, tools=None, add_generation_prompt=True),
                         GOLDEN_SINGLE)

    def test_multi_turn_golden(self):
        self.assertEqual(self.template.render(MULTI, tools=None, add_generation_prompt=True),
                         GOLDEN_MULTI)

    def test_bos_exactly_once(self):
        for msgs in (SINGLE, MULTI):
            rendered = self.template.render(msgs, tools=None, add_generation_prompt=True)
            self.assertEqual(rendered.count("<bos>"), 1)

    def test_ids_match_the_independent_tokenizer(self):
        from tokenizers import Tokenizer as _HFTokenizer
        raw = _HFTokenizer.from_file(str(HF_TOKDIR / "tokenizer.json"))
        for msgs in (SINGLE, MULTI):
            rendered = self.template.render(msgs, tools=None, add_generation_prompt=True)
            want = raw.encode(rendered, add_special_tokens=False).ids
            self.assertEqual(self.tok.encode(rendered, parse_special=True), want)
            ids = self.tok.encode(rendered, parse_special=True)
            self.assertEqual(ids[0], 2)
            self.assertEqual(ids.count(2), 1)
            self.assertEqual(ids.count(106), rendered.count("<turn|>"))
            self.assertEqual(self.tok.decode(ids), rendered)


class TestGemma4Service(Gemma4Fixtures):
    def test_encode_prompt_matches_golden_ids(self):
        svc = self.service("ok")
        from tokenizers import Tokenizer as _HFTokenizer
        raw = _HFTokenizer.from_file(str(HF_TOKDIR / "tokenizer.json"))
        ids = svc.encode_prompt(SINGLE, None, {})
        self.assertEqual(ids, raw.encode(GOLDEN_SINGLE, add_special_tokens=False).ids)
        self.assertEqual(ids[0], 2)

    def test_user_marker_is_text(self):
        svc = self.service("ok")
        marked = [{"role": "user", "content": "quote <turn|> exactly"}]
        ids = svc.encode_prompt(marked, None, {})
        rendered = self.template.render(marked, tools=None, add_generation_prompt=True)
        self.assertEqual(self.tok.decode(ids), rendered)
        # the template's own turn end stays special (one 106); the quoted
        # marker adds none of its own
        self.assertEqual(ids.count(106), 1)
        plain_msgs = [{"role": "user", "content": "quote exactly"}]
        base = svc.encode_prompt(plain_msgs, None, {})
        self.assertEqual(ids.count(106), base.count(106))

    def test_thinking_is_off(self):
        svc = self.service("ok")
        ids, thinking, _ = svc.prepare(SINGLE, None, {}, 64)
        self.assertFalse(thinking)
        self.assertEqual(ids[0], 2)

    def test_refusals(self):
        svc = self.service("ok")
        img = [{"role": "user", "content": [{"type": "text", "text": "see"},
                                            {"type": "image", "source": "http://x/y.png"}]}]
        with self.assertRaises(ValueError):
            svc.prepare(img, None, {}, 16)
        tools = [{"name": "get_weather", "description": "d",
                  "parameters": {"type": "object", "properties": {}}}]
        with self.assertRaises(ValueError):
            svc.prepare(SINGLE, tools, {}, 16)
        for kwargs in ({"reasoning_effort": "low"}, {"enable_thinking": True}):
            with self.assertRaises(ValueError):
                svc.prepare(SINGLE, None, dict(kwargs), 16)
        with self.assertRaises(ValueError):
            svc.prepare(SINGLE, None, {}, 16, req={"response_format": {"type": "json_object"}})
        with self.assertRaises(ValueError):
            svc.prepare(SINGLE, None, {}, 16, req={"reasoning_budget_tokens": 64})

    def test_stop_ids_end_the_reply(self):
        script = ("The integer is 12.<turn|>trailing text that must never show")
        svc = self.service([script])
        ids, thinking, max_new = svc.prepare(SINGLE, None, {}, 64)
        self.assertFalse(thinking)
        texts, done = [], None
        for kind, item in svc.run(ids, thinking, None, max_new, {}, threading.Event()):
            if kind == "event" and item.kind == "content":
                texts.append(item.text)
            elif kind == "done":
                done = item
        self.assertEqual("".join(texts), "The integer is 12.")
        self.assertEqual(done["finish"], "stop")

    def test_no_qwen_recovery_on_code_blocks(self):
        script = ("Use <think> tags in code like `<think>` and calls like "
                  "<tool_call><function=f><parameter=x>1</parameter></function></tool_call> "
                  "as plain text.<turn|>")
        svc = self.service([script])
        ids, thinking, max_new = svc.prepare(SINGLE, None, {}, 128)
        texts = []
        for kind, item in svc.run(ids, thinking, None, max_new, {}, threading.Event()):
            if kind == "event" and item.kind == "content":
                texts.append(item.text)
        self.assertEqual("".join(texts), script[:script.index("<turn|>")])

    def test_streaming_matches_non_streaming_over_http(self):
        script = "正體中文：`print(7 + 5)` → 12<turn|>"
        svc = self.service([script])
        httpd = serve(svc, port=0)
        try:
            base = f"http://127.0.0.1:{httpd.server_address[1]}"

            def post(body):
                req = http.client.HTTPConnection("127.0.0.1", httpd.server_address[1], timeout=30)
                req.request("POST", "/v1/chat/completions", json.dumps(body),
                            {"Content-Type": "application/json"})
                r = req.getresponse()
                data = r.read().decode("utf-8")
                req.close()
                return r.status, data

            body = {"model": "gemma-4-26b-a4b-it",
                    "messages": [{"role": "user", "content": "Reply with just the integer: 7 + 5."}],
                    "max_tokens": 32}
            status, data = post(body)
            self.assertEqual(status, 200, data[-500:])
            plain = json.loads(data)["choices"][0]["message"]["content"]
            status, data = post({**body, "stream": True})
            self.assertEqual(status, 200, data[-500:])
            chunks = []
            for line in data.splitlines():
                if line.startswith("data: ") and line != "data: [DONE]":
                    delta = json.loads(line[6:])["choices"][0]["delta"]
                    chunks.append(delta.get("content", ""))
            self.assertIn("[DONE]", data)
            self.assertEqual("".join(chunks), plain)
            self.assertEqual(plain, "正體中文：`print(7 + 5)` → 12")
            self.assertNotIn("<turn|>", plain)
            self.assertNotIn("<bos>", plain)
        finally:
            httpd.shutdown()
            httpd.server_close()

    def test_http_refusals_are_400(self):
        svc = self.service(["ok<turn|>"])
        httpd = serve(svc, port=0)
        try:
            def post(body):
                req = http.client.HTTPConnection("127.0.0.1", httpd.server_address[1], timeout=30)
                req.request("POST", "/v1/chat/completions", json.dumps(body),
                            {"Content-Type": "application/json"})
                r = req.getresponse()
                data = r.read().decode("utf-8")
                req.close()
                return r.status, data

            base = {"model": "gemma-4-26b-a4b-it",
                    "messages": [{"role": "user", "content": "hi"}]}
            status, data = post({**base, "reasoning_effort": "low"})
            self.assertEqual(status, 400, data[-300:])
            status, data = post({**base, "response_format": {"type": "json_object"}})
            self.assertEqual(status, 400, data[-300:])
        finally:
            httpd.shutdown()
            httpd.server_close()


class TestGemma4NativeSubprocess(Gemma4Fixtures):
    """Service driven by a virtual native engine subprocess (the GEN protocol)."""

    def test_stop_ids_end_a_native_reply(self):
        from serve.server import StrataEngine
        fake = self.dir / "fake_gemma4_engine.py"
        fake.write_text(FAKE_ENGINE, encoding="utf-8")
        launcher = self.dir / "strata-gemma4-test"
        launcher.write_text(f"#!{sys.executable}\nimport runpy, sys\n"
                            f"runpy.run_path({str(fake)!r}, run_name='__main__')\n",
                            encoding="utf-8")
        launcher.chmod(0o700)
        script_path = self.dir / "script.json"
        answer = self.tok.encode("12", parse_special=True)
        hidden = self.tok.encode("trailing text", parse_special=True)
        script_path.write_text(json.dumps([answer + [106] + hidden]), encoding="utf-8")
        env = dict(os.environ, STRATA_KEEP_LEFTOVERS="1")
        engine = StrataEngine(str(launcher),
                              ["--native", "model.gguf",
                               "--max-context", "8192",
                               "--script", str(script_path)],
                              cwd=str(self.dir), log=None, env=env)
        try:
            self.assertTrue(engine.alive())
            svc = Service(engine, self.tok, self.template, model_name="gemma-4-26b-a4b-it")
            svc.model_arch = "gemma4"
            svc.set_family("gemma4")
            self.assertIn(1, svc.stop_ids)
            self.assertIn(106, svc.stop_ids)
            ids, thinking, max_new = svc.prepare(SINGLE, None, {}, 16)
            self.assertFalse(thinking)
            texts, done = [], None
            for kind, item in svc.run(ids, thinking, None, max_new, {}, threading.Event()):
                if kind == "event" and item.kind == "content":
                    texts.append(item.text)
                elif kind == "done":
                    done = item
            self.assertEqual("".join(texts), "12")
            self.assertEqual(done["finish"], "stop")
        finally:
            try:
                engine.close()
            except Exception:  # noqa: BLE001 - a test teardown never fails the test
                pass
            time.sleep(0.2)


if __name__ == "__main__":
    unittest.main()
