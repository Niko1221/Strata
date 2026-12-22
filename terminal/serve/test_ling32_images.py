"""Picture input of Ling-3.2-Air through serve (L32-VISION's engine, the form of Hy4's): OpenAI image_url (data URL, http URL), Anthropic image blocks and the Responses input_image become
FILES the engine reads (`image=<path>` keys on the GEN line, one <|image_pad|> id per picture, the engine expands it); usage counts the expanded tokens; the files are gone after the
request; an engine that was not started with the Vision shard answers a plain 400; the options the launcher wrote reach the engine only when it says images=1.

The engine here is tools/ling32_mock_engine.py (it speaks the IMG / ERR image lines of the agreed form); the real fixture engine once L32-VISION's serve change lands: the z440 smoke
(phaseA-tests/ling32/P5-TERM-RESULTS.md).

    python -m pytest serve/test_ling32_images.py
"""
from __future__ import annotations

import base64
import functools
import http.server
import json
import os
import sys
import tempfile
import threading
import time
import unittest
import urllib.parse
from pathlib import Path

TERMINAL = Path(__file__).resolve().parents[1]
if str(TERMINAL) not in sys.path:
    sys.path.insert(0, str(TERMINAL))

from serve.test_ling32_serve_e2e import Harness, ROLE_END, get_json, post_error, post_json, post_sse  # noqa: E402
from serve.test_inkling_serve_e2e import _make_png_bytes  # noqa: E402

REPLY = "I see a picture." + ROLE_END
IMAGE_TOKENS = 196              # the mock's default: the 448x448 picture
CAPS = {"LING32_MOCK_CAPS": "images=1"}


def vision_harness(td, **kw):
    vis = Path(td) / "Ling-3.2-Air-Vision.strata"
    vis.write_bytes(b"STRATA\x00\x01")
    return Harness(Path(td), kw.pop("scripts", [REPLY] * 4), env={**CAPS, **kw.pop("env", {})}, extra_args=["--vision", str(vis), *kw.pop("extra", [])], **kw)


def png_b64() -> str:
    return base64.b64encode(_make_png_bytes()).decode("ascii")


def content(b64: str, text: str = "What is this?") -> list:
    return [{"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}}, {"type": "text", "text": text}]


def sent_ids(h, n=-1) -> list[int]:
    return [int(x) for x in h.record_path.read_text(encoding="utf-8").splitlines()[n].split()[-1].split(",")]


def image_keys(h, n=-1) -> list[str]:
    return [w[len("image="):] for w in h.record_path.read_text(encoding="utf-8").splitlines()[n].split() if w.startswith("image=")]


class OpenAIPictures(unittest.TestCase):
    def test_a_data_url_becomes_a_file_one_pad_and_a_counted_picture(self):
        with tempfile.TemporaryDirectory() as td, vision_harness(td) as h:
            info = get_json(h.base + "/v1/status")["ling32"]
            self.assertTrue(info["images"])                                      # INFO said images=1
            r = post_json(f"{h.base}/v1/chat/completions", {"model": "ling-3.2-air", "max_tokens": 16, "messages": [{"role": "user", "content": content(png_b64())}]})
            self.assertEqual(r["choices"][0]["message"]["content"], "I see a picture.")
            ids = sent_ids(h)
            self.assertEqual(ids.count(h.ids["<|image_pad|>"]), 1)                # ONE placeholder: the engine expands it
            at = ids.index(h.ids["<|image_pad|>"])
            self.assertEqual((ids[at - 1], ids[at + 1]), (h.ids["<|vision_start|>"], h.ids["<|vision_end|>"]))       # the template's own wrapper
            keys = image_keys(h)
            self.assertEqual(len(keys), 1)
            path = urllib.parse.unquote(keys[0])
            self.assertTrue(path.endswith(".png"))
            self.assertEqual(r["usage"]["prompt_tokens"], len(ids) + IMAGE_TOKENS)       # the pad becomes 196 ids and the processor's newline follows <|vision_end|>
            self.assertEqual(r["usage"]["total_tokens"], r["usage"]["prompt_tokens"] + r["usage"]["completion_tokens"])

    def test_the_file_is_gone_after_the_request(self):
        with tempfile.TemporaryDirectory() as td, vision_harness(td) as h:
            post_json(f"{h.base}/v1/chat/completions", {"max_tokens": 8, "messages": [{"role": "user", "content": content(png_b64())}]})
            path = Path(urllib.parse.unquote(image_keys(h)[0]))
            deadline = time.monotonic() + 10.0                                   # the handler deletes it just after the reply is sent
            while path.exists() and time.monotonic() < deadline:
                time.sleep(0.01)
            self.assertFalse(path.exists(), "the picture file of a finished request is deleted")

    def test_two_pictures_keep_their_order_and_a_text_request_has_no_key(self):
        with tempfile.TemporaryDirectory() as td, vision_harness(td) as h:
            b64 = png_b64()
            other = base64.b64encode(_make_png_bytes() + b"\x00").decode("ascii")       # a different file name (the name carries the content's hash)
            r = post_json(f"{h.base}/v1/chat/completions", {"max_tokens": 8, "messages": [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}}, {"type": "text", "text": "first"},
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{other}"}}, {"type": "text", "text": "second"}]}]})
            ids = sent_ids(h)
            self.assertEqual(ids.count(h.ids["<|image_pad|>"]), 2)
            self.assertEqual(len(image_keys(h)), 2)
            self.assertEqual(r["usage"]["prompt_tokens"], len(ids) + 2 * IMAGE_TOKENS)
            post_json(f"{h.base}/v1/chat/completions", {"max_tokens": 8, "messages": [{"role": "user", "content": "hello"}]})
            self.assertEqual(image_keys(h), [])
            self.assertNotIn(h.ids["<|image_pad|>"], sent_ids(h))

    def test_streaming_works_with_a_picture(self):
        with tempfile.TemporaryDirectory() as td, vision_harness(td) as h:
            events = post_sse(f"{h.base}/v1/chat/completions", {"max_tokens": 16, "messages": [{"role": "user", "content": content(png_b64())}], "stream_options": {"include_usage": True}})
            text = "".join((e["choices"][0]["delta"].get("content") or "") for e in events if e.get("choices"))
            self.assertEqual(text, "I see a picture.")
            self.assertEqual(len(image_keys(h)), 1)
            usage = [e["usage"] for e in events if e.get("usage")]
            self.assertTrue(usage and usage[-1]["prompt_tokens"] >= IMAGE_TOKENS)

    def test_a_picture_with_thinking_on_and_tools_still_renders(self):
        tools = [{"type": "function", "function": {"name": "look", "description": "look", "parameters": {"type": "object", "properties": {}}}}]
        with tempfile.TemporaryDirectory() as td, vision_harness(td) as h:
            post_json(f"{h.base}/v1/chat/completions", {"max_tokens": 8, "reasoning_effort": "high", "tools": tools, "messages": [{"role": "user", "content": content(png_b64())}]})
            head, prompt = h.gens()[0]
            self.assertIn("<|vision_start|><|image_pad|><|vision_end|>", prompt)
            self.assertIn("<tools>", prompt)
            self.assertTrue(prompt.endswith("<think>"))

    def test_an_http_url_is_fetched(self):
        png = _make_png_bytes()

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                self.send_response(200)
                self.send_header("Content-Type", "image/png")
                self.send_header("Content-Length", str(len(png)))
                self.end_headers()
                self.wfile.write(png)

            def log_message(self, *a):
                pass
        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        try:
            url = f"http://127.0.0.1:{srv.server_address[1]}/cat.png"
            with tempfile.TemporaryDirectory() as td, vision_harness(td) as h:
                body = {"max_tokens": 8, "messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": url}}, {"type": "text", "text": "x"}]}]}
                r = post_json(f"{h.base}/v1/chat/completions", body)
                self.assertEqual(len(image_keys(h)), 1)
                self.assertGreaterEqual(r["usage"]["prompt_tokens"], IMAGE_TOKENS)
        finally:
            srv.shutdown()


class OtherDialects(unittest.TestCase):
    def test_anthropic_image_block(self):
        with tempfile.TemporaryDirectory() as td, vision_harness(td) as h:
            r = post_json(f"{h.base}/v1/messages", {"model": "ling-3.2-air", "max_tokens": 16, "messages": [{"role": "user", "content": [
                {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": png_b64()}}, {"type": "text", "text": "What is this?"}]}]})
            u = r["usage"]
            total = u["input_tokens"] + u.get("cache_creation_input_tokens", 0) + u.get("cache_read_input_tokens", 0)
            self.assertEqual(total, len(sent_ids(h)) + IMAGE_TOKENS)
            self.assertEqual(len(image_keys(h)), 1)
            self.assertEqual(r["content"][0]["text"], "I see a picture.")

    def test_responses_input_image(self):
        with tempfile.TemporaryDirectory() as td, vision_harness(td) as h:
            r = post_json(f"{h.base}/v1/responses", {"model": "ling-3.2-air", "max_output_tokens": 16, "input": [{"role": "user", "content": [
                {"type": "input_image", "image_url": f"data:image/png;base64,{png_b64()}"}, {"type": "input_text", "text": "What is this?"}]}]})
            self.assertEqual(r["usage"]["input_tokens"], len(sent_ids(h)) + IMAGE_TOKENS)
            self.assertEqual(len(image_keys(h)), 1)


class WithoutThePictureReader(unittest.TestCase):
    def test_an_engine_without_the_vision_shard_says_so_in_a_400(self):
        with tempfile.TemporaryDirectory() as td, Harness(Path(td), [REPLY]) as h:               # no --vision, no images=1
            self.assertFalse(get_json(h.base + "/v1/status")["ling32"]["images"])
            code, body = post_error(f"{h.base}/v1/chat/completions", {"max_tokens": 8, "messages": [{"role": "user", "content": content(png_b64())}]})
            self.assertEqual(code, 400)
            self.assertIn("does not read images", json.dumps(body))
            self.assertEqual(h.record_path.exists() and h.record_path.read_text(encoding="utf-8"), "" if h.record_path.exists() else False)    # nothing reached the engine

    def test_the_vision_option_is_taken_out_when_the_engine_cannot_read_pictures(self):
        from serve import ling32_kind
        with tempfile.TemporaryDirectory() as td:
            mock = TERMINAL / "tools" / "ling32_mock_engine.py"
            exe = Path(td) / ("strata-ling32.bat" if os.name == "nt" else "strata-ling32")
            exe.write_text(f'@echo off\r\n"{sys.executable}" "{mock}" %*\r\n' if os.name == "nt" else f'#!/bin/sh\nexec "{sys.executable}" "{mock}" "$@"\n', encoding="utf-8")
            exe.chmod(0o755)
            model = Path(td) / "Ling-3.2-Air-SQ-96.strata"
            model.write_bytes(b"STRATA\x00\x01")
            cfg = {"arch": "ling32", "args": ["--model", str(model), "--ctx", "8192", "--vision", str(Path(td) / "Ling-3.2-Air-Vision.strata"), "--vision-device", "gpu", "--tier", "hybrid"]}
            old = dict(os.environ)
            try:
                os.environ.pop("LING32_MOCK_CAPS", None)
                ling32_kind._PROBES.clear()
                args = ling32_kind.engine_args(cfg, str(exe), announce=False)
                self.assertNotIn("--vision", args)
                self.assertNotIn("--vision-device", args)
                self.assertEqual(args[args.index("--tier") + 1], "hybrid")             # the rest is untouched
                os.environ["LING32_MOCK_CAPS"] = "images=1"
                ling32_kind._PROBES.clear()
                kept = ling32_kind.engine_args(cfg, str(exe), announce=False)
                self.assertIn("--vision", kept)
                self.assertEqual(kept[kept.index("--vision-device") + 1], "gpu")
            finally:
                os.environ.clear()
                os.environ.update(old)
                ling32_kind._PROBES.clear()


class EngineErrors(unittest.TestCase):
    def test_an_engine_error_about_a_picture_is_a_plain_error_and_the_next_request_works(self):
        with tempfile.TemporaryDirectory() as td, vision_harness(td, env={"LING32_MOCK_PAD_ID": "1"}) as h:     # a pad id the template never writes: the engine counts 0 pads for 1 file
            try:
                post_json(f"{h.base}/v1/chat/completions", {"max_tokens": 8, "messages": [{"role": "user", "content": content(png_b64())}]})
                self.fail("the engine's ERR image was swallowed")
            except Exception as e:
                self.assertIn("HTTP Error", str(e))
            r = post_json(f"{h.base}/v1/chat/completions", {"max_tokens": 32, "messages": [{"role": "user", "content": "hello"}]})      # the engine stayed up
            self.assertEqual(r["choices"][0]["message"]["content"], "I see a picture.")


class Helpers(unittest.TestCase):
    def test_path_encoding(self):
        from serve import ling32_kind
        self.assertEqual(ling32_kind.encode_path("C:/a b/c%d.png"), "C:/a%20b/c%25d.png")

    def test_stats_view_says_whether_pictures_are_read(self):
        from serve import ling32_kind
        v = ling32_kind.stats_view({"tier": "A", "images": 1, "vision": "gpu"}, {}, {})
        self.assertEqual((v["images"], v["vision"]), (True, "gpu"))
        self.assertIs(ling32_kind.stats_view({"images": 0}, {}, {})["images"], False)
        self.assertIsNone(ling32_kind.stats_view({}, {}, {})["images"])


if __name__ == "__main__":
    unittest.main()
