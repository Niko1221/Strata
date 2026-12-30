"""Host tests for MiniCPM-o prompts. No weights, downloads or device needed."""
from __future__ import annotations

import base64
import http.client
import io
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest import mock
import wave

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

try:
    import numpy as np
    from PIL import Image
except ImportError as exc:
    raise unittest.SkipTest("MiniCPM-o preprocessing needs NumPy and Pillow") from exc

import minicpmo_media as mm  # noqa: E402


def pcm(samples, rate=16000):
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wav:
        wav.setparams((2, 2, rate, 0, "NONE", "NONE"))
        wav.writeframes(samples.astype("<i2").tobytes())
    buf.seek(0)
    return buf


class MediaTests(unittest.TestCase):
    def test_patch_order(self):
        buf = io.BytesIO()
        im = Image.new("RGB", (448, 448), "blue")
        im.paste("red", (14, 0, 28, 14))
        im.save(buf, format="PNG")
        (b,), columns = mm.image_blocks(buf, 9)
        self.assertEqual((b.height, b.width, columns, b.tokens), (32, 32, 0, 64))
        self.assertEqual(b.values.shape, (1024, 588))
        np.testing.assert_array_equal(b.values[:2, ::196], [[-1, -1, 1], [1, -1, -1]])
        self.assertEqual(mm.image_text(0, [b], 0).count("<unk>"), 64)

    def test_slice_geometry(self):
        self.assertEqual(mm.grid(1024, 1024, 9), (3, 2))
        self.assertEqual(mm.grid(450, 450, 1), (0, 0))
        with self.assertRaises(ValueError):
            mm.grid(100, 100, 0)
        with self.assertRaises(ValueError):
            mm.patch_shape(200000, 1)

    def test_audio_lengths(self):
        stereo = np.tile([200, -100], (3201, 1))
        f = mm.read_pcm(pcm(stereo))
        np.testing.assert_array_equal(f, np.full(3201, 50 / 32768))
        b = mm.speech(f, np.zeros((80, 201), np.float32))
        self.assertEqual((b.height, b.width, b.tokens), (21, 80, 2))
        np.testing.assert_allclose(b.values, -1.5, rtol=1e-6)
        self.assertEqual(b.placeholder(), "<|audio_start|><unk><unk><|audio_end|>")
        with self.assertRaises(ValueError):
            mm.speech(np.zeros(100), np.zeros((80, 201)))
        with self.assertRaises(ValueError):
            mm.read_pcm(pcm(stereo, 100))

    def test_mel_panels(self):
        rng = np.random.default_rng(55)
        filters = rng.random((80, 201), dtype=np.float32)
        for frames in (9, 31, 32, 63, 64, 65, 95, 96, 127, 128, 129, 191, 192, 193, 3000):
            with self.subTest(frames=frames):
                power = rng.random((frames, 201), dtype=np.float32)
                np.testing.assert_allclose(mm._mel_power(power, filters), power @ filters.T, rtol=3e-6)

    def test_clip_boundaries(self):
        for frames in [9, 10, 11, 313, 2999, 3000]:
            block = mm.speech(np.zeros(frames * 160, dtype=np.float32), np.zeros((80, 201), np.float32))
            self.assertEqual(block.values.shape, (frames, 80))
            self.assertEqual(block.tokens, (frames + 1) // 10)
        with self.assertRaises(ValueError):
            mm.speech(np.zeros(480001), np.zeros((80, 201)))

    def test_canvas_and_next_position(self):
        b = mm.Block(mm.IMAGE, 8, 8, np.empty((0,)))
        ids = [7, 8, 248078, *([mm.UNK] * 4), 248079, 99]
        mm.locate(ids, [b])
        pos = mm.positions(ids, [([b], 0)])
        self.assertEqual(b.start, 3)
        np.testing.assert_array_equal(pos, [
            [0, 0, 0], [1, 1, 1], [2, 1, 1], [2, 2, 2], [2, 2, 3], [2, 3, 2],
            [2, 3, 3], [2, 4, 4], [5, 5, 5], [6, 6, 6],
        ])
        with self.assertRaises(ValueError):
            mm.locate(ids[:5] + [0] + ids[6:], [b])

    def test_tiled_canvas(self):
        def part(kind):
            return mm.Block(kind, 8, 8, np.empty((0,)))
        blocks = [part(mm.IMAGE)] + [part(mm.SLICE) for _ in range(4)]
        ids = [22, 248078] + [mm.UNK] * 4 + [248079]
        for i in range(4):
            if i == 2:
                ids.append(198)
            ids += [248088] + [mm.UNK] * 4 + [248089]
        mm.locate(ids, blocks)
        pos = mm.positions(ids, [(blocks, 2)])
        np.testing.assert_array_equal(pos[2:6], [[1, 1, 1], [1, 1, 4], [1, 4, 1], [1, 4, 4]])
        np.testing.assert_array_equal(pos[ids.index(198)], [1, 2, 5])
        np.testing.assert_array_equal(pos[blocks[4].start], [1, 3, 3])
        np.testing.assert_array_equal(pos[-1], [6, 6, 6])

    def test_interleaved_file(self):
        sound = mm.Block(mm.SOUND, 19, 80, np.zeros((19, 80)))
        image = mm.Block(mm.IMAGE, 4, 4, np.zeros((16, 588)))
        ids = [248070, mm.UNK, mm.UNK, 248071, 248078, mm.UNK, 248079]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "request.mco"
            mm.save(path, ids, [([image], 0)], [sound], [sound, image])
            buf = path.read_bytes()
        self.assertEqual(struct.unpack_from("<4sII", buf), (b"MCO1", 7, 2))
        self.assertEqual(struct.unpack_from("<IIII", buf, 12 + 8 * 12), (mm.SOUND, 1, 19, 80))
        self.assertEqual(struct.unpack_from("<IIII", buf, 12 + 8 * 12 + 16 + 19 * 80 * 4), (mm.IMAGE, 5, 4, 4))

    def test_chat_no_media(self):
        req = {"messages": [{"role": "user", "content": "hello"}]}
        result, writer = mm.prepare_chat(req, [])
        self.assertIs(result, req)
        self.assertIsNone(writer)

    def test_chat_validation(self):
        for part in (
            {"type": "image_url", "image_url": {"url": "file:///invalid"}},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,???"}},
            {"type": "input_audio", "input_audio": {"format": "mp3", "data": "a"}},
        ):
            with self.assertRaises(ValueError):
                mm.prepare_chat({"messages": [{"role": "user", "content": [part]}]}, ["--vision", "v", "--audio", "a"])

    def test_media_markers_are_request_local(self):
        example = {"first": "<image>", "last": "<|audio_start|>"}
        media = mm.ChatMedia(example, [], [], [])
        self.assertEqual(media.expand("one first two last"), "one <image> two <|audio_start|>")
        for value in ("last first", "first first last", "first"):
            with self.assertRaises(ValueError):
                media.expand(value)

    def test_chat_write_cleanup(self):
        raw = pcm(np.zeros((1599, 2))).read()
        part = {"type": "input_audio", "input_audio": {"format": "wav", "data": base64.b64encode(raw).decode()}}
        req = {"messages": [{"role": "user", "content": [part, {"type": "text", "text": "What?"}]}]}
        with mock.patch.object(mm, "mel_filters", return_value=np.zeros((80, 201))):
            processed, media = mm.prepare_chat(req, ["--audio", "a"])
        prompt = processed["messages"][0]["content"]
        self.assertNotIn("<|audio_start|>", prompt)
        with self.assertRaises(ValueError):
            media.expand(prompt + prompt)
        self.assertEqual(media.expand(prompt), "<|audio_start|><unk><|audio_end|>\nWhat?")
        self.assertIs(req["messages"][0]["content"][0], part)
        with tempfile.TemporaryDirectory() as root, mock.patch.object(tempfile, "tempdir", root):
            with self.assertRaises(ValueError):
                media.write([1])
            self.assertEqual(list(Path(root).iterdir()), [])
            output = media.write([248070, mm.UNK, 248071])
            self.assertEqual(output.read_bytes()[:4], b"MCO1")
            output.unlink()


class PromptTests(unittest.TestCase):
    def setUp(self):
        from minicpmo import ChatTemplate, Tokenizer
        from strata_tokenizer import BYTE_TO_UNICODE

        # Exercise the real template and tokenizer with just byte and control tokens.
        special = ["<image>", "</image>", "<|audio_start|>", "<|audio_end|>", "<unk>", "<|im_end|>"]
        self.tok = Tokenizer(list(BYTE_TO_UNICODE.values()) + special, [], [1] * 256 + [3] * len(special))
        self.tags = {mm.IMAGE: (256, 257), mm.SOUND: (258, 259)}
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        path = Path(folder.name) / "template.jinja"
        path.write_text("{% if tools %}tools available\n{% endif %}"
                        "{% for m in messages %}{{ m.content }}\n{% endfor %}", encoding="utf-8")
        self.template = ChatTemplate(path)

    def test_cli_literals_and_media_order(self):
        from minicpmo import render

        system = "The <image> tag marks the picture."
        question = "Explain <|audio_start|>, <unk> and <image>."
        self.assertTrue(all(i < 256 for i in render(self.template, self.tok, question, system)))
        picture = mm.Block(mm.IMAGE, 4, 4, np.empty(0))
        audio = mm.Block(mm.SOUND, 10, 80, np.empty(0))
        for order in ([picture, audio], [audio, picture]):
            ids = render(self.template, self.tok, question, system, [b.placeholder() for b in order])
            with mock.patch.object(mm, "START_END", self.tags), mock.patch.object(mm, "UNK", 260):
                mm.locate(ids, order)
            self.assertLess(order[0].start, order[1].start)
            self.assertEqual([i for i in ids if i >= 256],
                             [i for b in order for i in (self.tags[b.kind][0], 260, self.tags[b.kind][1])])

    def test_metrics_report_the_loaded_companion(self):
        from serve import server

        engine = server.MockEngine(self.tok, "ok")
        engine.info = {"drafting": "off"}
        svc = server.Service(engine, self.tok, self.template)
        svc.model_arch = "minicpmo55"
        svc.minicpmo_args = ["--vision", "vision.gguf"]
        for args, expected in (([], "off"), (["--dspark", "draft.safetensors"], "dspark")):
            engine.spawn = ("strata-minicpmo", svc.minicpmo_args + args)
            self.assertEqual(svc.metrics()["engine"]["drafting"], expected)

    def test_cautious_restart_uses_model_architecture(self):
        from serve import server

        svc = server.Service(server.MockEngine(self.tok, "ok"), self.tok, self.template)
        svc.model_arch = "minicpmo55"
        core = ["--model", "m.gguf", "--ctx", "33792", "--chunk", "4096"]
        media = ["--vision", "v.gguf", "--audio", "a.gguf"]
        for draft in ([], ["--dspark", "draft"], ["--dspark", "draft", "--spec", "6"]):
            with self.subTest(draft=draft):
                svc.minicpmo_args = core + draft + media
                svc.engine = server.StrataEngine("custom-name", svc.minicpmo_args, lazy=True)
                original = svc.engine.spawn
                svc._apply_cautious_fallback(1, archs=["bmg-g31"])
                self.assertEqual(svc.engine.spawn, original)
                for deaths in (2, 3):
                    svc._apply_cautious_fallback(deaths, archs=["bmg-g31"])
                    self.assertEqual(svc.engine.spawn, ("custom-name", core + media, *original[2:]))
                    self.assertEqual(svc.metrics()["engine"]["drafting"], "off")

    def _chat_server(self):
        from serve import server

        engine = server.MockEngine(self.tok, "ok")
        svc = server.Service(engine, self.tok, self.template, sampling_defaults={"seed": 42, "top_p": 0.95})
        svc.model_arch = "minicpmo55"
        svc.minicpmo_args = ["--vision", "v", "--audio", "a"]
        httpd = server.serve(svc, port=0)
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)

        def post(body, path="/v1/chat/completions", expected=200):
            conn = http.client.HTTPConnection("127.0.0.1", httpd.server_port, timeout=10)
            try:
                conn.request("POST", path, json.dumps(body), {"Content-Type": "application/json"})
                response = conn.getresponse()
                text = response.read().decode()
                self.assertEqual(response.status, expected, text)
                if expected == 200 and path.endswith("/completions") and body.get("stream"):
                    self.assertIn("data: [DONE]", text)
                    self.assertNotIn('"error"', text)
                    return
                self.assertEqual(response.headers.get_content_type(), "application/json")
                return json.loads(text)
            finally:
                conn.close()

        return svc, engine, post

    def test_disabled_tools_stay_hidden_during_prompt_retries(self):
        from serve import server

        svc, engine, post = self._chat_server()
        svc.codex_compaction_cache = True
        function = {"name": "lookup", "parameters": {"type": "object", "properties": {}}}
        with mock.patch.object(server.responses_api, "prompt_tools", side_effect=AssertionError("cached tools")), \
                mock.patch.object(svc, "prepare", wraps=svc.prepare) as prepare:
            post({"model": "m", "input": "Hi", "max_output_tokens": 8, "tool_choice": "none",
                  "tools": [{"type": "function", **function}]}, "/v1/responses")
            self.assertIsNone(prepare.call_args.args[1])

        # Unrequested thinking near the context limit causes a second render.
        engine.max_context = 32768
        body = {"model": "m", "messages": [{"role": "user", "content": "Hi"}],
                "max_tokens": 8, "tool_choice": {"type": "none"},
                "tools": [{"name": "lookup", "input_schema": function["parameters"]}]}
        with mock.patch.object(svc, "prepare", side_effect=[([1] * 30000, True, 8), ([2], False, 8)]) as prepare:
            post(body, "/v1/messages")
            self.assertEqual([call.args[1] for call in prepare.call_args_list], [None, None])
        count = post(body, "/v1/messages/count_tokens")
        self.assertEqual(count, post({**body, "tools": []}, "/v1/messages/count_tokens"))

    def test_media_is_cleaned_up_on_completion_cancellation_and_failure(self):
        from serve import server

        _, engine, post = self._chat_server()
        buf = io.BytesIO()
        Image.new("RGB", (448, 448)).save(buf, format="PNG")
        url = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
        content = [{"type": "image_url", "image_url": {"url": url}}, {"type": "text", "text": "Hi"}]
        body = {"messages": [{"role": "user", "content": content}], "temperature": 0, "max_tokens": 4}
        paths = []
        generate = engine.generate

        def run(ids, count, sampling, cancel, embeddings):
            path = Path(embeddings)
            paths.append(path)
            self.assertEqual(path.read_bytes()[:4], b"MCO1")
            if outcome == "failure":
                raise server.EngineDied("test exit")
            if outcome == "cancellation":
                cancel.set()
            yield from generate(ids, count, sampling, cancel, embeddings=embeddings)

        with mock.patch.object(mm, "START_END", self.tags), mock.patch.object(mm, "UNK", 260), \
                mock.patch.object(engine, "generate", run):
            for outcome in ("cancellation", "failure", "completion"):
                with self.subTest(outcome=outcome):
                    paths.clear()
                    post(body, expected=503 if outcome == "failure" else 200)
                    self.assertEqual(len(paths), 1)
                    self.assertFalse(paths[0].exists())

    def test_chat_sampling_and_token_counts(self):
        svc, engine, post = self._chat_server()
        png = io.BytesIO()
        Image.new("RGB", (448, 448)).save(png, format="PNG")
        image = {"type": "image_url", "image_url": {"url": "data:image/png;base64," +
                 base64.b64encode(png.getvalue()).decode()}}
        wav = pcm(np.zeros((16000, 2))).read()
        audio = {"type": "input_audio", "input_audio": {"format": "wav", "data": base64.b64encode(wav).decode()}}
        text = {"type": "text", "text": "Hi <image>"}
        with mock.patch.object(mm, "START_END", self.tags), mock.patch.object(mm, "UNK", 260), \
                mock.patch.object(mm, "mel_filters", return_value=np.zeros((80, 201))), \
                mock.patch.object(engine, "generate", wraps=engine.generate) as generate:
            for content in ("Hi", [image, text], [audio, text], [audio, image, text], [image, audio, text]):
                body = {"messages": [{"role": "user", "content": content}], "max_tokens": 4,
                        "temperature": 0, "top_k": 0, "chat_template_kwargs": {"enable_thinking": False}}
                with mock.patch.object(mm.ChatMedia, "write", side_effect=AssertionError("count wrote media")):
                    a = post(body, "/tokenize")
                    b = post(body, "/v1/tokenize")
                self.assertEqual(a, b)
                self.assertEqual(a["count"], len(a["tokens"]))
                tool = {"type": "function", "function": {"name": "lookup", "parameters": {"type": "object"}}}
                for choice in ("none", "auto"):
                    request = {**body, "tools": [tool], "tool_choice": choice}
                    tokens = post(request, "/tokenize")["tokens"]
                    self.assertEqual(tokens, post(request, "/v1/tokenize")["tokens"])
                    self.assertEqual(tokens == a["tokens"], choice == "none")
                    post(request)
                    self.assertEqual(engine.last_prompt, tokens)
                for stream in (False, True):
                    body["stream"] = stream
                    for key, value in (("temperature", 0.5), ("logprobs", True), ("presence_penalty", 0.2),
                                       ("n", 2), ("best_of", 2)):
                        calls = generate.call_count
                        error = post({**body, key: value}, expected=400)
                        self.assertIn(key, error["error"]["message"])
                        self.assertEqual(generate.call_count, calls)
                    post(body)
                    self.assertEqual(generate.call_args.args[2], {})
                    self.assertEqual(engine.last_prompt, a["tokens"])
            svc.shared = {"temperature": 0.8, "presence_penalty": 0.2}
            self.assertIn("temperature", post({**body, "temperature": None}, expected=400)["error"]["message"])
            self.assertIn("presence_penalty", post(body, expected=400)["error"]["message"])
            post({**body, "presence_penalty": 0})


class SpeculationConfigTests(unittest.TestCase):
    def test_failed_check_creates_no_tokenizer_or_config(self):
        import minicpmo

        with tempfile.TemporaryDirectory() as root:
            out = Path(root) / "config"
            args = ["engine", "--model", "model.gguf", "--dspark", "draft", "--chunk", "4"]
            with mock.patch.object(minicpmo, "extract_dir") as extract, \
                    mock.patch.object(subprocess, "run", side_effect=subprocess.CalledProcessError(1, args)):
                with self.assertRaises(subprocess.CalledProcessError):
                    minicpmo.write_config(out, args)
                extract.assert_not_called()
            self.assertFalse(out.exists())

    def test_config_checks_and_saves_the_same_draft(self):
        import minicpmo

        with tempfile.TemporaryDirectory() as root:
            config = Path(root) / "config"
            companion = Path(root) / "model.safetensors"
            companion.touch()
            argv = ["minicpmo.py", "--engine", sys.executable, "--model", "model.gguf",
                    "--dspark", str(companion), "--spec", "4", "--write-config", str(config)]
            with mock.patch.object(sys, "argv", argv), mock.patch.object(minicpmo, "check_file"), \
                    mock.patch.object(minicpmo, "extract_dir"), mock.patch.object(minicpmo.subprocess, "run") as run:
                self.assertEqual(minicpmo.main(), 0)
            data = json.loads((config / "minicpmo.json").read_text(encoding="utf-8"))
            self.assertEqual(data["args"][-4:], ["--dspark", str(companion.resolve()), "--spec", "4"])
            run.assert_called_once_with([data["exe"], *data["args"], "--check"], check=True)

    def test_server_preserves_minicpmo_draft_and_media(self):
        from serve import server

        args = ["--model", "model.gguf", "--dspark", "model.safetensors", "--spec", "6",
                "--vision", "vision.gguf", "--audio", "audio.gguf"]
        cfg = {"arch": "minicpmo55", "backend": "sycl", "exe": "strata-minicpmo", "args": list(args)}
        server._autocorrect_shape_config(cfg)
        self.assertEqual(cfg["arch"], "minicpmo55")
        self.assertEqual(server.engine_args(cfg, announce=False), args)

        # Keep automatic detection for generic configs with the same flag.
        generic = {"exe": "strata", "args": args[:4]}
        server._autocorrect_shape_config(generic)
        self.assertEqual(generic["arch"], server.inkling_kind.ARCH)

    def test_window_requires_a_companion(self):
        import minicpmo

        argv = ["minicpmo.py", "--engine", sys.executable, "--model", "model.gguf",
                "--spec", "4", "--prompt", "Hello"]
        with mock.patch.object(sys, "argv", argv), mock.patch.object(sys, "stderr", io.StringIO()) as err:
            with self.assertRaises(SystemExit) as status:
                minicpmo.main()
            self.assertEqual(status.exception.code, 2)
            self.assertIn("--spec requires --dspark", err.getvalue())



if __name__ == "__main__":
    unittest.main()
