"""Host tests for MiniCPM-o prompts. No weights, downloads or device needed."""
from __future__ import annotations

import base64
import io
from pathlib import Path
import struct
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


class SpeculationConfigTests(unittest.TestCase):
    def test_config_checks_and_saves_the_same_draft(self):
        import json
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
