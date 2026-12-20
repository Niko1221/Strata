"""Muse image parsing and template expansion without a GPU or a model."""
import io
import struct
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve import muse_vision as vision


class MuseImages(unittest.TestCase):
    def test_inline_only(self):
        self.assertEqual(vision.inline("data:image/png;base64,YQ=="), b"a")
        for source in ("http://example.com", "file:///tmp/img", "/tmp/img",
                       "data:image/svg+xml;base64,YQ==", "data:image/jpeg;base64,!", ""):
            with self.subTest(source=source), self.assertRaises(ValueError):
                vision.validate([source])

    def test_tool_history_cannot_block_user_images(self):
        good = "data:image/png;base64,YQ=="
        sources = ["strata-tool-media:" + "a" * 64 + ".png", "https://example.org/x", "/tmp/x",
                   "data:image/png;base64,!", good, good]
        parts = [{"type": "image", "source": source} for source in sources]
        messages = [{"role": "tool", "content": parts}]
        vision.prepare_tool_images(messages, [good] * 3)
        self.assertEqual(parts[4], {"type": "image", "source": good})
        for part in parts[:4] + parts[5:]:
            self.assertTrue(part["text"].startswith("[image omitted:"))
        with self.assertRaises(ValueError):
            vision.prepare_tool_images(messages, ["/tmp/x"])

    def test_bounds(self):
        with self.assertRaises(ValueError):
            vision.validate(["data:image/png;base64,YQ=="] * 5)
        with self.assertRaises(ValueError):
            vision.inline("data:image/png;base64," + "a" * (12 * 1024 * 1024))

    def test_interleaved(self):
        wrapped = [200080, 200092, 200081]
        self.assertEqual(vision.markers([1, 200092, 2, 200092, 3], 2),
                         [1] + wrapped + [2] + wrapped + [3])
        with self.assertRaises(ValueError):
            vision.markers([200092], 2)

    def test_rgb(self):
        try:
            from PIL import Image
        except ImportError:
            self.skipTest("Pillow not installed")
        buf = io.BytesIO()
        Image.new("RGB", (2, 1), "red").save(buf, "PNG")
        self.assertEqual(vision.rgb(buf.getvalue()), struct.pack("<II", 2, 1) + b"\xff\0\0" * 2)
        with self.assertRaises(ValueError):
            vision.rgb(b"not a picture")
        buf = io.BytesIO()
        Image.new("RGB", (8193, 1)).save(buf, "PNG")
        with self.assertRaises(ValueError):
            vision.rgb(buf.getvalue())
