"""A damaged or cut-short Qwen4 Vision.strata whose finish mark (.done) was kept (QA0234, boxia): setup said "already downloaded" and then stopped with a raw
Python JSONDecodeError traceback from the picture converter, so pictures never loaded.

Now: (1) download() does not trust a finish mark on a file whose size is not the pinned one: the mark goes and the file is downloaded again;
(2) the converter says in one plain sentence that the file is damaged (no traceback);
(3) a failed conversion drops the file's mark (the next run checks it against the pin and downloads it again) and setup goes on without pictures
    with one warning, not "Setup stopped".

    python -m unittest terminal.tests.terminal.test_damaged_vision_file -v     (or pytest)
"""
from __future__ import annotations

import contextlib
import io
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

TERMINAL = Path(__file__).resolve().parents[2]
if str(TERMINAL) not in sys.path:
    sys.path.insert(0, str(TERMINAL))

import setup  # noqa: E402

TOOL = TERMINAL / "tools" / "qwen4_vision_strata_to_gguf.py"
URL = "https://huggingface.co/example/vision/resolve/" + "a" * 40 + "/Vision.strata"
SIZE, SHA = 4096, "b" * 64


class Stop(Exception):
    pass


def quiet(fn, *a, **kw):
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        try:
            r = fn(*a, **kw)
        except BaseException as e:   # noqa: BLE001
            r = e
    return r, out.getvalue()


class MarkIsNotTrustedOnAWrongSize(unittest.TestCase):
    def test_a_cut_short_file_loses_its_mark_and_is_downloaded_again(self):
        with tempfile.TemporaryDirectory() as t:
            dst = Path(t) / "Vision.strata"
            dst.write_bytes(b"x" * 1000)                              # cut short
            setup.mark(dst, f"sha256 {SHA}")
            self.assertTrue(setup.done(dst))
            with mock.patch.object(setup.acquisition, "require", side_effect=Stop):     # the first step of a real download
                r, out = quiet(setup.download, URL, dst, "Vision.strata", expect=(SIZE, SHA))
            self.assertIsInstance(r, Stop, "the download must go on (it reached the network step)")
            self.assertNotIn("already downloaded", out)
            self.assertIn("downloading it again", out)
            self.assertFalse(setup.done(dst), "the stale mark must be gone")

    def test_a_whole_file_with_its_mark_is_still_skipped(self):
        with tempfile.TemporaryDirectory() as t:
            dst = Path(t) / "Vision.strata"
            dst.write_bytes(b"x" * SIZE)
            setup.mark(dst, f"sha256 {SHA}")
            with mock.patch.object(setup.acquisition, "require", side_effect=Stop):
                r, out = quiet(setup.download, URL, dst, "Vision.strata", expect=(SIZE, SHA))
            self.assertIsNone(r)
            self.assertIn("already downloaded", out)
            self.assertTrue(setup.done(dst))

    def test_a_file_with_no_pin_keeps_trusting_its_mark(self):
        with tempfile.TemporaryDirectory() as t:
            dst = Path(t) / "mine.bin"
            dst.write_bytes(b"x" * 10)
            setup.mark(dst)
            with mock.patch.object(setup.acquisition, "require", side_effect=Stop):
                r, out = quiet(setup.download, "file:///nowhere", dst, "mine.bin")
            self.assertIn("already downloaded", out)

    def test_pinned_size(self):
        self.assertEqual(setup.pinned_size(URL, (SIZE, SHA)), SIZE)
        self.assertEqual(setup.pinned_size(URL, None), 0)
        self.assertEqual(setup.pinned_size("file:///x", (SIZE, SHA)), SIZE)


class ConverterSaysItPlainly(unittest.TestCase):
    def run_tool(self, strata: Path, out: Path, *extra):
        return subprocess.run([sys.executable, "-B", str(TOOL), "--strata", str(strata), "--out", str(out), *extra], capture_output=True, text=True, timeout=120)

    @staticmethod
    def header(entries):
        b = bytearray(b"STRATA\x00\x01" + b"\x00" * 24)
        for i in range(6):
            fo, bl = entries.get(i, (0, 0))
            b += struct.pack("<QQ32sIIQ", fo, bl, b"\x00" * 32, i, 0, 0)
        return bytes(b)

    def setUp(self):
        try:
            import numpy  # noqa: F401
            sys.path.insert(0, str(TERMINAL / "tools"))
            from _paths import add_gguf_py
            add_gguf_py()
            import gguf  # noqa: F401
        except Exception as e:   # noqa: BLE001
            self.skipTest(f"the converter's own imports are not here: {e}")

    def test_a_header_that_points_past_the_end_names_the_file_as_damaged(self):
        with tempfile.TemporaryDirectory() as t:
            f = Path(t) / "Vision.strata"
            f.write_bytes(self.header({0: (10_000_000, 500)}))        # the file is a few hundred bytes
            r = self.run_tool(f, Path(t) / "mm.gguf")
            self.assertNotEqual(r.returncode, 0)
            self.assertNotIn("Traceback", r.stderr)
            self.assertIn("damaged or was not downloaded completely", r.stderr)

    def test_an_unreadable_table_is_a_plain_sentence(self):
        with tempfile.TemporaryDirectory() as t:
            f = Path(t) / "Vision.strata"
            f.write_bytes(self.header({0: (0x1A0, 16)}) + b"\x01" * 64)
            bad = Path(t) / "manifest.json"
            bad.write_text("not json", encoding="utf-8")
            r = self.run_tool(f, Path(t) / "mm.gguf", "--manifest", str(bad))
            self.assertNotEqual(r.returncode, 0)
            self.assertNotIn("Traceback", r.stderr)
            self.assertIn("damaged or was not downloaded completely", r.stderr)


class FailedConversionDropsTheMark(unittest.TestCase):
    def test_pictures_off_with_one_warning_and_the_mark_gone(self):
        with tempfile.TemporaryDirectory() as t:
            tmp = Path(t)
            vision = tmp / "Vision.strata"
            vision.write_bytes(b"x" * 100)
            setup.mark(vision, f"sha256 {SHA}")
            paths = {"mmproj": tmp / "vision" / "mmproj.gguf", "vision_dir": tmp / "vision"}
            with mock.patch.object(setup, "run", side_effect=lambda *a, **k: setup.fail("command failed (exit 1): python3")):
                ok, out = quiet(setup.qwen4_main_vision, paths, vision)
            self.assertIs(ok, False)
            self.assertFalse(setup.done(vision), "the mark of the damaged file must be gone")
            self.assertIn("looks damaged", out)
            self.assertNotIn("Setup stopped", out)


if __name__ == "__main__":
    unittest.main()
