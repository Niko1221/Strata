"""QA0234 (QA-WIN-NV): the prepared Compact files name the .strata by ABSOLUTE path (the converted dense GGUF's `qwen4exp.strata_experts`). After the models folder moved (the files are in another
folder now, e.g. hard links or a copy to a new drive) the prepared GGUF was judged current by the source's size and digest alone, and the engine failed: "Failed to open .strata file <old path>".
Now a GGUF that names another path than the .strata in use is made again (30 seconds, no download); when it names this one it stays current.

    python -m pytest tools/test_qwen4_prepared_paths_follow_the_folder.py
"""
from __future__ import annotations

import os
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(1, str(HERE.parent))
import setup  # noqa: E402


def fake_gguf(path: Path, strata_path: str, pad: int = 0) -> None:
    key = b"qwen4exp.strata_experts"
    val = strata_path.encode()
    path.write_bytes(b"GGUF" + b"\x00" * pad + struct.pack("<Q", len(key)) + key + struct.pack("<I", 8) + struct.pack("<Q", len(val)) + val + b"\x00" * 64)


class PathInTheHeader(unittest.TestCase):
    def test_the_path_is_read_from_the_header(self):
        with tempfile.TemporaryDirectory() as d:
            g = Path(d) / "c.gguf"
            fake_gguf(g, "/models/qwen4/Compact.strata")
            self.assertEqual(setup.gguf_strata_experts_path(g), "/models/qwen4/Compact.strata")
            fake_gguf(g, "/models/other/Compact.strata", pad=20 << 20)         # the key sits beyond the first chunk (a big tokenizer comes first)
            self.assertEqual(setup.gguf_strata_experts_path(g), "/models/other/Compact.strata")

    def test_no_key_or_no_file_says_nothing(self):
        with tempfile.TemporaryDirectory() as d:
            g = Path(d) / "c.gguf"
            g.write_bytes(b"GGUF" + b"\x00" * 100)
            self.assertIsNone(setup.gguf_strata_experts_path(g))
            self.assertIsNone(setup.gguf_strata_experts_path(Path(d) / "gone.gguf"))


class Currency(unittest.TestCase):
    def test_a_gguf_naming_the_moved_away_folder_is_not_current(self):
        with tempfile.TemporaryDirectory() as d:
            new = Path(d) / "new" / "Compact.strata"
            new.parent.mkdir()
            new.write_bytes(b"s")
            g = Path(d) / "c.gguf"
            fake_gguf(g, str(Path(d) / "old" / "Compact.strata"))
            self.assertFalse(setup.qwen4_gguf_names_this_strata(g, new))
            fake_gguf(g, str(new))
            self.assertTrue(setup.qwen4_gguf_names_this_strata(g, new))

    def test_an_unreadable_gguf_is_judged_as_before(self):
        with tempfile.TemporaryDirectory() as d:
            g = Path(d) / "c.gguf"
            g.write_bytes(b"GGUF" + b"\x00" * 100)
            self.assertTrue(setup.qwen4_gguf_names_this_strata(g, Path(d) / "Compact.strata"))

    def test_main_gguf_current_asks_the_path_too(self):
        with tempfile.TemporaryDirectory() as d:
            strata, ple, g = Path(d) / "Compact.strata", Path(d) / "ple.gguf", Path(d) / "c.gguf"
            strata.write_bytes(b"s")
            ple.write_bytes(b"p")
            fake_gguf(g, str(Path(d) / "old" / "Compact.strata"))
            with mock.patch.object(setup.prepared_files, "current", return_value=True), mock.patch.object(setup, "qwen4_fresh", return_value=True):
                self.assertFalse(setup.qwen4_main_gguf_current(g, strata, ple), "same bytes, another place: made again")
                fake_gguf(g, str(strata))
                self.assertTrue(setup.qwen4_main_gguf_current(g, strata, ple))


if __name__ == "__main__":
    unittest.main()
