"""QA0234 GHV-N-10023: a third-party PLE GGUF (no qwen4exp.ple.* keys in its header) ended Prepare with a Python traceback and "[X] command failed (exit 1): python.exe".
Now the header is checked first and setup stops in plain words naming the file and pointing at the official Qwen4-35B-A3B-PLE-Q4.gguf; the converter's own error is a sentence too.

    python -m unittest terminal.tests.terminal.test_third_party_ple_file -v     (or pytest)
"""
from __future__ import annotations

import contextlib
import io
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

TERMINAL = Path(__file__).resolve().parents[2]
if str(TERMINAL) not in sys.path:
    sys.path.insert(0, str(TERMINAL))
sys.path.insert(0, str(TERMINAL / "tools"))

import setup  # noqa: E402


def say_of(fn, *a):
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        try:
            fn(*a)
            return None, out.getvalue()
        except SystemExit as e:
            return e, out.getvalue()


def gguf_with(names):
    body = b"GGUF" + b"\x03\x00\x00\x00" + b"\x00" * 16
    for n in names:
        raw = n.encode()
        body += len(raw).to_bytes(8, "little") + raw + b"\x00" * 16
    return body + b"\x00" * 4096


class Check(unittest.TestCase):
    def test_a_gguf_without_the_ple_keys_is_refused_in_plain_words(self):
        with tempfile.TemporaryDirectory() as t:
            f = Path(t) / "someone-elses-ple.gguf"
            f.write_bytes(gguf_with(["general.architecture", "general.name"]))
            e, out = say_of(setup.qwen4_ple_header_check, f)
            self.assertIsNotNone(e)
            self.assertIn("someone-elses-ple.gguf is not Strata's n-gram (PLE) table", out)
            self.assertIn("Qwen4-35B-A3B-PLE-Q4.gguf", out)
            self.assertNotIn("Traceback", out)
            self.assertNotIn("command failed", out)

    def test_the_official_header_passes(self):
        with tempfile.TemporaryDirectory() as t:
            f = Path(t) / "Qwen4-35B-A3B-PLE-Q4.gguf"
            f.write_bytes(gguf_with(list(setup.PLE_HEADER_KEYS)))
            e, out = say_of(setup.qwen4_ple_header_check, f)
            self.assertIsNone(e)

    def test_a_stub_or_missing_file_is_left_to_the_conversion(self):
        with tempfile.TemporaryDirectory() as t:
            f = Path(t) / "ple.gguf"
            f.write_bytes(b"ple")
            self.assertIsNone(say_of(setup.qwen4_ple_header_check, f)[0])
            self.assertIsNone(say_of(setup.qwen4_ple_header_check, Path(t) / "gone.gguf")[0])


class Converter(unittest.TestCase):
    def test_ple_keys_says_a_sentence_for_a_missing_key(self):
        import qwen4_gguf_meta as meta

        class Reader:
            def __init__(self, path):
                self.fields = {}
        fake = mock.Mock()
        fake.GGUFReader = Reader
        with self.assertRaises(SystemExit) as cm:
            meta.ple_keys("/x/other-ple.gguf", fake)
        self.assertIn("other-ple.gguf is not Strata's n-gram (PLE) table", str(cm.exception))


if __name__ == "__main__":
    unittest.main()
