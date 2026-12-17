"""QA0234 QA34-MAC-05: an optional file of Qwen4-35B-A3B (Vision.strata, the MTP sidecar) of the right size but not the right bytes, with no finish mark, was taken as "already downloaded" (the pinned
SIZE is all qwen4_have looks at) and converted. Strata's own copy is now checked against its pinned SHA-256 once; a wrong one is set aside and fetched again, a right one is marked.

    python -m pytest tools/test_qwen4_optional_checked.py
"""
from __future__ import annotations

import contextlib
import io
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(1, str(HERE.parent))
import setup  # noqa: E402
from strata_control import qwen4_family as F  # noqa: E402
import test_setup_qwen4 as T  # noqa: E402


class OptionalFilesAreChecked(unittest.TestCase):
    def run_optional(self, content: bytes, mark: bool):
        with tempfile.TemporaryDirectory() as d, mock.patch.dict(F.FILES, T.TINY):
            folder = Path(d) / F.FAMILY
            folder.mkdir()
            f = folder / F.VISION_FILE
            f.write_bytes(content)
            if mark:
                setup.mark(f, "sha256 x")
            fetched = []
            with mock.patch.object(setup, "qwen4_fetch", side_effect=lambda a, name, fld, own: (fetched.append(name), fld / name)[1]), \
                    contextlib.redirect_stdout(io.StringIO()):
                got = setup.qwen4_optional(T.ns(), F.VISION_FILE, folder, False, None, (), "pictures")
            self.marked = setup.done(f)                       # read before the temp folder goes
            return got, fetched, f

    def test_a_copy_of_the_right_size_and_wrong_bytes_is_not_taken(self):
        damaged = bytearray(T.BLOB)
        damaged[20] ^= 0xFF                                        # one byte changed, the size is the pinned one
        got, fetched, f = self.run_optional(bytes(damaged), mark=False)
        self.assertEqual(fetched, [F.VISION_FILE], "fetched again")
        self.assertFalse(f.exists(), "the damaged copy is set aside")
        self.assertEqual(got, f)

    def test_a_cut_short_copy_with_its_mark_kept_is_fetched_again(self):
        """QA0234 AMD-c (boxia re-test): the truncated Vision.strata kept its finish mark; the download step said "already downloaded" and the converter stopped. The mark does not outlive a wrong size (qwen4_have drops it: test_qwen4_have_does_not_trust_a_mark_on_a_wrong_size; here qwen4_fetch is a stand-in, so only the re-fetch is checked)."""
        got, fetched, f = self.run_optional(T.BLOB[:20], mark=True)
        self.assertEqual(fetched, [F.VISION_FILE])

    def test_qwen4_have_does_not_trust_a_mark_on_a_wrong_size(self):
        with tempfile.TemporaryDirectory() as d, mock.patch.dict(F.FILES, T.TINY):
            f = Path(d) / F.VISION_FILE
            f.write_bytes(T.BLOB)
            setup.mark(f, "sha256 x")
            self.assertTrue(setup.qwen4_have(T.ns(), f))
            f.write_bytes(T.BLOB[:20])
            self.assertFalse(setup.qwen4_have(T.ns(), f))
            self.assertFalse(setup.done(f))
            f.write_bytes(T.BLOB[:20])
            setup.mark(f, "sha256 x")
            self.assertTrue(setup.qwen4_have(T.ns(gguf_dir="/mine"), f), "a folder of the person's own files is never judged")

    def test_a_right_copy_is_used_and_marked_without_a_fetch(self):
        got, fetched, f = self.run_optional(T.BLOB, mark=False)
        self.assertEqual(fetched, [])
        self.assertEqual(got, f)
        self.assertTrue(self.marked, "the checked copy is marked")


if __name__ == "__main__":
    unittest.main()
