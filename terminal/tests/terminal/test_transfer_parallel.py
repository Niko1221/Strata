"""W1-16: the engine and Control packages of the updater (strata_control/transfer.py `download`) come over the SAME parallel ranged downloader the model files use (setup.parallel_download), not one stream.

A local threaded server that answers Range stands in for GitHub's release assets (they answer ranged 206).  Resume, the SHA-256 check, the one-stream fallback and the streaming hash are what
`transfer.download` always did; the new part is the pieces: several connections, the finished pieces kept in <partial>.chunks, a server without Range read as one stream, cancel keeps the pieces.
"""
from __future__ import annotations

import hashlib
import os
import sys
import tempfile
import threading
import tracemalloc
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

import setup  # noqa: E402
import test_setup_download as base  # noqa: E402
from strata_control import transfer  # noqa: E402


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class Parallel(unittest.TestCase):
    def setUp(self):
        self.td = tempfile.TemporaryDirectory()
        self.addCleanup(self.td.cleanup)
        self.partial = Path(self.td.name) / "partial" / "package.part"
        stack = base.small_pieces()
        stack.__enter__()
        self.addCleanup(stack.__exit__, None, None, None)
        patch = mock.patch.object(transfer, "PARALLEL_MIN_BYTES", 0)
        patch.start()
        self.addCleanup(patch.stop)

    def go(self, srv, data=base.DATA, **kw):
        return transfer.download(srv.url, self.partial, size=len(data), sha256=sha(data), **kw)

    def siblings(self):
        return sorted(p.name for p in self.partial.parent.iterdir())

    def test_a_package_comes_in_pieces_over_several_connections(self):
        seen = []
        with base.Server() as srv:
            got = self.go(srv, progress=lambda done, total: seen.append((done, total)))
            self.assertEqual(Path(got).read_bytes(), base.DATA)
            self.assertGreater(srv.max_active, 1)
            self.assertLessEqual(srv.max_active, 4)
            self.assertEqual(sorted(base.asked(srv)), list(range(41)), "every piece once, none twice")
        self.assertEqual(self.siblings(), ["package.part"], "no piece list left behind")
        self.assertEqual(seen[-1], (len(base.DATA), len(base.DATA)), "the last progress is the whole file")
        self.assertTrue(all(a <= b for (a, _), (b, _) in zip(seen, seen[1:])), "progress only goes up")

    def test_a_stopped_download_keeps_its_pieces_and_the_next_one_continues(self):
        cancel = threading.Event()
        marks = []

        def progress(done, total):
            marks.append(done)
            if done >= 10 * base.CHUNK:
                cancel.set()
        with base.Server(hold_from=20 * base.CHUNK) as srv:                  # (no byte from piece 20 on until the test lets go: the stop comes with the file part way)
            with self.assertRaises(transfer.Cancelled):
                self.go(srv, progress=progress, cancel=cancel)
            srv.release.set()
            self.assertTrue(self.partial.with_name("package.part.chunks").is_file(), "the finished pieces are kept")
            self.assertLess(len(base.asked(srv)), 41)
            srv.gets.clear()
            got = self.go(srv)
            self.assertEqual(Path(got).read_bytes(), base.DATA)
            again = base.asked(srv)
            self.assertLess(len(again), 41, "the pieces that were whole are not fetched again")
            self.assertEqual(len(set(again)), len(again))
        self.assertEqual(self.siblings(), ["package.part"])

    def test_a_host_without_range_support_is_one_stream(self):
        with base.Server(ranges=False) as srv:
            got = self.go(srv)
            self.assertEqual(Path(got).read_bytes(), base.DATA)
            self.assertEqual(srv.max_streams, 1)
        self.assertEqual(self.siblings(), ["package.part"])

    def test_a_one_stream_part_from_before_is_continued_as_one_stream(self):
        self.partial.parent.mkdir(parents=True)
        self.partial.write_bytes(base.DATA[:100_000])
        with base.Server() as srv:
            got = self.go(srv)
            self.assertEqual(Path(got).read_bytes(), base.DATA)
            self.assertEqual(srv.max_streams, 1)
            self.assertIn((100_000, len(base.DATA) - 1), srv.gets, "it asked for the rest, not for pieces")

    def test_the_one_connection_variable_and_a_small_file_are_one_stream(self):
        with base.Server() as srv, mock.patch.dict(os.environ, {"STRATA_DL_CONNECTIONS": "1"}):
            self.assertEqual(Path(self.go(srv)).read_bytes(), base.DATA)
            self.assertEqual(srv.max_streams, 1)
        self.partial.unlink()
        with mock.patch.object(transfer, "PARALLEL_MIN_BYTES", len(base.DATA) + 1), base.Server() as srv:
            self.assertEqual(Path(self.go(srv)).read_bytes(), base.DATA)
            self.assertEqual(srv.max_streams, 1)

    def test_a_wrong_sha256_is_refused_and_nothing_is_left(self):
        with base.Server() as srv:
            with self.assertRaises(transfer.ChecksumMismatch):
                transfer.download(srv.url, self.partial, size=len(base.DATA), sha256=sha(b"another file"))
        self.assertEqual(self.siblings(), [], "the file and its piece list are deleted")

    def test_a_server_that_fails_for_good_is_a_resumable_error_with_the_pieces_kept(self):
        def faults(path, start, end, nth):
            return 500 if start >= 20 * base.CHUNK else None
        with base.Server(faults=faults) as srv, mock.patch.object(setup, "DL_ROUNDS", 1), mock.patch.object(setup, "DL_CHUNK_TRIES", 1):
            with self.assertRaises(transfer.TransferError) as caught:
                self.go(srv)
            self.assertTrue(caught.exception.resumable)
        self.assertTrue(self.partial.with_name("package.part.chunks").is_file())

    def test_the_hash_is_read_in_blocks_and_the_file_is_never_held_in_memory(self):
        data = base.BIG
        with base.Server(data=data) as srv:
            tracemalloc.start()
            try:
                got = transfer.download(srv.url, self.partial, size=len(data), sha256=sha(data))
                _current, peak = tracemalloc.get_traced_memory()
            finally:
                tracemalloc.stop()
            self.assertEqual(Path(got).stat().st_size, len(data))
        self.assertLess(peak, len(data) // 3, f"peak {peak:,} bytes for a {len(data):,} byte file")

    def test_resume_fills_interior_gap_even_when_last_chunk_reached_eof(self):
        """#11170: if an interrupted parallel download already wrote the final chunk (size == final) while an earlier
        chunk is missing in .chunks, resume must fetch the missing chunk instead of hashing the gapped file."""
        self.partial.parent.mkdir(parents=True, exist_ok=True)
        # Write full-length file with chunk #1 zeroed out (simulating last chunk done, chunk #1 missing)
        corrupted = bytearray(base.DATA)
        gap_start, gap_end = base.CHUNK, min(2 * base.CHUNK, len(base.DATA))
        corrupted[gap_start:gap_end] = b"\x00" * (gap_end - gap_start)
        self.partial.write_bytes(bytes(corrupted))
        n_chunks = (len(base.DATA) + base.CHUNK - 1) // base.CHUNK
        done_chunks = {i for i in range(n_chunks) if i != 1}
        setup._save_pieces(self.partial, len(base.DATA), done_chunks)
        with base.Server() as srv:
            got = self.go(srv)
            self.assertEqual(Path(got).read_bytes(), base.DATA)
            self.assertEqual(base.asked(srv), [1], "only the missing interior chunk is fetched")
        self.assertEqual(self.siblings(), ["package.part"])

    def test_single_connection_resume_restarts_gapped_parallel_partial(self):
        """#11170: if STRATA_DL_CONNECTIONS=1 is set after a gapped parallel download, restart cleanly from byte 0."""
        self.partial.parent.mkdir(parents=True, exist_ok=True)
        corrupted = bytearray(base.DATA)
        corrupted[base.CHUNK:2 * base.CHUNK] = b"\x00" * base.CHUNK
        self.partial.write_bytes(bytes(corrupted))
        setup._save_pieces(self.partial, len(base.DATA), {0})
        with base.Server() as srv, mock.patch.dict(os.environ, {"STRATA_DL_CONNECTIONS": "1"}):
            got = self.go(srv)
            self.assertEqual(Path(got).read_bytes(), base.DATA)
        self.assertEqual(self.siblings(), ["package.part"])


if __name__ == "__main__":
    unittest.main()
