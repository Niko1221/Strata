"""Tests for the end of a big download (DL-SPEED, 0.2.28): the last pieces no longer wait for the slowest connection (the end game), the
progress line never says 100% before the last byte, and the SHA-256 check of a finished file shows its own progress.

    python -m unittest tools.test_setup_download_tail
"""
from __future__ import annotations

import contextlib
import hashlib
import io
import json
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
import setup  # noqa: E402
import test_setup_download as base  # noqa: E402

CHUNK = base.CHUNK
LAST = len(base.DATA) // CHUNK                          # the short last piece


def slow_last_piece(seconds_per_16k):
    """faults(): the FIRST request that starts at the last whole piece or later is throttled (a cold CDN range); a second one is not."""
    first = LAST - 1 if len(base.DATA) % CHUNK else LAST

    def faults(path, start, end, nth):
        if start >= first * CHUNK and end >= start and nth == 1 and (end - start) > 0:
            return ("slow", seconds_per_16k)
        return None
    return faults


class ProgressFigures(unittest.TestCase):
    def test_never_100_before_the_last_byte(self):
        total = 37_000_000_000
        for have in (total - 1, total - 100_000_000, int(total * 0.996), int(total * 0.9999)):
            line = setup.progress_figures(have, total)
            self.assertNotIn("(100%)", line, line)
            self.assertIn("(99%)", line)
        self.assertIn("(100%)", setup.progress_figures(total, total))

    def test_the_gigabytes_are_rounded_down_too(self):
        # 24.7186 GB of 24.72 GB must not read "24.72 / 24.72"
        line = setup.progress_figures(24_718_600_000, 24_719_106_144)
        self.assertEqual(line, " 24.71 / 24.72 GB (99%)")
        self.assertEqual(setup.progress_figures(24_719_106_144, 24_719_106_144), " 24.72 / 24.72 GB (100%)")        # only the whole file says so

    def test_the_form_is_the_one_the_app_parses(self):
        import strata_mcp
        p = strata_mcp.install_progress(["=== Step 5: downloading ===", "  the model: " + setup.progress_figures(12_340_000_000, 24_000_000_000)])
        self.assertEqual(p["download"]["percent"], 51)
        p = strata_mcp.install_progress(["=== Step 5: downloading ===", "  the model: " + setup.progress_figures(23_990_000_000, 24_000_000_000)])
        self.assertEqual(p["download"]["percent"], 99)


class HashProgress(unittest.TestCase):
    def test_checking_a_file_sends_progress_events_ending_at_the_whole_size(self):
        data = bytes(range(256)) * (80 << 12)                      # 80 MiB: five 16 MiB reads
        events = io.StringIO()
        ticks = iter(range(0, 1000, 3))                            # every read is "3 s" after the last: an event each time
        wall = iter(range(0, 10000, 3))                            # (progress_event sends at most one a second by the wall clock)
        with tempfile.TemporaryDirectory() as d, mock.patch.object(setup, "HASH_PROGRESS_FROM", 1), \
                mock.patch.object(setup, "_JSONL", [events]), mock.patch.object(setup, "_PROGRESS_SENT", {}), \
                mock.patch.object(setup.time, "time", lambda: next(wall)), \
                contextlib.redirect_stdout(io.StringIO()) as out:
            p = Path(d) / "big.gguf"
            p.write_bytes(data)
            digest = setup._hash_file(p, len(data), clock=lambda: next(ticks))
        self.assertEqual(digest, hashlib.sha256(data).hexdigest())
        ev = [json.loads(x) for x in events.getvalue().splitlines()]
        ev = [e for e in ev if e["event"] == "progress"]
        self.assertTrue(ev)
        self.assertTrue(all(e["label"] == "Verifying big.gguf" for e in ev))
        done = [e["done_bytes"] for e in ev]
        self.assertEqual(done, sorted(done))
        self.assertGreater(len(set(done)), 2)                      # it moved, it did not jump from 0 to the end
        self.assertEqual(ev[-1]["done_bytes"], len(data))          # the last one is the whole file
        self.assertEqual(ev[-1]["total_bytes"], len(data))
        self.assertIn("checking big.gguf:", out.getvalue())        # the text line keeps the form the app's parser reads
        shown = out.getvalue().split("\r")
        self.assertTrue(all("(100%)" not in s for s in shown[:3]), shown)   # not before the end (the 4th read is the last byte)
        self.assertIn("(100%)", shown[-1])

    def test_a_small_file_is_checked_without_noise(self):
        events = io.StringIO()
        with tempfile.TemporaryDirectory() as d, mock.patch.object(setup, "_JSONL", [events]), contextlib.redirect_stdout(io.StringIO()) as out:
            p = Path(d) / "small.bin"
            p.write_bytes(b"abc")
            self.assertEqual(setup._hash_file(p, 3), hashlib.sha256(b"abc").hexdigest())
        self.assertEqual(events.getvalue(), "")
        self.assertEqual(out.getvalue(), "")


class EndGame(unittest.TestCase):
    def _run(self, srv, hedge: bool):
        t = time.monotonic()
        extra = dict(HEDGE_MIN_WAIT_S=0.3, HEDGE_POLL_S=0.05)
        if not hedge:
            extra["HEDGE_MAX_EXTRA"] = 0
        with base.small_pieces(**extra), tempfile.TemporaryDirectory() as d:
            code, out = base.run(srv, d)
            self.assertIsNone(code, out)
            self.assertEqual((Path(d) / base.NAME).read_bytes(), base.DATA)             # byte-identical, SHA-256 pinned (run() pins it)
        return time.monotonic() - t

    def test_one_throttled_connection_does_not_hold_the_end(self):
        # the last piece comes at 16 KiB per 1.0 s on its first request: 4 s for the 64 KiB piece (a wide margin: a loaded Windows PC once stretched the hedge to 1.5 s)
        with base.Server(delay=0.0, faults=slow_last_piece(1.0)) as srv:
            slow = self._run(srv, hedge=False)
        with base.Server(delay=0.0, faults=slow_last_piece(1.0)) as srv:
            fast = self._run(srv, hedge=True)
            raced = base.asked(srv)
        self.assertGreater(slow, 2.8, "the control run (no end game) must show the throttled piece holding the finish")
        self.assertLess(fast, slow - 1.2, f"the end game took {fast:.2f}s against {slow:.2f}s without it")
        self.assertTrue(any(raced.count(i) > 1 for i in set(raced)), raced)           # the slow piece was asked for a second time

    def test_a_crawling_connection_is_dropped_and_asked_again_while_the_others_run(self):
        crawler_at = 8 * CHUNK                                                           # the request that starts here crawls on its first try

        def faults(path, start, end, nth):
            if end - start < 1:
                return None
            return ("slow", 0.4) if (start == crawler_at and nth == 1) else ("slow", 0.05)        # 16 KiB per 0.4 s against 16 KiB per 0.05 s (a wide gap: Windows waits in 15.6 ms steps)

        t = time.monotonic()
        with base.Server(delay=0.0, faults=faults) as srv, \
                base.small_pieces(DL_RUN=8, CRAWL_WINDOW_S=0.3, CRAWL_FRACTION=0.25, CRAWL_MIN_MEDIAN_BPS=1000, HEDGE_MAX_EXTRA=0), tempfile.TemporaryDirectory() as d:
            code, out = base.run(srv, d)
            self.assertIsNone(code, out)
            self.assertEqual((Path(d) / base.NAME).read_bytes(), base.DATA)
            took = time.monotonic() - t
            starts = [s for s, e in srv.gets if e - s > 1]
        # alone it needs 8 pieces x 64 KiB at 40 KiB/s = 13 s; dropped after its first window and asked again it is as fast as the rest
        self.assertLess(took, 8.0, f"{took:.1f}s")
        self.assertGreaterEqual(starts.count(crawler_at), 1)
        self.assertTrue(any(s > crawler_at and s < crawler_at + 8 * CHUNK for s in starts), starts)        # asked again from where it had got to, not from the start

    def test_a_healthy_tail_is_not_read_twice(self):
        with base.Server(delay=0.0) as srv:
            self._run(srv, hedge=True)
            self.assertEqual(sorted(base.asked(srv)), list(range(41)))                # every piece once: nothing was slow enough to race


if __name__ == "__main__":
    unittest.main()
