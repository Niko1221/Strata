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

    def test_requests_stay_long_until_the_end_of_a_big_file(self):
        # a 29 GB file = 930 pieces of 32 MiB over 16 connections: 1 GiB requests, then equal shares of what is left (never 128 MiB for the last third)
        st = setup._Pieces(setup.DL_CHUNK * 930, set(), conns=16)
        todo = list(range(930))
        sizes = []
        while True:
            run = setup._take_run(st, todo)
            if not run:
                break
            sizes.append(len(run))
        self.assertEqual(sum(sizes), 930)
        self.assertEqual(sizes[0], 32)
        third = sizes[len(sizes) * 2 // 3:]
        self.assertLess(len(sizes), 100, sizes)                                          # a request per piece would be 930
        left, i = 930, 0
        for n in sizes:                                                                 # while 16 full runs fit, every request is a full one
            if left >= 16 * 32:
                self.assertEqual(n, 32)
            left -= n
            i += 1
        self.assertGreaterEqual(sizes[len(sizes) // 2], 3)                               # still several pieces per request half way through the tail
        self.assertTrue(st.tail)                                                         # the last hand-out switches the end game on
        self.assertTrue(third)

    def test_a_crawling_connection_is_dropped_and_asked_again_while_the_others_run(self):
        crawler_at = 8 * CHUNK                                                           # the request that starts here crawls on its first try

        def faults(path, start, end, nth):
            if end - start < 1:
                return None
            return ("slow", 1.5) if (start == crawler_at and nth == 1) else ("slow", 0.15)        # crawler 10x under the others, who still have work when its first window lands (a loaded runner stretches every sleep and shrinks a narrow gap below CRAWL_FRACTION)

        with base.Server(delay=0.0, faults=faults) as srv, \
                base.small_pieces(DL_RUN=8, CRAWL_WINDOW_S=0.3, CRAWL_FRACTION=0.25, CRAWL_MIN_MEDIAN_BPS=1000, HEDGE_MAX_EXTRA=0), tempfile.TemporaryDirectory() as d:
            code, out = base.run(srv, d)
            self.assertIsNone(code, out)
            self.assertEqual((Path(d) / base.NAME).read_bytes(), base.DATA)
            starts = [s for s, e in srv.gets if e - s > 1]
        # the structural proof, not a wall clock (a loaded macOS runner stretched the same fetch past 15 s):
        # the crawler's range was asked for at least twice - its first request, then the re-ask that picked up
        # where it had got to instead of running the piece alone (~13 s at 40 KiB/s).
        self.assertGreaterEqual(starts.count(crawler_at), 1)
        self.assertGreaterEqual(sum(1 for s in starts if crawler_at <= s < crawler_at + 8 * CHUNK), 2, starts)
        self.assertTrue(any(s > crawler_at and s < crawler_at + 8 * CHUNK for s in starts), starts)        # asked again from where it had got to, not from the start

    def test_nobody_is_cut_when_every_connection_is_equally_slow(self):
        st = setup._Pieces(CHUNK * 8, set(), 4)
        rds = [st.attach([i]) for i in range(4)]
        for n, rd in enumerate(rds):
            rd.worker = n                                                                 # (four connections; attach ran on this one thread)
            rd.rate = 5000.0
            st.rates[n] = (5000.0, st.clock())                                            # a throttled host: all alike, slow
        with mock.patch.object(setup, "CRAWL_MIN_MEDIAN_BPS", 256 << 10):
            self.assertFalse(st.crawling(rds[0]))
        for n in (1, 2, 3):
            st.rates[n] = (5_000_000.0, st.clock())                                       # the others fast, this one crawls
        rds[0].rate = 20_000.0
        st.rates[0] = (20_000.0, st.clock())
        with mock.patch.object(setup, "CRAWL_MIN_MEDIAN_BPS", 256 << 10):
            self.assertTrue(st.crawling(rds[0]))
            rds[1].rate = 5_000_000.0
            self.assertFalse(st.crawling(rds[1]))
        # a connection between two runs (its request ended, the next one has not passed a window) still counts as a yardstick
        rds[2].rate = 0.0
        with mock.patch.object(setup, "CRAWL_MIN_MEDIAN_BPS", 256 << 10):
            self.assertTrue(st.crawling(rds[0]))

    def test_a_healthy_tail_is_not_read_twice(self):
        with base.Server(delay=0.0) as srv:
            self._run(srv, hedge=True)
            self.assertEqual(sorted(base.asked(srv)), list(range(41)))                # every piece once: nothing was slow enough to race

    def test_progress_never_counts_a_raced_piece_twice(self):
        with mock.patch.object(setup, "DL_CHUNK", CHUNK):
            self._raced_progress()

    def _raced_progress(self):
        st = setup._Pieces(CHUNK * 4, set(), 2)
        st.reach(1, CHUNK // 2)
        st.reach(1, CHUNK // 4)                                                          # a slower reader of the same piece
        self.assertEqual(st.have(), CHUNK // 2)
        st.reach(1, CHUNK)
        st.finish(1)
        st.reach(1, CHUNK)                                                               # the loser's late report changes nothing
        self.assertEqual(st.have(), CHUNK)

    def test_hedge_pick_names_the_piece_that_ends_last_and_only_when_worth_it(self):
        with mock.patch.object(setup, "DL_CHUNK", CHUNK):
            self._pick()

    def _pick(self):
        now = [100.0]
        st = setup._Pieces(CHUNK * 8, set(), 4, clock=lambda: now[0])
        slow = st.attach([5, 6])                                                          # two pieces queued behind a connection that has brought nothing
        fast = st.attach([7])
        fast.got = CHUNK                                                                  # (young: both are, so nothing is raced yet)
        self.assertIsNone(st.hedge_pick(min_wait=3.0))
        now[0] += 5.0
        fast.got = CHUNK * 40                                                             # the other one is quick
        self.assertEqual(st.hedge_pick(min_wait=3.0), 6)                                  # the slow request's LAST piece: it would reach it latest
        self.assertEqual(st.hedge_pick(min_wait=3.0), 5)                                  # a piece is raced once per wait: the next one is its neighbour
        self.assertIsNone(st.hedge_pick(min_wait=3.0))                                    # (the same moment: nothing new to race)
        now[0] += 3.1
        self.assertEqual(st.hedge_pick(min_wait=3.0), 6)                                  # later, a third connection may join the worst piece
        st.finish(6)
        st.finish(5)
        self.assertIsNone(st.hedge_pick(min_wait=3.0))                                    # finished pieces are never raced


if __name__ == "__main__":
    unittest.main()
