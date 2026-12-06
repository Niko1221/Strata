"""Serve rate limits: the rolling-minute per-IP and global caps, and that 0 disables them."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from serve import server  # noqa: E402


class RateLimit(unittest.TestCase):
    def setUp(self):
        server._RATE_HITS.clear()
        server._RATE_ALL.clear()

    def tearDown(self):
        server._RATE_HITS.clear()
        server._RATE_ALL.clear()

    def test_zero_disables_both(self):
        for _ in range(50):
            self.assertEqual(server.rate_retry_after("10.0.0.1", 0, 0), 0)

    def test_per_ip(self):
        self.assertEqual(server.rate_retry_after("10.0.0.1", 2, 0), 0)
        self.assertEqual(server.rate_retry_after("10.0.0.1", 2, 0), 0)
        self.assertGreater(server.rate_retry_after("10.0.0.1", 2, 0), 0)
        # another client has its own bucket
        self.assertEqual(server.rate_retry_after("10.0.0.2", 2, 0), 0)

    def test_global(self):
        self.assertEqual(server.rate_retry_after("10.0.0.1", 0, 2), 0)
        self.assertEqual(server.rate_retry_after("10.0.0.2", 0, 2), 0)
        self.assertGreater(server.rate_retry_after("10.0.0.3", 0, 2), 0)

    def test_a_refused_ip_request_does_not_count_global(self):
        self.assertEqual(server.rate_retry_after("10.0.0.1", 1, 2), 0)
        self.assertGreater(server.rate_retry_after("10.0.0.1", 1, 2), 0)
        self.assertEqual(len(server._RATE_ALL), 1)


if __name__ == "__main__":
    unittest.main()
