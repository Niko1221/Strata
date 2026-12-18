"""A feed read that hangs once is tried once more: about one request in 25 to github.com hung for the whole 30 s while the next answered in 0.4 s,
and the app's first-run card said "offline" a moment before the install's own read worked."""
import time
import unittest
from unittest import mock

from strata_control import fetch, transfer
from tests.terminal.test_net_rule import BlackHole, Server, ok_body


class ReadSmallRetry(unittest.TestCase):
    def setUp(self):
        for p in (mock.patch.dict(fetch.RULE, {"gap": 0.05}), mock.patch.object(transfer, "FIRST_TRY_SECONDS", 0.3)):
            p.start()
            self.addCleanup(p.stop)
        fetch.GIVEN_UP.clear()

    def read(self, url):
        try:
            return transfer.read_small(url, timeout=1.0)
        except transfer.TransferError as exc:
            return exc

    def test_one_timeout_is_forgiven_and_the_first_wait_is_short(self):
        def behave(h, n):
            if n == 1:
                time.sleep(0.8)                              # longer than the first try (0.3 s), shorter than the second (1 s)
            ok_body(b"{}")(h, n)
        srv = Server(behave)
        self.addCleanup(srv.close)
        t0 = time.monotonic()
        self.assertEqual(self.read(srv.url()), b"{}")
        self.assertEqual(srv.requests, 2)
        self.assertLess(time.monotonic() - t0, 1.5)

    def test_two_timeouts_still_say_so(self):
        hole = BlackHole()
        self.addCleanup(hole.close)
        got = self.read(f"http://127.0.0.1:{hole.port}/feed.json")
        self.assertIsInstance(got, transfer.Unreachable)
        self.assertEqual(len(hole.held), 2)

    def test_an_answer_of_404_is_not_tried_again(self):
        def behave(h, n):
            h.send_response(404)
            h.send_header("Content-Length", "0")
            h.end_headers()
        srv = Server(behave)
        self.addCleanup(srv.close)
        got = self.read(srv.url())
        self.assertIsInstance(got, transfer.TransferError)
        self.assertIn("answered 404", str(got))
        self.assertEqual(srv.requests, 1)

    def test_a_good_first_answer_is_one_request(self):
        srv = Server(ok_body(b"{}"))
        self.addCleanup(srv.close)
        self.assertEqual((self.read(srv.url()), srv.requests), (b"{}", 1))

    def test_a_document_longer_than_the_limit_is_refused(self):
        srv = Server(ok_body(b"0123456789"))
        self.addCleanup(srv.close)
        with self.assertRaisesRegex(transfer.TransferError, "larger than 4 bytes"):
            transfer.read_small(srv.url(), limit=4)


if __name__ == "__main__":
    unittest.main()
