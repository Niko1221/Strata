"""The network rule's note of refused hosts (owner 11-11, "Remembering refused update feeds on Windows": Ok): a feed host that REFUSED the connection
is remembered on disk for 6 hours, in Strata's own state folder, host:port and the time only.  Only automatic reads (`automatic=True`) read the note;
a read the person asked for by name ignores it; the first answer from the host removes it; a damaged or unreadable note is no note, without a message.
strata-fetch keeps it (terminal/crates/strata-net/src/rule.rs, whose own tests cover the note's bookkeeping); these tests drive it from Python.

Windows needs about 2.0 s to report a refused connection (measured 2.03-2.04 s on the owner PC, owner-20261110-2003-a8da); a launch of a model
with its own engine shape read the feed on every start, so a PC behind a dead proxy paid that on every start.  Every test here works in a state
folder of its own."""

from __future__ import annotations

import json
import os
import tempfile
import time
import unittest
from unittest import mock

from strata_control import fetch, paths, transfer
from tests.terminal.test_net_rule import BlackHole, Server, ok_body, refused_port


class Base(unittest.TestCase):
    def setUp(self):
        t = tempfile.TemporaryDirectory(prefix="strata-refused-")
        self.addCleanup(t.cleanup)
        for p in (mock.patch.dict(os.environ, {"XDG_STATE_HOME": t.name, "LOCALAPPDATA": t.name}),
                  mock.patch.dict(fetch.RULE, {"tries": [0.3, 0.6], "gap": 0.05})):
            p.start()
            self.addCleanup(p.stop)
        self.note = paths.state_base() / "net" / "refused-hosts.json"
        fetch.GIVEN_UP.clear()
        self.addCleanup(fetch.GIVEN_UP.clear)

    def noted(self) -> dict:
        return json.loads(self.note.read_text(encoding="utf-8")) if self.note.exists() else {}

    def write(self, hosts: dict) -> None:
        self.note.parent.mkdir(parents=True, exist_ok=True)
        self.note.write_text(json.dumps(hosts), encoding="utf-8")


class TheNote(Base):
    def test_a_refusal_is_noted_by_host_port_and_time_in_the_state_folder(self):
        port = refused_port()
        before = time.time()
        with self.assertRaises(fetch.NetFailure) as cm:
            fetch.request(f"http://127.0.0.1:{port}/strata-feed.json")
        self.assertEqual(cm.exception.kind, "offline")
        hosts = self.noted()
        self.assertEqual(list(hosts), [f"127.0.0.1:{port}"])
        self.assertLessEqual(before - 1, hosts[f"127.0.0.1:{port}"])
        self.assertLessEqual(hosts[f"127.0.0.1:{port}"], time.time() + 1)

    def test_an_automatic_read_of_a_noted_host_does_not_connect(self):
        srv = Server(ok_body(b"{}"))
        self.addCleanup(srv.close)
        self.write({f"127.0.0.1:{srv.port}": time.time() - 60})
        with self.assertRaises(fetch.NetFailure) as cm:
            fetch.request(srv.url(), automatic=True)
        self.assertEqual((cm.exception.kind, srv.requests), ("offline", 0), "the automatic read failed at once, without a connection")
        self.assertIn("could not connect", cm.exception.headline("the update feed"), "the same offline words as a refusal")

    def test_a_read_asked_for_by_name_ignores_the_note_and_its_answer_removes_the_host(self):
        srv = Server(ok_body(b"{}"))
        self.addCleanup(srv.close)
        self.write({f"127.0.0.1:{srv.port}": time.time() - 60, "other.example:443": time.time() - 60})
        self.assertEqual(fetch.request(srv.url()).body, b"{}")
        self.assertEqual(srv.requests, 1)
        self.assertEqual(list(self.noted()), ["other.example:443"], "the first answer removes the host, and only it")
        self.assertEqual(fetch.request(srv.url(), automatic=True).body, b"{}")

    def test_an_http_error_also_removes_the_host(self):
        def missing(h, n):
            h.send_response(404)
            h.send_header("Content-Length", "0")
            h.end_headers()
        srv = Server(missing)
        self.addCleanup(srv.close)
        self.write({f"127.0.0.1:{srv.port}": time.time() - 60})
        with self.assertRaises(fetch.HttpError):
            fetch.request(srv.url())
        self.assertFalse(self.note.exists(), "the last host gone: the note goes too")

    def test_after_six_hours_or_with_a_clock_that_went_back_the_host_is_asked_again(self):
        srv = Server(ok_body(b"{}"))
        self.addCleanup(srv.close)
        for at in (time.time() - 6 * 3600 - 5, time.time() + 3600):
            self.write({f"127.0.0.1:{srv.port}": at})
            self.assertEqual(fetch.request(srv.url(), automatic=True).body, b"{}")
        self.assertEqual(srv.requests, 2)

    def test_only_a_refusal_is_noted(self):
        hole = BlackHole()
        self.addCleanup(hole.close)
        with self.assertRaises(fetch.NetFailure):
            fetch.request(f"http://127.0.0.1:{hole.port}/x")
        with mock.patch.dict(os.environ), self.assertRaises(fetch.NetFailure):
            for name in ("ALL_PROXY", "all_proxy", "HTTPS_PROXY", "https_proxy", "HTTP_PROXY", "http_proxy"):
                os.environ.pop(name, None)
            fetch.request("http://strata-test.invalid/x")
        self.assertFalse(self.note.exists(), "no DNS answer and a timeout are not refusals")

    def test_a_damaged_or_unreadable_note_is_no_note(self):
        srv = Server(ok_body(b"{}"))
        self.addCleanup(srv.close)
        self.note.parent.mkdir(parents=True)
        for text in ("{not json", "[1, 2]", f'{{"127.0.0.1:{srv.port}": "yesterday"}}', f'{{"127.0.0.1:{srv.port}": true}}'):
            self.note.write_text(text, encoding="utf-8")
            self.assertEqual(fetch.request(srv.url(), automatic=True).body, b"{}", text)
        port = refused_port()
        self.note.write_text("{not json", encoding="utf-8")
        with self.assertRaises(fetch.NetFailure):
            fetch.request(f"http://127.0.0.1:{port}/x")
        self.assertEqual(list(self.noted()), [f"127.0.0.1:{port}"], "a damaged note is replaced by a good one")
        self.note.unlink()
        self.note.mkdir()                                    # a folder where the note should be: cannot be read or written
        with self.assertRaises(fetch.NetFailure):
            fetch.request(f"http://127.0.0.1:{port}/x", automatic=True)
        self.assertTrue(self.note.is_dir())


class RealSocket(Base):
    def test_a_refused_loopback_port_costs_its_wait_once_then_nothing(self):
        url = f"http://127.0.0.1:{refused_port()}/strata-feed.json"
        with mock.patch.dict(fetch.RULE, clear=True):
            t0 = time.monotonic()
            with self.assertRaises(transfer.Unreachable):
                transfer.read_small(url, timeout=5, automatic=True)
            first = time.monotonic() - t0
            t0 = time.monotonic()
            with self.assertRaises(transfer.Unreachable):
                transfer.read_small(url, timeout=5, automatic=True)
            second = time.monotonic() - t0
            t0 = time.monotonic()
            with self.assertRaises(transfer.Unreachable):
                transfer.read_small(url, timeout=5)              # asked for by name: it tries again
            explicit = time.monotonic() - t0
        print(f"refused loopback: first {first:.3f} s, second (noted) {second:.3f} s, explicit {explicit:.3f} s")
        self.assertLess(second, 0.5)
        if os.name == "nt":                                      # Windows reports a refusal after about 2 s: the note saves exactly that
            self.assertGreater(first, 1.0)
            self.assertGreater(explicit, 1.0)


if __name__ == "__main__":
    unittest.main()
