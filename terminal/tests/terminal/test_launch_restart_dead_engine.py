"""#7586: a crash can leave the server process up with the engine gone (`/health` answers `loaded: false`, no model can
answer). `strata launch` reused that row all the same — "Already serving these choices" while nothing was loaded — so
`--restart` never restarted. The reuse now asks the running server whether its engine is alive: a dead one is restarted
by `--restart` (and named plainly without it, instead of the wrong "these choices are different")."""

import json
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from unittest import mock

from strata_cli.launch import settings as S
from strata_cli.launch.catalog import Catalog
from strata_cli.launch.runner import LaunchError, Runner
from tests.terminal.launch_support import HW_12, Home, catalog


class Health(BaseHTTPRequestHandler):
    """Answers `/health` the way the server does; `loaded` is set per test on the class."""

    loaded = True

    def do_GET(self):
        if self.path == "/health":
            body = json.dumps({"status": "ok", "loaded": self.loaded}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        else:
            self.send_response(404)
            self.end_headers()

    def log_message(self, *args):                    # noqa: N805 - quiet: the test's own output is the news
        pass


class RestartWithADeadEngine(unittest.TestCase):
    def setUp(self):
        self.home = Home().__enter__()
        self.addCleanup(self.home.__exit__, None, None, None)
        for patch in (mock.patch.object(Catalog, "hardware", lambda self, fresh=False: dict(HW_12, disk_free_gb=500.0)),
                      mock.patch.object(Catalog, "disk_free", lambda cat, path: 500.0)):
            patch.start()
            self.addCleanup(patch.stop)
        self.server = HTTPServer(("127.0.0.1", 0), Health)
        self.port = self.server.server_address[1]
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.addCleanup(self.server.shutdown)

    def runner(self, **kw):
        r = Runner(S.LaunchSettings(family="qwen", model="IQ3_XXS", context=32768, name="gyro", port=self.port),
                   catalog=catalog(), **kw)
        r.said = []
        r.emit_cb = lambda e: r.said.append(e.text)
        return r

    def own_row(self, r):
        return [{"profile": r.profile, "name": r.name, "port": self.port, "choices": r.choices()}]

    def test_a_live_engine_is_reused_as_before(self):
        Health.loaded = True
        r = self.runner()
        rows = self.own_row(r)
        with mock.patch.object(Runner, "serving_launches", lambda self: rows), \
                mock.patch.object(Runner, "ensure_engine", side_effect=AssertionError("a live engine must be reused")):
            out = r.run()
        self.assertTrue(out.reused)

    def test_a_dead_engine_is_not_reused_and_says_what_is_wrong(self):
        Health.loaded = False
        r = self.runner()
        rows = self.own_row(r)
        with mock.patch.object(Runner, "serving_launches", lambda self: rows), \
                mock.patch.object(Runner, "ensure_engine", side_effect=AssertionError("must not run")):
            with self.assertRaises(LaunchError) as caught:
                r.run()
        self.assertIn("its engine is not running", str(caught.exception))
        self.assertNotIn("these choices are different", str(caught.exception))

    def test_restart_stops_and_starts_a_server_whose_engine_is_dead(self):
        Health.loaded = False
        r = self.runner(restart=True)
        order = []

        class Reached(Exception):
            pass

        def model_step(self):
            order.append("prepare the model")
            raise Reached()
        rows = self.own_row(r)
        with mock.patch.object(Runner, "serving_launches", lambda self: rows), \
                mock.patch.object(Runner, "ensure_engine", lambda self: order.append("engine")), \
                mock.patch.object(Runner, "ensure_model", model_step), \
                mock.patch("strata_control.runtime.stop", side_effect=lambda n, timeout=0: order.append("stop " + n)), \
                mock.patch("strata_cli.launch.access.stop_tunnel"):
            with self.assertRaises(Reached):
                r.run()
        self.assertEqual(order, ["engine", "stop " + r.profile, "prepare the model"])

    def test_an_unreachable_health_answer_keeps_the_reuse(self):
        """A server that does not answer `/health` (a different key, a busy moment) is served as before: alive."""
        self.server.shutdown()                          # nothing listens on the launch's own port any more
        r = self.runner()
        rows = [{"profile": r.profile, "name": r.name, "port": self.port, "choices": r.choices()}]
        with mock.patch.object(Runner, "serving_launches", lambda self: rows), \
                mock.patch.object(Runner, "ensure_engine", side_effect=AssertionError("an unreadable answer reuses")):
            out = r.run()
        self.assertTrue(out.reused)

    def test_the_screens_ask_about_the_dead_engine_before_restarting(self):
        Health.loaded = False
        asked = []
        r = self.runner(confirm_restart=lambda question, detail: asked.append(question) or False)
        rows = self.own_row(r)
        with mock.patch.object(Runner, "serving_launches", lambda self: rows), \
                mock.patch.object(Runner, "ensure_engine", side_effect=AssertionError("must not run")):
            with self.assertRaises(LaunchError) as caught:
                r.run()
        self.assertEqual(caught.exception.code, 130)
        self.assertTrue(asked and "its engine is not running" in asked[0], asked)


if __name__ == "__main__":
    unittest.main()
