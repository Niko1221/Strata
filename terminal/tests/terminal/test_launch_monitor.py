"""The monitor as `strata launch` opens it: bin/strata monitor with the launch's extras (its Connect view, key 7, is drawn and tested in
terminal/crates/strata-monitor), the engine update between two monitor runs, and the quit question's answer (strata_cli/launch/app.py
run_monitor)."""

from __future__ import annotations

import json
import unittest
from pathlib import Path
from unittest import mock

from strata_cli.launch import app as launch_app

INFO = {"url": "http://127.0.0.1:8080", "urls": ["http://127.0.0.1:8080", "http://192.168.1.5:8080"], "key": "sk-strata-abcdefghijklmnop",
        "model": "qwen3.8-flash-next-iq3_xxs", "context": 32768, "profile": "launch-x", "name": "Demo"}


class MonitorLoop(unittest.TestCase):
    """run_monitor starts bin/strata monitor and does what it ends with: update, keep or stop."""

    def run_loop(self, actions, update="Nothing to update."):
        calls = []
        actions = list(actions)

        def fake_call(argv, env=None):
            calls.append((argv, env, json.loads(Path(argv[argv.index("--connect-info") + 1]).read_text(encoding="utf-8"))))
            result = Path(argv[argv.index("--launch-result") + 1])
            result.write_text(json.dumps(actions.pop(0)))
            return 0

        with mock.patch("subprocess.call", fake_call), \
                mock.patch.object(launch_app, "_engine_update", return_value=update), \
                mock.patch("strata_control.native_helpers.launcher", return_value=Path(__file__)), \
                mock.patch("strata_control.engine_update.start_daily_check"), \
                mock.patch("strata_control.runtime.stop") as stop, \
                mock.patch.object(launch_app.acc, "stop_tunnel"):
            code = launch_app.run_monitor(dict(INFO))
        return code, calls, stop

    def test_keep_leaves_the_server_running(self):
        code, calls, stop = self.run_loop([{"action": "keep"}])
        self.assertEqual(code, 0)
        stop.assert_not_called()
        argv, env, connect = calls[0]
        self.assertIn("monitor", argv)
        self.assertEqual(connect, {"url": INFO["url"], "urls": INFO["urls"], "model": INFO["model"], "context": INFO["context"]})
        self.assertEqual(argv[argv.index("--url") + 1], "http://127.0.0.1:8080")
        self.assertNotIn(INFO["key"], argv)                         # the key goes in the environment, never on the command line
        self.assertEqual(env[launch_app.MONITOR_KEY_ENV], INFO["key"])
        self.assertEqual(argv[argv.index("--credential-env") + 1], launch_app.MONITOR_KEY_ENV)

    def test_stop_stops_the_profile(self):
        code, _, stop = self.run_loop([{"action": "stop"}])
        self.assertEqual(code, 0)
        stop.assert_called_once_with("launch-x", timeout=180)

    def test_update_runs_then_the_monitor_shows_what_happened(self):
        code, calls, _ = self.run_loop([{"action": "update", "view": 7}, {"action": "keep"}], update="Engine updated to 0.2.32.")
        self.assertEqual(code, 0)
        self.assertEqual(calls[1][0][calls[1][0].index("--notice") + 1], "Engine updated to 0.2.32.")
        self.assertEqual(calls[1][0][calls[1][0].index("--view") + 1], "7")                  # back on the view u was pressed in


if __name__ == "__main__":
    unittest.main()
