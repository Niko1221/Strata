"""The monitor as `strata launch` opens it: bin/strata monitor with the launch's extras, the Connect view (key 7) this module draws
between two monitor runs, its keys and the check, and the quit question's answer (strata_cli/launch/app.py run_monitor)."""

from __future__ import annotations

import asyncio
import json
import os
import unittest
from pathlib import Path
from unittest import mock

from strata_cli.launch import app as launch_app
from strata_cli.launch import check
from strata_cli.launch.connect_view import ConnectApp
from tests.terminal.launch_support import Home, text_of

INFO = {"url": "http://127.0.0.1:8080", "urls": ["http://127.0.0.1:8080", "http://192.168.1.5:8080"], "key": "sk-strata-abcdefghijklmnop",
        "model": "qwen3.8-flash-next-iq3_xxs", "context": 32768, "profile": "launch-x", "name": "Demo"}


def flat(app) -> str:
    return " ".join(text_of(app).split())


class Connect(unittest.TestCase):
    def run_app(self, coro, info=None, size=(120, 40), back=1):
        async def go():
            app = ConnectApp(info or dict(INFO), back=back)
            async with app.run_test(size=size) as pilot:
                await pilot.pause(0.3)
                result = await coro(app, pilot)
            return app, result
        return asyncio.run(go())

    def test_opencode_uses_only_the_current_models_vision_sample(self):
        def modalities(model, snapshot, chosen=""):
            app = ConnectApp({**INFO, "model": chosen}, snapshot=snapshot)
            config = json.loads(app._rendered()["files"][0]["text"])
            return config["providers"]["strata"]["models"][model]["capabilities"]["input"]

        self.assertEqual(modalities("strata", None), ["text"])
        self.assertEqual(modalities("vision-model", {"model": {"id": "vision-model", "vision": True}}), ["text", "image"])
        self.assertEqual(modalities("new-model", {"model": {"id": "new-model"}}), ["text"])
        self.assertEqual(modalities("selected-model", {"model": {"id": "different-model", "vision": True}}, "selected-model"), ["text"])

    def test_the_view_lists_every_app_and_masks_the_key(self):
        async def case(app, pilot):
            t = text_of(app)
            self.assertIn("Connect an app", t)
            self.assertIn("URL http://127.0.0.1:8080/v1", t)
            self.assertIn("also reachable at http://192.168.1.5:8080/v1", t)
            self.assertIn("key sk-strata-", t)
            self.assertNotIn("abcdefghijklmnop", t)                      # masked until k
            for name in ("OpenCode", "Codex CLI", "Claude Code", "Cline", "oh-my-pi", "pi (pi.dev)", "Hermes Agent", "OpenClaw", "DeepSeek Harness"):
                self.assertIn(name, t)
            for words in ("Vendor tested", "This server", "Not checked", "opencode 2.2.3", "OpenCode setup", "~/.config/opencode/opencode.json"):
                self.assertIn(words, t)
            await pilot.press("k")
            await pilot.pause(0.2)
            self.assertIn("abcdefghijklmnop", flat(app).replace("▒", ""))
        self.run_app(case)

    def test_escape_goes_back_to_the_view_it_came_from_and_1_to_6_to_that_view(self):
        app, _ = self.run_app(lambda app, pilot: pilot.press("escape"), back=4)
        self.assertEqual(app.result, ("view", 4))
        app, _ = self.run_app(lambda app, pilot: pilot.press("2"))
        self.assertEqual(app.result, ("view", 2))
        app, _ = self.run_app(lambda app, pilot: pilot.press("u"))
        self.assertEqual(app.result, ("update",))

    def test_q_asks_keep_or_stop(self):
        async def stop(app, pilot):
            await pilot.press("q")
            await pilot.pause(0.2)
            t = flat(app)
            self.assertIn("Leave the monitor?", t)
            self.assertIn("Keep serving in the background", t)
            self.assertIn("Stop serving and free the memory", t)
            await pilot.press("down", "enter")
            await pilot.pause(0.2)
        app, _ = self.run_app(stop)
        self.assertEqual(app.result, ("stop",))

        async def stay(app, pilot):
            await pilot.press("q", "escape")
            await pilot.pause(0.2)
            self.assertTrue(app.is_running)
        app, _ = self.run_app(stay)
        self.assertEqual(app.result, ("view", 1))

    def test_choosing_an_app_shows_its_limits_in_words(self):
        async def case(app, pilot):
            for _ in range(6):
                await pilot.press("down")
            await pilot.pause(0.2)
            t = flat(app)
            self.assertIn("Hermes Agent setup", t)
            self.assertIn("provider: lmstudio", t)
            self.assertIn("WARNING: Hermes is built for 64K or more", t)
            await pilot.press("down")
            await pilot.pause(0.2)
            self.assertIn("Node 24.16", flat(app))
            await pilot.press("down")
            await pilot.pause(0.2)
            self.assertIn("built into the Strata app", flat(app))
            await pilot.press("up", "up", "up", "up", "up", "up", "up", "up")
            await pilot.pause(0.2)
            self.assertIn("OpenCode setup", flat(app))
        self.run_app(case)

    def test_check_reports_each_step_and_the_row(self):
        results = [check.Check("prompt", True, "It answered: 'pong'.", 1.0), check.Check("tool call", False, "The model answered in words and did not call the tool.", 2.0)]
        with mock.patch.object(check, "run_checks", return_value=results):
            async def case(app, pilot):
                await pilot.press("h")
                for _ in range(30):
                    await pilot.pause(0.1)
                    if "Failed (1/2)" in text_of(app):
                        break
                t = flat(app)
                self.assertIn("Failed (1/2)", t)
                self.assertIn("prompt: It answered: 'pong'.", t)
                self.assertIn("did not call the tool", t)
            self.run_app(case)

    def test_write_asks_then_writes_with_a_backup(self):
        with Home():
            target = Path(os.environ["HOME"]) / ".config" / "opencode" / "opencode.json"
            target.parent.mkdir(parents=True)
            target.write_text(json.dumps({"theme": "dark"}))

            async def case(app, pilot):
                await pilot.press("w")
                await pilot.pause(0.2)
                self.assertIn("Write OpenCode's settings?", flat(app))
                self.assertIn("copied to a backup first", flat(app))
                await pilot.press("enter")
                await pilot.pause(0.3)
            self.run_app(case)
            data = json.loads(target.read_text())
            self.assertEqual(data["theme"], "dark")
            self.assertIn("strata", data["providers"])
            self.assertEqual(len(list(target.parent.glob("opencode.json.strata-bak-*"))), 1)

    def test_write_can_be_declined(self):
        with Home():
            target = Path(os.environ["HOME"]) / ".config" / "opencode" / "opencode.json"

            async def case(app, pilot):
                await pilot.press("w", "down", "enter")
                await pilot.pause(0.2)
            self.run_app(case)
            self.assertFalse(target.exists())

    def test_copy_does_not_crash(self):
        async def case(app, pilot):
            await pilot.press("c")
            await pilot.pause(0.2)
            self.assertTrue("Copied" in flat(app) or "does not allow copying" in flat(app))
        self.run_app(case)


class MonitorLoop(unittest.TestCase):
    """run_monitor starts bin/strata monitor and does what it ends with: connect, update, keep or stop."""

    def run_loop(self, actions, connect_results=(), update="Nothing to update."):
        calls = []
        actions = list(actions)

        def fake_call(argv, env=None):
            calls.append((argv, env))
            result = Path(argv[argv.index("--launch-result") + 1])
            result.write_text(json.dumps(actions.pop(0)))
            return 0

        connects = list(connect_results)

        class FakeConnect:
            def __init__(self, info, back=1, color="auto", snapshot=None):
                self.back = back
                self.result = connects.pop(0)

            def run(self):
                return None

        with mock.patch("subprocess.call", fake_call), \
                mock.patch("strata_cli.launch.connect_view.ConnectApp", FakeConnect), \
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
        argv, env = calls[0]
        self.assertIn("monitor", argv)
        self.assertEqual(argv[argv.index("--url") + 1], "http://127.0.0.1:8080")
        self.assertNotIn(INFO["key"], argv)                         # the key goes in the environment, never on the command line
        self.assertEqual(env[launch_app.MONITOR_KEY_ENV], INFO["key"])
        self.assertEqual(argv[argv.index("--credential-env") + 1], launch_app.MONITOR_KEY_ENV)

    def test_stop_stops_the_profile(self):
        code, _, stop = self.run_loop([{"action": "stop"}])
        self.assertEqual(code, 0)
        stop.assert_called_once_with("launch-x", timeout=180)

    def test_connect_then_back_to_the_view_it_names(self):
        code, calls, _ = self.run_loop([{"action": "connect", "view": 3}, {"action": "keep"}], [("view", 5)])
        self.assertEqual(code, 0)
        self.assertEqual(calls[1][0][calls[1][0].index("--view") + 1], "5")

    def test_update_runs_then_the_monitor_shows_what_happened(self):
        code, calls, _ = self.run_loop([{"action": "update"}, {"action": "keep"}], update="Engine updated to 0.2.32.")
        self.assertEqual(code, 0)
        self.assertEqual(calls[1][0][calls[1][0].index("--notice") + 1], "Engine updated to 0.2.32.")


if __name__ == "__main__":
    unittest.main()
