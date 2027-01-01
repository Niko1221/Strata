"""Discovering a running desktop app profile (app-*) from the Terminal CLI.

Strata.app serves under profile IDs such as ``app-1`` with empty overrides and
the actual port/key/model stored in ``runtime.status()["api_url"]`` and the
profile's ``source_config``. ``running_launches()``, ``launch_info()``, and
``strata config show`` should see it automatically while ``launch-*`` profiles
keep priority and ``strata launch --stop`` never touches ``app-*``.
"""
from __future__ import annotations

import io
import json
import os
import sys
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from tests.terminal.launch_support import Home  # noqa: E402


def _cfg(home: Home, name: str, *, key: str, port: int = 18500, host: str = "127.0.0.1",
         max_context: int = 262144) -> Path:
    path = home.base / f"{name}.run.json"
    path.write_text(json.dumps({
        "exe": str(home.base / "engine"),
        "tokenizer": str(home.base / "tok.json"),
        "args": ["--max-context", str(max_context)],
        "api_key": key,
        "model_name": name,
        "host": host,
        "port": port,
    }), encoding="utf-8")
    return path


def _profile(home: Home, pid: str, cfg: Path, overrides: dict | None = None) -> None:
    d = Path(home.env["STRATA_PROFILE_DIR"])
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{pid}.json").write_text(json.dumps({
        "schema_version": 1,
        "id": pid,
        "source_config": str(cfg),
        "overrides": overrides or {},
    }), encoding="utf-8")


class RunningAppProfileDiscovery(unittest.TestCase):
    def test_running_launches_and_launch_info_discover_app_profile(self):
        from strata_cli.launch import cmd
        with Home() as home:
            cfg = _cfg(home, "qwen4-35b-a3b-gsq-rco-iq3_s", key="sk-app-secret", port=18500, max_context=262144)
            _profile(home, "app-1", cfg, overrides={})
            st = {"state": "ready", "api_url": "http://127.0.0.1:18500"}
            with mock.patch("strata_control.runtime.status", return_value=st):
                rows = cmd.running_launches()
                info = cmd.launch_info()
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["name"], "app-1")
            self.assertEqual(rows[0]["profile"], "app-1")
            self.assertEqual(rows[0]["port"], 18500)
            self.assertEqual(rows[0]["url"], "http://127.0.0.1:18500")
            self.assertEqual(rows[0]["config"], str(cfg))
            self.assertIsNotNone(info)
            self.assertTrue(info["running"])
            self.assertEqual(info["url"], "http://127.0.0.1:18500")
            self.assertEqual(info["key"], "sk-app-secret")
            self.assertEqual(info["model"], "qwen4-35b-a3b-gsq-rco-iq3_s")
            self.assertEqual(info["context"], 262144)
            self.assertEqual(info["profile"], "app-1")

    def test_launch_profile_takes_precedence_over_app_profile(self):
        from strata_cli.launch import cmd
        with Home() as home:
            app_cfg = _cfg(home, "app-model", key="sk-app", port=18500)
            cli_cfg = _cfg(home, "cli-model", key="sk-cli", port=8080)
            _profile(home, "app-1", app_cfg, overrides={})
            _profile(home, "launch-office", cli_cfg, overrides={"port": 8080})

            def fake_status(pid: str):
                if pid == "app-1":
                    return {"state": "ready", "api_url": "http://127.0.0.1:18500"}
                return {"state": "ready", "api_url": "http://127.0.0.1:8080"}

            with mock.patch("strata_control.runtime.status", side_effect=fake_status):
                rows = cmd.running_launches()
                info = cmd.launch_info()
            self.assertEqual([r["profile"] for r in rows], ["launch-office", "app-1"])
            self.assertEqual(info["profile"], "launch-office")
            self.assertEqual(info["url"], "http://127.0.0.1:8080")

    def test_stop_all_does_not_stop_app_profile(self):
        from strata_cli.launch import cmd
        with Home() as home:
            app_cfg = _cfg(home, "app-model", key="sk-app", port=18500)
            _profile(home, "app-1", app_cfg, overrides={})
            with mock.patch("strata_control.runtime.stop") as stop_mock:
                buf = io.StringIO()
                with redirect_stdout(buf):
                    code = cmd._stop_all(None)
            self.assertEqual(code, 0)
            stop_mock.assert_not_called()

    def test_config_show_reflects_running_app_and_respects_explicit_url(self):
        from strata_cli.cli import main
        with Home() as home:
            cfg = _cfg(home, "app-model", key="sk-app", port=18500)
            _profile(home, "app-1", cfg, overrides={})
            st = {"state": "ready", "api_url": "http://127.0.0.1:18500"}
            with mock.patch("strata_control.runtime.status", return_value=st), \
                 mock.patch.dict(os.environ, {}, clear=False):
                os.environ.pop("STRATA_URL", None)
                os.environ.pop("STRATA_CONNECTION", None)
                os.environ.pop("STRATA_API_KEY", None)
                buf = io.StringIO()
                with redirect_stdout(buf):
                    code = main(["config", "show", "--json"])
                self.assertEqual(code, 0)
                payload = json.loads(buf.getvalue())["effective"]
                self.assertEqual(payload["url"], "http://127.0.0.1:18500")
                self.assertEqual(payload["origins"]["url"], "app")
                self.assertTrue(payload["credential_present"])
                self.assertEqual(payload["origins"]["credential_env"], "app")

                buf2 = io.StringIO()
                with redirect_stdout(buf2):
                    code2 = main(["config", "show", "--url", "http://127.0.0.1:9999", "--json"])
                self.assertEqual(code2, 0)
                payload2 = json.loads(buf2.getvalue())["effective"]
                self.assertEqual(payload2["url"], "http://127.0.0.1:9999")
                self.assertEqual(payload2["origins"]["url"], "flag")


if __name__ == "__main__":
    unittest.main()
