"""Regression tests for #12928: auto-opened launch monitor resolves STRATA_API_KEY and api_key_env."""

from __future__ import annotations

import json
import os
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock

from strata_cli.launch import app as launch_app
from strata_cli.launch import settings as S
from strata_cli.launch.runner import Result


class _AuthTelemetryServer:
    """Minimal loopback /v1/telemetry endpoint requiring a specific Bearer token."""

    def __init__(self, expected_token: str):
        self.expected_token = expected_token
        self.seen_auth: list[str | None] = []
        parent = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                auth = self.headers.get("Authorization")
                parent.seen_auth.append(auth)
                if auth == f"Bearer {parent.expected_token}":
                    body = json.dumps({"schema_version": 1, "status": "ok"}).encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                else:
                    self.send_response(401)
                    self.end_headers()

            def log_message(self, *args):
                pass

        self._httpd = HTTPServer(("127.0.0.1", 0), Handler)
        self.port = self._httpd.server_address[1]
        self.url = f"http://127.0.0.1:{self.port}"
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._httpd.shutdown()
        self._httpd.server_close()


class _FakeMonitor:
    stop_requested = False

    def __init__(self, endpoint, *args, info=None, **kwargs):
        self.endpoint = endpoint
        self.info = info

    def run(self):
        self.endpoint.snapshot()


class LaunchMonitorApiKeyTests(unittest.TestCase):
    def _run_with_fake_monitor(self, info: dict):
        captured: list[_FakeMonitor] = []

        def factory(endpoint, *args, **kwargs):
            m = _FakeMonitor(endpoint, *args, **kwargs)
            captured.append(m)
            return m

        with mock.patch("strata_cli.launch.monitor_ext.LaunchMonitor", side_effect=factory):
            rc = launch_app.run_monitor(info)
        self.assertEqual(rc, 0)
        return captured[0]

    def test_env_only_strata_api_key_authenticates_monitor(self):
        with _AuthTelemetryServer("env-secret-123") as srv:
            res = Result("launch-p", [srv.url], None, None, [], "")
            info = launch_app._info_for(res, S.LaunchSettings(port=srv.port))
            with mock.patch.dict(os.environ, {"STRATA_API_KEY": "env-secret-123"}, clear=False):
                mon = self._run_with_fake_monitor(info)
            self.assertEqual(mon.endpoint.credential, "env-secret-123")
            self.assertIsNone(mon.info["key"])
            self.assertEqual(srv.seen_auth, ["Bearer env-secret-123"])

    def test_env_strata_api_key_beats_different_preset_key(self):
        with _AuthTelemetryServer("env-wins-456") as srv:
            res = Result("launch-p", [srv.url], "stale-preset-key", None, [], "")
            info = launch_app._info_for(res, S.LaunchSettings(port=srv.port))
            with mock.patch.dict(os.environ, {"STRATA_API_KEY": "env-wins-456"}, clear=False):
                mon = self._run_with_fake_monitor(info)
            self.assertEqual(mon.endpoint.credential, "env-wins-456")
            self.assertEqual(mon.info["key"], "stale-preset-key")
            self.assertEqual(srv.seen_auth, ["Bearer env-wins-456"])

    def test_custom_api_key_env_from_config_authenticates_monitor(self):
        with TemporaryDirectory() as tmp, _AuthTelemetryServer("custom-env-789") as srv:
            cfg_path = Path(tmp) / "run.json"
            cfg_path.write_text(json.dumps({"model_name": "qwen", "api_key_env": "MY_STRATA_KEY"}), encoding="utf-8")
            res = Result("launch-p", [srv.url], None, None, [], str(cfg_path))
            info = launch_app._info_for(res, S.LaunchSettings(port=srv.port))
            env = {k: v for k, v in os.environ.items() if k != "STRATA_API_KEY"}
            env["MY_STRATA_KEY"] = "custom-env-789"
            with mock.patch.dict(os.environ, env, clear=True):
                mon = self._run_with_fake_monitor(info)
            self.assertEqual(mon.endpoint.credential, "custom-env-789")
            self.assertEqual(srv.seen_auth, ["Bearer custom-env-789"])

    def test_preset_key_used_when_env_unset_and_none_ignored(self):
        env = {k: v for k, v in os.environ.items() if k != "STRATA_API_KEY"}
        with mock.patch.dict(os.environ, env, clear=True):
            self.assertEqual(launch_app._monitor_key({"key": "preset-only"}), "preset-only")
            self.assertIsNone(launch_app._monitor_key({"key": "none"}))
            self.assertIsNone(launch_app._monitor_key({"key": ""}))


if __name__ == "__main__":
    unittest.main()
