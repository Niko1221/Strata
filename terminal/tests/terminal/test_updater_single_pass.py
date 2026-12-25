"""Single-pass `strata update` Control-first self-handoff + stale `127.0.0.1` server warning tests.

Proves:
1. Updating from an older Control (0.1.89 -> 0.1.90) when the feed also offers an engine update hands off
   automatically to the newly installed 0.1.90 Control inside ONE `strata update` invocation (both default
   and `--yes`), forwarding all update flags and installing the engine in the same pass.
2. Anti-loop guard (`--_after-control-update` / `STRATA_AFTER_CONTROL_UPDATE=1`) guarantees 0% infinite-loop risk.
3. A second `strata update` immediately afterward is a clean 0-download no-op.
4. If the new Control fails to launch, the updater fails gracefully with clear fallback instructions.
5. `setup.py::update_install()` warns clearly when a live `127.0.0.1` `strata serve` process is still running.
"""
from __future__ import annotations

import argparse
import contextlib
import http.server
import io
import json
import os
import shutil
import subprocess
import sys
import threading
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from strata_cli import handover, update_cmd  # noqa: E402
from strata_control import engine_component as ec, updater  # noqa: E402
from tests.terminal import update_fixture as fx  # noqa: E402
from tests.terminal.test_updater import UpdaterCase  # noqa: E402


def _make_stub_control_bundle(dst: Path, version: str, *, real_checkout: Path) -> Path:
    """Create a Control bundle whose `strata.py` records its invocation and runs the real CLI from `real_checkout`."""
    (dst / "strata_control").mkdir(parents=True, exist_ok=True)
    (dst / "strata_control" / "__init__.py").write_text("", encoding="utf-8")
    (dst / "VERSION").write_text(version + "\n", encoding="utf-8")
    script = f"""import json, os, sys
from pathlib import Path
if sys.argv[1:] == ["--version"]:
    print("strata {version} (stub)")
    raise SystemExit(0)
mark = os.environ.get("TEST_HANDOFF_LOG")
if mark:
    with open(mark, "a", encoding="utf-8") as fh:
        fh.write(json.dumps({{
            "control": "{version}",
            "argv": sys.argv[1:],
            "after_env": os.environ.get("STRATA_AFTER_CONTROL_UPDATE"),
            "handover_env": os.environ.get("STRATA_HANDOVER"),
        }}) + "\\n")
sys.path.insert(0, {str(real_checkout)!r})
from strata_cli.cli import main
raise SystemExit(main(sys.argv[1:]))
"""
    (dst / "strata.py").write_text(script, encoding="utf-8")
    return dst


def _parse_update(argv: list[str]) -> argparse.Namespace:
    from strata_cli import cli
    return cli.parser().parse_args(argv)


class SinglePassUpdateTests(UpdaterCase):
    def _publish_control_and_engine(self, control_ver: str, engine_ver: str):
        from feed_tool import build_feed, pack_control, pack_engine
        shutil.rmtree(self.release, ignore_errors=True)
        self.release.mkdir()
        eng_out = self.release / "engine"
        ctl_out = self.release / "control"
        eng_out.mkdir()
        ctl_out.mkdir()
        self.sequence += 1
        eng_folder = fx.build_package(self.root / f"pub-{self.sequence}-{engine_ver}", engine_ver, engine_source=fx.GOOD_ENGINE, key=self.key)
        pack_engine(eng_folder, eng_out)
        bundle = _make_stub_control_bundle(self.root / f"ctl-{self.sequence}-{control_ver}", control_ver, real_checkout=ROOT)
        pack_control(bundle, ctl_out, version=control_ver, platform=self.platform)
        build_feed(self.release, key=self.key, sequence=self.sequence, engine_dir=eng_out, control_dir=ctl_out)

    def _seed_old_control(self, version: str = "0.1.89"):
        cdir = self.components / "control" / version
        cdir.mkdir(parents=True, exist_ok=True)
        (cdir / "VERSION").write_text(version + "\n", encoding="utf-8")
        (self.components / "control" / "active.json").write_text(
            json.dumps({"version": version, "folder": version}), encoding="utf-8"
        )

    def test_single_pass_hands_off_from_old_control_to_new_control_and_updates_engine(self):
        self.install_current("0.1.89")
        self._seed_old_control("0.1.89")
        self._publish_control_and_engine("0.1.90", "0.1.90")
        handoff_log = self.root / "handoff.jsonl"
        for extra_flags in ([], ["--yes"]):
            with self.subTest(flags=extra_flags):
                if extra_flags:
                    # reset to 0.1.89 for the --yes case
                    shutil.rmtree(self.components, ignore_errors=True)
                    shutil.rmtree(self.root / "inst-0.1.89", ignore_errors=True)
                    self.components.mkdir()
                    self.install_current("0.1.89")
                    self._seed_old_control("0.1.89")
                    handoff_log.unlink(missing_ok=True)
                    updater._ENGINE_MEMO.clear()
                argv = ["update", *extra_flags, "--feed", self.server.url + "/strata-feed.json",
                        "--components-dir", str(self.components), "--model-config", str(self.config)]
                env = {
                    **os.environ,
                    "TEST_HANDOFF_LOG": str(handoff_log),
                    "STRATA_COMPONENTS_DIR": str(self.components),
                }
                env.pop(update_cmd.ENV_AFTER_CONTROL_UPDATE, None)
                env.pop(handover.ENV_OFF, None)
                buf = io.StringIO()
                with mock.patch.dict(os.environ, env, clear=True), \
                        mock.patch.object(sys, "argv", ["strata.py", *argv]), \
                        mock.patch.object(updater, "detect_hardware", return_value=self.hardware), \
                        mock.patch.object(updater, "serving_now", return_value=[]), \
                        contextlib.redirect_stdout(buf):
                    rc = update_cmd.run(_parse_update(argv))
                self.assertEqual(rc, 0, buf.getvalue())
                # 1. Control updated to 0.1.90
                self.assertEqual(updater.active_control(self.components)["version"], "0.1.90")
                # 2. New Control 0.1.90 ran automatically in the SAME invocation with anti-loop guards
                entries = [json.loads(ln) for ln in handoff_log.read_text(encoding="utf-8").splitlines() if ln.strip()]
                self.assertEqual(len(entries), 1, entries)
                self.assertEqual(entries[0]["control"], "0.1.90")
                self.assertEqual(entries[0]["after_env"], "1")
                self.assertEqual(entries[0]["handover_env"], "1")
                self.assertIn(update_cmd.FLAG_AFTER_CONTROL_UPDATE, entries[0]["argv"])
                for f in extra_flags:
                    self.assertIn(f, entries[0]["argv"])
                # 3. Engine updated to 0.1.90 in the SAME single `strata update` call!
                self.assertEqual(self.resolved(), "0.1.90")
                self.assertIn("continuing update with Control 0.1.90", buf.getvalue())

                # 4. A second `strata update` right after is a clean 0-download no-op
                before_archives = len(self.archive_requests())
                buf2 = io.StringIO()
                with mock.patch.dict(os.environ, env, clear=True), \
                        mock.patch.object(sys, "argv", ["strata.py", *argv]), \
                        mock.patch.object(updater, "detect_hardware", return_value=self.hardware), \
                        mock.patch.object(updater, "serving_now", return_value=[]), \
                        contextlib.redirect_stdout(buf2):
                    rc2 = update_cmd.run(_parse_update(argv))
                self.assertEqual(rc2, 0, buf2.getvalue())
                self.assertEqual(len(self.archive_requests()), before_archives, "second update must download nothing")
                entries_after = [json.loads(ln) for ln in handoff_log.read_text(encoding="utf-8").splitlines() if ln.strip()]
                self.assertEqual(len(entries_after), 1, "second update must not re-handoff")

    def test_anti_loop_guard_prevents_reexec_when_already_after_control_update(self):
        self.install_current("0.1.89")
        self._seed_old_control("0.1.89")
        self._publish_control_and_engine("0.1.90", "0.1.90")
        argv = ["update", "--yes", "--feed", self.server.url + "/strata-feed.json",
                "--components-dir", str(self.components), "--model-config", str(self.config)]
        with mock.patch.dict(os.environ, {update_cmd.ENV_AFTER_CONTROL_UPDATE: "1"}), \
                mock.patch.object(update_cmd, "run_control_handoff", side_effect=AssertionError("must never re-exec when guard is set")), \
                mock.patch.object(updater, "detect_hardware", return_value=self.hardware), \
                mock.patch.object(updater, "serving_now", return_value=[]), \
                contextlib.redirect_stdout(io.StringIO()):
            rc = update_cmd.run(_parse_update(argv))
        self.assertEqual(rc, 0)
        self.assertEqual(self.resolved(), "0.1.90")
        self.assertEqual(updater.active_control(self.components)["version"], "0.1.90")

    def test_graceful_fallback_when_new_control_fails_to_spawn(self):
        self._seed_old_control("0.1.90")
        (self.components / "control" / "0.1.90" / "strata.py").write_text("pass\n", encoding="utf-8")
        a = _parse_update(["update", "--yes", "--components-dir", str(self.components)])
        out = {"control_handoff": {"version": "0.1.90", "folder": str(self.components / "control" / "0.1.90")}}
        err = io.StringIO()
        def boom(*_args, **_kwargs):
            raise OSError(13, "Permission denied")
        with contextlib.redirect_stderr(err):
            rc = update_cmd.run_control_handoff(self.components, a, out, machine=False, runner=boom)
        self.assertEqual(rc, 6)
        self.assertIn("Control 0.1.90 was installed", err.getvalue())
        self.assertIn("strata update", err.getvalue())


class MonitorHandoffFailureTests(UpdaterCase):
    def line(self, script: str | None = None) -> str:
        """The monitor's line after Control 0.1.90 went in and its engine pass (a real child process) failed."""
        from strata_control import engine_update
        bundle = _make_stub_control_bundle(self.components / "control" / "0.1.90", "0.1.90", real_checkout=ROOT)
        if script:
            (bundle / "strata.py").write_text(script, encoding="utf-8")
        ctx = argparse.Namespace(components=self.components, source=None, environ=dict(os.environ))
        handoff = engine_update._flow_control_handoff(ctx, lambda text: None, lambda event: None, feed=str(self.root / "no-feed" / "strata-feed.json"))
        handed = handoff({"control_handoff": {"version": "0.1.90"}})
        self.assertNotEqual(handed["exit_code"], 0)
        return engine_update.summary({"results": [{"component": "control", "status": "updated", "installed_after": "0.1.90"}, *handed["results"]]})

    def test_the_childs_error_is_shown(self):
        line = self.line()
        self.assertTrue(line.startswith("Control is now 0.1.90; Engine was not changed: "), line)
        self.assertIn("feed", line)

    def test_a_child_that_dies_without_a_word_is_a_failed_engine_too(self):
        self.assertIn("Engine was not changed: the update ended with code 3", self.line("raise SystemExit(3)"))

    def test_a_results_row_wins(self):
        self.assertIn("Engine was not changed: bad hash", self.line(
            "import json\nprint(json.dumps({'error': {'message': 'other'}}))\n"
            "print(json.dumps({'exit_code': 6, 'results': [{'component': 'engine', 'status': 'failed', 'error': 'bad hash'}]}))\nraise SystemExit(6)"))


class StaleLocalServerWarningTests(unittest.TestCase):
    def test_update_install_warns_when_live_127_server_is_running(self):
        import setup as S

        class _HealthHandler(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                if self.path == "/health":
                    body = json.dumps({"status": "ok", "model": "qwen4-35b-a3b"}).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                else:
                    self.send_response(404)
                    self.end_headers()

            def log_message(self, *_args):
                pass

        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _HealthHandler)
        port = srv.server_address[1]
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        self.addCleanup(srv.server_close)
        self.addCleanup(srv.shutdown)

        import tempfile
        with tempfile.TemporaryDirectory(prefix="strata-stale-srv-") as tmp:
            cfg_path = Path(tmp) / "strata-test.json"
            cfg = {
                "exe": str(Path(tmp) / "strata"),
                "args": [],
                "model_name": "qwen4-test",
                "port": port,
                "state_epoch": 999,
            }
            cfg_path.write_text(json.dumps(cfg), encoding="utf-8")
            warnings: list[str] = []
            ns = argparse.Namespace(prebuilt=None, build=False, data_dir=None, models_dir=None)
            with mock.patch.object(S, "model_config", return_value=True), \
                    mock.patch.object(S, "pip_install"), \
                    mock.patch.object(S, "update_installed_engine"), \
                    mock.patch.object(S, "upgrade_config", side_effect=lambda p, c: c), \
                    mock.patch.object(S, "own_path_config", return_value=True), \
                    mock.patch.object(S, "inkling_dflash2_for_config"), \
                    mock.patch.object(S, "config_engine_version", return_value=(0, 1, 90)), \
                    mock.patch.object(S, "warn", side_effect=warnings.append), \
                    mock.patch.object(S, "ok"), \
                    mock.patch.object(S, "say"):
                rc = S.update_install([cfg_path], ns)
            self.assertEqual(rc, 0)
            self.assertTrue(
                any(f"127.0.0.1:{port}" in w and "restart" in w.lower() for w in warnings),
                f"Expected stale 127.0.0.1:{port} server warning, got: {warnings}",
            )


if __name__ == "__main__":
    unittest.main()
