import hashlib
import json
import os
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock

from strata_control import shared


class SharedSettingsTest(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_round_trip_each_section(self):
        path = self.dir / "app-settings.json"
        shared.merge({"serving": {"api_key": "sk-1", "port": 8080}}, "cli", path=path, now=10.0)
        shared.merge({"setup": {"complete": True, "priority": "speed"}}, "gui", path=path, now=11.0)
        data = shared.read(path)
        self.assertEqual(data["serving"]["api_key"], "sk-1")
        self.assertEqual(data["serving"]["writer"], "cli")
        self.assertTrue(data["setup"]["complete"])
        self.assertEqual(data["setup"]["writer"], "gui")
        self.assertEqual(data["schema_version"], 1)

    def test_stale_writer_is_refused(self):
        path = self.dir / "app-settings.json"
        shared.merge({"serving": {"api_key": "new"}}, "gui", path=path, now=20.0)
        result = shared.merge({"serving": {"api_key": "old"}}, "cli", path=path, now=19.0)
        self.assertFalse(result["changed"])
        self.assertTrue(result["conflict"])
        self.assertEqual(shared.read(path)["serving"]["api_key"], "new")

    def test_import_from_app_excludes_chats(self):
        app = self.dir / "app-settings.json"
        terminal = self.dir / "settings.json"
        state = self.dir / "state.json"
        app.write_text(json.dumps({"serving": {"api_key": "sk-gui", "updated_at": 30.0, "writer": "gui"}}))
        state.write_text(json.dumps({"serving": {"apiKey": "sk-gui"}, "setup": {"complete": True}, "chats": [{"private": "no"}]}))
        result = shared.import_existing(app_file=app, terminal_file=terminal, state_file=state, now=31.0)
        self.assertTrue(result["imported"])
        self.assertTrue(Path(result["backup"]).exists())
        data = shared.read(app)
        self.assertTrue(data["setup"]["complete"])
        self.assertNotIn("no", json.dumps(data))
        self.assertNotIn("chats", data)

    def test_import_is_idempotent_and_keeps_a_backup(self):
        app = self.dir / "app-settings.json"
        state = self.dir / "state.json"
        app.write_text(json.dumps({}))
        state.write_text(json.dumps({"serving": {"apiKey": "sk-gui"}}))
        first = shared.import_existing(app_file=app, terminal_file=self.dir / "none", state_file=state, now=41.0)
        again = shared.import_existing(app_file=app, terminal_file=self.dir / "none", state_file=state, now=42.0)
        self.assertTrue(first["imported"])
        self.assertTrue(Path(first["backup"]).exists())
        self.assertFalse(again["imported"])

    def test_app_only_and_cli_only_files_keep_their_shape(self):
        path = self.dir / "app-settings.json"
        path.write_text(json.dumps({"data_dir": "/models", "installs": ["/i"], "unknown": {"keep": 1}}))
        shared.merge({"serving": {"api_key": "sk"}}, "cli", path=path, now=50.0)
        data = shared.read(path)
        self.assertEqual(data["data_dir"], "/models")
        self.assertEqual(data["installs"], ["/i"])
        self.assertEqual(data["unknown"], {"keep": 1})
        self.assertEqual(os.stat(path).st_mode & 0o777, 0o600)

    def test_detect_no_files_is_none_clean_and_read_only(self):
        # Point the OLD Strata locations at this empty dir too, so the real
        # old shared/legacy files on this machine cannot leak into the result.
        with mock.patch.dict(os.environ, {"XDG_DATA_HOME": str(self.dir), "HOME": str(self.dir)}):
            result = shared.detect_link_state(app_file=self.dir / "app-settings.json",
                                              terminal_file=self.dir / "settings.json",
                                              state_file=self.dir / "state.json")
        self.assertEqual(result, {"state": "none", "clean": True, "app": {}, "terminal": {},
                                  "has_strata_config": False})
        self.assertEqual(list(self.dir.iterdir()), [])

    def test_detect_terminal_only_is_existing_clean_and_read_only(self):
        terminal = self.dir / "settings.json"
        text = json.dumps({"data_dir": "/models",
                           "serving": {"api_key": "sk-cli", "port": 8080, "updated_at": 100.0, "writer": "cli"}})
        terminal.write_text(text)
        result = shared.detect_link_state(app_file=self.dir / "app-settings.json",
                                          terminal_file=terminal,
                                          state_file=self.dir / "state.json")
        self.assertEqual(result["state"], "existing")
        self.assertTrue(result["clean"])
        self.assertEqual(result["app"], {})
        self.assertEqual(result["terminal"]["data_dir"], "/models")
        self.assertEqual(result["terminal"]["serving"]["api_key"], "sk-cli")
        self.assertEqual(terminal.read_text(), text)
        self.assertEqual(sorted(p.name for p in self.dir.iterdir()), ["settings.json"])

    def test_detect_differing_data_dir_is_conflict_and_not_clean(self):
        (self.dir / "app-settings.json").write_text(json.dumps({"data_dir": "/app-models"}))
        (self.dir / "settings.json").write_text(json.dumps({"data_dir": "/cli-models"}))
        result = shared.detect_link_state(app_file=self.dir / "app-settings.json",
                                          terminal_file=self.dir / "settings.json",
                                          state_file=self.dir / "state.json")
        self.assertEqual(result["state"], "conflict")
        self.assertFalse(result["clean"])

    def test_detect_recorded_link_mode_wins_over_conflict(self):
        (self.dir / "settings.json").write_text(json.dumps({"data_dir": "/cli-models"}))
        app = self.dir / "app-settings.json"
        app.write_text(json.dumps({"data_dir": "/app-models",
                                   "install_sync": {"link_mode": "separate", "link_source": "gui",
                                                    "updated_at": 100.0, "writer": "gui"}}))
        result = shared.detect_link_state(app_file=app, terminal_file=self.dir / "settings.json",
                                          state_file=self.dir / "state.json")
        self.assertEqual(result["state"], "separate")
        app.write_text(json.dumps({"data_dir": "/app-models",
                                   "install_sync": {"link_mode": "imported", "link_source": "gui",
                                                    "updated_at": 100.0, "writer": "gui"}}))
        result = shared.detect_link_state(app_file=app, terminal_file=self.dir / "settings.json",
                                          state_file=self.dir / "state.json")
        self.assertEqual(result["state"], "imported")

    def test_detect_app_only_is_existing_and_not_clean(self):
        (self.dir / "app-settings.json").write_text(
            json.dumps({"serving": {"port": 18500, "updated_at": 100.0, "writer": "gui"}}))
        result = shared.detect_link_state(app_file=self.dir / "app-settings.json",
                                          terminal_file=self.dir / "settings.json",
                                          state_file=self.dir / "state.json")
        self.assertEqual(result["state"], "existing")
        self.assertFalse(result["clean"])
        self.assertEqual(result["terminal"], {})

    def test_record_link_choice_merges_only_install_sync(self):
        app = self.dir / "app-settings.json"
        app.write_text(json.dumps({"schema_version": 1, "data_dir": "/models", "keep": {"mine": True},
                                   "serving": {"port": 18500, "updated_at": 90.0, "writer": "gui"}}))
        result = shared.record_link_choice("imported", writer="gui", app_file=app, now=100.0)
        self.assertTrue(result["changed"])
        self.assertFalse(result["conflict"])
        data = shared.read(app)
        self.assertEqual(data["data_dir"], "/models")
        self.assertEqual(data["keep"], {"mine": True})
        self.assertEqual(data["serving"]["port"], 18500)
        self.assertEqual(data["serving"]["updated_at"], 90.0)
        self.assertEqual(data["install_sync"]["link_mode"], "imported")
        self.assertEqual(data["install_sync"]["link_source"], "gui")
        self.assertEqual(data["install_sync"]["link_recorded_at"], 100.0)
        self.assertEqual(data["install_sync"]["writer"], "gui")
        self.assertEqual(data["install_sync"]["updated_at"], 100.0)
        self.assertEqual(os.stat(app).st_mode & 0o777, 0o600)
        detected = shared.detect_link_state(app_file=app, terminal_file=self.dir / "missing.json",
                                            state_file=self.dir / "missing-state.json")
        self.assertEqual(detected["state"], "imported")

    def test_record_link_choice_rejects_an_unknown_mode_and_writes_nothing(self):
        app = self.dir / "app-settings.json"
        with self.assertRaisesRegex(ValueError, "link mode"):
            shared.record_link_choice("bogus", writer="gui", app_file=app, now=100.0)
        self.assertFalse(app.exists())


class EnsureStartupLinkTest(unittest.TestCase):
    """CLI startup link decision (Task 4). ``clean`` from detect_link_state is app-side only, so these
    tests also cover the terminal-side derivation: a terminal carrying profiles/presets/installs (or a
    data_dir / real serving/setup key) is dirty even when Task 1 detection reports ``none``/``clean``."""

    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        # The Strats-owned app file: a path segment names The Strats, so
        # ensure_startup_link takes the strats branch (writes only here).
        self.app = self.dir / "The Strats" / "app-settings.json"
        self.app.parent.mkdir(parents=True, exist_ok=True)
        self.terminal = self.dir / "settings.json"
        self.state = self.dir / "state.json"

    def _hash(self, path):
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()

    def tearDown(self):
        self.tmp.cleanup()

    def _app_config(self):
        self.app.write_text(json.dumps({"data_dir": "/app-models",
                                         "serving": {"port": 18500, "updated_at": 10.0, "writer": "gui"}}))

    def _terminal_config(self):
        self.terminal.write_text(json.dumps({"data_dir": "/cli-models",
                                              "serving": {"port": 9000, "updated_at": 20.0, "writer": "cli"}}))
        self._terminal_hash = self._hash(self.terminal)

    def _conflict_setup(self):
        self._app_config()
        self._terminal_config()

    def _no_backups(self):
        self.assertEqual(list(self.dir.rglob("*.backup-*.json")), [])

    def _assert_separate_no_import(self):
        data = shared.read(self.app)
        self.assertEqual(data["install_sync"]["link_mode"], "separate")
        self.assertNotIn("imported_at", data["install_sync"])
        self.assertEqual(data["data_dir"], "/app-models")
        self.assertEqual(data["serving"]["port"], 18500)
        self._no_backups()
        if hasattr(self, "_terminal_hash"):
            self.assertEqual(self._hash(self.terminal), self._terminal_hash, "Terminal file must be byte-identical")

    def test_clean_terminal_adopts_app_config_silently_and_records_imported(self):
        self._app_config()  # terminal file missing: missing counts as clean
        ask = mock.Mock(side_effect=AssertionError("must not prompt"))
        notice = mock.Mock()
        shared.ensure_startup_link(app_file=self.app, terminal_file=self.terminal, state_file=self.state,
                                   interactive=True, ask=ask, notice=notice, now=100.0)
        ask.assert_not_called()
        notice.assert_not_called()
        data = shared.read(self.app)
        self.assertEqual(data["data_dir"], "/app-models")
        self.assertEqual(data["serving"]["port"], 18500)
        self.assertEqual(data["install_sync"]["link_mode"], "imported")
        self.assertIn("imported_at", data["install_sync"])
        self.assertFalse(self.terminal.exists())

    def test_recorded_imported_clean_terminal_adopts_silently_without_rerecording(self):
        self.app.write_text(json.dumps({"data_dir": "/app-models",
                                         "serving": {"port": 18500, "updated_at": 10.0, "writer": "gui"},
                                         "install_sync": {"link_mode": "imported", "link_source": "gui",
                                                        "link_recorded_at": 50.0, "updated_at": 50.0,
                                                        "writer": "gui"}}))
        ask = mock.Mock(side_effect=AssertionError("must not prompt"))
        notice = mock.Mock()
        shared.ensure_startup_link(app_file=self.app, terminal_file=self.terminal, state_file=self.state,
                                   interactive=True, ask=ask, notice=notice, now=100.0)
        ask.assert_not_called()
        notice.assert_not_called()
        data = shared.read(self.app)
        self.assertEqual(data["install_sync"]["link_mode"], "imported")
        self.assertEqual(data["install_sync"]["link_recorded_at"], 50.0)  # not re-recorded
        self.assertIn("imported_at", data["install_sync"])  # but the adopt import ran

    def test_recorded_separate_is_respected_and_touches_nothing(self):
        self.app.write_text(json.dumps({"data_dir": "/app-models",
                                         "serving": {"port": 18500, "updated_at": 10.0, "writer": "gui"},
                                         "install_sync": {"link_mode": "separate", "link_source": "gui",
                                                        "link_recorded_at": 50.0, "updated_at": 50.0,
                                                        "writer": "gui"}}))
        self._terminal_config()
        before = self.app.read_bytes()
        ask = mock.Mock(side_effect=AssertionError("must not prompt"))
        notice = mock.Mock()
        shared.ensure_startup_link(app_file=self.app, terminal_file=self.terminal, state_file=self.state,
                                   interactive=True, ask=ask, notice=notice, now=100.0)
        ask.assert_not_called()
        notice.assert_not_called()
        self.assertEqual(self.app.read_bytes(), before)
        self._no_backups()

    def test_conflict_prompt_l_imports_and_records_imported(self):
        self._conflict_setup()
        ask = mock.Mock(return_value="L")
        notice = mock.Mock()
        shared.ensure_startup_link(app_file=self.app, terminal_file=self.terminal, state_file=self.state,
                                   interactive=True, ask=ask, notice=notice, now=100.0)
        ask.assert_called_once()
        prompt = ask.call_args.args[0]
        self.assertIn("[L]ink to GUI setup", prompt)
        self.assertIn("[K]eep separate", prompt)
        notice.assert_not_called()
        data = shared.read(self.app)
        self.assertEqual(data["install_sync"]["link_mode"], "imported")
        self.assertIn("imported_at", data["install_sync"])
        self.assertEqual(self._hash(self.terminal), self._terminal_hash)

    def test_conflict_prompt_k_records_separate_and_imports_nothing(self):
        self._conflict_setup()
        ask = mock.Mock(return_value="K")
        notice = mock.Mock()
        shared.ensure_startup_link(app_file=self.app, terminal_file=self.terminal, state_file=self.state,
                                   interactive=True, ask=ask, notice=notice, now=100.0)
        ask.assert_called_once()
        notice.assert_not_called()
        self._assert_separate_no_import()

    def test_conflict_prompt_eof_records_separate_and_imports_nothing(self):
        self._conflict_setup()
        ask = mock.Mock(side_effect=EOFError)
        shared.ensure_startup_link(app_file=self.app, terminal_file=self.terminal, state_file=self.state,
                                   interactive=True, ask=ask, notice=mock.Mock(), now=100.0)
        ask.assert_called_once()
        self._assert_separate_no_import()

    def test_conflict_prompt_empty_or_invalid_records_separate(self):
        for index, answer in enumerate(("", "x")):
            with self.subTest(answer=answer):
                sub = self.dir / f"case{index}"
                sub.mkdir()
                app = sub / "The Strats" / "app.json"
                app.parent.mkdir(parents=True, exist_ok=True)
                terminal, state = sub / "settings.json", sub / "state.json"
                app.write_text(json.dumps({"data_dir": "/app-models",
                                           "serving": {"port": 18500, "updated_at": 10.0, "writer": "gui"}}))
                terminal.write_text(json.dumps({"data_dir": "/cli-models"}))
                ask = mock.Mock(return_value=answer)
                shared.ensure_startup_link(app_file=app, terminal_file=terminal, state_file=state,
                                           interactive=True, ask=ask, notice=mock.Mock(), now=100.0)
                ask.assert_called_once()
                data = shared.read(app)
                self.assertEqual(data["install_sync"]["link_mode"], "separate")
                self.assertNotIn("imported_at", data["install_sync"])
                self.assertEqual(list(sub.rglob("*.backup-*.json")), [])

    def test_conflict_noninteractive_never_prompts_records_separate_and_notices_once(self):
        self._conflict_setup()
        ask = mock.Mock(side_effect=AssertionError("must not prompt"))
        notices = []
        shared.ensure_startup_link(app_file=self.app, terminal_file=self.terminal, state_file=self.state,
                                   interactive=False, ask=ask, notice=notices.append, now=100.0)
        ask.assert_not_called()
        self.assertEqual(len(notices), 1)
        self.assertNotIn("\n", notices[0].strip("\n"))
        self.assertTrue(notices[0].strip())
        self._assert_separate_no_import()

    def test_conflict_default_interactive_comes_from_stdin_isatty(self):
        self._conflict_setup()
        import io

        class FakeStdin:
            def isatty(self):
                return False

        stderr = io.StringIO()
        with mock.patch.object(sys, "stdin", FakeStdin()), mock.patch.object(sys, "stderr", stderr), \
                mock.patch("builtins.input", side_effect=AssertionError("must not prompt")):
            shared.ensure_startup_link(app_file=self.app, terminal_file=self.terminal, state_file=self.state,
                                       now=100.0)
        lines = [line for line in stderr.getvalue().splitlines() if line.strip()]
        self.assertEqual(len(lines), 1)  # exactly one default notice line on stderr
        self._assert_separate_no_import()

    def test_conflict_default_ask_is_input(self):
        self._conflict_setup()

        class FakeStdin:
            def isatty(self):
                return True

        with mock.patch.object(sys, "stdin", FakeStdin()), \
                mock.patch("builtins.input", return_value="L") as ask:
            shared.ensure_startup_link(app_file=self.app, terminal_file=self.terminal, state_file=self.state,
                                       now=100.0)
        ask.assert_called_once()
        self.assertIn("[L]ink to GUI setup", ask.call_args.args[0])
        self.assertEqual(shared.read(self.app)["install_sync"]["link_mode"], "imported")

    def test_terminal_profiles_only_counts_as_dirty_conflict(self):
        self._app_config()
        self.terminal.write_text(json.dumps({"profiles": [{"name": "mine"}]}))
        ask = mock.Mock(return_value="K")
        shared.ensure_startup_link(app_file=self.app, terminal_file=self.terminal, state_file=self.state,
                                   interactive=True, ask=ask, notice=mock.Mock(), now=100.0)
        ask.assert_called_once()
        self._assert_separate_no_import()

    def test_nothing_on_either_side_keeps_legacy_import_without_recording(self):
        ask = mock.Mock(side_effect=AssertionError("must not prompt"))
        shared.ensure_startup_link(app_file=self.app, terminal_file=self.terminal, state_file=self.state,
                                   interactive=True, ask=ask, notice=mock.Mock(), now=100.0)
        ask.assert_not_called()
        data = shared.read(self.app)
        self.assertNotIn("serving", data)
        self.assertIn("imported_at", data.get("install_sync", {}))
        self.assertNotIn("link_mode", data.get("install_sync", {}))

    def test_recorded_imported_dirty_terminal_never_prompts_and_syncs_newest_folder(self):
        app_folder, cli_folder = self.dir / "app-models", self.dir / "cli-models"
        app_folder.mkdir(), cli_folder.mkdir()
        self.app.write_text(json.dumps({"data_dir": str(app_folder), "data_dir_at": 1000.0,
                                         "installs": ["keep-app"],
                                         "serving": {"port": 18500, "updated_at": 10.0, "writer": "gui"},
                                         "install_sync": {"link_mode": "imported", "link_source": "gui",
                                                        "link_recorded_at": 50.0, "updated_at": 50.0,
                                                        "writer": "gui"}}))
        self.terminal.write_text(json.dumps({"data_dir": str(cli_folder), "data_dir_at": 2000.0,
                                              "serving": {"port": 9000, "updated_at": 20.0, "writer": "cli"}}))
        ask = mock.Mock(side_effect=AssertionError("must not prompt"))
        notice = mock.Mock()
        shared.ensure_startup_link(app_file=self.app, terminal_file=self.terminal, state_file=self.state,
                                   interactive=True, ask=ask, notice=notice, now=100.0)
        ask.assert_not_called()
        notice.assert_not_called()
        data = shared.read(self.app)
        self.assertEqual(data["install_sync"]["link_mode"], "imported")  # settled choice untouched
        self.assertEqual(data["install_sync"]["link_recorded_at"], 50.0)
        self.assertEqual(data["data_dir"], str(cli_folder))  # newest folder (terminal, at 2000) wins
        self.assertEqual(data["data_dir_at"], 2000.0)
        self.assertEqual(data["installs"], ["keep-app"])  # loser file's other keys preserved
        self.assertEqual(shared.read(self.terminal)["data_dir"], str(cli_folder))

    def test_recorded_imported_dirty_terminal_syncs_app_folder_when_app_is_newest(self):
        app_folder, cli_folder = self.dir / "app-models", self.dir / "cli-models"
        app_folder.mkdir(), cli_folder.mkdir()
        self.app.write_text(json.dumps({"data_dir": str(app_folder), "data_dir_at": 3000.0,
                                         "serving": {"port": 18500, "updated_at": 10.0, "writer": "gui"},
                                         "install_sync": {"link_mode": "imported", "link_source": "gui",
                                                        "link_recorded_at": 50.0, "updated_at": 50.0,
                                                        "writer": "gui"}}))
        self.terminal.write_text(json.dumps({"data_dir": str(cli_folder), "data_dir_at": 1000.0,
                                              "serving": {"port": 9000, "updated_at": 20.0, "writer": "cli"}}))
        ask = mock.Mock(side_effect=AssertionError("must not prompt"))
        shared.ensure_startup_link(app_file=self.app, terminal_file=self.terminal, state_file=self.state,
                                   interactive=False, ask=ask, notice=mock.Mock(), now=100.0)
        ask.assert_not_called()
        terminal = shared.read(self.terminal)
        self.assertEqual(terminal["data_dir"], str(cli_folder))  # Terminal file is never written
        self.assertEqual(terminal["data_dir_at"], 1000.0)
        self.assertEqual(terminal["serving"]["port"], 9000)
        self.assertEqual(self._hash(self.terminal), hashlib.sha256(self.terminal.read_bytes()).hexdigest())
        self.assertEqual(shared.read(self.app)["data_dir"], str(app_folder))  # newest (ours) stays
        self.assertEqual(shared.read(self.app)["install_sync"]["link_mode"], "imported")

    def test_recorded_imported_gone_newest_terminal_folder_never_overwrites_ours_or_terminal(self):
        app_folder = self.dir / "app-models"
        app_folder.mkdir()
        gone = self.dir / "gone-models"  # never created: the newest terminal folder is gone
        self.app.write_text(json.dumps({"data_dir": str(app_folder), "data_dir_at": 1000.0,
                                         "serving": {"port": 18500, "updated_at": 10.0, "writer": "gui"},
                                         "install_sync": {"link_mode": "imported", "link_source": "gui",
                                                        "link_recorded_at": 50.0, "updated_at": 50.0,
                                                        "writer": "gui"}}))
        self.terminal.write_text(json.dumps({"data_dir": str(gone), "data_dir_at": 2000.0, "mine": "keep-term",
                                              "serving": {"port": 9000, "updated_at": 20.0, "writer": "cli"}}))
        ask = mock.Mock(side_effect=AssertionError("must not prompt"))
        shared.ensure_startup_link(app_file=self.app, terminal_file=self.terminal, state_file=self.state,
                                   interactive=True, ask=ask, notice=mock.Mock(), now=100.0)
        ask.assert_not_called()
        data = shared.read(self.app)
        self.assertEqual(data["data_dir"], str(app_folder))  # valid app folder never overwritten by the dead path
        self.assertEqual(data["data_dir_at"], 1000.0)
        self.assertEqual(data["install_sync"]["link_mode"], "imported")
        self.assertEqual(data["install_sync"]["link_recorded_at"], 50.0)
        terminal = shared.read(self.terminal)  # Terminal file is never written, even to repair a dead pointer
        self.assertEqual(terminal["data_dir"], str(gone))
        self.assertEqual(terminal["data_dir_at"], 2000.0)
        self.assertEqual(terminal["mine"], "keep-term")
        self.assertEqual(terminal["serving"]["port"], 9000)

    def test_recorded_imported_gone_one_sided_terminal_folder_never_reaches_app(self):
        gone = self.dir / "gone-models"  # never created
        self.app.write_text(json.dumps({"serving": {"port": 18500, "updated_at": 10.0, "writer": "gui"},
                                         "install_sync": {"link_mode": "imported", "link_source": "gui",
                                                        "link_recorded_at": 50.0, "updated_at": 50.0,
                                                        "writer": "gui"}}))
        self.terminal.write_text(json.dumps({"data_dir": str(gone), "data_dir_at": 2000.0,
                                              "serving": {"port": 9000, "updated_at": 20.0, "writer": "cli"}}))
        ask = mock.Mock(side_effect=AssertionError("must not prompt"))
        shared.ensure_startup_link(app_file=self.app, terminal_file=self.terminal, state_file=self.state,
                                   interactive=True, ask=ask, notice=mock.Mock(), now=100.0)
        ask.assert_not_called()
        self.assertNotIn("data_dir", shared.read(self.app))  # gone folder is never propagated
        self.assertEqual(shared.read(self.terminal)["data_dir"], str(gone))  # and left alone (no app folder to repair from)

    def test_both_dirty_equal_values_adopt_silently_without_prompt(self):
        same_folder = self.dir / "same-models"
        same_folder.mkdir()
        self.app.write_text(json.dumps({"data_dir": str(same_folder), "data_dir_at": 1000.0,
                                         "serving": {"port": 18500, "updated_at": 10.0, "writer": "gui"},
                                         "setup": {"complete": True, "updated_at": 10.0, "writer": "gui"},
                                         "profiles": [{"name": "mine"}]}))
        self.terminal.write_text(json.dumps({"data_dir": str(same_folder), "data_dir_at": 2000.0,
                                              "serving": {"port": 18500, "updated_at": 99.0, "writer": "cli"},
                                              "setup": {"complete": True, "updated_at": 88.0, "writer": "cli"},
                                              "profiles": [{"name": "mine"}]}))
        ask = mock.Mock(side_effect=AssertionError("must not prompt"))
        notice = mock.Mock()
        shared.ensure_startup_link(app_file=self.app, terminal_file=self.terminal, state_file=self.state,
                                   interactive=True, ask=ask, notice=notice, now=100.0)
        ask.assert_not_called()
        notice.assert_not_called()
        data = shared.read(self.app)
        self.assertEqual(data["install_sync"]["link_mode"], "imported")
        self.assertIn("imported_at", data["install_sync"])
        self.assertEqual(data["serving"]["port"], 18500)

    def test_terminal_only_fallthrough_then_second_startup_links_without_prompt(self):
        cli_folder = self.dir / "cli-models"
        cli_folder.mkdir()
        self.terminal.write_text(json.dumps({"data_dir": str(cli_folder),
                                               "serving": {"port": 9000, "updated_at": 20.0, "writer": "cli"}}))
        ask = mock.Mock(side_effect=AssertionError("must not prompt"))
        shared.ensure_startup_link(app_file=self.app, terminal_file=self.terminal, state_file=self.state,
                                   interactive=True, ask=ask, notice=mock.Mock(), now=100.0)
        data = shared.read(self.app)
        self.assertEqual(data["serving"]["port"], 9000)
        self.assertNotIn("link_mode", data.get("install_sync", {}))  # fallthrough records nothing
        shared.ensure_startup_link(app_file=self.app, terminal_file=self.terminal, state_file=self.state,
                                   interactive=True, ask=ask, notice=mock.Mock(), now=101.0)
        ask.assert_not_called()
        data = shared.read(self.app)
        self.assertEqual(data["install_sync"]["link_mode"], "imported")  # second run: values equal, adopt+record
        self.assertEqual(data["data_dir"], str(cli_folder))  # terminal folder synced into the app file

    def test_conflict_link_second_startup_never_prompts_again(self):
        app_folder, cli_folder = self.dir / "app-models", self.dir / "cli-models"
        app_folder.mkdir(), cli_folder.mkdir()
        self.app.write_text(json.dumps({"data_dir": str(app_folder), "data_dir_at": 1000.0,
                                         "serving": {"port": 18500, "updated_at": 10.0, "writer": "gui"}}))
        self.terminal.write_text(json.dumps({"data_dir": str(cli_folder), "data_dir_at": 2000.0,
                                              "serving": {"port": 9000, "updated_at": 20.0, "writer": "cli"}}))
        ask = mock.Mock(return_value="L")
        shared.ensure_startup_link(app_file=self.app, terminal_file=self.terminal, state_file=self.state,
                                   interactive=True, ask=ask, notice=mock.Mock(), now=100.0)
        ask.assert_called_once()
        data = shared.read(self.app)
        self.assertEqual(data["install_sync"]["link_mode"], "imported")
        self.assertEqual(data["data_dir"], str(cli_folder))
        self.assertEqual(shared.read(self.terminal)["data_dir"], str(cli_folder))
        ask2 = mock.Mock(side_effect=AssertionError("must not prompt again"))
        shared.ensure_startup_link(app_file=self.app, terminal_file=self.terminal, state_file=self.state,
                                   interactive=True, ask=ask2, notice=mock.Mock(), now=101.0)
        ask2.assert_not_called()
        self.assertEqual(shared.read(self.app)["install_sync"]["link_mode"], "imported")

    def test_same_app_and_terminal_file_is_not_a_conflict(self):
        # App mode: STRATA_SETTINGS_FILE makes the Terminal use the shared file itself.
        self.app.write_text(json.dumps({"data_dir": "/app-models",
                                         "serving": {"port": 18500, "updated_at": 10.0, "writer": "gui"},
                                         "install_sync": {"link_mode": "imported", "link_source": "gui",
                                                        "link_recorded_at": 50.0, "updated_at": 50.0,
                                                        "writer": "gui"}}))
        ask = mock.Mock(side_effect=AssertionError("must not prompt"))
        notice = mock.Mock()
        shared.ensure_startup_link(app_file=self.app, terminal_file=self.app, state_file=self.state,
                                   interactive=False, ask=ask, notice=notice, now=100.0)
        ask.assert_not_called()
        notice.assert_not_called()
        self.assertEqual(shared.read(self.app)["install_sync"]["link_mode"], "imported")

    def test_legacy_state_only_adopt_records_imported(self):
        self.state.write_text(json.dumps({"serving": {"apiKey": "sk-gui"}}))
        ask = mock.Mock(side_effect=AssertionError("must not prompt"))
        shared.ensure_startup_link(app_file=self.app, terminal_file=self.terminal, state_file=self.state,
                                   interactive=True, ask=ask, notice=mock.Mock(), now=100.0)
        ask.assert_not_called()
        data = shared.read(self.app)
        self.assertEqual(data["serving"]["api_key"], "sk-gui")
        self.assertEqual(data["install_sync"]["link_mode"], "imported")

    def test_non_strats_app_path_is_legacy_only_no_prompt_no_record(self):
        # Standalone Strata: the resolved app file has no "strats" segment, so
        # ensure_startup_link is exactly the pre-decision legacy import.
        plain = self.dir / "plain"
        plain.mkdir()
        app, terminal, state = plain / "app-settings.json", plain / "settings.json", plain / "state.json"
        app.write_text(json.dumps({"data_dir": "/app-models",
                                     "serving": {"port": 18500, "updated_at": 10.0, "writer": "gui"}}))
        terminal.write_text(json.dumps({"data_dir": "/cli-models",
                                         "serving": {"port": 9000, "updated_at": 20.0, "writer": "cli"}}))
        terminal_before = terminal.read_bytes()
        ask = mock.Mock(side_effect=AssertionError("must not prompt"))
        notice = mock.Mock()
        result = shared.ensure_startup_link(app_file=app, terminal_file=terminal, state_file=state,
                                             interactive=True, ask=ask, notice=notice, now=100.0)
        ask.assert_not_called()
        notice.assert_not_called()
        self.assertEqual(result["action"], "imported")  # legacy import action
        data = shared.read(app)
        self.assertNotIn("link_mode", data.get("install_sync", {}))  # nothing recorded
        self.assertIn("imported_at", data["install_sync"])  # legacy import stamp only
        self.assertEqual(terminal.read_bytes(), terminal_before)

    def test_record_link_choice_linked_alias_is_stored_as_imported(self):
        app = self.dir / "alias-app.json"
        result = shared.record_link_choice("linked", writer="gui", app_file=app, now=100.0)
        self.assertEqual(result["data"]["install_sync"]["link_mode"], "imported")


if __name__ == "__main__":
    unittest.main()
