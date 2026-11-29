import json
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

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
        app.write_text(json.dumps({"serving": {"port": 18500, "updated_at": 40.0, "writer": "gui"}}))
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


if __name__ == "__main__":
    unittest.main()
