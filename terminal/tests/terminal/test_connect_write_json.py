"""connect --write --output json runs the write and reports each file's result (the JSON path used to return before the write block)."""

import io
import json
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

from strata_cli.cli import main


class ConnectWriteJsonTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="strata-connect-write-")
        self.addCleanup(self.temp.cleanup)
        self.dir = Path(self.temp.name)

    def _rendered(self, text="keep = true\n"):
        return {"files": [{"path": str(self.dir / "app.toml"), "text": text, "merge": False, "kind": "toml"}],
                "env": {}, "limits": []}

    def _cli(self, *flags):
        with mock.patch("strata_cli.launch.harness.render", return_value=self._rendered()):
            out = io.StringIO()
            with redirect_stdout(out), mock.patch("sys.stdin", io.StringIO("")):
                code = main(["connect", "opencode", "--url", "http://127.0.0.1:1", "--output", "json", *flags])
        return code, json.loads(out.getvalue())

    def test_write_with_json_creates_the_file_and_reports_it(self):
        code, payload = self._cli("--write", "--yes")
        self.assertEqual((code, payload["ok"], payload["write"]["written"]),
                         (0, True, [{"path": str(self.dir / "app.toml"), "backup": None, "action": "created"}]))
        self.assertEqual((self.dir / "app.toml").read_text(), "keep = true\n")

    def test_write_with_json_replaces_and_keeps_a_backup(self):
        target = self.dir / "app.toml"
        target.write_text("old = true\n")
        code, payload = self._cli("--write", "--yes")
        row = payload["write"]["written"][0]
        self.assertEqual((code, row["action"]), (0, "replaced"))
        self.assertEqual(Path(row["backup"]).read_text(), "old = true\n")
        self.assertEqual(target.read_text(), "keep = true\n")

    def test_write_with_json_without_yes_still_refuses_a_pipe(self):
        code, payload = self._cli("--write")
        self.assertEqual((code, payload["ok"], payload["error"]["code"]), (2, False, 2))

    def test_plain_words_output_does_not_write(self):
        with mock.patch("strata_cli.launch.harness.render", return_value=self._rendered()):
            out = io.StringIO()
            with redirect_stdout(out), mock.patch("sys.stdin", io.StringIO("")):
                code = main(["connect", "opencode", "--url", "http://127.0.0.1:1"])
        self.assertEqual(code, 0)
        self.assertTrue(out.getvalue().lstrip().startswith("OpenCode"))
        self.assertFalse((self.dir / "app.toml").exists())


class ConnectHermesHomeTests(unittest.TestCase):
    def test_preview_and_write_follow_hermes_home(self):
        with tempfile.TemporaryDirectory(prefix="strata-hermes-") as directory:
            root = Path(directory)
            home = root / "home"
            local = root / "Local AppData"
            default = (local / "hermes" if sys.platform == "win32" else home / ".hermes")
            fallback = (home / "AppData" / "Local" / "hermes" if sys.platform == "win32" else default)
            cases = [
                ("", str(local), "", default),
                ("  ", str(local), "-work", default.with_name(default.name + "-work")),
                ("", "  ", "-fallback", fallback.with_name(fallback.name + "-fallback")),
                ("  ~/$HERMES_TEST_PROFILE  ", str(local), "-ignored", home / "my profile"),
            ]
            for override, local_appdata, suffix, expected_home in cases:
                with self.subTest(override=override, local_appdata=local_appdata, suffix=suffix):
                    variables = {"HOME": str(home), "USERPROFILE": str(home), "LOCALAPPDATA": local_appdata,
                                 "HERMES_HOME": override, "HERMES_DATA_DIR_SUFFIX": suffix, "HERMES_TEST_PROFILE": "my profile"}
                    expected = expected_home / "config.yaml"
                    args = ["connect", "hermes", "--url", "http://127.0.0.1:1", "--output", "json"]
                    with mock.patch.dict(os.environ, variables), mock.patch("sys.stdin", io.StringIO("")):
                        out = io.StringIO()
                        with redirect_stdout(out):
                            self.assertEqual(main(args), 0)
                        preview = json.loads(out.getvalue())
                        self.assertEqual(Path(preview["files"][0]["path"]).expanduser(), expected)
                        self.assertFalse(expected.exists())

                        out = io.StringIO()
                        with redirect_stdout(out):
                            self.assertEqual(main([*args, "--write", "--yes"]), 0)
                        written = json.loads(out.getvalue())["write"]["written"]
                        self.assertEqual(written, [{"path": str(expected), "backup": None, "action": "created"}])
                        self.assertIn("base_url: http://127.0.0.1:1/v1", expected.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
