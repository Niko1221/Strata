"""A home path that cannot be expanded gets folder guidance, without changing files."""
from __future__ import annotations

import contextlib
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from strata_control import folders


class TildeFolders(unittest.TestCase):
    def test_unresolvable_named_home_returns_guidance(self):
        with tempfile.TemporaryDirectory() as d:
            home = Path(d) / "known-user"
            home.mkdir()
            with contextlib.ExitStack() as stack:
                stack.enter_context(mock.patch.dict(os.environ, {
                    "HOME": str(home), "USERPROFILE": str(home), "USERNAME": "different-profile-name",
                }))
                # Windows cannot infer another user's home from a nonstandard profile name.
                if os.name != "nt":
                    stack.enter_context(mock.patch("pwd.getpwnam", side_effect=KeyError("unknown user")))
                problem = folders.problem("~strata-missing-user/models")
            self.assertIsNotNone(problem)
            self.assertIn("home folder", problem[0])
            self.assertIn("~strata-missing-user/models", problem[0])
            self.assertIn("full path", problem[1])
            self.assertEqual(list(Path(d).iterdir()), [home])
            self.assertEqual(list(home.iterdir()), [])

    @unittest.skipUnless(os.name == "nt", "Windows home environment")
    def test_missing_home_environment_returns_guidance(self):
        environ = {k: v for k, v in os.environ.items()
                   if k.upper() not in {"HOME", "USERPROFILE", "HOMEDRIVE", "HOMEPATH"}}
        with mock.patch.dict(os.environ, environ, clear=True):
            problem = folders.problem("~/models")
        self.assertIsNotNone(problem)
        self.assertIn("home folder", problem[0])
        self.assertIn("full path", problem[1])

    def test_current_home_still_accepts_a_writable_folder(self):
        with tempfile.TemporaryDirectory() as d:
            home = Path(d) / "known-user"
            home.mkdir()
            with mock.patch.dict(os.environ, {
                "HOME": str(home), "USERPROFILE": str(home), "USERNAME": home.name,
            }):
                self.assertIsNone(folders.problem("~/models"))
            self.assertEqual(list(home.iterdir()), [])


if __name__ == "__main__":
    unittest.main()
