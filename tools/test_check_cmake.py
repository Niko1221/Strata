"""Check tool discovery before starting a CPU build."""
import runpy
import unittest
from pathlib import Path
from unittest import mock


class CMakeTools(unittest.TestCase):
    def test_no_ctest_reports_missing_prerequisite_before_build(self):
        check = runpy.run_path(str(Path(__file__).with_name("check")))

        def which(name):
            return None if name == "ctest" else "/bin/" + name

        with mock.patch.object(check["shutil"], "which", side_effect=which):
            result = check["step_cmake"](None)
        self.assertEqual(result.status, "not run")
        self.assertIn("ctest", result.reason)
