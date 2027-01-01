"""tools/check msvc_env(): invoke vcvars64.bat when cl.exe is on PATH without the Windows SDK tools/variables (rc, mt, INCLUDE, LIB)."""
import importlib.machinery
import importlib.util
import subprocess
import unittest
from pathlib import Path
from unittest import mock

CHECK_PATH = Path(__file__).resolve().parent / "check"


def _load_check():
    loader = importlib.machinery.SourceFileLoader("strata_tools_check", str(CHECK_PATH))
    spec = importlib.util.spec_from_loader(loader.name, loader)
    mod = importlib.util.module_from_spec(spec)
    loader.exec_module(mod)
    return mod


check = _load_check()


class MsvcEnvTests(unittest.TestCase):
    def setUp(self):
        check._vc_env.clear()

    def tearDown(self):
        check._vc_env.clear()

    def test_complete_msvc_env_skips_vcvars(self):
        base = {"Path": r"C:\vc\bin;C:\sdk\bin", "Include": r"C:\vc\inc", "Lib": r"C:\vc\lib"}
        with mock.patch.object(check.shutil, "which", side_effect=lambda name, path=None: f"C:\\bin\\{name}.exe"), \
             mock.patch.object(check.subprocess, "run") as run_mock:
            env, why = check.msvc_env(base)
        self.assertEqual(why, "")
        self.assertIs(env, base)
        run_mock.assert_not_called()

    def test_cl_without_sdk_tools_invokes_vcvars_and_normalizes_keys(self):
        base = {"PATH": r"C:\vc\bin"}
        bat = r"C:\VS\VC\Auxiliary\Build\vcvars64.bat"

        def fake_which(name, path=None):
            return r"C:\vc\bin\cl.exe" if name == "cl" else None

        def fake_exists(p):
            return p.endswith("vswhere.exe") or p.replace("/", "\\") == bat

        def fake_run(cmd, **kw):
            if isinstance(cmd, list):
                return subprocess.CompletedProcess(cmd, 0, stdout="C:\\VS\n")
            return subprocess.CompletedProcess(
                cmd,
                0,
                stdout="Path=C:\\sdk\\bin;C:\\vc\\bin\nINCLUDE=C:\\vc\\inc\nLIB=C:\\vc\\lib\n",
            )

        with mock.patch.object(check.shutil, "which", side_effect=fake_which), \
             mock.patch.object(check.os.path, "exists", side_effect=fake_exists), \
             mock.patch.object(check.subprocess, "run", side_effect=fake_run) as run_mock:
            env, why = check.msvc_env(base)

        self.assertEqual(why, "")
        self.assertEqual(run_mock.call_count, 2)
        self.assertEqual(env["PATH"], r"C:\sdk\bin;C:\vc\bin")
        self.assertNotIn("Path", env)
        self.assertEqual(env["INCLUDE"], r"C:\vc\inc")
        self.assertEqual(env["LIB"], r"C:\vc\lib")

    def test_cl_without_include_or_lib_invokes_vcvars(self):
        base = {"PATH": r"C:\vc\bin;C:\sdk\bin"}
        with mock.patch.object(check.shutil, "which", side_effect=lambda name, path=None: f"C:\\bin\\{name}.exe"), \
             mock.patch.object(check.os.path, "exists", return_value=False):
            _env, why = check.msvc_env(base)
        self.assertIn("incomplete MSVC environment", why)
        self.assertIn("vcvars64.bat", why)

    def test_missing_cl_and_missing_vcvars_reports_no_compiler(self):
        base = {"PATH": r"C:\Windows\System32"}
        with mock.patch.object(check.shutil, "which", return_value=None), \
             mock.patch.object(check.os.path, "exists", return_value=False):
            _env, why = check.msvc_env(base)
        self.assertIn("no C++ compiler", why)


if __name__ == "__main__":
    unittest.main()
