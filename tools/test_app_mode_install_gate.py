"""Tests of the helpers of tools/release/app_mode_install_gate.py (the gate itself runs in CI as `tools/check --only app-gate`)."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "release"))
import app_mode_install_gate as G  # noqa: E402

SOURCE = '''
def tool_step():
    run([sys.executable, str(ROOT / "tools" / "nvfp4_local_pack.py"), "--src", "x"])
def isolated_step():
    run([sys.executable, "-I", "-B", str(ROOT / "tools" / "strata_bench.py")])
def module_step():
    run([sys.executable, "-m", "pip", "install", "x"])
def pip_install():
    run([sys.executable, "-m", "pip", "install", "x"])
def export_step(engine):
    run([str(engine), "--export-tokenizer", "m", "out"])
def other_program():
    run(["git", "status"])
def built_elsewhere(cmd):
    run(cmd)
'''


class RunSites(unittest.TestCase):

    def verdicts(self):
        return {fn: verdict for _line, fn, verdict, _text in G.classify_run_sites(SOURCE)}

    def test_a_bundled_tool_passes(self):
        self.assertEqual(self.verdicts()["tool_step"], "bundled")

    def test_a_python_flag_before_the_script_is_the_0226_bug(self):
        self.assertEqual(self.verdicts()["isolated_step"], "bad")
        self.assertEqual(self.verdicts()["module_step"], "bad")

    def test_only_a_listed_function_may_run_pip(self):
        self.assertEqual(self.verdicts()["pip_install"], "listed")
        self.assertIn("pip_install", G.NOT_APP_RUN_SITES)

    def test_the_engine_export_and_dynamic_argv_are_told_apart(self):
        v = self.verdicts()
        self.assertEqual((v["export_step"], v["built_elsewhere"], v["other_program"]), ("export", "dynamic", "bad"))

    def test_the_gate_sees_the_real_setup_py(self):
        sites = G.classify_run_sites((HERE.parent / "terminal" / "setup.py").read_text(encoding="utf-8"))
        self.assertGreater(len(sites), 20)
        for fn in G.NOT_APP_RUN_SITES:
            self.assertTrue(any(s[1] == fn for s in sites), fn)


if __name__ == "__main__":
    unittest.main()
