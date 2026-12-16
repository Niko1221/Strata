"""Windows HIP build (`START-HERE.bat --update --build`): setup demanded `c++`/`g++` on PATH and printed the
Ubuntu apt hint, though VS2022 was installed (a plain PowerShell has neither cl nor clang++ on PATH) - and even
past that gate, build_engine_hip handed cmake_build vcvars=None, which fails at once on Windows. The Windows
requirement is find_vcvars()'s environment; Linux keeps the c++/g++ check.
"""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import setup  # noqa: E402

GPU = {"arch": "gfx1200", "archs": ["gfx1200", "gfx1201"]}


class HipWindowsBuildGate(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name) / "terminal"
        self.root.mkdir(parents=True)
        self.rocm = Path(self.tmp.name) / "rocm"
        clang_dir = self.rocm / "lib" / "llvm" / "bin"
        clang_dir.mkdir(parents=True)
        (clang_dir / "clang++.exe").write_bytes(b"x")          # TheRock wheels on Windows
        (clang_dir / "clang.exe").write_bytes(b"x")
        self.vcvars = self.root / "vcvars64.bat"
        self.calls = []

    def fake_cmake_build(self, src, bdir, target, defs, vcvars, bat):
        self.calls.append((defs, vcvars, bat))
        exe = Path(bdir) / setup.EXE
        exe.parent.mkdir(parents=True, exist_ok=True)
        exe.write_bytes(b"x")

    def run_build(self, win, vcvars, which):
        patches = [
            mock.patch.object(setup, "WIN", win),
            mock.patch.object(setup, "ROOT", self.root),
            mock.patch.object(setup.acquisition, "require", return_value=None),
            mock.patch.object(setup, "cpu_info", return_value=("CPU", True, False)),
            mock.patch.object(setup, "cpu_floor", return_value=""),
            mock.patch.object(setup, "source_hash", return_value="abc123"),
            mock.patch.object(setup, "find_vcvars", return_value=vcvars),
            mock.patch.object(setup.shutil, "which", side_effect=which),
            mock.patch.object(setup, "rocm_root", return_value=(self.rocm, [str(self.rocm / "lib")])),
            mock.patch.object(setup, "cmake_build", side_effect=self.fake_cmake_build),
            mock.patch.object(setup, "stale_binary", return_value=False),
            mock.patch.object(setup, "say"), mock.patch.object(setup, "ok"),
        ]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)
        return setup.build_engine_hip(dict(GPU), None)

    def test_windows_gate_accepts_vcvars_without_cxx_on_path(self):
        # The reported machine: git on PATH, no c++/g++/cl/clang++ on PATH, VS2022 found through find_vcvars.
        self.run_build(win=True, vcvars=self.vcvars, which=lambda n: "C:/git/git.exe" if n == "git" else None)
        self.assertEqual(len(self.calls), 1)
        defs, vcvars, bat = self.calls[0]
        self.assertEqual(vcvars, self.vcvars)
        self.assertTrue(bat.endswith(".bat"), bat)
        joined = " ".join(defs)
        self.assertIn("-DCMAKE_CXX_COMPILER=", joined)
        self.assertIn("clang++.exe", joined)                  # host code: ROCm clang, not cl.exe
        stamp = json.loads((self.root / "engine" / "BUILD.json").read_text(encoding="utf-8"))
        self.assertEqual(stamp["source"], "local-hip")

    def test_windows_gate_stops_without_vcvars(self):
        with self.assertRaises(SystemExit):
            self.run_build(win=True, vcvars=None, which=lambda n: "C:/git/git.exe" if n == "git" else None)
        self.assertEqual(self.calls, [])                      # nothing was compiled

    def test_linux_gate_unchanged(self):
        def which(name):
            return {"c++": "/usr/bin/c++", "git": "/usr/bin/git"}.get(name)
        self.run_build(win=False, vcvars=None, which=which)
        defs, vcvars, bat = self.calls[0]
        self.assertIsNone(vcvars)
        self.assertEqual(bat, "")
        self.assertNotIn("CMAKE_CXX_COMPILER", " ".join(defs))   # default host compiler, as before

    def test_rocm_clang_finds_the_windows_spellings(self):
        self.assertEqual(setup.rocm_clang(self.rocm), self.rocm / "lib" / "llvm" / "bin" / "clang++.exe")
        plain = Path(self.tmp.name) / "rocm-linux"
        (plain / "bin").mkdir(parents=True)
        (plain / "bin" / "clang++.exe").write_bytes(b"x")     # a system ROCm on Windows keeps it in bin/
        self.assertEqual(setup.rocm_clang(plain), plain / "bin" / "clang++.exe")


if __name__ == "__main__":
    unittest.main()
