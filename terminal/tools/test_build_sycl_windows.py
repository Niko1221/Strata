"""packaging/build_sycl_windows.py and engine/cmake/strata_symbols.cmake: the Windows Intel Arc (SYCL) package keeps its PDB, and the symbols option adds debug information only.

    python -m unittest tools.test_build_sycl_windows -v

The CMake test evaluates strata_symbols.cmake (cmake --version 3.24 or newer on PATH; skipped without) for the compiler the SYCL Windows build uses (IntelLLVM, WIN32, MSVC set by
its cl-style driver) and prints every compile and link option the file adds: the whole difference between a build with -DSTRATA_KEEP_SYMBOLS=ON and without.
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parent
sys.path.insert(0, str(REPO / "tools" / "packaging"))
import build_sycl_windows as B  # noqa: E402

SYMBOLS_CMAKE = REPO / "engine" / "cmake" / "strata_symbols.cmake"


def cmake_options(compiler_id: str, win32: bool, msvc: bool, symbols: bool) -> tuple[list[str], list[str]]:
    """(compile options, link options) that strata_symbols.cmake adds for this compiler, read back from the directory properties of a script-only project."""
    cmake = shutil.which("cmake")
    if not cmake:
        raise unittest.SkipTest("cmake is not on PATH")
    with tempfile.TemporaryDirectory() as td:
        src = Path(td) / "src"
        src.mkdir()
        (src / "CMakeLists.txt").write_text(
            "cmake_minimum_required(VERSION 3.24)\n"
            "project(symbols_probe LANGUAGES NONE)\n"
            f'set(CMAKE_CXX_COMPILER_ID "{compiler_id}")\n'
            + f"set(WIN32 {1 if win32 else 0})\nset(MSVC {1 if msvc else 0})\n"      # explicit: the probe must not inherit the platform it runs on
            + f"set(STRATA_KEEP_SYMBOLS {'ON' if symbols else 'OFF'} CACHE BOOL \"\")\n"
            f'include("{SYMBOLS_CMAKE.as_posix()}")\n'
            "get_property(co DIRECTORY PROPERTY COMPILE_OPTIONS)\n"
            "get_property(lo DIRECTORY PROPERTY LINK_OPTIONS)\n"
            'file(WRITE "${CMAKE_BINARY_DIR}/options.txt" "COMPILE=${co}\\nLINK=${lo}\\n")\n', encoding="utf-8")
        r = subprocess.run([cmake, "-S", str(src), "-B", str(Path(td) / "b")], capture_output=True, text=True, errors="replace")
        if r.returncode != 0:
            raise AssertionError("cmake failed: " + r.stdout + r.stderr)
        lines = (Path(td) / "b" / "options.txt").read_text(encoding="utf-8").splitlines()
    comp = [x for x in lines[0][len("COMPILE="):].split(";") if x]
    link = [x for x in lines[1][len("LINK="):].split(";") if x]
    return comp, link


class Configure(unittest.TestCase):
    def setUp(self):
        saved = os.environ.pop("STRATA_KEEP_SYMBOLS", None)
        if saved is not None:
            self.addCleanup(os.environ.__setitem__, "STRATA_KEEP_SYMBOLS", saved)

    def test_the_release_line_is_unchanged_but_for_the_last_flag(self):
        base = ["-DCMAKE_BUILD_TYPE=Release", "-DCMAKE_C_COMPILER=icx", "-DCMAKE_CXX_COMPILER=icx", "-DSTRATA_SYCL_PARITY=OFF", "-DSTRATA_SYCL_AOT=bmg-g31"]
        self.assertEqual(B.configure_flags("bmg-g31", [], False), base)
        self.assertEqual(B.configure_flags("bmg-g31", [], True), base + ["-DSTRATA_KEEP_SYMBOLS=ON"])
        self.assertEqual(B.configure_flags("bmg-g31", ["-DX=1"], True), base + ["-DSTRATA_KEEP_SYMBOLS=ON", "-DX=1"])

    def test_symbols_are_kept_unless_the_environment_says_no(self):
        self.assertTrue(B.keep_symbols())
        os.environ["STRATA_KEEP_SYMBOLS"] = "0"
        try:
            self.assertFalse(B.keep_symbols())
        finally:
            del os.environ["STRATA_KEEP_SYMBOLS"]

    def test_the_symbol_folder_is_named_like_the_linux_one(self):
        saved = os.environ.pop("SYMBOLS_DIR", None)
        try:
            self.assertEqual(B.symbols_dir("q4_lite", "0.1.75.1"), REPO / "symbols" / "strata-q4-lite-0.1.75.1-windows-x86_64-sycl")
            self.assertEqual(B.symbols_dir("", "0.1.75.1"), REPO / "symbols" / "strata-engine-0.1.75.1-windows-x86_64-sycl")
            os.environ["SYMBOLS_DIR"] = "D:/sym"
            self.assertEqual(B.symbols_dir("q4_lite", "0.1.75.1"), Path("D:/sym/strata-q4-lite-0.1.75.1-windows-x86_64-sycl"))
        finally:
            os.environ.pop("SYMBOLS_DIR", None)
            if saved is not None:
                os.environ["SYMBOLS_DIR"] = saved

    def test_the_linux_script_names_the_same_package(self):
        linux = (REPO / "tools" / "packaging" / "build_sycl_linux.sh").read_text(encoding="utf-8")
        self.assertIn('echo "strata-$(echo "$SHAPE" | tr _ -)"; else echo strata-engine; fi)-$ver-linux-x86_64-sycl"', linux)

    def test_the_packager_calls_keep_symbols_pe_with_require(self):
        text = (REPO / "tools" / "packaging" / "build_sycl_windows.py").read_text(encoding="utf-8")
        self.assertRegex(text, r'keep_symbols\.py"\), "pe", "--out", str\(sym\), "--pdb-dir", str\(pdb_dir\), "--require", str\(exe\)')


class SymbolsCmake(unittest.TestCase):
    def test_icx_on_windows_adds_host_pass_line_tables_and_linker_options_only(self):
        comp, link = cmake_options("IntelLLVM", win32=True, msvc=True, symbols=True)
        self.assertEqual(comp, ["$<$<COMPILE_LANGUAGE:C,CXX>:SHELL:/clang:-Xarch_host /clang:-g1>"])
        self.assertEqual(link, ["LINKER:/DEBUG", "LINKER:/OPT:REF", "LINKER:/OPT:ICF", "LINKER:/INCREMENTAL:NO", "LINKER:/PDBALTPATH:%_PDB%"])
        # nothing that changes generated code: no optimisation level, no define, no plain debug flag that would reach the device compile
        for flag in comp:
            self.assertNotRegex(flag, r"(^|[ :])[-/]O[0-9sgxdyz]|[-/]D[A-Z_]|[-/]Z[7iI]|(^|[ :])-g($|[ >])|-fsycl|-ffast|-march|-mavx")

    def test_without_the_option_nothing_is_added(self):
        self.assertEqual(cmake_options("IntelLLVM", win32=True, msvc=True, symbols=False), ([], []))

    def test_the_other_toolchains_keep_their_flags(self):
        # MSVC (the CUDA Windows build) keeps /Z7; icpx on Linux keeps its host -g1; clang for Windows (HIP) keeps line tables
        comp, _ = cmake_options("MSVC", win32=True, msvc=True, symbols=True)
        self.assertIn("$<$<COMPILE_LANGUAGE:C,CXX>:/Z7>", comp)
        comp, link = cmake_options("IntelLLVM", win32=False, msvc=False, symbols=True)
        self.assertEqual((comp, link), (["$<$<COMPILE_LANGUAGE:C,CXX>:SHELL:-Xarch_host -g1>"], []))
        comp, _ = cmake_options("Clang", win32=True, msvc=False, symbols=True)
        self.assertEqual(comp, ["$<$<COMPILE_LANGUAGE:C,CXX>:-gline-tables-only>"])


if __name__ == "__main__":
    unittest.main()
