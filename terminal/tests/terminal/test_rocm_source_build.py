"""setup.py: the AMD engine is compiled from source for the cards AMD's wheels hold no code for.

The RX 570 / 580 / 590 (gfx803) is one of them: ROCm 5.7 is the last ROCm with the card's kernels, so setup looks
for a ROCm of that line and builds against it.  The gfx906 (MI50 / MI60 / Radeon VII) needs the wave64 build, which
setup does not drive: it says so and points at docs/AMD_HIP.md.
"""
from __future__ import annotations

import io
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

import setup


def rocm_tree(base: Path, version: str = "5.7.1", compiler: Path | None = None) -> Path:
    """A ROCm install shaped like AMD's /opt/rocm: bin/hipconfig, include/hip, lib with hipBLAS and the CMake files
    cmake's HIP support looks for, and the device libraries in amdgcn/bitcode."""
    root = base / f"rocm-{version}"
    (root / "bin").mkdir(parents=True)
    (root / "include" / "hip").mkdir(parents=True)
    (root / "lib" / "cmake" / "hip-lang").mkdir(parents=True)
    (root / "amdgcn" / "bitcode").mkdir(parents=True)
    (root / "include" / "hip" / "hip_runtime.h").write_text("", encoding="utf-8")
    (root / "lib" / "cmake" / "hip-lang" / "hip-lang-config.cmake").write_text("", encoding="utf-8")
    (root / "lib" / "libhipblas.so.1").write_text("", encoding="utf-8")
    (root / "amdgcn" / "bitcode" / "oclc_isa_version_803.bc").write_text("", encoding="utf-8")
    clang = compiler or root / "llvm" / "bin"
    clang.mkdir(parents=True, exist_ok=True)
    (clang / "clang++").write_text("", encoding="utf-8")
    script = root / "bin" / "hipconfig"
    script.write_text(f'#!/bin/sh\ncase "$1" in\n'
                      f'  --version) echo "HIP version  : {version}";;\n'
                      f'  --hipclangpath) echo "{clang}";;\n'
                      f'esac\n', encoding="utf-8")
    script.chmod(0o755)
    return root


class RocmTree(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name)

    def test_version_from_hipconfig_without_the_rocm_core_header(self):
        root = rocm_tree(self.base)
        self.assertEqual(setup.rocm_version(root), (5, 7))

    def test_version_is_none_without_a_header_or_a_hipconfig(self):
        root = self.base / "empty"
        root.mkdir()
        self.assertIsNone(setup.rocm_version(root))

    def test_compiler_from_hipconfig_when_the_tree_has_none(self):
        elsewhere = self.base / "clang"
        elsewhere.mkdir()
        (elsewhere / "clang++").write_text("", encoding="utf-8")
        root = rocm_tree(self.base, compiler=elsewhere)
        self.assertEqual(setup.rocm_clang(root), elsewhere / "clang++")

    def test_device_libraries_are_found_in_the_tree(self):
        root = rocm_tree(self.base)
        self.assertEqual(setup.rocm_bitcode(root), root / "amdgcn" / "bitcode")

    def test_device_libraries_can_be_named(self):
        root = rocm_tree(self.base)
        with mock.patch.dict(os.environ, {"ROCM_DEVICE_LIBS": str(root / "amdgcn" / "bitcode")}):
            self.assertEqual(setup.rocm_bitcode(root), root / "amdgcn" / "bitcode")


class SourceBuild(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name)
        self.rocm57 = rocm_tree(self.base, "5.7.1")
        self.rocm62 = rocm_tree(self.base, "6.2.0")

    def test_the_rocm_of_the_line_with_the_kernels_is_taken(self):
        with mock.patch.object(setup, "rocm_source_candidates", return_value=[self.rocm62, self.rocm57]):
            found = setup.rocm_source_build(["gfx803"])
        self.assertEqual(found[0], self.rocm57)
        self.assertEqual(found[2], (5, 7))

    def test_a_rocm_without_the_kernels_is_not_taken(self):
        with mock.patch.object(setup, "rocm_source_candidates", return_value=[self.rocm62]):
            self.assertIsNone(setup.rocm_source_build(["gfx803"]))

    def test_the_engine_folder_gets_that_rocm_and_its_libraries(self):
        with mock.patch.object(setup, "rocm_source_candidates", return_value=[self.rocm57]):
            root, dirs = setup.rocm_root(["gfx803"])
        self.assertEqual(root, self.rocm57)
        self.assertEqual(dirs, [str(self.rocm57 / "lib")])

    def test_gfx906_is_the_wave64_build_that_setup_does_not_drive(self):
        with mock.patch.object(setup, "rocm_source_candidates", return_value=[self.rocm62]):
            out = io.StringIO()
            with redirect_stdout(out), self.assertRaises(SystemExit):
                setup.rocm_root(["gfx906"])
        self.assertIn("setup does not drive", out.getvalue())

    def test_without_a_rocm_with_the_kernels_the_message_names_the_line_that_has_them(self):
        with mock.patch.object(setup, "rocm_source_candidates", return_value=[self.rocm62]), \
                mock.patch.object(setup, "nix_dev_shell_cmd", return_value=None):
            out = io.StringIO()
            with redirect_stdout(out), self.assertRaises(SystemExit):
                setup.rocm_root(["gfx803"])
        self.assertIn("ROCm 5.7", out.getvalue())


class BuildTools(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.home = Path(self.tmp.name)

    def cmake(self, folder: Path, version: str) -> Path:
        folder.mkdir(parents=True, exist_ok=True)
        exe = folder / "cmake"
        exe.write_text(f'#!/bin/sh\necho "cmake version {version}"\n', encoding="utf-8")
        exe.chmod(0o755)
        return exe

    def test_a_cmake_4_is_skipped_for_a_rocm_5_build(self):
        four = self.cmake(self.home / "path", "4.4.3")
        three = self.cmake(self.home / ".local" / "bin", "3.30.5")
        with mock.patch.dict(os.environ, {"HOME": str(self.home)}), \
                mock.patch.object(setup.shutil, "which", return_value=str(four)):
            self.assertEqual(setup.find_tool("cmake"), str(four))
            self.assertEqual(setup.find_tool("cmake", below_major=4), str(three))


class NixShell(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.repo = Path(self.tmp.name)
        (self.repo / "flake.nix").write_text("", encoding="utf-8")
        self.terminal = self.repo / "terminal"
        self.terminal.mkdir()

    def test_the_command_names_the_repository_setup_script(self):
        with mock.patch.object(setup, "ROOT", self.terminal), mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("STRATA_NIX_DEVSHELL", None)
            with mock.patch.object(setup.shutil, "which", return_value="/usr/bin/nix"):
                command = setup.nix_dev_shell_cmd()
        self.assertIsNotNone(command)
        self.assertEqual(command[:3], ["nix", "develop", "-c"])
        self.assertEqual(command[3], str(self.repo / "setup.sh"))
        self.assertEqual(command[4:], sys.argv[1:])

    def test_no_command_inside_the_shell_itself(self):
        with mock.patch.object(setup, "ROOT", self.terminal), \
                mock.patch.dict(os.environ, {"STRATA_NIX_DEVSHELL": "1"}):
            self.assertIsNone(setup.nix_dev_shell_cmd())

    def test_no_command_without_nix(self):
        with mock.patch.object(setup, "ROOT", self.terminal), mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("STRATA_NIX_DEVSHELL", None)
            with mock.patch.object(setup.shutil, "which", return_value=None):
                self.assertIsNone(setup.nix_dev_shell_cmd())

    def test_no_command_without_a_flake_in_the_repository(self):
        (self.repo / "flake.nix").unlink()
        with mock.patch.object(setup, "ROOT", self.terminal), mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("STRATA_NIX_DEVSHELL", None)
            with mock.patch.object(setup.shutil, "which", return_value="/usr/bin/nix"):
                self.assertIsNone(setup.nix_dev_shell_cmd())

    def test_no_command_on_windows(self):
        with mock.patch.object(setup, "ROOT", self.terminal), mock.patch.object(setup, "WIN", True), \
                mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("STRATA_NIX_DEVSHELL", None)
            with mock.patch.object(setup.shutil, "which", return_value="/usr/bin/nix"):
                self.assertIsNone(setup.nix_dev_shell_cmd())
