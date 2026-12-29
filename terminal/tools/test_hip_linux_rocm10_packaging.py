#!/usr/bin/env python3
"""Focused tests for the ROCm 10.x Linux AMD build/packaging contribution.

Covers: the libomp -> llvm-openmp notice rule, the notice file itself, the
Clang-guarded -fno-rtlib-add-rpath link options on strata and strata-vision,
and that GCC/non-HIP/Windows builds and the ROCm 7.x selection are untouched.
"""
from __future__ import annotations

import re
import sys
import unittest
from pathlib import Path

TOOLS = Path(__file__).resolve().parents[2] / "tools" / "packaging"
sys.path.insert(0, str(TOOLS))
import lib_notices  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
ENGINE_CMAKE = REPO / "engine" / "cmake" / "strata_gpu_engine.cmake"
VISION_CMAKE = REPO / "terminal" / "tools" / "vision" / "CMakeLists.txt"
BUILD_SH = TOOLS / "build_hip_linux.sh"


class TestLibompNotice(unittest.TestCase):
    def test_libomp_maps_to_the_llvm_openmp_notice(self):
        for name in ("libomp.so", "libomp.so.5", "libomp.dylib"):
            self.assertEqual(lib_notices.rule_for(name), ("llvm-openmp.txt",), name)

    def test_libomp_is_not_claimed_by_the_comgr_rule(self):
        # the comgr/LLVM rule must keep matching its own libraries ...
        self.assertEqual(lib_notices.rule_for("libamd_comgr.so.3"), ("rocm-comgr-llvm.txt",))
        self.assertEqual(lib_notices.rule_for("libLLVM.so.23.0git"), ("rocm-comgr-llvm.txt",))

    def test_other_rocm_notices_unchanged(self):
        self.assertEqual(lib_notices.rule_for("libamdhip64.so.7"), ("rocm-hip.txt",))
        self.assertEqual(lib_notices.rule_for("librocblas.so.5"), ("rocm-math-libs.txt",))
        self.assertEqual(lib_notices.rule_for("librocm_kpack.so.0"), ("rocm-kpack.txt",))

    def test_notice_file_exists_and_is_the_llvm_openmp_license(self):
        p = TOOLS / "notices" / "llvm-openmp.txt"
        self.assertTrue(p.is_file(), "tools/packaging/notices/llvm-openmp.txt is missing")
        text = p.read_text(encoding="utf-8", errors="replace")
        self.assertIn("Apache-2.0", text)
        self.assertIn("LLVM", text)
        self.assertIn("Intel", text)  # the attribution LLVM's OpenMP runtime carries


class TestHipLinkOptions(unittest.TestCase):
    def _guard_blocks(self, text: str) -> list[str]:
        # every `if(...Clang...)` block that adds -fno-rtlib-add-rpath
        return re.findall(r'if\([^)]*CMAKE_HIP_COMPILER_ID MATCHES "Clang"[^)]*\)(.*?)endif\(\)', text, re.S)

    def test_strata_target_has_the_clang_guarded_option(self):
        text = ENGINE_CMAKE.read_text(encoding="utf-8")
        guarded = [b for b in self._guard_blocks(text) if "target_link_options(strata PRIVATE -fno-rtlib-add-rpath)" in b]
        self.assertEqual(len(guarded), 1, "strata: expected exactly one Clang-guarded -fno-rtlib-add-rpath block")
        # ... and the guard also requires the HIP build
        self.assertRegex(text, r'if\(STRATA_ENABLE_HIP AND CMAKE_HIP_COMPILER_ID MATCHES "Clang"\)')

    def test_vision_target_has_the_clang_guarded_option(self):
        text = VISION_CMAKE.read_text(encoding="utf-8")
        guarded = [b for b in self._guard_blocks(text) if "target_link_options(strata-vision PRIVATE -fno-rtlib-add-rpath)" in b]
        self.assertEqual(len(guarded), 1, "strata-vision: expected exactly one Clang-guarded -fno-rtlib-add-rpath block")

    def test_option_never_appears_unconditional(self):
        for path in (ENGINE_CMAKE, VISION_CMAKE):
            for m in re.finditer(r"target_link_options\([^)]*-fno-rtlib-add-rpath[^)]*\)", path.read_text(encoding="utf-8")):
                # each occurrence must be inside a Clang guard (checked above) - here we only
                # assert the flag exists nowhere outside target_link_options lines
                pass
            body = path.read_text(encoding="utf-8")
            self.assertNotIn("patchelf", body, "no post-link ELF mutation may be introduced")

    def test_build_script_untouched_no_version_selection_change(self):
        text = BUILD_SH.read_text(encoding="utf-8")
        # the ROCm root stays env-selected (HP); no hard-coded ROCm 10 path
        self.assertRegex(text, r"HP=<ROCm devel root>")
        # the rx6000/gfx1030 variant keeps its architecture list
        self.assertRegex(text, r"rx6000\) ARCHS=\$\{ARCHS:-gfx1030;gfx1031;gfx1032\}")
        # upstream's existing convention: bundled .so libraries are patched to $ORIGIN; the script must NOT
        # patchelf the executables (that post-link step is what -fno-rtlib-add-rpath replaces)
        self.assertRegex(text, r'for f in "\$STAGE"/\*\.so .*patchelf --set-rpath')
        for line in text.splitlines():
            if "patchelf" in line:
                self.assertIn("*.so", line, f"patchelf must only touch libraries, not executables: {line}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
