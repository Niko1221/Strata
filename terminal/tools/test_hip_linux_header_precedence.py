#!/usr/bin/env python3
"""Focused regression tests for the HIP header-precedence fix in build_hip_linux.sh.

The ROCm 10.x HIP clang puts $HP/include AFTER the standard system directories, so a
distro HIP dev package (Ubuntu libamdhip64-dev: /usr/include/hip) shadows the headers
of the ROCm named in HP and the engine fails to compile (e.g. undeclared
__ocml_exp10_f32 in amd_hip_bf16.h). The fix passes `-isystem $HP/include` to the HIP
compile flags and to the exported CFLAGS/CXXFLAGS: `-I` cannot be used because clang
drops an -I folder that is also one of its system folders.

These are static tests of the arguments the build script generates for the compiler;
they do NOT prove that a real ROCm 10.2 compilation succeeds (that needs a ROCm build
environment). Style follows terminal/tools/test_hip_linux_rocm10_packaging.py.

Set STRATA_BUILD_SH to point at a different copy of the script (used to demonstrate
that removing the fix makes these tests fail).
"""
from __future__ import annotations

import os
import re
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
BUILD_SH = Path(os.environ.get("STRATA_BUILD_SH", REPO / "tools" / "packaging" / "build_hip_linux.sh"))

ISYSTEM_DIR = "-isystem $HP/include"


def has_isystem_pair(value: str) -> bool:
    """True if `value` contains the adjacent token pair `-isystem $HP/include`."""
    toks = value.split()
    return any(a == "-isystem" and b == "$HP/include" for a, b in zip(toks, toks[1:]))


def hip_flags_arg(text: str) -> str:
    """The value of the -DCMAKE_HIP_FLAGS= argument the script hands to cmake (the string
    inside its quotes), i.e. the flags actually generated for the HIP compiler."""
    m = re.search(r'"-DCMAKE_HIP_FLAGS=([^"]*)"', text)
    assert m, "no -DCMAKE_HIP_FLAGS= argument found in the build script"
    return m.group(1)


def exported_flag_vars(text: str) -> dict[str, str]:
    """Every quoted `NAME="..."` assignment on an `export` line, by variable name
    (handles `export CFLAGS="..." CXXFLAGS="..."` on one line)."""
    out: dict[str, str] = {}
    for line in re.finditer(r"^export .*$", text, re.M):
        for m in re.finditer(r'([A-Z_][A-Z0-9_]*)="([^"]*)"', line.group(0)):
            out[m.group(1)] = m.group(2)
    return out


class TestHipHeaderPrecedence(unittest.TestCase):
    def setUp(self):
        self.text = BUILD_SH.read_text(encoding="utf-8")

    def test_hip_compile_flags_carry_isystem_hp_include(self):
        # the argument generated for the HIP compiler must ask for $HP/include as a
        # system directory, so the ROCm in HP wins over /usr/include/hip of a distro package
        flags = hip_flags_arg(self.text)
        self.assertTrue(has_isystem_pair(flags),
                        f"-DCMAKE_HIP_FLAGS must contain '{ISYSTEM_DIR}' as adjacent tokens, got: {flags}")

    def test_host_compile_flags_carry_isystem_hp_include(self):
        # the engine's host/C++ translation units also include HIP headers; they are
        # compiled with the exported CFLAGS/CXXFLAGS, which must carry the same guard
        exports = exported_flag_vars(self.text)
        for var in ("CFLAGS", "CXXFLAGS"):
            self.assertIn(var, exports, f"the script must export {var} with the header-precedence guard")
            self.assertTrue(has_isystem_pair(exports[var]),
                            f"{var} must contain '{ISYSTEM_DIR}' as adjacent tokens, got: {exports[var]}")

    def test_never_falls_back_to_plain_I_for_hp_include(self):
        # `-I$HP/include` is the ineffective form (clang drops an -I folder that is also
        # one of its system folders); it must not appear anywhere in the script
        self.assertNotRegex(self.text, r'-I\s*"?\$HP/include',
                            "the header-precedence guard must use -isystem, not plain -I")

    def test_no_hardcoded_include_paths_replaced_the_variable(self):
        # the guard must reference the selected ROCm ($HP/include), not a hard-coded
        # distro or wheel path
        self.assertNotIn("-isystem /usr/include", self.text)
        self.assertNotRegex(self.text, r'-isystem\s+/(opt|usr)/\S*rocm\S*',
                            "no hard-coded ROCm path may replace $HP/include")

    def test_fix_is_absent_in_the_unfixed_base(self):
        # test-the-tester: the same detector must report the guard MISSING from a copy of
        # the script with the -isystem tokens removed — i.e. removing or changing the fix
        # makes the tests above fail, not silently pass
        stripped = self.text.replace(ISYSTEM_DIR, "")
        self.assertFalse(has_isystem_pair(hip_flags_arg(stripped)))
        exports = exported_flag_vars(stripped)
        for var in ("CFLAGS", "CXXFLAGS"):
            if var in exports:
                self.assertFalse(has_isystem_pair(exports[var]))
        # and the pristine upstream base (before the fix) contains no guard at all
        if os.environ.get("STRATA_BASE_SH"):
            base = Path(os.environ["STRATA_BASE_SH"]).read_text(encoding="utf-8")
            self.assertFalse(has_isystem_pair(hip_flags_arg(base)))
            base_exports = exported_flag_vars(base)
            self.assertNotIn("CFLAGS", base_exports)
            self.assertNotIn("CXXFLAGS", base_exports)


if __name__ == "__main__":
    unittest.main(verbosity=2)
