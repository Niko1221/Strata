"""Compile contract for native signed DP4A code generation on gfx90a."""

from __future__ import annotations

import re
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
INCLUDE = ROOT / "engine" / "include"

PROBE = r"""
#include <hip/hip_runtime.h>
#include "strata/hip_compat/intrinsics.hpp"

extern "C" __global__ void dp4a_probe(const int* a, const int* b, const int* c, int* out) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    out[i] = __dp4a(a[i], b[i], c[i]);
}
"""


class HipDp4aCodegenContractTest(unittest.TestCase):
    def test_gfx90a_uses_native_signed_dot4(self) -> None:
        hipcc = shutil.which("hipcc")
        if hipcc is None:
            self.skipTest("hipcc is required for the gfx90a code-generation contract")

        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "dp4a_probe.hip"
            assembly = Path(tmp) / "dp4a_probe.s"
            source.write_text(PROBE, encoding="utf-8")
            subprocess.run(
                [
                    hipcc,
                    "--offload-arch=gfx90a",
                    "--cuda-device-only",
                    "-O2",
                    "-S",
                    "-I",
                    str(INCLUDE),
                    str(source),
                    "-o",
                    str(assembly),
                ],
                check=True,
                cwd=ROOT,
                text=True,
                capture_output=True,
            )
            isa = assembly.read_text(encoding="utf-8")

        self.assertRegex(isa, re.compile(r"\bv_dot4c?_i32_i8(?:_e\d+)?\b"))
        self.assertNotIn("v_mul_i32_i24", isa)


if __name__ == "__main__":
    unittest.main()
