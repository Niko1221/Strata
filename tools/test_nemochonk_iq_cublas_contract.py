"""Source contract for fail-closed NemoChonk IQ dense prefill cuBLAS calls."""

from __future__ import annotations

import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SOURCE = ROOT / "engine/src/nemochonk/nc_kquant_kernels.cu"


def _iq_dense_prefill(src: str, function: str) -> str:
    body = src.split(f"void {function}(", 1)[1].split("\nvoid ", 1)[0]
    return body.split("const bool has_bf16_tc", 1)[1]


class NemoChonkIqCublasContractTest(unittest.TestCase):
    def test_iq_dense_prefill_checks_stream_and_gemm_statuses(self) -> None:
        src = SOURCE.read_text(encoding="utf-8")
        for function in ("nc_kquant_linear", "nc_kquant_linear_f32"):
            with self.subTest(function=function):
                prefill = _iq_dense_prefill(src, function)
                bf16_branch, fallback_branches = prefill.split("} else if (fp32_pf)", 1)
                fp16_branch = fallback_branches.split("} else {", 1)[1]
                self.assertRegex(
                    prefill,
                    rf'nc_check_cublas\s*\(\s*cublasSetStream\(handle, stream\),\s*"{function} iq prefill set stream"\s*\)',
                )
                self.assertRegex(
                    bf16_branch,
                    rf'(?s)nc_check_cublas\s*\(\s*cublasGemmEx\(.*?\),\s*"{function} iq prefill bf16"\s*\)',
                )
                self.assertRegex(
                    fp16_branch,
                    rf'(?s)nc_check_cublas\s*\(\s*cublasGemmEx\(.*?\),\s*"{function} iq prefill fp16"\s*\)',
                )


if __name__ == "__main__":
    unittest.main()
