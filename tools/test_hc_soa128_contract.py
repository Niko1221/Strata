"""Static contract tests for STRATA_HC_SOA128 in engine/src/kernels/cuda/fused_gr.cu and gr_parity.cpp.

Guards against four regressions discovered during CUDA 13.3 + W64 validation:
  1. BUG A: 0-ULP down kernels (gr_down_q8_soa128_kernel, gr_down_q8_q4_kernel, gr_down_q8_nospill_kernel,
     gr_down_q8_fast_kernel) must lock ssp[k] with explicit fmaf(..., __fmul_rn(...)) (via gr_ssp4_locked or
     inline) rather than unconstrained `ssp[k] += r.x * r.x + r.y * r.y + r.z * r.z + r.w * r.w`.
     gr_down_q8_fast_kernel is the sm_80+ default decode down kernel: CUDA 13.2/13.3 flipped only its
     <T=1, RPW=1, PFS> instantiation by 1 ULP in rs, so it must be locked like the opt-in kernels.
  2. BUG B: fused_gr_q8_wide (n_tok > 8, W64 / B >= 9) must reject SoA128-repacked pointers via
     hc_soa128_lookup so AoS wide kernels never read SoA128 bytes as FP16 scales.
  3. BUG C: fused_gr_hc_soa128_enabled() must require hc_q8_tc_mode() == 1 so STRATA_HC_Q8_TC=0|2
     never repacks in-place and then falls through to AoS kernels.
  4. PARITY: gr_parity.cpp must explicitly cover STRATA_HC_SOA128 (T=1..8 and T=16 wide default).
"""

from __future__ import annotations

import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FUSED_GR = ROOT / "engine" / "src" / "kernels" / "cuda" / "fused_gr.cu"
GR_PARITY = ROOT / "engine" / "src" / "kernels" / "gr_parity.cpp"

_UNCONSTRAINED_SSP_RE = re.compile(
    r"ssp\s*\[\s*k\s*\]\s*\+=\s*r\.x\s*\*\s*r\.x\s*\+\s*r\.y\s*\*\s*r\.y\s*\+\s*r\.z\s*\*\s*r\.z\s*\+\s*r\.w\s*\*\s*r\.w"
)
_LOCKED_SSP_EXPR_RE = re.compile(
    r"fmaf\s*\(\s*r\.[xyzw]\s*,\s*r\.[xyzw]\s*,.*__fmul_rn\s*\(\s*r\.[xyzw]\s*,\s*r\.[xyzw]\s*\)"
)


def extract_function_body(src: str, func_name: str) -> str:
    """Return the C++/CUDA definition body of func_name (ignoring call sites)."""
    pat = re.compile(rf"\b{re.escape(func_name)}\s*\(")
    for m in pat.finditer(src):
        pos = m.end() - 1
        pdepth = 0
        close_paren = -1
        for i in range(pos, len(src)):
            if src[i] == "(":
                pdepth += 1
            elif src[i] == ")":
                pdepth -= 1
                if pdepth == 0:
                    close_paren = i
                    break
        if close_paren == -1:
            continue
        j = close_paren + 1
        while j < len(src) and src[j] in " \t\r\n":
            j += 1
        if j >= len(src) or src[j] != "{":
            continue
        depth = 0
        for i in range(j, len(src)):
            if src[i] == "{":
                depth += 1
            elif src[i] == "}":
                depth -= 1
                if depth == 0:
                    return src[m.start() : i + 1]
    return ""


def audit_hc_soa128_sources(fused_gr_src: str, gr_parity_src: str) -> list[str]:
    """Return a list of contract violation IDs (empty means PASS)."""
    if "fused_gr_hc_soa128_repack_inplace" not in fused_gr_src:
        return []
    errors: list[str] = []

    helper_body = extract_function_body(fused_gr_src, "gr_ssp4_locked")
    helper_locked = bool(helper_body and _LOCKED_SSP_EXPR_RE.search(helper_body))

    for kname in ("gr_down_q8_soa128_kernel", "gr_down_q8_q4_kernel", "gr_down_q8_nospill_kernel",
                  "gr_down_q8_fast_kernel"):
        body = extract_function_body(fused_gr_src, kname)
        if not body:
            continue
        uses_locked = bool(_LOCKED_SSP_EXPR_RE.search(body)) or (helper_locked and "gr_ssp4_locked(" in body)
        if _UNCONSTRAINED_SSP_RE.search(body) or not uses_locked:
            errors.append(f"BUG_A_SSP_FMA:{kname}")

    wide_body = extract_function_body(fused_gr_src, "fused_gr_q8_wide")
    if wide_body and "hc_soa128_lookup" not in wide_body:
        errors.append("BUG_B_WIDE_GUARD:fused_gr_q8_wide")

    en_body = extract_function_body(fused_gr_src, "fused_gr_hc_soa128_enabled")
    if en_body and "hc_q8_tc_mode" not in en_body:
        errors.append("BUG_C_TC_MODE_GUARD:fused_gr_hc_soa128_enabled")

    if gr_parity_src and "STRATA_HC_SOA128" not in gr_parity_src:
        errors.append("MISSING_GR_PARITY_SOA128")

    return errors


class TestHcSoa128Contract(unittest.TestCase):
    def test_repo_sources_satisfy_contract(self) -> None:
        fused_src = FUSED_GR.read_text(encoding="utf-8", errors="replace")
        parity_src = GR_PARITY.read_text(encoding="utf-8", errors="replace")
        self.assertEqual(audit_hc_soa128_sources(fused_src, parity_src), [])

    def test_fast_kernel_locks_only_on_cuda_13_2_and_newer(self) -> None:
        # int-0232 / A6 (#11591): Qwen4 (STRATA_Q4_OPT) locks across all CUDA toolkits for 100% draft parity;
        # non-Qwen4 models keep the lock on CUDA 13.2+ only, and HIP keeps the released order.
        src = FUSED_GR.read_text(encoding="utf-8")
        gate = src.split("#define STRATA_GR_FAST_SSP_LOCKED 1", 1)[0].rsplit("#if", 1)[1]
        self.assertIn("__CUDACC_VER_MINOR__ >= 2", gate)
        self.assertIn("defined(STRATA_Q4_OPT)", gate)
        self.assertIn("!defined(__HIPCC__)", gate)
        body = extract_function_body(src, "gr_down_q8_fast_kernel")
        self.assertEqual(body.count("#if STRATA_GR_FAST_SSP_LOCKED"), 2)
        self.assertEqual(body.count("gr_ssp4_released(r)"), 2)
        self.assertEqual(body.count("gr_ssp4_locked(r)"), 2)
        self.assertIn("return r.x * r.x + r.y * r.y + r.z * r.z + r.w * r.w;", extract_function_body(src, "gr_ssp4_released"))

    def test_loader_rejects_failed_inplace_repack(self) -> None:
        loader = (ROOT / "engine/src/core/native_dense.cpp").read_text(encoding="utf-8")
        repack = loader.split("if (hc_q8_env() && strata::kernels::fused_gr_hc_soa128_enabled())", 1)[1]
        before_registration = repack.split("hc_soa_keys_.push_back", 1)[0]
        self.assertRegex(before_registration, r"if\s*\(\s*!strata::kernels::fused_gr_hc_soa128_repack_inplace")
        self.assertIn("return false;", before_registration)

    def test_wide_default_is_not_replaced_by_slices(self) -> None:
        src = FUSED_GR.read_text(encoding="utf-8")
        enabled = extract_function_body(src, "fused_gr_hc_soa128_enabled")
        self.assertIn("hc_wide_enabled()", enabled)
        self.assertIn("hc_wide_enabled()", extract_function_body(src, "fused_gr_q8_wide"))
        parity = GR_PARITY.read_text(encoding="utf-8")
        self.assertEqual(parity.count("fused_gr_read_multi(wa.data(), TW,"), 2)

    def test_catches_all_four_regressions(self) -> None:
        buggy_fused = """
        bool fused_gr_hc_soa128_enabled() { return hc_soa128_device_ok(); }
        bool fused_gr_hc_soa128_repack_inplace() { return true; }
        template <int T> __global__ void gr_down_q8_soa128_kernel() {
            if (rg == 0) ssp[k] += r.x * r.x + r.y * r.y + r.z * r.z + r.w * r.w;
        }
        static bool fused_gr_q8_wide() { return true; }
        """
        errs = set(audit_hc_soa128_sources(buggy_fused, "// no soa128 test"))
        self.assertEqual(
            errs,
            {
                "BUG_A_SSP_FMA:gr_down_q8_soa128_kernel",
                "BUG_B_WIDE_GUARD:fused_gr_q8_wide",
                "BUG_C_TC_MODE_GUARD:fused_gr_hc_soa128_enabled",
                "MISSING_GR_PARITY_SOA128",
            },
        )


if __name__ == "__main__":
    unittest.main()
