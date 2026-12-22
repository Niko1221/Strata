#!/usr/bin/env python3
"""Unit tests for tools/validators/hc_soa128_contract_gate.py."""

from __future__ import annotations

import contextlib
import io
import json
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
VALIDATORS_DIR = HERE / "validators"
if str(VALIDATORS_DIR) not in sys.path:
    sys.path.insert(0, str(VALIDATORS_DIR))

from hc_soa128_contract_gate import audit_sources  # noqa: E402
from hc_soa128_contract_gate import main as contract_main  # noqa: E402


class TestHcSoa128ContractGate(unittest.TestCase):
    def test_clean_soa128_passes(self) -> None:
        fused = """
        bool fused_gr_hc_soa128_enabled() {
            return hc_q8_tc_mode() == 1 && hc_soa128_device_ok();
        }
        bool fused_gr_hc_soa128_repack_inplace() { return true; }
        int hc_soa128_lookup(const void* p) { return p ? 1 : 0; }
        template <int T> __global__ void gr_down_q8_soa128_kernel() {
            if (rg == 0) ssp[k] = fmaf(r.w, r.w, fmaf(r.z, r.z, fmaf(r.x, r.x, __fmul_rn(r.y, r.y))));
        }
        template <int T> __global__ void gr_down_q8_fast_kernel() {
            ssp[k] = fmaf(r.w, r.w, fmaf(r.z, r.z, fmaf(r.x, r.x, __fmul_rn(r.y, r.y))));
        }
        static bool fused_gr_q8_wide() {
            if (hc_soa128_lookup(a[0].q8_down) != 0 || hc_soa128_lookup(a[0].q8_up) != 0) return false;
            return true;
        }
        """
        parity = "// Covers STRATA_HC_SOA128 for T=1, T=2..8, and T=16 wide fallback"
        res = audit_sources(fused, parity, strict_base_fast_kernel=True)
        self.assertTrue(res["ok"])
        self.assertEqual(res["findings"], [])
        self.assertEqual(res["warnings"], [])

    def test_catches_all_four_contract_bugs(self) -> None:
        fused = """
        bool fused_gr_hc_soa128_enabled() { return hc_soa128_device_ok(); }
        bool fused_gr_hc_soa128_repack_inplace() { return true; }
        int hc_soa128_lookup(const void* p) { return p ? 1 : 0; }
        template <int T> __global__ void gr_down_q8_soa128_kernel() {
            if (rg == 0) ssp[k] += r.x * r.x + r.y * r.y + r.z * r.z + r.w * r.w;
        }
        template <int T> __global__ void gr_down_q8_fast_kernel() {
            ssp[k] += r.x * r.x + r.y * r.y + r.z * r.z + r.w * r.w;
        }
        static bool fused_gr_q8_wide() {
            if (a[0].q8_down == nullptr) return false;
            return true;
        }
        """
        res = audit_sources(fused, "// no soa coverage")
        self.assertFalse(res["ok"])
        ids = {f["id"] for f in res["findings"]}
        self.assertEqual(
            ids,
            {
                "BUG_A_UNCONSTRAINED_SSP_FMA",
                "BUG_B_WIDE_READS_SOA128_AS_AOS",
                "BUG_C_SOA128_REPACK_MISSING_TC_MODE_GUARD",
                "MISSING_GR_PARITY_SOA128_COVERAGE",
            },
        )
        warn_ids = {w["id"] for w in res["warnings"]}
        self.assertIn("BASE_FAST_KERNEL_SSP_UNCONSTRAINED", warn_ids)

    def test_vacuous_pass_without_soa128(self) -> None:
        res = audit_sources("int main() { return 0; }", "")
        self.assertTrue(res["ok"])
        self.assertFalse(res["has_soa128"])

    def test_live_repo_cli_json_passes(self) -> None:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = contract_main(["--repo", str(REPO_ROOT), "--json"])
        self.assertEqual(rc, 0)
        payload = json.loads(buf.getvalue())
        self.assertTrue(payload["ok"])
        self.assertEqual(payload["findings"], [])


if __name__ == "__main__":
    unittest.main()
