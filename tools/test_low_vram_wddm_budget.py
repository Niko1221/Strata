#!/usr/bin/env python3
"""Unit tests for tools/validators/low_vram_wddm_budget.py."""

from __future__ import annotations

import contextlib
import io
import json
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
VALIDATORS_DIR = HERE / "validators"
if str(VALIDATORS_DIR) not in sys.path:
    sys.path.insert(0, str(VALIDATORS_DIR))

from low_vram_wddm_budget import main as budget_main  # noqa: E402
from low_vram_wddm_budget import simulate_dual_gpu_wddm_budget, simulate_vram_budget  # noqa: E402


class LowVramWddmBudgetTests(unittest.TestCase):
    def test_vram_reclamation_passes_and_increases_slots(self) -> None:
        code, payload = simulate_vram_budget(
            expert_pack_gib=18.6,
            fixed_dense_kv_gib=3.2,
            delta_overhead_mib=-568.0,
        )
        self.assertEqual(code, 0, payload)
        metrics = payload["metrics"]
        assert isinstance(metrics, dict)
        self.assertGreater(metrics["delta_slots_rtx_5060ti_16gb_wddm"], 250.0)

    def test_vram_overhead_regression_fails(self) -> None:
        code, payload = simulate_vram_budget(
            expert_pack_gib=18.6,
            fixed_dense_kv_gib=3.2,
            delta_overhead_mib=256.0,
            max_overhead_delta_mib=0.0,
        )
        self.assertEqual(code, 1)
        self.assertEqual(payload["failure_class"], "wddm_vram_regression")

    def test_dual_gpu_32gb_ram_ple_starvation_caught_and_direct_passes(self) -> None:
        # 2x 16 GB WDDM holds 100% UD-Q4_K_XL experts in VRAM, yet 23.02 GiB trunk + 10.73 GiB PLE
        # starves a 32 GB RAM PC under STRATA_RESIDENT_HEADROOM_GIB=8 unless --ple-io direct is used.
        code_fail, fail_payload = simulate_dual_gpu_wddm_budget(
            expert_pack_gib=19.922,
            trunk_pack_gib=23.02,
            ple_gib=10.73,
            ple_io_direct=False,
        )
        self.assertEqual(code_fail, 1, fail_payload)
        self.assertEqual(fail_payload["failure_class"], "dual_gpu_host_ram_starvation")

        code_ok, ok_payload = simulate_dual_gpu_wddm_budget(
            expert_pack_gib=19.922,
            trunk_pack_gib=23.02,
            ple_gib=10.73,
            ple_io_direct=True,
        )
        self.assertEqual(code_ok, 0, ok_payload)
        self.assertEqual(ok_payload["metrics"]["dual_gpu_residency_pct"], 100.0)

        code_ple, ple_payload = simulate_dual_gpu_wddm_budget(
            expert_pack_gib=19.922,
            trunk_pack_gib=0.0,
            ple_gib=25.0,
            ple_io_direct=False,
        )
        self.assertEqual(code_ple, 1, ple_payload)
        self.assertEqual(ple_payload["failure_class"], "dual_gpu_host_ram_starvation")

    def test_cli_json_output(self) -> None:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = budget_main(["--pack-gib", "18.6", "--fixed-gib", "3.2", "--delta-mib", "0", "--json"])
        self.assertEqual(rc, 0)
        payload = json.loads(buf.getvalue())
        self.assertTrue(payload["passed"])
        self.assertIsNone(payload["failure_class"])


if __name__ == "__main__":
    unittest.main()
