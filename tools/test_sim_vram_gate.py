#!/usr/bin/env python3
"""Unit tests for tools/validators/sim_vram_gate.py."""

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

from sim_vram_gate import main as sim_vram_gate_main  # noqa: E402
from sim_vram_gate import simulate_vram_gate  # noqa: E402


class SimVramGateTests(unittest.TestCase):
    def test_catches_multi_slot_24gb_oom_without_borrow_fallback(self) -> None:
        # Fits on 32 GB RTX 5090 across 8 slots, but OOMs on 24 GB without borrow/return.
        code, payload = simulate_vram_gate(
            host_vram_mib=32607.0,
            slots=(1, 2, 4, 8),
            kv_per_slot_mib=512.0,
            expert_pack_gib=18.6,
            fixed_dense_mib=2400.0,
            has_expert_borrow_fallback=False,
        )
        self.assertEqual(code, 1)
        self.assertFalse(payload["passed"])
        self.assertEqual(payload["failure_class"], "sim_24gb_multi_slot_oom")
        # 32 GB host itself still had plenty of headroom (why 5090-only testing hides the 24 GB OOM).
        self.assertGreater(payload["host_headroom_max_slots_mib"], 5000.0)

        metrics = payload["metrics"]
        assert isinstance(metrics, dict)
        self.assertEqual(metrics["reserve_mib_24gb_consumer"], 9567.0)
        self.assertEqual(metrics["reserve_mib_16gb_wddm"], 17657.0)
        self.assertGreater(metrics["max_deficit_mib_24gb_consumer"], 2000.0)
        self.assertLess(metrics["headroom_mib_24gb_consumer_s8"], 0.0)

    def test_passes_with_borrow_return_fallback(self) -> None:
        code, payload = simulate_vram_gate(
            host_vram_mib=32607.0,
            slots=(1, 2, 4, 8),
            kv_per_slot_mib=512.0,
            expert_pack_gib=18.6,
            fixed_dense_mib=2400.0,
            has_expert_borrow_fallback=True,
        )
        self.assertEqual(code, 0, payload)
        self.assertTrue(payload["passed"])
        self.assertIsNone(payload["failure_class"])

        metrics = payload["metrics"]
        assert isinstance(metrics, dict)
        self.assertGreaterEqual(metrics["min_resident_pct_24gb_consumer"], 65.0)
        self.assertGreaterEqual(metrics["min_resident_pct_16gb_wddm"], 40.0)
        self.assertEqual(metrics["max_deficit_mib_24gb_consumer"], 0.0)
        self.assertEqual(metrics["max_deficit_mib_16gb_wddm"], 0.0)

    def test_catches_16gb_only_multi_slot_oom_and_floor_breach(self) -> None:
        # 14.5 GiB pack fits 24 GB across 8 slots, but overflows 16 GB WDDM without borrow fallback.
        code, payload = simulate_vram_gate(
            host_vram_mib=32607.0,
            slots=(1, 2, 4, 8),
            kv_per_slot_mib=512.0,
            expert_pack_gib=14.5,
            fixed_dense_mib=2400.0,
            has_expert_borrow_fallback=False,
        )
        self.assertEqual(code, 1)
        self.assertEqual(payload["failure_class"], "sim_16gb_multi_slot_oom")

        # Even with borrow fallback, excessive KV growth breaches the 40% resident expert floor on 16 GB.
        code_floor, payload_floor = simulate_vram_gate(
            host_vram_mib=32607.0,
            slots=(1, 2, 4, 8),
            kv_per_slot_mib=1024.0,
            expert_pack_gib=18.6,
            fixed_dense_mib=2400.0,
            has_expert_borrow_fallback=True,
        )
        self.assertEqual(code_floor, 1)
        self.assertEqual(payload_floor["failure_class"], "sim_16gb_expert_floor_breach")

    def test_cli_print_commands_and_json(self) -> None:
        base = [
            "--host-vram-mib",
            "32607",
            "--slots",
            "1,2,4,8",
            "--kv-per-slot-mib",
            "512",
            "--expert-pack-gib",
            "18.6",
            "--fixed-dense-mib",
            "2400",
            "--has-expert-borrow-fallback",
        ]
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = sim_vram_gate_main(base + ["--print-commands"])
        self.assertEqual(rc, 0, buf.getvalue())
        out = buf.getvalue()
        self.assertIn("--vram-reserve-mib 9567", out)
        self.assertIn("--vram-reserve-mib 17657", out)

        jbuf = io.StringIO()
        with contextlib.redirect_stdout(jbuf):
            rc_json = sim_vram_gate_main(base + ["--json"])
        self.assertEqual(rc_json, 0)
        payload = json.loads(jbuf.getvalue())
        self.assertTrue(payload["passed"])
        self.assertIsNone(payload["failure_class"])


if __name__ == "__main__":
    unittest.main()
