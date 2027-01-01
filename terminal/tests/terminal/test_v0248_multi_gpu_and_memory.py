"""Wave-1 regression tests for v0.2.48: #12406, #12530, NC-04 (#10475/#8339), NC-01 (TTM), NC-02 (#11611), NC-13 (#10981/#11976)."""
from __future__ import annotations

import sys
import unittest
from unittest import mock
from pathlib import Path

TERMINAL = Path(__file__).resolve().parents[2]
if str(TERMINAL) not in sys.path:
    sys.path.insert(0, str(TERMINAL))

from serve import nemochonk_kind, qwen4_kind, server  # noqa: E402
from strata_control import gpu_fit, nemochonk_family, nemochonk_fit, qwen4_family  # noqa: E402


class TestQwen4PerCardKvResident12406(unittest.TestCase):
    def test_dual_16gb_1m_keeps_kv_resident_32768(self):
        # 2x 16 GB aggregate = 32 GB, per-card = 16 GB -> MUST keep --kv-resident 32768 at 1M ctx
        self.assertEqual(
            gpu_fit.unsloth_kv_resident_default(32.0, 64.0, 1048576, kv="int8", gpu_count=2, per_card_vram_gb=16.0),
            32768,
        )
        self.assertEqual(
            gpu_fit.unsloth_kv_resident_default(32.0, 64.0, 1048576, kv="int8", gpu_count=2),
            32768,
        )
        args = qwen4_family.kv_resident_args(32.0, 64.0, 1048576, kv="int8", parallel=2, gpu_count=2, per_card_vram_gb=16.0)
        self.assertIn("--kv-resident", args)
        # Single 24 GB card at C1 still drops --kv-resident (A7.5)
        self.assertIsNone(gpu_fit.unsloth_kv_resident_default(24.0, 64.0, 131072, kv="int8", gpu_count=1))

    def test_drop_multi_chat_kv_resident_preserves_dual_16gb(self):
        cfg = {"arch": "qwen4exp_q4_lite", "gpu": [0, 1], "parallel": 2}
        args = ["--max-context", "1048576", "--kv-resident", "32768", "--batch", "2"]
        kept = qwen4_kind.drop_multi_chat_kv_resident(cfg, args)
        self.assertIn("--kv-resident", kept)


class TestNemoChonkMemoryAndMultiGpu(unittest.TestCase):
    def test_12530_10gb_and_12gb_256k_do_not_auto_kv_resident(self):
        self.assertIsNone(nemochonk_fit.auto_kv_resident_cells(10.0, 262144))
        self.assertIsNone(nemochonk_fit.auto_kv_resident_cells(12.0, 262144))
        self.assertEqual(nemochonk_fit.auto_kv_resident_cells(10.0, 524288), 8192)
        self.assertEqual(nemochonk_fit.auto_kv_resident_cells(8.0, 131072), 8192)
        self.assertEqual(nemochonk_fit.auto_kv_resident_cells(24.0, 524288), 16384)

    def test_nc04_main_first_gpu_indices_and_ordered_gpus(self):
        cfg = {
            "arch": "nemochonk",
            "args": ["--model", "NemoChonk-Nano-95B-A7B-Ultra.strata", "--ctx", "131072"],
            "gpu": [0, 1],
            "gpu_order": "as_given",
            "gpu_roles": {"0": "helper", "1": "main"},
        }
        self.assertEqual(nemochonk_kind._gpu_indices(cfg), [1, 0])
        self.assertEqual(server.ordered_gpus(cfg), [1, 0])

    def test_nc01_linux_ttm_cap_bounds_ram_gib(self):
        cfg = {
            "arch": "nemochonk",
            "backend": "hip",
            "args": ["--model", "NemoChonk-Nano-95B-A7B-Compact.strata", "--ctx", "131072"],
        }
        with mock.patch.object(nemochonk_kind, "_ram_now", return_value=(64.0, 60.0)), \
                mock.patch.object(nemochonk_kind, "_amd_apu", return_value=False), \
                mock.patch.object(nemochonk_kind, "_hip_names_for", return_value=None), \
                mock.patch.object(nemochonk_kind, "_card_gib", return_value=16.0), \
                mock.patch.object(nemochonk_kind, "_linux_ttm_gib", return_value=24.0):
            out = nemochonk_kind.memory_args(list(cfg["args"]), cfg, [])
            ram_val = float(out[out.index("--ram-gib") + 1])
            self.assertLessEqual(ram_val, 22.0)

    def test_nc02_linux_display_floor_and_headless_override(self):
        cfg_desktop = {
            "arch": "nemochonk",
            "backend": "cuda",
            "args": ["--model", "NemoChonk-Nano-95B-A7B-Compact.strata", "--ctx", "131072"],
            nemochonk_family.RESOURCE_PROFILE_KEY: "performance",
        }
        with mock.patch.object(nemochonk_kind, "_ram_now", return_value=(64.0, 60.0)), \
                mock.patch.object(nemochonk_kind, "_card_gib", return_value=16.0), \
                mock.patch.object(nemochonk_kind, "_has_linux_display", return_value=True):
            out = nemochonk_kind.memory_args(list(cfg_desktop["args"]), cfg_desktop, [])
            self.assertIn("--vram-gib", out)
            self.assertEqual(float(out[out.index("--vram-gib") + 1]), 15.5)
        cfg_headless = {**cfg_desktop, "headless": True}
        with mock.patch.object(nemochonk_kind, "_ram_now", return_value=(64.0, 60.0)), \
                mock.patch.object(nemochonk_kind, "_card_gib", return_value=16.0), \
                mock.patch.object(nemochonk_kind, "_has_linux_display", return_value=False):
            out_h = nemochonk_kind.memory_args(list(cfg_headless["args"]), cfg_headless, [])
            self.assertNotIn("--vram-gib", out_h)

    def test_nc13_three_3090_1m_ultra_uses_peer_pool(self):
        gpus = [{"index": i, "vram_gb": 24.0, "compute_cap": "8.6"} for i in range(3)]
        out = nemochonk_fit.launch_plan("Ultra", gpus, 128.0, ctx=1048576, backend="cuda")
        self.assertIn("--peer-device", out["args"])
        self.assertIn("--peer-pool", out["args"])
        self.assertEqual(out["mode"], "peer_pool")


if __name__ == "__main__":
    unittest.main()
