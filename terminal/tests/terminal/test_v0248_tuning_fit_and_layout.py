"""Wave-1 Batch 4 tests for v0.2.48:
- V0.2.48 #7: hipblaslt_tuning.check_stage() accepts <arch>-rocblas-<ver>.txt alongside <arch>-hipblaslt-<ver>.txt
- L2: vram_fit.plan() covers Qwen4-35B-A3B on NVIDIA and Radeon instead of returning unchanged
- L5: drafting.QWEN4_CARD_DRAFTER_TABLE + qwen4_card_drafter() per-card selection
- L12: models._candidate_by_layout() recognizes renamed/fine-tuned Qwen4-35B-A3B GGUFs using existing builds only
- L16: docs/CAPABILITIES.md includes Qwen4-35B-A3B and tools/capability_table.py --check passes
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

TERMINAL = Path(__file__).resolve().parents[2]
REPO = TERMINAL.parent
if str(TERMINAL) not in sys.path:
    sys.path.insert(0, str(TERMINAL))

from strata_control import drafting, hipblaslt_tuning, models, vram_fit  # noqa: E402


class TestRocblasTuningCheckStage(unittest.TestCase):
    def test_check_stage_accepts_valid_rocblas_and_rejects_wrong_arch(self):
        with tempfile.TemporaryDirectory() as td:
            stage = Path(td)
            (stage / "BUILD.json").write_text(json.dumps({"hipblaslt_version": 100500}), encoding="utf-8")
            tuning = stage / "tuning"
            tuning.mkdir()
            (tuning / "gfx1030-rocblas-5.8.0.txt").write_text(
                "# header\nSTRATA_ROCBLAS_TUNING_V1 gfx1030 5.8.0.\nf16o 2048 2048 2048 256 42\n",
                encoding="utf-8",
            )
            self.assertEqual(hipblaslt_tuning.check_stage(stage, ["gfx1030", "gfx1031"]), [])
            # Wrong architecture in package -> flagged
            problems = hipblaslt_tuning.check_stage(stage, ["gfx1201"])
            self.assertTrue(any("gfx1030-rocblas-5.8.0.txt" in p and "no code for" in p for p in problems), problems)
            # Empty data rows -> flagged
            (tuning / "gfx1030-rocblas-5.8.0.txt").write_text("STRATA_ROCBLAS_TUNING_V1 gfx1030 5.8.0.\n", encoding="utf-8")
            problems2 = hipblaslt_tuning.check_stage(stage, ["gfx1030"])
            self.assertTrue(any("0 data rows" in p for p in problems2), problems2)


class TestL2Qwen4VramFit(unittest.TestCase):
    def test_qwen4_measured_on_cuda_and_hip_steps_down_kv_resident_on_8gb(self):
        self.assertTrue(vram_fit.measured("qwen4-35b-a3b-ud-iq4_xs", 0, "cuda", "mtp"))
        self.assertTrue(vram_fit.measured("qwen4-35b-a3b-ud-iq4_xs", 0, "hip", "mtp"))
        fit_cuda = vram_fit.plan("qwen4-35b-a3b-ud-iq4_xs", 8.0, 131072, kv="int8", reserve_mib=512, vendor="cuda", drafter="mtp")
        self.assertTrue(fit_cuda.changed)
        self.assertIsNotNone(fit_cuda.kv_resident)
        self.assertLess(fit_cuda.kv_resident, 131072)
        fit_hip = vram_fit.plan("qwen4-35b-a3b-ud-iq4_xs", 8.0, 262144, kv="int8", reserve_mib=512, vendor="hip", drafter="mtp")
        self.assertTrue(fit_hip.changed)
        self.assertIsNotNone(fit_hip.kv_resident)


class TestL5Qwen4CardDrafterTable(unittest.TestCase):
    def test_per_card_drafter_table_routes_sycl_cuda_hip_and_metal(self):
        self.assertEqual(drafting.qwen4_card_drafter("cuda", ["sm_89"], model_name="qwen4-35b-a3b-ud-iq4_xs", vram_mib=24576), "mtp")
        self.assertEqual(drafting.qwen4_card_drafter("hip", ["gfx1201"], model_name="qwen4-35b-a3b-ud-iq4_xs", vram_mib=32768), "mtp")
        self.assertEqual(drafting.qwen4_card_drafter("metal", [], model_name="qwen4-35b-a3b-ud-iq4_xs"), "mtp")
        # Tight 8 GB CUDA card spilling a .strata tier backs off to plain ("off") via qwen4_auto_plain.
        self.assertEqual(drafting.qwen4_card_drafter("cuda", ["sm_86"], model_name="qwen4-35b-a3b-ultra", vram_mib=8192), "off")


class TestL12Qwen4LayoutRecognition(unittest.TestCase):
    def test_renamed_qwen4_gguf_recognized_by_layout_using_existing_build(self):
        with tempfile.TemporaryDirectory() as td:
            f = Path(td) / "MyCustomFineTune-Q4.gguf"
            f.write_bytes(b"GGUF")
            got = models._candidate_by_layout([f], 912, 36_500_000_000, {"Q4_K", "Q5_K", "Q6_K"})
            self.assertIsNotNone(got)
            self.assertEqual(got["family"], "qwen4-35b-a3b")
            self.assertEqual(got["model"], "UD-Q4_K_XL")
            self.assertEqual(got["basis"], "same_layout_other_build")


class TestL16CapabilitiesIncludesQwen4(unittest.TestCase):
    def test_capabilities_md_has_qwen4_and_check_passes(self):
        text = (REPO / "docs" / "CAPABILITIES.md").read_text(encoding="utf-8")
        self.assertIn("Qwen4-35B-A3B", text)
        proc = subprocess.run([sys.executable, str(REPO / "tools" / "capability_table.py"), "--check"], capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)


if __name__ == "__main__":
    unittest.main()
