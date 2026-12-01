"""0.2.24: `--kv auto` of Inkling-2-Mini is FP8 wherever the backend stores FP8 K/V (engine/include/strata/core/ink_kv_rule.hpp, the engine's one rule).

The plan (inkling_fit) must size the K/V the way the engine starts: FP8 on CUDA and HIP at every card size and slot count, FP16 where the engine keeps FP16 by default (SYCL: FP8 is
opt-in there; Metal: FP8 only in the M5 Max set, which a plan cannot see). K8V8 / K8V4 are never planned by default: they are only asked for (`--kv k8v8`), CUDA and CPU only."""
from __future__ import annotations

import re
import sys
import unittest
from pathlib import Path

TERMINAL = Path(__file__).resolve().parents[2]
if str(TERMINAL) not in sys.path:
    sys.path.insert(0, str(TERMINAL))

from strata_cli.launch import settings as LS
from strata_control import inkling_fit as F

REPO = TERMINAL.parent
CARDS = (4.0, 6.0, 8.0, 10.0, 12.0, 15.9, 16.0, 24.0, 32.0, 48.0)
SLOTS = (1, 2, 4, 8, 15, 16, 32, 64)


class AutoKvIsFp8(unittest.TestCase):
    def test_every_card_and_slot_count_is_fp8_on_cuda_hip_and_unknown_backends(self):
        for backend in ("cuda", "hip", None, ""):
            for vram in CARDS:
                for n in SLOTS:
                    for offload in ("auto", "on", "off"):
                        self.assertTrue(F.auto_fp8_kv(vram, 32768, n, offload, backend=backend), (backend, vram, n, offload))

    def test_sycl_and_metal_keep_fp16_by_default(self):
        for backend in ("sycl", "metal"):
            for vram in CARDS:
                for n in SLOTS:
                    self.assertFalse(F.auto_fp8_kv(vram, 32768, n, "auto", backend=backend), (backend, vram, n))

    def test_the_plans_say_which_type_they_planned(self):
        for backend, want in (("cuda", "fp8"), ("hip", "fp8"), (None, "fp8"), ("sycl", "fp16")):
            p = F.compute("SQ-10", 12.0, 32.0, 32768, backend=backend)
            self.assertEqual(p["kv_dtype"], want, backend)
        for backend, want in (("hip", "fp8"), (None, "fp8"), ("metal", "fp16")):
            p = F.compute_unified("SQ-10", 24.0, 32768, backend=backend)
            self.assertEqual(p["kv_dtype"], want, backend)

    def test_an_explicit_choice_still_wins(self):
        self.assertEqual(F.compute("SQ-10", 12.0, 32.0, 32768, backend="cuda", fp8_kv=False)["kv_dtype"], "fp16")
        self.assertEqual(F.compute("SQ-10", 12.0, 32.0, 32768, backend="cuda", fp8_kv=True)["kv_dtype"], "fp8")

    def test_fp8_never_plans_fewer_experts_on_the_card_than_fp16(self):
        for build in ("SQ-10", "SQ-15", "SQ-20"):
            for vram in (8.0, 12.0, 16.0, 24.0):
                for ctx in (8192, 32768, 131072):
                    fp16 = F.compute(build, vram, 64.0, ctx, backend="cuda", fp8_kv=False)
                    fp8 = F.compute(build, vram, 64.0, ctx, backend="cuda")
                    self.assertGreaterEqual(fp8["vram_gb"] + 1e-9, fp16["vram_gb"], (build, vram, ctx))
                    self.assertLessEqual(fp8["host_kv_gb"], fp16["host_kv_gb"] + 1e-9, (build, vram, ctx))

    def test_the_fp8_kv_is_half_the_fp16_bytes(self):
        fp16 = F.global_kv_gb(32768, 4, fp8_kv=False)
        fp8 = F.global_kv_gb(32768, 4, fp8_kv=True)
        self.assertAlmostEqual(fp8 * 2, fp16, delta=0.01)
        self.assertEqual(F.GLOBAL_KV_BYTES_PER_TOK_FP8 * 2, F.GLOBAL_KV_BYTES_PER_TOK_FP16)

    def test_recommend_passes_the_choice_down(self):
        auto = F.recommend(vram_gib=16, ram_gib=32, backend="cuda")
        fp16 = F.recommend(vram_gib=16, ram_gib=32, backend="cuda", fp8_kv=False)
        self.assertEqual(auto["placement"]["kv_dtype"], "fp8")
        self.assertEqual(fp16["placement"]["kv_dtype"], "fp16")


class LauncherAndEngineAgree(unittest.TestCase):
    def test_k8v8_and_k8v4_are_cuda_only_and_become_fp8_elsewhere(self):
        for backend in ("hip", "metal", "sycl"):
            for asked in ("k8v8", "k8v4"):
                self.assertEqual(LS.safe_inkling_kv(asked, backend), ("fp8", True), (backend, asked))
        for asked in ("fp16", "fp8", "k8v8", "k8v4"):
            self.assertEqual(LS.safe_inkling_kv(asked, "cuda"), (asked, False), asked)

    def test_the_launcher_writes_no_kv_flag_unless_one_was_asked_for(self):
        self.assertEqual(LS.safe_inkling_kv(None, "cuda"), (None, False))
        self.assertEqual(LS.safe_inkling_kv("", "hip"), (None, False))

    def test_the_engine_rule_and_the_start_up_line_exist_in_the_sources(self):
        hpp = (REPO / "engine/include/strata/core/ink_kv_rule.hpp").read_text(encoding="utf-8")
        self.assertIn("ink_kv_auto_rule", hpp)
        self.assertIn("ink_kv_choice_line", hpp)
        self.assertIn('"[kv] "', hpp)
        # every backend that decides auto calls the one rule and prints the line
        for rel in ("cuda/ink_cuda_backend.cu", "hip/ink_hip_backend.hip.cpp", "sycl/ink_sycl_backend.cpp", "metal/ink_metal_backend.mm"):
            src = (REPO / "engine/src/inkling2" / rel).read_text(encoding="utf-8")
            self.assertIn("ink_kv_auto_rule", src, rel)
            self.assertIn("ink_kv_choice_line", src, rel)
        # the old parallel / card-size rules are gone from the auto path of CUDA and HIP
        cuda = (REPO / "engine/src/inkling2/cuda/ink_cuda_backend.cu").read_text(encoding="utf-8")
        self.assertIsNone(re.search(r"kv_dtype\s*=\s*KvDtype::FP8_E4M3;\s*\n\s*\}\s*else if \(in\.kv_offload_mode", cuda))
        hip = (REPO / "engine/src/inkling2/hip/ink_hip_backend.hip.cpp").read_text(encoding="utf-8")
        self.assertNotIn("STRATA_HIP_KV_FP8_SMALL", hip)


if __name__ == "__main__":
    unittest.main()
