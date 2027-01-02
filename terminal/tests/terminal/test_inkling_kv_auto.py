"""0.2.24: `--kv auto` of Inkling-2-Mini by backend (engine/include/strata/core/ink_kv_rule.hpp, the engine's one rule, owner decisions 2026-12-01):

  CUDA (and an unnamed backend)  FP8 on every card and slot count;
  HIP (AMD)                      the 0.2.23 rule, unchanged: FP16, FP8 from 16 slots (FP8 costs the R9700 7% decode at 4K and 17% at 32K);
  Metal (Mac)                    FP16 (`--kv fp8` is available);
  SYCL (Intel)                   FP16 (its K/V is planned at the full context in FP16).

The plan (inkling_fit.auto_fp8_kv) must size the K/V the way the engine starts. K8V8 / K8V4 are never planned by default: they are only asked for (`--kv k8v8`), CUDA and CPU only."""
from __future__ import annotations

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


class AutoKvByBackend(unittest.TestCase):
    def test_cuda_and_unnamed_backends_are_fp8_at_every_card_and_slot_count(self):
        for backend in ("cuda", None, ""):
            for vram in CARDS:
                for n in SLOTS:
                    for offload in ("auto", "on", "off"):
                        self.assertTrue(F.auto_fp8_kv(vram, 32768, n, offload, backend=backend), (backend, vram, n, offload))

    def test_hip_keeps_the_0_2_23_rule(self):
        for vram in CARDS:
            for n in (1, 2, 4, 8, 15):
                self.assertFalse(F.auto_fp8_kv(vram, 32768, n, "auto", backend="hip"), (vram, n))        # FP16 below 16 slots
            for n in (16, 32, 64):
                self.assertTrue(F.auto_fp8_kv(vram, 32768, n, "auto", backend="hip"), (vram, n))         # FP8 from 16 slots
        # the planner's own reading of the card-size switch (no host K/V offload on HIP): FP8 on a card of 13 GiB or less
        self.assertTrue(F.auto_fp8_kv(12.0, 32768, 1, "off", backend="hip"))
        self.assertFalse(F.auto_fp8_kv(16.0, 32768, 1, "off", backend="hip"))

    def test_metal_and_sycl_are_fp16_by_default(self):
        for backend in ("sycl", "metal"):
            for vram in CARDS:
                for n in SLOTS:
                    self.assertFalse(F.auto_fp8_kv(vram, 32768, n, "auto", backend=backend), (backend, vram, n))

    def test_the_plans_say_which_type_they_planned(self):
        for backend, want in (("cuda", "fp8"), (None, "fp8"), ("hip", "fp16"), ("sycl", "fp16")):
            p = F.compute("SQ-10", 24.0, 64.0, 32768, backend=backend)
            self.assertEqual(p["kv_dtype"], want, backend)
        for backend, want in (("hip", "fp16"), ("metal", "fp16"), (None, "fp8")):
            p = F.compute_unified("SQ-10", 24.0, 32768, backend=backend)
            self.assertEqual(p["kv_dtype"], want, backend)

    def test_an_explicit_choice_still_wins(self):
        for backend in ("cuda", "hip"):
            self.assertEqual(F.compute("SQ-10", 24.0, 64.0, 32768, backend=backend, fp8_kv=False)["kv_dtype"], "fp16")
            self.assertEqual(F.compute("SQ-10", 24.0, 64.0, 32768, backend=backend, fp8_kv=True)["kv_dtype"], "fp8")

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
        # ink_main no longer sets FP8 at 16 slots for every backend (it made a Mac and an Intel card take FP8 by the back door)
        main = (REPO / "engine/src/inkling2/ink_main.cpp").read_text(encoding="utf-8")
        self.assertNotIn("cfg.bopts.kv_dtype_auto && cfg.bopts.parallel >= 16", main)
        # the 0.2.23 AMD switches are still read
        hip = (REPO / "engine/src/inkling2/hip/ink_hip_backend.hip.cpp").read_text(encoding="utf-8")
        self.assertIn("STRATA_HIP_KV_FP8_SMALL", hip)


if __name__ == "__main__":
    unittest.main()
