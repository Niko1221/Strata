"""Universal auto KV-spill, multi-slot (C8/C16/C32) VRAM protection & 4-tier spill unit tests (Wave 3B)."""

from __future__ import annotations

import unittest
from unittest.mock import patch

from strata_control import gpu_fit, qwen4_family, qwen4_fit
from serve import qwen4_kind


class UniversalKvSpillPolicyTests(unittest.TestCase):
    def test_start_fit_keeps_a_hand_edited_kv_window(self):
        from serve import server

        args = ("--native trunk.gguf --ple-gguf ple.gguf --max-context 262144 --kv int8 "
                "--kv-resident 16384 --prefill 4096 --vram-reserve-mib 128 --draft dflash2 --draft-fallback none").split()
        cfg = {"arch": qwen4_family.ARCH, "backend": "cuda", "model_name": "qwen4-35b-a3b-custom", "args": args}
        written = list(args)
        written[written.index("--kv-resident") + 1] = "8192"
        # Same current args, but only a change since setup wrote them is a user override.
        with patch.object(server, "drafting_vram_mib", return_value=8188), \
             patch.object(server.drafting, "hardware_of_config", return_value=("cuda", ["sm_86"])), \
             patch.object(server.drafting, "apply"), \
             patch.object(qwen4_kind, "with_windows_vram_rule", side_effect=lambda c, a, announce: a):
            for saved, expected in ((list(args), "4096"), (written, "16384")):
                with self.subTest(saved=saved):
                    out = server.engine_args({**cfg, "args_written": saved}, announce=False)
                    self.assertEqual(out.count("--kv-resident"), 1)
                    self.assertEqual(out[out.index("--kv-resident") + 1], expected)

    def test_8gb_12gb_c1_long_context(self):
        # 8 GB and 12 GB discrete GPUs (RTX 5070 / 3060 / RX 6700 XT) at C1 128K & 256K:
        for vram in (8.0, 12.0):
            for ctx in (131072, 262144):
                for be in ("cuda", "hip", "sycl"):
                    p = qwen4_fit.kv_spill_plan(vram, 32.0, ctx, parallel=1, kv="int8", build="Compact", backend=be)
                    self.assertTrue(p["spill_active"], (vram, ctx, be, p))
                    self.assertIsNotNone(p["kv_resident"])
                    self.assertLessEqual(p["kv_resident"], 16384)
                    self.assertGreater(p["vram_saved_gib"], 0.8)
                    args = qwen4_family.kv_resident_args(vram, 32.0, ctx, kv="int8", backend=be)
                    self.assertEqual(args, ["--kv-resident", "16384"])

    def test_24gb_c8_c16_hot_expert_protection(self):
        # 24 GB card (RTX 4090 / 3090) running Compact at C8 & C16 @ 128K:
        for par in (8, 16):
            p = qwen4_fit.kv_spill_plan(24.0, 64.0, 131072, parallel=par, kv="int8", build="Compact", backend="cuda")
            self.assertTrue(p["spill_active"], (par, p))
            self.assertGreaterEqual(p["kv_resident"], 8192)
            self.assertGreater(p["vram_saved_gib"], 8.0)
            n = gpu_fit.unsloth_kv_resident_default(24.0, 64.0, 131072, kv="int8", parallel=par)
            self.assertIsNotNone(n)
            self.assertGreaterEqual(n, 8192)
            self.assertLessEqual(n, 32768)

    def test_32gb_c8_c32_and_512k_1m_across_all_vendors(self):
        # 32 GB cards (RTX 5090, R9700, Arc Pro B70):
        # - Compact C1 128K fits 100% experts + full KV -> no spill needed!
        c1_fit = qwen4_fit.kv_spill_plan(32.0, 128.0, 131072, parallel=1, kv="int8", build="Compact", backend="cuda")
        self.assertFalse(c1_fit["spill_active"])
        self.assertEqual(c1_fit["reason"], "already_all_resident")

        # - Balanced C1 512K & 1M: must auto-spill across CUDA, HIP, SYCL!
        for ctx in (524288, 1048576):
            for be in ("cuda", "hip", "sycl"):
                p = qwen4_fit.kv_spill_plan(32.0, 128.0, ctx, parallel=1, kv="int8", build="Balanced", backend=be)
                self.assertTrue(p["spill_active"], (ctx, be, p))
                self.assertGreater(p["vram_saved_gib"], 3.0)

        # - C8 / C16 / C32 @ 128K on 32 GB: kv_spill_plan recommends spilling across CUDA, HIP, SYCL;
        #   S4-serve keeps kv_resident_args empty on >= 24 GB multi-chat so shared KV stays on GPU, while
        #   16 GB multi-chat emits --kv-resident to protect hot experts!
        for par in (8, 16, 32):
            for be in ("cuda", "hip", "sycl"):
                p = qwen4_fit.kv_spill_plan(32.0, 128.0, 131072, parallel=par, kv="int8", build="Balanced", backend=be)
                self.assertTrue(p["spill_active"], (par, be, p))
                self.assertGreaterEqual(p["kv_resident"], 8192)
                self.assertEqual(qwen4_family.kv_resident_args(32.0, 128.0, 131072, kv="int8", backend=be, parallel=par), [])
                args16 = qwen4_family.kv_resident_args(16.0, 64.0, 131072, kv="int8", backend=be, parallel=par)
                self.assertEqual(len(args16), 2)
                self.assertEqual(args16[0], "--kv-resident")
                self.assertGreaterEqual(int(args16[1]), 8192)

        # - Even at 32K context on 16 GB, C32 demands 33 * 0.35 = 11.5 GiB -> multi-slot kv_resident_args protects VRAM!
        args_32k = qwen4_family.kv_resident_args(16.0, 64.0, 32768, kv="int8", backend="cuda", parallel=32)
        self.assertEqual(args_32k, ["--kv-resident", "8192"])

    def test_uma_and_metal_never_spill(self):
        for unified, be in ((True, "hip"), (True, "cuda"), (False, "metal")):
            p = qwen4_fit.kv_spill_plan(64.0, 128.0, 524288, parallel=8, kv="int8", build="Ultra", unified=unified, backend=be)
            self.assertFalse(p["spill_active"])
            self.assertEqual(p["reason"], "uma_skip")

    def test_serve_qwen4_kind_preserves_kv_resident_on_multi_slot(self):
        # When gguf_kv_grow(be) is True (e.g. Windows HIP), single-slot swaps --kv-resident -> --kv-grow,
        # but multi-slot (parallel >= 2 or --batch N) MUST keep --kv-resident because the engine disables --kv-grow!
        cfg_multi = {
            "arch": qwen4_family.ARCH,
            "backend": "hip",
            "model_name": "Qwen4-35B-A3B-UD-Q4_K_XL",
            "parallel": 8,
            "args": ["--native", "trunk.gguf", "--ple-gguf", "ple.gguf", "--max-context", "131072",
                     "--kv", "int8", "--kv-resident", "16384", "--batch", "8"],
        }
        with patch.object(qwen4_family, "gguf_kv_grow", return_value=True), \
             patch.object(qwen4_kind, "with_windows_vram_rule", side_effect=lambda c, a, announce=True: a):
            out = qwen4_kind.extra_args(cfg_multi, cfg_multi["args"], announce=False)
            self.assertIn("--kv-resident", out)
            self.assertNotIn("--kv-grow", out)

    def test_explicit_kv_resident_zero_forwarded_and_never_overridden(self):
        # Explicit --kv-resident 0 disables auto KV-spill and forwards both --kv-resident 0 and STRATA_KV_AUTO_RESIDENT=0.
        for vram, ctx, par in ((8.0, 262144, 1), (12.0, 131072, 1), (24.0, 131072, 8), (32.0, 524288, 1)):
            p = qwen4_fit.kv_spill_plan(
                vram, 64.0, ctx, parallel=par, kv="int8", build="Compact", backend="cuda", explicit_kv_resident=0
            )
            self.assertEqual(p["kv_resident"], 0)
            self.assertFalse(p["spill_active"])
            self.assertEqual(p["reason"], "explicit_off")
            self.assertEqual(p["args"], ["--kv-resident", "0"])
            self.assertEqual(p["env"], {"STRATA_KV_AUTO_RESIDENT": "0"})
            self.assertEqual(p["host_kv_gib"], 0.0)
            self.assertEqual(p["vram_saved_gib"], 0.0)

        # Positive explicit window forwards --kv-resident N cleanly without disabling auto env.
        p_pos = qwen4_fit.kv_spill_plan(
            12.0, 64.0, 131072, parallel=1, kv="int8", build="Compact", backend="cuda", explicit_kv_resident=16384
        )
        self.assertEqual(p_pos["kv_resident"], 16384)
        self.assertTrue(p_pos["spill_active"])
        self.assertEqual(p_pos["reason"], "explicit")
        self.assertEqual(p_pos["args"], ["--kv-resident", "16384"])
        self.assertEqual(p_pos["env"], {})

        # serve/qwen4_kind preserves explicit kv_resident=0 in args and sets STRATA_KV_AUTO_RESIDENT=0.
        cfg_off = {
            "arch": qwen4_family.ARCH,
            "backend": "cuda",
            "model_name": "Qwen4-35B-A3B-UD-Q4_K_XL",
            "kv_resident": 0,
            "args": ["--native", "trunk.gguf", "--ple-gguf", "ple.gguf", "--max-context", "131072", "--kv", "int8"],
        }
        with patch.object(qwen4_kind, "with_windows_vram_rule", side_effect=lambda c, a, announce=True: a):
            out = qwen4_kind.extra_args(cfg_off, cfg_off["args"], announce=False)
        self.assertIn("--kv-resident", out)
        self.assertEqual(out[out.index("--kv-resident") + 1], "0")
        env: dict[str, str] = {}
        qwen4_kind.with_batch_slot_env(cfg_off, out, env, announce=False)
        self.assertEqual(env.get("STRATA_KV_AUTO_RESIDENT"), "0")

        # Saved config with stale `--kv-resident 16384` in args is overridden by cfg["kv_resident"] = 0 or positive value (#94 P1-2).
        cfg_override_zero = {
            **cfg_off,
            "kv_resident": 0,
            "args": ["--native", "trunk.gguf", "--ple-gguf", "ple.gguf", "--max-context", "131072", "--kv", "int8", "--kv-resident", "16384"],
        }
        with patch.object(qwen4_family, "gguf_kv_grow", return_value=True), \
             patch.object(qwen4_kind, "with_windows_vram_rule", side_effect=lambda c, a, announce=True: a):
            out_zero = qwen4_kind.extra_args(cfg_override_zero, cfg_override_zero["args"], announce=False)
        self.assertEqual(out_zero.count("--kv-resident"), 1)
        self.assertEqual(out_zero[out_zero.index("--kv-resident") + 1], "0")
        self.assertNotIn("--kv-grow", out_zero)

        cfg_override_pos = {**cfg_override_zero, "kv_resident": 32768}
        with patch.object(qwen4_family, "gguf_kv_grow", return_value=True), \
             patch.object(qwen4_kind, "with_windows_vram_rule", side_effect=lambda c, a, announce=True: a):
            out_pos = qwen4_kind.extra_args(cfg_override_pos, cfg_override_pos["args"], announce=False)
        self.assertEqual(out_pos.count("--kv-resident"), 1)
        self.assertEqual(out_pos[out_pos.index("--kv-resident") + 1], "32768")
        self.assertNotIn("--kv-grow", out_pos)

        # runner.apply_choices mirrors cfg["kv_resident"] for Qwen4 just like NemoChonk/Hy4.
        from strata_cli.launch import runner as R, settings as S
        q4_cfg = {"arch": qwen4_family.ARCH, "backend": "cuda", "exe": "component:strata-q4-lite",
                  "model_name": "Qwen4-35B-A3B-UD-Q4_K_XL",
                  "args": ["--native", "trunk.gguf", "--max-context", "131072", "--kv-resident", "16384"]}
        updated = R.apply_choices(q4_cfg, S.LaunchSettings(family="qwen4", kv_resident=0))
        self.assertEqual(updated["kv_resident"], 0)
        self.assertEqual(updated["args"][updated["args"].index("--kv-resident") + 1], "0")


if __name__ == "__main__":
    unittest.main()
