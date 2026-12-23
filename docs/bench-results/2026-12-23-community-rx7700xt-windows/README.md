# Community Benchmark: AMD Radeon RX 7700 XT 12 GB (gfx1101) — Windows 11

Clean-host Windows 11 HIP benchmark of **Qwen4-35B-A3B (GSQ-RCO-Q3_K + Hermes LoRA + DFlash2)** on a 12 GB RDNA3 desktop card (**RX 7700 XT**, gfx1101), built from Strata 0.2.40 (715c2c3b1) + PR #11185 (moe_f16_kq.cu Q2_K/Q3_K FP16 WMMA prefill).

## Hardware & Software

| Component | Value |
|---|---|
| **GPU** | AMD Radeon RX 7700 XT 12 GB GDDR6, 192-bit (gfx1101, wave32) |
| **Driver** | AMD Adrenalin 32.0.32031.5009 (HAGS ON, Instant Replay OFF, GPU Tuning Default) |
| **CPU** | AMD Ryzen 7 5700X3D (8C/16T Zen 3, AVX2) |
| **RAM / PCIe** | 47.9 GiB DDR4-3200, PCIe Gen3 |
| **OS** | Microsoft Windows 11 Pro (10.0.26300, Build 26300), High Performance plan, PCIe ASPM OFF |
| **Engine** | Strata 0.2.40 (715c2c3b1) + PR #11185 (E3A5D34D1D0496E8), ROCm 10.2.0a20260930, Clang 24.0.0, q4_lite, gfx1101 |
| **Free VRAM (idle)** | 10.906 GiB (11,709,919,232 B) — see [device-selftest.txt](device-selftest.txt) |
| **Model** | Qwen4-35B-A3B GSQ-RCO-Q3_K (Hermes RL coding LoRA merged) + Qwen4-35B-A3B-ngram-Q8_0.gguf (--ple-io direct) + dflash2-q4_0-sel4.pack |

## Sanitized Configuration

- **Flags:** --kv q4_0 --kv-resident 32768 --max-context 262144 --vram-reserve-mib 960 --pcie-frac 0.35 --prefill 7488 --expert-cache auto --adapt-every 2 --adapt-decay 0.97 --adapt-swaps 48 --draft dflash2 --draft-tap block-input --draft-cap 5 --spec 6 --draft-conf 0.20 --lookup-chain 2
- **Env vars:** STRATA_PF_FUSED=1 STRATA_PF_F16=1 STRATA_PF_FUSED_KQ=1 STRATA_PF_DM16=1 STRATA_ROPE_TABLE_SKIP=1 STRATA_Q6_PACKED=0 STRATA_RESTORE_REASONING=1
- **Host hygiene:** Browser, Discord, Spotify, Steam, and games closed (freeing ~1.0–1.5 GiB WDDM VRAM vs typical desktop load).

## Clean-Host Live Server Results (ench-table.md)

| Metric | Result (Clean Host, 0.2.40 + PR #11185 + 960 + Q6=0) |
|---|---|
| **Decode, 16K-token context** (3 reps, 256 tok) | **92.6–109.1 tok/s** (25.6–26.8 ms/window, hit 87.0–91.4%) |
| **Decode, short prompt** (342–344 tok, 3 reps) | **116.0–118.7 tok/s** (24.8–25.0 ms/window, hit 89.0–90.4%) |
| **Held-out real prompts** (8 unseen prompts) | **95.1–126.9 tok/s** (hit 86.3–91.3%) |
| **Prefill, 16K prompt** (16,095–16,096 tok, 3 reps) | **1,710–1,712 tok/s** |
| **Expert cache hit rate** | **89.3%** (85.3% in suite, 91.4% on warm 16K) |
| **Coding 8-task suite** | **8/8 PASS in 11 s, median 150 tok/s** (spiral 166.2, lru 163.9, rackets 154.7, dijkstra 153.9) |

## Key 12 GB Windows WDDM Findings (Same-Day A/B on 0.2.40)

1. **STRATA_Q6_PACKED=0 + --vram-reserve-mib 960** (see #11202): Reclaims +730 MiB VRAM (+617 resident expert slots, 2,355 → 2,972 with background apps; ~4,105 free-plan slots on clean host) and improves 16K decode +8.3% (103.9/106.1 → 113.8 tok/s) and 16K prefill +6.3% (1,435/1,495 → 1,557 tok/s) bit-exact.
2. **PR #11185 (moe_f16_kq.cu Q2_K/Q3_K WMMA):** Fuses 38/40 layers on GSQ-RCO-Q3_K, lifting 16K prefill +15.1% in interleaved ABBA (1,242/1,337 → 1,494/1,475 tok/s with background apps; 1,710–1,712 tok/s clean host).
3. **Background Chromium/Electron apps:** Closing Brave, Discord, Spotify, and Steam lifted live server 16K prefill 1,444 → 1,712 tok/s (+18.6%), short decode 95–103 → 116–119 tok/s (+16%), and coding suite median 130 → 150 tok/s (+15%).
4. **Windows HAGS:** Keeping HAGS **ON** (HwSchMode=2) was faster than HAGS OFF (HwSchMode=1) on Windows 11 RDNA3.
