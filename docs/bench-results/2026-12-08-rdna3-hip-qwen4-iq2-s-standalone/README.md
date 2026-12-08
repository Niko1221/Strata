# Qwen4-35B-A3B GSQ-RCO IQ2_S on RX 7600 XT 16 GB (gfx1102): standalone speeds to 90K, MTP acceptance

**Date:** 2026-12-08
**Engine:** strata-q4-lite 0.1.76, Windows RDNA3 HIP (q4_lite shape engine), control from the same line, ROCm 10.2.0
**Model:** ISTA-DASLab Qwen4-35B-A3B GSQ-RCO IQ2_S, MTP layer patched to Qwen's 2026-12-07 version, trunk view rebuilt with tools/qwen4_split_gguf.py (12.01 GiB) and packed with tools/iq_pack.py --compat-bf16
**Related:** [issue #8180](https://github.com/Niko1221/Strata/issues/8180), [issue #8356](https://github.com/Niko1221/Strata/issues/8356)

## Hardware

| Item | Value |
|---|---|
| GPU | AMD Radeon RX 7600 XT, 16 GB, gfx1102 / RDNA3 |
| CPU | AMD Ryzen 5 7600X, 6C/12T |
| RAM | 31.1 GB |
| OS | Windows 11 |

## Settings

| Item | Value |
|---|---|
| Server context | 131072 |
| KV | int8, --kv-resident 32768 (one 90K run repeated at 20480) |
| Experts | --expert-cache auto, --expert-profile 40x256, --vram-reserve-mib 1280 |
| Draft | MTP depth 2 (--spec 2) |
| Environment | STRATA_RAM_KEEP_GIB=7 |
| Port | 8097 |

## Results

Prefill is computed over non-reused prompt tokens only. Each prompt is unique (a random header), so nothing is reused. 200 output tokens requested per request.

| Prompt tokens | Prefill tok/s | Decode tok/s | Draft acceptance | Accepted/proposed | Wall |
|---:|---:|---:|---:|---:|---:|
| 753 | 411.4 | 68.0 | 54% | 14/26 | 3.3 s |
| 1452 | 672.2 | 65.1 | 62% | 16/26 | 4.3 s |
| 2971 | 971.7 | 64.2 | 64% | 14/22 | 4.5 s |
| 6016 | 1019.7 | 63.0 | 54% | 14/26 | 7.5 s |
| 88850 | 1146.6 | 56.5 | 42% | 15/36 | 80.6 s |
| 88850, kv-resident 20480 | 1130.5 | 59.3 | 75% | 15/20 | 80.6 s |

## Load

Engine and model ready in 40.1 s (engine-reported load included). The CPU vision tower loads in 1.4 s, but the engine refuses image requests on this build ("this engine was started without --vision"), so these runs are text only.

## Memory after the 90K request

| Item | Value |
|---|---|
| Engine process working set | 10.29 GiB |
| Vision reader (CPU, separate process) | 0.84 GiB |
| Control process | 0.19 GiB |
| System commit | 37.7 / 50.1 GiB |
| GPU budget (engine log) | 15557 of 16368 MiB |
| K/V pinned in RAM (kv-resident 32768) | 1.29 GiB |
| Conversation cache | 3072 MiB |
| KV streaming at 90K | 91.6% of 1006450 block reads hit VRAM; 342.3 MiB from RAM |

## Notes

- This engine now loads and serves the ISTA GSQ-RCO IQ2_S on gfx1102 (issue #8356 was filed when it failed with missing IQ2 kernels and unknown ggml type 29).
- MTP draft acceptance falls with context length (54-64% on short prompts, 42% at 90K); it is content dependent.
- Lowering kv-resident to the 20480 minimum moved more KV to pinned RAM, slightly improving decode at 90K; the acceptance difference between the two 90K rows is partly content luck.
