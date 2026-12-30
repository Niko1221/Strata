# 2026-12-22: AMD Radeon RX 9070 XT 16 GB (gfx1201) — Qwen4-35B-A3B **Compact v3** (`.strata`) on the q4_lite shape, engine 0.1.89

**Hardware:** Ryzen 7 9700X (8c/16t), 31.6 GB DDR5, AMD Radeon RX 9070 XT 16 GB (gfx1201), Windows 11
25H2 (26200.9974). Models and packs on a SATA3 SSD (VisionTek GoDrive 240 GB, ~500 MB/s).

**Software:** Strata app 0.2.38, Control **0.1.90**, Qwen4-35B-A3B engine **0.1.89** (`windows-x86_64-hip`),
served through llama-swap v279 on `:8080` (HIP, ROCm 10.2.0). Context 131,072, int8 KV, MTP drafting on.

**Model:** `Qwen4-35B-A3B-Compact-v3.strata` 15,262,613,504 B, prepared for the main route, plus the
mandatory lookup table `Qwen4-35B-A3B-PLE-Q4.gguf` 11,520,226,288 B (IQ4_NL, 160,003,086 rows) and the
375 MB MTP sidecar. The vision pack (893 MB) was downloaded but pictures are off.

## Full context-length ladder — stock settings

`--vram-reserve-mib 1536`, no environment overrides (no `STRATA_ATTN_LANECELL`, no CPU-share, no hipBLASLt
table). 2 repetitions per length, cache-proof prompts, temperature 0, `max_tokens` 400.
**14/14 HTTP 200, 0 engine faults, 0 launch failures** — the 1536 crash reported in #8387 does not
reproduce on this engine.

| Target tokens | Actual prompt tokens (median) | Prompt tok/s median [min–max] | Decode tok/s median [min–max] | TTFT s median |
|---:|---:|---|---|---:|
| 3,264 | 3,114 | 1,593.2 [1,420.6–1,765.7] | 136.4 [134.0–138.8] | 2.0 |
| 12,768 | 12,345 | 2,674.7 [2,495.9–2,853.5] | 153.6 [152.8–154.4] | 4.6 |
| 25,440 | 24,400 | 2,967.4 [2,924.8–3,009.9] | 151.4 [150.1–152.8] | 8.2 |
| 32,066 | 30,912 | 2,877.6 [2,850.7–2,904.4] | 151.9 [151.4–152.3] | 10.7 |
| 64,010 | 62,384 | 3,094.8 [3,077.0–3,112.7] | 111.3 [102.9–119.8] | 20.2 |
| 96,019 | 93,611 | 3,125.8 [3,114.7–3,137.0] | 103.8 [92.8–114.9] | 29.9 |
| 119,978 | 117,122 | 3,070.8 [3,070.6–3,071.0] | 111.1 [95.4–126.8] | 38.1 |

At this reserve the engine reports 92.0–92.3% decode expert-cache hits and 1,788 MiB free after the cache
was written.

## Tuned settings (the configuration this machine actually runs)

Same model, `--vram-reserve-mib 768` plus `STRATA_PREFILL_CPU_SHARE=0` and `STRATA_PREFILL_WARM=0`
(`STRATA_ATTN_LANECELL=0` and `STRATA_HIPBLASLT_TABLE=off` are no-ops here — see the controlled matrix
below). Spot checks, 2 reps each:

| Prompt tokens | Prompt tok/s | Decode tok/s | TTFT |
|---:|---:|---:|---:|
| 30,878 | 3,265.1 / 4,310.0 | 137.9 / 116.5 | 7.3–9.5 s |
| 62,034 | 4,402.5 / 4,423.5 | 120.6 / 98.0 | 14.2–14.9 s |

The 768 reserve holds 7,085 experts (8.12 GiB) instead of 5,375 — that is where the extra ~40% prefill and
the halved TTFT at 64K come from. The launch-generated defaults (2,560 MiB reserve) were the slow case:
1,538–1,956 tok/s prefill at 32–64K.

**Controlled matrix (2026-12-23): the reserve is the lever, not `STRATA_ATTN_LANECELL`.** The Qwen4-35B-A3B
(q4_lite) HIP build already leaves the lane-cell scorer out of its defaults (`arch_defaults.cpp`: "the
lane-cell scorer is the slow one there"; `arch_defaults_test.cpp` asserts it), so `=0` changes nothing.
Measured at a ~62K prompt, 2 reps per config: `=0` 3,941 vs unset 3,972 (0.8%, noise); the opt-in hipBLASLt
table `=on` 3,993 vs default 3,972 (0.5%, noise — the engine log confirms the table loaded). The same 768
reserve with a stock env measured 3,597; 1536 reserve with the tuned env 2,965; 1536 with stock env 1,747.
So reserve 1536 → 768 is +33.5% at the tuned env and +105.9% at stock env, and the share/warm bundle is
+10.0% at 768 and +69.7% at 1536. The earlier 4,402 at 64K came from that bundle, not from the switch.

## Coding decode

Prompt `beautifulprompts/navier-stokes-prompt.txt` (20 words), temperature 0, `max_tokens` 512, full 512
tokens returned with no early stop:

| Model | Decode tok/s | Drafts accepted |
|---|---:|---:|
| Compact v3 (this report) | 112.3 | 628 / 304 (48%) |
| DASLabs GSQ-RCO IQ3_XXS, same engine | 139.2 | 366 / 246 (67%) |
| gyro-s (Qwen3.8-Flash-Next), main engine 0.1.84 | 63.4 | 478 / 276 (58%) |

## Notes

- The GGUF route on the same box (Unsloth UD-IQ3_XXS, engine 0.1.79) measured 2,180 / 2,487 tok/s prefill
  and 112 / 124 decode at 32K / 64K. Compact v3 on 0.1.89 is roughly **2× the prefill** for a small decode
  step down; TTFT at 64K drops from ~26 s to 14.5 s.
- `.strata` packs are weights only — PLE, MTP and vision are separate downloads. Balanced v3 needs
  37.7 GB download plus 9.7 GB to prepare, which did not fit on this machine's free space.
- Quality: release notes give golden top-1 0.94618 for Compact against 0.94705 for the q4_lite GGUF route —
  a wash; Ultra is the near-lossless tier at 0.97743.

Per-request JSON: `results-1536-stock.json`. Harness: `bench_context_sweep.py` (same folder).
