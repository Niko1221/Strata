# Community benchmark: RTX 5080 (sm_120), Qwen4-35B-A3B custom GGUF — engine 0.1.74 vs 0.1.76 vs 0.1.76 with the #8211/#7813 opt-in switches

Measured on 2026-12-08 (Linux, `tools/strata_bench.py --long`, 3 runs per test, medians) on one machine serving a
custom-label `Qwen4-35B-A3B` GGUF — the #8092/#8472 case, whose build resolution the engine update also touches.
Three arms, each a full restart of the same systemd-served profile with one difference: the engine/control version
(or, for the third arm, the opt-in `STRATA_*` environment switches). Every arm's own report and per-request
`results.json` are in the subfolders; this page compares them and reports the switch A/B that chose the third arm.

Speed only: no correctness or quality gate was run here (see Limits).

## Hardware and software

- GPU: NVIDIA GeForce RTX 5080, 16 GiB VRAM (GB203, sm_120), driver 620.85.02, CUDA 13.5 toolkit on the box
- CPU / RAM: AMD Ryzen 7 9700X (8C/16T), 60.4 GiB; NVMe + SATA storage, zram
- OS: CachyOS (Linux 7.3.8-1-cachyos)
- Strata Terminal: control 0.1.75.0 (arm 1, carrying the #8120 patch for the custom name) and 0.1.76 (arms 2-3);
  `strata` 0.2.28
- Engine: the `strata-q4-lite` shape package `linux-x86_64-cuda-cuda13`, 0.1.74 (arm 1) and 0.1.76 (arms 2-3), from the signed update feed
- A second GPU is installed but idle for all arms: Intel Arc Pro B60 (Battlemage G21, SYCL) and an AMD Radeon 610M iGPU

## Model and configuration (identical in all arms apart from the engine/env)

- Model: SC117 `Qwen4-35B-A3B-abliterated` `UD-Q4_K_M` GGUF, custom label — `model_name: qwen4-35b-a3b-custom-sc117-qwen4-abl`,
  23.1 GiB main-weights + 11.5 GiB PLE-table GGUF, `--expert-profile` + `--expert-cache auto`
- Start: `--kv int8 --max-context 1048576 --kv-resident 32768 --rope-scaling yarn --rope-scale 4 --prefill 4096
  --vram-reserve-mib 512 --mtp <runtime folder> --spec 3 --spec-min-p 0.5 --vision` (MTP sidecar and the picture-reader
  section kept for the unlisted name; control 0.1.75.0 carried the #8120 patch for this, control 0.1.76 the owner's
  `.gguf` build resolution — the effective engine argv of the arms differs only in `--conversation-cache-mib`
  (11776 vs 11008), which the newer control recomputes)
- The server is the one serving this machine's agent sessions; the bench runs against its HTTP API (`--url`), thinking
  off for the suite, temperature 0

## Results (medians; ranges in the subfolders' reports)

| Test | engine 0.1.74 | engine 0.1.76 | 0.1.76 + opt-in switches |
| --- | ---: | ---: | ---: |
| chat decode tok/s | 205.4 (176.5-229.0) | 185.7 (144.4-223.9) | 180.6 (159.8-238.8) |
| chat first token s | 1.63 (0.16-8.76) | 0.19 (0.14-0.21) | 0.21 (0.16-0.23) |
| 4K prompt tok/s | 5,776.7 (5,426.6-5,792.5) | 6,943.0 (6,870.6-6,961.0) | 7,008.4 (6,943.0-7,009.6) |
| 16K prompt tok/s | 6,195.5 (6,119.9-6,347.5) | 7,429.1 (7,424.3-7,484.5) | 7,486.2 (7,439.4-7,525.5) |
| 32K prompt tok/s | 6,275.7 (6,268.5-6,289.5) | 7,342.4 (7,326.3-7,357.6) | 7,417.0 (7,416.0-7,437.5) |
| 32K first token s | 5.13 | 4.39 | 4.36 |
| agent decode tok/s | 220.4 (205.9-248.9) | 226.3 (193.4-251.9) | 243.0 (217.0-261.5) |
| agent turn first token s | 0.56 | 0.50 | 0.51 |
| agent cache hit % | 71.26 | 71.26 | 71.27 |

The engine update alone (arm 1 → arm 2) is the large effect: **+17-20% prompt tok/s at 4K-32K** and chat TTFT
1.63 s → 0.19 s. The opt-in switches (arm 2 → arm 3) add **+0.8-1.0% prompt tok/s** and **+7.4% agent decode**;
the chat-decode medians move against each other inside their (wide, MTP-acceptance-dominated) ranges.

## The switch A/B behind arm 3

Interleaved A/B (each arm a restart; probe prompts unique per round so the conversation cache cannot help; the
engine's own `prompt_per_second` / `predicted_per_second`; GPU clocks logged per arm and stable at 2,872-2,902 MHz
SM / 14,801 MHz mem across all passes):

| Arm (env) | 32K prefill tok/s | decode tok/s (median of 3-4 samples) |
| --- | ---: | ---: |
| baseline (nothing set) | 7,419.8 / 7,407.7 (two passes) | 212.3 / 216.1 |
| `STRATA_SM120_PERF=1` | 7,512.5 / 7,474.9 | 207.0 / 220.0 |
| `STRATA_NV8211=1` | 7,509.5 (one pass) | 210.9 (one pass) |
| `STRATA_PF_MXFP8=1 STRATA_PF_MXFP8_MIN_N=512` | 7,428.8 (one pass) | 212.5 (one pass) |
| `STRATA_SELECT_TWO_PASS=1` | 7,449.0 (one pass) | not measured |
| `STRATA_PF_FUSED_WS=1` | 7,472.4 (one pass) | not measured |
| `STRATA_DEQUANT_SIDE=1` | 7,483.5 (one pass) | not measured |
| `STRATA_PF_W16_CACHE_MIB=auto` | 7,476.8 (one pass) | not measured |
| **combo** = `STRATA_SM120_PERF=1 STRATA_PF_MXFP8=1 STRATA_PF_MXFP8_MIN_N=512 STRATA_QSA_SPLIT_ATTN=1 STRATA_DENSE_I8_TC_MIN_T=5` | 7,502.9 / 7,465.9 | **229.8 / 226.1** |

Findings on this card (RTX 5080, sm_120, Qwen4-35B-A3B UD-Q4_K_M, `--kv int8`, MTP `--spec 3`):

- The four switches #8651 lists as "benchmark existing opt-in switches already in main"
  (`STRATA_SELECT_TWO_PASS`, `STRATA_PF_FUSED_WS`, `STRATA_DEQUANT_SIDE`, `STRATA_PF_W16_CACHE_MIB=auto`)
  changed nothing measurable at 4K-32K prefill (all within the ±2% run-to-run spread).
- `STRATA_SM120_PERF=1` and `STRATA_NV8211=1` alone are within noise of the released defaults here — consistent
  with `engine/include/strata/core/sm120_series.hpp` (the released per-arch sm_120 bundle is on when the switch is
  unset) and with the #8211 parts being small on a 16 GiB card where decode is MTP-acceptance- and bandwidth-bound.
- The **combo** is the only arm with a consistent decode win: +5-8% in the interleaved probe passes (the two
  passes measure +8.3% and +4.7%; medians 229.8 / 226.1 vs baseline 212.3 / 216.1) and +7.4% in the
  full suite's agent decode (15 samples), at +~1% prefill. That is arm 3's configuration, and what this box now runs.

## Limits

- **Parity is not measured here.** The combo includes the Tier-2 parts (#8651/#7813): MXFP8 K-quant MoE prefill
  (the closed #8439 measured a long-context KLD cost when it was default-ON) and the 22-bit Ozaki-G8 split QSA decode
  attention; the repo keeps them opt-in until a gate shows them bit-exact. Greedy outputs can differ from the released
  path at long context; no KLD or needle gate was run on this machine.
- One machine, one model, one context size per test; the chat-decode cells are dominated by MTP acceptance variance
  (ranges overlap across all arms).
- The three arms were not run back-to-back in one session: arm 1 before the `strata update`, arms 2-3 after. The
  clock logs and the interleaved probe passes above are what tie the arm-3 configuration to the switches rather than
  to drift.
- The engine 0.1.76 feed package was test-started by the updater and serves this box's live agent traffic; no engine
  was built from source for this report.

Per-request data and the tool-generated per-arm reports: `engine-0.1.74/`, `engine-0.1.76/`,
`engine-0.1.76-opt-in/`.