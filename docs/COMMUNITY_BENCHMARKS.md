# Community benchmark results

Share measurements from your own hardware so other users can judge how Strata
might run on a similar machine. This guide suggests a report format and a pull
request workflow; a single model, GPU, or context length is enough to contribute.
There are two ways to measure. For results other people can compare with, run the **standard benchmark**: `strata bench run`
follows the draft protocol in [BENCHMARK_PROTOCOL.md](BENCHMARK_PROTOCOL.md) (fixed prompts, thinking on, the model card's
sampling, twelve sanity checks, about 2 to 4 minutes after the model has loaded on a fast card, more on a slow one) and writes `results.json` with
the hardware, versions and every request. For a quick look at your own machine, [`tools/BENCH.bat` / `tools/bench.sh`](#run-the-benchmark)
takes 3 to 10 minutes and writes a report in the format below.

The protocol is still a draft until a pilot has run on two kinds of hardware. The reports listed below were made before
it existed and are not standard results; they stay valid under this guide.

Existing [benchmark reports](bench-results/) provide examples. The
[engine 0.1.26 speed report](bench-results/2026-09-29-speed-0126/README.md)
includes hardware, settings, and per-run JSON. The
[technical details](DETAILS.md#speed-measured) explain the published measurements
and their limits. Report what you actually measured and label estimates separately.

## Community reports

- [2026-12-30: AMD Radeon RX 9070 XT 16 GB (gfx1201), Windows 11, Ryzen 7 9800X3D, 32 GB DDR5-6000](bench-results/2026-12-30-community-rx-9070-xt-win-qwen4-35b-a3b-ud-iq4-xs/README.md):
  Terminal `0.2.46` (engine `0.1.98`), `Qwen4-35B-A3B` `UD-IQ4_XS` at 131,072-token context, `--kv int8`;
  `tools/strata_bench.py --long`: chat decode 104.9 tok/s, 4K / 16K / 32K prefill 2,651.9 / 2,974.9 / 2,961.7 tok/s
  (TTFT 1.53 / 5.42 / 10.85 s), agent decode 105.9 tok/s with a 71.1 % conversation-cache hit. Speed only: no
  correctness run, and no same-day 0.1.94 baseline, so it neither confirms nor refutes the prefill change in #12360.
- [2026-12-29: AMD Radeon RX 6800 XT 16 GB (gfx1030), Ryzen 7 9700X, 60 GiB RAM, Linux (NixOS)](bench-results/2026-12-29-community-rx-6800xt-qwen4-35b-a3b-balanced/README.md):
  source build of v0.2.45 (`233fe3b3d`, engine 0.1.97, HIP `q4_lite`), `Qwen4-35B-A3B` Balanced native pack at 131,072-token context through `tools/strata_bench.py --long` against the tuned daily server (`--prefill 8192`, `--kv k8v4`, in-place Q8 packing: 4,281 expert slots, 32,768 KV cells resident): 4K/16K/32K fresh prefill 1,594/1,700/1,708 tok/s, agent decode 80.9 tok/s, agent cache hit 69.5 %; two chat requests failed (a verify copy-stream error and a 301 s silence with engine restart), disclosed in the report.
- [2026-12-28: NVIDIA RTX 3090 24 GB (sm_86), Ryzen 9 5950X, 96 GB RAM, Windows 11](bench-results/2026-12-28-community-rtx-3090-nemochonk-iq3s/README.md):
  `NemoChonk-Nano-95B-A7B` GSQ-RCO IQ3_S at 1M context: stock `main` (`464a7bde8`) and a custom source build that combines antchonk and open pull requests
  (not stock, not a release), three starts each.
- [2026-12-27: AMD Radeon RX 7700 XT 12 GB (gfx1101), Ryzen 7 5800X, 64 GB RAM, Windows 10](bench-results/2026-12-27-community-rx7700xt-qwen4-compact/README.md):
  Strata desktop with `strata-q4-lite` `0.1.94-windows-x86_64-hip`, `Qwen4-35B-A3B` Compact at 262,144-token context (`--kv int8 --kv-grow --spec 2 --vram-reserve-mib 1536`);
  live serving logs: decode 60–74 tok/s (~68 average over 15 requests), cold prefill ~1,136 tok/s, MTP draft acceptance ~79%, expert-cache hit 84–91%, engine ~8.6 GB working set.
  Same machine also lists a `Qwen3.8-Flash-Next` IQ3_XXS 128K preset (engine 0.1.55): decode 23.8 tok/s, 4K prompt 259.0 tok/s, ~45.8 GiB RSS.
  Observational report from serving logs and one tuning run; not the standard `strata bench run` protocol.
- [2026-12-27: 2x AMD Radeon RX 6900 XT 16 GB (gfx1030), Ryzen 5 5600X, 128 GB RAM, Linux](bench-results/2026-12-27-community-2x-rx-6900-xt-nemochonk-nano/README.md):
  NemoChonk Nano 95B-A7B GSQ-RCO IQ3_S with DMTP-5, standard-v1 at 131,072-token context: stock `main` `464a7bde8` on one card 618 / 575 tok/s prompt at 4K / 16K
  and 58.7 tok/s decode; an unmerged opt-in branch (`4721ee8c2`, not stock `main`, rerun 2026-12-30, part of its prompt path is lossy int8) 1,963 / 1,817 and 71.2 / 67.2 on one card, 2,727 / 3,288 and 96.7 / 92.0 on two.
  Marked nonconforming by the runner (unhashed files, branch commit not detected); sanity checks 12/12 in every run.
- [2026-12-24: NVIDIA TITAN RTX 24 GB (sm_75, PCIe 3.0 x16), Xeon E5-2680 v4, 70.6 GiB RAM, Linux](bench-results/2026-12-24-community-titan-rtx-nemochonk-nano-95b-a7b-ultra/README.md):
  stock `v0.2.41` (`b931c3063`, engine `0.1.93`, CUDA 13.0.88 `sm_75-real` source build), `NemoChonk-Nano-95B-A7B-Ultra` at `262,144`-token context (`--ram-gib 42.2 --cpu-experts 14 --spec 0`, 38% experts in VRAM / 23.17 GiB GPU used, 10 GiB host-RAM conversation cache); `tools/strata_bench.py --long`: short chat decode 48.5 tok/s (0.64 s TTFT), fresh 4K / 16K / 32K prompt 682.6 / 686.4 / 645.8 tok/s, 5-turn agent session 55.5 tok/s decode and 70.4% cache hit.
- [2026-12-22: AMD Radeon RX 9070 XT 16 GB (gfx1201), Ryzen 7 9700X, 31.6 GB RAM, Windows 11](bench-results/2026-12-22-community-rx9070xt-qwen4-compact-v3/README.md):
  Control `0.1.90`, Qwen4-35B-A3B engine `0.1.89` (q4_lite shape), `Qwen4-35B-A3B` **Compact v3** `.strata` pack + PLE-Q4 + MTP, 131,072-token context, int8 KV, MTP drafting on; 14/14 clean at stock `--vram-reserve-mib 1536` with no environment overrides (the #8387 crash does not reproduce on this engine), prefill 2,878–3,126 tok/s from 12K to 117K and decode 103.8–153.6; with `--vram-reserve-mib 768` plus `STRATA_ATTN_LANECELL=0` — **not a default, it has to be set explicitly, and on gfx1201 the useful value is 0** — the same pack reaches 4,402 tok/s prefill and 14.5 s TTFT at 64K; coding decode 112.3 tok/s.
- [2026-12-22: NVIDIA RTX 5060 Ti 16 GB (sm_120), Ryzen 7 7700X, ~32 GB RAM, Windows 11](bench-results/2026-12-22-community-moongate-nemochonk/README.md):
  Mistral 5 **NemoChonk Nano 95B-A7B**, `.strata` **v3.1 Compact** pack on the **ncx** engine (terminal serve bridge), 131,072-token context, bf16 elastic KV, drafting off (ncx gates speculative decode at 40% experts-in-VRAM; this card reaches 20%), experts tiered VRAM → RAM → NVMe; 14/14 clean, prefill flat at 1,711–1,837 tok/s from 12K to 111K, decode 30.5–40.5 tok/s, TTFT 6.4 s at 12K rising to 64.0 s at 111K.
- [2026-12-06: AMD Radeon RX 7900 XTX 24 GB (gfx1100), Windows 11, 32 GB RAM](bench-results/2026-12-06-community-rx-7900-xtx-32gb-ram-qwen4-ud-q4-k-xl/README.md):
  official Strata desktop `0.2.28` (`strata-q4-lite` `0.1.75.1`, `windows-x86_64-hip-rdna3`), `Qwen4-35B-A3B` `UD-Q4_K_XL` (reported in #8330 by `@icocoon`; `--ram-keep-gib 4` restores the full lend region on 32 GB RAM).
- [2026-12-06: NVIDIA RTX 5070 12 GB, Ryzen 7 9700X, 126 GB RAM, Windows 11](bench-results/2026-12-06-community-rtx-5070-12gb-qwen4-ultra-loop/README.md):
  `main` (`209be8e`), `Qwen4-35B-A3B` Ultra third-party `.strata` with Loop adapter on, `--kv int8`, `262,144`-token context (`tools/strata_bench.py`, reported in #8382 by `@SiNaPsEr0x`).
- [2026-12-06: NVIDIA RTX 3090 24 GB (sm_86), Ryzen 9 9950X3D, 96 GB RAM, Windows 11](bench-results/2026-12-06-standard-rtx-3090-qwen4-ultra/README.md):
  `strata bench run` standard results on `Qwen4-35B-A3B` Ultra (reported in #8403 by `@m-w-marker`).
- [2026-12-06: LattePanda Sigma 2 — Intel Core Ultra X7 358H / Arc B390 iGPU, 61 GB shared LPDDR5, Linux](bench-results/2026-12-06-community-arc-b390-igpu-qwen4-ud-q4-k-xl/README.md):
  `Qwen4-35B-A3B` `UD-Q4_K_XL` at `262,144`-token context on integrated graphics with no VRAM carve-out (reported in #8448 by `@r2d2-ricky`).
- [2026-12-05: AMD Radeon RX 9070 XT 16 GB (gfx1201), Ryzen 7 7800X3D, 96 GB RAM, Linux ROCm 7.2.4](bench-results/2026-12-05-community-rx-9070-xt-linux-hip/README.md):
  release binaries across 4 engine families (`0.1.75.1` Qwen4 GGUF + Ultra `.strata`, `0.1.73` Qwen3.8 IQ3_XXS / UD-IQ4_XS and Inkling 2 Mini SQ-15 / SQv2-20, `0.1.67` Hy4-Flash SQ-64 + Engram Q8), 131,072-token context; `standard-v1` and `tools/strata_bench.py --long` up to 32K + agent sessions (Qwen4 UD-IQ3_XXS 122.3 tok/s short / 154.9 tok/s agent; UD-Q4_K_XL 113.3 tok/s short / 5,838.2 tok/s 16K prefill / 147.1 tok/s agent).
- [2026-12-06: AMD Radeon RX 6900 XT 16 GB (gfx1030), Ryzen 7 7800X3D, 64 GB DDR5](bench-results/2026-12-06-community-rx-6900-xt-qwen4-35b-a3b-q6k-384k/README.md):
  custom source build (Strata `4e4ec7e28` + seven local gfx1030 patches, `cc0fa3709`; not stock `main`, not a release),
  a `Q6_K` GGUF of a Qwen4-35B-A3B derivative, 393,216-token context configured (speed measured on prompts up to about
  16K tokens, quality at 128K) with `--kv int8` and DFlash2 `selq4`, about half the experts in VRAM; greedy, one run per
  arm: chat decode 103.8 tok/s, agent decode 107.9 tok/s, prompt 2,105.5 / 2,457.0 tok/s at 4K / 16K. KFD GPU pauses in
  most runs; the end-to-end quality of its two W8A8 paths was not measured, and stock `main` was not run on this model.
  Per-request JSON and engine logs of the final runs are attached.
- [2026-12-06: RTX 5060 Ti 16 GB (sm_120) + RTX 3080 10 GB (sm_86), Ryzen 5 4500, 48 GiB RAM](bench-results/2026-12-06-community-qwen4-trunk40-split-2gpu/README.md):
    Qwen4-35B-A3B-Uncensored Q4_K_M (MouseWurX) on a locally built q4_lite engine (CUDA 13.5, sm_86 + sm_120);
    the PLE n-gram table and the MTP draft block split out of the GGUF (the table memory-mapped from NVMe, the draft
    block unused) with the 40-layer dense trunk packed no-requant across both cards' VRAM: prefill 1.54 → 1,162.4 tok/s
    and decode 1.10 → 173.91 tok/s against the full-file mmap baseline (all 10,240 experts resident, zero SSD reads at
    decode), plus a 131K-context `--kv-resident 20480` row. Direct single-request timings, not the standard suite.
- [2026-12-06: AMD RX 9070 XT 16 GB (gfx1201), Ryzen 7 9700X at 65 W ECO, 31.6 GB RAM](bench-results/2026-12-06-community-rx9070xt-qwen4-reserve1280/README.md):
  Qwen4-35B-A3B Unsloth UD-IQ3_XXS through a native-experts pack with a BF16 MTP sidecar, 128K context,
  engine 0.1.74 (Strata 0.2.27), `--vram-reserve-mib 1280`; three runs at each of seven lengths from 3,115 to
  117,207 tokens — prefill 2,268 t/s median at 30K rising to 2,332 t/s at 94K, decode 142–146 t/s, first token
  50.4 s at 117K, 21 of 21 requests served. The ~2× prefill over the gfx12 defaults comes from
  `STRATA_ATTN_LANECELL=0`; `STRATA_MMQ_KQ` is inert on this IQ3_XXS pack. The same reserve with
  `STRATA_PREFILL_CPU_SHARE` armed crashes the first long prompt — filed as #8387.
- [2026-12-06: same rig, Qwen3.8-Flash-Next "gyro-s"](bench-results/2026-12-06-community-rx9070xt-gyro-s/README.md):
  engine 0.1.73, 25.8 GB of experts streamed from a 240 GB SATA3 SSD at `--vram-reserve-mib 1536`; prefill
  658.6 t/s at 3K rising to ~981 t/s at 120K, decode 80–133 t/s, first token 119.4 s at 120K, no failed
  requests. The first rep of a cold start measured 201.5 t/s against 681.9 t/s warm, so the numbers are
  storage-bound rather than engine-bound.
- [2026-12-04: 2x Tesla PG500-216 + 1x Tesla V100-PCIE-32GB (sm_70), dual Xeon E5-2696 v3, 128 GiB RAM](bench-results/2026-12-04-community-3x-tesla-32gb-qwen4-35b-a3b/README.md):
  engine built from the qwen4 bring-up (PR #7774, 0.1.73, q4_lite/sm_70), Qwen4-35B-A3B Unsloth
  UD-Q8_K_XL with the PLE shard and the converted MTP sidecar, 262,144-token context; standard
  suite on two forms (2x PG500 NUMA-local: chat decode 104.5, 16K prompt 3 620.6, agent 112.5;
  3-card even 13/14/13: chat 105.3, 16K prompt 4 161.3, agent 110.5), plus single-card and
  3-replicated-instance observations, MTP acceptance 33-51 %, and a llama.cpp b12973 comparison.
- [2026-12-04: AMD Radeon VII 16 GB (gfx906), Xeon E5-2690 v3, 126 GiB RAM](bench-results/2026-12-04-community-radeon-vii-qwen4/README.md):
  Qwen4-35B-A3B UD-IQ3_XXS through a native-experts pack, 32,768-token context; decode 49.9 tok/s and first token
  0.55 s on short chat, 478.9 tok/s at a 4K prompt, 515.1 tok/s at 16K; 70.7% conversation-cache hits over an agent session.
- [2026-12-04: same card, Qwen3.8-Flash-Next IQ3_XXS as the baseline](bench-results/2026-12-04-community-radeon-vii-flash-next/README.md):
  engine 0.1.62 (Strata 0.2.16), 8,192-token context; decode 24.7 tok/s and first token 1.61 s, 162.5 tok/s at a 4K prompt;
  16K and 32K skipped at that context.
- [2026-09-30: RTX 5090, Core Ultra 9 285K, 64 GB RAM](bench-results/2026-09-30-community-rtx-5090/README.md):
  Strata 0.1.29, original Flash-Next IQ2_XS, 131,072-token context; three runs
  each at 4,096, 32,768, and 128,000 prompt tokens, plus six recall checks.
- [2026-10-08: 2x TITAN RTX 24 GB (sm_75, NVLink present but unused), Xeon E5-2696 v4 without AVX-512, 125 GiB RAM](bench-results/2026-10-08-community-2x-titan-rtx-0.1.40.3/README.md):
  Strata v0.1.40.3 source build, original Flash-Next IQ3_S, 262,144-token context (the model native window) with --vision and --reasoning-budget-tokens 12000; three runs each at 4,096, 32,768 and 128,000 prompt tokens. Decode 70.9/77.3/71.1 tok/s, prompt 868.9/1548.9/1626.9 tok/s at those three lengths, 8,649 cached experts, needles 6/6 at 32k and 128k. Notes that NVLink is not used by the engine.
- [2026-10-03: 2x AMD Instinct MI50 16 GB (gfx906), Xeon E5-2666 v3, 32 GB RAM](bench-results/2026-10-03-community-2x-mi50/README.md):
  the gfx906 build (#638) with #639 and #640, Coder IQ1_M, 131,072-token context, layer split across both cards;
  three runs each at 4,096, 32,768, and 128,000 prompt tokens, plus six recall checks.
- [2026-10-04: 2x Intel Arc Pro B60 24 GB, Ryzen 5 5600, 64 GB RAM](bench-results/2026-10-04-community-2x-arc-pro-b60/README.md):
  the SYCL port at `6f32ec0` with two fixes, Coder IQ1_M and Flash-Next IQ2_XS, 8,192-token context, layer split across both cards;
  short prompts and 2K-token prompts, plus one run on a single B60. Intel's SYCL engine, no 4,096/32,768/128,000-token sweep.
- [2026-10-07: 2x NVIDIA Quadro RTX 4000 8 GB, Xeon E5-2620 v3, 96 GB RAM](bench-results/2026-10-07-community-2x-rtx-4000/README.md):
  Strata 0.1.38, Swift-Qwen3.8-Flash-Next IQ2_XS, 131,072-token context, layer split across dual GPUs with RAM-tiered expert cache;
  measured deep-context prompt ingestion (73k–74k tokens at 100–250 tok/s, 18–23 tok/s decode) and production pipeline comparison against a 12B model.
- [2026-10-08: Tesla V100-SXM2-32GB (sm_70), Threadripper 2990WX without AVX-512, 96 GB RAM](bench-results/2026-10-08-community-v100-sm70-table/README.md):
  Strata `fb58e0d` (v0.1.41) source build for sm_70, Unsloth UD-IQ4_XS with a native-experts pack,
  262,144-token context, `--kv int8`, `--prefill auto`; **confirms the opt-in Volta decode kernels**
  (`STRATA_SM70_TABLE=1`) that [NVIDIA_V100.md](NVIDIA_V100.md) asks a V100 owner to check: decode
  **+9.8% and +15.0%** in two order-swapped pairs (28.16/28.64 → 30.92/32.94 tok/s), prompt throughput
  unchanged, and the generated tokens **bit-identical** in all four runs. Also notes that
  `terminal/tools/ab_engine.py`'s three short chats are below this machine's noise floor (the long-prompt arm
  points the same way, +5%).
- [2026-10-08: one AMD Radeon AI PRO R9700 32 GB, two EPYC 9334 CPUs, 503 GiB RAM](bench-results/2026-10-08-community-r9700-linux/README.md):
  Linux/ROCm 7.2.3, frozen experimental 0.1.40.3 source, original Flash-Next IQ3_S fresh 1K/4K/32K/128K
  at three repeats each; separate IQ3_S five-pair and IQ2_XS two-pair short-increment comparisons for #1107.
  Includes per-request data and regressions; no all-workload recommendation or newer-main measurement.
- [2026-10-09: Radeon 8060S / Ryzen AI Max+ 395 Strix Halo laptop (HP ZBook Ultra G1a, 70 W), 128 GB unified memory](bench-results/2026-10-09-community-strix-halo-laptop-70w/README.md):
  Strata v0.1.41 source build, ROCm 7.14.1, Unsloth UD-IQ4_XS, `docs/STRIX_HALO.md` §5 fast config with `--spec 5 --mtp-window 8192`;
  4–6 fresh-process runs at 8,192 / 32,768 / 131,072 prompt tokens: prompt 969 / 1,067 / 1,031 tok/s, decode 59.2 / 57.8 / 42.0 tok/s
  (medians). Prompt is power-limited (70 W package limit); needle 15/15, agentic 5/5.
- [2026-10-09: RTX 3060 12 GB, Core i7-12700, 64 GB RAM](bench-results/2026-10-09-community-rtx-3060-0141/README.md):
  Strata v0.1.41 official Windows release, original Flash-Next Q2_0, IQ2_XS, IQ3_XXS and IQ3_S; prompt sweep from 128 to 128K tokens (260K for three of the four), plus recall, HumanEval 0-39, cache, MTP and concurrency checks.
- [2026-10-10: AMD Radeon RX 9070 16 GB (gfx1201), Ryzen 7 5800X3D, 64 GB RAM](bench-results/2026-10-10-community-rx-9070/README.md):
  Strata 0.1.41 prebuilt Windows HIP engine, Flash-Next IQ3_XXS, 131,072-token context; three runs each at 4,195,
  33,467 and about 130,000 prompt tokens with a 256-token cap, plus six recall checks. Decode 58.7/57.9/57.9 tok/s,
  prompt 586/804/833 tok/s at those three lengths, needles 6/6 at 33.5k and 130k; one engine session, no clock capture.
- [2026-10-10: AMD Radeon RX 9060 XT 16 GB (gfx1200), Ryzen 7 9800X3D, 64 GB RAM](bench-results/2026-10-10-community-rx-9060-xt/README.md):
  Strata 0.1.40.3 prebuilt Windows HIP engine, Flash-Next IQ2_XS and IQ3_XXS: a prefill-size sweep (8,192 best), a matched 32K coding comparison (9/9 tasks each, IQ2_XS about 17% faster decode), one 113K recall request. Sanitized data, fixtures and scripts included.
- [2026-10-10: 2x Tesla P40 24 GB, Xeon E5-2699 v3, 125 GB RAM](bench-results/2026-10-10-community-2x-p40-iq3_s/README.md):
  Strata 0.1.41 CUDA 12 source build (sm_61), Flash-Next IQ3_S, 131,072-token context, layer split; decode 35.0 tok/s, prompt 350/558 tok/s at 3.9K/21.9K, needles 6/6, conversation checkpoints.
- [2026-10-12: Tesla P40 24 GB (sm_61), 20 vCPUs of a Xeon E5-2695 v4 without AVX-512, 98 GB RAM](bench-results/2026-10-12-p40-sm61-kernels/README.md):
  Strata `a0116b2` (0.1.43.1) CUDA 12.4 source build, Flash-Next IQ3_S, 262,144-token context, the profile of a prompt and of a decode window on Pascal and four bitwise changes for sm_61:
  a 565-token prompt 205 -> 255 tok/s, decode 34-35 -> 37-38 tok/s, and with the opt-in `STRATA_DENSE_F32=1` a 7K prompt 360-432 -> 464-474 tok/s. Short and 7K prompts only; cuBLAS 12.4 only.
- [2026-10-09: RTX 5060 Ti 16 GB + Xeon E5-2680 v4 (Windows 10)](bench-results/2026-10-09-community-rtx-5060-ti-e5-2680-v4/README.md):
  Strata 0.1.41, Coder IQ1_M and abliterated Q2_0 at 262K; prompt and decode at 4K / 32K / 128K.
- [2026-10-09: RTX 5060 Ti 16 GB under WSL2, Ryzen 7 3700X, 128 GB RAM](bench-results/2026-10-09-community-rtx-5060ti-wsl2-iq3_s-0141/README.md):
  Strata 0.1.41 source build, IQ3_S with experimental speed projection; single runs only (decode 48.2/47.7 tok/s, prompt 343/598 tok/s at 3.8K/19.2K), no needle test, no TTFT.
- [2026-10-09: Radeon Pro VII 16 GB (gfx906), Xeon E5-2666 v3, 125.7 GiB RAM](bench-results/2026-10-09-community-radeon-pro-vii-16gb/README.md):
  Source builds of 0.1.40.4 and 0.1.41 on the distribution's ROCm 6.2 (host patches in BUILD.json), IQ2_XS at 131K with KV streaming; decode 24.2/24.0/23.7 tok/s, prompt 350/339/284 tok/s at 4K/32K/128K, two sweeps with telemetry. Build logs trimmed (TRIMMED.md).
- [2026-10-08: RTX 4070 12 GB, Core i5-12600KF, 32 GB DDR4](bench-results/2026-10-08-community-rtx4070-iq2-xs/README.md):
  IQ2_XS with adaptive cache E4/S24: 48.23 accepted-decode tok/s (median of 5) on a modified, locally built engine (not an official release; source commit and hashes in provenance.json, steps in REPRODUCE.md).
- [2026-10-12: Radeon 780M (gfx1103), Ryzen 7 8745HS, 60 GB RAM, GTT 50 GiB](bench-results/2026-10-12-community-gfx1103/README.md):
  the gfx1103 port (native dot4, the gfx11 WMMA kernels, the exact speed switches and a calibrated hipBLASLt table), hand-built on ROCm 10.1, Q2_0 + MTP at 32K: prompts 90 tok/s plain, 186 with the table, 277 with the WMMA opt-ins (4K), decode 13.1 -> 14.3 tok/s; zero GPU resets.
- [2026-12-04: RTX 3090 24 GB, Ryzen 7 7700X, 93.4 GiB RAM](bench-results/2026-12-04-community-rtx-3090-qwen4-35b-a3b/README.md):
  Strata 0.1.73 source build, Unsloth UD-Q4_K_M Qwen4-35B-A3B (two-shard split, MTP drafter, 262,144-token context);
  decode 143.65 tok/s, first token 0.23 s, prefill 4,078.55/4,414.50 tok/s at 4K/16K, agent-session cache hit 70.67%.
  Speed only — no correctness checks were run.
- [2026-12-05: 3x RTX 2080 Ti 11 GB (PCIe 3.0 x16/x16/x8, 160 W), Core i9-7900X, 92 GB RAM](bench-results/2026-12-05-community-3x-rtx-2080-ti-layer-split/README.md):
  Qwen4-35B-A3B UD-Q4_K_XL (q4-lite engine 0.1.74) and Flash-Next IQ2_XS: `--layer-split auto` (`15,29`) against the hand-timed `16,31`,
  5 interleaved fresh-start pairs at 12K / 30K / 100K prompt tokens: prompt 2115 / 2318 / 2425 -> 2458 / 2647 / 2637 tok/s (+16% / +14% / +9%), decode not slower.
  Also 2-card and Flash-Next tuner runs (single runs). One rig; answer quality not judged. Related: #8256.
- [2026-12-06: AMD Radeon AI PRO R9700 32 GB (gfx1201), Ryzen 9 5950X, 60.7 GiB RAM](bench-results/2026-12-06-community-r9700-qwen4-35b-a3b-ista-gsq-rco/README.md):
  engine 0.1.75.2 (main + #7896 for the IQ2 down experts), HIP source build on ROCm 10.1.0, ISTA-DASLab GSQ-RCO Qwen4-35B-A3B
  IQ2_S and IQ3_XXS, 32,768-token context, other programs holding about 11 GB of the card; all 10,240 experts in VRAM:
  short-chat decode 86.8 / 83.4 tok/s, 16K prompt 3,245 / 3,202 tok/s, engine VRAM 12.9 / 14.8 GiB; with `--expert-cache 1024`
  (1.29 GiB of experts, 4.7 / 4.8 GiB in all) 67.4 / 63.6 tok/s. Also the draft protocol runner (outside its Flash-Next
  profile, so not standard results): sanity 8-11 of 12, every failure a correct value inside a JSON fence. With MTP from
  the files' own draft layer (`qwen4_mtp_rt.py --experts native`, `--spec 3`): IQ2_S 128.9 short-chat / 134.2 agent decode
  tok/s (85.9 / 85.7 without), IQ3_XXS 120.5 / 124.6, at +0.7 GB of VRAM; same text at temperature 0 with MTP on and off.

## Run the standard benchmark

```sh
strata bench run --profile NAME --track default --track-notes "release 0.2.1, setup defaults"
strata bench run --url http://127.0.0.1:8080          # a server that is already running
```

With `--profile` the command starts that profile's engine, waits for the model, runs the protocol and stops the engine. With `--url`
it uses the server that is running. Start from a freshly loaded engine and close other programs that use the GPU: the
protocol counts a second run against the same engine as reuse of the cache and marks it `nonconforming`. The command prints a
summary when it ends and writes a folder `<date>-standard-<gpu>-<run id>` with `README.md`, `results.json`, `outputs.jsonl`,
the settings, the chat template and, when it started the engine, the engine log. `strata bench report FOLDER` shows it again.

A run is `complete`, `partial` (something was skipped or cancelled) or `nonconforming` (for example a remote server, a missing
commit or model hash, or reused prompt text). A complete run can still fail sanity checks; low scores and slow hardware are valid
results. The runner does not know the quantization repository's revision, the original weights' revision or what else ran on the
machine: pass `--model-revision`, `--source-revision` and `--background`, or the result says `null` with a reason. To share
a result, follow [Submit and review](BENCHMARK_PROTOCOL.md#submit-and-review) in the protocol, not the pull request steps below.

## Run the benchmark

The simplest report is one command after setup. Windows: double-click `tools/BENCH.bat`. Linux: `tools/bench.sh`. Or
`python terminal/tools/strata_bench.py` from the Strata folder. Setup also offers it at the end of an interactive install
(default no). The Terminal's `strata bench run` runs the standard benchmark (next section); its `--suite serving-smoke` and
other serving suites ([TERMINAL.md](TERMINAL.md)) write JSON evidence for your own comparisons, not a report in this format.

It starts the model with the settings you already have (the newest `strata-*.json`; `--config FILE` picks another one),
or uses a Strata server that is already running on that port (`--url http://127.0.0.1:8080` for another address). It then
sends a fixed suite through the HTTP API, three runs each, and reports medians with ranges. The default takes about
3 to 10 minutes once the model has loaded:

| Test | What it sends | What it reports |
| --- | --- | --- |
| chat | three short questions, up to 100 new tokens | decode tok/s, time to first token |
| 4K and 16K prompt | a fresh word-list prompt of about 4,096 and 16,384 tokens (skipped when your context is smaller) | prompt tok/s, time to first token |
| agent session | a system prompt and four tools, then five turns that each add about 1,500 words of a project file and continue from the model's own earlier answers | tokens the conversation cache reused, tokens read again, time to first token per turn |
| `--clients N` | N requests at the same moment (the server needs `--batch` to run them together) | total tok/s, p50 and p95 first-token time and latency |
| `--long` | the prompt test at about 32,768 tokens | prompt tok/s, time to first token |

Speeds are the engine's own timings (`prompt_per_second`, `predicted_per_second` in the answer); first-token time and
latency are measured by the client. Thinking is off for the suite so the answers are short and the runs comparable
(`--think` leaves it on). Every prompt carries a unique tag, so the fresh-prompt tests never get help from the cache.
Close other programs first: a browser or a game changes the numbers.

The result goes to `docs/bench-results/<date>-community-<gpu>-<model>/` (or `--out DIR`):

- `README.md` in the format below, with the GPU, VRAM, CPU, RAM, OS, driver, Strata and engine versions, model and
  quantization, context and your settings filled in from the machine and the server
- `results.json` with every request (tokens, timings, errors) and the machine facts
- `engine-log-excerpt.txt` with the engine's start-up lines (when the benchmark started the server)

Home folders, user and host names, local network addresses and API keys are replaced by placeholders before anything is
written. Read the report once before you share it: the benchmark cannot know what else you consider private.

To share it, open a pull request that adds the folder (see [Submit a report](#submit-a-report)), or paste
`README.md` into a GitHub issue. Add what the tool does not know: background load, power limits, storage.

To compare with an earlier run on the same machine (before and after an update or a setting change):

```bash
python terminal/tools/strata_bench.py --compare docs/bench-results/2026-10-01-community-rtx-3060-qwen3-8-flash-next
python terminal/tools/strata_bench.py --compare OLD_FOLDER --compare-only NEW_FOLDER   # two saved runs, nothing is started
```

The tool is a speed check, not a quality test. For recall and other checks, see [Optional correctness
checks](#optional-correctness-checks); for A/B tests of two builds use `terminal/tools/ab_engine.py`.

## What to record

Include enough information for someone else to repeat your run:

- **Hardware:** GPU model, VRAM, selected GPUs for a multi-GPU run, CPU, installed
  RAM, and storage type. Include PCIe link speed and width, GPU power limits, and
  other workloads when known or relevant.
- **Software:** OS, Strata commit and engine version, driver and CUDA version
  (or ROCm for HIP), and release binary or source build. Include changed build options.
- **Model:** exact repository and revision when available, quantization, GGUF
  filenames, and vision encoder if enabled. Identify custom packs, expert
  profiles, or draft vocabularies, with hashes or reproducible preparation steps.
- **Settings:** launch command and relevant run configuration, context limit, KV
  type and streaming window, expert cache, low-RAM mode, prefill size, CPU workers,
  MTP, reasoning effort, sampling, and vision. State whether calibration or
  experimental speed projection was enabled; attach the resulting settings.
- **Workload:** benchmark command or script, shareable prompts or instructions to
  build them, actual prompt and generated token counts, output cap, repetitions,
  and cache state for each run.

Use GB or GiB consistently and name the unit. Mark unavailable values explicitly
instead of guessing. Remove credentials and private content from configurations,
prompts, and logs before publishing them.

## How to measure

Start with a configuration that already works on your machine. You do not need to
download every model or test the largest context. A useful initial speed report
tests one short prompt and one longer prompt that fits, with a fixed output cap
(for example, 256 tokens). Record the actual output length if the model ends early.

For each configuration, try at least three measured runs and publish all of them
with a median and range. If you only have one run, say so. Explain any warm-up and
whether model loading is included in the timing.

Strata reuses conversation prefixes and adapts its expert cache. Separate prompts
that are fully processed from follow-ups that reuse tokens, and report the number
of reused and freshly read tokens from the engine log. Describe how you reset or
retained state between runs. A warmed expert cache and a reused prompt prefix are
different conditions; record both when possible.

Keep these measurements separate:

- **Prompt throughput:** freshly processed prompt tokens per second, from the
  engine's timing output. Keep the corresponding token count and duration.
- **Decode throughput:** generated tokens per second, from the engine's timing
  output. Count reasoning tokens too, or explain any different convention.
- **Time to first token:** seconds from sending the request to its first generated
  token. For a streaming API measurement, ignore keep-alives and empty deltas and
  state whether the first token is reasoning or answer text.
- **Total latency:** elapsed seconds for the whole request. State whether measured
  at the engine or client, and whether loading, vision encoding, or queueing is included.
- **Memory:** observed RAM and VRAM usage, including whether the value is a startup
  snapshot or a peak during inference. Report paging or out-of-memory failures.

Attach the engine timing lines and your measurement script if you used one. Avoid
calculating decode throughput by dividing generated tokens by total request time,
which also includes prompt processing. Cancelled or failed requests belong in the
report as failures, outside the successful throughput summary.

When comparing versions or settings, run both on the same machine and workload
and list every changed setting. Preserve the per-run results: output text and
draft acceptance can change speed even when the input is identical.

## When an optimization shows no gain

Before repeating an experiment, search [past reports](bench-results/) for the
flag or kernel name. Compare the model, quantization, GPU and workload with
yours. If a report covers the same case, link it and say what changed.

Use the exact flag or kernel name in the heading so others can find the result.
Keep the comparison with its per-run data. Say whether the change slowed the
run, showed no measurable gain, or left the question open. A failed correctness
check or a run that never used the new path leaves the speed question open.

For example, the [IQ4_XS report on an RTX 5060 Ti](bench-results/2026-10-01-iq4xs-64gb/README.md#what-each-number-came-from)
found no measurable benefit from routing prefetch (`STRATA_LOOKAHEAD`) with a
40 GiB resident budget and little data left to read. A pack that needs many
more reads per step would be a reason to test again. Link the new result back
to the first so readers can see where the conclusion holds.

## Optional correctness checks

Speed measurements alone do not establish answer quality. Include a small check
relevant to your workload, such as a completed coding task with test results, a
tool call followed by its result, or an image question with an expected answer.

For long-context recall, the repository includes
[`terminal/tools/needle_bench.py`](../terminal/tools/needle_bench.py). With a running local server,
from the repository root:

```bash
python terminal/tools/needle_bench.py --help
python terminal/tools/needle_bench.py --url http://127.0.0.1:8080 --lengths 32k,128k --depths 10,50,90 --out needles.json
```

Choose lengths your configured context can hold. The script supports `--api-key`
for an authenticated server; keep that key out of published commands. Save the
reported actual prompt lengths, misses, errors, and skipped cases as well as
successes. A needle test measures recall on those inputs, not overall model quality.

## Make a comparison searchable

Add an optional `evidence.json` file beside the report in
`docs/bench-results/<date>-<slug>/`. The results index reads the first
Markdown heading and the evidence file. Include the flag or kernel name
and the conditions under which another run would be useful.

Use `format` value `strata-perf-evidence` and `schema_version` 1. Record both
commit IDs and binary hashes, the model, the machine, settings and raw
measurements. Check that both code paths ran and that the numerical
comparison passed before drawing a speed conclusion. If a path never ran,
record `path_not_reached`. If correctness failed, use `correctness_failed`.
Reserve `no_measurable_gain` for a completed comparison.

Validate a file with `python3 tools/bench_results_index.py --validate-evidence PATH`.
The index checks file existence and hash formatting. Verify the contents of
the files against their hashes separately.

## Submit a report

1. Fork Strata and create a branch for your report.
2. Add a folder such as `docs/bench-results/YYYY-MM-DD-community-rtx-5090/`. Use the
   measurement date and a short hardware label; add a suffix if the name exists.
3. Put a `README.md` based on the template below in that folder, together with
   per-run JSON or CSV and small scripts or prompts needed to repeat it. Use your
   own data format and document its fields and units. Keep large model files and
   generated packs out of the PR.
4. Open a pull request against `Niko1221/Strata:main`. Summarize the hardware,
   model, configurations tested, and limitations. Keep a results-only submission
   separate from engine changes so reviewers can assess the measurements directly.

Maintainers can review the report and decide where to include it. Adding a report
does not require changing the README's headline performance claims. For a failed
run or a suspected bug, a GitHub issue with the configuration and relevant logs
may be more useful than a benchmark PR.

## Report template

Copy this into your report's `README.md`, replace the placeholders, and remove
sections that do not apply. Use `not measured` for missing measurements; the table
contains no example performance numbers.

````markdown
# Community benchmark on GPU name

Measured on DATE by HANDLE. State what was tested and the main limitation.

## Hardware and software

- GPU and VRAM; CPU; installed RAM; storage; PCIe link if known:
- OS; driver; CUDA or ROCm:
- Strata commit; engine version; release binary or source build:
- Background workloads and any power limits:

## Model and configuration

- Model repository and revision; quantization; GGUF filenames:
- Vision encoder; custom packs or profiles:
- Context; KV type and streaming; cache; prefill; low-RAM mode:
- MTP; reasoning; sampling; calibration; experimental speed projection:

```text
Exact launch command and relevant configuration, with credentials removed.
```

## Method

Link prompts and scripts. Describe output cap, repetitions, warm-up, loading,
prompt reuse, expert-cache state, timing boundaries, and memory measurement.

## Results

| Configuration | Actual prompt tokens | Reused tokens | Generated tokens | Runs | Prompt tok/s median and range | Decode tok/s median and range | TTFT seconds median and range |
| --- | ---: | ---: | ---: | ---: | --- | --- | --- |
| Fill in measured values | | | | | | | |

Link per-run data and logs. Include total latency and memory observations when
measured, with units and timing boundaries. List failures and skipped cases.

### Comparison of FLAG_OR_KERNEL (if applicable)

Link the baseline and candidate commits, even if the change never merged.
For one build, link its commit and give both flag values. Link any earlier
run. What changed for prefill and decode? What would justify a new test?

## Correctness and limitations

Describe checks, expected answers, observed results, and untested behavior.
````
