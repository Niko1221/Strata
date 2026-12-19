# Community benchmark: Qwen4-35B-A3B Q6_K, 384K configured, on one RX 6900 XT 16 GB (gfx1030), custom build

**Evidence status: a custom source build, not stock `main` and not a release.** The final runs (`final_*`, the daily
config among them) come from Strata `4e4ec7e28` with seven local engine patches (`cc0fa3709`); the earlier stages in the
tables used earlier builds of the same branch. Stock `main` was not run on this model yet; its column in
[the comparison table](#custom-build-against-stock-main) reads `not measured` until it is. This pull request adds
results only: the patches are published in the recipe repository linked below and are proposed upstream separately.
`dense_i8` in patch `0002` is [Vop3p](https://github.com/Vop3p)'s Strata integration of the int8 GEMM from
[unixyo/rdna2-diffusion-sage-hip](https://github.com/unixyo/rdna2-diffusion-sage-hip), with a few additions made in the
recipe; Vop3p proposed the integration upstream in [#7519](https://github.com/Niko1221/Strata/pull/7519)
([details](https://github.com/unixyo/strata-rdna2-gfx1030-recipe/blob/main/patches/qwen4/README.md#credit)).

**384K configured, not measured at 384K:** the server runs with `--max-context 393216`, but the speed runs read prompts of
at most 16,058 tokens (about 16K; the agent session reaches 14,948) and the quality gates read one 129,000-token prompt
(128K). No request in this report came near 384K.

Measured by [unixyo](https://github.com/unixyo) on one desktop. The final runs used `cc0fa3709` (committed
2026-12-06 02:09 KST); the earlier stages in [Stage by stage](#stage-by-stage-on-the-custom-branch) used earlier builds of
the same branch. Speed runs are greedy, one run per arm.

## Summary

- Daily config (`final_all_clean`): chat decode **103.8 tok/s** (91.7-177.4), agent decode **107.9 tok/s**
  (79.0-116.6), prompt **2,105.5 / 2,457.0 tok/s** at 4K / 16K, agent first token 1.67 s, 93.32% of expert lookups
  found in VRAM. About half of the `Q6_K` experts fit in VRAM; the rest run on the CPU from pinned RAM.
- The amdgpu/KFD driver paused the GPU during measured requests in most runs, the daily run included (4,488 ms in
  total). Affected cells are marked ⚠ and are not corrected.
- The three adaptive-tier switches of patch `0007` did not show a consistent decode gain (one run per arm, on two builds).
- Not measured: stock `main` on this model, the end-to-end quality of the two W8A8 paths in the daily config
  (`STRATA_DENSE_I8`, `STRATA_GR_RDNA_Q8_MODE=3`), speed on prompts longer than 16K, anything past 128K for quality, and
  sampled-decode speed.

## Hardware and software

| Item | Recorded value |
| --- | --- |
| GPU | AMD Radeon RX 6900 XT 16 GB (Navi 21, `gfx1030`, RDNA2, Wave32, no matrix cores), PCIe 4.0 x16 from the CPU |
| CPU | AMD Ryzen 7 7800X3D (8 cores / 16 threads) |
| RAM | 64 GB DDR5 (2 x 32 GB) at 5200 MT/s |
| Storage | PCIe 4.0 NVMe SSD for the model files; the PLE table is read from it directly (`--ple-io direct`) |
| OS | Ubuntu 26.10, Linux `7.3.0-11-generic` |
| ROCm | AMD TheRock ROCm 10.0.0 for `gfx103X` (HIP `7.15.26333`), unpacked in a user directory; the system ROCm was not replaced |
| Strata | custom source build, HIP for `gfx1030` (see [Provenance](#provenance-custom-build-against-stock-main)) |
| Power limit, background load | not recorded; runs were serial and the card was back at 16.4 MiB used after each server stop |

## Provenance: custom build against stock main

| | Custom build (measured) | Stock `main` (not measured yet) |
| --- | --- | --- |
| Commit | `cc0fa3709`, head of [`unixyo/Strata` `research/qwen4-rdna2-20261204`](https://github.com/unixyo/Strata/tree/research/qwen4-rdna2-20261204) | `209be8e61` (2026-12-05, CMake project version 0.1.75.2) |
| Base | `4e4ec7e28` (Strata 0.2.25 development, engine 0.1.73): [#7774](https://github.com/Niko1221/Strata/pull/7774) at `ac85058ca` with the heads of [#7786](https://github.com/Niko1221/Strata/pull/7786) `0eed9de89`, [#7782](https://github.com/Niko1221/Strata/pull/7782) `411887d78`, [#7784](https://github.com/Niko1221/Strata/pull/7784) `d42ff55e7` and [#7797](https://github.com/Niko1221/Strata/pull/7797) `e57ee194e` merged in that order | - |
| Engine patches | `0001..0007` of [strata-rdna2-gfx1030-recipe](https://github.com/unixyo/strata-rdna2-gfx1030-recipe/tree/main/patches/qwen4) (table below) | none |
| `STRATA_*` keys of the daily config that are read (engine or launcher) | all 36 of the `env` block | 20 of the 36; the 16 that only the patches add are listed in the table below |

How the base relates to `209be8e61`, checked with `git merge-base --is-ancestor` and the commit messages: the #7774 head
`ac85058ca` and the #7784 head `d42ff55e7` are in `main`'s history; the #7786 head is not, but a commit with its subject is
(`1810de1e4`). Neither the #7782 head (Qwen4 `thinking_enabled` scope in serve) nor the #7797 head (DFlash2 for `q4_lite`)
is in `main`'s history, and no commit there carries their subjects or PR numbers. Whether stock `main` runs the DFlash2
drafter on this model with the same arguments was not checked.

| Patch | What it changes | Switches it adds that the daily config sets | Exactness |
| --- | --- | --- | --- |
| `0001` | `gfx1030` decode kernels: `rdna_gr` lite path, batched 256-expert router, interleaved `Q6_K` decode GEMV, LM head | `STRATA_MMVQ_RDNA2_IL=1`, `STRATA_RDNA2_HEAD=1` | bitwise against the paths they replace (`mmvq_il_parity`, `route_window_parity`) |
| `0002` | zero-repack Wave32 `Q6_K` expert kernels; the dense prompt GEMMs as W8A8 (`dense_i8`, Vop3p's Strata integration, [#7519](https://github.com/Niko1221/Strata/pull/7519)) | `STRATA_Q6K_RDNA2=2`; `STRATA_DENSE_I8=1` with `_ROT`, `_ROT64`, `_QV2`, `_F32O`, `_UPMIX`, `_XREUSE` | `Q6K_RDNA2=2` bitwise against mode 0; `DENSE_I8` matches its own int8 reference only, **end-to-end quality not measured** in this report |
| `0003` | `rdna_gr` on the GGUF's raw `Q8_0` hyper-connection projections | `STRATA_GR_RDNA_Q8_MODE=3` (W8A8; mode 0 is W8A32) | **end-to-end quality not measured** |
| `0004` | fixes from an external review of `0001..0003` | - | - |
| `0005` | `kv_stream` fast path while every K/V block sits in its slot; overflow guard | - (on by default with the patch) | bitwise (`kv_stream_parity`, `kv_window_parity`) |
| `0006` | QSA indexer keys in FP16; no RoPE table when nothing reads it | `STRATA_IDX_FP16=1`, `STRATA_ROPE_TABLE_LAZY=1` | `IDX_FP16`: KL 0.0274 at 128K (Accuracy gates) |
| `0007` | serve adaptive tier: prompt-routing seed, one ranking over all layers, a larger round after a saturated one | `STRATA_ADAPT_SEED=1`, `STRATA_ADAPT_ACROSS=1`, `STRATA_ADAPT_SATBOOST=1` | changes which experts sit in VRAM; residency check found 0 mismatches |

On stock `main` the 16 switches in the third column are not read. The other 20 (`STRATA_ADAPT_FETCH=2`,
`STRATA_ADAPT_NOWAIT=1`, `STRATA_ROUTE_WIN=1`, `STRATA_ROW_PF`, `STRATA_SIDE_MIXER`, the PLE and DFlash2 settings and the
rest) exist there.

## Model and configuration

- **Model:** a `Q6_K` GGUF of a Qwen4-35B-A3B derivative: the base model's architecture (40 MoE layers x 256 experts,
  top-8) and tensor types, not the official Qwen weights. Its repository and file hash are left out of this report. One
  expert is 2.46 MiB in `Q6_K`, 24.6 GiB for all 10,240. The `Q8_0` hyper-connection projections are used as stored
  (`STRATA_HC_Q8=1`); there is no lower-bit re-quantized pack.
- **Files:** a trunk GGUF (`--native`, `--native-dense-gguf`), a pack of the trunk (`--pack`), the PLE table from the full
  GGUF (`--ple-gguf`), an expert profile (`--expert-profile`) and a DFlash2 `selq4` drafter (`Q4_0`, 242 MiB of VRAM). All
  were prepared locally and are not part of this pull request.
- **Placement:** `--expert-cache auto --vram-reserve-mib 512` gives 4,884 expert slots (11.74 GiB, 47.7% of the experts)
  and leaves 670 MiB free after the drafter and graphs. The rest of the experts sit in a pinned RAM arena. The adaptive
  tier (`--adapt-every 2 --adapt-decay 0.97 --adapt-swaps 48`, `STRATA_ADAPT_FETCH=2`) swaps routed experts into the slots.
- **Context and KV:** `--max-context 393216 --kv int8 --kv-resident 20480` (configured; see the note at the top for the
  prompt lengths measured). The engine logs `KV streaming: 20480 of 393216
  cells per QSA layer in VRAM, the K/V in 3.87 GiB of pinned RAM` and warns `--max-context 393216 is past the model's
  trained context of 262144 and no rope scaling is active`. YaRN x1.5 measured worse at 128K, so the config uses none.
- **Drafting:** DFlash2 `selq4`, `--spec 6 --draft-conf 0.25 --lookup-chain 2 --draft-tap block-input`.
- **Sampling:** the speed runs are greedy (temperature 0). The 128K quality panel uses the daily sampler
  (temperature 0.75, `top_p` 0.95, `min_p` 0.05, `top_k` 0).
- **Configuration file:** [engine.qwen4-384k-q6k.example.json](engine.qwen4-384k-q6k.example.json), the daily config with
  local paths replaced by `<...>` placeholders.

## Method

- `strata_bench` against the running server, temperature 0, one run per arm, runs serial.
- Chat: three short questions, 100 new tokens each; median and range of the three.
- 4K / 16K: one fresh prompt each (4,020 / 16,058 tokens), 24 new tokens.
- Agent: one 6-turn tool session (prompts 546 to 14,948 tokens); first-token time is the median of turns 1-5, decode the
  median of five turns.
- "Skip-prefill" runs leave out the 4K and 16K prompts and turn decode timing on; compare them only with each other.
- Expert hits: routed expert lookups found in VRAM, summed over the measured requests of a run (engine log).
- Model loading is not timed. The per-request JSON and engine logs of five of the nine runs are in [data/](data/)
  ([Raw data](#raw-data)).

## Results

⚠ marks a cell in which at least one of the requests it summarizes carried a KFD pause
([KFD GPU pauses](#kfd-gpu-pauses)). A pause is an upper bound on the slowdown and cannot be subtracted.

### Custom build against stock main

The stock column is for a run of `209be8e61` on the same machine, model files and suite. The first four rows give each
side's configuration; every argument or switch that differs from the daily config is part of the difference in the Change
column, not only the patches.

| | Custom build, daily config (`final_all_clean`) | Stock `main` `209be8e61` | Change |
| --- | --- | --- | --- |
| Drafter | DFlash2 `selq4`, `--spec 6 --draft-conf 0.25 --lookup-chain 2` | not run yet | - |
| Context and RoPE | `--max-context 393216` (configured; prompts measured up to 16K), no RoPE scaling | not run yet | - |
| KV and experts | `--kv int8 --kv-resident 20480`, `--expert-cache auto --vram-reserve-mib 512`, pinned RAM arena | not run yet | - |
| `STRATA_*` switches | the 36 of [the config](engine.qwen4-384k-q6k.example.json) | not run yet | - |
| Chat decode tok/s, median (range) | ⚠ 103.8 (91.7-177.4) | not measured | - |
| 4K prompt tok/s (TTFT) | 2,105.5 (1.93 s) | not measured | - |
| 16K prompt tok/s (TTFT) | 2,457.0 (6.56 s) | not measured | - |
| Agent decode tok/s, median (range) | ⚠ 107.9 (79.0-116.6) | not measured | - |
| Agent TTFT, median (range) | ⚠ 1.67 s (1.07-4.04) | not measured | - |
| Expert hits | 93.32% | not measured | - |
| KFD pauses in measured requests | 4,488 ms (chat q2, agent t3) | not measured | - |

### Stage by stage on the custom branch

| Stage | What changed | Chat decode tok/s | 4K prompt tok/s (TTFT) | 16K prompt tok/s (TTFT) | Agent decode tok/s | Agent TTFT | Expert hits |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `v3_res896` (start) | earlier build of the branch; `--mmap-experts`, `--vram-reserve-mib 896` (4,728 slots, 1,064 MiB free), `STRATA_Q6K_RDNA2=1`; overlap switches set but kept off by the engine | 73.4 (70.3-104.4) | 1,642.2 (2.47 s) | ⚠ 1,514.9 (10.62 s) | ⚠ 76.9 (31.0-81.3) | ⚠ 2.76 s | 90.00% |
| `q6k2_r512` (Phase 1) | experts in a pinned RAM arena, reserve 512 (4,884 slots, 670 MiB free); `STRATA_ADAPT_FETCH=2`, `STRATA_Q6K_RDNA2=2`, `STRATA_ROW_PF=8192`, `STRATA_SIDE_MIXER=2` + `STRATA_L3_PF=1`, `STRATA_PLE_COMPACT=1`, `STRATA_PLE_COPY_STREAM=1`, `GPU_PINNED_MIN_XFER_SIZE=1000000` | 100.6 (72.8-186.4) | 2,108.2 (1.93 s) | 2,460.4 (6.55 s) | ⚠ 96.2 (74.8-103.0) | ⚠ 1.66 s | 93.35% |
| `2_0a` (skip-prefill) | Phase 1 + `STRATA_DECODE_TIMING=1` | 108.3 (87.1-167.4) | - | - | ⚠ 108.2 (105.2-121.1) | ⚠ 1.63 s | 92.53% |
| `2_0d` (skip-prefill) | `2_0a` with `STRATA_L3_PF=0` | 118.6 (94.9-146.7) | - | - | 114.8 (106.7-133.4) | 1.63 s | 92.40% |
| `final_b0` | `cc0fa3709`, daily config with the `0007` switches off | ⚠ 104.3 (91.2-156.2) | ⚠ 1,912.4 (2.12 s) | ⚠ 2,225.7 (7.24 s) | ⚠ 105.5 (96.5-114.5) | ⚠ 1.65 s | 93.26% |
| `final_all_clean` (daily config) | `cc0fa3709`, all on | ⚠ 103.8 (91.7-177.4) | 2,105.5 (1.93 s) | 2,457.0 (6.56 s) | ⚠ 107.9 (79.0-116.6) | ⚠ 1.67 s (1.07-4.04) | 93.32% |

The start config already set the kernel switches of `0001..0006`. This table therefore measures expert placement, the
adaptive-tier and prefetch settings, `STRATA_Q6K_RDNA2` mode 2 and `0007`, not the patches against stock Strata.
`STRATA_L3_PF` is unset in `final_*`; the engine turns it on by itself only with 13 GiB of VRAM or less.

- Start to daily config: 4K prompt +28.2% (1,642.2 to 2,105.5, both requests pause-free), chat decode +41.4%, agent decode
  +40.3%, agent first token -39.5% (2.76 to 1.67 s). The 16K cell reads +62.2%, but the start run's 16K request carried a
  5,767 ms pause, so that figure overstates the gain by an unknown amount.
- The prompt gain is all Phase 1: every pause-free run since reads 2,094.7-2,108.2 tok/s at 4K and 2,457.0-2,463.4 tok/s
  at 16K.
- `STRATA_L3_PF=0` (`2_0a` to `2_0d`, one switch apart, one run each): agent decode +6.1%, chat +9.5%.

### Patch `0007` switches off and on

| Run | Build | `STRATA_ADAPT_SEED/ACROSS/SATBOOST` | Chat decode tok/s | 4K prompt tok/s | 16K prompt tok/s (TTFT) | Agent decode tok/s | Agent TTFT | Expert hits |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `2_3a_b0` | `0007` before the review fixes | off | 101.6 (97.6-200.4) | 2,094.7 | 2,463.4 (6.55 s) | ⚠ 111.1 (101.8-116.1) | ⚠ 1.73 s | 92.62% |
| `2_3c_all` | `0007` before the review fixes | on | 117.7 (109.0-144.0) | ⚠ 2,008.3 | ⚠ 1,089.9 (14.76 s) | ⚠ 111.3 (104.6-115.8) | ⚠ 1.64 s | 93.14% |
| `final_b0` | `cc0fa3709` | off | ⚠ 104.3 (91.2-156.2) | ⚠ 1,912.4 | ⚠ 2,225.7 (7.24 s) | ⚠ 105.5 (96.5-114.5) | ⚠ 1.65 s | 93.26% |
| `final_all_clean` | `cc0fa3709` | on | ⚠ 103.8 (91.7-177.4) | 2,105.5 | 2,457.0 (6.56 s) | ⚠ 107.9 (79.0-116.6) | ⚠ 1.67 s | 93.32% |

On `cc0fa3709`: chat -0.5%, agent decode +2.3%, agent first token 1.65 to 1.67 s, expert hits +0.06 points. On the earlier
build: agent +0.2%, chat +15.8% (three questions with wide ranges), hits +0.52 points. With one run per arm on two
builds, these runs do not show a consistent decode gain. The daily run logs `STRATA_ADAPT_SEED: 266 prompt tokens seeded
the adaptive tier (32 missing experts); the round before the first window swapped 35`: 35 swaps were queued before the
first window, and with the daily config's `STRATA_ADAPT_NOWAIT=1` the first window does not wait for them (the `[Engine]`
pull request words this line as queued swaps).

### Raw data

[data/](data/) holds the raw files of the five runs whose source files were kept: `v3_res896`, `q6k2_r512`, `final_b0`,
`final_all_clean` (the daily config) and `final_all_checkres`. For `2_0a`, `2_0d`, `2_3a_b0` and `2_3c_all` only the
summaries in the tables above are published. Each run folder has:

| File | What it holds |
| --- | --- |
| `results.json` | The output of `tools/strata_bench.py --runs 1`, one record per measured request: `ttft_s` and `total_s` (s), `prompt_tokens`, `reused_tokens`, `read_tokens`, `generated_tokens`, `prompt_tps` and `decode_tps` (tok/s, as the engine reports them), `prompt_ms` and `decode_ms` (ms), `drafts_offered`, `drafts_accepted`, `ok` and `err`, with the medians and ranges the tables quote (agent: `turn_decode_tps`, `turn_ttft_s`). |
| `engine.log` | The engine's own log of the whole server session: the start command, the start lines of the switches, and per request the prompt and decode line, the expert-cache hit line and any KFD pause line. Warm-up requests come first (three short turns, then the bench's own warm-up and calibration prompts); the measured requests are the last 11 (9 in the skip-prefill `final_all_checkres`). The launcher's and the bench's console logs are not included; their numbers are in the JSON files. |
| `verify_gate.json` | The record of the local wrapper (not part of this repository) that started the server, ran the bench and stopped it: the server command, VRAM before and after, the warm-up turns, the server's disk reads, request totals counted from the server log with the warm-up included (so its hit rate differs from the tables), failures and the shutdown state. |
| `config.json` | The launcher configuration the server ran with. |

The expert hits in the tables are the hits over lookups of the `decode expert cache hit rate` lines of the measured requests
in `engine.log`; the KFD pauses are their `paused the GPU ... during this request` lines. Local paths are replaced by the
`<...>` placeholders of [the example config](engine.qwen4-384k-q6k.example.json), the model file names by `<model>`, and the
storage device list in `results.json` by `<4 NVMe devices>`; nothing else was changed.

## Accuracy gates

The 128K panel reads one 129,000-token prompt (C++ code, Korean technical text, English prose) and scores 512 follow
positions (200 / 152 / 160) with the daily sampler. KL is the mean per-position KL against the reference run; PPL is over
the same follow tokens, so a ratio below 1 alone is not a quality gain.

| Gate | Reference | Result |
| --- | --- | --- |
| `STRATA_Q6K_RDNA2=2` expert kernels | mode 0 | `native_expert_parity`: gate/up and down bitwise equal (`max_abs 0.000e+00`) |
| `STRATA_IDX_FP16=1` + `STRATA_ROPE_TABLE_LAZY=1`, 128K | FP32 indexer, same config (PPL 6.4648) | mean KL 0.0274, top-1 agreement 93.55%, PPL 6.4648 to 6.4630 (x0.9997); sparse-cell overlap 99.974% |
| `--kv int8 --kv-resident 20480`, 128K | `--kv fp16` (PPL 6.5372) | mean KL 0.0238, top-1 agreement 94.14%, PPL x0.989 (`k8v4`: KL 0.0416; `q4`: KL 0.0459) |
| `0007` switches on + `STRATA_ADAPT_CHECKRES=1` (skip-prefill run) | the engine's slot table | `res check: 256 windows, 0 with mismatches (0 entries), 0 layer-windows with CPU experts and no activation published` |
| `STRATA_MMVQ_RDNA2_IL=1`, `STRATA_ROUTE_WIN=1` | single-column / per-token paths | `mmvq_il_parity: OK (every case, T 1-8, rows 1/2/4 and the table, bitwise)`; `route_window_parity OK` |

Not bit-exact in the daily config:

- `--kv int8`: KL 0.0238 at 128K.
- `STRATA_IDX_FP16=1`: KL 0.0274 at 128K.
- `STRATA_DENSE_I8=1` with its options: the dense prompt GEMMs as W8A8. It matches its own int8 reference; its end-to-end
  KL and PPL were **not measured**.
- `STRATA_GR_RDNA_Q8_MODE=3`: W8A8 on the `Q8_0` hyper-connection projections (the patched default is mode 0, W8A32).
  End-to-end quality **not measured**.
- `STRATA_ADAPT_FETCH=2`, `STRATA_ADAPT_NOWAIT=1` and the `0007` switches decide which experts sit in VRAM in a given window,
  and so which experts run on the GPU or the CPU.

## KFD GPU pauses

The engine reports when the amdgpu/KFD driver stopped the GPU, for example `the graphics driver paused the GPU for 4096 ms
during this request while Linux moved memory the GPU uses; the request was slower by up to that much`. The figure is an
upper bound on what the request lost, so the tables mark the affected cells instead of correcting them.

| Run | Measured requests with a pause (ms) | Total |
| --- | --- | ---: |
| `v3_res896` | 16K 5,767; agent t1 2,334, t3 888, t4 196 | 9,185 ms |
| `q6k2_r512` | agent t2 113 | 113 ms |
| `2_0a` | agent t3 1,850 | 1,850 ms |
| `2_0d` | none (one in warm-up, 7,400) | 0 |
| `2_3a_b0` | agent t5 191 | 191 ms |
| `2_3c_all` | 4K 173; 16K 16,398; agent t0 620, t1 946, t3 4,027 | 22,164 ms |
| `final_b0` | chat q3 194; 4K 366; 16K 1,360; agent t1 576 | 2,496 ms |
| `final_all_clean` | chat q2 150; agent t3 4,338 | 4,488 ms |
| `final_all_checkres` | agent t2 5,280, t3 298, t4 2,336, t5 2,528 | 10,442 ms |

- Pauses appear under every configuration, the start config included, and vary from run to run: the 16K prompt cost
  14.76 s with a 16,398 ms pause in `2_3c_all` and 6.56 s with none in `final_all_clean`, both with the `0007` switches on
  (two builds of the branch). They do not follow one switch.
- `vm.compaction_proactiveness` is 20 (the kernel default) on this machine, so the kernel compacts memory in the background.
  Whether `sudo sysctl -w vm.compaction_proactiveness=0` removes the pauses was **not tested**; linking them to proactive
  compaction is an inference from the engine's message, not a trace.

## Limits

- One machine, one model, one run per arm (chat: three questions; agent: five turns of one session). Differences of a few
  percent are within what a single run can show.
- No stock-`main` run of this model: the gain of `0001..0007` over stock Strata is not isolated.
- KFD pauses touch most runs; only cells without ⚠ are pause-free.
- Quality was measured at 128K only. The two W8A8 paths have no end-to-end numbers, nothing past 128K was scored, and
  positions past 262,144 are beyond the trained context.
- 384K is the configured context only: speed was measured on prompts of at most 16,058 tokens and quality at 128K.
- Speed was measured greedy; speed with the daily sampler was not.
- The weights are a derivative of Qwen4-35B-A3B, not the official release. The locally prepared packs, profile and drafter
  are not included; per-request JSON and engine logs are attached for five of the nine runs ([Raw data](#raw-data)).
