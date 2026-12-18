# Community benchmark on AMD Radeon RX 9070 XT (16 GiB, Linux HIP)

Measured on 2026-12-05 by IAModder99. Covers all four Linux HIP engine families currently published for RX 9070 XT (`gfx1201`), using both `strata bench run --suite standard-v1` (thinking on, `xhigh`) and `tools/strata_bench.py --long` (thinking off, up to 32K prompt + agent session).

## Hardware and software

- GPU: AMD Radeon RX 9070 XT (16 GiB dedicated VRAM, `gfx1201`)
- CPU: AMD Ryzen 7 7800X3D (8 cores, 16 threads)
- RAM: 96 GB installed (91.1 GiB usable)
- Storage: Samsung SSD 9100 PRO 2TB (NVMe)
- OS and runtime: Ubuntu 26.04.1 LTS (Linux 7.0.0-44-generic), ROCm 7.2.4
- Strata control: `0.1.75.2` (release build, commit `e1fa6a33bd11fb906cc256f83fb0851dfa2f3f57`)
- Release engines tested:
  - `strata-q4-lite` `0.1.75.1` (and `0.1.74.1` for comparison)
  - `strata-engine` `0.1.73` (and `0.1.69` for comparison)
  - `strata-inkling` `0.1.73` (and `0.1.70` for comparison)
  - `strata-hy4` `0.1.67`
- Background workloads: none (dedicated benchmark run; GPU power limit not recorded by runner)

## Method

Each model was loaded freshly on loopback (`http://127.0.0.1:8080`, 131,072-token context, 1 parallel slot) and measured with:

1. `strata bench run --url http://127.0.0.1:8080 --suite standard-v1 --track custom` (1 warm-up excluded, 3 repetitions each of short / 4K / 16K prompts with a 512-token cap including reasoning, plus 12 sanity checks).
2. `tools/strata_bench.py --url http://127.0.0.1:8080 --long` (warm-up excluded, 9 short-chat runs, 3 fresh runs each at 4K / 16K / 32K, and 3 multi-turn agent sessions measuring conversation-cache reuse).

Model loading is not included in request timings. All per-request JSON, `outputs.jsonl`, and generated `README.md` files are included in `standard-v1/` and `strata-bench-long/`.

Note on Qwen4 GGUF configuration: run with `--kv int8 --kv-resident 32768 --spec 4 --spec-min-p 0.5`, converted MTP IQ4_NL sidecar (#7786), and the public RDNA4 flags from #8139 excluding `STRATA_HIP_FAST_DEC` and `STRATA_PF_FUSED` (see notes below).

## Results: `standard-v1` (thinking on, `xhigh`)

| Model | Engine | Status | Sanity | Short decode (tok/s) | 4K decode / prompt (tok/s) | 16K decode / prompt (tok/s) | Raw |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| Qwen4-35B-A3B UD-IQ3_XXS (GGUF) | `0.1.75.1` | `complete` | 9/12 | 122.3 | 101.9 / 3,574.3 | 101.2 / 3,932.3 | [dir](standard-v1/qwen4-35b-a3b-ud-iq3-xxs-0.1.75.1/) |
| Qwen4-35B-A3B UD-Q4_K_XL (GGUF) | `0.1.75.1` | `complete` | 11/12 | 113.3 | 94.7 / 5,247.9 | 88.0 / 5,838.2 | [dir](standard-v1/qwen4-35b-a3b-ud-q4-k-xl-0.1.75.1/) |
| Qwen4-35B-A3B-Ultra.strata | `0.1.75.1` (`strata-q4-lite`) | `nonconforming` | 10/12 | 47.1 | 38.8 / 396.7 | 42.1 / 430.1 | [dir](standard-v1/qwen4-35b-a3b-ultra-strata-0.1.75.1/) |
| Qwen3.8-Flash-Next IQ3_XXS | `0.1.73` | `complete` | 12/12 | 82.4 | 67.9 / 1,818.4 | 69.5 / 3,101.7 | [dir](standard-v1/qwen3.8-flash-next-iq3-xxs-0.1.73/) |
| Qwen3.8-Flash-Next UD-IQ4_XS | `0.1.73` | `complete` | 12/12 | 63.7 | 56.4 / 1,599.0 | 57.7 / 2,939.3 | [dir](standard-v1/qwen3.8-flash-next-ud-iq4-xs-0.1.73/) |
| Inkling 2 Mini SQ-15 | `0.1.73` | `nonconforming`* | 12/12 | 65.4 | 63.3 / 407.6 | 56.9 / 403.3 | [dir](standard-v1/inkling-2-mini-sq-15-0.1.73/) |
| Inkling 2 Mini SQv2-20 | `0.1.73` | `nonconforming`* | 12/12 | 30.3 | 29.8 / 643.2 | 28.9 / 748.2 | [dir](standard-v1/inkling-2-mini-sqv2-20-0.1.73/) |
| Tencent Hy4-Flash SQ-64 (+Engram Q8) | `0.1.67` | `nonconforming`* | 12/12 | 27.6 | 25.9 / 139.1 | 24.8 / 177.8 | [dir](standard-v1/hy4-flash-sq-64-0.1.67/) |

\* `nonconforming` on Inkling and Hy4 is due to non-Qwen tokenizers drifting outside the +/-2% target prompt length of the `standard-v1` corpus; all three passed 12/12 sanity checks (`instruction 4/4`, `retrieval 4/4`, `tool_call 4/4`). On Qwen4, tool calls passed 4/4 on every variant; the 1-3 sanity misses were empty JSON content after `xhigh` reasoning.

## Results: `tools/strata_bench.py --long` (thinking off, up to 32K + agent session)

| Model | Engine | Short chat (TTFT) | 4K prompt (tok/s) | 16K prompt (tok/s) | 32K prompt (tok/s) | Agent decode median (range) | Raw |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| Qwen4-35B-A3B UD-IQ3_XXS | `0.1.75.1` | 117.3 tok/s (0.28 s) | 3,943.9 | 4,533.1 | 4,549.9 | 154.9 (99.5-159.8) | [dir](strata-bench-long/qwen4-35b-a3b-ud-iq3-xxs-0.1.75.1/) |
| Qwen4-35B-A3B UD-Q4_K_XL | `0.1.75.1` | 105.3 tok/s (0.32 s) | 5,402.5 | 5,833.5 | 5,690.3 | 147.1 (90.1-154.3) | [dir](strata-bench-long/qwen4-35b-a3b-ud-q4-k-xl-0.1.75.1/) |
| Qwen4-35B-A3B-Ultra.strata | `0.1.75.1` | 53.1 tok/s (0.21 s) | 954.5 | 1,007.0 | 973.7 | 63.3 (37.7-69.4) | [dir](strata-bench-long/qwen4-35b-a3b-ultra-strata-0.1.75.1/) |
| Qwen3.8-Flash-Next IQ3_XXS | `0.1.73` | 78.8 tok/s (0.43 s) | 1,839.6 | 3,096.6 | 3,092.4 | 90.9 (74.0-129.1) | [dir](strata-bench-long/qwen3.8-flash-next-iq3-xxs-0.1.73/) |
| Qwen3.8-Flash-Next UD-IQ4_XS | `0.1.73` | 61.7 tok/s (0.53 s) | 1,598.1 | 2,915.3 | 2,920.1 | 71.7 (42.5-105.6) | [dir](strata-bench-long/qwen3.8-flash-next-ud-iq4-xs-0.1.73/) |
| Inkling 2 Mini SQ-15 | `0.1.73` | 66.1 tok/s (0.34 s) | 545.3 | 556.1 | 541.0 | 64.1 (59.3-82.2) | [dir](strata-bench-long/inkling-2-mini-sq-15-0.1.73/) |
| Inkling 2 Mini SQv2-20 | `0.1.73` | 32.5 tok/s (0.43 s) | 1,058.3 | 1,083.0 | 1,045.9 | 30.0 (26.9-39.7) | [dir](strata-bench-long/inkling-2-mini-sqv2-20-0.1.73/) |
| Tencent Hy4-Flash SQ-64 | `0.1.67` | 27.5 tok/s (0.62 s) | 252.6 | 245.6 | 240.8 | 31.7 (22.4-49.3) | [dir](strata-bench-long/hy4-flash-sq-64-0.1.67/) |

## Engine version comparisons (same machine and settings)

| Model | Old -> New | `standard-v1` short dec | `standard-v1` 4K dec / pp | `standard-v1` 16K dec / pp | `--long` chat / agent | Notes |
| --- | --- | --- | --- | --- | --- | --- |
| Qwen4 UD-IQ3_XXS | `0.1.74.1 -> 0.1.75.1` | 122.4 -> 122.3 | 101.9/3595.8 -> 101.9/3574.3 | 101.3/3927.2 -> 101.2/3932.3 | 112.7/154.2 -> 117.3/154.9 | +4.1% short chat (`--long`), 9s load |
| Qwen4 UD-Q4_K_XL | `0.1.74.1 -> 0.1.75.1` | 109.0 -> 113.3 | 95.5/5308.3 -> 94.7/5247.9 | 89.5/5831.1 -> 88.0/5838.2 | 102.2/140.6 -> 105.3/147.1 | +3.9% short dec, +4.6% agent, sanity 10/12 -> 11/12 |
| Qwen3.8 IQ3_XXS | `0.1.69 -> 0.1.73` | 84.2 -> 82.4 | 79.3/1837.0 -> 67.9/1818.4 | 69.2/3085.5 -> 69.5/3101.7 | 77.5/93.0 -> 78.8/90.9 | Faster load (48s -> 43s); 4K decode regressed in `standard-v1` |
| Inkling 2 Mini SQ-15 | `0.1.70 -> 0.1.73` | 67.5 -> 65.4 | 56.2/369.4 -> 63.3/407.6 | 52.9/395.3 -> 56.9/403.3 | 69.2/59.0 -> 66.1/64.1 | +12.6% 4K dec, +10.3% 4K pp, +8.6% agent |

## Optional coding correctness checks (external suite)

Summary from a separate 79-task local coding and agent evaluation (covering SWE, terminal, polyglot, tool calling, and long-context retrieval) run on the 4 models that have been evaluated so far:

| Model | Engine tested | Overall score | Tasks passed | Notes |
| --- | --- | ---: | ---: | --- |
| Qwen4-35B-A3B UD-IQ3_XXS | `0.1.74.1` | 94.2 / 100 | 76 / 79 (96.2%) | 100% on SWE, Terminal, Polyglot, BFCL, RULER |
| Qwen4-35B-A3B UD-Q4_K_XL | `0.1.74.1` | 91.1 / 100 | 73 / 79 (92.4%) | |
| Qwen3.8-Flash-Next IQ3_XXS | `0.1.69` | 94.5 / 100 | 75 / 79 (94.9%) | 100% on SWE |
| Inkling 2 Mini SQ-15 | `0.1.70` | 95.2 / 100 | 75 / 79 (94.9%) | 100% on SWE |
| Other 4 variants above | - | not run yet | not run yet | Will be added in a follow-up update |

## Observations and limitations (`gfx1201`)

- **RDNA4 flags on Qwen4 `q4_lite` (#8139):** `STRATA_HIP_FAST_DEC=1` and `STRATA_PF_FUSED=1` trigger `mtp prefill: illegal memory access` on RX 9070 XT (`gfx1201`) and must stay off for Qwen4. The remaining flags from #8139 (`STRATA_HIP_WMMA`, `STRATA_SELECT_WMMA`, `STRATA_GDN_CHUNK`, `STRATA_QSA_ROWS`, `STRATA_VERIFY_QDEDUP`, `STRATA_ADAPT_OVERLAP`, `STRATA_GR_FUSED`) ran cleanly across all Qwen4 runs.
- **`strata-q4-lite` (`.strata`) vs `strata` (GGUF) on `0.1.75.1`:** on the same RX 9070 XT, `Qwen4-35B-A3B-Ultra.strata` measured 2.0-2.6x lower decode and 5.8-13.6x lower prefill than the GGUF variants (`UD-IQ3_XXS` / `UD-Q4_K_XL`), though it had the lowest short-chat TTFT (0.21 s).
- **Engine version reporting:** `strata-q4-lite` and `strata-hy4` currently report `strata-q4-lite-serve-0` and `hy4-serve-0` in `results.json` `engine_version`.
