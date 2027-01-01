# Intel Arc A750E 16 GB: Qwen3.8-Flash-Next UD-Q4_K_XL and GSQ-RCO Coder IQ1_M, Strata 0.2.41 (SYCL)

Draft protocol `strata-qwen38-thinking-v1-draft.1`, `strata bench run --suite standard-v1`, one run per model.
**Exploratory community data, not an approved standard result.** Both runs finished with status `complete`:
all 21 required requests plus the warm-up, no failures, 12 of 12 sanity checks.

It replaces the numbers from #9184 (engine 0.1.59), which also labelled the UD-Q4_K_XL model as Coder by mistake.

## Results

Median (min-max) of three repetitions. Speeds are the engine's own timings; TTFT is measured by the client.

| Model | Prompt | Prompt tok/s | Decode tok/s | TTFT s |
| --- | --- | --- | --- | --- |
| UD-Q4_K_XL | short (77 tokens) | n/a | 13.9 (13.6-14.5) | 4.40 (4.32-4.43) |
| UD-Q4_K_XL | 4K | 280 (253-280) | 12.8 (12.5-13.8) | 14.8 (14.7-16.3) |
| UD-Q4_K_XL | 16K | 419 (418-419) | 12.3 (11.9-14.0) | 39.3 (39.2-39.3) |
| Coder IQ1_M | short (77 tokens) | n/a | 17.4 (16.4-19.3) | 2.53 (2.47-2.57) |
| Coder IQ1_M | 4K | 480 (394-482) | 15.2 (13.7-15.4) | 8.63 (8.59-10.5) |
| Coder IQ1_M | 16K | 653 (653-654) | 16.6 (14.6-17.0) | 25.2 (25.2-25.2) |

All 4K and 16K requests reached the 512-token output cap, so their decode speed is measured up to the cap.
The first request after a start (the excluded warm-up) took 16-18 s to its first token.

### Compared with engine 0.1.59 on the same card (#9184)

Medians. The engine **and** the settings differ (0.1.59 ran with `--prefill 4096`, prompt borrowing on and no
compiler switch), so this does not isolate the engine.

| Model | Prompt | TTFT s, old -> new | Decode tok/s, old -> new |
| --- | --- | --- | --- |
| UD-Q4_K_XL | short | 9.2 -> 4.4 | 17.0 -> 13.9 |
| UD-Q4_K_XL | 4K | 27.9 -> 14.8 | 14.5 -> 12.8 |
| UD-Q4_K_XL | 16K | 88.5 -> 39.3 | 13.9 -> 12.3 |
| Coder IQ1_M | short | 4.6 -> 2.5 | 11.5 -> 17.4 |
| Coder IQ1_M | 4K | 10.9 -> 8.6 | 8.6 -> 15.2 |
| Coder IQ1_M | 16K | 40.2 -> 25.2 | 8.1 -> 16.6 |

UD-Q4_K_XL still decodes slower than with 0.1.59. I have not isolated why.

## Settings that matter on this card

- `--no-prefill-borrow`: still needed on 0.2.41. Without it, UD-Q4_K_XL stops with `UR_RESULT_ERROR_OUT_OF_HOST_MEMORY` on the first requests (#9178).
- `IGC_DisableRecompilation=1` with `SYCL_CACHE_PERSISTENT=0`: the test switch manuelhofer found in #9177 for slow kernels with
  Intel's graphics compiler (IGC) 2.43.9 and 2.44.5. This container has 2.43.9. It is a compiler debug switch, so take it as a workaround, not
  as a recommended setting. Environment variables are not in the config files.
- `--prefill 8192 --kv int8 --max-context 131072 --kv-resident 32768 --expert-cache auto`, MTP with `--spec 4 --spec-min-p 0.5`.

I compared the switch with the older workaround before the runs: other prompts, 200 output tokens, temperature 0. Decode tok/s; two values are two server starts:

| Model | Setting | code | Chinese | story | 2.2K document |
| --- | --- | --- | --- | --- | --- |
| Coder IQ1_M | neither | 10.7 | 5.9 | 8.1 | 10.3 |
| Coder IQ1_M | `STRATA_MMVQ_WIDE_32=0` | 11.4 / 11.3 | 5.8 / 5.6 | 8.3 / 9.4 | 12.6 / 11.0 |
| Coder IQ1_M | `IGC_DisableRecompilation=1` | 19.5 / 19.6 | 13.9 / 13.7 | 15.2 / 15.1 | 17.7 / 17.5 |
| Coder IQ1_M | both | 16.6 | 14.5 | 15.4 | 17.2 |
| UD-Q4_K_XL | `STRATA_MMVQ_WIDE_32=0` | 15.3 / 13.5 | 9.1 / 8.9 | 12.8 / 12.5 | 13.2 / 12.8 |
| UD-Q4_K_XL | `IGC_DisableRecompilation=1` | 12.5 / 13.4 | 9.2 / 9.3 | 13.2 / 12.9 | 13.2 / 13.2 |

So the switch also helps IQ1_M, where `STRATA_MMVQ_WIDE_32=0` does little. I did not identify which kernel that is.
UD-Q4_K_XL with neither setting was not run on 0.2.41; on 0.2.40 it decoded at 1.3-1.5 tok/s (details in #9177).

## Setup

- GPU: Intel Arc A750E 16 GB GDDR6 (`8086:56be`), i915, PCIe 4.0 x8 link. The runner reports it only as "Intel Arc GPU".
- CPU and RAM: Xeon 6781P, 220 GB. OS: Ubuntu 24.04.5, kernel 7.0.0-44.
- Compute runtime 26.44.40734.8, IGC 2.43.9 and Level Zero loader 1.34.0, inside a container.
- Strata: tag v0.2.41 (`b931c30634583e5db46bb8ef95433b13d588c249`), unmodified; engine 0.1.93 built from source (Release, SYCL, JIT, no AOT).
- Background: CPU embedding and rerank servers and inference on separate NVIDIA GPUs were running and not measured.

| Model | First shard SHA-256 | Name in the GGUF metadata |
| --- | --- | --- |
| UD-Q4_K_XL (Unsloth, 4 shards) | `4448186216b3af4cc558bbce2c3213f01608f8f8b2e5267a9767971dd3ec8082` | Qwen3.8 Flash Next |
| Coder IQ1_M (ISTA-DASLab, 2 shards) | `bfa3644db4adfff072fc946c20994f2909d2cf89879d83f80a4c811d4016c211` | Qwen3.8-Flash-Next GSQ-RCO Coder |

The Coder model is not the model the draft profile declares. The pack folder of the UD-Q4_K_XL run is called
`coder-q4kxl` in its config; that is only a local folder name.

## Files

- `*-outputs.jsonl`: every request with its messages, output, usage, engine timings and client events.
- `*-config.json`: the effective engine options.
- `engine-excerpt.txt`: startup and per-request lines of the engine logs.

`results.json` is left out to keep this under the 600-line limit; its summaries can be recomputed from
`outputs.jsonl`. I can add it if wanted.
