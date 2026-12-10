# DGX Spark: four-slot Qwen4 decode

Measured on 2026-12-08 by InB4DevOps. Running the attention indexer and GDN gate work on side streams (`STRATA_BATCH_SIDE_MIXER=1`) raised aggregate decode throughput by **1.71%** (median of three paired comparisons). Each comparison matched all 711 generated token IDs. This was a fixed-schedule native-engine replay, not an HTTP benchmark.

| Comparison | Surrounding stock runs, tok/s | Side mixer, tok/s | Gain |
|---|---:|---:|---:|
| 1 | 122.83 | 124.93 | +1.71% |
| 2 | 124.00 | 125.76 | +1.42% |
| 3 | 123.71 | 125.91 | +1.78% |

Each stock rate uses the mean elapsed time of the two surrounding stock runs. The measurement starts when all four slots have emitted at least one token and ends at the last generated token. Ten tokens had already been emitted when the clock started, so 701 of 711 generated tokens are included in each rate. Slot 0 stopped after 135 tokens; each other slot hit the 192-token cap. Loading and prompt processing before the measurement window are excluded.

## Setup

- **Hardware:** NVIDIA DGX Spark, GB10 (48 SMs), 20-core Arm CPU, 128 GB unified memory, NVMe SSD. No other GPU job was present at the start of either set of runs. Power limit and peak memory were not measured.
- **Software:** Ubuntu 24.04.5 LTS, Linux `7.0.0-1025-nvidia` aarch64, NVIDIA driver `580.178.04`, CUDA 13.0. A source build of Strata engine `0.1.77`, commit [`3f72fa282`](https://github.com/Niko1221/Strata/commit/3f72fa282604d2405e00a73c928c5076bc0c0df0), CUDA `q4_lite`, compiled for `sm_121` and portable Arm.
- **Model:** Qwen4-35B-A3B Unsloth `UD-Q4_K_XL`, files `Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf` and `Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf`. Setup provided `trunk40.gguf`, the native pack and `expert-profile-40x256.bin`; model source revision was not recorded. All 10,240 experts were loaded from the profile into the GPU cache.
- **Settings:** 262,144-token context, int8 KV resident, 4,096-token prompt chunks, four slots, 512 MiB reserve, PLE in RAM. The native Q8_0 MTP layer was loaded with `--spec 3 --spec-min-p 0.5`; per-slot MTP was off. The vision flag was present, but every request was text only and thinking was off. Greedy generation; conversation cache and spill disabled for the replay.

## Replay and raw data

Use the local run config from Setup and the matching CUDA source build. The script constructs four prompts of 4,898 / 4,402 / 4,258 / 4,347 tokens (slots 0–3) from fixed character slices of `docs/DETAILS.md` and starts a fresh engine for each run. Its `STRATA_BATCH_DECODE_SHARE=0.000001` setting allows one decode window between prompt chunks, so the comparisons share a fixed schedule. This is a measurement setting.

```sh
bench=docs/bench-results/2026-12-08-community-dgx-spark-qwen4-batch
python "$bench/replay.py" --engine /path/to/strata --config /path/to/run.json --arm stock > stock.json
python "$bench/replay.py" --engine /path/to/strata --config /path/to/run.json --arm side-mixer > side-mixer.json
```

Alternate candidate runs with stock and use the same local setup for both. [Raw results](results.json) include every measured arm, generated token IDs by slot, the starting token counts, elapsed seconds, and the engine's `BDONE` records. The engine's slot times are included for reference; they include work before the aggregate decode timer starts. [Engine excerpts](engine-log-excerpt.txt) record the relevant startup settings.

The explicit self-commit setting is included as a control because this configuration already used self-commit by default. Deferred GDN raised throughput to 126.16 tok/s in one run but changed generated tokens; it is excluded from the side-mixer comparison.

This report covers one set of prompts and one fully resident model on one machine. It does not establish a single-request gain, an HTTP latency gain, parity under wall-clock scheduling, or behavior with partially resident experts.
