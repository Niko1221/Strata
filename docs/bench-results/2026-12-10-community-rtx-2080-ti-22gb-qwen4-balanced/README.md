# Community benchmark on NVIDIA GeForce RTX 2080 Ti 22 GB (modded, sm_75)

Measured on 2026-12-10 by [@olayying](https://github.com/olayying).

**Evidence status: custom source build, greedy decoding, 1 run per arm, not the `strata bench run` standard suite.** This report compares stock `strata-q4-lite` against opt-in Turing Engine B (`STRATA_BW_Q4=1`), chunk/reserve tuning, conservative lookup drafting (`--lookup 6 --lookup-max-t 6 --lookup-cons 4`), and prompt-end checkpoint prefix restoration on a modified 22 GB RTX 2080 Ti (`sm_75`). This pull request adds results only; the two small engine patches used in the build are proposed upstream separately in [#9152](https://github.com/Niko1221/Strata/pull/9152) and [#9153](https://github.com/Niko1221/Strata/pull/9153).

Main limitations:
- Single run per arm (`Runs = 1`, no multi-run medians/ranges).
- The GPU has a manually modified fan cooler and hits 85–88 °C software thermal throttling under sustained load (Arm 0 started cooler at 47 °C; Arms 1–3 started at 64–65 °C after cooldown; all four ended at 85 °C).
- `STRATA_Q4_NO_CHUNK=1` was required on `sm_75` due to the known Turing GDN chunking issue ([#8125](https://github.com/Niko1221/Strata/issues/8125), [#8467](https://github.com/Niko1221/Strata/pull/8467)).
- TTFT was not separately measured (`wall` is total HTTP client latency; prompt and decode tok/s come from engine `timings`). Standard `strata bench run`, `needle_bench.py`, and sampled decoding were not run.

## Hardware and software

| Item | Recorded value |
| --- | --- |
| GPU and VRAM | NVIDIA GeForce RTX 2080 Ti 22 GB modified (`22,528 MiB` / `21.5 GiB` reported, Turing `sm_75`, 68 SMs, 616 GB/s) |
| PCIe link | PCIe 3.0 x16 |
| Power limit & cooling | 250 W default / 280 W max; custom modded fan, hits 85–88 °C thermal throttle under sustained load |
| CPU | AMD EPYC 7F72 24-Core Processor (1 socket, 24 cores / 48 threads) |
| RAM | 125 GiB DDR4 |
| Storage | ZFS pool (local model files) |
| OS & kernel | Ubuntu 24.04.2 LTS, Linux `7.0.0-38-generic` |
| Driver & CUDA | NVIDIA driver `595.99.02`, CUDA toolkit `13.0.48`, `gcc-13` / `g++-13` |
| Strata & engine | Custom source build from `v0.2.29` (`3f72fa282604`), `strata-q4-lite` `0.1.77`, compiled with `-DQ4LITE_CUDA_ARCH=75 -DQ4LITE_BW_Q4=ON` + [#9152](https://github.com/Niko1221/Strata/pull/9152) (22 GB 2080 Ti SKU match) + [#9153](https://github.com/Niko1221/Strata/pull/9153) (prompt-end checkpoint pool) |
| Background workloads | None on GPU during the 4-arm benchmark (VRAM cleared to <1,000 MiB between arms) |

## Model and configuration

- **Model repository:** `strata-engine/Qwen4-35B-A3B-Strata` (`Balanced` tier, `strata_v1.2`, 40 layers, 10,240 experts)
- **Model files & SHA-256:**
  - `Qwen4-35B-A3B-Balanced.strata` (22 GiB): `8f2ee55fe78b42653909e2d21caa8a120e7e9cf055b4af30506b2beca1340be7`
  - `Qwen4-35B-A3B-PLE-Q8_0.gguf` (21 GiB): `d40e5a44c5859d1a9c215c219feb1108d212898f8f3b74565703e3147d7bbf56`
  - `Qwen4-35B-A3B-MTP-ptq-e45bb9529f2e.strata` (358 MiB, 2026-12-07 MTP): `33251c4b0d37c7f1daae070c85d27636310a097a7353f5595f6e9114a4632248`
- **Vision encoder:** off
- **Context & KV:** `--max-ctx 131072 --kv int8` (elastic KV pools, 0.14–1.46 GiB mapped virtually as context grows), `--embed-host on`
- **PLE I/O:** `--ple-io mmap` in the controlled 4-arm A/B below (`--ple-io ram` under systemd `LimitMEMLOCK=infinity` is noted separately as an observational run)
- **Drafting:** MTP `--spec 2` in all arms; Arm 3 adds conservative consensus lookup `--lookup 6 --lookup-max-t 6 --lookup-cons 4`
- **Sampling & reasoning:** `temperature=0.0` (greedy), `reasoning_effort="low"` (except warmup `off`)
- **Environment:** `STRATA_SM75_PERF=1`, `STRATA_Q4_NO_CHUNK=1`; `STRATA_BW_Q4=1` in Arms 1–3

Sanitized launch command (Arm 3 configuration, credentials and local paths removed):

```text
STRATA_SM75_PERF=1 STRATA_Q4_NO_CHUNK=1 STRATA_BW_Q4=1 \
strata-q4-lite --serve \
  --model /path/to/models/Qwen4-35B-A3B-Balanced.strata \
  --ple-gguf /path/to/models/Qwen4-35B-A3B-PLE-Q8_0.gguf \
  --ple-io mmap \
  --mtp /path/to/models/Qwen4-35B-A3B-MTP-ptq-e45bb9529f2e.strata \
  --spec 2 \
  --lookup 6 --lookup-max-t 6 --lookup-cons 4 \
  --chunk 1024 \
  --max-ctx 131072 \
  --kv int8 \
  --embed-host on \
  --device 0 \
  --vram-reserve 2100
```

## Method

- **Script:** [bench.py](bench.py) (sanitized version of the script used for the run; prompts are generated deterministically inside the script).
- **Process lifecycle & warmup:** Each arm starts a fresh `terminal/serve/server.py` + `strata-q4-lite` process after VRAM drops below 1,000 MiB and waits up to 35 s to cool down (`start_temp`: 47 °C for Arm 0, 64–65 °C for Arms 1–3). Model load time (15.1–17.6 s) is excluded from request timings. One short warmup request (`"Reply OK."`, `max_completion_tokens=16`, `reasoning_effort="off"`) runs first and is discarded.
- **Workloads (1 run per arm, all fresh prompts with 0 reused tokens):**
  1. `fresh_4k`: synthetic factor catalog (`105` blocks, **9,169** actual prompt tokens), cap **200** new tokens.
  2. `quant_json_dsl`: structured JSON/DSL candidate mutation prompt (**209** actual prompt tokens), cap **700** new tokens.
  3. `fresh_16k`: synthetic factor catalog (`380` blocks, **33,055** actual prompt tokens), cap **160** new tokens.
- **Prompt-end checkpoint exactness check (Arms 0 and 1):**
  - Turn 1 sends a 5,273-token prompt (`max_completion_tokens=1024`, `reasoning_effort="low"`), generating 48 tokens (`reasoning_content` 163 chars + `content='eval-000000'`).
  - Turn 2A strips `reasoning_content` from assistant history (5,302 prompt tokens), forcing resident stream divergence at token 5,273 and triggering checkpoint restore.
  - A flush prompt resets the slot, then Turn 2B runs the identical Turn 2 prompt cold from token 0 and checks byte-for-byte equality of both `content` and `reasoning_content`.
- **Timing boundaries:** `Prompt tok/s` (`timings.prompt_per_second`) and `Decode tok/s` (`timings.predicted_per_second`, including reasoning tokens) are engine timings; `Wall (s)` is end-to-end HTTP client latency; `TTFT` was not separately recorded (`not measured`).
- **Memory:** GPU VRAM (`nvidia-smi` MiB), VRAM/host expert placement, and lazy-init Engine B buffers come from the engine startup logs ([engine_logs.txt](engine_logs.txt)).

## Results

### Controlled 4-arm A/B (greedy, 1 run per arm)

| Arm / Configuration | Workload | Actual prompt tokens | Reused tokens | Generated tokens | Runs | Prompt tok/s | Decode tok/s | TTFT (s) | Wall (s) | Draft accepted / offered |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | --- |
| `stock_c256` (auto chunk 256, reserve 1150->1259 MiB, 9,550 VRAM experts) | `fresh_4k` | 9,169 | 0 | 200 | 1 | 485.8 | 104.4 | not measured | 20.85 | 129 / 134 (96.3%) |
| `stock_c256` | `quant_json_dsl` | 209 | 0 | 700 | 1 | 430.3 | 85.0 | not measured | 8.79 | 385 / 531 (72.5%) |
| `stock_c256` | `fresh_16k` | 33,055 | 0 | 160 | 1 | 478.9 | 81.5 | not measured | 71.08 | 100 / 112 (89.3%) |
| `bw_fast_c512_r1950` (`STRATA_BW_Q4=1`, chunk 512, reserve 1950, 9,053 VRAM experts, LRU + 2x151 MiB DMA) | `fresh_4k` | 9,169 | 0 | 200 | 1 | 893.1 | 93.1 | not measured | 12.47 | 119 / 141 (84.4%) |
| `bw_fast_c512_r1950` | `quant_json_dsl` | 209 | 0 | 700 | 1 | 451.6 | 93.2 | not measured | 8.03 | 396 / 528 (75.0%) |
| `bw_fast_c512_r1950` | `fresh_16k` | 33,055 | 0 | 160 | 1 | 873.2 | 70.9 | not measured | 40.20 | 93 / 116 (80.2%) |
| `bw_fast_c1024_r2100` (`STRATA_BW_Q4=1`, chunk 1024, reserve 2100, 8,776 VRAM experts, LRU + 1x230 MiB DMA) | `fresh_4k` | 9,169 | 0 | 200 | 1 | 1,148.0 | 100.2 | not measured | 10.04 | 127 / 137 (92.7%) |
| `bw_fast_c1024_r2100` | `quant_json_dsl` | 209 | 0 | 700 | 1 | 411.5 | 90.1 | not measured | 8.34 | 396 / 528 (75.0%) |
| `bw_fast_c1024_r2100` | `fresh_16k` | 33,055 | 0 | 160 | 1 | 1,058.8 | 67.6 | not measured | 33.68 | 94 / 114 (82.5%) |
| `bw_fast_c1024_r2100_lk6c4` (`STRATA_BW_Q4=1`, chunk 1024, reserve 2100, `--lookup 6 --lookup-max-t 6 --lookup-cons 4`, 8,772 VRAM experts, LRU + 1x176 MiB DMA) | `fresh_4k` | 9,169 | 0 | 200 | 1 | 1,146.7 | 90.9 | not measured | 10.25 | 121 / 171 (70.8%) |
| `bw_fast_c1024_r2100_lk6c4` | `quant_json_dsl` | 209 | 0 | 700 | 1 | 408.8 | 96.6 | not measured | 7.82 | 434 / 601 (72.2%) |
| `bw_fast_c1024_r2100_lk6c4` | `fresh_16k` | 33,055 | 0 | 160 | 1 | 1,061.2 | 70.2 | not measured | 33.52 | 94 / 118 (79.7%) |

Key tradeoffs observed across the 4 arms:
- **Prefill & headroom (`#9152`):** Enabling `STRATA_BW_Q4=1` with `--vram-reserve 2100 --chunk 1024` leaves enough free VRAM for both lazy-init Engine B buffers (`in-graph GPU Temporal-STRP LRU`, 165 MiB; `async prefill host-expert DMA stager`, 176–230 MiB). Compared to `stock_c256`, 9K prefill increases **+136%** (`485.8 -> 1,148.0 tok/s`) and 33K prefill increases **+121%** (`478.9 -> 1,058.8 tok/s`), cutting 33K end-to-end wall time from **71.08 s to 33.52–33.68 s**.
- **Decode tradeoff at deep context:** Raising `--vram-reserve` from `1150` to `2100` moves 774–778 experts from VRAM to pinned host RAM (`9,550 -> 8,772–8,776` in VRAM). On `quant_json_dsl` (700 out), Engine B still improves decode (`85.0 -> 90.1–96.6 tok/s`), while on `fresh_16k` (33K context, 160 out) decode drops from `81.5` to `67.6–70.9 tok/s` (mixed with 85 °C thermal throttling).
- **Conservative lookup (`--lookup 6 --lookup-max-t 6 --lookup-cons 4`):** On repetitive structured JSON/DSL output (`quant_json_dsl`), decode rises **+7.2%** (`90.1 -> 96.6 tok/s`, wall `8.34 s -> 7.82 s`), while on `fresh_4k` prose summary it lowers draft acceptance (`92.7% -> 70.8%`) and decode (`100.2 -> 90.9 tok/s`).

### Prompt-end checkpoint prefix reuse check (`#9153`)

| Arm | Turn 1 prompt / out | Turn 2 prompt tokens | Restored cached tokens | Turn 2 restored wall (s) | Turn 2 cold wall (s) | Greedy `EXACT_MATCH` (content + reasoning) |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| `stock_c256` | 5,273 / 48 | 5,302 | 5,273 (99.5%) | 1.29 | 12.83 | `True` |
| `bw_fast_c512_r1950` | 5,273 / 48 | 5,302 | 5,273 (99.5%) | 1.20 | 7.71 | `True` |

### Memory and separate observational note (`--ple-io ram`)

- **VRAM usage:** All four benchmark arms used `21,070–21,648 MiB` at ready and `21,692–21,734 MiB` at the end of `fresh_16k`, with zero OOM or failed requests.
- **Observational systemd run (not part of the controlled 4-arm table above):** Running the Arm 3 configuration under a systemd service with `LimitMEMLOCK=infinity` and `--ple-io ram` locked the full PLE table in RAM (`PLE table: locked in RAM (20.3 GiB; RAM budget 123.6 GiB, experts pinned 3.8 GiB)`). During an ensuing multi-turn workload on the same 22 GB card, elastic KV grew smoothly up to **102,403 cells** without crashing (relevant context for [#8936](https://github.com/Niko1221/Strata/issues/8936)), and the prompt-end checkpoint pool restored **5** diverged follow-ups (`36,971`, `51,180`, `73,217`, `76,874`, `76,874` tokens; see [engine_logs.txt](engine_logs.txt)).

Raw data and logs: [results.json](results.json), [bench.py](bench.py), [engine_logs.txt](engine_logs.txt).

## Correctness and limitations

- **Checked:** Greedy bit-for-bit parity between checkpoint-restored Turn 2 and cold Turn 2 (`EXACT_MATCH=True` on both `stock_c256` and `bw_fast_c512_r1950`); all requests returned valid structured/text completions with zero HTTP or CUDA errors.
- **Not measured:**
  - `strata bench run` (`BENCHMARK_PROTOCOL.md`) and `tools/strata_bench.py` standard suites.
  - Long-context recall (`terminal/tools/needle_bench.py`) and end-to-end quality parity of `STRATA_BW_Q4=1` fast mode vs `STRATA_BW_Q4_EXACT=1` or stock.
  - Sampled decoding (`temperature > 0`), multi-run medians/ranges, TTFT, concurrency (`--parallel > 1`), DFlash2, vision, and prompts near the configured 131,072-token limit (controlled benchmark prompts stop at 33,055 tokens).
  - Unthrottled thermal steady state (the modded 2080 Ti hits 85 °C thermal throttling in every arm).
