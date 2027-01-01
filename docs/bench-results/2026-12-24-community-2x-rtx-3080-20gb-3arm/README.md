# Community benchmark on NVIDIA GeForce RTX 3080 (2x, 20 GB each)

Measured on 2026-12-23 and 2026-12-24 by an internal automation rig. Three configurations on the same machine: Qwen3.8-Flash-Next (production), Qwen4-35B-A3B (MTP arm, measured 2026-12-22/23), and DeepSeek-V4.1-Flash-1214 GSQ-RCO-IQ1_S (test window). Speed only for the dsv41 arm; quality checks were run internally (three-probe correctness check passed) but are not attached.

## Hardware and software

- GPU and VRAM: 2x NVIDIA GeForce RTX 3080, 20480 MiB each (40 GiB total); selected GPUs: 0,1
- CPU: AMD Ryzen 7 5700X 8-Core Processor (8 cores, 16 threads); installed RAM: 121 GiB DDR4; storage: local NVMe for the OS, model weights on a separate mount
- PCIe link: GPU0 Gen3 x4 (chipset lane), GPU1 Gen4 x16 (CPU lane) — read under inference load; the engine computed pcie_frac 0.08 for the x4 card
- GPU power limits: 200 W each (a hardware cap on this rig; stock 3080 board limit is higher)
- OS: Ubuntu 26.04.1 LTS, kernel 7.0.0-48-generic; driver: 580.196.11; CUDA 13
- Strata: desktop feed 0.2.39/0.2.41; control 0.1.92/0.1.93; engines: strata-engine 0.1.93 (Qwen3.8), q4-lite 0.1.89→0.1.93 (Qwen4), dsv41 engine 0.1.91 (DeepSeek arm). Release binaries, not source builds
- Background workloads: none during the benchmark windows (production service was stopped for the test arms)

## Model and configuration

- Arm A (production): Qwen/Qwen3.8-Flash-Next, Unsloth UD-IQ3_XXS 4-shard pack, MTP speculative decoding (spec 4), KV int8, kv-resident 32768, context 262144, vision on. Launch: `strata-serve.service` systemd unit with the profile JSON `strata-qwen38-ud-iq3_xxs.json`
- Arm B: Qwen4-35B-A3B, Unsloth UD-IQ4_XS, MTP (rt-q8 draft), KV int8, context 262144, vision CPU. Same unit structure, profile `strata-qwen4-35b-a3b-mtp.json`
- Arm C: DeepSeek-V4.1-Flash-1214, ISTA-DASLab GSQ-RCO-IQ1_S (1.50 bpw, 224 GB total on disk), family deepseek41, MTP (DSpark) drafting, context 131072, pictures attempted on but this engine build carries no picture reader (text-only), launched via `strata launch --model-path ... --model gsq-rco-iq1_s --family deepseek41 --context 128k --vision cpu --tune skip --set prompt_cache_spread=off`

## Method

Benchmarks run with an internal script (`bench.py`, HTTP client against the running server) plus `strata bench run` conventions: three fresh runs per prompt length (1K / 4K / 16K), thinking off, output cap 128 tokens, conversation-cache hits checked 0%, every prompt a unique word-list. Speeds are the engine's own timings; medians over 3 clean runs.

- Arm A/B: two sessions on different days (2026-12-23, 2026-12-24) against the production service, same settings
- Arm C: one test window (2026-12-23, 6 min): production stopped, model launched, quality probes, 9 bench runs, production restored. Engine log captured for expert placement

## Results

Arm A (Qwen3.8-Flash-Next UD-IQ3_XXS, engine 0.1.93):

| Configuration | Actual prompt tokens | Reused tokens | Generated tokens | Runs | Prompt tok/s median | Decode tok/s median | TTFT |
| --- | ---: | ---: | ---: | ---: | --- | --- | --- |
| 1K prompt, fresh | 1095 | 0 | 128 cap | 3 | 697 | 111 | not measured |
| 4K prompt, fresh | 4141 | 0 | 128 cap | 3 | 1029 | 111 | not measured |
| 16K prompt, fresh | 16384 | 0 | 128 cap | 3 | 1920 | 104 | not measured |

MTP acceptance 58–66 % across runs. Second session (same day, fresh): prefill 672/1025/1923, decode 107/114/105 — within ±5 % of the first, treated as noise.

Arm B (Qwen4-35B-A3B UD-IQ4_XS + MTP, q4-lite):

| Configuration | Actual prompt tokens | Runs | Prompt tok/s median | Decode tok/s median |
| --- | ---: | ---: | --- | --- |
| 1K prompt, fresh | ~1000 | 3 | 1460 | 156 |
| 4K prompt, fresh | ~4100 | 3 | 2013 | 145 |
| 16K prompt, fresh | 16384 | 3 | 3253 | 139 |

Arm C (DeepSeek-V4.1-Flash-1214 GSQ-RCO-IQ1_S, dsv41 engine 0.1.91):

| Configuration | Actual prompt tokens | Runs | Prompt tok/s median | Decode tok/s median | MTP acceptance |
| --- | ---: | ---: | --- | --- | --- |
| 1K prompt, fresh | 1065 | 3 | 91 | 15 | 67 % |
| 4K prompt, fresh | 4053 | 3 | 269 | 23 | 70 % |
| 16K prompt, fresh | 16064 | 3 | 391 | 17 | 58 % |

Expert placement (engine log, arm C): 2097 of 7680 experts in VRAM on CUDA0 (13.39 GiB), 2185 of 8064 on CUDA1 (14.08 GiB); 11462 routed experts on the CPU lane (77.7 GiB in pinned RAM, 8 threads, 1.48 ms/expert); DSpark drafter (7.22 GB) kept on CPU/RAM. The decode numbers above are bounded by the CPU expert lane, not the GPU.

## Correctness and limitations

- Quality probes (three factual questions with known answers) were run internally for every arm before the speed numbers: all passed. Probe text and answers not attached (internal material)
- dsv41 arm: one session only (three runs per length). Context was 131072, not 262144 — the 16K arm is far from the ceiling; no agent-session or concurrency test was run for any arm
- No needle/recall test, no 32K/128K prompt arm. TTFT not measured by the client for arms A/B/C
- Custom internal bench client, not `tools/strata_bench.py` and not the standard protocol; per-request JSON attached (`results.jsonl` per folder). The numbers are medians of 3 clean runs with 0 % conversation-cache hits
- Power limit 200 W per card (below stock 3080 board limit) — decode numbers may read lower than an unthrottled card
