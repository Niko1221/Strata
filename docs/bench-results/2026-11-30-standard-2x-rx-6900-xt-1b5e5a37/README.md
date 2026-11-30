# Strata standard benchmark: AMD Radeon RX 6900 XT

Protocol `strata-qwen38-thinking-v1-draft.1` (draft), run `20261130T030827Z-1b5e5a37`, started 2026-11-30T03:08:27Z. **Status: nonconforming.**

Written by `strata bench run`. The machine-readable result is [results.json](results.json); every request, its raw usage and timings and the client event offsets are in [outputs.jsonl](outputs.jsonl).

This run is not a complete standard result:

- the Strata commit is unknown (not a git checkout and no COMMIT file)

## Hardware and software

- GPU: AMD Radeon RX 6900 XT
- CPU: AMD Ryzen 5 5600X 6-Core Processor; RAM: 121.5 GiB
- Storage of the model files: nvme PNY CS2140 2TB SSD (nvme)
- OS: Ubuntu 26.04.1 LTS 7.0.0-44-generic; drivers: gpu-driver 7.0.0-44-generic; runtime: rocm 10.0.0
- Strata commit: `not measured`; engine 0.1.63; release build
- Background work: not measured

## Model and configuration

- Model: strata-split-256k; quantization IQ3_S; revision ed59f92082b1e93c0e96d60a8b11aab089b52f09; source revision not measured
- Files: `Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf` `4c1eb2ceb4915e11...`; `Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00002-of-00002.gguf` `316b46f3a2dbd68c...`
- Track: **custom** (two RX 6900 XT, layer split 27/21 + on-demand DP prompt read, full local patch stack; this box's production build strata-0217i8-e9d69da0: upstream v0.2.17 (12d491da4) + local patch stack, published as patches/strata/0005 and 0006 in github.com/Vop3p/dual-6900xt-flash-next-tuning (on-demand dual-GPU data-parallel prompt read, the 11-06 kernel batch, slot/hc int8-only/VRAM calibration, decode fusions, int8 expert variants, dense prompt GEMMs as W8A8 int8 = #7519 on 0.2.17), locally tuned rocBLAS table; production env (64 switches, list in config), --spec 3 --spec-min-p 0.6 --pipeline-windows 2 --prefill 16384 --prefill-pipe 1600 --mtp-q4 head, kv int8 with 32768 resident, conversation cache 0, vision off, parallel 1; Ryzen 5 5600X, 128 GB DDR4-3200, 2x RX 6900 XT 16 GB at 245 W power cap and stock voltage, PCIe 4.0 x8 per card, Ubuntu 26.04 kernel 7.0.0-44, ROCm 10.0)
- Context 262144 tokens; server capacity 1 slot(s)
- Sampling: temperature 1.0, top_p 0.95, top_k 20, min_p 0.0, presence_penalty 0.0, repetition_penalty 1.0, reasoning_effort xhigh; thinking on, preserved
- Engine options: `config.json`; chat template: `provenance/chat_template.jinja`

## Method

The frozen requests of `bench/prompts/standard-v1` (corpus `e75eff8b9feea04f...`) were sent over loopback HTTP, streaming, one at a time, in this order: 1 warm-up (excluded), 3 repetitions of the short, 4K and 16K prompts, and the twelve sanity checks. Prompt and decode speed are the engine's own `timings`; time to first token is the client's monotonic clock from dispatch to the first nonempty reasoning, answer or tool-call delta. No request was retried. Time after the model loaded: 1 min 53 s.

## Results

| Case | Prompt tok/s | Decode tok/s | TTFT s | First answer s | Total s | Capped |
| --- | --- | --- | --- | --- | --- | --- |
| short | n/a | 88.2 (87.3-97.6) n=3 | 0.37 (0.36-0.37) n=3 | 1.42 (1.39-1.62) n=3 | 4.5 (4.0-4.9) n=3 | 0/3 |
| prompt-4k | 1387.5 (1337.0-1388.4) n=3 | 86.6 (76.7-92.0) n=3 | 2.97 (2.97-3.08) n=3 | 6.99 (6.43-7.54) n=2 | 8.9 (8.5-9.7) n=3 | 3/3 |
| prompt-16k | 2403.4 (2391.4-2408.8) n=3 | 94.4 (86.6-97.0) n=3 | 6.85 (6.83-6.88) n=3 | 9.76 (9.56-11.41) n=3 | 12.2 (12.1-12.8) n=3 | 3/3 |

Cells are median (min-max) n=samples. Short is a prompt of about 80 tokens: its prompt rate is dominated by the fixed cost of a request, so it is not shown; read prompt speed from prompt-4k and prompt-16k. Capped = requests that reached the 512-token cap, reasoning and answer together. A capped request's total time is the time to the cap, not to an answer, and it has no first-answer time when it was still reasoning.

| Phase | Planned | Completed | Truncated | Failed | Skipped |
| --- | ---: | ---: | ---: | ---: | ---: |
| warmup | 1 | 0 | 1 | 0 | 0 |
| performance | 9 | 3 | 6 | 0 | 0 |
| sanity | 12 | 12 | 0 | 0 | 0 |
| concurrency | 12 | 2 | 10 | 0 | 0 |

Sanity checks: **12 of 12**.

| Case | Result | Reason |
| --- | --- | --- |
| I1 | pass | the expected JSON value |
| I2 | pass | the expected JSON value |
| I3 | pass | the expected JSON value |
| I4 | pass | the exact expected text |
| R1 | pass | the exact expected text |
| R2 | pass | the exact expected text |
| R3 | pass | the exact expected text |
| R4 | pass | the expected JSON value |
| T1 | pass | the expected tool call |
| T2 | pass | the expected tool call |
| T3 | pass | the expected tool call |
| T4 | pass | the expected tool call |

Concurrency rounds (four requests released together):

| Round | Wall s | Output tokens | Aggregate tok/s | Failed |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 25.280038 | 2037 | 80.577411 | 0 |
| 2 | 25.239501 | 2048 | 81.14265 | 0 |
| 3 | 23.302373 | 2018 | 86.600622 | 0 |

## Failures, exclusions and limitations

- No request failed.
- Excluded from speed summaries: concurrency-r1-c4: first_answer_s is not available for this request
- Excluded from speed summaries: concurrency-r2-c3: first_answer_s is not available for this request
- Excluded from speed summaries: concurrency-r3-c4: first_answer_s is not available for this request
- Excluded from speed summaries: performance-prompt-4k-r1: first_answer_s is not available for this request
- Prompt-prefix reuse is the shared template prefix only; the cache was not emptied between requests, and the expert cache stays warm and evolves. These are not cold-model measurements.
- Output caps include reasoning; a request that reaches its cap is `truncated` and fails its sanity check.
- The runner cannot see other programs on the machine, the repeat-stop and loop-recovery switches of the server, or the quantization repository's revision; see `missing` in results.json for every value it could not read.
- The server had answered no request before this run (a freshly loaded engine).
