# Strata standard benchmark: AMD Radeon RX 6900 XT

Protocol `strata-qwen38-thinking-v1-draft.1` (draft), run `20261130T025140Z-a51931cf`, started 2026-11-30T02:51:40Z. **Status: complete.**

Written by `strata bench run`. The machine-readable result is [results.json](results.json); every request, its raw usage and timings and the client event offsets are in [outputs.jsonl](outputs.jsonl).

## Hardware and software

- GPU: AMD Radeon RX 6900 XT
- CPU: AMD Ryzen 5 5600X 6-Core Processor; RAM: 121.5 GiB
- Storage of the model files: nvme PNY CS2140 2TB SSD (nvme)
- OS: Ubuntu 26.04.1 LTS 7.0.0-44-generic; drivers: gpu-driver 7.0.0-44-generic; runtime: rocm 10.0.0
- Strata commit: `5dec392d9f45707af7823c928b6d914eabc0cab7`; engine 0.1.70; release build
- Background work: not measured

## Model and configuration

- Model: strata-split-256k; quantization IQ3_S; revision ed59f92082b1e93c0e96d60a8b11aab089b52f09; source revision not measured
- Files: `Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf` `4c1eb2ceb4915e11...`; `Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00002-of-00002.gguf` `316b46f3a2dbd68c...`
- Track: **custom** (one RX 6900 XT (gpu 0, the other card idle), draft #7519 switches off; source build of upstream main 8db8753d5 + draft PR #7519 (5dec392d9, opt-in dense prompt GEMMs as W8A8 int8; off unless STRATA_DENSE_I8=1); hand-tuned env (36 switches that exist on main, list in config), STRATA_HIP_PROMPT_F16=1, STRATA_HIP_DYNAMIC_QUEUES=1, STRATA_HIP_ADAPT_KERNEL_COPY=0, main's own rocBLAS table, --spec 3 --spec-min-p 0.6 --pipeline-windows 2 --prefill 16384 --prefill-pipe 1600 --mtp-q4 head, kv int8 with 32768 resident, conversation cache 0, vision off, parallel 1; Ryzen 5 5600X, 128 GB DDR4-3200, 2x RX 6900 XT 16 GB at 245 W power cap and stock voltage, PCIe 4.0 x8 per card, Ubuntu 26.04 kernel 7.0.0-44, ROCm 10.0)
- Context 262144 tokens; server capacity 1 slot(s)
- Sampling: temperature 1.0, top_p 0.95, top_k 20, min_p 0.0, presence_penalty 0.0, repetition_penalty 1.0, reasoning_effort xhigh; thinking on, preserved
- Engine options: `config.json`; chat template: `provenance/chat_template.jinja`

## Method

The frozen requests of `bench/prompts/standard-v1` (corpus `e75eff8b9feea04f...`) were sent over loopback HTTP, streaming, one at a time, in this order: 1 warm-up (excluded), 3 repetitions of the short, 4K and 16K prompts, and the twelve sanity checks. Prompt and decode speed are the engine's own `timings`; time to first token is the client's monotonic clock from dispatch to the first nonempty reasoning, answer or tool-call delta. No request was retried. Time after the model loaded: 3 min 13 s.

## Results

| Case | Prompt tok/s | Decode tok/s | TTFT s | First answer s | Total s | Capped |
| --- | --- | --- | --- | --- | --- | --- |
| short | n/a | 51.5 (49.1-56.3) n=3 | 0.66 (0.58-0.70) n=3 | 2.44 (1.84-3.88) n=3 | 6.9 (6.5-8.5) n=3 | 0/3 |
| prompt-4k | 1043.0 (1030.4-1049.3) n=3 | 47.4 (46.1-50.0) n=3 | 3.96 (3.94-4.01) n=3 | 14.93 (14.93-14.93) n=1 | 14.7 (14.1-15.1) n=3 | 3/3 |
| prompt-16k | 1343.7 (1341.9-1349.0) n=3 | 48.1 (46.8-51.0) n=3 | 12.24 (12.19-12.26) n=3 | 22.57 (22.57-22.57) n=1 | 22.8 (22.2-23.2) n=3 | 3/3 |

Cells are median (min-max) n=samples. Short is a prompt of about 80 tokens: its prompt rate is dominated by the fixed cost of a request, so it is not shown; read prompt speed from prompt-4k and prompt-16k. Capped = requests that reached the 512-token cap, reasoning and answer together. A capped request's total time is the time to the cap, not to an answer, and it has no first-answer time when it was still reasoning.

| Phase | Planned | Completed | Truncated | Failed | Skipped |
| --- | ---: | ---: | ---: | ---: | ---: |
| warmup | 1 | 0 | 1 | 0 | 0 |
| performance | 9 | 3 | 6 | 0 | 0 |
| sanity | 12 | 12 | 0 | 0 | 0 |
| concurrency | 12 | 5 | 7 | 0 | 0 |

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
| 1 | 38.96091 | 1860 | 47.740158 | 0 |
| 2 | 40.6781 | 1966 | 48.330674 | 0 |
| 3 | 41.221382 | 1953 | 47.378324 | 0 |

## Failures, exclusions and limitations

- No request failed.
- Excluded from speed summaries: concurrency-r3-c4: first_answer_s is not available for this request
- Excluded from speed summaries: performance-prompt-16k-r1: first_answer_s is not available for this request
- Excluded from speed summaries: performance-prompt-16k-r2: first_answer_s is not available for this request
- Excluded from speed summaries: performance-prompt-4k-r1: first_answer_s is not available for this request
- Excluded from speed summaries: performance-prompt-4k-r3: first_answer_s is not available for this request
- Prompt-prefix reuse is the shared template prefix only; the cache was not emptied between requests, and the expert cache stays warm and evolves. These are not cold-model measurements.
- Output caps include reasoning; a request that reaches its cap is `truncated` and fails its sanity check.
- The runner cannot see other programs on the machine, the repeat-stop and loop-recovery switches of the server, or the quantization repository's revision; see `missing` in results.json for every value it could not read.
- The server had answered no request before this run (a freshly loaded engine).
