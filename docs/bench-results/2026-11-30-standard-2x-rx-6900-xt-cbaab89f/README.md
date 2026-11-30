# Strata standard benchmark: AMD Radeon RX 6900 XT

Protocol `strata-qwen38-thinking-v1-draft.1` (draft), run `20261130T173816Z-cbaab89f`, started 2026-11-30T17:38:16Z. **Status: nonconforming.**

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
- Track: **custom** (two RX 6900 XT, layer split 27/21 + on-demand DP prompt read, full local patch stack + DP RoPE-table sharing; this box's production build strata-0217i8r-a404e076: strata-0217i8-e9d69da0 (upstream v0.2.17 12d491da4 + local patch stack, patches/strata/0005 and 0006 in github.com/Vop3p/dual-6900xt-flash-next-tuning, incl. #7519 on 0.2.17) + STRATA_DP_ROOM_ROPE_SHARE (the borrowed session of each two-card prompt read shares its card's RoPE table instead of rebuilding two 262K-position tables on the host) + a pinned-buffer leak fix; locally tuned rocBLAS table; production env (65 switches, list in config), --spec 3 --spec-min-p 0.6 --pipeline-windows 2 --prefill 16384 --prefill-pipe 1600 --mtp-q4 head, kv int8 with 32768 resident, conversation cache 0, vision off, parallel 1; Ryzen 5 5600X, 128 GB DDR4-3200, 2x RX 6900 XT 16 GB at 245 W power cap and stock voltage, PCIe 4.0 x8 per card, Ubuntu 26.04 kernel 7.0.0-44, ROCm 10.0)
- Context 262144 tokens; server capacity 1 slot(s)
- Sampling: temperature 1.0, top_p 0.95, top_k 20, min_p 0.0, presence_penalty 0.0, repetition_penalty 1.0, reasoning_effort xhigh; thinking on, preserved
- Engine options: `config.json`; chat template: `provenance/chat_template.jinja`

## Method

The frozen requests of `bench/prompts/standard-v1` (corpus `e75eff8b9feea04f...`) were sent over loopback HTTP, streaming, one at a time, in this order: 1 warm-up (excluded), 3 repetitions of the short, 4K and 16K prompts, and the twelve sanity checks. Prompt and decode speed are the engine's own `timings`; time to first token is the client's monotonic clock from dispatch to the first nonempty reasoning, answer or tool-call delta. No request was retried. Time after the model loaded: 1 min 51 s.

## Results

| Case | Prompt tok/s | Decode tok/s | TTFT s | First answer s | Total s | Capped |
| --- | --- | --- | --- | --- | --- | --- |
| short | n/a | 92.7 (84.8-100.6) n=3 | 0.38 (0.37-0.43) n=3 | 1.26 (1.14-1.91) n=3 | 4.7 (3.5-5.3) n=3 | 0/3 |
| prompt-4k | 1394.8 (1341.7-1395.8) n=3 | 83.1 (77.1-94.9) n=3 | 2.96 (2.96-3.07) n=3 | 7.13 (5.90-8.35) n=2 | 9.1 (8.3-9.7) n=3 | 3/3 |
| prompt-16k | 2622.8 (2606.0-2628.3) n=3 | 85.4 (76.0-100.6) n=3 | 6.28 (6.26-6.32) n=3 | 9.12 (8.25-10.00) n=2 | 12.3 (11.3-13.0) n=3 | 3/3 |

Cells are median (min-max) n=samples. Short is a prompt of about 80 tokens: its prompt rate is dominated by the fixed cost of a request, so it is not shown; read prompt speed from prompt-4k and prompt-16k. Capped = requests that reached the 512-token cap, reasoning and answer together. A capped request's total time is the time to the cap, not to an answer, and it has no first-answer time when it was still reasoning.

| Phase | Planned | Completed | Truncated | Failed | Skipped |
| --- | ---: | ---: | ---: | ---: | ---: |
| warmup | 1 | 0 | 1 | 0 | 0 |
| performance | 9 | 3 | 6 | 0 | 0 |
| sanity | 12 | 12 | 0 | 0 | 0 |
| concurrency | 12 | 1 | 11 | 0 | 0 |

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
| 1 | 23.341771 | 1858 | 79.599787 | 0 |
| 2 | 24.079253 | 2048 | 85.052472 | 0 |
| 3 | 25.446087 | 2048 | 80.483887 | 0 |

## Failures, exclusions and limitations

- No request failed.
- Excluded from speed summaries: concurrency-r3-c4: first_answer_s is not available for this request
- Excluded from speed summaries: performance-prompt-16k-r2: first_answer_s is not available for this request
- Excluded from speed summaries: performance-prompt-4k-r1: first_answer_s is not available for this request
- Prompt-prefix reuse is the shared template prefix only; the cache was not emptied between requests, and the expert cache stays warm and evolves. These are not cold-model measurements.
- Output caps include reasoning; a request that reaches its cap is `truncated` and fails its sanity check.
- The runner cannot see other programs on the machine, the repeat-stop and loop-recovery switches of the server, or the quantization repository's revision; see `missing` in results.json for every value it could not read.
- The server had answered no request before this run (a freshly loaded engine).
