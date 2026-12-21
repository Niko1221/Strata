# Strata standard benchmark: AMD Radeon AI PRO R9700

Protocol `strata-qwen38-thinking-v1-draft.1` (draft), run `20261221T205833Z-3aa94018`, started 2026-12-21T20:58:33Z. **Status: complete.**

Written by `strata bench run`. The machine-readable result is [results.json](results.json); every request, its raw usage and timings and the client event offsets are in [outputs.jsonl](outputs.jsonl).

## Hardware and software

- GPU: AMD Radeon AI PRO R9700
- CPU: AMD Ryzen 5 5600 6-Core Processor; RAM: 60.7 GiB
- Storage of the model files: nvme CT2000P3SSD8 (nvme)
- OS: <host> 26.04.1 LTS 7.0.0-48-generic; drivers: gpu-driver 7.0.0-48-generic; runtime: rocm 10.0.0
- Strata commit: `7c98495a367b22cd968bb46f0a474058dbaf377b`; engine 0.1.85; release build
- Background work: docker containers (about 10-12 GiB RAM, idle); the RX 9070 drove the desktop and held no Strata work

## Model and configuration

- Model: qwen4-35b-a3b-ud-q4_k_xl; quantization UD-Q4_K_XL; revision not measured; source revision not measured
- Files: `Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf` `c70ce391c1a6bb46...`; `Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf` `419b93856e79a6f2...`; `expert-profile-40x256.bin` `2d2b771dcf90d3a9...`; `trunk40.gguf` `669b6a058dc58f8e...`
- Track: **custom** (R9700 alone (--gpu 1, gfx1201), strata-q4-lite 0.1.85 (Strata 0.2.35 release engine) with Control 0.1.89; profile derived from the 2-GPU one: UD-Q4_K_XL, --batch 1, --max-context 131072, --kv q4_0, --kv-resident 32768, --expert-cache auto, --prefill 4096, MTP --spec 3, conversation cache 2 GiB, vision on (CPU reader); freshly started engine, run 3 of 4 (order 0.1.85, 0.1.89, 0.1.85, 0.1.89))
- Context 131072 tokens; server capacity 1 slot(s)
- Sampling: temperature 1.0, top_p 0.95, top_k 20, min_p 0.0, presence_penalty 0.0, repetition_penalty 1.0, reasoning_effort xhigh; thinking on, preserved
- Engine options: `config.json`; chat template: `provenance/chat_template.jinja`

## Method

The frozen requests of `bench/prompts/standard-v1` (corpus `e75eff8b9feea04f...`) were sent over loopback HTTP, streaming, one at a time, in this order: 1 warm-up (excluded), 3 repetitions of the short, 4K and 16K prompts, and the twelve sanity checks. Prompt and decode speed are the engine's own `timings`; time to first token is the client's monotonic clock from dispatch to the first nonempty reasoning, answer or tool-call delta. No request was retried. Time after the model loaded: 1 min 9 s.

## Results

| Case | Prompt tok/s | Decode tok/s | TTFT s | First answer s | Total s | Capped |
| --- | --- | --- | --- | --- | --- | --- |
| short | n/a | 128.3 (127.7-133.7) n=3 | 0.24 (0.18-0.39) n=3 | not measured | 4.2 (4.2-4.2) n=3 | 3/3 |
| prompt-4k | 4878.2 (4555.0-4915.3) n=3 | 127.3 (121.5-130.6) n=3 | 0.85 (0.84-0.91) n=3 | not measured | 4.9 (4.8-5.1) n=3 | 3/3 |
| prompt-16k | 4499.0 (4467.6-4505.1) n=3 | 128.1 (118.6-128.3) n=3 | 3.66 (3.65-3.68) n=3 | not measured | 7.7 (7.6-8.0) n=3 | 3/3 |

Cells are median (min-max) n=samples. Short is a prompt of about 80 tokens: its prompt rate is dominated by the fixed cost of a request, so it is not shown; read prompt speed from prompt-4k and prompt-16k. Capped = requests that reached the 512-token cap, reasoning and answer together. A capped request's total time is the time to the cap, not to an answer, and it has no first-answer time when it was still reasoning.

| Phase | Planned | Completed | Truncated | Failed | Skipped |
| --- | ---: | ---: | ---: | ---: | ---: |
| warmup | 1 | 0 | 1 | 0 | 0 |
| performance | 9 | 0 | 9 | 0 | 0 |
| sanity | 12 | 12 | 0 | 0 | 0 |
| concurrency | 12 | 0 | 12 | 0 | 0 |

Sanity checks: **10 of 12**.

| Case | Result | Reason |
| --- | --- | --- |
| I1 | pass | the expected JSON value |
| I2 | fail | the answer is not one strict JSON value (Expecting value: line 1 column 1 (char 0)) |
| I3 | pass | the expected JSON value |
| I4 | pass | the exact expected text |
| R1 | pass | the exact expected text |
| R2 | pass | the exact expected text |
| R3 | pass | the exact expected text |
| R4 | fail | the answer is not one strict JSON value (Expecting value: line 1 column 1 (char 0)) |
| T1 | pass | the expected tool call |
| T2 | pass | the expected tool call |
| T3 | pass | the expected tool call |
| T4 | pass | the expected tool call |

Concurrency rounds (four requests released together):

| Round | Wall s | Output tokens | Aggregate tok/s | Failed |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 17.716449 | 2048 | 115.598786 | 0 |
| 2 | 17.14866 | 2048 | 119.426241 | 0 |
| 3 | 17.462318 | 2048 | 117.281108 | 0 |

## Failures, exclusions and limitations

- No request failed.
- Excluded from speed summaries: concurrency-r1-c1: first_answer_s is not available for this request
- Excluded from speed summaries: concurrency-r1-c2: first_answer_s is not available for this request
- Excluded from speed summaries: concurrency-r1-c3: first_answer_s is not available for this request
- Excluded from speed summaries: concurrency-r1-c4: first_answer_s is not available for this request
- Excluded from speed summaries: concurrency-r2-c1: first_answer_s is not available for this request
- Excluded from speed summaries: concurrency-r2-c2: first_answer_s is not available for this request
- Excluded from speed summaries: concurrency-r2-c3: first_answer_s is not available for this request
- Excluded from speed summaries: concurrency-r2-c4: first_answer_s is not available for this request
- Excluded from speed summaries: concurrency-r3-c1: first_answer_s is not available for this request
- Excluded from speed summaries: concurrency-r3-c2: first_answer_s is not available for this request
- Excluded from speed summaries: concurrency-r3-c3: first_answer_s is not available for this request
- Excluded from speed summaries: concurrency-r3-c4: first_answer_s is not available for this request
- Excluded from speed summaries: performance-prompt-16k-r1: first_answer_s is not available for this request
- Excluded from speed summaries: performance-prompt-16k-r2: first_answer_s is not available for this request
- Excluded from speed summaries: performance-prompt-16k-r3: first_answer_s is not available for this request
- Excluded from speed summaries: performance-prompt-4k-r1: first_answer_s is not available for this request
- Excluded from speed summaries: performance-prompt-4k-r2: first_answer_s is not available for this request
- Excluded from speed summaries: performance-prompt-4k-r3: first_answer_s is not available for this request
- Excluded from speed summaries: performance-short-r1: first_answer_s is not available for this request
- Excluded from speed summaries: performance-short-r2: first_answer_s is not available for this request
- Excluded from speed summaries: performance-short-r3: first_answer_s is not available for this request
- Prompt-prefix reuse is the shared template prefix only; the cache was not emptied between requests, and the expert cache stays warm and evolves. These are not cold-model measurements.
- Output caps include reasoning; a request that reaches its cap is `truncated` and fails its sanity check.
- The runner cannot see other programs on the machine, the repeat-stop and loop-recovery switches of the server, or the quantization repository's revision; see `missing` in results.json for every value it could not read.
- The server had answered no request before this run (a freshly loaded engine).
