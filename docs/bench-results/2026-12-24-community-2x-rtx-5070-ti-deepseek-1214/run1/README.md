# Strata standard benchmark: NVIDIA GeForce RTX 5070 Ti

Protocol `strata-qwen38-thinking-v1-draft.1` (draft), run `20261224T103430Z-d5629bf4`, started 2026-12-24T10:34:30Z. **Status: nonconforming.**

Written by `strata bench run`. The machine-readable result is [results.json](results.json); every request, its raw usage and timings and the client event offsets are in [outputs.jsonl](outputs.jsonl).

This run is not a complete standard result:

- performance-prompt-4k-r1 measured 3014 prompt tokens, outside 2% of its target
- performance-prompt-16k-r1 measured 12072 prompt tokens, outside 2% of its target
- performance-prompt-4k-r2 measured 3014 prompt tokens, outside 2% of its target
- performance-prompt-16k-r2 measured 12072 prompt tokens, outside 2% of its target
- performance-prompt-4k-r3 measured 3014 prompt tokens, outside 2% of its target
- performance-prompt-16k-r3 measured 12072 prompt tokens, outside 2% of its target
- sanity-R1 measured 3009 prompt tokens, outside 2% of its target
- sanity-R2 measured 3010 prompt tokens, outside 2% of its target
- sanity-R3 measured 12067 prompt tokens, outside 2% of its target
- sanity-R4 measured 12075 prompt tokens, outside 2% of its target

## Hardware and software

- GPU: NVIDIA GeForce RTX 5070 Ti (15.9 GiB dedicated)
- CPU: AMD Ryzen 9 9950X 16-Core Processor; RAM: 61.7 GiB
- Storage of the model files: ssd Samsung SSD 9100 PRO 1TB (nvme)
- OS: Windows 10.0.26300; drivers: gpu-driver 621.47; runtime: cuda 13.5
- Strata commit: `b931c30634583e5db46bb8ef95433b13d588c249`; engine ds4-0.1; source build
- Background work: Windows desktop on the iGPU; voice off; Cline queue paused

## Model and configuration

- Model: deepseek-v4.1-flash-1214; quantization GSQ-RCO-IQ1_S; revision 02631ea947c2548e52b520d72a8fe63d43804bf5; source revision not measured
- Files: `DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_S-00001-of-00005.gguf` `ff517301221edbf1...`; `DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_S-00002-of-00005.gguf` `57b587cdfea6fcb3...`; `DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_S-00003-of-00005.gguf` `5579211f9f7efe8c...`; `DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_S-00004-of-00005.gguf` `888a290b3c346218...`; `DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_S-00005-of-00005.gguf` `d7b32ac2e780d6fe...`
- Track: **custom** (Strata 0.2.41, strata-dsv41 engine 0.1.93, Windows 11. DeepSeek-V4.1-Flash-1214, ISTA-DASLab GSQ-RCO-IQ1_S (direct GGUF, 5 shards) + Engram IQ4_NL. 2x RTX 5070 Ti 16 GB in layer split (--gpus 0,1), Ryzen 9 9950X, 64 GB RAM. Non-default settings: --ssd-cache 64, --experts 6, --max-context 131072, --prefill-chunk 4096, --dspark none (no drafter), vision off, own --expert-profile (warmed, writable), env DS4_BORROW=1 DS4_RING_MB=192. Shards on a PCIe 5 NVMe, Engram table on a second NVMe. Fresh engine before each run.)
- Context 131072 tokens; server capacity 1 slot(s)
- Sampling: temperature 1.0, top_p 0.95, top_k 20, min_p 0.0, presence_penalty 0.0, repetition_penalty 1.0, reasoning_effort xhigh; thinking on, preserved
- Engine options: `config.json`; chat template: `provenance/chat_template.jinja`

## Method

The frozen requests of `bench/prompts/standard-v1` (corpus `e75eff8b9feea04f...`) were sent over loopback HTTP, streaming, one at a time, in this order: 1 warm-up (excluded), 3 repetitions of the short, 4K and 16K prompts, and the twelve sanity checks. Prompt and decode speed are the engine's own `timings`; time to first token is the client's monotonic clock from dispatch to the first nonempty reasoning, answer or tool-call delta. No request was retried. Time after the model loaded: 6 min 13 s.

## Results

| Case | Prompt tok/s | Decode tok/s | TTFT s | First answer s | Total s | Capped |
| --- | --- | --- | --- | --- | --- | --- |
| short | n/a | 26.1 (25.5-26.7) n=3 | 1.80 (0.97-1.84) n=3 | not measured | 21.0 (20.6-21.9) n=3 | 3/3 |
| prompt-4k | 517.0 (298.1-558.8) n=3 | 27.8 (27.1-28.7) n=3 | 5.88 (5.42-10.12) n=3 | not measured | 23.9 (23.7-29.0) n=3 | 3/3 |
| prompt-16k | 989.5 (866.1-992.2) n=3 | 30.4 (30.0-31.4) n=3 | 12.23 (12.19-13.98) n=3 | not measured | 29.3 (28.5-30.8) n=3 | 3/3 |

Cells are median (min-max) n=samples. Short is a prompt of about 80 tokens: its prompt rate is dominated by the fixed cost of a request, so it is not shown; read prompt speed from prompt-4k and prompt-16k. Capped = requests that reached the 512-token cap, reasoning and answer together. A capped request's total time is the time to the cap, not to an answer, and it has no first-answer time when it was still reasoning.

| Phase | Planned | Completed | Truncated | Failed | Skipped |
| --- | ---: | ---: | ---: | ---: | ---: |
| warmup | 1 | 0 | 1 | 0 | 0 |
| performance | 9 | 0 | 9 | 0 | 0 |
| sanity | 12 | 12 | 0 | 0 | 0 |
| concurrency | 0 | 0 | 0 | 0 | 0 |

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

## Failures, exclusions and limitations

- No request failed.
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
