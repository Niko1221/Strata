# Strata standard benchmark: NVIDIA GeForce RTX 4090

Protocol `strata-qwen38-thinking-v1-draft.1` (draft), run `20261220T075700Z-9d8a022b`, started 2026-12-20T07:57:00Z. **Status: nonconforming.**

Written by `strata bench run`. The machine-readable result is [results.json](results.json); every request, its raw usage and timings and the client event offsets are in [outputs.jsonl](outputs.jsonl).

This run is not a complete standard result:

- no model file could be hashed
- performance-prompt-4k-r1 measured 2999 prompt tokens, outside 2% of its target
- performance-prompt-16k-r1 measured 12057 prompt tokens, outside 2% of its target
- performance-prompt-4k-r2 measured 2999 prompt tokens, outside 2% of its target
- performance-prompt-16k-r2 measured 12057 prompt tokens, outside 2% of its target
- performance-prompt-4k-r3 measured 2999 prompt tokens, outside 2% of its target
- performance-prompt-16k-r3 measured 12057 prompt tokens, outside 2% of its target
- sanity-R1 measured 2995 prompt tokens, outside 2% of its target
- sanity-R2 measured 2995 prompt tokens, outside 2% of its target
- sanity-R3 measured 12053 prompt tokens, outside 2% of its target
- sanity-R4 measured 12061 prompt tokens, outside 2% of its target

## Hardware and software

- GPU: NVIDIA GeForce RTX 4090 (48.0 GiB dedicated)
- CPU: Intel(R) Xeon(R) Gold 6148 CPU @ 2.40GHz; RAM: 62.5 GiB
- Storage of the model files: not measured
- OS: Ubuntu 24.04.4 LTS 6.8.0-155-generic; drivers: gpu-driver 580.196.11; runtime: cuda 13.0
- Strata commit: `1503ce9f3b2b175c7b1feb74c1f2dd5cf58656e2`; engine ncx-serve-0; source build
- Background work: not measured

## Model and configuration

- Model: nemochonk-ultra; quantization not measured; revision not measured; source revision not measured
- Files: not measured
- Track: **custom** (Compact-512K-DMTP5)
- Context 524288 tokens; server capacity 1 slot(s)
- Sampling: temperature 1.0, top_p 0.95, top_k 20, min_p 0.0, presence_penalty 0.0, repetition_penalty 1.0, reasoning_effort xhigh; thinking on, preserved
- Engine options: `config.json`; chat template: `provenance/chat_template.jinja`

## Method

The frozen requests of `bench/prompts/standard-v1` (corpus `e75eff8b9feea04f...`) were sent over loopback HTTP, streaming, one at a time, in this order: 1 warm-up (excluded), 3 repetitions of the short, 4K and 16K prompts, and the twelve sanity checks. Prompt and decode speed are the engine's own `timings`; time to first token is the client's monotonic clock from dispatch to the first nonempty reasoning, answer or tool-call delta. No request was retried. Time after the model loaded: 1 min 1 s.

## Results

| Case | Prompt tok/s | Decode tok/s | TTFT s | First answer s | Total s | Capped |
| --- | --- | --- | --- | --- | --- | --- |
| short | n/a | 123.2 (123.1-123.3) n=3 | 0.07 (0.06-0.07) n=3 | 3.16 (3.16-3.16) n=1 | 4.2 (4.2-4.2) n=3 | 3/3 |
| prompt-4k | 8896.5 (8891.2-8925.6) n=3 | 117.2 (117.1-117.3) n=3 | 0.47 (0.47-0.48) n=3 | not measured | 4.8 (4.8-4.8) n=3 | 3/3 |
| prompt-16k | 7193.5 (7178.5-7208.1) n=3 | 114.8 (114.6-114.8) n=3 | 1.88 (1.87-1.88) n=3 | not measured | 6.4 (6.4-6.4) n=3 | 3/3 |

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
- Excluded from speed summaries: performance-short-r3: first_answer_s is not available for this request
- Prompt-prefix reuse is the shared template prefix only; the cache was not emptied between requests, and the expert cache stays warm and evolves. These are not cold-model measurements.
- Output caps include reasoning; a request that reaches its cap is `truncated` and fails its sanity check.
- The runner cannot see other programs on the machine, the repeat-stop and loop-recovery switches of the server, or the quantization repository's revision; see `missing` in results.json for every value it could not read.
- The server had answered 22 request(s) before this run.
