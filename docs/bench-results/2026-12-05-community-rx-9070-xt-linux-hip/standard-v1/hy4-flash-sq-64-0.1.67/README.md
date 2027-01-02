# Strata standard benchmark: AMD Radeon RX 9070 XT

Protocol `strata-qwen38-thinking-v1-draft.1` (draft), run `20261206T005918Z-93e77c74`, started 2026-12-06T00:59:18Z. **Status: nonconforming.**

Written by `strata bench run`. The machine-readable result is [results.json](results.json); every request, its raw usage and timings and the client event offsets are in [outputs.jsonl](outputs.jsonl).

This run is not a complete standard result:

- no model file could be hashed
- performance-prompt-4k-r1 measured 2795 prompt tokens, outside 2% of its target
- performance-prompt-16k-r1 measured 11206 prompt tokens, outside 2% of its target
- performance-prompt-4k-r2 measured 2795 prompt tokens, outside 2% of its target
- performance-prompt-16k-r2 measured 11206 prompt tokens, outside 2% of its target
- performance-prompt-4k-r3 measured 2795 prompt tokens, outside 2% of its target
- performance-prompt-16k-r3 measured 11206 prompt tokens, outside 2% of its target
- sanity-R1 measured 2789 prompt tokens, outside 2% of its target
- sanity-R2 measured 2790 prompt tokens, outside 2% of its target
- sanity-R3 measured 11200 prompt tokens, outside 2% of its target
- sanity-R4 measured 11207 prompt tokens, outside 2% of its target

## Hardware and software

- GPU: AMD Radeon RX 9070 XT
- CPU: AMD Ryzen 7 7800X3D 8-Core Processor; RAM: 91.1 GiB
- Storage of the model files: not measured
- OS: Ubuntu 26.04.1 LTS 7.0.0-44-generic; drivers: gpu-driver 7.0.0-44-generic; runtime: rocm 7.2.4
- Strata commit: `e1fa6a33bd11fb906cc256f83fb0851dfa2f3f57`; engine hy4-serve-0; release build
- Background work: not measured

## Model and configuration

- Model: hy4-flash-sq-64; quantization not measured; revision not measured; source revision not measured
- Files: not measured
- Track: **custom** (AMD RX 9070 XT 16 GB Linux HIP · Tencent Hy4-Flash SQ-64 + Engram Q8 · strata-hy4 0.1.67 (131K ctx, dfly2))
- Context 131072 tokens; server capacity 1 slot(s)
- Sampling: temperature 1.0, top_p 0.95, top_k 20, min_p 0.0, presence_penalty 0.0, repetition_penalty 1.0, reasoning_effort xhigh; thinking on, preserved
- Engine options: `config.json`; chat template: `provenance/chat_template.jinja`

## Method

The frozen requests of `bench/prompts/standard-v1` (corpus `e75eff8b9feea04f...`) were sent over loopback HTTP, streaming, one at a time, in this order: 1 warm-up (excluded), 3 repetitions of the short, 4K and 16K prompts, and the twelve sanity checks. Prompt and decode speed are the engine's own `timings`; time to first token is the client's monotonic clock from dispatch to the first nonempty reasoning, answer or tool-call delta. No request was retried. Time after the model loaded: 10 min 47 s.

## Results

| Case | Prompt tok/s | Decode tok/s | TTFT s | First answer s | Total s | Capped |
| --- | --- | --- | --- | --- | --- | --- |
| short | n/a | 27.6 (27.3-28.5) n=3 | 0.59 (0.54-0.59) n=3 | 11.08 (10.32-11.84) n=2 | 19.1 (18.5-19.4) n=3 | 3/3 |
| prompt-4k | 139.1 (137.9-139.1) n=3 | 25.9 (25.8-26.6) n=3 | 20.10 (20.10-20.27) n=3 | 35.46 (31.11-37.84) n=3 | 39.8 (37.9-40.0) n=3 | 2/3 |
| prompt-16k | 177.8 (177.6-178.0) n=3 | 24.8 (24.3-25.0) n=3 | 63.02 (62.97-63.12) n=3 | 78.10 (78.10-78.10) n=1 | 83.7 (83.6-84.0) n=3 | 3/3 |

Cells are median (min-max) n=samples. Short is a prompt of about 80 tokens: its prompt rate is dominated by the fixed cost of a request, so it is not shown; read prompt speed from prompt-4k and prompt-16k. Capped = requests that reached the 512-token cap, reasoning and answer together. A capped request's total time is the time to the cap, not to an answer, and it has no first-answer time when it was still reasoning.

| Phase | Planned | Completed | Truncated | Failed | Skipped |
| --- | ---: | ---: | ---: | ---: | ---: |
| warmup | 1 | 0 | 1 | 0 | 0 |
| performance | 9 | 1 | 8 | 0 | 0 |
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
- Excluded from speed summaries: performance-prompt-16k-r3: first_answer_s is not available for this request
- Excluded from speed summaries: performance-short-r3: first_answer_s is not available for this request
- Prompt-prefix reuse is the shared template prefix only; the cache was not emptied between requests, and the expert cache stays warm and evolves. These are not cold-model measurements.
- Output caps include reasoning; a request that reaches its cap is `truncated` and fails its sanity check.
- The runner cannot see other programs on the machine, the repeat-stop and loop-recovery switches of the server, or the quantization repository's revision; see `missing` in results.json for every value it could not read.
- The server had answered no request before this run (a freshly loaded engine).
