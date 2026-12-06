# Strata standard benchmark: NVIDIA GeForce GTX 1080 Ti, Quadro P6000

Protocol `strata-qwen38-thinking-v1-draft.1` (draft), run `20261206T200232Z-9147f80d`, started 2026-12-06T20:02:32Z. **Status: nonconforming.**

Written by `strata bench run`. The machine-readable result is [results.json](results.json); every request, its raw usage and timings and the client event offsets are in [outputs.jsonl](outputs.jsonl).

This run is not a complete standard result:

- no model file could be hashed

## Hardware and software

- GPU: NVIDIA GeForce GTX 1080 Ti; Quadro P6000
- CPU: Intel(R) Core(TM) i7 CPU         950  @ 3.07GHz; RAM: 23.5 GiB
- Storage of the model files: not measured
- OS: Ubuntu 24.04.5 LTS 7.0.0-44-generic; drivers: not measured; runtime: not measured
- Strata commit: `e654c31512de7dce66cd767c210ffb28d8e26fb9`; engine strata-q4-lite-serve-0; release build
- Background work: not measured

## Model and configuration

- Model: qwen4-35b-a3b-compact; quantization not measured; revision not measured; source revision not measured
- Files: not measured
- Track: **default** (Qwen4-35B-A3B Compact .strata, engine component 0.1.75.1 cuda12, Quadro P6000 24GB, fp16 KV, 524288 ctx, MTP auto, no loop; host i7-950 24GB)
- Context 524288 tokens; server capacity 1 slot(s)
- Sampling: temperature 1.0, top_p 0.95, top_k 20, min_p 0.0, presence_penalty 0.0, repetition_penalty 1.0, reasoning_effort xhigh; thinking on, preserved
- Engine options: `config.json`; chat template: `provenance/chat_template.jinja`

## Method

The frozen requests of `bench/prompts/standard-v1` (corpus `e75eff8b9feea04f...`) were sent over loopback HTTP, streaming, one at a time, in this order: 1 warm-up (excluded), 3 repetitions of the short, 4K and 16K prompts, and the twelve sanity checks. Prompt and decode speed are the engine's own `timings`; time to first token is the client's monotonic clock from dispatch to the first nonempty reasoning, answer or tool-call delta. No request was retried. Time after the model loaded: 14 min 34 s.

## Results

| Case | Prompt tok/s | Decode tok/s | TTFT s | First answer s | Total s | Capped |
| --- | --- | --- | --- | --- | --- | --- |
| short | n/a | 52.7 (51.9-52.9) n=3 | 0.71 (0.67-0.77) n=3 | not measured | 10.4 (10.4-10.6) n=3 | 3/3 |
| prompt-4k | 136.2 (135.3-144.1) n=3 | 48.4 (46.1-49.8) n=3 | 29.85 (28.22-30.05) n=3 | 37.77 (37.77-37.77) n=1 | 40.6 (38.5-41.0) n=3 | 3/3 |
| prompt-16k | 135.1 (134.8-140.9) n=3 | 44.9 (44.2-49.5) n=3 | 121.15 (116.12-121.45) n=3 | 131.18 (131.18-131.18) n=1 | 132.5 (126.5-133.0) n=3 | 3/3 |

Cells are median (min-max) n=samples. Short is a prompt of about 80 tokens: its prompt rate is dominated by the fixed cost of a request, so it is not shown; read prompt speed from prompt-4k and prompt-16k. Capped = requests that reached the 512-token cap, reasoning and answer together. A capped request's total time is the time to the cap, not to an answer, and it has no first-answer time when it was still reasoning.

| Phase | Planned | Completed | Truncated | Failed | Skipped |
| --- | ---: | ---: | ---: | ---: | ---: |
| warmup | 1 | 0 | 1 | 0 | 0 |
| performance | 9 | 0 | 9 | 0 | 0 |
| sanity | 12 | 12 | 0 | 0 | 0 |
| concurrency | 0 | 0 | 0 | 0 | 0 |

Sanity checks: **11 of 12**.

| Case | Result | Reason |
| --- | --- | --- |
| I1 | pass | the expected JSON value |
| I2 | fail | the answer is not one strict JSON value (Expecting value: line 1 column 1 (char 0)) |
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
- Excluded from speed summaries: performance-prompt-4k-r1: first_answer_s is not available for this request
- Excluded from speed summaries: performance-prompt-4k-r3: first_answer_s is not available for this request
- Excluded from speed summaries: performance-short-r1: first_answer_s is not available for this request
- Excluded from speed summaries: performance-short-r2: first_answer_s is not available for this request
- Excluded from speed summaries: performance-short-r3: first_answer_s is not available for this request
- Prompt-prefix reuse is the shared template prefix only; the cache was not emptied between requests, and the expert cache stays warm and evolves. These are not cold-model measurements.
- Output caps include reasoning; a request that reaches its cap is `truncated` and fails its sanity check.
- The runner cannot see other programs on the machine, the repeat-stop and loop-recovery switches of the server, or the quantization repository's revision; see `missing` in results.json for every value it could not read.
- The server had answered no request before this run (a freshly loaded engine).
