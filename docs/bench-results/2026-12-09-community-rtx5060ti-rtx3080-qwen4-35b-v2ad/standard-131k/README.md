# Strata standard benchmark: NVIDIA GeForce RTX 3080, NVIDIA GeForce RTX 5060 Ti

Protocol `strata-qwen38-thinking-v1-draft.1` (draft), run `20261209T003105Z-5440f67c`, started 2026-12-09T00:31:05Z. **Status: nonconforming.**

Written by `strata bench run`. The machine-readable result is [results.json](results.json); every request, its raw usage and timings and the client event offsets are in [outputs.jsonl](outputs.jsonl).

This run is not a complete standard result:

- unexpected reuse of the user payload in performance-prompt-4k-r1
- unexpected reuse of the user payload in performance-prompt-16k-r1

## Hardware and software

- GPU: NVIDIA GeForce RTX 3080; NVIDIA GeForce RTX 5060 Ti
- CPU: AMD Ryzen 5 4500 6-Core Processor; RAM: 47.9 GiB
- Storage of the model files: ssd S5-1TB (sata)
- OS: Windows 10.0.26300; drivers: not measured; runtime: not measured
- Strata commit: `3388bf2fa800758e44784017d195db2a8b9408ff`; engine 0.1.75.0; source build
- Background work: not measured

## Model and configuration

- Model: qwen4exp_q4_lite-custom-qwen4-35b-a3b-uncensored-v2; quantization Q4_K_M; revision not measured; source revision not measured
- Files: `Qwen4-35B-A3B-Uncensored-v2-AD-Q4_K_M-trunk40.gguf` `720ad04bc01bd486...`
- Track: **custom** (no notes given by the operator)
- Context 131072 tokens; server capacity 1 slot(s)
- Sampling: temperature 1.0, top_p 0.95, top_k 20, min_p 0.0, presence_penalty 0.0, repetition_penalty 1.0, reasoning_effort xhigh; thinking on, preserved
- Engine options: `config.json`; chat template: `provenance/chat_template.jinja`

## Method

The frozen requests of `bench/prompts/standard-v1` (corpus `809d234e7372ce7d...`) were sent over loopback HTTP, streaming, one at a time, in this order: 1 warm-up (excluded), 3 repetitions of the short, 4K and 16K prompts, and the twelve sanity checks. Prompt and decode speed are the engine's own `timings`; time to first token is the client's monotonic clock from dispatch to the first nonempty reasoning, answer or tool-call delta. No request was retried. Time after the model loaded: 2 min 28 s.

## Results

| Case | Prompt tok/s | Decode tok/s | TTFT s | First answer s | Total s | Capped |
| --- | --- | --- | --- | --- | --- | --- |
| short | n/a | 72.8 (67.9-74.5) n=3 | 0.16 (0.14-0.49) n=3 | not measured | 7.2 (7.0-8.0) n=3 | 3/3 |
| prompt-4k | 992.2 (983.0-1001.4) n=2 | 70.9 (70.4-71.4) n=2 | 4.13 (4.08-4.18) n=2 | not measured | 11.3 (11.2-11.4) n=2 | 3/3 |
| prompt-16k | 1921.4 (1911.2-1931.6) n=2 | 71.5 (71.1-71.9) n=2 | 8.55 (8.51-8.60) n=2 | not measured | 15.7 (15.6-15.8) n=2 | 3/3 |

Cells are median (min-max) n=samples. Short is a prompt of about 80 tokens: its prompt rate is dominated by the fixed cost of a request, so it is not shown; read prompt speed from prompt-4k and prompt-16k. Capped = requests that reached the 512-token cap, reasoning and answer together. A capped request's total time is the time to the cap, not to an answer, and it has no first-answer time when it was still reasoning.

| Phase | Planned | Completed | Truncated | Failed | Skipped |
| --- | ---: | ---: | ---: | ---: | ---: |
| warmup | 1 | 0 | 1 | 0 | 0 |
| performance | 9 | 0 | 9 | 0 | 0 |
| sanity | 12 | 12 | 0 | 0 | 0 |
| concurrency | 0 | 0 | 0 | 0 | 0 |

Sanity checks: **7 of 12**.

| Case | Result | Reason |
| --- | --- | --- |
| I1 | fail | the answer is not one strict JSON value (Expecting value: line 1 column 1 (char 0)) |
| I2 | fail | the answer is not one strict JSON value (Expecting value: line 1 column 1 (char 0)) |
| I3 | fail | the answer is not one strict JSON value (Expecting value: line 1 column 1 (char 0)) |
| I4 | pass | the exact expected text |
| R1 | pass | the exact expected text |
| R2 | pass | the exact expected text |
| R3 | fail | the answer text differs from the expected text |
| R4 | fail | the answer is not one strict JSON value (Expecting value: line 1 column 1 (char 0)) |
| T1 | pass | the expected tool call |
| T2 | pass | the expected tool call |
| T3 | pass | the expected tool call |
| T4 | pass | the expected tool call |

## Failures, exclusions and limitations

- No request failed.
- Excluded from speed summaries: performance-prompt-16k-r1: unexpected cache reuse: 16354 cached tokens exceed the 55-token shared template prefix
- Excluded from speed summaries: performance-prompt-16k-r2: first_answer_s is not available for this request
- Excluded from speed summaries: performance-prompt-16k-r3: first_answer_s is not available for this request
- Excluded from speed summaries: performance-prompt-4k-r1: unexpected cache reuse: 4060 cached tokens exceed the 54-token shared template prefix
- Excluded from speed summaries: performance-prompt-4k-r2: first_answer_s is not available for this request
- Excluded from speed summaries: performance-prompt-4k-r3: first_answer_s is not available for this request
- Excluded from speed summaries: performance-short-r1: first_answer_s is not available for this request
- Excluded from speed summaries: performance-short-r2: first_answer_s is not available for this request
- Excluded from speed summaries: performance-short-r3: first_answer_s is not available for this request
- Prompt-prefix reuse is the shared template prefix only; the cache was not emptied between requests, and the expert cache stays warm and evolves. These are not cold-model measurements.
- Output caps include reasoning; a request that reaches its cap is `truncated` and fails its sanity check.
- The runner cannot see other programs on the machine, the repeat-stop and loop-recovery switches of the server, or the quantization repository's revision; see `missing` in results.json for every value it could not read.
- The server had answered 25 request(s) before this run.
