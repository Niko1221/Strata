# Strata standard benchmark: AMD Radeon RX 6900 XT

Protocol `strata-qwen38-thinking-v1-draft.1` (draft), run `20261226T011611Z-93eef786`, started 2026-12-26T01:16:11Z. **Status: nonconforming.**

Written by `strata bench run`. The machine-readable result is [results.json](results.json); every request, its raw usage and timings and the client event offsets are in [outputs.jsonl](outputs.jsonl).

This run is not a complete standard result:

- no model file could be hashed
- unexpected reuse of the user payload in performance-short-r1
- unexpected reuse of the user payload in performance-prompt-4k-r1
- unexpected reuse of the user payload in performance-prompt-16k-r1
- unexpected reuse of the user payload in performance-prompt-4k-r2
- unexpected reuse of the user payload in performance-prompt-16k-r2
- unexpected reuse of the user payload in performance-prompt-4k-r3
- unexpected reuse of the user payload in performance-prompt-16k-r3

## Hardware and software

- GPU: AMD Radeon RX 6900 XT
- CPU: AMD Ryzen 5 5600X 6-Core Processor; RAM: 121.5 GiB
- Storage of the model files: not measured
- OS: Ubuntu 26.04.1 LTS 7.0.0-48-generic; drivers: gpu-driver 7.0.0-48-generic; runtime: rocm 10.0.0
- Strata commit: `464a7bde8c67caf98a65a971fa8bc9856720941c`; engine 0.1.96; source build
- Background work: not measured

## Model and configuration

- Model: muse-glimmer-1.5-30b; quantization GSQ-RCO-IQ3_S; revision not measured; source revision not measured
- Files: not measured
- Track: **custom** (source build of main 464a7bde8, unmodified, --gpus 2, without the drafter)
- Context 131072 tokens; server capacity 1 slot(s)
- Sampling: temperature 1.0, top_p 0.95, top_k 20, min_p 0.0, presence_penalty 0.0, repetition_penalty 1.0, reasoning_effort xhigh; thinking on, preserved
- Engine options: `config.json`; chat template: `provenance/chat_template.jinja`

## Method

The frozen requests of `bench/prompts/standard-v1` (corpus `e75eff8b9feea04f...`) were sent over loopback HTTP, streaming, one at a time, in this order: 1 warm-up (excluded), 3 repetitions of the short, 4K and 16K prompts, and the twelve sanity checks. Prompt and decode speed are the engine's own `timings`; time to first token is the client's monotonic clock from dispatch to the first nonempty reasoning, answer or tool-call delta. No request was retried. Time after the model loaded: 14 min 19 s.

## Results

| Case | Prompt tok/s | Decode tok/s | TTFT s | First answer s | Total s | Capped |
| --- | --- | --- | --- | --- | --- | --- |
| short | n/a | 27.8 (27.8-27.8) n=2 | 3.76 (3.76-3.76) n=2 | not measured | 22.1 (22.1-22.1) n=2 | 3/3 |
| prompt-4k | not measured | not measured | not measured | not measured | not measured | 3/3 |
| prompt-16k | not measured | not measured | not measured | not measured | not measured | 3/3 |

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
| I2 | pass | the expected JSON value |
| I3 | pass | the expected JSON value |
| I4 | pass | the exact expected text |
| R1 | pass | the exact expected text |
| R2 | pass | the exact expected text |
| R3 | pass | the exact expected text |
| R4 | pass | the expected JSON value |
| T1 | pass | the expected tool call |
| T2 | pass | the expected tool call |
| T3 | fail | the tool arguments differ from the expected values |
| T4 | pass | the expected tool call |

## Failures, exclusions and limitations

- No request failed.
- Excluded from speed summaries: performance-prompt-16k-r1: unexpected cache reuse: 144 cached tokens exceed the 55-token shared template prefix
- Excluded from speed summaries: performance-prompt-16k-r2: unexpected cache reuse: 144 cached tokens exceed the 55-token shared template prefix
- Excluded from speed summaries: performance-prompt-16k-r3: unexpected cache reuse: 144 cached tokens exceed the 55-token shared template prefix
- Excluded from speed summaries: performance-prompt-4k-r1: unexpected cache reuse: 141 cached tokens exceed the 54-token shared template prefix
- Excluded from speed summaries: performance-prompt-4k-r2: unexpected cache reuse: 141 cached tokens exceed the 54-token shared template prefix
- Excluded from speed summaries: performance-prompt-4k-r3: unexpected cache reuse: 141 cached tokens exceed the 54-token shared template prefix
- Excluded from speed summaries: performance-short-r1: unexpected cache reuse: 140 cached tokens exceed the 50-token shared template prefix
- Excluded from speed summaries: performance-short-r2: first_answer_s is not available for this request
- Excluded from speed summaries: performance-short-r3: first_answer_s is not available for this request
- Prompt-prefix reuse is the shared template prefix only; the cache was not emptied between requests, and the expert cache stays warm and evolves. These are not cold-model measurements.
- Output caps include reasoning; a request that reaches its cap is `truncated` and fails its sanity check.
- The runner cannot see other programs on the machine, the repeat-stop and loop-recovery switches of the server, or the quantization repository's revision; see `missing` in results.json for every value it could not read.
- The server had answered no request before this run (a freshly loaded engine).
