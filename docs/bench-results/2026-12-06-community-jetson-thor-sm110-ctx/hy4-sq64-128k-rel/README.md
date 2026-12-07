# Strata standard benchmark: NVIDIA Thor

Protocol `strata-qwen38-thinking-v1-draft.1` (draft), run `20261206T213203Z-addb1f30`, started 2026-12-06T21:32:03Z. **Status: nonconforming.**

Written by `strata bench run`. The machine-readable result is [results.json](results.json); every request, its raw usage and timings and the client event offsets are in [outputs.jsonl](outputs.jsonl).

This run is not a complete standard result:

- no model file could be hashed
- the server refused the protocol's required settings in warmup (http_400)

## Hardware and software

- GPU: NVIDIA Thor
- CPU: aarch64; RAM: 122.8 GiB
- Storage of the model files: not measured
- OS: Ubuntu 24.04.4 LTS 6.8.12-tegra; drivers: gpu-driver 580.00; runtime: cuda 13.0
- Strata commit: `258e6008787afef41dfb8e562f4be13bb6673f12`; engine hy4-serve-0; source build
- Background work: not measured

## Model and configuration

- Model: hy4-flash-sq-64; quantization not measured; revision not measured; source revision not measured
- Files: not measured
- Track: **custom** (no notes given by the operator)
- Context 131072 tokens; server capacity 1 slot(s)
- Sampling: temperature 1.0, top_p 0.95, top_k 20, min_p 0.0, presence_penalty 0.0, repetition_penalty 1.0, reasoning_effort xhigh; thinking on, preserved
- Engine options: `config.json`; chat template: `provenance/chat_template.jinja`

## Method

The frozen requests of `bench/prompts/standard-v1` (corpus `e75eff8b9feea04f...`) were sent over loopback HTTP, streaming, one at a time, in this order: 1 warm-up (excluded), 3 repetitions of the short, 4K and 16K prompts, and the twelve sanity checks. Prompt and decode speed are the engine's own `timings`; time to first token is the client's monotonic clock from dispatch to the first nonempty reasoning, answer or tool-call delta. No request was retried. Time after the model loaded: 0 min 0 s.

## Results

| Case | Prompt tok/s | Decode tok/s | TTFT s | First answer s | Total s | Capped |
| --- | --- | --- | --- | --- | --- | --- |
| short | n/a | not measured | not measured | not measured | not measured | 0/3 |
| prompt-4k | not measured | not measured | not measured | not measured | not measured | 0/3 |
| prompt-16k | not measured | not measured | not measured | not measured | not measured | 0/3 |

Cells are median (min-max) n=samples. Short is a prompt of about 80 tokens: its prompt rate is dominated by the fixed cost of a request, so it is not shown; read prompt speed from prompt-4k and prompt-16k. Capped = requests that reached the 512-token cap, reasoning and answer together. A capped request's total time is the time to the cap, not to an answer, and it has no first-answer time when it was still reasoning.

| Phase | Planned | Completed | Truncated | Failed | Skipped |
| --- | ---: | ---: | ---: | ---: | ---: |
| warmup | 1 | 0 | 0 | 1 | 0 |
| performance | 9 | 0 | 0 | 0 | 9 |
| sanity | 12 | 0 | 0 | 0 | 12 |
| concurrency | 0 | 0 | 0 | 0 | 0 |

Sanity checks: **0 of 12**.

| Case | Result | Reason |
| --- | --- | --- |
| I1 | fail | the request was skipped: the warm-up request failed (http_400); the measured stages were not run |
| I2 | fail | the request was skipped: the warm-up request failed (http_400); the measured stages were not run |
| I3 | fail | the request was skipped: the warm-up request failed (http_400); the measured stages were not run |
| I4 | fail | the request was skipped: the warm-up request failed (http_400); the measured stages were not run |
| R1 | fail | the request was skipped: the warm-up request failed (http_400); the measured stages were not run |
| R2 | fail | the request was skipped: the warm-up request failed (http_400); the measured stages were not run |
| R3 | fail | the request was skipped: the warm-up request failed (http_400); the measured stages were not run |
| R4 | fail | the request was skipped: the warm-up request failed (http_400); the measured stages were not run |
| T1 | fail | the request was skipped: the warm-up request failed (http_400); the measured stages were not run |
| T2 | fail | the request was skipped: the warm-up request failed (http_400); the measured stages were not run |
| T3 | fail | the request was skipped: the warm-up request failed (http_400); the measured stages were not run |
| T4 | fail | the request was skipped: the warm-up request failed (http_400); the measured stages were not run |

## Failures, exclusions and limitations

- warmup failed: http_400 ({"error": {"type": "invalid_request_error", "message": "reasoning_effort error : max, should be no_think/high"}})
- Excluded from speed summaries: performance-prompt-16k-r1: skipped: the warm-up request failed (http_400); the measured stages were not run
- Excluded from speed summaries: performance-prompt-16k-r2: skipped: the warm-up request failed (http_400); the measured stages were not run
- Excluded from speed summaries: performance-prompt-16k-r3: skipped: the warm-up request failed (http_400); the measured stages were not run
- Excluded from speed summaries: performance-prompt-4k-r1: skipped: the warm-up request failed (http_400); the measured stages were not run
- Excluded from speed summaries: performance-prompt-4k-r2: skipped: the warm-up request failed (http_400); the measured stages were not run
- Excluded from speed summaries: performance-prompt-4k-r3: skipped: the warm-up request failed (http_400); the measured stages were not run
- Excluded from speed summaries: performance-short-r1: skipped: the warm-up request failed (http_400); the measured stages were not run
- Excluded from speed summaries: performance-short-r2: skipped: the warm-up request failed (http_400); the measured stages were not run
- Excluded from speed summaries: performance-short-r3: skipped: the warm-up request failed (http_400); the measured stages were not run
- Prompt-prefix reuse is the shared template prefix only; the cache was not emptied between requests, and the expert cache stays warm and evolves. These are not cold-model measurements.
- Output caps include reasoning; a request that reaches its cap is `truncated` and fails its sanity check.
- The runner cannot see other programs on the machine, the repeat-stop and loop-recovery switches of the server, or the quantization repository's revision; see `missing` in results.json for every value it could not read.
- The server had answered no request before this run (a freshly loaded engine).
