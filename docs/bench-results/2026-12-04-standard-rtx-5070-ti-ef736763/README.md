# Strata standard benchmark: NVIDIA GeForce RTX 5070 Ti

Protocol `strata-qwen38-thinking-v1-draft.1` (draft), run `20261204T095305Z-ef736763`, started 2026-12-04T09:53:05Z. **Status: complete.**

Written by `strata bench run`. The machine-readable result is [results.json](results.json); every request, its raw usage and timings and the client event offsets are in [outputs.jsonl](outputs.jsonl).

## Hardware and software

- GPU: NVIDIA GeForce RTX 5070 Ti (15.9 GiB dedicated)
- CPU: AMD Ryzen 7 7700 8-Core Processor; RAM: 61.9 GiB
- Storage of the model files: not measured
- OS: <host> 7.2.15-4-omarchy; drivers: gpu-driver 620.73.04; runtime: cuda 13.5
- Strata commit: `781d7d55abe30e99eb9394a8601f68536cf99f6c`; engine 0.1.70; source build
- Background work: not measured

## Model and configuration

- Model: qwen4-35b-a3b-q4_k_m; quantization Q4_K_M; revision not measured; source revision not measured
- Files: `Qwen4-35B-A3B-Q4_K_M-split.gguf` `1bf896a0324cd599...`
- Track: **custom** (Served model is Qwen4-35B-A3B Q4_K_M (unsloth GGUF, 36 GB split) - a different model than the profile family names; no Qwen4 profile exists yet. Engine: local q4_lite CUDA build (0.1.70-era binary) from this source checkout. Tuned config: parallel 2, max_queue 32, queue_timeout 30, --spec 4 MTP, --prefill auto (8192-token chunks), --idle-unload 900.)
- Context 131072 tokens; server capacity 2 slot(s)
- Sampling: temperature 1.0, top_p 0.95, top_k 20, min_p 0.0, presence_penalty 0.0, repetition_penalty 1.0, reasoning_effort xhigh; thinking on, preserved
- Engine options: `config.json`; chat template: `provenance/chat_template.jinja`

## Method

The frozen requests of `bench/prompts/standard-v1` (corpus `e75eff8b9feea04f...`) were sent over loopback HTTP, streaming, one at a time, in this order: 1 warm-up (excluded), 3 repetitions of the short, 4K and 16K prompts, and the twelve sanity checks. Prompt and decode speed are the engine's own `timings`; time to first token is the client's monotonic clock from dispatch to the first nonempty reasoning, answer or tool-call delta. No request was retried. Time after the model loaded: 1 min 7 s.

## Results

| Case | Prompt tok/s | Decode tok/s | TTFT s | First answer s | Total s | Capped |
| --- | --- | --- | --- | --- | --- | --- |
| short | n/a | 130.2 (130.0-133.2) n=3 | 0.33 (0.27-0.41) n=3 | not measured | 4.3 (4.1-4.3) n=3 | 3/3 |
| prompt-4k | 4266.7 (4039.4-4620.3) n=3 | 121.9 (119.0-131.2) n=3 | 0.97 (0.90-1.02) n=3 | 3.83 (3.83-3.83) n=1 | 5.1 (4.9-5.3) n=3 | 3/3 |
| prompt-16k | 5800.3 (5671.0-5814.9) n=3 | 120.9 (108.1-125.1) n=3 | 2.84 (2.83-2.91) n=3 | not measured | 7.1 (6.9-7.6) n=3 | 3/3 |

Cells are median (min-max) n=samples. Short is a prompt of about 80 tokens: its prompt rate is dominated by the fixed cost of a request, so it is not shown; read prompt speed from prompt-4k and prompt-16k. Capped = requests that reached the 512-token cap, reasoning and answer together. A capped request's total time is the time to the cap, not to an answer, and it has no first-answer time when it was still reasoning.

| Phase | Planned | Completed | Truncated | Failed | Skipped |
| --- | ---: | ---: | ---: | ---: | ---: |
| warmup | 1 | 0 | 1 | 0 | 0 |
| performance | 9 | 0 | 9 | 0 | 0 |
| sanity | 12 | 12 | 0 | 0 | 0 |
| concurrency | 0 | 0 | 0 | 0 | 0 |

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

## Failures, exclusions and limitations

- No request failed.
- Excluded from speed summaries: performance-prompt-16k-r1: first_answer_s is not available for this request
- Excluded from speed summaries: performance-prompt-16k-r2: first_answer_s is not available for this request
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
