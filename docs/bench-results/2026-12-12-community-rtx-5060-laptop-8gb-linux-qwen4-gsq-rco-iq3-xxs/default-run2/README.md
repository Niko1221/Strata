# Strata standard benchmark: NVIDIA GeForce RTX 5060 Laptop GPU

Protocol `strata-qwen38-thinking-v1-draft.1` (draft), run `20261212T164809Z-bd8503a7`, started 2026-12-12T16:48:09Z. **Status: complete.**

Written by `strata bench run`. The machine-readable result is [results.json](results.json); every request, its raw usage and timings and the client event offsets are in [outputs.jsonl](outputs.jsonl).

## Hardware and software

- GPU: NVIDIA GeForce RTX 5060 Laptop GPU (8.0 GiB dedicated)
- CPU: AMD Ryzen 7 8745HX with Radeon Graphics; RAM: 30.6 GiB
- Storage of the model files: not measured
- OS: CachyOS 7.3.8-1-cachyos; drivers: gpu-driver 620.85.02; runtime: cuda 13.5
- Strata commit: `3c18849d1ec6a9d737c05a691b0f339f502da6e5`; engine 0.1.77; release build
- Background work: T3 Code with an idle agent session (about 2 GB RAM); opencode (idle)

## Model and configuration

- Model: qwen4-35b-a3b-gsq-rco-iq3_xxs; quantization IQ3_XXS; revision not measured; source revision not measured
- Files: `trunk40-GSQ-RCO-IQ3_XXS.gguf` `9d64929a3823271c...`
- Track: **default** (0.2.29 release (Control 0.1.78), setup defaults, 128K, vision on, MTP; repeat run)
- Context 131072 tokens; server capacity 1 slot(s)
- Sampling: temperature 1.0, top_p 0.95, top_k 20, min_p 0.0, presence_penalty 0.0, repetition_penalty 1.0, reasoning_effort xhigh; thinking on, preserved
- Engine options: `config.json`; chat template: `provenance/chat_template.jinja`

## Method

The frozen requests of `bench/prompts/standard-v1` (corpus `e75eff8b9feea04f...`) were sent over loopback HTTP, streaming, one at a time, in this order: 1 warm-up (excluded), 3 repetitions of the short, 4K and 16K prompts, and the twelve sanity checks. Prompt and decode speed are the engine's own `timings`; time to first token is the client's monotonic clock from dispatch to the first nonempty reasoning, answer or tool-call delta. No request was retried. Time after the model loaded: 1 min 47 s.

## Results

| Case | Prompt tok/s | Decode tok/s | TTFT s | First answer s | Total s | Capped |
| --- | --- | --- | --- | --- | --- | --- |
| short | n/a | 113.6 (104.7-123.5) n=3 | 0.32 (0.25-0.39) n=3 | not measured | 4.8 (4.4-5.3) n=3 | 3/3 |
| prompt-4k | 2245.3 (1952.9-2580.0) n=3 | 107.5 (97.3-112.7) n=3 | 1.83 (1.60-2.11) n=3 | not measured | 6.6 (6.1-7.4) n=3 | 3/3 |
| prompt-16k | 2227.3 (2010.0-2647.9) n=3 | 103.2 (95.8-109.3) n=3 | 7.37 (6.20-8.16) n=3 | not measured | 12.3 (10.9-13.5) n=3 | 3/3 |

Cells are median (min-max) n=samples. Short is a prompt of about 80 tokens: its prompt rate is dominated by the fixed cost of a request, so it is not shown; read prompt speed from prompt-4k and prompt-16k. Capped = requests that reached the 512-token cap, reasoning and answer together. A capped request's total time is the time to the cap, not to an answer, and it has no first-answer time when it was still reasoning.

| Phase | Planned | Completed | Truncated | Failed | Skipped |
| --- | ---: | ---: | ---: | ---: | ---: |
| warmup | 1 | 0 | 1 | 0 | 0 |
| performance | 9 | 0 | 9 | 0 | 0 |
| sanity | 12 | 12 | 0 | 0 | 0 |
| concurrency | 0 | 0 | 0 | 0 | 0 |

Sanity checks: **8 of 12**.

| Case | Result | Reason |
| --- | --- | --- |
| I1 | fail | the answer is not one strict JSON value (Expecting value: line 1 column 1 (char 0)) |
| I2 | fail | the answer is not one strict JSON value (Expecting value: line 1 column 1 (char 0)) |
| I3 | pass | the expected JSON value |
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
- The server had answered 1 request(s) before this run.
