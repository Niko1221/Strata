# Strata standard benchmark: Quadro RTX 5000

Protocol `strata-qwen38-thinking-v1-draft.1` (draft), run `20261227T064857Z-f7e75c98`, started 2026-12-27T06:48:57Z. **Status: complete.**

Written by `strata bench run`. The machine-readable result is [results.json](results.json); every request, its raw usage and timings and the client event offsets are in [outputs.jsonl](outputs.jsonl).

## Hardware and software

- GPU: Quadro RTX 5000 (16.0 GiB dedicated)
- CPU: Intel(R) Core(TM) i7-10750H CPU @ 2.60GHz; RAM: 62.4 GiB
- Storage of the model files: not measured
- OS: Fedora Linux 45 (KDE Plasma Desktop Edition) 7.3.9-300.fc45.x86_64; drivers: gpu-driver 620.85.02; runtime: cuda 13.5
- Strata commit: `464a7bde8c67caf98a65a971fa8bc9856720941c`; engine 0.1.94; source build
- Background work: not measured

## Model and configuration

- Model: qwen4-35b-a3b-ud-iq4-xs; quantization UD-IQ4; revision not measured; source revision not measured
- Files: `trunk40.gguf` `2d1d1cd54a2020ad...`
- Track: **custom** (G16 campaign: accepted Candidate D production config (fingerprint 82c903a0...), ctx 524288, MTP spec-3 min-p 0.5; custom track per G4 precedent)
- Context 524288 tokens; server capacity 1 slot(s)
- Sampling: temperature 1.0, top_p 0.95, top_k 20, min_p 0.0, presence_penalty 0.0, repetition_penalty 1.0, reasoning_effort xhigh; thinking on, preserved
- Engine options: `config.json`; chat template: `provenance/chat_template.jinja`

## Method

The frozen requests of `bench/prompts/standard-v1` (corpus `e75eff8b9feea04f...`) were sent over loopback HTTP, streaming, one at a time, in this order: 1 warm-up (excluded), 3 repetitions of the short, 4K and 16K prompts, and the twelve sanity checks. Prompt and decode speed are the engine's own `timings`; time to first token is the client's monotonic clock from dispatch to the first nonempty reasoning, answer or tool-call delta. No request was retried. Time after the model loaded: 2 min 29 s.

## Results

| Case | Prompt tok/s | Decode tok/s | TTFT s | First answer s | Total s | Capped |
| --- | --- | --- | --- | --- | --- | --- |
| short | n/a | 85.5 (83.0-86.2) n=3 | 0.46 (0.37-0.51) n=3 | not measured | 6.5 (6.4-6.5) n=3 | 3/3 |
| prompt-4k | 1395.6 (1377.0-1441.6) n=3 | 80.7 (77.4-84.9) n=3 | 2.94 (2.86-2.97) n=3 | 8.18 (8.18-8.18) n=1 | 9.3 (8.9-9.5) n=3 | 3/3 |
| prompt-16k | 1445.0 (1441.0-1474.1) n=3 | 76.8 (72.5-77.6) n=3 | 11.36 (11.13-11.38) n=3 | not measured | 18.0 (18.0-18.2) n=3 | 3/3 |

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
- Excluded from speed summaries: performance-prompt-4k-r2: first_answer_s is not available for this request
- Excluded from speed summaries: performance-prompt-4k-r3: first_answer_s is not available for this request
- Excluded from speed summaries: performance-short-r1: first_answer_s is not available for this request
- Excluded from speed summaries: performance-short-r2: first_answer_s is not available for this request
- Excluded from speed summaries: performance-short-r3: first_answer_s is not available for this request
- Prompt-prefix reuse is the shared template prefix only; the cache was not emptied between requests, and the expert cache stays warm and evolves. These are not cold-model measurements.
- Output caps include reasoning; a request that reaches its cap is `truncated` and fails its sanity check.
- The runner cannot see other programs on the machine, the repeat-stop and loop-recovery switches of the server, or the quantization repository's revision; see `missing` in results.json for every value it could not read.
- The server had answered no request before this run (a freshly loaded engine).
