# Strata standard benchmark: NVIDIA GeForce RTX 2080 Ti

Protocol `strata-qwen38-thinking-v1-draft.1` (draft), run `20261223T220513Z-30d5f04f`, started 2026-12-23T22:05:13Z. **Status: complete.**

Written by `strata bench run`. The machine-readable result is [results.json](results.json); every request, its raw usage and timings and the client event offsets are in [outputs.jsonl](outputs.jsonl).

## Hardware and software

- GPU: NVIDIA GeForce RTX 2080 Ti (11.0 GiB dedicated)
- CPU: Intel(R) Xeon(R) W-2145 CPU @ 3.70GHz; RAM: 62.6 GiB
- Storage of the model files: hdd Virtual Disk (unknown)
- OS: Ubuntu 24.04 LTS 6.18.58.1-microsoft-standard-WSL2; drivers: gpu-driver 610.88; runtime: cuda 13.3
- Strata commit: `887a6b2f5343d7f373a581aff7ab8bf872416643`; engine 0.1.93; release build
- Background work: WSL2 Ubuntu 24.04 idle; RTX 2080 Ti (index 1) has no other GPU work; RTX 3050 (index 0) not used by this run

## Model and configuration

- Model: qwen4-35b-a3b-q4km; quantization Q4_K_M; revision not measured; source revision not measured
- Files: `Qwen4-35B-A3B-Q4_K_M.gguf` `064e8f1ca0dd253c...`; `expert-profile-40x256.bin` `2d2b771dcf90d3a9...`; `trunk40.gguf` `3c95fe96c013b8f3...`
- Track: **custom** (custom: trunk-40 split of ggml-org/Qwen4-35B-A3B-GGUF Q4_K_M (single-file 36.0 GB download, 04.12.2026) with custom expert-profile-40x256.bin, mtp-rt draft (--spec 2), --kv int8, --prefill 4096, context 131072, expert-cache auto, q4_lite engine 0.1.93 (sm_75), RTX 2080 Ti 11 GB; not setup defaults)
- Context 131072 tokens; server capacity 1 slot(s)
- Sampling: temperature 1.0, top_p 0.95, top_k 20, min_p 0.0, presence_penalty 0.0, repetition_penalty 1.0, reasoning_effort xhigh; thinking on, preserved
- Engine options: `config.json`; chat template: `provenance/chat_template.jinja`

## Method

The frozen requests of `bench/prompts/standard-v1` (corpus `e75eff8b9feea04f...`) were sent over loopback HTTP, streaming, one at a time, in this order: 1 warm-up (excluded), 3 repetitions of the short, 4K and 16K prompts, and the twelve sanity checks. Prompt and decode speed are the engine's own `timings`; time to first token is the client's monotonic clock from dispatch to the first nonempty reasoning, answer or tool-call delta. No request was retried. Time after the model loaded: 1 min 53 s.

## Results

| Case | Prompt tok/s | Decode tok/s | TTFT s | First answer s | Total s | Capped |
| --- | --- | --- | --- | --- | --- | --- |
| short | n/a | 104.8 (101.1-105.5) n=3 | 0.54 (0.34-0.62) n=3 | not measured | 5.5 (5.2-5.6) n=3 | 3/3 |
| prompt-4k | 2318.6 (2317.9-2325.9) n=3 | 98.5 (97.2-99.0) n=3 | 1.78 (1.77-1.78) n=3 | not measured | 7.0 (6.9-7.0) n=3 | 3/3 |
| prompt-16k | 2626.8 (2621.2-2635.9) n=3 | 97.2 (94.0-103.1) n=3 | 6.26 (6.24-6.28) n=3 | 10.49 (10.49-10.49) n=1 | 11.5 (11.2-11.7) n=3 | 3/3 |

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
| R3 | fail | the answer text differs from the expected text |
| R4 | pass | the expected JSON value |
| T1 | pass | the expected tool call |
| T2 | pass | the expected tool call |
| T3 | pass | the expected tool call |
| T4 | pass | the expected tool call |

## Failures, exclusions and limitations

- No request failed.
- Excluded from speed summaries: performance-prompt-16k-r1: first_answer_s is not available for this request
- Excluded from speed summaries: performance-prompt-16k-r2: first_answer_s is not available for this request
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
