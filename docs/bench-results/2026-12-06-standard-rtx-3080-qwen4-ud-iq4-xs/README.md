# foliehatt standard benchmark: NVIDIA GeForce RTX 3080

Protocol `strata-qwen38-thinking-v1-draft.1` (draft), run `20261206T002850Z-af312c6b`, started 2026-12-06T00:28:50Z. **Status: complete.**

Written by `foliehatt bench run`. The machine-readable result is [results.json](results.json); every request, its raw usage and timings and the client event offsets are in [outputs.jsonl](outputs.jsonl).

## Hardware and software

- GPU: NVIDIA GeForce RTX 3080 (10.0 GiB dedicated)
- CPU: 12th Gen Intel(R) Core(TM) i7-12700KF; RAM: 35.2 GiB
- Storage of the model files: nvme over NFS on the same server
- OS: Ubuntu 24.04.5 LTS 6.8.0-149-generic; drivers: gpu-driver 580.178.04; runtime: cuda 13.0
- Strata commit: `e654c31512de7dce66cd767c210ffb28d8e26fb9`; engine 0.1.75.1; source build
- Background work: not measured

## Model and configuration

- Model: qwen4-35b-a3b-ud-iq4_xs; quantization UD-IQ4_XS; revision not measured; source revision not measured
- Files: `Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf` `513d029c8c267ee0...`; `Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf` `419b93856e79a6f2...`; `expert-profile-40x256.bin` `2d2b771dcf90d3a9...`; `trunk40-IQ4_XS.gguf` `2d1d1cd54a2020ad...`
- Track: **custom** (source build, engine 0.1.75.1 (Strata v0.2.28), Unsloth UD-IQ4_XS, spec 3 + MTP rt, kv q4_0, prefill 4096, 131072 ctx, 1 slot)
- Context 131072 tokens; server capacity 1 slot(s)
- Sampling: temperature 1.0, top_p 0.95, top_k 20, min_p 0.0, presence_penalty 0.0, repetition_penalty 1.0, reasoning_effort xhigh; thinking on, preserved
- Engine options: `config.json`; chat template: `provenance/chat_template.jinja`

## Method

The frozen requests of `bench/prompts/standard-v1` (corpus `e75eff8b9feea04f...`) were sent over loopback HTTP, streaming, one at a time, in this order: 1 warm-up (excluded), 3 repetitions of the short, 4K and 16K prompts, and the twelve sanity checks. Prompt and decode speed are the engine's own `timings`; time to first token is the client's monotonic clock from dispatch to the first nonempty reasoning, answer or tool-call delta. No request was retried. Time after the model loaded: 2 min 27 s.

## Results

| Case | Prompt tok/s | Decode tok/s | TTFT s | First answer s | Total s | Capped |
| --- | --- | --- | --- | --- | --- | --- |
| short | n/a | 99.3 (95.7-100.3) n=3 | 0.36 (0.31-36.30) n=3 | not measured | 5.7 (5.5-41.4) n=3 | 3/3 |
| prompt-4k | 2643.8 (2521.1-2668.6) n=3 | 96.3 (93.3-96.7) n=3 | 1.56 (1.54-7.09) n=3 | 4.31 (4.31-4.31) n=1 | 7.0 (6.8-12.4) n=3 | 3/3 |
| prompt-16k | 2917.3 (2906.4-2943.4) n=3 | 102.0 (90.2-103.4) n=3 | 5.63 (5.58-5.65) n=3 | not measured | 10.7 (10.5-11.3) n=3 | 3/3 |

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
- The server had answered 20 request(s) before this run.
