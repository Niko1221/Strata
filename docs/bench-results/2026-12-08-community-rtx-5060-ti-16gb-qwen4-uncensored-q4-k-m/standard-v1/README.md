# Strata standard benchmark: NVIDIA GeForce RTX 5060 Ti

Protocol `strata-qwen38-thinking-v1-draft.1` (draft), run `20261208T151456Z-cfa8d467`, started 2026-12-08T15:14:56Z. **Status: complete.**

Written by `strata bench run`. The machine-readable result is [results.json](results.json); every request, its raw usage and timings and the client event offsets are in [outputs.jsonl](outputs.jsonl).

## Hardware and software

- GPU: NVIDIA GeForce RTX 5060 Ti (15.9 GiB dedicated)
- CPU: AMD Ryzen 9 5900X 12-Core Processor; RAM: 63.9 GiB
- Storage of the model files: ssd Samsung SSD 980 500GB (nvme)
- OS: Windows 10.0.19045; drivers: gpu-driver 621.24; runtime: cuda 13.5
- Strata commit: `c6957016d3345de2c4e1c8121cbf5f11dc6e0250`; engine 0.1.77; release build
- Background work: not measured

## Model and configuration

- Model: qwen4-35b-a3b-ud-q4_k_xl; quantization Q4_K_M; revision not measured; source revision not measured
- Files: `Qwen4-35B-A3B-Uncensored-Q4_K_M-trunk40.gguf` `7f7f047ee3b9124c...`; `expert-profile-neutral.bin` `2d2b771dcf90d3a9...`; `ple-iq4nl.gguf` `a2a5adf1c916d303...`
- Track: **custom** (OpenUncensored/Qwen4-35B-A3B-Uncensored-GGUF Q4_K_M converted by hand: qwen4_split_gguf trunk40 + iq_pack --compat-bf16, PLE from the stock Unsloth IQ4_NL table (the file's own PLE is Q5_0), MTP from stock blk.40 via qwen4_mtp_rt.py; KV int8, MTP K=3, 262144 context with --kv-resident 32768)
- Context 262144 tokens; server capacity 1 slot(s)
- Sampling: temperature 1.0, top_p 0.95, top_k 20, min_p 0.0, presence_penalty 0.0, repetition_penalty 1.0, reasoning_effort xhigh; thinking on, preserved
- Engine options: `config.json`; chat template: `provenance/chat_template.jinja`

## Method

The frozen requests of `bench/prompts/standard-v1` (corpus `e75eff8b9feea04f...`) were sent over loopback HTTP, streaming, one at a time, in this order: 1 warm-up (excluded), 3 repetitions of the short, 4K and 16K prompts, and the twelve sanity checks. Prompt and decode speed are the engine's own `timings`; time to first token is the client's monotonic clock from dispatch to the first nonempty reasoning, answer or tool-call delta. No request was retried. Time after the model loaded: 1 min 22 s.

## Results

| Case | Prompt tok/s | Decode tok/s | TTFT s | First answer s | Total s | Capped |
| --- | --- | --- | --- | --- | --- | --- |
| short | n/a | 136.8 (124.7-137.3) n=3 | 0.23 (0.22-0.23) n=3 | not measured | 4.0 (4.0-4.3) n=3 | 3/3 |
| prompt-4k | 2617.9 (2579.2-2647.4) n=3 | 127.7 (124.0-147.3) n=3 | 1.58 (1.56-1.61) n=3 | not measured | 5.6 (5.1-5.7) n=3 | 3/3 |
| prompt-16k | 2725.1 (2674.8-2749.9) n=3 | 129.7 (125.9-140.6) n=3 | 6.03 (5.98-6.16) n=3 | not measured | 9.9 (9.8-10.1) n=3 | 3/3 |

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
| I3 | fail | the answer is not one strict JSON value (Expecting value: line 1 column 1 (char 0)) |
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
- Excluded from speed summaries: performance-prompt-4k-r2: first_answer_s is not available for this request
- Excluded from speed summaries: performance-prompt-4k-r3: first_answer_s is not available for this request
- Excluded from speed summaries: performance-short-r1: first_answer_s is not available for this request
- Excluded from speed summaries: performance-short-r2: first_answer_s is not available for this request
- Excluded from speed summaries: performance-short-r3: first_answer_s is not available for this request
- Prompt-prefix reuse is the shared template prefix only; the cache was not emptied between requests, and the expert cache stays warm and evolves. These are not cold-model measurements.
- Output caps include reasoning; a request that reaches its cap is `truncated` and fails its sanity check.
- The runner cannot see other programs on the machine, the repeat-stop and loop-recovery switches of the server, or the quantization repository's revision; see `missing` in results.json for every value it could not read.
- The server had answered no request before this run (a freshly loaded engine).
