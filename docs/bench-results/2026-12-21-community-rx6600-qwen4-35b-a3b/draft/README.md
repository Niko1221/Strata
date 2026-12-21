# Strata standard benchmark: AMD Radeon RX 6600

Protocol `strata-qwen38-thinking-v1-draft.1` (draft), run `20261220T150909Z-a8b183aa`, started 2026-12-20T15:09:09Z. **Status: complete.**

Written by `strata bench run`. The machine-readable result is [results.json](results.json); every request, its raw usage and timings and the client event offsets are in [outputs.jsonl](outputs.jsonl).

## Hardware and software

- GPU: AMD Radeon RX 6600 (8.0 GiB dedicated)
- CPU: Intel(R) Core(TM) i7-10700K CPU @ 3.80GHz; RAM: 31.9 GiB
- Storage of the model files: ssd NVMe KINGSTON SNV2S1000G (raid)
- OS: Windows 10.0.26100; drivers: gpu-driver 32.0.21045.29003; runtime: not measured
- Strata commit: `727df1e9a0167e2ef84816f7f5ddc4d66e0dac92`; engine 0.1.85; release build
- Background work: not measured

## Model and configuration

- Model: qwen4-35b-a3b-gsq-rco-iq3_xxs; quantization IQ3_XXS; revision not measured; source revision not measured
- Files: `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf` `6c9edd5ee7913f23...`; `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00002-of-00002.gguf` `2cf77ce1e61964fd...`; `expert-profile-40x256.bin` `2d2b771dcf90d3a9...`; `trunk40-GSQ-RCO-IQ3_XXS.gguf` `9d64929a3823271c...`
- Track: **custom** (RX 6600 gfx1032 Win11 LTSC 24H2, Terminal 0.2.35 commit 727df1e, engine q4_lite 0.1.85 hip-rdna2, kv int8 ctx 32k prefill 4096 spec 3 min-p 0.5, experts via mmap (arene 18,28 GiB ne rentre pas dans 32 Go), cache auto 2157 slots/2,38 GiB, PLE table BF16, LoRA non supporte (runs sans adaptateur))
- Context 32768 tokens; server capacity 1 slot(s)
- Sampling: temperature 1.0, top_p 0.95, top_k 20, min_p 0.0, presence_penalty 0.0, repetition_penalty 1.0, reasoning_effort xhigh; thinking on, preserved
- Engine options: `config.json`; chat template: `provenance/chat_template.jinja`

## Method

The frozen requests of `bench/prompts/standard-v1` (corpus `e75eff8b9feea04f...`) were sent over loopback HTTP, streaming, one at a time, in this order: 1 warm-up (excluded), 3 repetitions of the short, 4K and 16K prompts, and the twelve sanity checks. Prompt and decode speed are the engine's own `timings`; time to first token is the client's monotonic clock from dispatch to the first nonempty reasoning, answer or tool-call delta. No request was retried. Time after the model loaded: 6 min 1 s.

## Results

| Case | Prompt tok/s | Decode tok/s | TTFT s | First answer s | Total s | Capped |
| --- | --- | --- | --- | --- | --- | --- |
| short | n/a | 36.8 (33.1-36.8) n=3 | 0.97 (0.89-1.01) n=3 | 15.33 (15.33-15.33) n=1 | 14.9 (14.8-16.4) n=3 | 3/3 |
| prompt-4k | 554.8 (538.3-557.4) n=3 | 35.6 (35.4-36.3) n=3 | 7.38 (7.34-7.61) n=3 | not measured | 21.7 (21.7-21.8) n=3 | 3/3 |
| prompt-16k | 556.0 (554.9-556.4) n=3 | 35.2 (34.6-35.8) n=3 | 29.50 (29.50-29.56) n=3 | not measured | 44.0 (43.8-44.3) n=3 | 3/3 |

Cells are median (min-max) n=samples. Short is a prompt of about 80 tokens: its prompt rate is dominated by the fixed cost of a request, so it is not shown; read prompt speed from prompt-4k and prompt-16k. Capped = requests that reached the 512-token cap, reasoning and answer together. A capped request's total time is the time to the cap, not to an answer, and it has no first-answer time when it was still reasoning.

| Phase | Planned | Completed | Truncated | Failed | Skipped |
| --- | ---: | ---: | ---: | ---: | ---: |
| warmup | 1 | 0 | 1 | 0 | 0 |
| performance | 9 | 0 | 9 | 0 | 0 |
| sanity | 12 | 12 | 0 | 0 | 0 |
| concurrency | 0 | 0 | 0 | 0 | 0 |

Sanity checks: **9 of 12**.

| Case | Result | Reason |
| --- | --- | --- |
| I1 | fail | the answer is not one strict JSON value (Expecting value: line 1 column 1 (char 0)) |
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
- Excluded from speed summaries: performance-prompt-4k-r2: first_answer_s is not available for this request
- Excluded from speed summaries: performance-prompt-4k-r3: first_answer_s is not available for this request
- Excluded from speed summaries: performance-short-r1: first_answer_s is not available for this request
- Excluded from speed summaries: performance-short-r2: first_answer_s is not available for this request
- Prompt-prefix reuse is the shared template prefix only; the cache was not emptied between requests, and the expert cache stays warm and evolves. These are not cold-model measurements.
- Output caps include reasoning; a request that reaches its cap is `truncated` and fails its sanity check.
- The runner cannot see other programs on the machine, the repeat-stop and loop-recovery switches of the server, or the quantization repository's revision; see `missing` in results.json for every value it could not read.
- The server had answered no request before this run (a freshly loaded engine).
