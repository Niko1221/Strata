# Strata standard benchmark: AMD Radeon

Protocol `strata-qwen38-thinking-v1-draft.1` (draft), run `20261204T230456Z-99babcbc`, started 2026-12-04T23:04:56Z. **Status: complete.**

Written by `strata bench run`. The machine-readable result is [results.json](results.json); every request, its raw usage and timings and the client event offsets are in [outputs.jsonl](outputs.jsonl).

## Hardware and software

- GPU: AMD Radeon
- CPU: Intel(R) Xeon(R) CPU E5-2696 v3 @ 2.30GHz; RAM: 188.8 GiB
- Storage of the model files: not measured
- OS: Ubuntu 24.04.4 LTS 6.18.29-Unraid; drivers: not measured; runtime: not measured
- Strata commit: `781d7d55abe30e99eb9394a8601f68536cf99f6c`; engine 0.1.73; release build
- Background work: not measured

## Model and configuration

- Model: qwen3.8-flash-next-unsloth-custom-qwen3-8-flash-next; quantization Qwen3.8-Flash-Next IQ2_XS (setup --model-path, custom); revision not measured; source revision not measured
- Files: `Qwen3.8-Flash-Next-IQ2_XS-00001-of-00002.gguf` `62b3e966fe3eed7c...`; `Qwen3.8-Flash-Next-IQ2_XS-00002-of-00002.gguf` `7655e21238fa10b9...`; `draft_vocab.bin` `b1e1d3a7a9e4bf86...`; `expert-profile.bin` `8f59b4aa8873209d...`; `qwen3.8-flash-next-dflash2.q4_0-selq4.pack` `4a42b98220ea7880...`
- Track: **custom** (Strata 0.2.25 release (official rx6000 engine 0.1.73); setup run config plus --vram-reserve-mib 3072 and --max-context 262144; RX 6700 XT 12 GB shared with other services)
- Context 262144 tokens; server capacity 1 slot(s)
- Sampling: temperature 1.0, top_p 0.95, top_k 20, min_p 0.0, presence_penalty 0.0, repetition_penalty 1.0, reasoning_effort xhigh; thinking on, preserved
- Engine options: `config.json`; chat template: `provenance/chat_template.jinja`

## Method

The frozen requests of `bench/prompts/standard-v1` (corpus `e75eff8b9feea04f...`) were sent over loopback HTTP, streaming, one at a time, in this order: 1 warm-up (excluded), 3 repetitions of the short, 4K and 16K prompts, and the twelve sanity checks. Prompt and decode speed are the engine's own `timings`; time to first token is the client's monotonic clock from dispatch to the first nonempty reasoning, answer or tool-call delta. No request was retried. Time after the model loaded: 7 min 27 s.

## Results

| Case | Prompt tok/s | Decode tok/s | TTFT s | First answer s | Total s | Capped |
| --- | --- | --- | --- | --- | --- | --- |
| short | n/a | 27.8 (24.8-28.0) n=3 | 2.05 (1.93-2.12) n=3 | 5.01 (4.12-10.25) n=3 | 13.6 (12.3-18.5) n=3 | 0/3 |
| prompt-4k | 471.2 (412.0-472.1) n=3 | 24.4 (24.1-25.3) n=3 | 8.77 (8.74-10.00) n=3 | 23.78 (20.12-27.43) n=2 | 29.9 (28.9-30.9) n=3 | 3/3 |
| prompt-16k | 504.0 (489.5-505.5) n=3 | 25.2 (24.5-26.6) n=3 | 32.59 (32.50-33.56) n=3 | 44.07 (41.27-46.88) n=2 | 53.3 (51.8-53.8) n=3 | 3/3 |

Cells are median (min-max) n=samples. Short is a prompt of about 80 tokens: its prompt rate is dominated by the fixed cost of a request, so it is not shown; read prompt speed from prompt-4k and prompt-16k. Capped = requests that reached the 512-token cap, reasoning and answer together. A capped request's total time is the time to the cap, not to an answer, and it has no first-answer time when it was still reasoning.

| Phase | Planned | Completed | Truncated | Failed | Skipped |
| --- | ---: | ---: | ---: | ---: | ---: |
| warmup | 1 | 0 | 1 | 0 | 0 |
| performance | 9 | 3 | 6 | 0 | 0 |
| sanity | 12 | 12 | 0 | 0 | 0 |
| concurrency | 0 | 0 | 0 | 0 | 0 |

Sanity checks: **12 of 12**.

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
| T3 | pass | the expected tool call |
| T4 | pass | the expected tool call |

## Failures, exclusions and limitations

- No request failed.
- Excluded from speed summaries: performance-prompt-16k-r2: first_answer_s is not available for this request
- Excluded from speed summaries: performance-prompt-4k-r2: first_answer_s is not available for this request
- Prompt-prefix reuse is the shared template prefix only; the cache was not emptied between requests, and the expert cache stays warm and evolves. These are not cold-model measurements.
- Output caps include reasoning; a request that reaches its cap is `truncated` and fails its sanity check.
- The runner cannot see other programs on the machine, the repeat-stop and loop-recovery switches of the server, or the quantization repository's revision; see `missing` in results.json for every value it could not read.
- The server had answered no request before this run (a freshly loaded engine).
