# Strata standard benchmark: AMD Radeon

Protocol `strata-qwen38-thinking-v1-draft.1` (draft), run `20261203T132809Z-b1f44749`, started 2026-12-03T13:28:09Z. **Status: nonconforming.**

Written by `strata bench run`. The machine-readable result is [results.json](results.json); every request, its raw usage and timings and the client event offsets are in [outputs.jsonl](outputs.jsonl).

This run is not a complete standard result:

- the Strata commit is unknown (not a git checkout and no COMMIT file)

## Hardware and software

- GPU: AMD Radeon
- CPU: AMD <host> 7 5700X 8-Core Processor; RAM: 60.7 GiB
- Storage of the model files: nvme CT1000P3PSSD8 (nvme)
- OS: Ubuntu 26.04.1 LTS 7.0.0-44-generic; drivers: not measured; runtime: rocm 7.2.4
- Strata commit: `not measured`; engine 0.1.68; release build
- Background work: not measured

## Model and configuration

- Model: qwen3.8-flash-next-unsloth-ud-iq3_xxs; quantization UD-IQ3_XXS; revision f5d175de2cf7f720d45d6064019a81fcf056e986; source revision not measured
- Files: `Qwen3.8-Flash-Next-UD-IQ3_XXS-00001-of-00004.gguf` `9d5644b371ffac92...`; `Qwen3.8-Flash-Next-UD-IQ3_XXS-00002-of-00004.gguf` `aacaff3bdb9032c2...`; `Qwen3.8-Flash-Next-UD-IQ3_XXS-00003-of-00004.gguf` `ef8f14e790ab471b...`; `Qwen3.8-Flash-Next-UD-IQ3_XXS-00004-of-00004.gguf` `5de8b5dbf89409ac...`; `expert-profile.bin` `8f59b4aa8873209d...`
- Track: **custom** (Strata 0.2.24 CLI, engine 0.1.68 HIP gfx1030 local build (built from the 2af30cca checkout); tuned serving config: --prefill auto:16384 --vram-reserve-mib 250 --conversation-cache-mib 3072 --conversation-cache-slots 2 --kv int8 --kv-resident 32768 --max-context 262144, F16 prompt route + four GDN switches; NO rocBLAS tuning table: this build runs rocBLAS 5.2.0.dabb6df2b9, the shipped table is for 5.2.0.dabb6df2b98-dirty and the guard refuses it (engine log: version mismatch, default kernels run); MTP drafting --spec 4, vision on)
- Context 262144 tokens; server capacity 1 slot(s)
- Sampling: temperature 1.0, top_p 0.95, top_k 20, min_p 0.0, presence_penalty 0.0, repetition_penalty 1.0, reasoning_effort xhigh; thinking on, preserved
- Engine options: `config.json`; chat template: `provenance/chat_template.jinja`

## Method

The frozen requests of `bench/prompts/standard-v1` (corpus `e75eff8b9feea04f...`) were sent over loopback HTTP, streaming, one at a time, in this order: 1 warm-up (excluded), 3 repetitions of the short, 4K and 16K prompts, and the twelve sanity checks. Prompt and decode speed are the engine's own `timings`; time to first token is the client's monotonic clock from dispatch to the first nonempty reasoning, answer or tool-call delta. No request was retried. Time after the model loaded: 4 min 10 s.

## Results

| Case | Prompt tok/s | Decode tok/s | TTFT s | First answer s | Total s | Capped |
| --- | --- | --- | --- | --- | --- | --- |
| short | n/a | 46.5 (46.1-46.9) n=3 | 1.09 (1.01-1.09) n=3 | 4.38 (2.81-5.57) n=3 | 9.5 (7.7-12.0) n=3 | 1/3 |
| prompt-4k | 834.9 (833.6-835.8) n=3 | 46.3 (43.4-47.9) n=3 | 4.94 (4.94-4.95) n=3 | 10.19 (9.93-14.40) n=3 | 16.0 (15.6-16.7) n=3 | 3/3 |
| prompt-16k | 1143.6 (1142.8-1144.7) n=3 | 42.1 (40.6-42.7) n=3 | 14.37 (14.36-14.39) n=3 | 23.45 (23.45-23.45) n=1 | 26.5 (26.3-27.0) n=3 | 3/3 |

Cells are median (min-max) n=samples. Short is a prompt of about 80 tokens: its prompt rate is dominated by the fixed cost of a request, so it is not shown; read prompt speed from prompt-4k and prompt-16k. Capped = requests that reached the 512-token cap, reasoning and answer together. A capped request's total time is the time to the cap, not to an answer, and it has no first-answer time when it was still reasoning.

| Phase | Planned | Completed | Truncated | Failed | Skipped |
| --- | ---: | ---: | ---: | ---: | ---: |
| warmup | 1 | 0 | 1 | 0 | 0 |
| performance | 9 | 2 | 7 | 0 | 0 |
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
| T2 | fail | expected one structured tool call, got 0 |
| T3 | pass | the expected tool call |
| T4 | pass | the expected tool call |

## Failures, exclusions and limitations

- No request failed.
- Excluded from speed summaries: performance-prompt-16k-r1: first_answer_s is not available for this request
- Excluded from speed summaries: performance-prompt-16k-r2: first_answer_s is not available for this request
- Prompt-prefix reuse is the shared template prefix only; the cache was not emptied between requests, and the expert cache stays warm and evolves. These are not cold-model measurements.
- Output caps include reasoning; a request that reaches its cap is `truncated` and fails its sanity check.
- The runner cannot see other programs on the machine, the repeat-stop and loop-recovery switches of the server, or the quantization repository's revision; see `missing` in results.json for every value it could not read.
- The server had answered no request before this run (a freshly loaded engine).
