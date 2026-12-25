# [Benchmark] RX 7900 XTX (gfx1100, Linux) / Qwen3.8-Flash-Next GSQ-RCO IQ3_S / Community — standard protocol

Protocol `strata-qwen38-thinking-v1-draft.1` (draft). **Status: complete.**

## What this report adds

The pi daily-driver workhorse under the standard protocol: Qwen3.8-Flash-Next GSQ-RCO IQ3_S (two-shard GGUF + dflash2 draft vocab + expert profile), engine `strata-engine`, 131072 ctx, int8 KV with `--kv-resident 32768`, `--spec 4`, MTP on, vision on. Medians: decode **76.2 / 69.5 / 67.8** (short / after 4K / after 16K), prefill **1490.1 / 3243.5**, sanity **12/12**. Slower than the Qwen4 rows by design (different model and engine path, vision enabled); the 4K/16K cases reached the 512-token cap so their decode figures are decode-while-reasoning, while the short cases finished naturally (0/3 capped).

Protocol `strata-qwen38-thinking-v1-draft.1` (draft), run `20261225T043022Z-a8d08e46`, started 2026-12-25T04:30:22Z. **Status: complete.**

Written by `strata bench run`. The machine-readable result is [results.json](results.json); every request, its raw usage and timings and the client event offsets are in [outputs.jsonl](outputs.jsonl).

## Hardware and software

- GPU: AMD Radeon RX 7900 XTX
- CPU: AMD Ryzen 7 9800X3D 8-Core Processor; RAM: 62.2 GiB
- Storage of the model files: not measured
- OS: EndeavourOS 7.3.9-zen1-1-zen; drivers: gpu-driver 7.3.9-zen1-1-zen; runtime: rocm 10.2.0
- Strata commit: `887a6b2f5343d7f373a581aff7ab8bf872416643`; engine 0.1.93; release build
- Background work: not measured

## Model and configuration

- Model: qwen3.8-flash-next-iq3_s; quantization IQ3_S; revision not measured; source revision not measured
- Files: `Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf` `4c1eb2ceb4915e11...`; `Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00002-of-00002.gguf` `316b46f3a2dbd68c...`; `draft_vocab.bin` `b1e1d3a7a9e4bf86...`; `expert-profile.bin` `8f59b4aa8873209d...`; `qwen3.8-flash-next-dflash2.q4_0.pack` `cda40d62d0eb8f37...`
- Track: **default** (no notes given by the operator)
- Context 131072 tokens; server capacity 1 slot(s)
- Sampling: temperature 1.0, top_p 0.95, top_k 20, min_p 0.0, presence_penalty 0.0, repetition_penalty 1.0, reasoning_effort xhigh; thinking on, preserved
- Engine options: `config.json`; chat template: `provenance/chat_template.jinja`

## Method

The frozen requests of `bench/prompts/standard-v1` (corpus `e75eff8b9feea04f...`) were sent over loopback HTTP, streaming, one at a time, in this order: 1 warm-up (excluded), 3 repetitions of the short, 4K and 16K prompts, and the twelve sanity checks. Prompt and decode speed are the engine's own `timings`; time to first token is the client's monotonic clock from dispatch to the first nonempty reasoning, answer or tool-call delta. No request was retried. Time after the model loaded: 2 min 4 s.

## Results

| Case | Prompt tok/s | Decode tok/s | TTFT s | First answer s | Total s | Capped |
| --- | --- | --- | --- | --- | --- | --- |
| short | n/a | 76.2 (72.9-81.7) n=3 | 0.58 (0.48-0.59) n=3 | 2.35 (1.94-3.60) n=3 | 6.5 (4.8-7.1) n=3 | 0/3 |
| prompt-4k | 1490.1 (987.2-1663.3) n=3 | 69.5 (67.0-76.0) n=3 | 2.77 (2.48-4.17) n=3 | 6.50 (6.50-6.50) n=1 | 9.8 (9.5-11.8) n=3 | 3/3 |
| prompt-16k | 3243.5 (2976.6-3246.7) n=3 | 67.8 (67.1-74.3) n=3 | 5.08 (5.08-5.53) n=3 | 11.51 (10.56-12.45) n=2 | 12.6 (12.4-12.7) n=3 | 3/3 |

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
- Excluded from speed summaries: performance-prompt-16k-r3: first_answer_s is not available for this request
- Excluded from speed summaries: performance-prompt-4k-r1: first_answer_s is not available for this request
- Excluded from speed summaries: performance-prompt-4k-r3: first_answer_s is not available for this request
- Prompt-prefix reuse is the shared template prefix only; the cache was not emptied between requests, and the expert cache stays warm and evolves. These are not cold-model measurements.
- Output caps include reasoning; a request that reaches its cap is `truncated` and fails its sanity check.
- The runner cannot see other programs on the machine, the repeat-stop and loop-recovery switches of the server, or the quantization repository's revision; see `missing` in results.json for every value it could not read.
- The server had answered no request before this run (a freshly loaded engine).
