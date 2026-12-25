# [Benchmark] RX 7900 XTX (gfx1100, Linux) / Qwen4-35B-A3B Unbound 1.4 UD-IQ3_XXS / Community — standard protocol

Protocol `strata-qwen38-thinking-v1-draft.1` (draft). **Status: complete.**

## What this report adds

The sibling install of the [Unbound v2.0 report](../2026-12-24-standard-gfx1100-linux-qwen4-unbound2-iq3-xxs/README.md): same trunk size (UD-IQ3_XXS Paired), same machine, same tuned config (`--kv q4_0 --kv-resident 20480 --spec 3 --batch 1 --prefill 4096 --vram-reserve-mib 4096`, 1M ctx, vision off, MTP on), 1.4 weights instead of v2.0. Medians: decode **172.2 / 153.0 / 157.5** (short / after 4K / after 16K), prefill **3198.0 / 3246.2**, sanity 11/12 (I2 = correct value inside a fence). At equal config the v2.0 weights measure 173.2 / 161.3 / 152.3 — the +7.7% the v2.0 release claims over 1.4 is inside this method's noise floor here. Every performance request reached the 512-token cap (thinking on, xhigh), so decode figures are decode-while-reasoning.

Protocol `strata-qwen38-thinking-v1-draft.1` (draft), run `20261225T042748Z-70b3fa39`, started 2026-12-25T04:27:48Z. **Status: complete.**

Written by `strata bench run`. The machine-readable result is [results.json](results.json); every request, its raw usage and timings and the client event offsets are in [outputs.jsonl](outputs.jsonl).

## Hardware and software

- GPU: AMD Radeon RX 7900 XTX
- CPU: AMD Ryzen 7 9800X3D 8-Core Processor; RAM: 62.2 GiB
- Storage of the model files: not measured
- OS: EndeavourOS 7.3.9-zen1-1-zen; drivers: gpu-driver 7.3.9-zen1-1-zen; runtime: rocm 10.2.0
- Strata commit: `887a6b2f5343d7f373a581aff7ab8bf872416643`; engine 0.1.94; release build
- Background work: not measured

## Model and configuration

- Model: qwen4-35b-a3b-custom-qwen4-unbound14; quantization UD-Q4_K_XL; revision not measured; source revision not measured
- Files: `Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf` `419b93856e79a6f2...`; `expert-profile-40x256.bin` `2d2b771dcf90d3a9...`; `trunk40-UD-IQ3_XXS.gguf` `b06615f77c2907d3...`
- Track: **default** (no notes given by the operator)
- Context 1048576 tokens; server capacity 1 slot(s)
- Sampling: temperature 1.0, top_p 0.95, top_k 20, min_p 0.0, presence_penalty 0.0, repetition_penalty 1.0, reasoning_effort xhigh; thinking on, preserved
- Engine options: `config.json`; chat template: `provenance/chat_template.jinja`

## Method

The frozen requests of `bench/prompts/standard-v1` (corpus `e75eff8b9feea04f...`) were sent over loopback HTTP, streaming, one at a time, in this order: 1 warm-up (excluded), 3 repetitions of the short, 4K and 16K prompts, and the twelve sanity checks. Prompt and decode speed are the engine's own `timings`; time to first token is the client's monotonic clock from dispatch to the first nonempty reasoning, answer or tool-call delta. No request was retried. Time after the model loaded: 1 min 6 s.

## Results

| Case | Prompt tok/s | Decode tok/s | TTFT s | First answer s | Total s | Capped |
| --- | --- | --- | --- | --- | --- | --- |
| short | n/a | 172.2 (149.3-183.2) n=3 | 0.19 (0.17-0.20) n=3 | 2.06 (2.06-2.06) n=1 | 3.2 (3.0-3.6) n=3 | 3/3 |
| prompt-4k | 3198.0 (3193.5-3205.3) n=3 | 153.0 (152.4-162.4) n=3 | 1.28 (1.28-1.28) n=3 | 3.74 (3.74-3.74) n=1 | 4.6 (4.4-4.6) n=3 | 3/3 |
| prompt-16k | 3246.2 (3234.9-3246.4) n=3 | 157.5 (148.2-167.5) n=3 | 5.06 (5.05-5.07) n=3 | 7.52 (7.52-7.52) n=1 | 8.3 (8.1-8.5) n=3 | 3/3 |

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
- Excluded from speed summaries: performance-prompt-4k-r1: first_answer_s is not available for this request
- Excluded from speed summaries: performance-prompt-4k-r2: first_answer_s is not available for this request
- Excluded from speed summaries: performance-short-r2: first_answer_s is not available for this request
- Excluded from speed summaries: performance-short-r3: first_answer_s is not available for this request
- Prompt-prefix reuse is the shared template prefix only; the cache was not emptied between requests, and the expert cache stays warm and evolves. These are not cold-model measurements.
- Output caps include reasoning; a request that reaches its cap is `truncated` and fails its sanity check.
- The runner cannot see other programs on the machine, the repeat-stop and loop-recovery switches of the server, or the quantization repository's revision; see `missing` in results.json for every value it could not read.
- The server had answered no request before this run (a freshly loaded engine).
