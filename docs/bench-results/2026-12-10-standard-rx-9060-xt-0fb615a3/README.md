# Strata standard benchmark: AMD Radeon RX 9060 XT

Protocol `strata-qwen38-thinking-v1-draft.1` (draft), run `20261210T094930Z-0fb615a3`, started 2026-12-10T09:49:30Z. **Status: complete.**

Written by `strata bench run`. The machine-readable result is [results.json](results.json); every request, its raw usage and timings and the client event offsets are in [outputs.jsonl](outputs.jsonl).

## Hardware and software

- GPU: AMD Radeon RX 9060 XT (15.9 GiB dedicated)
- CPU: AMD Ryzen 7 5700X 8-Core Processor; RAM: 95.9 GiB
- Storage of the model files: ssd INTEL SSDPEKNU010TZ (nvme)
- OS: Windows 10.0.26300; drivers: gpu-driver 32.0.31035.1003; runtime: not measured
- Strata commit: `d0974216df54da94e980d64c046f3c1e2699414b`; engine 0.1.78; release build
- Background work: Steam (idle); Claude desktop app

## Model and configuration

- Model: qwen3.8-flash-next-iq3_s; quantization IQ3_S; revision not measured; source revision not measured
- Files: `Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf` `4c1eb2ceb4915e11...`; `Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00002-of-00002.gguf` `316b46f3a2dbd68c...`; `draft_vocab.bin` `b1e1d3a7a9e4bf86...`; `expert-profile.bin` `8f59b4aa8873209d...`; `qwen3.8-flash-next-dflash2.q4_0-selq4.pack` `4a42b98220ea7880...`
- Track: **custom** (Engine built from main 7db50583b (0.1.78) plus 6 local commits, among them the gfx1200 DFlash2 table of PR #9194; TheRock ROCm 10.2.0a20260930. Settings changed from the default run: STRATA_ADAPT_FETCH=1, STRATA_HIP_WMMA=1, STRATA_ROUTE_TAIL_SKIP=7, STRATA_PF_GEMM=1, STRATA_PF_FUSED=1, STRATA_PF_FUSED_Q50=1, STRATA_VERIFY_ASYNC_LAUNCH=1, STRATA_RAM_KEEP_GIB=6 (default run: 8), --vram-reserve-mib 1024, tuned DFlash2 drafter (q4_0-selq4). HIP_VISIBLE_DEVICES=0 hides an RX 6400 that drives the display.)
- Context 131072 tokens; server capacity 1 slot(s)
- Sampling: temperature 1.0, top_p 0.95, top_k 20, min_p 0.0, presence_penalty 0.0, repetition_penalty 1.0, reasoning_effort xhigh; thinking on, preserved
- Engine options: `config.json`; chat template: `provenance/chat_template.jinja`

## Method

The frozen requests of `bench/prompts/standard-v1` (corpus `e75eff8b9feea04f...`) were sent over loopback HTTP, streaming, one at a time, in this order: 1 warm-up (excluded), 3 repetitions of the short, 4K and 16K prompts, and the twelve sanity checks. Prompt and decode speed are the engine's own `timings`; time to first token is the client's monotonic clock from dispatch to the first nonempty reasoning, answer or tool-call delta. No request was retried. Time after the model loaded: 3 min 42 s.

## Results

| Case | Prompt tok/s | Decode tok/s | TTFT s | First answer s | Total s | Capped |
| --- | --- | --- | --- | --- | --- | --- |
| short | n/a | 47.6 (44.8-54.2) n=3 | 1.11 (0.94-1.27) n=3 | 3.81 (2.80-6.42) n=3 | 10.4 (8.8-10.6) n=3 | 1/3 |
| prompt-4k | 967.2 (964.0-982.0) n=3 | 44.3 (42.6-45.7) n=3 | 4.26 (4.20-4.27) n=3 | 12.69 (10.44-15.05) n=3 | 15.8 (15.4-16.3) n=3 | 3/3 |
| prompt-16k | 1221.7 (1201.9-1222.9) n=3 | 45.5 (43.7-47.4) n=3 | 13.45 (13.44-13.66) n=3 | 21.72 (19.30-24.14) n=2 | 24.7 (24.2-25.4) n=3 | 3/3 |

Cells are median (min-max) n=samples. Short is a prompt of about 80 tokens: its prompt rate is dominated by the fixed cost of a request, so it is not shown; read prompt speed from prompt-4k and prompt-16k. Capped = requests that reached the 512-token cap, reasoning and answer together. A capped request's total time is the time to the cap, not to an answer, and it has no first-answer time when it was still reasoning.

| Phase | Planned | Completed | Truncated | Failed | Skipped |
| --- | ---: | ---: | ---: | ---: | ---: |
| warmup | 1 | 0 | 1 | 0 | 0 |
| performance | 9 | 2 | 7 | 0 | 0 |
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
- Prompt-prefix reuse is the shared template prefix only; the cache was not emptied between requests, and the expert cache stays warm and evolves. These are not cold-model measurements.
- Output caps include reasoning; a request that reaches its cap is `truncated` and fails its sanity check.
- The runner cannot see other programs on the machine, the repeat-stop and loop-recovery switches of the server, or the quantization repository's revision; see `missing` in results.json for every value it could not read.
- The server had answered no request before this run (a freshly loaded engine).
