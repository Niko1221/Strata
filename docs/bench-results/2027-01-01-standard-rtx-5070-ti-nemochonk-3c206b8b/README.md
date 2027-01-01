# Strata standard benchmark: NVIDIA GeForce RTX 5070 Ti

Protocol `strata-qwen38-thinking-v1-draft.1` (draft), run `20270101T173019Z-3c206b8b`, started 2027-01-01T17:30:19Z. **Status: complete.**

Written by `strata bench run`. The machine-readable result is [results.json](results.json); every request, its raw usage and timings and the client event offsets are in [outputs.jsonl](outputs.jsonl).

## Hardware and software

- GPU: NVIDIA GeForce RTX 5070 Ti (15.9 GiB dedicated)
- CPU: AMD Ryzen 7 9800X3D 8-Core Processor; RAM: 31.6 GiB
- Storage of the model files: ssd SPCC M.2 PCIe SSD (nvme)
- OS: Windows 10.0.26300; drivers: gpu-driver 610.60; runtime: cuda 13.3
- Strata commit: `a79576abfedef10c67892f5d94ac46b1900213bc`; engine ncx-serve-0; source build
- Background work: ordinary Windows background processes; owner instructed to close gaming and other inference clients

## Model and configuration

- Model: nemochonk-nano-95b-iq2s; quantization GSQ-RCO-IQ2_S; revision e91443894077fb5c48c426c242fe05e277bf9137; source revision not measured
- Files: `NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ2_S.gguf` `b069ce9b8cccaf8d...`
- Track: **custom** (Strata native ncx 0.1.100; 128K context; q8_0 KV; 14 GiB VRAM and 3 GiB RAM budgets; drafting disabled; constrained placement)
- Context 131072 tokens; server capacity 1 slot(s)
- Sampling: temperature 1.0, top_p 0.95, top_k 20, min_p 0.0, presence_penalty 0.0, repetition_penalty 1.0, reasoning_effort xhigh; thinking on, preserved
- Engine options: `config.json`; chat template: `provenance/chat_template.jinja`

## Method

The frozen requests of `bench/prompts/standard-v1` (corpus `e75eff8b9feea04f...`) were sent over loopback HTTP, streaming, one at a time, in this order: 1 warm-up (excluded), 3 repetitions of the short, 4K and 16K prompts, and the twelve sanity checks. Prompt and decode speed are the engine's own `timings`; time to first token is the client's monotonic clock from dispatch to the first nonempty reasoning, answer or tool-call delta. No request was retried. Time after the model loaded: 6 min 34 s.

## Results

| Case | Prompt tok/s | Decode tok/s | TTFT s | First answer s | Total s | Capped |
| --- | --- | --- | --- | --- | --- | --- |
| short | n/a | 25.5 (24.4-26.5) n=3 | 1.61 (0.76-1.74) n=3 | not measured | 21.8 (20.0-22.6) n=3 | 3/3 |
| prompt-4k | 386.4 (310.4-399.5) n=3 | 22.8 (20.7-24.7) n=3 | 8.20 (7.91-11.23) n=3 | not measured | 32.3 (28.6-32.3) n=3 | 3/3 |
| prompt-16k | 646.0 (539.1-774.6) n=3 | 22.4 (20.7-22.8) n=3 | 19.95 (16.94-23.67) n=3 | not measured | 43.4 (38.5-44.8) n=3 | 3/3 |

Cells are median (min-max) n=samples. Short is a prompt of about 80 tokens: its prompt rate is dominated by the fixed cost of a request, so it is not shown; read prompt speed from prompt-4k and prompt-16k. Capped = requests that reached the 512-token cap, reasoning and answer together. A capped request's total time is the time to the cap, not to an answer, and it has no first-answer time when it was still reasoning.

| Phase | Planned | Completed | Truncated | Failed | Skipped |
| --- | ---: | ---: | ---: | ---: | ---: |
| warmup | 1 | 0 | 1 | 0 | 0 |
| performance | 9 | 0 | 9 | 0 | 0 |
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

## Additional provenance and limitations

This is pilot data using the documented draft runner on NemoChonk, not the original Qwen3.8 Flash-Next model profile and not approved leaderboard data. The frozen prompt sizes are defined in Qwen tokens; the actual measured counts are NemoChonk tokens and are preserved per request. The configured 131072-token window is not an actual full-context accuracy measurement.

The owner personally launched the successful run; ChatGPT (Dot) prepared the guarded local launcher and reviewed artifacts. An earlier launcher attempt was stopped before any benchmark inference due to a Windows Python PID mismatch, then Glimmer was restored and the owner launched the corrected test. No measured request was retried or omitted. The original Glimmer configuration was restored after this test.

The runner labels the server wrapper as a source build because the Python server came from the pinned source checkout; the native engine itself was the unmodified published Strata NemoChonk 0.1.100 Windows CUDA13 executable (SHA-256 947a6aa654722b2d00d6ccd9fea96449998d27dc7ba8bcb26ea32eced7799f26). See [native engine log](engine.log), [server log](server.log), and [sanitized launch configuration](provenance/owner-launch-config.json). Only machine paths/identifiers were redacted from the logs. Logs are from the successful run only. The runner-reported config retains nulls for settings that it could not observe through the live endpoint; the launch configuration gives the actual requested engine arguments. The published GGUF hash in the report equals the verified download receipt. No source-model revision was independently established.

Reviewer clarification: the nine exclusions from speed summaries concern only first_answer_s; all nine performance requests are included in the decode and applicable prompt/latency medians. The only further log redaction is the GPU UUID in the native ARCH line. Recomputed the engine.log artifact hash; no measurement or request outcome changed.
