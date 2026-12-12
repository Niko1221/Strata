# Strata standard benchmark: AMD Radeon RX 7900 XTX, AMD Ryzen 9 9950X 16-Core Processor

Protocol `strata-qwen38-thinking-v1-draft.1` (draft), run `20261212T002045Z-c8729c3a`, started 2026-12-12T00:20:45Z. **Status: complete.**

Written by `strata bench run`. The machine-readable result is [results.json](results.json); every request, its raw usage and timings and the client event offsets are in [outputs.jsonl](outputs.jsonl).

## Hardware and software

- GPU: AMD Radeon RX 7900 XTX; AMD Ryzen 9 9950X 16-Core Processor
- CPU: AMD Ryzen 9 9950X 16-Core Processor; RAM: 29.2 GiB
- Storage of the model files: nvme WD_BLACK SN7100 1TB (nvme)
- OS: Ubuntu 26.04.1 LTS 7.0.0-42-generic; drivers: gpu-driver 7.0.0-42-generic; runtime: not measured
- Strata commit: `7db50583baa0cb355bcb156cd51651260c771546`; engine 0.1.78; source build
- Background work: benchmark harness telemetry sampler reading sysfs/procfs every 0.5 s (no GPU compute); desktop session idle on the CPU's iGPU (the RX 7900 XTX drives no display)

## Model and configuration

- Model: qwen3.8-flash-next; quantization UD-Q4_K_M; revision 3260a77d6f04ad2a5b227b1915b6a1d148140fad; source revision not measured
- Files: `expert-profile.bin` `2d2b771dcf90d3a9...`; `qwen4-35b-a3b-UD-Q4_K_M-00001-of-00002.gguf` `d37d19099ff3c2ee...`; `qwen4-35b-a3b-UD-Q4_K_M-00002-of-00002.gguf` `419b93856e79a6f2...`; `qwen4-35b-a3b-trunk40.gguf` `5b554d635155df5b...`
- Track: **custom** (AMD RX 7900 XTX 24 GB (gfx1100, -167 mV / 300 W), Ryzen 9 9950X, 32 GB DDR5-6000, Ubuntu 26.04 HIP source build on distro ROCm 7.1, Qwen4-35B-A3B UD-Q4_K_M, --kv int8, MTP blk40 --spec 3; arm table_off: STRATA_HIPBLASLT_TABLE=off)
- Context 262144 tokens; server capacity 1 slot(s)
- Sampling: temperature 1.0, top_p 0.95, top_k 20, min_p 0.0, presence_penalty 0.0, repetition_penalty 1.0, reasoning_effort xhigh; thinking on, preserved
- Engine options: `config.json`; chat template: `provenance/chat_template.jinja`

## Method

The frozen requests of `bench/prompts/standard-v1` (corpus `e75eff8b9feea04f...`) were sent over loopback HTTP, streaming, one at a time, in this order: 1 warm-up (excluded), 3 repetitions of the short, 4K and 16K prompts, and the twelve sanity checks. Prompt and decode speed are the engine's own `timings`; time to first token is the client's monotonic clock from dispatch to the first nonempty reasoning, answer or tool-call delta. No request was retried. Time after the model loaded: 1 min 15 s.

## Results

| Case | Prompt tok/s | Decode tok/s | TTFT s | First answer s | Total s | Capped |
| --- | --- | --- | --- | --- | --- | --- |
| short | n/a | 114.0 (112.1-131.2) n=3 | 0.27 (0.25-0.29) n=3 | not measured | 4.8 (4.2-4.8) n=3 | 3/3 |
| prompt-4k | 3955.2 (3927.7-3968.8) n=3 | 106.9 (103.6-113.4) n=3 | 1.05 (1.04-1.05) n=3 | not measured | 5.8 (5.5-6.0) n=3 | 3/3 |
| prompt-16k | 4190.6 (4179.1-4219.7) n=3 | 112.6 (105.1-114.8) n=3 | 3.93 (3.90-3.94) n=3 | not measured | 8.4 (8.4-8.8) n=3 | 3/3 |

Cells are median (min-max) n=samples. Short is a prompt of about 80 tokens: its prompt rate is dominated by the fixed cost of a request, so it is not shown; read prompt speed from prompt-4k and prompt-16k. Capped = requests that reached the 512-token cap, reasoning and answer together. A capped request's total time is the time to the cap, not to an answer, and it has no first-answer time when it was still reasoning.

| Phase | Planned | Completed | Truncated | Failed | Skipped |
| --- | ---: | ---: | ---: | ---: | ---: |
| warmup | 1 | 0 | 1 | 0 | 0 |
| performance | 9 | 0 | 9 | 0 | 0 |
| sanity | 12 | 12 | 0 | 0 | 0 |
| concurrency | 12 | 0 | 12 | 0 | 0 |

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

Concurrency rounds (four requests released together):

| Round | Wall s | Output tokens | Aggregate tok/s | Failed |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 17.337809 | 2048 | 118.123345 | 0 |
| 2 | 17.242381 | 2048 | 118.777099 | 0 |
| 3 | 17.249311 | 2048 | 118.72938 | 0 |

## Failures, exclusions and limitations

- No request failed.
- Excluded from speed summaries: concurrency-r1-c1: first_answer_s is not available for this request
- Excluded from speed summaries: concurrency-r1-c2: first_answer_s is not available for this request
- Excluded from speed summaries: concurrency-r1-c3: first_answer_s is not available for this request
- Excluded from speed summaries: concurrency-r1-c4: first_answer_s is not available for this request
- Excluded from speed summaries: concurrency-r2-c1: first_answer_s is not available for this request
- Excluded from speed summaries: concurrency-r2-c2: first_answer_s is not available for this request
- Excluded from speed summaries: concurrency-r2-c3: first_answer_s is not available for this request
- Excluded from speed summaries: concurrency-r2-c4: first_answer_s is not available for this request
- Excluded from speed summaries: concurrency-r3-c1: first_answer_s is not available for this request
- Excluded from speed summaries: concurrency-r3-c2: first_answer_s is not available for this request
- Excluded from speed summaries: concurrency-r3-c3: first_answer_s is not available for this request
- Excluded from speed summaries: concurrency-r3-c4: first_answer_s is not available for this request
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
