# Strata standard benchmark: NVIDIA GeForce RTX 5070 Ti

Protocol `strata-qwen38-thinking-v1-draft.1` (draft), run `20261210T124516Z-7c4185bb`, started 2026-12-10T12:45:16Z. **Status: complete.**

Written by `strata bench run`. The machine-readable result is [results.json](results.json); every request, its raw usage and timings and the client event offsets are in [outputs.jsonl](outputs.jsonl).

## Hardware and software

- GPU: NVIDIA GeForce RTX 5070 Ti (15.9 GiB dedicated)
- CPU: AMD Ryzen 9 9950X 16-Core Processor; RAM: 61.7 GiB
- Storage of the model files: ssd Samsung SSD 990 EVO Plus 2TB (nvme)
- OS: Windows 10.0.26300; drivers: gpu-driver 621.47; runtime: cuda 13.5
- Strata commit: `3f72fa282604d2405e00a73c928c5076bc0c0df0`; engine 0.1.77; source build
- Background work: Windows desktop on the iGPU; voice off; Cline queue paused

## Model and configuration

- Model: qwen4-35b-a3b-ud-iq4_xs; quantization GSQ-RCO-IQ3_XXS; revision not measured; source revision not measured
- Files: `trunk40-GSQ-RCO-IQ3_XXS.gguf` `9d64929a3823271c...`
- Track: **custom** (Strata 0.2.29, q4_lite engine 0.1.77, Windows 11. Qwen4-35B-A3B ISTA GSQ-RCO-IQ3_XXS GGUF as trunk view (qwen4_split_gguf.py) + pack (iq_pack.py --compat-bf16), engram/PLE shard 2 of UD-Q4_K_XL; 9,068 expert slots per card (89 %). TWO replicas, one engine per RTX 5070 Ti, one port. --expert-cache auto --resident-experts --expert-profile (uniform 40x256) --prefill auto --kv int8 --max-context 262144 --vram-reserve-mib 200 --prompt-cache-tail --prompt-cache-every 4096 --adapt-async 1 --kv-resident 20480 --ple-io mmap --conversation-cache-mib 3072, pool cores split per replica. MTP drafter: Qwen rev e45bb952 (mtp-rt-1207), spec 4, latin draft-vocab subset (62,102 tokens). Effort xhigh. Env STRATA_EXCHANGE_ROTATE=1, STRATA_ROUTE_TAIL_SKIP=0.)
- Context 262144 tokens; server capacity 2 slot(s)
- Sampling: temperature 1.0, top_p 0.95, top_k 20, min_p 0.0, presence_penalty 0.0, repetition_penalty 1.0, reasoning_effort xhigh; thinking on, preserved
- Engine options: `config.json`; chat template: `provenance/chat_template.jinja`

## Method

The frozen requests of `bench/prompts/standard-v1` (corpus `e75eff8b9feea04f...`) were sent over loopback HTTP, streaming, one at a time, in this order: 1 warm-up (excluded), 3 repetitions of the short, 4K and 16K prompts, and the twelve sanity checks. Prompt and decode speed are the engine's own `timings`; time to first token is the client's monotonic clock from dispatch to the first nonempty reasoning, answer or tool-call delta. No request was retried. Time after the model loaded: 0 min 36 s.

## Results

| Case | Prompt tok/s | Decode tok/s | TTFT s | First answer s | Total s | Capped |
| --- | --- | --- | --- | --- | --- | --- |
| short | n/a | 300.8 (290.8-302.6) n=3 | 0.28 (0.20-0.31) n=3 | not measured | 2.0 (2.0-2.0) n=3 | 3/3 |
| prompt-4k | 6479.6 (5646.8-6501.4) n=3 | 306.4 (300.3-312.3) n=3 | 0.67 (0.62-0.73) n=3 | not measured | 2.3 (2.3-2.4) n=3 | 3/3 |
| prompt-16k | 7406.5 (7297.1-7431.1) n=3 | 309.3 (260.7-313.5) n=3 | 2.23 (2.23-2.28) n=3 | not measured | 3.9 (3.9-4.2) n=3 | 3/3 |

Cells are median (min-max) n=samples. Short is a prompt of about 80 tokens: its prompt rate is dominated by the fixed cost of a request, so it is not shown; read prompt speed from prompt-4k and prompt-16k. Capped = requests that reached the 512-token cap, reasoning and answer together. A capped request's total time is the time to the cap, not to an answer, and it has no first-answer time when it was still reasoning.

| Phase | Planned | Completed | Truncated | Failed | Skipped |
| --- | ---: | ---: | ---: | ---: | ---: |
| warmup | 1 | 0 | 1 | 0 | 0 |
| performance | 9 | 0 | 9 | 0 | 0 |
| sanity | 12 | 12 | 0 | 0 | 0 |
| concurrency | 12 | 0 | 12 | 0 | 0 |

Sanity checks: **9 of 12**.

| Case | Result | Reason |
| --- | --- | --- |
| I1 | pass | the expected JSON value |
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

Concurrency rounds (four requests released together):

| Round | Wall s | Output tokens | Aggregate tok/s | Failed |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 3.828 | 2048 | 535.005225 | 0 |
| 2 | 3.828 | 2048 | 535.005225 | 0 |
| 3 | 3.422 | 2048 | 598.480421 | 0 |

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
