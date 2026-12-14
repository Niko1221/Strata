# Strata standard benchmark: NVIDIA GeForce RTX 4090

Protocol `strata-qwen38-thinking-v1-draft.1` (draft), run `20261214T201223Z-a34f1382`, started 2026-12-14T20:12:23Z. **Status: complete.**

Written by `strata bench run`. The machine-readable result is [results.json](results.json); every request, its raw usage and timings and the client event offsets are in [outputs.jsonl](outputs.jsonl).

## Hardware and software

- GPU: NVIDIA GeForce RTX 4090 (24.0 GiB dedicated)
- CPU: Intel(R) Core(TM) i9-14900KF; RAM: 127.8 GiB
- Storage of the model files: ssd NVMe Lexar SSD NM790 4TB (nvme)
- OS: Windows 10.0.26300; drivers: gpu-driver 621.47; runtime: cuda 13.5
- Strata commit: `c7fa60f1401f61443923d7835a6fec889772b090`; engine 0.1.79; source build
- Background work: not measured

## Model and configuration

- Model: qwen4-gsq-official; quantization IQ3_XXS (GSQ-RCO abliterated); revision not measured; source revision not measured
- Files: `qwen4-35b-a3b-gsq-iq3xxs-abl-trunk40.gguf` `d6e394a7d9f1d0d1...`
- Quantization source: `SC117/Qwen4-35B-A3B-abliterated-GSQ-RCO-GGUF` (IQ3_XXS abliterated shard 1, 15.54 GB); PLE table: Unsloth `Qwen4-35B-A3B-GGUF` UD-IQ4_XS shard 2 (IQ4_NL, 11.52 GB); the trunk GGUF and expert pack were prepared locally from the shard; drafter: `qwen4-dflash2.q8_0.pack` (RadixArk Qwen4-35B-A3B-Dflash2).
- Track: **custom** (GSQ-RCO IQ3_XXS abliterated, DFlash2, 512k-p1, engine 0.1.79, Unsloth IQ4_NL PLE reuse, kv q4_0, prefill 4096)
- Context 524288 tokens; server capacity 1 slot(s)
- Sampling: temperature 1.0, top_p 0.95, top_k 20, min_p 0.0, presence_penalty 0.0, repetition_penalty 1.0, reasoning_effort xhigh; thinking on, preserved
- Engine options: `config.json`; chat template: `provenance/chat_template.jinja`

## Method

The frozen requests of `bench/prompts/standard-v1` (corpus `e75eff8b9feea04f...`) were sent over loopback HTTP, streaming, one at a time, in this order: 1 warm-up (excluded), 3 repetitions of the short, 4K and 16K prompts, and the twelve sanity checks. Prompt and decode speed are the engine's own `timings`; time to first token is the client's monotonic clock from dispatch to the first nonempty reasoning, answer or tool-call delta. No request was retried. Time after the model loaded: 0 min 33 s.

## Results

| Case | Prompt tok/s | Decode tok/s | TTFT s | First answer s | Total s | Capped |
| --- | --- | --- | --- | --- | --- | --- |
| short | n/a | 379.6 (366.7-436.2) n=3 | 0.14 (0.10-0.17) n=3 | not measured | 1.4 (1.3-1.5) n=3 | 3/3 |
| prompt-4k | 6513.9 (6108.5-6867.2) n=3 | 308.3 (303.2-313.0) n=3 | 0.65 (0.62-0.68) n=3 | not measured | 2.3 (2.3-2.3) n=3 | 3/3 |
| prompt-16k | 7408.5 (7251.9-7544.2) n=3 | 348.1 (327.1-366.3) n=3 | 2.24 (2.20-2.28) n=3 | not measured | 3.7 (3.7-3.8) n=3 | 3/3 |

Cells are median (min-max) n=samples. Short is a prompt of about 80 tokens: its prompt rate is dominated by the fixed cost of a request, so it is not shown; read prompt speed from prompt-4k and prompt-16k. Capped = requests that reached the 512-token cap, reasoning and answer together. A capped request's total time is the time to the cap, not to an answer, and it has no first-answer time when it was still reasoning.

| Phase | Planned | Completed | Truncated | Failed | Skipped |
| --- | ---: | ---: | ---: | ---: | ---: |
| warmup | 1 | 0 | 1 | 0 | 0 |
| performance | 9 | 0 | 9 | 0 | 0 |
| sanity | 12 | 12 | 0 | 0 | 0 |
| concurrency | 0 | 0 | 0 | 0 | 0 |

Sanity checks: **10 of 12**.

| Case | Result | Reason |
| --- | --- | --- |
| I1 | pass | the expected JSON value |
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
- Excluded from speed summaries: performance-short-r3: first_answer_s is not available for this request
- Prompt-prefix reuse is the shared template prefix only; the cache was not emptied between requests, and the expert cache stays warm and evolves. These are not cold-model measurements.
- Output caps include reasoning; a request that reaches its cap is `truncated` and fails its sanity check.
- The runner cannot see other programs on the machine, the repeat-stop and loop-recovery switches of the server, or the quantization repository's revision; see `missing` in results.json for every value it could not read.
- The server had answered no request before this run (a freshly loaded engine).
