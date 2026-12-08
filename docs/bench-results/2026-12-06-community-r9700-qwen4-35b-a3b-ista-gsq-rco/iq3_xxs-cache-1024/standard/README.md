# Strata standard benchmark: AMD Radeon AI PRO R9700

Protocol `strata-qwen38-thinking-v1-draft.1` (draft), run `20261206T162955Z-1fa9c077`, started 2026-12-06T16:29:55Z. **Status: complete.**

Written by `strata bench run`. The machine-readable result is [results.json](results.json); every request, its raw usage and timings and the client event offsets are in [outputs.jsonl](outputs.jsonl).

## Hardware and software

- GPU: AMD Radeon AI PRO R9700 (31.9 GiB dedicated)
- CPU: AMD Ryzen 9 5950X 16-Core Processor; RAM: 60.7 GiB
- Storage of the model files: nvme CT4000T710SSD8 (nvme)
- OS: Ubuntu 26.04.1 LTS 7.0.0-42-generic; drivers: not measured; runtime: rocm 10.1.0
- Strata commit: `e52362f1951ef92824b7c60bd0746a89a3d02f5b`; engine 0.1.75.2; source build
- Background work: other programs on the same card (desktop and other applications), about 10.8-11.2 GB of VRAM

## Model and configuration

- Model: qwen4-35b-a3b-gsq-rco-iq3_xxs; quantization IQ3_XXS; revision e16ce2d2a5dd6d30fbb0b65b53b98043a484ffce; source revision not measured
- Files: `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-trunk40.gguf` `9d64929a3823271c...`
- Track: **custom** (Qwen4-35B-A3B (not the protocol's Flash-Next profile); ISTA-DASLab GSQ-RCO IQ3_XXS prepared with docs/QWEN4_35B.md (qwen4_split_gguf.py, iq_pack.py --compat-bf16, uniform 40x256 profile); engine = upstream main + the IQ2-down PR (#PR), HIP gfx1201 source build; --expert-cache 1024, 32K context, --kv fp16, --prefill 4096, --spec 2, --ple-io direct, --vram-reserve-mib 3072; one 17+25 request before the run)
- Context 32768 tokens; server capacity 1 slot(s)
- Sampling: temperature 1.0, top_p 0.95, top_k 20, min_p 0.0, presence_penalty 0.0, repetition_penalty 1.0, reasoning_effort xhigh; thinking on, preserved
- Engine options: `config.json`; chat template: `provenance/chat_template.jinja`

## Method

The frozen requests of `bench/prompts/standard-v1` (corpus `e75eff8b9feea04f...`) were sent over loopback HTTP, streaming, one at a time, in this order: 1 warm-up (excluded), 3 repetitions of the short, 4K and 16K prompts, and the twelve sanity checks. Prompt and decode speed are the engine's own `timings`; time to first token is the client's monotonic clock from dispatch to the first nonempty reasoning, answer or tool-call delta. No request was retried. Time after the model loaded: 2 min 26 s.

## Results

| Case | Prompt tok/s | Decode tok/s | TTFT s | First answer s | Total s | Capped |
| --- | --- | --- | --- | --- | --- | --- |
| short | n/a | 64.4 (62.5-66.2) n=3 | 0.63 (0.54-0.71) n=3 | not measured | 8.6 (8.4-8.7) n=3 | 3/3 |
| prompt-4k | 2064.6 (1174.5-2097.1) n=3 | 63.5 (62.9-66.0) n=3 | 1.99 (1.96-3.49) n=3 | not measured | 10.1 (9.7-11.5) n=3 | 3/3 |
| prompt-16k | 2137.0 (1262.3-2142.9) n=3 | 65.8 (65.1-66.1) n=3 | 7.69 (7.66-12.99) n=3 | not measured | 15.5 (15.4-20.7) n=3 | 3/3 |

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
| I3 | fail | the answer is not one strict JSON value (Expecting value: line 1 column 1 (char 0)) |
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
- The server had answered 1 request(s) before this run.
