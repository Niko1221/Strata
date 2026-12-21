# Strata standard benchmark: NVIDIA GeForce RTX 4070 SUPER

Protocol `strata-qwen38-thinking-v1-draft.1` (draft), run `20261221T191307Z-9c7fa0d4`, started 2026-12-21T19:13:07Z. **Status: complete.**

Written by `strata bench run`. The machine-readable result is [results.json](results.json); every request, its raw usage and timings and the client event offsets are in [outputs.jsonl](outputs.jsonl).

## Hardware and software

- GPU: NVIDIA GeForce RTX 4070 SUPER (12.0 GiB dedicated)
- CPU: AMD Ryzen 9 7950X3D 16-Core Processor; RAM: 30.7 GiB
- Storage of the model files: ssd SPCC Solid State Disk (sata)
- OS: Ubuntu 22.04.5 LTS 6.10.0-hiveos; drivers: gpu-driver 580.173.02; runtime: cuda 13.0
- Strata commit: `55396fbda17c4ef4026503047c23d23d7706afd0`; engine 0.1.84; release build
- Background work: none: the GPU miner and the CPU miners that normally run on this rig were stopped for the whole run; mining GPU profile left applied (core offset +100 MHz, core clock lock 2950 MHz, power limit 275 W, fan 80 %), memory clock lock removed (nvidia-smi -rmc)

## Model and configuration

- Model: qwen4-35b-a3b-compact; quantization Compact v3 (Qwen4-35B-A3B-Compact-v3.strata, sha256 8719b8a8062958b26345759020c6f72317ef1a1acd83df2387ca032cf226cbf7); revision strata-engine/Qwen4-35B-A3B-Strata@7075570aadec5c33168c9295521d032bc2b83c48; source revision not measured
- Files: `Compact.gguf` `f3b614c029fce1d0...`; `Qwen4-35B-A3B-PLE-Q4.gguf` `2d98fe1c307fa804...`; `profile.bin` `0e0001755c0483fa...`
- Track: **default** (Strata 0.2.36 release (control 0.1.87), setup-generated settings (install --family qwen4-35b-a3b --yes), Compact chosen by setup for this PC)
- Context 131072 tokens; server capacity 1 slot(s)
- Sampling: temperature 1.0, top_p 0.95, top_k 20, min_p 0.0, presence_penalty 0.0, repetition_penalty 1.0, reasoning_effort xhigh; thinking on, preserved
- Engine options: `config.json`; chat template: `provenance/chat_template.jinja`

## Method

The frozen requests of `bench/prompts/standard-v1` (corpus `e75eff8b9feea04f...`) were sent over loopback HTTP, streaming, one at a time, in this order: 1 warm-up (excluded), 3 repetitions of the short, 4K and 16K prompts, and the twelve sanity checks. Prompt and decode speed are the engine's own `timings`; time to first token is the client's monotonic clock from dispatch to the first nonempty reasoning, answer or tool-call delta. No request was retried. Time after the model loaded: 1 min 21 s.

## Results

| Case | Prompt tok/s | Decode tok/s | TTFT s | First answer s | Total s | Capped |
| --- | --- | --- | --- | --- | --- | --- |
| short | n/a | 121.5 (90.1-121.8) n=3 | 0.24 (0.22-0.29) n=3 | 4.27 (4.27-4.27) n=1 | 4.5 (4.4-5.9) n=3 | 3/3 |
| prompt-4k | 3369.8 (2821.8-3436.2) n=3 | 121.5 (116.3-126.1) n=3 | 1.22 (1.20-1.46) n=3 | not measured | 5.4 (5.2-5.8) n=3 | 3/3 |
| prompt-16k | 3687.6 (3662.8-3712.7) n=3 | 121.8 (112.3-123.4) n=3 | 4.46 (4.43-4.49) n=3 | not measured | 8.6 (8.6-9.0) n=3 | 3/3 |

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
- Excluded from speed summaries: performance-short-r3: first_answer_s is not available for this request
- Prompt-prefix reuse is the shared template prefix only; the cache was not emptied between requests, and the expert cache stays warm and evolves. These are not cold-model measurements.
- Output caps include reasoning; a request that reaches its cap is `truncated` and fails its sanity check.
- The runner cannot see other programs on the machine, the repeat-stop and loop-recovery switches of the server, or the quantization repository's revision; see `missing` in results.json for every value it could not read.
- The server had answered no request before this run (a freshly loaded engine).
