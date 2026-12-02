# Strata standard benchmark: Tesla V100-SXM2-16GB

Protocol `strata-qwen38-thinking-v1-draft.1` (draft), run `20261202T134424Z-cb8dc27b`, started 2026-12-02T13:44:24Z. **Status: complete.**

Written by `strata bench run`. The machine-readable result is [results.json](results.json); every request, its raw usage and timings and the client event offsets are in [outputs.jsonl](outputs.jsonl).

## Hardware and software

- GPU: Tesla V100-SXM2-16GB (16.0 GiB dedicated)
- CPU: AMD Ryzen 9 9950X 16-Core Processor; RAM: 123.1 GiB
- Storage of the model files: not measured
- OS: Ubuntu 22.04.5 LTS 7.0.0-44-generic; drivers: gpu-driver 580.178.04; runtime: cuda 13.0
- Strata commit: `03bb4f48bad58361bd44a3a5b360fa20ab0de6a8`; engine 0.1.72; release build
- Background work: 4x Tesla V100-SXM2-16GB on one PLX PEX 8748 carrier board; PCIe 3.0 x4 per card (board wiring) and an x4 uplink to the CPU (BIOS bifurcation 4x4x4x4); no NVLink use by the engine; two other models run on the same host: a 35B CPU llama.cpp bot (22 GB RAM) and ComfyUI on the RTX 3060; RAM 123 GiB, 47 GiB expert arena and 29 GiB PLE table in it

## Model and configuration

- Model: qwen3.8-flash-next-iq3_s; quantization GSQ-RCO IQ3_S (ISTA-DASLab); revision ed59f92082b1e93c0e96d60a8b11aab089b52f09; source revision not measured
- Files: `Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf` `4c1eb2ceb4915e11...`; `Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00002-of-00002.gguf` `9d0fb30cb01fbbb1...`
- Track: **custom** (v0.2.24 source build, engine 0.1.72 (CUDA 12.9, sm_70 experimental); IQ3_S resident expert arena; control vector (ESP) 1.0, layers 4-44; --prefill-pipe 1; --kv-resident 32768; --ple-io ram; --conversation-cache-mib 0; --kv k8v4; --spec 4; parallel 1)
- Context 262144 tokens; server capacity 1 slot(s)
- Sampling: temperature 1.0, top_p 0.95, top_k 20, min_p 0.0, presence_penalty 0.0, repetition_penalty 1.0, reasoning_effort xhigh; thinking on, preserved
- Engine options: `config.json`; chat template: `provenance/chat_template.jinja`

## Method

The frozen requests of `bench/prompts/standard-v1` (corpus `e75eff8b9feea04f...`) were sent over loopback HTTP, streaming, one at a time, in this order: 1 warm-up (excluded), 3 repetitions of the short, 4K and 16K prompts, and the twelve sanity checks. Prompt and decode speed are the engine's own `timings`; time to first token is the client's monotonic clock from dispatch to the first nonempty reasoning, answer or tool-call delta. No request was retried. Time after the model loaded: 3 min 41 s.

## Results

| Case | Prompt tok/s | Decode tok/s | TTFT s | First answer s | Total s | Capped |
| --- | --- | --- | --- | --- | --- | --- |
| short | n/a | 102.6 (96.3-106.1) n=3 | 0.75 (0.74-34.87) n=3 | 1.63 (1.52-35.49) n=3 | 5.5 (4.2-39.9) n=3 | 2/3 |
| prompt-4k | 788.1 (778.7-792.0) n=3 | 79.9 (78.6-86.4) n=3 | 5.21 (5.19-5.29) n=3 | 9.76 (9.76-9.76) n=1 | 11.6 (11.2-11.7) n=3 | 3/3 |
| prompt-16k | 1315.9 (1315.5-1322.1) n=3 | 83.1 (82.5-88.7) n=3 | 12.48 (12.42-12.49) n=3 | 17.18 (16.04-18.32) n=2 | 18.6 (18.2-18.6) n=3 | 3/3 |

Cells are median (min-max) n=samples. Short is a prompt of about 80 tokens: its prompt rate is dominated by the fixed cost of a request, so it is not shown; read prompt speed from prompt-4k and prompt-16k. Capped = requests that reached the 512-token cap, reasoning and answer together. A capped request's total time is the time to the cap, not to an answer, and it has no first-answer time when it was still reasoning.

| Phase | Planned | Completed | Truncated | Failed | Skipped |
| --- | ---: | ---: | ---: | ---: | ---: |
| warmup | 1 | 0 | 1 | 0 | 0 |
| performance | 9 | 1 | 8 | 0 | 0 |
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
- Excluded from speed summaries: performance-prompt-4k-r1: first_answer_s is not available for this request
- Excluded from speed summaries: performance-prompt-4k-r3: first_answer_s is not available for this request
- Prompt-prefix reuse is the shared template prefix only; the cache was not emptied between requests, and the expert cache stays warm and evolves. These are not cold-model measurements.
- Output caps include reasoning; a request that reaches its cap is `truncated` and fails its sanity check.
- The runner cannot see other programs on the machine, the repeat-stop and loop-recovery switches of the server, or the quantization repository's revision; see `missing` in results.json for every value it could not read.
- The server had answered 1 request(s) before this run.
