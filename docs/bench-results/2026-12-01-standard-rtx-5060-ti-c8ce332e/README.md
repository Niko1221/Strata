# Strata standard benchmark: NVIDIA GeForce RTX 5060 Ti

Protocol `strata-qwen38-thinking-v1-draft.1` (draft), run `20261201T013739Z-c8ce332e`, started 2026-12-01T01:37:39Z. **Status: complete.**

Written by `strata bench run`. The machine-readable result is [results.json](results.json); every request, its raw usage and timings and the client event offsets are in [outputs.jsonl](outputs.jsonl).

## Hardware and software

- GPU: NVIDIA GeForce RTX 5060 Ti (15.9 GiB dedicated)
- CPU: AMD Ryzen 9 9950X 16-Core Processor; RAM: 63.7 GiB
- Storage of the model files: ssd Lexar SSD NM790 1TB (nvme)
- OS: Windows 10.0.26300; drivers: gpu-driver 621.40; runtime: cuda 13.5
- Strata commit: `4560d03793482ef367294cfbd86a4df8d5679e72`; engine 0.1.70; release build
- Background work: opencode serve (idle)

## Model and configuration

- Model: qwen3.8-flash-next-iq3_s; quantization IQ3_S; revision not measured; source revision not measured
- Files: `Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf` `4c1eb2ceb4915e11...`; `Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00002-of-00002.gguf` `316b46f3a2dbd68c...`; `draft_vocab_latin.bin` `0b4d93fe2ef9b519...`; `expert-profile.bin` `8f59b4aa8873209d...`; `qwen3.8-flash-next-dflash2.q4_0.pack` `cda40d62d0eb8f37...`
- Track: **custom** (Strata 0.1.70 Windows release, saved preset 'IQ3_S 128K' (profile launch-iq3_s-128k) with setup-generated settings; engine started by the benchmark runner. Custom because the GPU is overclocked: ASUS TUF RTX 5060 Ti 16 GB, set with ASUS GPU Tweak III (app closed during the run; offsets stay applied, checked under load just before): memory 31000 MHz effective (+3000 over 28000; nvidia-smi reports 15300 MHz = 30.6 Gbps under load vs 13801 MHz stock), GPU boost clock +75 MHz, power limit 180 W (100%), no voltage change. Validated 30 min with no Xid errors, max 68 C.)
- Context 131072 tokens; server capacity 1 slot(s)
- Sampling: temperature 1.0, top_p 0.95, top_k 20, min_p 0.0, presence_penalty 0.0, repetition_penalty 1.0, reasoning_effort xhigh; thinking on, preserved
- Engine options: `config.json`; chat template: `provenance/chat_template.jinja`

## Method

The frozen requests of `bench/prompts/standard-v1` (corpus `e75eff8b9feea04f...`) were sent over loopback HTTP, streaming, one at a time, in this order: 1 warm-up (excluded), 3 repetitions of the short, 4K and 16K prompts, and the twelve sanity checks. Prompt and decode speed are the engine's own `timings`; time to first token is the client's monotonic clock from dispatch to the first nonempty reasoning, answer or tool-call delta. No request was retried. Time after the model loaded: 2 min 5 s.

## Results

| Case | Prompt tok/s | Decode tok/s | TTFT s | First answer s | Total s | Capped |
| --- | --- | --- | --- | --- | --- | --- |
| short | n/a | 83.8 (81.4-92.6) n=3 | 0.48 (0.45-0.53) n=3 | 1.66 (1.22-4.23) n=3 | 6.0 (5.1-6.8) n=3 | 2/3 |
| prompt-4k | 1809.9 (1807.6-1813.1) n=3 | 73.5 (67.1-81.3) n=3 | 2.28 (2.28-2.28) n=3 | 8.05 (5.41-8.67) n=3 | 9.2 (8.6-9.9) n=3 | 3/3 |
| prompt-16k | 2247.0 (2246.8-2249.9) n=3 | 76.1 (65.6-79.2) n=3 | 7.33 (7.33-7.33) n=3 | 11.82 (11.36-12.28) n=2 | 14.0 (13.8-15.1) n=3 | 3/3 |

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
- Prompt-prefix reuse is the shared template prefix only; the cache was not emptied between requests, and the expert cache stays warm and evolves. These are not cold-model measurements.
- Output caps include reasoning; a request that reaches its cap is `truncated` and fails its sanity check.
- The runner cannot see other programs on the machine, the repeat-stop and loop-recovery switches of the server, or the quantization repository's revision; see `missing` in results.json for every value it could not read.
- The server had answered no request before this run (a freshly loaded engine).
