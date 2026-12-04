# Strata standard benchmark: Tesla V100-PCIE-32GB

Protocol `strata-qwen38-thinking-v1-draft.1` (draft), run `20261130T125320Z-900e16d5`, started 2026-11-30T12:53:20Z. **Status: complete.**

Written by `strata bench run`. The machine-readable result is [results.json](results.json); every request, its raw usage and timings and the client event offsets are in [outputs.jsonl](outputs.jsonl).

## Hardware and software

- GPU: Tesla V100-PCIE-32GB (32.0 GiB dedicated)
- CPU: AMD Ryzen 7 5800X3D 8-Core Processor; RAM: 125.7 GiB
- Storage of the model files: not measured
- OS: Ubuntu 24.04.5 LTS 7.0.0-44-generic; drivers: gpu-driver 580.178.04; runtime: cuda 13.0
- Strata commit: `8db8753d55850a1e36cf61db19faf8f08fa90f30`; engine 0.1.70; release build
- Background work: none (dedicated inference machine)
- Host OS, model storage and PCI Express: see [host-environment.md](host-environment.md) (measured on the host after the run; the runner recorded only the container).

## Model and configuration

- Model: qwen3.8-flash-next-iq3_xxs; quantization IQ3_XXS; revision not measured; source revision not measured
- Files: `Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf` `219ea929900dfa9e...`; `Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00002-of-00002.gguf` `316b46f3a2dbd68c...`
- Track: **custom** (Tesla V100-PCIE-32GB sm_70 (Volta), cuda12 container strata:git8db8753d, context 262000, kv int8, vision cpu, GPUS=1, Ryzen 7 5800X3D (AVX2, no AVX-512), 125GB RAM, tune skip, no STRATA_SM70_TABLE opt-in)
- Context 262000 tokens; server capacity 1 slot(s)
- Sampling: temperature 1.0, top_p 0.95, top_k 20, min_p 0.0, presence_penalty 0.0, repetition_penalty 1.0, reasoning_effort xhigh; thinking on, preserved
- Engine options: `config.json`; chat template: `provenance/chat_template.jinja`

## Method

The frozen requests of `bench/prompts/standard-v1` (corpus `e75eff8b9feea04f...`) were sent over loopback HTTP, streaming, one at a time, in this order: 1 warm-up (excluded), 3 repetitions of the short, 4K and 16K prompts, and the twelve sanity checks. Prompt and decode speed are the engine's own `timings`; time to first token is the client's monotonic clock from dispatch to the first nonempty reasoning, answer or tool-call delta. No request was retried. Time after the model loaded: 2 min 20 s.

## Results

| Case | Prompt tok/s | Decode tok/s | TTFT s | First answer s | Total s | Capped |
| --- | --- | --- | --- | --- | --- | --- |
| short | n/a | 92.3 (88.1-98.4) n=3 | 0.48 (0.40-0.54) n=3 | 2.76 (1.44-3.34) n=3 | 5.4 (3.9-6.0) n=3 | 1/3 |
| prompt-4k | 1324.1 (1322.2-1332.6) n=3 | 75.5 (74.6-89.8) n=3 | 3.12 (3.09-3.12) n=3 | 6.47 (6.47-6.47) n=1 | 9.9 (8.8-10.0) n=3 | 3/3 |
| prompt-16k | 1611.1 (1604.9-1627.2) n=3 | 77.4 (74.8-89.2) n=3 | 10.20 (10.10-10.24) n=3 | 14.59 (12.80-16.39) n=2 | 16.7 (16.0-17.0) n=3 | 3/3 |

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
- Excluded from speed summaries: performance-prompt-4k-r1: first_answer_s is not available for this request
- Excluded from speed summaries: performance-prompt-4k-r2: first_answer_s is not available for this request
- Prompt-prefix reuse is the shared template prefix only; the cache was not emptied between requests, and the expert cache stays warm and evolves. These are not cold-model measurements.
- Output caps include reasoning; a request that reaches its cap is `truncated` and fails its sanity check.
- The runner cannot see other programs on the machine, the repeat-stop and loop-recovery switches of the server, or the quantization repository's revision; see `missing` in results.json for every value it could not read.
- The server had answered 1 request(s) before this run.
