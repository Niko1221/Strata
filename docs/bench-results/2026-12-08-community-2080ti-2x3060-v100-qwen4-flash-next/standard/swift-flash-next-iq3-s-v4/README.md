# Strata standard benchmark: NVIDIA GeForce RTX 2080 Ti, NVIDIA GeForce RTX 3060, NVIDIA GeForce RTX 3060, Tesla V100-PCIE-16GB

Protocol `strata-qwen38-thinking-v1-draft.1` (draft), run `20261211T150950Z-23852c68`, started 2026-12-11T15:09:50Z. **Status: complete.**

Written by `strata bench run`. The machine-readable result is [results.json](results.json); every request, its raw usage and timings and the client event offsets are in [outputs.jsonl](outputs.jsonl).

## Hardware and software

- GPU: NVIDIA GeForce RTX 2080 Ti; NVIDIA GeForce RTX 3060; NVIDIA GeForce RTX 3060; Tesla V100-PCIE-16GB
- CPU: Intel(R) Xeon(R) W-2150B CPU @ 3.00GHz; RAM: 188.4 GiB
- Storage of the model files: not measured
- OS: <user> 24.04.5 LTS 6.8.0-151-generic; drivers: not measured; runtime: not measured
- Strata commit: `117c554a849ee34b46be7055de552d32fb1aa2b1`; engine 0.1.74.2; release build
- Background work: gemma-p100: llama.cpp server (ghcr.io/ggml-org/llama.cpp:server-cuda12-b12843) on the two Tesla P100s (GPUs 2 and 3), a separate model, idle unless used; Strata's picture reader (strata-vision) idle on a Tesla P100 (GPU 2); no image requests; open-webui, idle web app that polls the model list; p100-fan-control.service (USB fan controller for the P100 blowers); nvidia-persistenced; cpu-performance.service: CPU governor performance on all 20 threads; sysstat collection; an OpenCode plugin polling GET /health every 5 s

## Model and configuration

- Model: Swift-IQ3-S; quantization IQ3_S; revision unknown: files from a ukisai Swift repo that is no longer public; shard sha256 9cdb79ad99ef066064628f13b67ace8ef077d02d9d3848a53b11d5c3cbe94332 / 04e1f010edbeacbce3a8948abf0044e858d73a37fc74a0e58abeeff98cbe4f0f; source revision not measured
- Files: `Swift-Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf` `9cdb79ad99ef0660...`; `Swift-Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00002-of-00002.gguf` `04e1f010edbeacbc...`
- Track: **custom** (Strata v0.2.27 (117c554a8) built from source with tools/docker/Dockerfile.src on CUDA 12.9.1 for 60;70;75;86 (+ RTX 2080 Ti/3060/3060/V100 4-card layer split on PCIe Gen3 x8). Tuned profile, not setup-generated; the run config is in the PR's config/ folder. Stock image. Profile swift-iq3-agent-v4: 3 slots x 262,144, split 12,25,34, --pipeline-windows 2, --spec 3, --prefill auto --prefill-pipe 12288, --kv int8 --kv-resident 20480, --adapt-*; env STRATA_PW_WITH_BATCH=1 STRATA_PIPELINE_HIT_MIN=0 STRATA_EXP_MODE=8.)
- Context 262144 tokens; server capacity 3 slot(s)
- Sampling: temperature 1.0, top_p 0.95, top_k 20, min_p 0.0, presence_penalty 0.0, repetition_penalty 1.0, reasoning_effort xhigh; thinking on, preserved
- Engine options: `config.json`; chat template: `provenance/chat_template.jinja`

## Method

The frozen requests of `bench/prompts/standard-v1` (corpus `e75eff8b9feea04f...`) were sent over loopback HTTP, streaming, one at a time, in this order: 1 warm-up (excluded), 3 repetitions of the short, 4K and 16K prompts, and the twelve sanity checks. Prompt and decode speed are the engine's own `timings`; time to first token is the client's monotonic clock from dispatch to the first nonempty reasoning, answer or tool-call delta. No request was retried. Time after the model loaded: 2 min 43 s.

## Results

| Case | Prompt tok/s | Decode tok/s | TTFT s | First answer s | Total s | Capped |
| --- | --- | --- | --- | --- | --- | --- |
| short | n/a | 87.0 (83.8-87.2) n=3 | 0.99 (0.79-1.02) n=3 | 1.94 (1.65-1.98) n=3 | 4.5 (4.2-5.1) n=3 | 0/3 |
| prompt-4k | 684.2 (682.1-684.3) n=3 | 77.0 (76.7-86.6) n=3 | 6.01 (6.01-6.03) n=3 | 11.96 (8.31-12.05) n=3 | 12.6 (10.6-12.7) n=3 | 2/3 |
| prompt-16k | 1425.8 (1425.5-1426.1) n=3 | 77.9 (75.1-88.3) n=3 | 11.53 (11.53-11.53) n=3 | 16.26 (14.50-17.88) n=3 | 18.1 (17.3-18.3) n=3 | 3/3 |

Cells are median (min-max) n=samples. Short is a prompt of about 80 tokens: its prompt rate is dominated by the fixed cost of a request, so it is not shown; read prompt speed from prompt-4k and prompt-16k. Capped = requests that reached the 512-token cap, reasoning and answer together. A capped request's total time is the time to the cap, not to an answer, and it has no first-answer time when it was still reasoning.

| Phase | Planned | Completed | Truncated | Failed | Skipped |
| --- | ---: | ---: | ---: | ---: | ---: |
| warmup | 1 | 0 | 1 | 0 | 0 |
| performance | 9 | 4 | 5 | 0 | 0 |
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
- Prompt-prefix reuse is the shared template prefix only; the cache was not emptied between requests, and the expert cache stays warm and evolves. These are not cold-model measurements.
- Output caps include reasoning; a request that reaches its cap is `truncated` and fails its sanity check.
- The runner cannot see other programs on the machine, the repeat-stop and loop-recovery switches of the server, or the quantization repository's revision; see `missing` in results.json for every value it could not read.
- The server had answered no request before this run (a freshly loaded engine).
