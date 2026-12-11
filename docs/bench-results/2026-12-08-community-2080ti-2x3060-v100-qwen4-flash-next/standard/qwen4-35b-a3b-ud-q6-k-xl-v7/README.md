# Strata standard benchmark: NVIDIA GeForce RTX 2080 Ti, NVIDIA GeForce RTX 3060, NVIDIA GeForce RTX 3060, Tesla V100-PCIE-16GB

Protocol `strata-qwen38-thinking-v1-draft.1` (draft), run `20261211T150221Z-d8f8ca82`, started 2026-12-11T15:02:21Z. **Status: complete.**

Written by `strata bench run`. The machine-readable result is [results.json](results.json); every request, its raw usage and timings and the client event offsets are in [outputs.jsonl](outputs.jsonl).

## Hardware and software

- GPU: NVIDIA GeForce RTX 2080 Ti; NVIDIA GeForce RTX 3060; NVIDIA GeForce RTX 3060; Tesla V100-PCIE-16GB
- CPU: Intel(R) Xeon(R) W-2150B CPU @ 3.00GHz; RAM: 188.4 GiB
- Storage of the model files: not measured
- OS: <user> 24.04.5 LTS 6.8.0-151-generic; drivers: not measured; runtime: not measured
- Strata commit: `117c554a849ee34b46be7055de552d32fb1aa2b1`; engine 0.1.74.2; release build
- Background work: gemma-p100: llama.cpp server (ghcr.io/ggml-org/llama.cpp:server-cuda12-b12843) on the two Tesla P100s (GPUs 2 and 3), a separate model, idle unless used; Strata's picture reader (strata-vision) idle on a Tesla P100 (GPU 2); no image requests; open-webui, idle web app that polls the model list; p100-fan-control.service (USB fan controller for the P100 blowers); nvidia-persistenced; cpu-performance.service: CPU governor performance on all 20 threads; sysstat collection; an OpenCode plugin polling GET /health every 5 s

## Model and configuration

- Model: Qwen4-35B-A3B-UD-Q6_K_XL; quantization UD-Q6_K_XL; revision 85a51187d937d87d799be9a10fa30732ee31432c; source revision not measured
- Files: `trunk40.gguf` `c7beaa4eb63d8280...`
- Track: **custom** (Strata v0.2.27 (117c554a8) built from source with tools/docker/Dockerfile.src on CUDA 12.9.1 for 60;70;75;86 (+ RTX 2080 Ti/3060/3060/V100 4-card layer split on PCIe Gen3 x8). Tuned profile, not setup-generated; the run config is in the PR's config/ folder. Qwen4 GGUF engine built with -DSTRATA_GEOMETRY=q4_lite (docs/QWEN4_35B.md); image local/strata:qwen4-vision-1 = stock engines plus two server Python files patched so the picture reader starts on UD-Q6_K_XL. Profile qwen4-q6-3s-agent-v7: 3 slots x 371,712, split 9,19,28, --pipeline-windows 2, --spec 2, --prefill 1536, --kv int8 --kv-resident 20480; env STRATA_PIPED_CONCURRENT=1 STRATA_PW_WITH_BATCH=1 STRATA_PIPELINE_HIT_MIN=0 STRATA_EXP_MODE=8 STRATA_ARGMAX_ROWS_SM70=1. Unsloth Qwen4-35B-A3B-GGUF UD-Q6_K_XL shard sha256 078773c0.../537fac73...)
- Context 371712 tokens; server capacity 3 slot(s)
- Sampling: temperature 1.0, top_p 0.95, top_k 20, min_p 0.0, presence_penalty 0.0, repetition_penalty 1.0, reasoning_effort xhigh; thinking on, preserved
- Engine options: `config.json`; chat template: `provenance/chat_template.jinja`

## Method

The frozen requests of `bench/prompts/standard-v1` (corpus `e75eff8b9feea04f...`) were sent over loopback HTTP, streaming, one at a time, in this order: 1 warm-up (excluded), 3 repetitions of the short, 4K and 16K prompts, and the twelve sanity checks. Prompt and decode speed are the engine's own `timings`; time to first token is the client's monotonic clock from dispatch to the first nonempty reasoning, answer or tool-call delta. No request was retried. Time after the model loaded: 1 min 11 s.

## Results

| Case | Prompt tok/s | Decode tok/s | TTFT s | First answer s | Total s | Capped |
| --- | --- | --- | --- | --- | --- | --- |
| short | n/a | 134.6 (130.4-140.3) n=3 | 0.37 (0.33-0.38) n=3 | not measured | 4.1 (4.0-4.3) n=3 | 3/3 |
| prompt-4k | 2699.1 (2677.7-2716.6) n=3 | 130.0 (129.0-140.8) n=3 | 1.52 (1.52-1.54) n=3 | not measured | 5.5 (5.1-5.5) n=3 | 3/3 |
| prompt-16k | 4518.2 (4518.0-4532.4) n=3 | 127.3 (124.4-133.2) n=3 | 3.65 (3.64-3.65) n=3 | not measured | 7.7 (7.5-7.8) n=3 | 3/3 |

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
