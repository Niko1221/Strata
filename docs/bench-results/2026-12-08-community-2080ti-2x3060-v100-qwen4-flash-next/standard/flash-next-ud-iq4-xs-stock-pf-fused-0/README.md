# Strata standard benchmark: NVIDIA GeForce RTX 2080 Ti, NVIDIA GeForce RTX 3060, NVIDIA GeForce RTX 3060, Tesla V100-PCIE-16GB

Protocol `strata-qwen38-thinking-v1-draft.1` (draft), run `20261211T151959Z-0a84f508`, started 2026-12-11T15:19:59Z. **Status: complete.**

Written by `strata bench run`. The machine-readable result is [results.json](results.json); every request, its raw usage and timings and the client event offsets are in [outputs.jsonl](outputs.jsonl).

## Hardware and software

- GPU: NVIDIA GeForce RTX 2080 Ti; NVIDIA GeForce RTX 3060; NVIDIA GeForce RTX 3060; Tesla V100-PCIE-16GB
- CPU: Intel(R) Xeon(R) W-2150B CPU @ 3.00GHz; RAM: 188.4 GiB
- Storage of the model files: not measured
- OS: <user> 24.04.5 LTS 6.8.0-151-generic; drivers: not measured; runtime: not measured
- Strata commit: `117c554a849ee34b46be7055de552d32fb1aa2b1`; engine 0.1.74.2; release build
- Background work: gemma-p100: llama.cpp server (ghcr.io/ggml-org/llama.cpp:server-cuda12-b12843) on the two Tesla P100s (GPUs 2 and 3), a separate model, idle unless used; Strata's picture reader (strata-vision) idle on a Tesla P100 (GPU 2); no image requests; open-webui, idle web app that polls the model list; p100-fan-control.service (USB fan controller for the P100 blowers); nvidia-persistenced; cpu-performance.service: CPU governor performance on all 20 threads; sysstat collection; an OpenCode plugin polling GET /health every 5 s

## Model and configuration

- Model: Qwen3.8-Flash-Next-UD-IQ4_XS; quantization UD-IQ4_XS; revision f5d175de2cf7f720d45d6064019a81fcf056e986; source revision not measured
- Files: `Qwen3.8-Flash-Next-UD-IQ4_XS-00001-of-00004.gguf` `93ff23a08e5cd750...`; `Qwen3.8-Flash-Next-UD-IQ4_XS-00002-of-00004.gguf` `13d5dc8b93d039e4...`; `Qwen3.8-Flash-Next-UD-IQ4_XS-00003-of-00004.gguf` `f6b9b5934908a204...`; `Qwen3.8-Flash-Next-UD-IQ4_XS-00004-of-00004.gguf` `5de8b5dbf89409ac...`
- Track: **custom** (Strata v0.2.27 (117c554a8) built from source with tools/docker/Dockerfile.src on CUDA 12.9.1 for 60;70;75;86 (+ RTX 2080 Ti/3060/3060/V100 4-card layer split on PCIe Gen3 x8). Tuned profile, not setup-generated; the run config is in the PR's config/ folder. Stock image, with STRATA_PF_FUSED=0 added: stock 0.2.27 stops prompt reading on this mixed split with 'the fused layout's MoE buffers are too small' (#7104). Unsloth Qwen3.8-Flash-Next-GGUF UD-IQ4_XS (4 shards, sha256 93ff23a0.../13d5dc8b.../f6b9b593.../5de8b5db...) with the repo's Q8_0 engram table (engram/Qwen3.8-Flash-Next-engram-Q8_0.gguf_file, sha256 e3d76a27...) as --ple-gguf --ple-io ram, all downloaded at revision f5d175de. 3 slots x 178,176, --pipeline-windows 2, --spec 3, --prefill auto --prefill-pipe 12288, --kv int8 --kv-resident 20480, --adapt-*, MTP /data/mtp/rt; env STRATA_PW_WITH_BATCH=1 STRATA_PIPELINE_HIT_MIN=0 STRATA_EXP_MODE=8.)
- Context 178176 tokens; server capacity 3 slot(s)
- Sampling: temperature 1.0, top_p 0.95, top_k 20, min_p 0.0, presence_penalty 0.0, repetition_penalty 1.0, reasoning_effort xhigh; thinking on, preserved
- Engine options: `config.json`; chat template: `provenance/chat_template.jinja`

## Method

The frozen requests of `bench/prompts/standard-v1` (corpus `e75eff8b9feea04f...`) were sent over loopback HTTP, streaming, one at a time, in this order: 1 warm-up (excluded), 3 repetitions of the short, 4K and 16K prompts, and the twelve sanity checks. Prompt and decode speed are the engine's own `timings`; time to first token is the client's monotonic clock from dispatch to the first nonempty reasoning, answer or tool-call delta. No request was retried. Time after the model loaded: 3 min 17 s.

## Results

| Case | Prompt tok/s | Decode tok/s | TTFT s | First answer s | Total s | Capped |
| --- | --- | --- | --- | --- | --- | --- |
| short | n/a | 81.8 (70.4-86.3) n=3 | 1.34 (0.99-1.36) n=3 | 2.44 (2.22-6.45) n=3 | 5.5 (5.0-8.2) n=3 | 1/3 |
| prompt-4k | 565.9 (565.4-566.2) n=3 | 75.5 (73.2-82.2) n=3 | 7.26 (7.26-7.27) n=3 | 11.52 (10.61-12.42) n=2 | 14.0 (13.5-14.2) n=3 | 3/3 |
| prompt-16k | 1164.8 (1162.0-1168.3) n=3 | 73.1 (67.6-88.4) n=3 | 14.11 (14.06-14.14) n=3 | 18.03 (16.70-19.36) n=2 | 21.1 (19.9-21.6) n=3 | 3/3 |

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
- Excluded from speed summaries: performance-prompt-16k-r3: first_answer_s is not available for this request
- Excluded from speed summaries: performance-prompt-4k-r2: first_answer_s is not available for this request
- Prompt-prefix reuse is the shared template prefix only; the cache was not emptied between requests, and the expert cache stays warm and evolves. These are not cold-model measurements.
- Output caps include reasoning; a request that reaches its cap is `truncated` and fails its sanity check.
- The runner cannot see other programs on the machine, the repeat-stop and loop-recovery switches of the server, or the quantization repository's revision; see `missing` in results.json for every value it could not read.
- The server had answered no request before this run (a freshly loaded engine).
