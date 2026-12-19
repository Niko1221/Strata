# Strata standard benchmark: NVIDIA GeForce RTX 5090

Protocol `strata-qwen38-thinking-v1-draft.1` (draft), run `20261208T145922Z-64c7bae0`, started 2026-12-08T14:59:22Z. **Status: complete.**

Written by `strata bench run`. The machine-readable result is [results.json](results.json); every request, its raw usage and timings and the client event offsets are in [outputs.jsonl](outputs.jsonl).

## Hardware and software

- GPU: NVIDIA GeForce RTX 5090 (31.8 GiB dedicated)
- CPU: Intel(R) Core(TM) Ultra 9 285K; RAM: 60.9 GiB
- Storage of the model files: nvme KINGSTON SNV3S4000G (nvme)
- OS: Ubuntu 26.04.1 LTS 7.0.0-43-generic; drivers: gpu-driver 595.99.02; runtime: cuda 13.2
- Strata commit: `3f72fa282604d2405e00a73c928c5076bc0c0df0`; engine 0.1.77; source build
- Background work: not measured

## Model and configuration

- Model: qwen4-35b-a3b; quantization IQ4; revision not measured; source revision not measured
- Files: `qwen4-iq4-trunk40.gguf` `2d1d1cd54a2020ad...`
- Track: **custom** (no notes given by the operator)
- Context 1048576 tokens; server capacity 1 slot(s)
- Sampling: temperature 1.0, top_p 0.95, top_k 20, min_p 0.0, presence_penalty 0.0, repetition_penalty 1.0, reasoning_effort xhigh; thinking on, preserved
- Engine options: `config.json`; chat template: `provenance/chat_template.jinja`

## Method

The frozen requests of `bench/prompts/standard-v1` (corpus `e75eff8b9feea04f...`) were sent over loopback HTTP, streaming, one at a time, in this order: 1 warm-up (excluded), 3 repetitions of the short, 4K and 16K prompts, and the twelve sanity checks. Prompt and decode speed are the engine's own `timings`; time to first token is the client's monotonic clock from dispatch to the first nonempty reasoning, answer or tool-call delta. No request was retried. Time after the model loaded: 0 min 26 s.

## Results

| Case | Prompt tok/s | Decode tok/s | TTFT s | First answer s | Total s | Capped |
| --- | --- | --- | --- | --- | --- | --- |
| short | n/a | 450.3 (441.8-464.7) n=3 | 0.16 (0.11-0.16) n=3 | not measured | 1.3 (1.2-1.3) n=3 | 3/3 |
| prompt-4k | 8183.6 (7911.2-8277.0) n=3 | 388.7 (388.2-392.3) n=3 | 0.52 (0.51-0.53) n=3 | 1.77 (1.77-1.77) n=1 | 1.8 (1.8-1.8) n=3 | 3/3 |
| prompt-16k | 9062.6 (9021.6-9130.9) n=3 | 382.7 (378.8-444.6) n=3 | 1.83 (1.81-1.83) n=3 | not measured | 3.2 (3.0-3.2) n=3 | 3/3 |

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
- Excluded from speed summaries: performance-prompt-4k-r2: first_answer_s is not available for this request
- Excluded from speed summaries: performance-prompt-4k-r3: first_answer_s is not available for this request
- Excluded from speed summaries: performance-short-r1: first_answer_s is not available for this request
- Excluded from speed summaries: performance-short-r2: first_answer_s is not available for this request
- Excluded from speed summaries: performance-short-r3: first_answer_s is not available for this request
- Prompt-prefix reuse is the shared template prefix only; the cache was not emptied between requests, and the expert cache stays warm and evolves. These are not cold-model measurements.
- Output caps include reasoning; a request that reaches its cap is `truncated` and fails its sanity check.
- The runner cannot see other programs on the machine, the repeat-stop and loop-recovery switches of the server, or the quantization repository's revision; see `missing` in results.json for every value it could not read.
- The server had answered no request before this run (a freshly loaded engine).

## Operator configuration (appended after the run, 2026-12-08)

- Engine: q4-lite **0.1.77** from the Linux release asset `strata-q4-lite-0.1.77-linux-x86_64-cuda-cuda13.tar.gz` (sha256 `d1581250…`, BUILD.json archs `75;86;89;120`, CUDA 13). The runner reports "source build" because BUILD.json lists `source: tools/packaging/build_cuda_linux.sh`; this is the release package, not a local build.
- Server config: see `server-config.sanitized.json` (api_key removed): pack-trunk40-iq4 + native `qwen4-iq4-trunk40.gguf` + PLE UD-IQ4_XS shard in RAM (`--ple-io ram`), `--kv int8`, `--kv-resident 20480`, `--expert-cache 10240` (all experts resident), `--max-context 1048576`, `--prefill 1024`, `--spec 3`, `--spec-min-p 0.5`, MTP draft `rt-q4_0-dvocab`, `--vision` (strata-vision sidecar 0.1.77, mmproj-F16), conversation cache 12800 MiB.
- Sanity I2/R4 (strict JSON): with thinking on and temperature 1.0 the model wrapped JSON in prose; tool_call passed 4/4. Reported as measured, nothing re-run.
- Context for other Qwen4 results: issue #8521 (UD-Q4_K_XL, engine 0.1.74, greedy) measured 9,282/10,985 tok/s at 4K/16K; this run (IQ4 trunk40, 0.1.77, temp 1.0) measured 8,184/9,063 tok/s = 88%/82% of that. Decode is in the same band (450 short / 383-389 long-prompt vs 380 chat).
