# Strata standard benchmark: NVIDIA GeForce RTX 3080

Protocol `strata-qwen38-thinking-v1-draft.1` (draft), run `20261211T022832Z-6897c827`, started 2026-12-11T02:28:32Z. **Status: complete.**

Written by `strata bench run`. The machine-readable result is [results.json](results.json); every request, its raw usage and timings and the client event offsets are in [outputs.jsonl](outputs.jsonl).

## Hardware and software

- GPU: NVIDIA GeForce RTX 3080 (10.0 GiB dedicated)
- CPU: AMD Ryzen 7 5800X3D 8-Core Processor; RAM: 62.7 GiB
- Storage of the model files: not measured
- OS: CachyOS 7.3.8-1-cachyos; drivers: gpu-driver 580.196.07; runtime: cuda 13.0
- Strata commit: `7f7dda380ce302f21439c5ad7f94d854f6048afd`; engine 0.1.76; release build
- Background work: KDE Plasma desktop logged in; Open WebUI idle on :8080; no GPU programs besides the measured engine; operator's agent gateway (bosch-gateway) stopped for the duration

## Model and configuration

- Model: qwen4-35b-a3b-ud-q4_k_xl; quantization UD-Q4_K_XL from `unsloth/Qwen4-35B-A3B-GGUF` (base model `Qwen/Qwen4-35B-A3B`); revision 252c8a4e6592fd0e6e9a603f0230eb55eddcbe5c; source revision not measured
- Files: `Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf` `df7f699db92f4950...`; `Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf` `419b93856e79a6f2...`; `expert-profile-40x256.bin` `2d2b771dcf90d3a9...`; `trunk40.gguf` `669b6a058dc58f8e...`
- Track: **custom** (Installed run config from strata install (Strata 0.2.28, build 0.1.76); one operator change: context 32768->65536 with --kv-grow. Effective launch as in config.json/engine.log: int8 KV cache, prefill 4096, vram-reserve-mib 512, MTP on (--mtp mtp-rt --spec 3 --spec-min-p 0.5), prepared 40x256 expert profile with expert-cache auto, conversation cache 12544 MiB. Run against a profile copy on port 18080 because :8080 is Open WebUI.)
- Context 65536 tokens; server capacity 1 slot(s)
- Sampling: temperature 1.0, top_p 0.95, top_k 20, min_p 0.0, presence_penalty 0.0, repetition_penalty 1.0, reasoning_effort xhigh; thinking on, preserved
- Engine options: `config.json`; chat template: `provenance/chat_template.jinja`

## Method

The frozen requests of `bench/prompts/standard-v1` (corpus `e75eff8b9feea04f...`) were sent over loopback HTTP, streaming, one at a time, in this order: 1 warm-up (excluded), 3 repetitions of the short, 4K and 16K prompts, and the twelve sanity checks. Prompt and decode speed are the engine's own `timings`; time to first token is the client's monotonic clock from dispatch to the first nonempty reasoning, answer or tool-call delta. No request was retried. Time after the model loaded: 1 min 26 s.

## Results

| Case | Prompt tok/s | Decode tok/s | TTFT s | First answer s | Total s | Capped |
| --- | --- | --- | --- | --- | --- | --- |
| short | n/a | 122.1 (120.0-122.9) n=3 | 0.41 (0.31-0.47) n=3 | not measured | 4.6 (4.6-4.6) n=3 | 3/3 |
| prompt-4k | 4213.1 (4094.3-4213.6) n=3 | 121.3 (114.9-123.3) n=3 | 0.99 (0.99-1.02) n=3 | not measured | 5.2 (5.1-5.4) n=3 | 3/3 |
| prompt-16k | 4739.0 (4714.5-4758.8) n=3 | 115.5 (111.7-118.7) n=3 | 3.48 (3.47-3.50) n=3 | not measured | 7.9 (7.8-8.1) n=3 | 3/3 |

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
