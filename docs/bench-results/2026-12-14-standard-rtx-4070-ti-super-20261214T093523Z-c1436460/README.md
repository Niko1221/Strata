# Strata standard benchmark: NVIDIA GeForce RTX 4070 Ti SUPER

Protocol `strata-qwen38-thinking-v1-draft.1` (draft), run `20261214T093523Z-c1436460`, started 2026-12-14T09:35:23Z. **Status: nonconforming.**

Written by `strata bench run`. The machine-readable result is [results.json](results.json); every request, its raw usage and timings and the client event offsets are in [outputs.jsonl](outputs.jsonl).

This run is not a complete standard result:

- the Strata commit is unknown (not a git checkout and no COMMIT file)

## Hardware and software

- GPU: NVIDIA GeForce RTX 4070 Ti SUPER (16.0 GiB dedicated)
- CPU: AMD Ryzen 9 5900X 12-Core Processor; RAM: 62.7 GiB
- Storage of the model files: hdd Virtual Disk (unknown)
- OS: Ubuntu 24.04.1 LTS 5.15.167.4-microsoft-standard-WSL2; drivers: gpu-driver 616.64; runtime: cuda 13.4
- Strata commit: `not measured`; engine 0.1.79; release build
- Background work: not measured

## Model and configuration

- Model: qwen4-35b-a3b-ud-q4_k_xl; quantization UD-Q4_K_XL; revision not measured; source revision not measured
- Files: `trunk40.gguf` `fb88d8838ab6d729...`
- Track: **custom** (Strata v0.2.30 CUDA 13 0.1.79 WSL2, warmed resident server, 32768 int8, prefill 4096, MTP K3 min-p 0.5, vision off)
- Context 32768 tokens; server capacity 1 slot(s)
- Sampling: temperature 1.0, top_p 0.95, top_k 20, min_p 0.0, presence_penalty 0.0, repetition_penalty 1.0, reasoning_effort xhigh; thinking on, preserved
- Engine options: `config.json`; chat template: `provenance/chat_template.jinja`

## Method

The frozen requests of `bench/prompts/standard-v1` (corpus `e75eff8b9feea04f...`) were sent over loopback HTTP, streaming, one at a time, in this order: 1 warm-up (excluded), 3 repetitions of the short, 4K and 16K prompts, and the twelve sanity checks. Prompt and decode speed are the engine's own `timings`; time to first token is the client's monotonic clock from dispatch to the first nonempty reasoning, answer or tool-call delta. No request was retried. Time after the model loaded: 1 min 15 s.

## Results

| Case | Prompt tok/s | Decode tok/s | TTFT s | First answer s | Total s | Capped |
| --- | --- | --- | --- | --- | --- | --- |
| short | n/a | 142.5 (137.5-147.4) n=3 | 0.50 (0.32-0.57) n=3 | not measured | 4.1 (3.8-4.3) n=3 | 3/3 |
| prompt-4k | 3281.1 (2983.8-3322.2) n=3 | 139.2 (126.8-143.0) n=3 | 1.26 (1.25-1.39) n=3 | not measured | 4.9 (4.8-5.4) n=3 | 3/3 |
| prompt-16k | 3706.3 (3625.7-3712.1) n=3 | 140.2 (138.8-141.8) n=3 | 4.44 (4.44-4.54) n=3 | not measured | 8.1 (8.0-8.2) n=3 | 3/3 |

Cells are median (min-max) n=samples. Short is a prompt of about 80 tokens: its prompt rate is dominated by the fixed cost of a request, so it is not shown; read prompt speed from prompt-4k and prompt-16k. Capped = requests that reached the 512-token cap, reasoning and answer together. A capped request's total time is the time to the cap, not to an answer, and it has no first-answer time when it was still reasoning.

| Phase | Planned | Completed | Truncated | Failed | Skipped |
| --- | ---: | ---: | ---: | ---: | ---: |
| warmup | 1 | 0 | 1 | 0 | 0 |
| performance | 9 | 0 | 9 | 0 | 0 |
| sanity | 12 | 12 | 0 | 0 | 0 |
| concurrency | 0 | 0 | 0 | 0 | 0 |

Sanity checks: **11 of 12**.

| Case | Result | Reason |
| --- | --- | --- |
| I1 | pass | the expected JSON value |
| I2 | fail | the answer is not one strict JSON value (Expecting value: line 1 column 1 (char 0)) |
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
- The server had answered 35 request(s) before this run.

## Reproduction notes

This is a Qwen4 custom run using the draft suite's Qwen3.8 prompts and sampling.
The server used [SC117's UD-Q4_K_XL](https://huggingface.co/SC117/Qwen4-35B-A3B-abliterated-UD-GGUF/tree/main/UD-Q4_K_XL).
The server model ID is the generic Strata ID. The two source shard SHA-256 values were
`a61b69570bf33ed81ba1b6c43e634df5c3c89bcb9ac954b3b2c5f81b2060eb7d` and
`419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4`.
The prepared trunk has its own digest in results.json. The draft layer came from
block 40 of shard 1 (native Q5_K) with the CJK vocabulary. The server used
a uniform initial expert profile and one slot.

[Launch config](launch.json) and [engine log](engine.txt) use `<lab>` for the installation directory.
The log contains startup and the 22 requests in this run, omitting intervening traffic.
The suite requested xhigh reasoning over the server's off default. All nine speed
requests ended during reasoning. TTFT measures the first streamed reasoning content.
The failed strict JSON checks returned Markdown fences. Tool calls passed 4/4.

[Companion run](../2026-12-14-standard-rtx-4070-ti-super-20261214T093841Z-ff680f9c/README.md) on the same resident server.
The first run remains nonconforming because the v0.2.30 source archive lacked COMMIT.
For the second run the benchmark client used a copy with COMMIT set to the peeled
v0.2.30 tag (`68d642db54d4e41054f74ff09d9d173dbcaa446d`). Neither run used the pending serve patches.
The second run started with a warmer cache. This pair does not measure a code change.
