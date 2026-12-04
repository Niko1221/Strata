# Strata standard benchmark: AMD Radeon

Protocol `strata-qwen38-thinking-v1-draft.1` (draft), run `20261204T083629Z-c11e11cb`, started 2026-12-04T08:36:30Z. **Status: complete.**

Written by `strata bench run`. The machine-readable result is [results.json](results.json); every request, its raw usage and timings and the client event offsets are in [outputs.jsonl](outputs.jsonl).

## Hardware and software

- GPU: AMD Radeon
- CPU: Intel(R) Xeon(R) CPU E5-2690 v3 @ 2.60GHz; RAM: 85.9 GiB
- Storage of the model files: not measured
- OS: Debian GNU/Linux 13 (trixie) 7.0.14-31-pve; drivers: not measured; runtime: not measured
- Strata commit: `0d58d48e8c94db26f838da7b0d9f9318b7795ebd`; engine 0.1.62; source build
- Background work: not measured

## Model and configuration

- Model: qwen3.8-flash-next-iq3_xxs; quantization IQ3_XXS; revision not measured; source revision not measured
- Files: `Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf` `219ea929900dfa9e...`; `Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00002-of-00002.gguf` `316b46f3a2dbd68c...`
- Track: **custom** (no notes given by the operator)
- Context 32768 tokens; server capacity 1 slot(s)
- Sampling: temperature 1.0, top_p 0.95, top_k 20, min_p 0.0, presence_penalty 0.0, repetition_penalty 1.0, reasoning_effort xhigh; thinking on, preserved
- Engine options: `config.json`; chat template: `provenance/chat_template.jinja`

## Method

The frozen requests of `bench/prompts/standard-v1` (corpus `e75eff8b9feea04f...`) were sent over loopback HTTP, streaming, one at a time, in this order: 1 warm-up (excluded), 3 repetitions of the short, 4K and 16K prompts, and the twelve sanity checks. Prompt and decode speed are the engine's own `timings`; time to first token is the client's monotonic clock from dispatch to the first nonempty reasoning, answer or tool-call delta. No request was retried. Time after the model loaded: 16 min 18 s.

## Results

| Case | Prompt tok/s | Decode tok/s | TTFT s | First answer s | Total s | Capped |
| --- | --- | --- | --- | --- | --- | --- |
| short | n/a | 27.7 (27.5-28.3) n=3 | 4.51 (4.07-4.54) n=3 | 8.52 (8.47-9.21) n=3 | 22.6 (21.1-22.7) n=3 | 2/3 |
| prompt-4k | 168.6 (167.3-168.7) n=3 | 23.0 (22.1-27.6) n=3 | 24.37 (24.33-24.57) n=3 | 32.57 (32.57-32.57) n=1 | 46.8 (42.9-47.5) n=3 | 3/3 |
| prompt-16k | 173.1 (172.8-173.3) n=2 | 24.2 (23.1-25.2) n=2 | 94.78 (94.67-94.88) n=2 | 109.05 (109.05-109.05) n=1 | 115.9 (115.1-116.7) n=2 | 2/3 |

Cells are median (min-max) n=samples. Short is a prompt of about 80 tokens: its prompt rate is dominated by the fixed cost of a request, so it is not shown; read prompt speed from prompt-4k and prompt-16k. Capped = requests that reached the 512-token cap, reasoning and answer together. A capped request's total time is the time to the cap, not to an answer, and it has no first-answer time when it was still reasoning.

| Phase | Planned | Completed | Truncated | Failed | Skipped |
| --- | ---: | ---: | ---: | ---: | ---: |
| warmup | 1 | 0 | 1 | 0 | 0 |
| performance | 9 | 1 | 7 | 1 | 0 |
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

- performance-prompt-16k-r3 failed: server_error (the model's output became non-finite (NaN) twice in a row (#879); the engine has dropped its cached state - send the request again)
- Excluded from speed summaries: performance-prompt-16k-r2: first_answer_s is not available for this request
- Excluded from speed summaries: performance-prompt-16k-r3: failed: server_error
- Excluded from speed summaries: performance-prompt-4k-r2: first_answer_s is not available for this request
- Excluded from speed summaries: performance-prompt-4k-r3: first_answer_s is not available for this request
- Prompt-prefix reuse is the shared template prefix only; the cache was not emptied between requests, and the expert cache stays warm and evolves. These are not cold-model measurements.
- Output caps include reasoning; a request that reaches its cap is `truncated` and fails its sanity check.
- The runner cannot see other programs on the machine, the repeat-stop and loop-recovery switches of the server, or the quantization repository's revision; see `missing` in results.json for every value it could not read.
- The server had answered no request before this run (a freshly loaded engine).

## This run, in words

- Card: **AMD Radeon VII 16 GB** (Vega 20, gfx906, wave64), built from source with `-DSTRATA_HIP_GFX906=ON`
  (docs/OLDER_GPUS.md; on v0.2.25 two guards are needed first — see #7787). Power capped at 85 W.
  The GPU detector in the runner does not read amdgpu and reports the device as N/A.
- Server: one model per 16 GB card, `--max-context 32768`, `--kv int8`, `--expert-cache auto`,
  `--prefill 2048`, one parallel slot; the process runs in an LXC container, model files on host bulk storage.
- The run was made with the standard runner (`strata_cli.bench_standard.run`), protocol
  `strata-qwen38-thinking-v1-draft.1`, corpus `e75eff8b…`. The CLI wrapper was not used because it prints
  nothing on success; the module was called directly with the same arguments.
- Everything the runner wrote is here unchanged: `results.json` (every request), `outputs.jsonl`,
  `config.json`, and the corpus/template provenance. The engine log excerpt is added by the reporter.
