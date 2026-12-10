> **Warning:** `Status: complete` below means the runner completed — it is **not**
> a claim of profile conformance. The protocol (`strata-qwen38-thinking-v1-draft.1`)
> is a draft, and the model measured in this run is a coder derivative, not the
> declared `qwen3.8-flash-next-thinking` profile.
# Exploratory community benchmark run: Intel Arc GPU (draft protocol; not a standard result)

Protocol `strata-qwen38-thinking-v1-draft.1` (draft), run `20261209T100223Z-7084551e`, started 2026-12-09T10:02:23Z. **Status: complete.**

Written by `strata bench run`. The machine-readable result is [results.json](results.json); every request, its raw usage and timings and the client event offsets are in [outputs.jsonl](outputs.jsonl).

## Hardware and software

- GPU: Intel Arc GPU
- CPU: Intel(R) Xeon(R) 6781P; RAM: 220.0 GiB
- Storage of the model files: nvme TS1TMTE712A-VS1 (nvme)
- OS: Ubuntu 24.04.5 LTS 7.0.0-44-generic; drivers: not measured; runtime: not measured
- Strata commit: `aeff99dfc2d96d6a5db5fda18f97c553098ba92c`; engine 0.1.59; source build
- Background work: not measured

## Model and configuration

- Model: qwen3.8-flash-next-coder-q4kxl; quantization Q4_K_XL; revision not measured; source revision not measured
- Files: `Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf` `4448186216b3af4c...`; `Qwen3.8-Flash-Next-UD-Q4_K_XL-00002-of-00004.gguf` `3f342f1c1580473f...`; `Qwen3.8-Flash-Next-UD-Q4_K_XL-00003-of-00004.gguf` `56758f40269cad5c...`; `Qwen3.8-Flash-Next-UD-Q4_K_XL-00004-of-00004.gguf` `753bda48b98ba4f1...`; `expert-profile.bin` `8f59b4aa8873209d...`
- Track: **custom** (Intel Arc A-series host, stock Strata 0.1.59 SYCL engine (engine/build-sycl-stock) in strata-sycl-dev docker; self-built coder-q4kxl pack, expert-profile.bin, KV int8, MTP rt, spec 4, max-context 131072, kv-resident 32768, vram-reserve 300, ple-io ram, resident-budget 70; terminal CLI 0.2.28; C1 exploratory rerun: saved profile c1-q4kxl with host-visible model paths (real files under <model-store>, same-path ro mount), config otherwise identical to R4)
- Context 131072 tokens; server capacity 1 slot(s)
- Sampling: temperature 1.0, top_p 0.95, top_k 20, min_p 0.0, presence_penalty 0.0, repetition_penalty 1.0, reasoning_effort xhigh; thinking on, preserved
- Engine options: `config.json`; chat template: `provenance/chat_template.jinja`

## Method

The frozen requests of `bench/prompts/standard-v1` (corpus `e75eff8b9feea04f...`) were sent over loopback HTTP, streaming, one at a time, in this order: 1 warm-up (excluded), 3 repetitions of the short, 4K and 16K prompts, and the twelve sanity checks. Prompt and decode speed are the engine's own `timings`; time to first token is the client's monotonic clock from dispatch to the first nonempty reasoning, answer or tool-call delta. No request was retried. Time after the model loaded: 18 min 22 s.

## Results

| Case | Prompt tok/s | Decode tok/s | TTFT s | First answer s | Total s | Capped |
| --- | --- | --- | --- | --- | --- | --- |
| short | n/a | 17.0 (16.5-17.7) n=3 | 9.20 (9.00-9.21) n=3 | 13.50 (13.43-15.14) n=3 | 29.4 (26.1-32.8) n=3 | 0/3 |
| prompt-4k | 147.3 (127.9-158.6) n=3 | 14.5 (14.4-15.0) n=3 | 27.88 (25.90-32.10) n=3 | 49.20 (49.20-49.20) n=1 | 63.1 (61.3-66.1) n=3 | 3/3 |
| prompt-16k | 185.3 (165.4-186.6) n=3 | 13.9 (13.7-14.7) n=3 | 88.54 (87.92-99.19) n=3 | 126.91 (126.91-126.91) n=1 | 125.2 (125.2-133.9) n=3 | 3/3 |

Cells are median (min-max) n=samples. Short is a prompt of about 80 tokens: its prompt rate is dominated by the fixed cost of a request, so it is not shown; read prompt speed from prompt-4k and prompt-16k. Capped = requests that reached the 512-token cap, reasoning and answer together. A capped request's total time is the time to the cap, not to an answer, and it has no first-answer time when it was still reasoning.

| Phase | Planned | Completed | Truncated | Failed | Skipped |
| --- | ---: | ---: | ---: | ---: | ---: |
| warmup | 1 | 0 | 1 | 0 | 0 |
| performance | 9 | 3 | 6 | 0 | 0 |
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
- Excluded from speed summaries: performance-prompt-16k-r3: first_answer_s is not available for this request
- Excluded from speed summaries: performance-prompt-4k-r2: first_answer_s is not available for this request
- Excluded from speed summaries: performance-prompt-4k-r3: first_answer_s is not available for this request
- Prompt-prefix reuse is the shared template prefix only; the cache was not emptied between requests, and the expert cache stays warm and evolves. These are not cold-model measurements.
- Output caps include reasoning; a request that reaches its cap is `truncated` and fails its sanity check.
- The runner cannot see other programs on the machine, the repeat-stop and loop-recovery switches of the server, or the quantization repository's revision; see `missing` in results.json for every value it could not read.
- The server had answered no request before this run (a freshly loaded engine).
