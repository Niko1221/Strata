> **Warning:** `Status: complete` below means the runner completed — it is **not**
> a claim of profile conformance. The protocol (`strata-qwen38-thinking-v1-draft.1`)
> is a draft, and the model measured in this run is a coder derivative, not the
> declared `qwen3.8-flash-next-thinking` profile.
# Exploratory community benchmark run: Intel Arc GPU (draft protocol; not a standard result)

Protocol `strata-qwen38-thinking-v1-draft.1` (draft), run `20261209T093635Z-37c8864f`, started 2026-12-09T09:36:35Z. **Status: complete.**

Written by `strata bench run`. The machine-readable result is [results.json](results.json); every request, its raw usage and timings and the client event offsets are in [outputs.jsonl](outputs.jsonl).

## Hardware and software

- GPU: Intel Arc GPU
- CPU: Intel(R) Xeon(R) 6781P; RAM: 220.0 GiB
- Storage of the model files: nvme TS1TMTE712A-VS1 (nvme)
- OS: Ubuntu 24.04.5 LTS 7.0.0-44-generic; drivers: not measured; runtime: not measured
- Strata commit: `aeff99dfc2d96d6a5db5fda18f97c553098ba92c`; engine 0.1.59; source build
- Background work: not measured

## Model and configuration

- Model: qwen3.8-flash-next-coder-iq1_m; quantization IQ1_M; revision not measured; source revision not measured
- Files: `Qwen3.8-Flash-Next-GSQ-RCO-IQ1_M-00001-of-00002.gguf` `bfa3644db4adfff0...`; `Qwen3.8-Flash-Next-GSQ-RCO-IQ1_M-00002-of-00002.gguf` `316b46f3a2dbd68c...`; `expert-profile-coder.bin` `a514661124d5305e...`
- Track: **custom** (Intel Arc A-series host, stock Strata 0.1.59 SYCL engine (engine/build-sycl-stock) in strata-sycl-dev docker; self-built coder-iq1_m pack, expert-profile-coder.bin, KV int8, MTP rt, spec 4, max-context 131072, kv-resident 32768, vram-reserve 300, ple-io ram; terminal CLI 0.2.28; C1 exploratory rerun: saved profile c1-iq1m with host-visible model paths (task-local strata-sycl-c1.sh same-path mount), config otherwise identical to R4)
- Context 131072 tokens; server capacity 1 slot(s)
- Sampling: temperature 1.0, top_p 0.95, top_k 20, min_p 0.0, presence_penalty 0.0, repetition_penalty 1.0, reasoning_effort xhigh; thinking on, preserved
- Engine options: `config.json`; chat template: `provenance/chat_template.jinja`

## Method

The frozen requests of `bench/prompts/standard-v1` (corpus `e75eff8b9feea04f...`) were sent over loopback HTTP, streaming, one at a time, in this order: 1 warm-up (excluded), 3 repetitions of the short, 4K and 16K prompts, and the twelve sanity checks. Prompt and decode speed are the engine's own `timings`; time to first token is the client's monotonic clock from dispatch to the first nonempty reasoning, answer or tool-call delta. No request was retried. Time after the model loaded: 15 min 15 s.

## Results

| Case | Prompt tok/s | Decode tok/s | TTFT s | First answer s | Total s | Capped |
| --- | --- | --- | --- | --- | --- | --- |
| short | n/a | 11.5 (10.4-13.1) n=3 | 4.55 (4.26-4.60) n=3 | 13.43 (12.44-28.26) n=3 | 32.6 (30.6-51.7) n=3 | 0/3 |
| prompt-4k | 389.6 (277.7-390.1) n=3 | 8.6 (7.6-9.0) n=3 | 10.95 (10.94-15.19) n=3 | 57.75 (49.25-70.65) n=3 | 70.2 (70.0-77.8) n=3 | 2/3 |
| prompt-16k | 412.4 (384.7-415.8) n=3 | 8.1 (7.4-10.2) n=3 | 40.20 (39.87-43.05) n=3 | 92.78 (92.78-92.78) n=1 | 106.1 (89.8-108.9) n=3 | 3/3 |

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
- Excluded from speed summaries: performance-prompt-16k-r2: first_answer_s is not available for this request
- Excluded from speed summaries: performance-prompt-16k-r3: first_answer_s is not available for this request
- Prompt-prefix reuse is the shared template prefix only; the cache was not emptied between requests, and the expert cache stays warm and evolves. These are not cold-model measurements.
- Output caps include reasoning; a request that reaches its cap is `truncated` and fails its sanity check.
- The runner cannot see other programs on the machine, the repeat-stop and loop-recovery switches of the server, or the quantization repository's revision; see `missing` in results.json for every value it could not read.
- The server had answered no request before this run (a freshly loaded engine).
