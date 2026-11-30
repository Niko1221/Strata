# Strata standard benchmark: NVIDIA GeForce RTX 4070 Laptop GPU

Protocol `strata-qwen38-thinking-v1-draft.1` (draft), run `20261130T211925Z-c5b2a7ae`, started 2026-11-30T21:19:25Z. **Status: nonconforming.**

Written by `strata bench run`. The machine-readable result is [results.json](results.json); every request, its raw usage and timings and the client event offsets are in [outputs.jsonl](outputs.jsonl).

This run is a **draft/pilot** submission under the draft protocol. It is **not** a conforming standard result and must not be treated as one:

- the Strata commit is unknown (not a git checkout and no COMMIT file)
- the runner attached with `--url` to an already running local server (`started_engine: false`); engine launch options are not in the evidence
- track is **custom** (desktop local IQ3_S 128K), not an unmodified setup default
- desktop and speech services were running in the background

An earlier attempt on the same machine and configuration failed at the first 16K performance request with a connection reset; that run is kept as [../2026-11-30-standard-rtx-4070-laptop-gpu-d7f6ff55](../2026-11-30-standard-rtx-4070-laptop-gpu-d7f6ff55/).

## Hardware and software

- GPU: NVIDIA GeForce RTX 4070 Laptop GPU (8.0 GiB dedicated)
- CPU: Intel(R) Core(TM) Ultra 9 185H; RAM: 95.4 GiB
- Storage of the model files: ssd WD_BLACK SN7100 2TB (nvme)
- OS: Windows 10.0.26300; drivers: gpu-driver 617.42; runtime: cuda 13.4
- Strata commit: `not measured`; engine 0.1.70; release build
- Background work: Desktop and speech services running

### Engine provenance (operator note; not a Strata commit)

The runner could not record `software.strata_commit` or `software.runner_commit`. On this machine the installed Windows CUDA 13 engine package that reports version **0.1.70** carries:

- package id: `0.1.70-windows-x86_64-cuda-cuda13`
- `BUILD.json` fields: `version` 0.1.70, short `commit` `ebda56cbaa19`, CUDA 13.0, archs 75/86/89/120
- `engine-component.json` `build_id`: `ebda56cbaa19+cuda13.0`
- `strata.exe` SHA-256: `14be4058eabdffdc9f3ef3b088784a1d239ca9fe5208bc4c5646cff3e4dff2e5`

That short `BUILD.json` commit is **not** a verified full Strata git SHA (it does not resolve in this checkout or on the public commit search). It is package metadata only. Because the benchmark used `--url` against a server that was already listening, this report cannot prove that the process on loopback was that exact binary; it only shows that this 0.1.70 package was installed locally and that `/props` reported engine **0.1.70**. See [provenance/operator-notes.md](provenance/operator-notes.md).

## Model and configuration

- Model: qwen3.8-flash-next-iq3_s; quantization IQ3_S; revision not measured; source revision not measured
- Files: `Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf` `4c1eb2ceb4915e11...`; `Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00002-of-00002.gguf` `316b46f3a2dbd68c...`
- Track: **custom** (Active Strata desktop local build IQ3_S 128K)
- Context 131072 tokens; server capacity 1 slot(s)
- Sampling: temperature 1.0, top_p 0.95, top_k 20, min_p 0.0, presence_penalty 0.0, repetition_penalty 1.0, reasoning_effort xhigh; thinking on, preserved
- Engine options: `config.json` (server already running; options not exposed); chat template: `provenance/chat_template.jinja`

## Method

The frozen requests of `bench/prompts/standard-v1` (corpus `e75eff8b9feea04f...`) were sent over loopback HTTP, streaming, one at a time, in this order: 1 warm-up (excluded), 3 repetitions of the short, 4K and 16K prompts, and the twelve sanity checks. Prompt and decode speed are the engine's own `timings`; time to first token is the client's monotonic clock from dispatch to the first nonempty reasoning, answer or tool-call delta. No request was retried. Time after the model loaded: 8 min 20 s.

Command (as recorded): `strata bench run --url http://127.0.0.1:18500 --track custom --track-notes Active Strata desktop local build IQ3_S 128K --background Desktop and speech services running`

## Results

| Case | Prompt tok/s | Decode tok/s | TTFT s | First answer s | Total s | Capped |
| --- | --- | --- | --- | --- | --- | --- |
| short | n/a | 23.2 (22.7-23.6) n=3 | 1.16 (0.97-1.19) n=3 | 4.42 (4.09-10.69) n=3 | 20.7 (13.6-22.9) n=3 | 0/3 |
| prompt-4k | 704.1 (703.9-704.4) n=3 | 23.0 (21.8-23.5) n=3 | 5.89 (5.88-5.89) n=3 | 17.74 (16.25-19.23) n=2 | 28.1 (27.7-29.4) n=3 | 3/3 |
| prompt-16k | 960.4 (956.6-960.7) n=3 | 22.1 (21.2-22.6) n=3 | 17.14 (17.12-17.20) n=3 | 28.09 (24.48-31.70) n=2 | 40.3 (39.7-41.2) n=3 | 3/3 |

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

- No request failed in this run.
- Earlier attempt [d7f6ff55](../2026-11-30-standard-rtx-4070-laptop-gpu-d7f6ff55/): `performance-prompt-16k-r1` failed with `connection_ConnectionResetError` ([WinError 10054]); remaining performance and all sanity requests were skipped. That evidence is preserved, not hidden.
- Excluded from speed summaries: performance-prompt-16k-r2: first_answer_s is not available for this request
- Excluded from speed summaries: performance-prompt-4k-r1: first_answer_s is not available for this request
- Prompt-prefix reuse is the shared template prefix only; the cache was not emptied between requests, and the expert cache stays warm and evolves. These are not cold-model measurements.
- Output caps include reasoning; a request that reaches its cap is `truncated` and fails its sanity check.
- The runner cannot see other programs on the machine, the repeat-stop and loop-recovery switches of the server, or the quantization repository's revision; see `missing` in results.json for every value it could not read.
- The server had answered no request before this run (a freshly loaded engine).
- Optional concurrency was not selected.
- This draft/nonconforming result stays outside any future approved standard manifest.

## How to get a conforming re-run later

Keep the same hardware, model files and IQ3_S 128K settings, then:

1. Use a Terminal/install that carries a `COMMIT` file, or run from a git checkout whose HEAD is the intended revision (`software.strata_commit` / `runner_commit` must be recorded).
2. Prefer `strata bench run --profile …` so the runner starts a freshly loaded engine and can attach the engine log; or restart the server so `server_requests_before_run` is 0 and the previous attempt's warm cache is gone.
3. Pass `--model-revision` / `--source-revision` when known; record unavoidable background work with `--background`.
4. Do not edit an existing `nonconforming` `results.json` to look conforming.
