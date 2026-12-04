# Strata standard benchmark: NVIDIA GeForce RTX 4070 Laptop GPU (failed attempt)

Protocol `strata-qwen38-thinking-v1-draft.1` (draft), run `20261130T211413Z-d7f6ff55`, started 2026-11-30T21:14:13Z. **Status: nonconforming.**

Written by `strata bench run`. The machine-readable result is [results.json](results.json); every request, its raw usage and timings and the client event offsets are in [outputs.jsonl](outputs.jsonl).

This is the **first attempt** on this machine and configuration. It aborted during the performance stage when `performance-prompt-16k-r1` hit a connection reset; the remaining performance requests and all twelve sanity checks were skipped. A later attempt on a freshly loaded server completed the required suite: [../2026-11-30-standard-rtx-4070-laptop-gpu-c5b2a7ae](../2026-11-30-standard-rtx-4070-laptop-gpu-c5b2a7ae/). Both runs stay published.

This run is also **not** a conforming standard result:

- the Strata commit is unknown (not a git checkout and no COMMIT file)
- the runner attached with `--url` to an already running local server
- track is **custom**; desktop and speech services were running

## Hardware and software

- GPU: NVIDIA GeForce RTX 4070 Laptop GPU (8.0 GiB dedicated)
- CPU: Intel(R) Core(TM) Ultra 9 185H; RAM: 95.4 GiB
- Storage of the model files: ssd WD_BLACK SN7100 2TB (nvme)
- OS: Windows 10.0.26300; drivers: gpu-driver 617.42; runtime: cuda 13.4
- Strata commit: `not measured`; engine 0.1.70; release build
- Background work: Desktop and speech services running

Engine package notes for this host (same limits as the later run): [provenance/operator-notes.md](provenance/operator-notes.md).

## Model and configuration

- Model: qwen3.8-flash-next-iq3_s; quantization IQ3_S; revision not measured; source revision not measured
- Files: `Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf` `4c1eb2ceb4915e11...`; `Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00002-of-00002.gguf` `316b46f3a2dbd68c...`
- Track: **custom** (Active Strata desktop local build IQ3_S 128K)
- Context 131072 tokens; server capacity 1 slot(s)
- Sampling: temperature 1.0, top_p 0.95, top_k 20, min_p 0.0, presence_penalty 0.0, repetition_penalty 1.0, reasoning_effort xhigh; thinking on, preserved
- Engine options: `config.json` (server already running; options not exposed); chat template: `provenance/chat_template.jinja`

## Method

The frozen requests of `bench/prompts/standard-v1` (corpus `e75eff8b9feea04f...`) were sent over loopback HTTP, streaming, one at a time. After the warm-up, short-r1 and prompt-4k-r1 completed; `performance-prompt-16k-r1` failed and the runner stopped dispatching further work. No request was retried. Time after the model loaded: 1 min 7 s.

Command (as recorded): `strata bench run --url http://127.0.0.1:18500 --track custom --track-notes Active Strata desktop local build IQ3_S 128K --background Desktop and speech services running`

## Results

| Case | Prompt tok/s | Decode tok/s | TTFT s | First answer s | Total s | Capped |
| --- | --- | --- | --- | --- | --- | --- |
| short | n/a | 21.0 (21.0-21.0) n=1 | 1.14 (1.14-1.14) n=1 | 6.53 (6.53-6.53) n=1 | 22.8 (22.8-22.8) n=1 | 0/3 |
| prompt-4k | 704.0 (704.0-704.0) n=1 | 21.6 (21.6-21.6) n=1 | 5.88 (5.88-5.88) n=1 | not measured | 29.5 (29.5-29.5) n=1 | 1/3 |
| prompt-16k | not measured | not measured | not measured | not measured | not measured | 0/3 |

Cells are median (min-max) n=samples. Short is a prompt of about 80 tokens: its prompt rate is dominated by the fixed cost of a request, so it is not shown; read prompt speed from prompt-4k and prompt-16k. Capped = requests that reached the 512-token cap, reasoning and answer together. A capped request's total time is the time to the cap, not to an answer, and it has no first-answer time when it was still reasoning.

| Phase | Planned | Completed | Truncated | Failed | Skipped |
| --- | ---: | ---: | ---: | ---: | ---: |
| warmup | 1 | 0 | 1 | 0 | 0 |
| performance | 9 | 1 | 1 | 1 | 6 |
| sanity | 12 | 0 | 0 | 0 | 12 |
| concurrency | 0 | 0 | 0 | 0 | 0 |

Sanity checks: **0 of 12**.

| Case | Result | Reason |
| --- | --- | --- |
| I1 | fail | the request was skipped: the server stopped answering after performance-prompt-16k-r1 (connection_ConnectionResetError) |
| I2 | fail | the request was skipped: the server stopped answering after performance-prompt-16k-r1 (connection_ConnectionResetError) |
| I3 | fail | the request was skipped: the server stopped answering after performance-prompt-16k-r1 (connection_ConnectionResetError) |
| I4 | fail | the request was skipped: the server stopped answering after performance-prompt-16k-r1 (connection_ConnectionResetError) |
| R1 | fail | the request was skipped: the server stopped answering after performance-prompt-16k-r1 (connection_ConnectionResetError) |
| R2 | fail | the request was skipped: the server stopped answering after performance-prompt-16k-r1 (connection_ConnectionResetError) |
| R3 | fail | the request was skipped: the server stopped answering after performance-prompt-16k-r1 (connection_ConnectionResetError) |
| R4 | fail | the request was skipped: the server stopped answering after performance-prompt-16k-r1 (connection_ConnectionResetError) |
| T1 | fail | the request was skipped: the server stopped answering after performance-prompt-16k-r1 (connection_ConnectionResetError) |
| T2 | fail | the request was skipped: the server stopped answering after performance-prompt-16k-r1 (connection_ConnectionResetError) |
| T3 | fail | the request was skipped: the server stopped answering after performance-prompt-16k-r1 (connection_ConnectionResetError) |
| T4 | fail | the request was skipped: the server stopped answering after performance-prompt-16k-r1 (connection_ConnectionResetError) |

## Failures, exclusions and limitations

- performance-prompt-16k-r1 failed: connection_ConnectionResetError ([WinError 10054] An existing connection was forcibly closed by the remote host)
- Excluded from speed summaries: performance-prompt-16k-r1: failed: connection_ConnectionResetError
- Excluded from speed summaries: performance-prompt-16k-r2: skipped: the server stopped answering after performance-prompt-16k-r1 (connection_ConnectionResetError)
- Excluded from speed summaries: performance-prompt-16k-r3: skipped: the server stopped answering after performance-prompt-16k-r1 (connection_ConnectionResetError)
- Excluded from speed summaries: performance-prompt-4k-r1: first_answer_s is not available for this request
- Excluded from speed summaries: performance-prompt-4k-r2: skipped: the server stopped answering after performance-prompt-16k-r1 (connection_ConnectionResetError)
- Excluded from speed summaries: performance-prompt-4k-r3: skipped: the server stopped answering after performance-prompt-16k-r1 (connection_ConnectionResetError)
- Excluded from speed summaries: performance-short-r2: skipped: the server stopped answering after performance-prompt-16k-r1 (connection_ConnectionResetError)
- Excluded from speed summaries: performance-short-r3: skipped: the server stopped answering after performance-prompt-16k-r1 (connection_ConnectionResetError)
- Prompt-prefix reuse is the shared template prefix only; the cache was not emptied between requests, and the expert cache stays warm and evolves. These are not cold-model measurements.
- Output caps include reasoning; a request that reaches its cap is `truncated` and fails its sanity check.
- The runner cannot see other programs on the machine, the repeat-stop and loop-recovery switches of the server, or the quantization repository's revision; see `missing` in results.json for every value it could not read.
- The server had answered no request before this run (a freshly loaded engine).
