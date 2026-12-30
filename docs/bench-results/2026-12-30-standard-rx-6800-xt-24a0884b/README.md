# Strata standard benchmark: AMD Radeon RX 6800 XT

Protocol `strata-qwen38-thinking-v1-draft.1` (draft), run `20261230T001530Z-24a0884b`, started 2026-12-30T00:15:30Z. **Status: complete.**

Written by `strata bench run`. The machine-readable result is [results.json](results.json); every request, its raw usage and timings and the client event offsets are in [outputs.jsonl](outputs.jsonl).

## Hardware and software

- GPU: AMD Radeon RX 6800 XT (16.0 GiB dedicated)
- CPU: AMD Ryzen 7 9800X3D 8-Core Processor; RAM: 61.7 GiB
- Storage of the model files: ssd WD_BLACK SN850X HS 2000GB (nvme)
- OS: Windows 10.0.26300; drivers: gpu-driver 32.0.21045.35002; runtime: not measured
- Strata commit: `464a7bde8c67caf98a65a971fa8bc9856720941c`; engine 0.1.94; release build
- Background work: not measured

## Model and configuration

- Model: qwen4-35b-a3b-ud-iq4_xs; quantization UD-IQ4_XS; revision not measured; source revision not measured
- Files: `trunk40-UD-IQ4_XS.gguf` `2d1d1cd54a2020ad...`
- Track: **custom** (no notes given by the operator)
- Context 131072 tokens; server capacity 1 slot(s)
- Sampling: temperature 1.0, top_p 0.95, top_k 20, min_p 0.0, presence_penalty 0.0, repetition_penalty 1.0, reasoning_effort xhigh; thinking on, preserved
- Engine options: `config.json`; chat template: `provenance/chat_template.jinja`

## Method

The frozen requests of `bench/prompts/standard-v1` (corpus `e75eff8b9feea04f...`) were sent over loopback HTTP, streaming, one at a time, in this order: 1 warm-up (excluded), 3 repetitions of the short, 4K and 16K prompts, and the twelve sanity checks. Prompt and decode speed are the engine's own `timings`; time to first token is the client's monotonic clock from dispatch to the first nonempty reasoning, answer or tool-call delta. No request was retried. Time after the model loaded: 2 min 13 s.

## Results

| Case | Prompt tok/s | Decode tok/s | TTFT s | First answer s | Total s | Capped |
| --- | --- | --- | --- | --- | --- | --- |
| short | n/a | 75.3 (71.9-78.4) n=3 | 0.42 (0.39-0.47) n=3 | not measured | 7.2 (6.9-7.6) n=3 | 3/3 |
| prompt-4k | 2028.2 (1954.9-2041.4) n=3 | 74.6 (66.1-74.8) n=3 | 2.05 (2.03-2.12) n=3 | not measured | 9.0 (8.9-9.8) n=3 | 3/3 |
| prompt-16k | 2015.2 (2014.5-2016.0) n=3 | 71.8 (66.1-74.5) n=3 | 8.16 (8.14-8.17) n=3 | not measured | 15.2 (15.0-15.9) n=3 | 3/3 |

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
- The server had answered 1 request(s) before this run.

## Operator additions

Everything above this heading, and `results.json`, `outputs.jsonl`, `config.json` and `provenance/`, is the runner's unmodified output.
The run used an already-running server, so the runner could not read the facts below. They come from Strata's launch configuration,
the model files and [engine.log](engine.log) (this server session only, from engine start; the home folder name is replaced by `<user>`).

- Release: Strata desktop 0.2.44 (the commit above).
- GPU architecture gfx1030, native Windows HIP build (ROCm 10.2.0); system RAM is 2 x 32 GB DDR5-6000. The CPU's integrated
  Radeon is also present; the engine ran on the RX 6800 XT only.
- Engine component: `strata-q4-lite` 0.1.94, `windows-x86_64-hip`.
- Model: `Qwen4-35B-A3B`, Unsloth GGUF `UD-IQ4_XS` (`unsloth/Qwen4-35B-A3B-GGUF`; Strata 0.2.44 pins revision
  `252c8a4e6592fd0e6e9a603f0230eb55eddcbe5c`). Original weights: `Qwen/Qwen4-35B-A3B`.

| File | SHA-256 | Role |
| --- | --- | --- |
| `Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf` | `9ac1d6d207656af457571f7acd06896f0af1a71c40cd14ea1c99d2c1d2bd1832` | download (hash from Strata's download record; equals the 0.2.44 pin) |
| `trunk40-UD-IQ4_XS.gguf` | `2d1d1cd54a2020ada6740f8b629ab2a82348f710751d67750ba477958e6fe7f7` | trunk view Strata prepared from the file above; served (hash recomputed) |
| `Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf` | `419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4` | per-layer embedding table, shared between quantizations (hash recomputed) |

Engine arguments, from the log's first line (paths shortened):

```text
strata.exe --serve --pack qwen4-35b-a3b-ud-iq4_xs --native trunk40-UD-IQ4_XS.gguf --native-dense-gguf trunk40-UD-IQ4_XS.gguf
  --ple-gguf Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf --expert-profile expert-profile-40x256.bin --expert-cache auto
  --prefill 4096 --kv int8 --max-context 131072 --kv-resident 32768 --vram-reserve-mib 512
  --conversation-cache-min-free-mib 8192 --mtp mtp-rt --spec 3 --spec-min-p 0.5
```

- `--vram-reserve-mib 512` was set by the operator, so this is not a default setup. Automatic sizing gave an expert cache of
  5,227 slots (8.29 GiB of VRAM), with 32,768 of 131,072 KV cells per layer in VRAM. The log reports 481 MiB of VRAM free at the first request.
- MTP drafting was on. Over the 23 requests in the log (22 of the protocol and 1 before it) 3,122 of 5,143 drafts were accepted (60.7 %).
- Actual prompt lengths: 48 (short), 4,064 (4K) and 16,358 (16K) tokens, none reused from the cache.
- Sanity checks I2 and R4 failed on format, not on content: both answers hold the correct value inside a Markdown JSON code fence, and
  the check requires bare JSON. The score stays 10 of 12.
- Not measured: background workloads, power limit, peak RAM and VRAM, concurrency.
