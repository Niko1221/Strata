# Strata standard benchmark: Tesla P40, Tesla P40

Protocol `strata-qwen38-thinking-v1-draft.1` (draft), run `20261225T224409Z-2601c2f8`, started 2026-12-25T22:44:09Z. **Status: complete.**

Written by `strata bench run`. The machine-readable result is [results.json](results.json); every request, its raw usage and timings and the client event offsets are in [outputs.jsonl](outputs.jsonl).

## Hardware and software

- GPU: Tesla P40 (22.5 GiB dedicated); Tesla P40 (22.5 GiB dedicated)
- CPU: Intel(R) Xeon(R) CPU E5-2697 v4 @ 2.30GHz; RAM: 188.6 GiB
- Storage of the model files: not measured
- OS: Ubuntu 24.04.5 LTS 6.12.122+deb13-amd64; drivers: gpu-driver 580.196.11; runtime: cuda 13.0
- Strata commit: `464a7bde8c67caf98a65a971fa8bc9856720941c`; engine 0.1.94; release build
- Background work: no other inference engine on the box; the agent lane was stopped for the run

## Model and configuration

- Model: qwen3.8-flash-next-iq3_s; quantization GSQ-RCO-IQ3_S; revision not measured; source revision not measured
- Files: `Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf` `4c1eb2ceb4915e11...`; `Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00002-of-00002.gguf` `316b46f3a2dbd68c...`; `draft_vocab.bin` `b1e1d3a7a9e4bf86...`; `expert-profile.bin` `8f59b4aa8873209d...`; `qwen3.8-flash-next-dflash2.q4_0.pack` `cda40d62d0eb8f37...`
- Track: **custom** (Docker image ghcr.io/niko1221/strata:0.2.44-cuda12, MODEL=IQ3_S (GSQ-RCO IQ3_S pack), CONTEXT=128k, GPUS=0,1, VISION=cpu, TUNE=skip)
- Context 131072 tokens; server capacity 2 slot(s)
- Sampling: temperature 1.0, top_p 0.95, top_k 20, min_p 0.0, presence_penalty 0.0, repetition_penalty 1.0, reasoning_effort xhigh; thinking on, preserved
- Engine options: `config.json`; chat template: `provenance/chat_template.jinja`

## Method

The frozen requests of `bench/prompts/standard-v1` (corpus `e75eff8b9feea04f...`) were sent over loopback HTTP, streaming, one at a time, in this order: 1 warm-up (excluded), 3 repetitions of the short, 4K and 16K prompts, and the twelve sanity checks. Prompt and decode speed are the engine's own `timings`; time to first token is the client's monotonic clock from dispatch to the first nonempty reasoning, answer or tool-call delta. No request was retried. Time after the model loaded: 6 min 1 s.

## Results

| Case | Prompt tok/s | Decode tok/s | TTFT s | First answer s | Total s | Capped |
| --- | --- | --- | --- | --- | --- | --- |
| short | n/a | 41.2 (39.4-41.3) n=3 | 0.75 (0.69-0.75) n=3 | 3.05 (1.91-4.85) n=3 | 8.9 (6.1-13.1) n=3 | 1/3 |
| prompt-4k | 377.4 (375.1-379.0) n=3 | 35.8 (34.9-39.0) n=3 | 10.89 (10.84-10.96) n=3 | 19.69 (18.18-21.19) n=2 | 25.2 (24.0-25.5) n=3 | 3/3 |
| prompt-16k | 540.7 (539.5-541.3) n=3 | 31.6 (31.5-33.7) n=3 | 30.36 (30.33-30.43) n=3 | 45.21 (45.21-45.21) n=1 | 46.5 (45.6-46.5) n=3 | 3/3 |

Cells are median (min-max) n=samples. Short is a prompt of about 80 tokens: its prompt rate is dominated by the fixed cost of a request, so it is not shown; read prompt speed from prompt-4k and prompt-16k. Capped = requests that reached the 512-token cap, reasoning and answer together. A capped request's total time is the time to the cap, not to an answer, and it has no first-answer time when it was still reasoning.

| Phase | Planned | Completed | Truncated | Failed | Skipped |
| --- | ---: | ---: | ---: | ---: | ---: |
| warmup | 1 | 0 | 1 | 0 | 0 |
| performance | 9 | 2 | 7 | 0 | 0 |
| sanity | 12 | 12 | 0 | 0 | 0 |
| concurrency | 12 | 5 | 7 | 0 | 0 |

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

Concurrency rounds (four requests released together):

| Round | Wall s | Output tokens | Aggregate tok/s | Failed |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 38.100844 | 1643 | 43.122404 | 0 |
| 2 | 46.306161 | 2041 | 44.076208 | 0 |
| 3 | 43.501078 | 1916 | 44.044886 | 0 |

## Failures, exclusions and limitations

- No request failed.
- Excluded from speed summaries: concurrency-r2-c4: first_answer_s is not available for this request
- Excluded from speed summaries: concurrency-r3-c2: first_answer_s is not available for this request
- Excluded from speed summaries: performance-prompt-16k-r1: first_answer_s is not available for this request
- Excluded from speed summaries: performance-prompt-16k-r3: first_answer_s is not available for this request
- Excluded from speed summaries: performance-prompt-4k-r2: first_answer_s is not available for this request
- Prompt-prefix reuse is the shared template prefix only; the cache was not emptied between requests, and the expert cache stays warm and evolves. These are not cold-model measurements.
- Output caps include reasoning; a request that reaches its cap is `truncated` and fails its sanity check.
- The runner cannot see other programs on the machine, the repeat-stop and loop-recovery switches of the server, or the quantization repository's revision; see `missing` in results.json for every value it could not read.
- The server had answered 1 request(s) before this run.

## What the runner could not read

`strata bench run` left these null with a reason. They were read on the same machine by other means and are context, not runner output:

| Field | Value | How |
| --- | --- | --- |
| GPU | 2x Tesla P40 24 GB (GP102GL, compute 6.1) | `lspci` (`NVIDIA Corporation GP102GL [Tesla P40]`) |
| PCIe link | PCIe 3.0 x16, `LnkSta: Speed 8GT/s, Width x16` | `lspci -vv -s 01:00.0` |
| Model storage | a 1 TiB rotational disk (QEMU HARDDISK) zvol, ext4, bind-mounted into the container as `/data` | `lsblk`, `df` |
| CUDA runtime | the image is `ghcr.io/niko1221/strata:0.2.44-cuda12` and the engine component is the CUDA 12 release build `release-0.1.94-cuda12-12.9` (arch list includes sm_60 and sm_61); the runner's `runtime` line reads the driver's CUDA capability, 13.0, on driver 580.196.11 | the component manifest in the container |
| Background load | none: the box's inference lane was stopped for the run | `docker ps`, process list |

## Setup in words

- The container was started minutes before the run, so the engine loaded the model fresh; the warm-up was the only request before the measured ones.
- `GPUS=0,1` with `--layer-split auto`: a two-stage split, both cards loaded (22 333 MiB and 22 291 MiB in use during the run), `--kv int8`, `--kv-resident 32768`, `--batch 2`, DFlash2 drafting at `--spec 6`, `VISION=cpu`, `TUNE=skip`.
- 131 072 tokens of context on 22.5 GiB per card is this machine's working configuration, not the setup defaults, hence `track = custom`.

## Context and limitations

- This is a different machine from the two earlier 2x P40 reports in this folder: 2026-10-05 (2x P40 on 2x Xeon E5-2698 v4, 153 GiB RAM, IQ2_XS at 32,768 tokens) and 2026-10-10 (2x P40 on a Xeon E5-2699 v3, 125 GB RAM, engine 0.1.41, IQ3_S at 131,072 tokens). The numbers are not comparable across them.
- The Pascal switches described in [OLDER_GPUS.md](../OLDER_GPUS.md) were left at their defaults: nothing was measured with `STRATA_SM61_TABLE=0`, `STRATA_DEQUANT_WIDE=0` or `STRATA_DENSE_F32=1`.
- Not tested here: a single card alone, a second quantization, the `--ple-io direct` path, or a Windows host.
- Model files sit on a spinning disk. `--ple-io ram` puts the PLE table in RAM at start, so prompt speed in these numbers is not limited by the drive during the run, but the load time is.
