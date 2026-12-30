# Strata standard benchmark: AMD Radeon

Protocol `strata-qwen38-thinking-v1-draft.1` (draft), run `20261225T222351Z-3d601a14`, started 2026-12-25T22:23:51Z. **Status: complete.**

Written by `strata bench run`. The machine-readable result is [results.json](results.json); every request, its raw usage and timings and the client event offsets are in [outputs.jsonl](outputs.jsonl).

## Hardware and software

- GPU: AMD Radeon
- CPU: AMD Ryzen 7 5800X 8-Core Processor; RAM: 94.2 GiB
- Storage of the model files: not measured
- OS: Ubuntu 24.04.5 LTS 6.17.0-42-generic; drivers: not measured; runtime: not measured
- Strata commit: `464a7bde8c67caf98a65a971fa8bc9856720941c`; engine 0.1.94; release build
- Background work: not measured

## Model and configuration

- Model: qwen3.8-flash-next-q2_0; quantization GSQ-RCO-Q2_0; revision not measured; source revision not measured
- Files: `Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00001-of-00002.gguf` `69820c02ec7d0b45...`; `Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00002-of-00002.gguf` `316b46f3a2dbd68c...`
- Track: **custom** (Docker image ghcr.io/niko1221/strata:0.2.44-rocm-gfx110x, MODEL=Q2_0 (GSQ-RCO Q2_0 pack), CONTEXT=196608, VISION=cpu, DRAFTING=dflash2, PARALLEL=1, STRATA_SET=conversation-cache-mib=12288)
- Context 196608 tokens; server capacity 1 slot(s)
- Sampling: temperature 1.0, top_p 0.95, top_k 20, min_p 0.0, presence_penalty 0.0, repetition_penalty 1.0, reasoning_effort xhigh; thinking on, preserved
- Engine options: `config.json`; chat template: `provenance/chat_template.jinja`

## Method

The frozen requests of `bench/prompts/standard-v1` (corpus `e75eff8b9feea04f...`) were sent over loopback HTTP, streaming, one at a time, in this order: 1 warm-up (excluded), 3 repetitions of the short, 4K and 16K prompts, and the twelve sanity checks. Prompt and decode speed are the engine's own `timings`; time to first token is the client's monotonic clock from dispatch to the first nonempty reasoning, answer or tool-call delta. No request was retried. Time after the model loaded: 4 min 43 s.

## Results

| Case | Prompt tok/s | Decode tok/s | TTFT s | First answer s | Total s | Capped |
| --- | --- | --- | --- | --- | --- | --- |
| short | n/a | 71.8 (68.5-73.9) n=3 | 5.52 (3.49-8.63) n=3 | 7.12 (5.73-9.37) n=3 | 12.1 (10.3-14.8) n=3 | 0/3 |
| prompt-4k | 1344.2 (1337.7-1351.2) n=3 | 62.9 (62.6-68.1) n=3 | 11.57 (6.67-14.55) n=3 | 14.54 (13.29-15.78) n=2 | 19.1 (14.8-22.7) n=3 | 3/3 |
| prompt-16k | 1678.0 (1673.6-1678.2) n=3 | 65.1 (61.2-66.7) n=3 | 14.56 (14.12-15.97) n=3 | 21.43 (19.65-21.58) n=3 | 22.5 (22.2-23.8) n=3 | 3/3 |

Cells are median (min-max) n=samples. Short is a prompt of about 80 tokens: its prompt rate is dominated by the fixed cost of a request, so it is not shown; read prompt speed from prompt-4k and prompt-16k. Capped = requests that reached the 512-token cap, reasoning and answer together. A capped request's total time is the time to the cap, not to an answer, and it has no first-answer time when it was still reasoning.

| Phase | Planned | Completed | Truncated | Failed | Skipped |
| --- | ---: | ---: | ---: | ---: | ---: |
| warmup | 1 | 0 | 1 | 0 | 0 |
| performance | 9 | 3 | 6 | 0 | 0 |
| sanity | 12 | 12 | 0 | 0 | 0 |
| concurrency | 12 | 8 | 4 | 0 | 0 |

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
| 1 | 29.763952 | 1886 | 63.365241 | 0 |
| 2 | 22.855559 | 1537 | 67.24841 | 0 |
| 3 | 29.604523 | 1947 | 65.766978 | 0 |

## Failures, exclusions and limitations

- No request failed.
- Excluded from speed summaries: concurrency-r1-c1: first_answer_s is not available for this request
- Excluded from speed summaries: performance-prompt-4k-r1: first_answer_s is not available for this request
- Prompt-prefix reuse is the shared template prefix only; the cache was not emptied between requests, and the expert cache stays warm and evolves. These are not cold-model measurements.
- Output caps include reasoning; a request that reaches its cap is `truncated` and fails its sanity check.
- The runner cannot see other programs on the machine, the repeat-stop and loop-recovery switches of the server, or the quantization repository's revision; see `missing` in results.json for every value it could not read.
- The server had answered 356 request(s) before this run.

## What the runner could not read

`strata bench run` left these null with a reason. They were read on the same machine by other means and are context, not runner output:

| Field | Value | How |
| --- | --- | --- |
| GPU | AMD Radeon RX 7800 XT (Navi 32, gfx1101) | `lspci` |
| GPU memory | 17 163 091 968 bytes (16 GiB) | `/sys/class/drm/card1/device/mem_info_vram_total` |
| PCIe link | PCIe 4.0 x16, `LnkSta: Speed 16GT/s, Width x16` | `lspci -vv -s 0a:00.0` |
| GPU driver | amdgpu in the kernel 6.17.0-42-generic; no separate driver version to report | kernel |
| HIP runtime | the engine component `0.1.94-linux-x86_64-hip-rx7900` (`BUILD.json`: source `release-0.2.42 20026432573c`, archs gfx1100/1101/1102), which carries its own `libamdhip64.so.7`; the host has ROCm tooling 6.2.4-139 installed, which the engine does not use | `BUILD.json` in the component folder, `hipconfig --version` on the host |
| Background load | an OpenCode agent session served by the same engine, plus the runner | `docker ps`, process list |

## Context

- One 16 GB RDNA3 card on Linux, the community Docker image `ghcr.io/niko1221/strata:0.2.44-rocm-gfx110x`. This is the report the "AMD RX 7000 series (RX 7900 XTX, 7900 XT, 7800 XT and similar, RDNA 3) on Linux or Windows" row in [TEST_REQUESTS.md](../TEST_REQUESTS.md) was asking for; "none yet" was the answer when the run started.
- The engine was not freshly loaded: it is the server this machine uses day to day (`MODEL=Q2_0`, `CONTEXT=196608`, `VISION=cpu`, `DRAFTING=dflash2`, `PARALLEL=1`, `STRATA_SET=conversation-cache-mib=12288`). The 196 608-token context and the Q2_0 quant are what fits a 16 GB card here, which is why the track is `custom`.
- Q2_0 and GSQ-RCO are the pack as Strata's own pinned feed delivers it; both shard SHA-256 values are in `results.json`.
- `PARALLEL=1` serialises requests, so the concurrent stage queues rather than decodes four ways; the agent session sharing the engine is the reason TTFT spread (3.49-8.63 s on the short case) is wider than the rates. Prompt and decode tok/s come from the engine's own timings and are not affected by queueing.
- Not tested here: a second card, another quant, the native Windows AMD build, or a fresh engine start.
