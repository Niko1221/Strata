# Strata standard benchmark: NVIDIA GeForce RTX 4080 SUPER

Protocol `strata-qwen38-thinking-v1-draft.1` (draft), run `20261204T083540Z-2920d30a`, started 2026-12-04T08:35:40Z. **Status: complete.**

Written by `strata bench run`. The machine-readable result is [results.json](results.json); every request, its raw usage and timings and the client event offsets are in [outputs.jsonl](outputs.jsonl).

## Hardware and software

- GPU: NVIDIA GeForce RTX 4080 SUPER (16.0 GiB dedicated)
- CPU: AMD Ryzen 9 7950X3D 16-Core Processor; RAM: 127.7 GiB
- Storage of the model files: ssd Samsung SSD 980 PRO 2TB (nvme)
- OS: Windows 10.0.26300; drivers: gpu-driver 621.47; runtime: cuda 13.5
- Strata commit: `781d7d55abe30e99eb9394a8601f68536cf99f6c`; engine 0.1.73; release build
- Background work: Windows desktop; Discord and browser idle

## Model and configuration

- Model: qwen3.8-flash-next-unsloth-ud-q4_k_xl; quantization UD-Q4_K_XL; revision f5d175de2cf7f720d45d6064019a81fcf056e986; source revision 812d96e10a0dd82b69d749e68693698cf6c36daa
- Files: `Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf` `4448186216b3af4c...`; `Qwen3.8-Flash-Next-UD-Q4_K_XL-00002-of-00004.gguf` `3f342f1c1580473f...`; `Qwen3.8-Flash-Next-UD-Q4_K_XL-00003-of-00004.gguf` `56758f40269cad5c...`; `Qwen3.8-Flash-Next-UD-Q4_K_XL-00004-of-00004.gguf` `753bda48b98ba4f1...`; `draft_vocab_cyrillic.bin` `25d7fd1670a2e0ec...`; `expert-profile.bin` `8f59b4aa8873209d...`; `qwen3.8-flash-next-dflash2.q4_0.pack` `cda40d62d0eb8f37...`
- Track: **custom** (0.2.25 release build (engine 0.1.73); operator tuning: --pool-workers 14, --kv-resident 32768, --prompt-cache-spread, --pcie-frac 0.35, STRATA_NV_CHUNK=16, STRATA_PREFILL_CPU_SHARE=0, STRATA_ROUTE_TAIL_SKIP=0, DFlash2 drafter --spec 6 --draft-conf 0.8 with Cyrillic draft vocab (58963 ids), conversation cache 32512 MiB + 32 GiB SSD tier, Control thorough tune 2026-11-24)
- Context 262144 tokens; server capacity 1 slot(s)
- Sampling: temperature 1.0, top_p 0.95, top_k 20, min_p 0.0, presence_penalty 0.0, repetition_penalty 1.0, reasoning_effort xhigh; thinking on, preserved
- Engine options: `config.json`; chat template: `provenance/chat_template.jinja`

## Method

The frozen requests of `bench/prompts/standard-v1` (corpus `e75eff8b9feea04f...`) were sent over loopback HTTP, streaming, one at a time, in this order: 1 warm-up (excluded), 3 repetitions of the short, 4K and 16K prompts, and the twelve sanity checks. Prompt and decode speed are the engine's own `timings`; time to first token is the client's monotonic clock from dispatch to the first nonempty reasoning, answer or tool-call delta. No request was retried. Time after the model loaded: 2 min 44 s.

## Results

| Case | Prompt tok/s | Decode tok/s | TTFT s | First answer s | Total s | Capped |
| --- | --- | --- | --- | --- | --- | --- |
| short | n/a | 53.5 (52.9-54.2) n=3 | 1.23 (1.03-1.45) n=3 | 3.36 (2.81-3.64) n=3 | 8.1 (7.9-8.4) n=3 | 0/3 |
| prompt-4k | 1317.3 (1257.0-1318.7) n=3 | 51.9 (51.0-56.3) n=3 | 3.16 (3.14-3.30) n=3 | 7.92 (6.75-8.70) n=3 | 13.1 (12.2-13.2) n=3 | 3/3 |
| prompt-16k | 2612.5 (2608.1-2618.1) n=3 | 51.5 (50.4-54.3) n=3 | 6.33 (6.31-6.33) n=3 | 13.19 (11.14-14.95) n=3 | 16.2 (15.7-16.5) n=3 | 3/3 |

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
- Prompt-prefix reuse is the shared template prefix only; the cache was not emptied between requests, and the expert cache stays warm and evolves. These are not cold-model measurements.
- Output caps include reasoning; a request that reaches its cap is `truncated` and fails its sanity check.
- The runner cannot see other programs on the machine, the repeat-stop and loop-recovery switches of the server, or the quantization repository's revision; see `missing` in results.json for every value it could not read.
- The server had answered 33 request(s) before this run.
