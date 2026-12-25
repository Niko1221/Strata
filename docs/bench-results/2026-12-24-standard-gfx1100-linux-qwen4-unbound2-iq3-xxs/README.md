# [Benchmark] RX 7900 XTX (gfx1100, Linux) / Qwen4-35B-A3B Unbound v2.0 IQ3_XXS-Paired / Community — standard protocol, tuned daily-driver config

Protocol `strata-qwen38-thinking-v1-draft.1` (draft), run `20261225T042525Z-2f1a31e0`, started 2026-12-25T04:25:25Z. **Status: complete.**

Written by `strata bench run`. The machine-readable result is [results.json](results.json); every request, its raw usage and timings and the client event offsets are in [outputs.jsonl](outputs.jsonl).

## What this report adds

First **standard-protocol** result on gfx1100 under **Linux/RADV** for Qwen4-35B-A3B (the other XTX Qwen4 reports — #8330, #8247, #8136, #8288 — are Windows/HIP or hand-rolled harnesses). The model is a third-party fine-tune, `nokeepai/Qwen4-35B-A3B-Unbound-GGUF` v2.0 `IQ3_XXS-Paired`, run through a hand-tuned daily-driver config on a 64 GB-RAM desktop that keeps its display on the same card. Headline medians: **173.2 tok/s** short-chat decode, **3133.6 / 3240.6 tok/s** prefill at 4K / 16K prompts, **161.3 / 152.3 tok/s** decode after those prompts, 11/12 sanity checks. Every performance request reached the protocol's 512-token cap with thinking on at xhigh effort, so the decode figures are decode-while-reasoning and most first-answer times are unmeasured — labelled in the tables below.

## Hardware and software

- GPU: AMD Radeon RX 7900 XTX
- CPU: AMD Ryzen 7 9800X3D 8-Core Processor; RAM: 62.2 GiB
- Storage of the model files: NVMe (not measured by the runner)
- OS: EndeavourOS 7.3.9-zen1-1-zen; drivers: gpu-driver 7.3.9-zen1-1-zen; runtime: rocm 10.2.0
- Strata commit: `887a6b2f5343d7f373a581aff7ab8bf872416643`; engine 0.1.94; release build
- Background work: desktop session on the same GPU; `--vram-reserve-mib 4096` was chosen specifically to keep that headroom. No swap and no zram on this machine.
- Engine 0.1.94 is an **auto-update** from the 0.1.93 the install record was written against (2026-12-24); verified from `/proc/<pid>/cmdline`, not from the record file, which shows stale values.

## Model and configuration

- Model: qwen4-35b-a3b-custom-unbound-gguf-xxs; quantization IQ3_XXS-Paired; revision v2.0; source revision not measured
- Files: `Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf` `419b93856e79a6f2...`; `expert-profile-40x256.bin` `2d2b771dcf90d3a9...`; `trunk40-UD-IQ3_XXS.gguf` `aef16b2da36b07b8...`
- Provenance: `nokeepai/Qwen4-35B-A3B-Unbound-GGUF` v2.0, `IQ3_XXS-Paired` — trunk shard 1 (16,806,584,576 B, sha256 `c1be6275fae3b754819343314f83a7157fdf91edafe1a63f789f5498700ccef9`), shared PLE shard 2 (11,520,258,240 B, sha256 `419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4`, the file the runner lists under its PLE name), and the MTP sidecar `mtp-Qwen4-35B-A3B-Unbound-Q8_0.gguf` (2,005,577,408 B, sha256 `da1e1bd6ea6e8067e565952851714ce7c13bd1bb4f4e6ed40f4b135377cb8d91`). All three SHA-256 verified against the repo's `MANIFEST.tsv` at install time. The `-Paired` build was chosen so gate/up tensor quant types match and the fused MoE kernels run without a dequant fallback.
- Installed with `strata install --family qwen4-35b-a3b --model UD-IQ3_XXS --gguf-dir <folder> --custom-label unbound-gguf-xxs --context 1048576 --kv q4_0 --vram-reserve-mib 4096 --vision no --mtp on --no-start`, then the record was hand-patched to the exact tuning below.
- Track: **default** (no notes given by the operator)
- Context 1048576 tokens; server capacity 1 slot(s)
- Tuned config (engine command line, verified per run): `--spec 3 --spec-min-p 0.5 --batch 1 --kv-resident 20480 --prefill 4096 --expert-cache auto --kv q4_0 --max-context 1048576 --vram-reserve-mib 4096`, MTP sidecar on (`drafting auto`, `qwen4_mtp_spec 3`), `reasoning_loop_recovery: recover`, vision off. `STRATA_KV_GROW=1` is set but inert on this topology (the engine refuses `--kv-grow` on a single-GPU full-K/V profile).
- Sampling: temperature 1.0, top_p 0.95, top_k 20, min_p 0.0, presence_penalty 0.0, repetition_penalty 1.0, reasoning_effort xhigh; thinking on, preserved
- Engine options: `config.json`; chat template: `provenance/chat_template.jinja`

## Method

The frozen requests of `bench/prompts/standard-v1` (corpus `e75eff8b9feea04f...`) were sent over loopback HTTP, streaming, one at a time, in this order: 1 warm-up (excluded), 3 repetitions of the short, 4K and 16K prompts, and the twelve sanity checks. Prompt and decode speed are the engine's own `timings`; time to first token is the client's monotonic clock from dispatch to the first nonempty reasoning, answer or tool-call delta. No request was retried. Time after the model loaded: 1 min 6 s.

## Results

| Case | Prompt tok/s | Decode tok/s | TTFT s | First answer s | Total s | Capped |
| --- | --- | --- | --- | --- | --- | --- |
| short | n/a | 173.2 (160.3-173.5) n=3 | 0.18 (0.17-0.21) n=3 | not measured | 3.1 (3.1-3.4) n=3 | 3/3 |
| prompt-4k | 3133.6 (3107.7-3153.8) n=3 | 161.3 (158.3-166.5) n=3 | 1.31 (1.30-1.32) n=3 | 2.96 (2.56-3.11) n=3 | 4.5 (4.4-4.5) n=3 | 3/3 |
| prompt-16k | 3240.6 (3188.4-3241.4) n=3 | 152.3 (151.6-160.1) n=3 | 5.06 (5.06-5.15) n=3 | 8.40 (8.40-8.40) n=1 | 8.4 (8.3-8.4) n=3 | 3/3 |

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

## Comparison with other RX 7900 XTX (gfx1100) reports

Same card, different quants and harnesses — decode is not strictly like-for-like, but it is the same GPU:

| Report | OS | Model / quant | Decode short / 4K / 16K | Prefill 4K / 16K |
|---|---|---|---|---|
| [#8247](https://github.com/Niko1221/Strata/issues/8247) | Windows | UD-IQ4_XS (engine 0.1.74 hip-rdna3) | 134.2 short | 2356 / 2679 |
| [#8288](https://github.com/Niko1221/Strata/issues/8288) | Linux | UD-IQ4_XS (engine 0.1.75.1 linux hip) | 128 / 120 / 113 | 2441 / 2725 |
| [#8330](https://github.com/Niko1221/Strata/issues/8330) | Windows, 32 GB RAM | UD-Q4_K_XL (engine 0.1.75.1, MTP on) | 116.3 / 112.2 | 3393 @3K / 3766 @61K |
| [#8136](https://github.com/Niko1221/Strata/issues/8136) | Windows | GGUF build | 138–160 | 2401–2610 |
| **this report** | Linux | Unbound v2.0 IQ3_XXS-Paired | **173.2 / 161.3 / 152.3** | **3134 / 3241** |

This is the highest Qwen4-35B-A3B decode on this card in any community report, and the first under the standard protocol on Linux; prefill is competitive with #8330's tuned arm at comparable lengths. The sibling fine-tune (Unbound 1.4, same trunk and tuning, [its own report](../2026-12-24-standard-gfx1100-linux-qwen4-unbound14-iq3-xxs/README.md)) measured 172.2 / 153.0 / 157.5 — the v2.0 weights' +7.7% is inside this method's noise floor at equal config.

## Context for comparability

- Same trunk size and tuning, the previous install of this model (Unbound **1.4** UD-IQ3_XXS, same machine) measured a **157.6 tok/s** median over 15 runs with the same 3-run method — the v2.0 weights are worth **+7.7%** at equal config. The hybrid `.strata` tier path for the same model runs 75–79 tok/s (Q4S experts mmap through page cache); the GGUF path used here is the fast path.
- The stock Unsloth UD-IQ3_XXS workhorse previously measured **181.2 tok/s** decode on this card (sub-4K-prompt speed suite, three tuning campaigns: 108.3 → 119.6 → 181.2 via `--kv-resident 20480` ≈ +38% and `--kv q4_0` on top ≈ +17%). That model directory is no longer on this machine, so it is not part of this report; the 173.2 here is the fine-tune under the same tuning, measured with the standard protocol.
- Only one strata server can run at a time on this machine (two sessions cannot coexist in VRAM), so this run had the machine otherwise idle apart from the desktop.

## Failures, exclusions and limitations

- No request failed.
- Sanity I2 failed on format, not content: the answer was the correct JSON value `[-4, 1, 2, 9]` wrapped in a ```json fence; the checker requires one bare strict JSON value. Same pattern as the R9700 report's failures.
- Every performance request reached the 512-token cap (thinking on, xhigh effort), so first-answer times are unmeasured for the capped cases and the decode figures are decode-while-reasoning.
- Excluded from speed summaries: performance-prompt-16k-r1: first_answer_s is not available for this request
- Excluded from speed summaries: performance-prompt-16k-r3: first_answer_s is not available for this request
- Excluded from speed summaries: performance-short-r1: first_answer_s is not available for this request
- Excluded from speed summaries: performance-short-r2: first_answer_s is not available for this request
- Excluded from speed summaries: performance-short-r3: first_answer_s is not available for this request
- Prompt-prefix reuse is the shared template prefix only; the cache was not emptied between requests, and the expert cache stays warm and evolves. These are not cold-model measurements.
- Output caps include reasoning; a request that reaches its cap is `truncated` and fails its sanity check.
- The runner cannot see other programs on the machine, the repeat-stop and loop-recovery switches of the server, or the quantization repository's revision; see `missing` in results.json for every value it could not read.
- The server had answered no request before this run (a freshly loaded engine).
