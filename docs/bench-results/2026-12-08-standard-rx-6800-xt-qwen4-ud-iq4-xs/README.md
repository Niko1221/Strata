# [Benchmark] Qwen4-35B-A3B UD-IQ4_XS on RX 6800 XT (gfx1030): `--kv fp16` beats `--kv q4_0` on prefill, standard results on engine 0.1.76

> Reported by @polo7261 (run by `strata bench run`, track custom).

Protocol `strata-qwen38-thinking-v1-draft.1` (draft), run `20261208T205357Z-cbdbbd80`, started 2026-12-08T20:53:57Z. **Status: complete.**

Context for this run (see also issue #8438, measured on the same card with engine 0.1.74.1):

- `--kv fp16` with `--kv-resident 32768` cells: prefill 1,245.7 tok/s at 4K and 1,301.8 tok/s at 16K, decode 62.0-62.5 tok/s (medians, thinking on at effort xhigh; the model card's sampling).
- An A/B against `--kv q4_0` on the same box (custom Balanced-abliterated `.strata` build, plain decode, no MTP): q4_0 39.5 tok/s vs fp16 57.3 tok/s sustained over 2,000-token answers — fp16 KV was the faster KV format on this RDNA2 card for both prefill and decode.
- MTP could not engage on engine 0.1.76 with the draft-layer files on disk (`experts.bin` size mismatch: got 707,788,800 B, expected 226,492,416 B — the pre-0.2.29 drafter against the post-0.2.29 engine); the engine fell back to plain decode, which is what these numbers measure.
- Engine 0.1.75.1 (`strata-q4-lite` and `strata`) SIGSEGVs at startup on this box since 2026-12-08 (reproduced five times, also with VRAM idle; the same binary served on 12-06/12-07); 0.1.76 is clean, so these results are on 0.1.76.


Written by `strata bench run`. The machine-readable result is [results.json](results.json); every request, its raw usage and timings and the client event offsets are in [outputs.jsonl](outputs.jsonl).

## Hardware and software

- GPU: AMD Radeon RX 6800 XT
- CPU: Intel(R) Xeon(R) CPU E5-2682 v4 @ 2.50GHz; RAM: 62.6 GiB
- Storage of the model files: nvme WDS500G3X0C-00SJG0 (nvme)
- OS: Ubuntu 24.04.4 LTS 7.0.0-44-generic; drivers: gpu-driver 7.0.0-44-generic; runtime: rocm 6.4.0-47
- Strata commit: `e1fa6a33bd11fb906cc256f83fb0851dfa2f3f57`; engine 0.1.76; release build
- Background work: not measured

## Model and configuration

- Model: qwen4-35b-a3b-ud-iq4_xs; quantization UD-Q4_K_XL; revision not measured; source revision not measured
- Files: `Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf` `419b93856e79a6f2...`; `expert-profile-40x256.bin` `2d2b771dcf90d3a9...`; `trunk40-UD-IQ4_XS.gguf` `2d1d1cd54a2020ad...`
- Track: **custom** (RX 6800 XT 16GB, UD-IQ4_XS, kv fp16 kv-resident 32768, expert-cache auto, prefill 4096, no MTP, engine 0.1.76)
- Context 262144 tokens; server capacity 1 slot(s)
- Sampling: temperature 1.0, top_p 0.95, top_k 20, min_p 0.0, presence_penalty 0.0, repetition_penalty 1.0, reasoning_effort xhigh; thinking on, preserved
- Engine options: `config.json`; chat template: `provenance/chat_template.jinja`

## Method

The frozen requests of `bench/prompts/standard-v1` (corpus `e75eff8b9feea04f...`) were sent over loopback HTTP, streaming, one at a time, in this order: 1 warm-up (excluded), 3 repetitions of the short, 4K and 16K prompts, and the twelve sanity checks. Prompt and decode speed are the engine's own `timings`; time to first token is the client's monotonic clock from dispatch to the first nonempty reasoning, answer or tool-call delta. No request was retried. Time after the model loaded: 2 min 55 s.

## Results

| Case | Prompt tok/s | Decode tok/s | TTFT s | First answer s | Total s | Capped |
| --- | --- | --- | --- | --- | --- | --- |
| short | n/a | 62.0 (60.3-62.9) n=3 | 0.53 (0.38-0.64) n=3 | not measured | 8.7 (8.6-9.1) n=3 | 3/3 |
| prompt-4k | 1245.7 (1243.8-1246.9) n=3 | 62.5 (61.8-63.3) n=3 | 3.29 (3.29-3.30) n=3 | not measured | 11.5 (11.4-11.6) n=3 | 3/3 |
| prompt-16k | 1301.8 (1299.1-1307.7) n=3 | 61.9 (61.8-62.5) n=3 | 12.61 (12.55-12.64) n=3 | not measured | 20.8 (20.8-20.9) n=3 | 3/3 |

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
| I3 | fail | the answer is not one strict JSON value (Expecting value: line 1 column 1 (char 0)) |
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
- The server had answered 3 request(s) before this run.
