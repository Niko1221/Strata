# Strata standard benchmark: NVIDIA GeForce RTX 3060 Ti, NVIDIA GeForce RTX 3060 Ti, NVIDIA GeForce RTX 3080, NVIDIA GeForce RTX 3060 Ti, NVIDIA GeForce RTX 3070, NVIDIA GeForce RTX 3060 Ti

Protocol `strata-qwen38-thinking-v1-draft.1` (draft), run `20261213T192128Z-9bbe7602`, started 2026-12-13T19:21:28Z. **Status: nonconforming.**

Written by `strata bench run`. The machine-readable result is [results.json](results.json); every request, its raw usage and timings and the client event offsets are in [outputs.jsonl](outputs.jsonl).

This run is not a complete standard result:

- no model file could be hashed (a `--url` run cannot reach the test box's model files from the client)

Shared as a community report per `docs/COMMUNITY_BENCHMARKS.md` (the standard-v1 suite against a running server). Companion run at the box's mining-profile power caps: `../2026-12-13-community-6x-rtx-mixed-qwen4-35b/`; the two runs agree within ~1% on every speed figure.

## Hardware and software

- GPU: 4x NVIDIA GeForce RTX 3060 Ti 8 GB + 1x RTX 3080 10 GB + 1x RTX 3070 8 GB (~50 GiB total), one layer split across all six
- PCIe: each card at Gen2 x8 under load (platform ceiling 5 GT/s; board width x8 vs x16 port cap; Gen1 x8 at idle)
- CPU: Intel(R) Xeon(R) CPU E5640 @ 2.67GHz (16 CPUs); RAM: 125 GB
- Storage of the model files: not measured
- OS: Ubuntu 24.04.4 LTS, kernel 6.8.0-151-generic; drivers: 595.112.07; runtime: CUDA 12-era engine 0.1.74
- Strata: engine 0.1.74 on the test box (not a git checkout; commit unavailable). The benchmark CLIENT ran from a different machine on Strata tree commit `93dcccd0603f58fc07648f3b6b0336a618fbeae0`
- Power limits: all six cards at factory defaults (200/200/320/200/220/240 W). 45 samples at 10 s during the run ([power-samples.log](power-samples.log)): peak draw 92.9 / 69.6 / 172.8 / 84.2 / 78.0 / 74.9 W - all far below the limits, and the highest on a previously-100 W-capped card (92.9 W) is below that cap, so the companion capped run was not throttle-limited either
- Background work: mining workload stopped; GPU power limits raised to per-card factory defaults for this run

## Model and configuration

- Model: qwen4-35b-a3b-ud-q4_k_xl; quantization UD-Q4_K_XL; revision not measured; source revision not measured
- Files: not measured
- Run config (from the test box): `layer_split: auto`, `gpu: [0,1,2,3,4,5]`, KV int8, `--max-context 1048576`, `--kv-resident 20480`, `--prefill 4096`, `--expert-cache auto` with a fixed expert profile, MTP with `--spec 2`, vision on, PLE in RAM
- Track: **custom** (no notes given by the operator)
- Context 1048576 tokens; server capacity 1 slot(s)
- Sampling: temperature 1.0, top_p 0.95, top_k 20, min_p 0.0, presence_penalty 0.0, repetition_penalty 1.0, reasoning_effort xhigh; thinking on, preserved
- Engine options: `config.json`; chat template: `provenance/chat_template.jinja`

## Method

The frozen requests of `bench/prompts/standard-v1` (corpus `e75eff8b9feea04f...`) were sent over loopback HTTP, streaming, one at a time, in this order: 1 warm-up (excluded), 3 repetitions of the short, 4K and 16K prompts, and the twelve sanity checks. Prompt and decode speed are the engine's own `timings`; time to first token is the client's monotonic clock from dispatch to the first nonempty reasoning, answer or tool-call delta. No request was retried. Time after the model loaded: 3 min 6 s.

## Results

| Case | Prompt tok/s | Decode tok/s | TTFT s | First answer s | Total s | Capped |
| --- | --- | --- | --- | --- | --- | --- |
| short | n/a | 136.7 (131.3-138.6) n=3 | 0.68 (0.60-0.86) n=3 | not measured | 4.5 (4.4-4.5) n=3 | 3/3 |
| prompt-4k | 509.6 (500.2-510.7) n=3 | 136.5 (135.8-138.6) n=3 | 8.05 (8.01-8.17) n=3 | not measured | 11.8 (11.7-11.9) n=3 | 3/3 |
| prompt-16k | 958.8 (948.7-960.5) n=3 | 125.7 (123.9-133.9) n=3 | 17.14 (17.13-17.34) n=3 | 20.91 (20.91-20.91) n=1 | 21.2 (21.2-21.3) n=3 | 3/3 |

Cells are median (min-max) n=samples. Short is a prompt of about 80 tokens: its prompt rate is dominated by the fixed cost of a request, so it is not shown; read prompt speed from prompt-4k and prompt-16k. Capped = requests that reached the 512-token cap, reasoning and answer together. A capped request's total time is the time to the cap, not to an answer, and it has no first-answer time when it was still reasoning.

| Phase | Planned | Completed | Truncated | Failed | Skipped |
| --- | ---: | ---: | ---: | ---: | ---: |
| warmup | 1 | 0 | 1 | 0 | 0 |
| performance | 9 | 0 | 9 | 0 | 0 |
| sanity | 12 | 12 | 0 | 0 | 0 |
| concurrency | 0 | 0 | 0 | 0 | 0 |

Sanity checks: **9 of 12**.

| Case | Result | Reason |
| --- | --- | --- |
| I1 | pass | the expected JSON value |
| I2 | fail | the answer is not one strict JSON value (Expecting value: line 1 column 1 (char 0)) |
| I3 | fail | the answer is not one strict JSON value (Expecting value: line 1 column 1 (char 0)) |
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
- The server had answered 22 request(s) before this run.
