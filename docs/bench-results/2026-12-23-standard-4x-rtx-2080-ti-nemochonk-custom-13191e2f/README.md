# Strata standard benchmark: NVIDIA GeForce RTX 2080 Ti, NVIDIA GeForce RTX 2080 Ti, NVIDIA GeForce RTX 2080 Ti, NVIDIA GeForce RTX 2080 Ti

Protocol `strata-qwen38-thinking-v1-draft.1` (draft), run `20261223T163259Z-13191e2f`, started 2026-12-23T16:32:59Z. **Status: complete.**

Written by `strata bench run`. The machine-readable result is [results.json](results.json); every request, its raw usage and timings and the client event offsets are in [outputs.jsonl](outputs.jsonl).

## Hardware and software

- GPU: NVIDIA GeForce RTX 2080 Ti (22.0 GiB dedicated); NVIDIA GeForce RTX 2080 Ti (22.0 GiB dedicated); NVIDIA GeForce RTX 2080 Ti (22.0 GiB dedicated); NVIDIA GeForce RTX 2080 Ti (22.0 GiB dedicated)
- CPU: Intel(R) Xeon(R) CPU E5-2699 v4 @ 2.20GHz; RAM: 121.4 GiB
- Storage of the model files: nvme Lexar SSD NM620 2TB (nvme)
- OS: Ubuntu 26.04.1 LTS 7.0.0-48-generic; drivers: gpu-driver 595.112.07; runtime: cuda 13.2
- Strata commit: `ef5e480ea8ba1840166fe0882a563324096859d9`; engine strata-nemochonk-serve-0; source build
- Background work: none (dedicated Linux workstation; 4x RTX 2080 Ti 22GB idle prior to run; 280W power cap)

## Model and configuration

- Model: nemochonk-nano-95b-a7b; quantization UD-Q8_K_XL; revision 230bd63684ec5070de38c6feecec8ce2767de429; source revision not measured
- Files: `NemoChonk-Nano-95B-A7B-Preview-UD-Q8_K_XL-00001-of-00002.gguf` `6ec65a7884ab65aa...`; `NemoChonk-Nano-95B-A7B-Preview-UD-Q8_K_XL-00002-of-00002.gguf` `9186494fce5b6b12...`; `mmproj-BF16.gguf` `6bbdcc3e5c69bc90...`; `mtp-NemoChonk-Nano-95B-A7B-Preview-BF16.gguf` `fd94a3c4b2356cc4...`
- Track: **custom** (Custom source build michaljj/Strata@ef5e480ea (base 715c2c3b1): sm_75 WMMA/INT8 TC, opt-in S8_K Q8 dense (STRATA_NC_DENSE_Q8=1), Q4 draft head (STRATA_NC_DRAFT_HEAD=q4), 4-GPU TP=4+EP=4 with NVLink+PCIe AllReduce, Whole-Pass CUDA Graphs, and O(V) top-k heap in nc_sampling_dist; 262K BF16 KV, MTP d=2 adaptive, lookup 3, Pixtral mmproj)
- Context 262144 tokens; server capacity 1 slot(s)
- Sampling: temperature 1.0, top_p 0.95, top_k 20, min_p 0.0, presence_penalty 0.0, repetition_penalty 1.0, reasoning_effort xhigh; thinking on, preserved
- Engine options: `config.json`; chat template: `provenance/chat_template.jinja`

## Method

The frozen requests of `bench/prompts/standard-v1` (corpus `e75eff8b9feea04f...`) were sent over loopback HTTP, streaming, one at a time, in this order: 1 warm-up (excluded), 3 repetitions of the short, 4K and 16K prompts, and the twelve sanity checks. Prompt and decode speed are the engine's own `timings`; time to first token is the client's monotonic clock from dispatch to the first nonempty reasoning, answer or tool-call delta. No request was retried. Time after the model loaded: 0 min 59 s.

## Results

| Case | Prompt tok/s | Decode tok/s | TTFT s | First answer s | Total s | Capped |
| --- | --- | --- | --- | --- | --- | --- |
| short | n/a | 150.4 (146.5-150.6) n=3 | 0.08 (0.08-0.08) n=3 | not measured | 3.5 (3.5-3.6) n=3 | 3/3 |
| prompt-4k | 4566.8 (4481.5-4591.2) n=3 | 137.8 (136.9-141.9) n=3 | 0.71 (0.69-0.72) n=3 | not measured | 4.4 (4.3-4.4) n=3 | 3/3 |
| prompt-16k | 4238.7 (4088.1-4262.8) n=3 | 140.1 (126.7-140.9) n=3 | 2.92 (2.90-3.00) n=3 | not measured | 6.6 (6.5-6.9) n=3 | 3/3 |

Cells are median (min-max) n=samples. Short is a prompt of about 80 tokens: its prompt rate is dominated by the fixed cost of a request, so it is not shown; read prompt speed from prompt-4k and prompt-16k. Capped = requests that reached the 512-token cap, reasoning and answer together. A capped request's total time is the time to the cap, not to an answer, and it has no first-answer time when it was still reasoning.

| Phase | Planned | Completed | Truncated | Failed | Skipped |
| --- | ---: | ---: | ---: | ---: | ---: |
| warmup | 1 | 0 | 1 | 0 | 0 |
| performance | 9 | 0 | 9 | 0 | 0 |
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
- The server had answered no request before this run (a freshly loaded engine).
