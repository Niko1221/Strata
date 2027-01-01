# Strata standard benchmark: NVIDIA RTX PRO 4500 Blackwell

Protocol `strata-qwen38-thinking-v1-draft.1` (draft), run `20270101T081553Z-ee019cad`, started 2027-01-01T08:15:53Z. **Status: complete.**

Written by `strata bench run`. The machine-readable result is [results.json](results.json); every request, its raw usage and timings and the client event offsets are in [outputs.jsonl](outputs.jsonl).

## Hardware and software

- GPU: NVIDIA RTX PRO 4500 Blackwell (31.9 GiB dedicated)
- CPU: AMD Ryzen Threadripper 7960X 24-Cores; RAM: 61.0 GiB
- Storage of the model files: nvme CT1000P510SSD5 (nvme)
- OS: Ubuntu 26.04.1 LTS 7.0.0-48-generic; drivers: gpu-driver 595.112.07; runtime: cuda 13.2
- Strata commit: `0ad1f3d24c201765f14a0946cff9b4547b2c0daf`; engine 0.1.100; release build
- Background work: not measured

## Model and configuration

- Model: qwen4-35b-a3b-ultra; quantization Ultra; revision 7075570aadec5c33168c9295521d032bc2b83c48; source revision not measured
- Files: `Ultra.gguf` `966bd0b44daa9ce8...`
- Track: **custom** (Qwen4-35B-A3B Ultra on 2x RTX PRO 4500 Blackwell, tensor parallelism TP=2 (--parallel 1), 256K context, int8 KV, MTP, vision on)
- Context 262144 tokens; server capacity 1 slot(s)
- Sampling: temperature 1.0, top_p 0.95, top_k 20, min_p 0.0, presence_penalty 0.0, repetition_penalty 1.0, reasoning_effort xhigh; thinking on, preserved
- Engine options: `config.json`; chat template: `provenance/chat_template.jinja`

## Method

The frozen requests of `bench/prompts/standard-v1` (corpus `e75eff8b9feea04f...`) were sent over loopback HTTP, streaming, one at a time, in this order: 1 warm-up (excluded), 3 repetitions of the short, 4K and 16K prompts, and the twelve sanity checks. Prompt and decode speed are the engine's own `timings`; time to first token is the client's monotonic clock from dispatch to the first nonempty reasoning, answer or tool-call delta. No request was retried. Time after the model loaded: 0 min 41 s.

## Results

| Case | Prompt tok/s | Decode tok/s | TTFT s | First answer s | Total s | Capped |
| --- | --- | --- | --- | --- | --- | --- |
| short | n/a | 295.3 (258.8-295.8) n=3 | 0.09 (0.09-0.09) n=3 | not measured | 1.8 (1.8-2.1) n=3 | 3/3 |
| prompt-4k | 5281.4 (5103.0-5399.9) n=3 | 238.5 (231.7-249.0) n=3 | 0.79 (0.77-0.82) n=3 | 2.60 (2.60-2.60) n=1 | 2.9 (2.8-3.0) n=3 | 3/3 |
| prompt-16k | 5232.2 (5154.2-5234.4) n=3 | 256.8 (249.9-257.6) n=3 | 3.15 (3.15-3.20) n=3 | not measured | 5.2 (5.1-5.2) n=3 | 3/3 |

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
- Excluded from speed summaries: performance-prompt-4k-r2: first_answer_s is not available for this request
- Excluded from speed summaries: performance-prompt-4k-r3: first_answer_s is not available for this request
- Excluded from speed summaries: performance-short-r1: first_answer_s is not available for this request
- Excluded from speed summaries: performance-short-r2: first_answer_s is not available for this request
- Excluded from speed summaries: performance-short-r3: first_answer_s is not available for this request
- Prompt-prefix reuse is the shared template prefix only; the cache was not emptied between requests, and the expert cache stays warm and evolves. These are not cold-model measurements.
- Output caps include reasoning; a request that reaches its cap is `truncated` and fails its sanity check.
- The runner cannot see other programs on the machine, the repeat-stop and loop-recovery switches of the server, or the quantization repository's revision; see `missing` in results.json for every value it could not read.
- The server had answered 1 request(s) before this run.
