# Strata standard benchmark: Intel Arc Pro B70 / Swift Qwen4-35B-A3B Q4_K_XL

Protocol `strata-qwen38-thinking-v1-draft.1` (draft), run `20261216T025753Z-e545e138`, started 2026-12-16T02:57:53Z. **Status: complete.**

Written by `strata bench run`. The machine-readable result is [results.json](results.json); every request, its raw usage and timings and the client event offsets are in [outputs.jsonl](outputs.jsonl). The reporter added the hardware details below after the run because the runner's Windows GPU probe did not recognise an Intel Arc; see [NOTES.md](NOTES.md).

## Hardware and software

- GPU: Intel(R) Arc(TM) Pro B70 Graphics, 32 GB dedicated (32,558 MiB reported by the driver); graphics driver 32.0.101.9175; Level Zero driver 1.17.39894.6; power limit not measured
- CPU: Intel(R) Core(TM) i9-9900 CPU @ 3.10GHz (8 cores, 16 threads); RAM: 63.8 GiB (64 GB)
- Storage of the model files: F: Samsung PSSD T5 EVO (USB SSD, exFAT); the runner also listed the other attached USB SSD, Samsung PSSD T7
- OS: Windows 11 Home 10.0.26300; drivers: Intel graphics 32.0.101.9175; runtime: SYCL (Intel oneAPI, engine package `release-0.1.81-sycl-win`, AOT `bmg-g31`)
- Strata commit: `c6957016d3345de2c4e1c8121cbf5f11dc6e0250`; engine 0.1.81; release build (Strata Terminal 0.1.77 runner; official Intel Windows SYCL engine 0.1.81 package from Strata v0.2.32)
- Background work: Windows 11 desktop session; opencode CLI running on the same machine; capture proxy idle; no other inference client active
- Runner JSON note: `results.json` has `hardware.gpus: []` and `software.drivers`/`software.runtime` as `null` because the Windows runner did not detect the Intel GPU or SYCL runtime; the values above come from Windows, the engine log and the engine package's `engine-component.json`

## Model and configuration

- Model: swift-qwen4-35b-a3b-q4_k_xl (UkisAI Swift Qwen4-35B-A3B, a fine-tune of Qwen4-35B-A3B); quantization Q4_K_XL; revision 660ec6cb76afef682697c24d03c331ee2d9c0d05; source revision b4be5d497ee6c2ac6312aa32f88fdfead364422e
- Files: `Swift-Qwen4-35B-A3B-Q4_K_XL-00001-of-00002.gguf` `c0b1a1570b8bb9bc...`; `Swift-Qwen4-35B-A3B-Q4_K_XL-00002-of-00002.gguf` `419b93856e79a6f2...`; `expert-profile-40x256.bin` `2d2b771dcf90d3a9...`; `swift-trunk40.gguf` `c94074c4b0991292...`
- Track: **custom** (Custom daily-driver config: official Intel SYCL engine 0.1.81 package (q4_lite) with local split Q4_K_XL pack (trunk40 + PLE shard + expert-profile-40x256.bin), MTP head qwen4-rt-1207, --spec 4 --spec-min-p 0.5, --max-context 262144, --kv int8 --kv-resident 32768, --conversation-cache-mib 4096, --prefill 4096, --vram-reserve-mib 512; vision enabled (GPU SYCL reader); pack tokenizer.json pre label qwen4 changed to qwen35 (same regex) and working Qwen4 chat_template.jinja used; engine guard stopped for the run, capture proxy on 8081 idle and not used by the benchmark)
- Context 262144 tokens; server capacity 1 slot(s)
- Sampling: temperature 1.0, top_p 0.95, top_k 20, min_p 0.0, presence_penalty 0.0, repetition_penalty 1.0, reasoning_effort xhigh; thinking on, preserved
- Vision: enabled (own SYCL reader on the GPU, loaded in 3.0 s, 1062 MiB of GPU memory); not used by this benchmark
- Engine options: `config.json`; chat template: `provenance/chat_template.jinja`

## Method

The frozen requests of `bench/prompts/standard-v1` (corpus `e75eff8b9feea04f...`) were sent over loopback HTTP, streaming, one at a time, in this order: 1 warm-up (excluded), 3 repetitions of the short, 4K and 16K prompts, and the twelve sanity checks. Prompt and decode speed are the engine's own `timings`; time to first token is the client's monotonic clock from dispatch to the first nonempty reasoning, answer or tool-call delta. No request was retried. Time after the model loaded: 1 min 50 s. The optional concurrency stage was not selected.

## Results

| Case | Prompt tok/s | Decode tok/s | TTFT s | First answer s | Total s | Capped |
| --- | --- | --- | --- | --- | --- | --- |
| short | n/a | 112.2 (99.9-118.3) n=3 | 0.34 (0.30-0.36) n=3 | not measured | 4.9 (4.7-5.4) n=3 | 3/3 |
| prompt-4k | 1761.8 (1476.9-1765.3) n=3 | 100.8 (94.5-110.1) n=3 | 2.34 (2.33-2.80) n=3 | 5.67 (5.67-5.67) n=1 | 7.4 (7.0-8.2) n=3 | 3/3 |
| prompt-16k | 2083.2 (2080.5-2084.3) n=3 | 98.0 (96.2-99.7) n=3 | 7.92 (7.91-7.92) n=3 | 11.16 (11.16-11.16) n=1 | 13.1 (13.0-13.2) n=3 | 3/3 |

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
- Excluded from speed summaries: performance-prompt-16k-r3: first_answer_s is not available for this request
- Excluded from speed summaries: performance-prompt-4k-r1: first_answer_s is not available for this request
- Excluded from speed summaries: performance-prompt-4k-r3: first_answer_s is not available for this request
- Excluded from speed summaries: performance-short-r1: first_answer_s is not available for this request
- Excluded from speed summaries: performance-short-r2: first_answer_s is not available for this request
- Excluded from speed summaries: performance-short-r3: first_answer_s is not available for this request
- Prompt-prefix reuse is the shared template prefix only; the cache was not emptied between requests, and the expert cache stays warm and evolves. These are not cold-model measurements.
- Output caps include reasoning; a request that reaches its cap is `truncated` and fails its sanity check.
- The runner cannot see other programs on the machine, the repeat-stop and loop-recovery switches of the server, or the quantization repository's revision; see `missing` in results.json for every value it could not read.
- The server had answered no request before this run (a freshly loaded engine).
- Sanity I2 and R4 both returned the correct JSON value but inside Markdown ```` ```json ```` fences, which the protocol's strict no-fence parser rejects; see [NOTES.md](NOTES.md) for the final answers.
- One run on one machine; the optional concurrency stage was not run. This is a custom-track draft run of a Qwen4-35B-A3B fine-tune under the draft `qwen3.8-flash-next-thinking` profile settings, not an approved-manifest entry.
