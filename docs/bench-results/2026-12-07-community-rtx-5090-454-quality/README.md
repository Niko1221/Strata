# RTX 5090 quality and latency on 454 questions with Strata MTP and vLLM

On 2026-12-07 UTC, enabling multi-token prediction (MTP) on Qwen4-35B-A3B kept all 454 final answers byte-identical on this RTX 5090. The full question set took 1,180.49 s with MTP and 1,608.21 s without it, a reduction of 427.72 s (26.6%) in one run per configuration. The automatic conversation cache also changed from 1,280 to 1,536 MiB. This community measurement uses the 454-question workload introduced in [the RTX 4070 quality report](../2026-12-06-community-rtx-4070-qwen4-35b-a3b-ud-q4-k-xl/quality/README.md).

## Quality and cost

| Deployment | HumanEval /164 | GSM8K /150 | MMLU-Pro /140 | Correct /454 | Hit output cap | Full set (s) | Peak GPU (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A1 · Strata UD-Q4_K_XL, MTP off | 156 | 146 | 115 | 417 | 0 | 1,608.21 | 27,444 |
| A2 · Same weights, MTP K=3 | 156 | 146 | 115 | 417 | 0 | 1,180.49 | 28,148 |
| A3 · vLLM Qwen3.8-27B-NVFP4 | 160 | 144 | 112 | 416 | 16 | 13,030.19 | 31,047 |

A1 and A2 each read 74,796 fresh prompt tokens with zero reported prefix reuse across the formal requests. They produced the same completion-token count on every question (267,650 tokens each in total). A2 accepted 149,124 of 176,899 offered draft tokens (84.3%). Median engine decode speed was 251.44 and 418.45 tokens/s respectively. A3 exposed no equivalent engine timing. Full-set time runs from the first request start to the last request end and includes gaps between requests. Startup and both warmups are timed separately. [Per-request measurements](requests.csv) · [Session measurements](sessions.csv)

A3 reached its 16,384-token cap on four HumanEval and twelve MMLU-Pro questions, eight of them in law. Each stream ended with `finish_reason=length` and no final answer. Those 16 questions used 262,144 completion tokens and 4,609.46 s. All count as wrong, alongside 22 answered incorrectly. A3 uses a different model, tokenizer, quantization, chat template, runtime and reasoning-budget policy. Its result describes this deployment. [Scoring inputs](answers/) · [Model and deployment records](deployments.json)

## Latency on the same 12 questions

Each cell gives the median paired difference in seconds and the 25th to 75th percentiles. A negative value means the first named deployment was faster. TTFT measures time to the first nonempty reasoning or answer text. Every measured stream began with reasoning. First answer measures time to the first nonempty final-answer text. Total measures the whole request at the client.

| Difference | Completed pairs | TTFT | First answer | Total |
| --- | ---: | ---: | ---: | ---: |
| A2 minus A1, round 1 | 12 | −0.489 [−0.886, +0.160] | −0.654 [−1.055, +0.090] | −0.887 [−1.416, −0.288] |
| A2 minus A1, rounds 2–3 | 24 | +0.076 [−0.650, +0.426] | −0.041 [−0.879, +0.259] | −0.435 [−1.209, +0.068] |
| A3 minus A2, rounds 1–3 | 33 | −1.454 [−1.913, −1.004] | +1.915 [+0.693, +3.363] | +2.569 [+1.957, +5.920] |

A1 had 1,280 MiB of conversation cache in round 1 and 1,536 MiB in rounds 2–3. A2 had 1,536 MiB throughout. Only requests completed by both deployments on the same question and round enter this table. `mmlupro/2807` reached the cap on A3 in all three rounds (290.71, 291.10 and 291.51 s). All 108 requests are in the data. [Recompute the tables](summarize.py)

## Hardware and method

- One RTX 5090 (32,607 MiB), driver 610.88, Ryzen 9 9950X (16 cores, 32 threads), 61.6 GiB host RAM and 30.2 GiB visible in Ubuntu on WSL2. The desktop was idle when the measurements began. GPU peaks are whole-device readings sampled about once a second during each session, including startup. Storage performance, PCIe link, clocks and power limits were unrecorded. [Resource samples](resources.csv.gz)
- Strata engine 0.1.75.2, Release CUDA 13.0.2 build for `sm_120`, `q4_lite`, 32,768-token context, INT8 KV, 4,096-token prefill, high reasoning effort and lookup drafting off. Both deployments held all 10,240 experts in a 20,400 MiB expert cache. A2 used the Q8_0 MTP sidecar prepared from the BF16 checkpoint with `--spec 3 --spec-min-p 0.5`. A3 ran vLLM 0.34.0 with its `qwen3` parser, 32,768-token context and default reasoning budget. [Measured Strata revision](https://github.com/Niko1221/Strata/commit/209be8e612f987e3f1ccb76f74e2dd16368106eb) · [Launch settings](deployments.json)
- Each deployment answered all 164 HumanEval questions, 150 seeded GSM8K questions and 10 per MMLU-Pro category. One streamed request ran at a time with temperature 0, a 16,384-token output cap and one user message. Each launch used two warmups. The full runs followed A1, A2, A3. Three additional rounds rotated that order on the first four questions per suite. The 36 pilot requests are available separately. Each launch started a fresh service and retained OS and compiler caches.
- The first A3 pilot launch failed before issuing a question. Triton could not locate the Ubuntu Python development header. After exposing the header to the compiler, the successful pilot took 1,151.56 s to become ready, including FlashInfer compilation. The formal A3 launch took 78.05 s. [Startup log excerpts](service-excerpts.txt)

The full corpus ran once per deployment on one machine. The 12-question timings describe this fixed subset. The draft standard suite, other hardware, concurrent clients and alternate reasoning budgets were outside these runs. [Reproduction and data fields](REPRODUCE.md) · [Community benchmark guide](../../COMMUNITY_BENCHMARKS.md)
