# Strata standard benchmark: AMD Radeon RX 6800 XT

Protocol `strata-qwen38-thinking-v1-draft.1` (draft), run `20261202T124525Z-b53fabf0`, started 2026-12-02T12:45:25Z. **Status: nonconforming.**

Written by `strata bench run`. The machine-readable result is [results.json](results.json); every request, its raw usage and timings and the client event offsets are in [outputs.jsonl](outputs.jsonl).

This run is not a complete standard result:

- unexpected reuse of the user payload in performance-short-r1
- unexpected reuse of the user payload in performance-prompt-4k-r1
- unexpected reuse of the user payload in performance-prompt-16k-r1
- unexpected reuse of the user payload in performance-short-r2
- unexpected reuse of the user payload in performance-prompt-4k-r2
- unexpected reuse of the user payload in performance-prompt-16k-r2
- unexpected reuse of the user payload in performance-prompt-4k-r3
- unexpected reuse of the user payload in performance-prompt-16k-r3

## Hardware and software

- GPU: AMD Radeon RX 6800 XT (16.0 GiB dedicated)
- CPU: AMD Ryzen 5 5600X 6-Core Processor; RAM: 127.9 GiB
- Storage of the model files: ssd KINGSTON SA2000M81000G (nvme)
- OS: Windows 10.0.26300; drivers: gpu-driver 32.0.21045.29003; runtime: not measured
- Strata commit: `4560d03793482ef367294cfbd86a4df8d5679e72`; engine 0.1.70; release build
- Background work: Strata desktop app connected to the same server (1 slot); the agent conversation was idle during this run so no non-benchmark inference requests were issued while measuring

## Model and configuration

- Model: qwen3.8-flash-next-iq3_s; quantization IQ3_S; revision not measured; source revision not measured
- Files: `Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf` `4c1eb2ceb4915e11...`; `Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00002-of-00002.gguf` `316b46f3a2dbd68c...`; `draft_vocab.bin` `b1e1d3a7a9e4bf86...`; `expert-profile.bin` `8f59b4aa8873209d...`; `qwen3.8-flash-next-dflash2.q4_0.pack` `cda40d62d0eb8f37...`
- Track: **custom** (Engine 0.1.70-windows-x86_64-hip-rdna2 (release package, not a source build); HIP runtime 7.17 (amdhip64_7.dll 10.0.3686.0) shipped inside the engine package, no system ROCm installed; RX 6800 XT 16GB gfx1030 driver 32.0.21045.29003; Ryzen 5 5600X (AVX2 only); 127.9 GiB RAM; model on NVMe (KINGSTON SA2000M8 1TB); Qwen3.8-Flash-Next GSQ-RCO IQ3_S split GGUF (54.8 GB) + PLE gguf (28.8 GB, table pinned in RAM via --ple-io ram auto); prepared pack D:/models/packs/iq3_s; custom expert-profile.bin 24576 ranked pairs; deviating from setup defaults: --max-context 131072 --kv int8 --kv-resident 32768 --vram-reserve-mib 1536 --prompt-cache-spread --ple-gguf --draft dflash2 (q4_0-selq4 pack, --spec 6 --draft-conf 0.35, --draft-fallback none, no MTP layer served) --conversation-cache-mib 25344; expert cache auto -> 3968 slots 7.57 GiB, prompt path borrows 1444 slots (2.73 GiB); pcie_frac auto 0.55 -> 0.40; one serving slot (DFlash2 single-slot model))
- Context 131072 tokens; server capacity 1 slot(s)
- Sampling: temperature 1.0, top_p 0.95, top_k 20, min_p 0.0, presence_penalty 0.0, repetition_penalty 1.0, reasoning_effort xhigh; thinking on, preserved
- Engine options: `config.json`; chat template: `provenance/chat_template.jinja`

## Method

The frozen requests of `bench/prompts/standard-v1` (corpus `e75eff8b9feea04f...`) were sent over loopback HTTP, streaming, one at a time, in this order: 1 warm-up (excluded), 3 repetitions of the short, 4K and 16K prompts, and the twelve sanity checks. Prompt and decode speed are the engine's own `timings`; time to first token is the client's monotonic clock from dispatch to the first nonempty reasoning, answer or tool-call delta. No request was retried. Time after the model loaded: 2 min 52 s.

## Results

| Case | Prompt tok/s | Decode tok/s | TTFT s | First answer s | Total s | Capped |
| --- | --- | --- | --- | --- | --- | --- |
| short | n/a | 42.9 (42.9-42.9) n=1 | 1.67 (1.67-1.67) n=1 | 3.88 (3.88-3.88) n=1 | 10.7 (10.7-10.7) n=1 | 0/3 |
| prompt-4k | not measured | not measured | not measured | not measured | not measured | 3/3 |
| prompt-16k | not measured | not measured | not measured | not measured | not measured | 3/3 |

Cells are median (min-max) n=samples. Short is a prompt of about 80 tokens: its prompt rate is dominated by the fixed cost of a request, so it is not shown; read prompt speed from prompt-4k and prompt-16k. Capped = requests that reached the 512-token cap, reasoning and answer together. A capped request's total time is the time to the cap, not to an answer, and it has no first-answer time when it was still reasoning.

| Phase | Planned | Completed | Truncated | Failed | Skipped |
| --- | ---: | ---: | ---: | ---: | ---: |
| warmup | 1 | 0 | 1 | 0 | 0 |
| performance | 9 | 3 | 6 | 0 | 0 |
| sanity | 12 | 12 | 0 | 0 | 0 |
| concurrency | 12 | 2 | 10 | 0 | 0 |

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
| 1 | 50.407 | 1911 | 37.911401 | 0 |
| 2 | 53.531 | 1878 | 35.082476 | 0 |
| 3 | 56.578 | 2048 | 36.197815 | 0 |

## Failures, exclusions and limitations

- No request failed.
- Excluded from speed summaries: concurrency-r2-c1: first_answer_s is not available for this request
- Excluded from speed summaries: concurrency-r2-c4: first_answer_s is not available for this request
- Excluded from speed summaries: concurrency-r3-c2: first_answer_s is not available for this request
- Excluded from speed summaries: performance-prompt-16k-r1: unexpected cache reuse: 16382 cached tokens exceed the 55-token shared template prefix
- Excluded from speed summaries: performance-prompt-16k-r2: unexpected cache reuse: 16382 cached tokens exceed the 55-token shared template prefix
- Excluded from speed summaries: performance-prompt-16k-r3: unexpected cache reuse: 16382 cached tokens exceed the 55-token shared template prefix
- Excluded from speed summaries: performance-prompt-4k-r1: unexpected cache reuse: 4088 cached tokens exceed the 54-token shared template prefix
- Excluded from speed summaries: performance-prompt-4k-r2: unexpected cache reuse: 4088 cached tokens exceed the 54-token shared template prefix
- Excluded from speed summaries: performance-prompt-4k-r3: unexpected cache reuse: 4088 cached tokens exceed the 54-token shared template prefix
- Excluded from speed summaries: performance-short-r1: unexpected cache reuse: 72 cached tokens exceed the 50-token shared template prefix
- Excluded from speed summaries: performance-short-r2: unexpected cache reuse: 72 cached tokens exceed the 50-token shared template prefix
- Prompt-prefix reuse is the shared template prefix only; the cache was not emptied between requests, and the expert cache stays warm and evolves. These are not cold-model measurements.
- Output caps include reasoning; a request that reaches its cap is `truncated` and fails its sanity check.
- The runner cannot see other programs on the machine, the repeat-stop and loop-recovery switches of the server, or the quantization repository's revision; see `missing` in results.json for every value it could not read.
- The server had answered 69 request(s) before this run.

## Reporter notes: why this run is nonconforming (added by hand)

- This is the same hardware, model, quantization and configuration as
  `../2026-12-02-standard-rx-6800-xt-d7e9550b`, run 8 minutes later. The difference is that the reporter's agent
  conversation was deliberately idle during this run, so nothing evicted the parked conversation KV.
- The engine then served each corpus repetition almost entirely from cache: `prompt 4089 tokens = 4084 reused`,
  `prompt 16382 tokens = 16377 reused`, `prompt 16390 tokens = 16385 reused`, and the retrieval and tool-call
  sanity prompts likewise (for example `prompt 335 tokens = 330 reused`). Every one of those exceeds the 50-token
  shared template prefix, so the runner marked the performance phase invalid and excluded it. The evidence is
  kept, as the protocol requires.
- Consequence for this machine: with `--prompt-cache-spread` and `--conversation-cache-mib 25344` set, an idle
  server cannot produce conforming `standard-v1` prompt numbers, because the corpus repeats the same prompt three
  times. A way to flush the prompt and conversation cache between repetitions (or a per-request cache-bypass
  switch) would be needed for a quiet-machine run. This run contributes the concurrency stage only.
- The optional concurrency stage completed: three rounds of four simultaneous short requests on a one-slot
  server, 12 requests, 0 failed, round wall times 50.407 s, 53.531 s and 56.578 s.
- Scope of engine.log: it is the whole serve session of this instance (startup at 12:16Z, both runs, and the operator's agent traffic), so both run folders carry the same log on purpose. The corpus requests of this run are the ones listed in esults.json.
