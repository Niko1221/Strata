# Strata standard benchmark: AMD Radeon RX 6800 XT

Protocol `strata-qwen38-thinking-v1-draft.1` (draft), run `20261230T002119Z-315107bd`, started 2026-12-30T00:21:19Z. **Status: nonconforming.**

Written by `strata bench run`. The machine-readable result is [results.json](results.json); every request, its raw usage and timings and the client event offsets are in [outputs.jsonl](outputs.jsonl).

This run is not a complete standard result:

- no model file could be hashed

## Hardware and software

- GPU: AMD Radeon RX 6800 XT (16.0 GiB dedicated)
- CPU: AMD Ryzen 7 9800X3D 8-Core Processor; RAM: 61.7 GiB
- Storage of the model files: not measured
- OS: Windows 10.0.26300; drivers: gpu-driver 32.0.21045.35002; runtime: not measured
- Strata commit: `464a7bde8c67caf98a65a971fa8bc9856720941c`; engine ncx-serve-0; release build
- Background work: not measured

## Model and configuration

- Model: nemochonk-compact; quantization not measured; revision not measured; source revision not measured
- Files: not measured
- Track: **custom** (no notes given by the operator)
- Context 65536 tokens; server capacity 1 slot(s)
- Sampling: temperature 1.0, top_p 0.95, top_k 20, min_p 0.0, presence_penalty 0.0, repetition_penalty 1.0, reasoning_effort xhigh; thinking on, preserved
- Engine options: `config.json`; chat template: `provenance/chat_template.jinja`

## Method

The frozen requests of `bench/prompts/standard-v1` (corpus `e75eff8b9feea04f...`) were sent over loopback HTTP, streaming, one at a time, in this order: 1 warm-up (excluded), 3 repetitions of the short, 4K and 16K prompts, and the twelve sanity checks. Prompt and decode speed are the engine's own `timings`; time to first token is the client's monotonic clock from dispatch to the first nonempty reasoning, answer or tool-call delta. No request was retried. Time after the model loaded: 5 min 35 s.

## Results

| Case | Prompt tok/s | Decode tok/s | TTFT s | First answer s | Total s | Capped |
| --- | --- | --- | --- | --- | --- | --- |
| short | n/a | 41.4 (40.9-41.7) n=3 | 1.05 (0.89-1.09) n=3 | not measured | 13.3 (13.2-13.6) n=3 | 3/3 |
| prompt-4k | 418.4 (411.8-420.2) n=3 | 41.4 (40.8-41.5) n=3 | 7.67 (7.61-7.78) n=3 | not measured | 20.0 (19.9-20.3) n=3 | 3/3 |
| prompt-16k | 420.4 (420.3-420.7) n=3 | 41.2 (40.8-41.4) n=3 | 29.31 (29.30-29.31) n=3 | not measured | 41.6 (41.6-41.8) n=3 | 3/3 |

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
- The server had answered 1 request(s) before this run.

## Operator additions

Everything above this heading, and `results.json`, `outputs.jsonl`, `config.json` and `provenance/`, is the runner's unmodified output.
The run used an already-running server, so the runner could not read the facts below. They come from Strata's launch configuration,
the model file and [engine.log](engine.log) (this server session only, from engine start; the home folder name is replaced by `<user>`).

**The status stays `nonconforming`:** the runner did not find the model file and so could not hash it. The hash below was computed after the run
from the file named in the launch configuration. It identifies the model for readers; it does not make the run conforming.

- Release: Strata desktop 0.2.44 (the commit above).
- GPU architecture gfx1030, native Windows HIP build (ROCm 10.2.0); system RAM is 2 x 32 GB DDR5-6000. The CPU's integrated
  Radeon is also present; the engine ran on the RX 6800 XT only.
- Engine component: `strata-nemochonk` 0.1.96, `windows-x86_64-hip` (build `3cc82e5a4e61`); it reports itself as `ncx-serve-0`.
- Storage: not measured by the runner.
- Model: Mistral 5 Nano, `NemoChonk-Nano-95B-A7B`, Strata's Compact pack (`strata-engine/NemoChonk-Nano-95B-A7B-Preview-Strata`; Strata 0.2.44 pins
  revision `d3b310494081437ae27c6617e733d733ce43a098`). Original weights: `mistralai/NemoChonk-Nano-95B-A7B-Preview`.
- File: `NemoChonk-Nano-95B-A7B-Compact.strata`, 38,153,666,560 bytes, SHA-256
  `27d479070590101277acbeed0efdc0c525b0ee06bbc5b14d464e208560a60812` (equals the 0.2.44 pin).

Engine arguments, from the log's first line (paths shortened):

```text
strata-nemochonk.exe --serve --model NemoChonk-Nano-95B-A7B-Compact.strata --ctx 65536 --ram-gib 30.72
```

- The model does not fit in 16 GB of VRAM. The log reports 9.13 GiB of experts in VRAM (3,891 slots, 27 % of the experts), all 30.72 GiB of
  experts pinned in RAM, and 15.98 of 15.98 GiB of VRAM in use after loading.
- **Actual prompt lengths differ from the case names:** this model's tokenizer makes the frozen prompts 39 (short), 2,999 (`prompt-4k`) and
  12,057 (`prompt-16k`) tokens, none reused from the cache. Do not compare time to first token by case name with a model that has another tokenizer.
- **Sampling is the protocol's, not this model's:** the protocol profile is written for Qwen3.8 and sent top_p 0.95, top_k 20, min_p 0.0. The launch
  configuration's defaults for this model are temperature 1.0, top_p 1.0, min_p 0.005.
- The launch configuration has drafting off, while the engine log says `speculative decode on`. Draft acceptance is not in the log.
- Not measured: background workloads, power limit, peak RAM and VRAM, concurrency.
