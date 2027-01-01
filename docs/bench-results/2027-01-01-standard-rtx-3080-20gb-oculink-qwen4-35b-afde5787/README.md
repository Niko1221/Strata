# Strata standard benchmark: NVIDIA GeForce RTX 3080

Protocol `strata-qwen38-thinking-v1-draft.1` (draft), run `20270101T035412Z-afde5787`, started 2027-01-01T03:54:12Z. **Status: complete.**

Written by `strata bench run`. The machine-readable result is [results.json](results.json); every request, its raw usage and timings and the client event offsets are in [outputs.jsonl](outputs.jsonl).

## Hardware and software

- GPU: NVIDIA GeForce RTX 3080 (20.0 GiB dedicated)
- CPU: AMD Ryzen 7 8845HS w/ Radeon 780M Graphics; RAM: 60.6 GiB
- Storage of the model files: not measured
- OS: Fedora Linux 44 (Workstation Edition) 7.3.10-200.fc44.x86_64; drivers: gpu-driver 620.85.02; runtime: cuda 13.5
- Strata commit: `0ad1f3d24c201765f14a0946cff9b4547b2c0daf`; engine 0.1.100; release build
- Background work: none on the GPU; idle desktop services on the CPU

## Model and configuration

- Model: qwen4-35b-a3b-gsq-rco-iq3_xxs; quantization GSQ-RCO-IQ3_XXS; revision 5b8788d17dd22efd7ba0b78c05ac2d02ce35a121; source revision c93e56b88723044caa5fb44d752795e41f7a0cc8
- Files: `trunk40.gguf` `9d64929a3823271c...`
- Track: **custom** (Stock v0.2.48 engine and server, hand-written run config: MTP window 4 with the engine's own cost rule (no --spec-min-p), French draft vocabulary, prefill 16384, 131072-token int8 KV, neutral expert profile, STRATA_RTX30_Q4_EXACT=1. Attached through --url.)
- Context 131072 tokens; server capacity 1 slot(s)
- Sampling: temperature 1.0, top_p 0.95, top_k 20, min_p 0.0, presence_penalty 0.0, repetition_penalty 1.0, reasoning_effort xhigh; thinking on, preserved
- Engine options: `config.json`; chat template: `provenance/chat_template.jinja`

## Added by hand: what the runner could not read

- The card is an RTX 3080 with 20 GB, an aftermarket memory upgrade, in an external dock over OCuLink (PCIe Gen4 x4). The host is a mini PC whose integrated Radeon drives the desktop, so nothing else used the card. Power limit 320 W. Model files on an NVMe drive (WD PC SN560).
- The [gpu-unlock](https://github.com/Zagitta/gpu-unlock) kernel module 2.0.0 was loaded with `targets=all`, which lifts the half-rate FP16 tensor limit of this card. No run without it was made, so its share of these numbers is not measured.
- Weights: `ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF`, file `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf`, split into the 40-layer trunk and the MTP layer with the v0.2.48 tools. N-gram table: `unsloth/Qwen4-35B-A3B-GGUF`, `Qwen4-35B-A3B-UD-IQ3_XXS-00002-of-00002.gguf`, revision `e1bd2361e113c6445bcacb4f1f9c8b99e46a2dda`. All 10,240 routed experts fit on the card.
- Strata: the stock engine 0.1.100 (CUDA 13 release binary) and the unmodified server of tag `v0.2.48`. The `COMMIT` file was written by hand after comparing the folder with `git archive v0.2.48`. The server was attached with `--url`, so `results.json` has nulls for some engine options; the full command line is in [run-config-sanitized.json](run-config-sanitized.json) and [engine-log.txt](engine-log.txt).
- The server log prints `"mtp": false - starting without the draft layer`. That line does not describe this run: the engine was started with `--mtp`, its log says `drafter=mtp`, and every request reports MTP drafts.
- Two earlier runs of the same suite on the same day used `--spec 3 --spec-min-p 0.35`. The first was nonconforming only because the commit file was missing. The second was complete: 287.5 / 246.2 / 256.5 tok/s decode on short / 4K / 16K and 9 of 12 sanity checks. This report uses the later setting because it was faster in a separate set of writing tests, not because of its score here.

## Method

The frozen requests of `bench/prompts/standard-v1` (corpus `e75eff8b9feea04f...`) were sent over loopback HTTP, streaming, one at a time, in this order: 1 warm-up (excluded), 3 repetitions of the short, 4K and 16K prompts, and the twelve sanity checks. Prompt and decode speed are the engine's own `timings`; time to first token is the client's monotonic clock from dispatch to the first nonempty reasoning, answer or tool-call delta. No request was retried. Time after the model loaded: 0 min 44 s.

## Results

| Case | Prompt tok/s | Decode tok/s | TTFT s | First answer s | Total s | Capped |
| --- | --- | --- | --- | --- | --- | --- |
| short | n/a | 301.4 (275.2-303.1) n=3 | 0.13 (0.11-0.13) n=3 | not measured | 1.8 (1.8-2.0) n=3 | 3/3 |
| prompt-4k | 4443.5 (4441.5-4488.6) n=3 | 257.2 (248.1-281.7) n=3 | 0.93 (0.93-0.94) n=3 | not measured | 2.9 (2.7-3.0) n=3 | 3/3 |
| prompt-16k | 5294.5 (5292.3-5343.8) n=3 | 261.3 (261.2-261.9) n=3 | 3.12 (3.08-3.12) n=3 | not measured | 5.1 (5.0-5.1) n=3 | 3/3 |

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
| I3 | pass | the expected JSON value |
| I4 | pass | the exact expected text |
| R1 | pass | the exact expected text |
| R2 | pass | the exact expected text |
| R3 | fail | the answer text differs from the expected text |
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
