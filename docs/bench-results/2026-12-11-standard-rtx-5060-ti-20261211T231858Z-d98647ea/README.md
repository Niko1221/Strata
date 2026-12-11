# Strata standard benchmark (draft, nonconforming): RTX 5060 Ti 16 GB / Qwen4-35B-A3B UD-IQ3_XXS + PLE Q4_K_XL (setup default)

Protocol `strata-qwen38-thinking-v1-draft.1` (draft), run `20261211T231858Z-d98647ea`, started 2026-12-11T23:18:58Z. **Status: nonconforming.**

Written by `strata bench run`. The machine-readable result is [results.json](results.json); every request, its raw usage and timings and the client event offsets are in [outputs.jsonl](outputs.jsonl).

This run is not a complete standard result:

- unexpected reuse of the user payload in performance-prompt-4k-r1
- unexpected reuse of the user payload in performance-prompt-16k-r1
- unexpected reuse of the user payload in performance-prompt-4k-r2
- unexpected reuse of the user payload in performance-prompt-4k-r3
- unexpected reuse of the user payload in performance-prompt-16k-r3

## Hardware and software

- GPU: NVIDIA GeForce RTX 5060 Ti (15.9 GiB dedicated)
- CPU: Intel(R) Xeon(R) CPU E5-2699 v3 @ 2.30GHz; RAM: 62.6 GiB
- Storage of the model files: ssd SanDisk SSD PLUS 2000GB (sata)
- OS: Ubuntu 26.04.1 LTS 7.0.0-48-generic; drivers: gpu-driver 595.112.07; runtime: cuda 13.2
- Strata commit: `2b280a1707040788562aa083793bc0ca5671e369`; engine 0.1.77 — the prebuilt component `strata-q4-lite`
  `0.1.77-linux-x86_64-cuda-cuda13`, **not** a source build (the runner saw a git checkout and assumed one)
- Background work: GNOME desktop and Firefox running; VS Code with a Cline agent (CPU only)

## Model and configuration

- Model: qwen4-35b-a3b-ud-iq3_xxs; quantization UD-Q4_K_XL; revision not measured; source revision not measured
- Files: `Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf` `419b93856e79a6f2...`; `expert-profile-40x256.bin` `2d2b771dcf90d3a9...`; `trunk40-UD-IQ3_XXS.gguf` `65a93afc97bbe7e4...`
- Track: **custom** (Configuration exactly as ./setup.sh --setup generated it (model menu option 12), unmodified: the PLE/engram table is Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf, the file the installer chose. This is the baseline for the companion run 2026-12-11-standard-rtx-5060-ti-20261211T201714Z-fc98bbdc, which is the same config with only --ple-gguf changed to Qwen4-35B-A3B-PLE-Q8_0.gguf. Tree Strata 0.2.29 (2b280a170) with local patches on terminal/serve (streaming tool-call parser) only; engine is the prebuilt component strata-q4-lite 0.1.77-linux-x86_64-cuda-cuda13. All model files come from the installer; trunk40-UD-IQ3_XXS.gguf and the pack were prepared by Strata own qwen4_split_gguf and iq_pack. PLE --ple-io ram pinned with mlock (memlock unlimited via limits.conf). MTP mtp-rt --spec 3 --spec-min-p 0.5, --kv int8, --kv-resident 32768, --prefill 4096, --vram-reserve-mib 512, --expert-cache auto, vision on CPU.)
- Context 131072 tokens; server capacity 1 slot(s)
- Sampling: temperature 1.0, top_p 0.95, top_k 20, min_p 0.0, presence_penalty 0.0, repetition_penalty 1.0, reasoning_effort xhigh; thinking on, preserved
- Engine options: `config.json`; chat template: `provenance/chat_template.jinja`

## Method

The frozen requests of `bench/prompts/standard-v1` (corpus `e75eff8b9feea04f...`) were sent over loopback HTTP, streaming, one at a time, in this order: 1 warm-up (excluded), 3 repetitions of the short, 4K and 16K prompts, and the twelve sanity checks. Prompt and decode speed are the engine's own `timings`; time to first token is the client's monotonic clock from dispatch to the first nonempty reasoning, answer or tool-call delta. No request was retried. Time after the model loaded: 1 min 50 s.

## Results

| Case | Prompt tok/s | Decode tok/s | TTFT s | First answer s | Total s | Capped |
| --- | --- | --- | --- | --- | --- | --- |
| short | n/a | 154.3 (138.5-158.6) n=3 | 0.31 (0.28-0.38) n=3 | not measured | 7.6 (7.2-7.9) n=3 | 3/3 |
| prompt-4k | not measured | not measured | not measured | not measured | not measured | 3/3 |
| prompt-16k | 3011.4 (3011.4-3011.4) n=1 | 125.9 (125.9-125.9) n=1 | 5.47 (5.47-5.47) n=1 | 9.19 (9.19-9.19) n=1 | 9.5 (9.5-9.5) n=1 | 3/3 |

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
- Excluded from speed summaries: performance-prompt-16k-r1: unexpected cache reuse: 16354 cached tokens exceed the 55-token shared template prefix
- Excluded from speed summaries: performance-prompt-16k-r3: unexpected cache reuse: 16354 cached tokens exceed the 55-token shared template prefix
- Excluded from speed summaries: performance-prompt-4k-r1: unexpected cache reuse: 4060 cached tokens exceed the 54-token shared template prefix
- Excluded from speed summaries: performance-prompt-4k-r2: unexpected cache reuse: 4060 cached tokens exceed the 54-token shared template prefix
- Excluded from speed summaries: performance-prompt-4k-r3: unexpected cache reuse: 4060 cached tokens exceed the 54-token shared template prefix
- Excluded from speed summaries: performance-short-r1: first_answer_s is not available for this request
- Excluded from speed summaries: performance-short-r2: first_answer_s is not available for this request
- Excluded from speed summaries: performance-short-r3: first_answer_s is not available for this request
- Prompt-prefix reuse is the shared template prefix only; the cache was not emptied between requests, and the expert cache stays warm and evolves. These are not cold-model measurements.
- Output caps include reasoning; a request that reaches its cap is `truncated` and fails its sanity check.
- The runner cannot see other programs on the machine, the repeat-stop and loop-recovery switches of the server, or the quantization repository's revision; see `missing` in results.json for every value it could not read.
- The server had answered no request before this run (a freshly loaded engine).

## Operator notes (added by the submitter, not written by the runner)

**This is the baseline of an A/B.** The configuration is exactly what `./setup.sh --setup` generated (model-menu option
12), untouched; the companion run
[`2026-12-11-standard-rtx-5060-ti-20261211T201714Z-fc98bbdc`](../2026-12-11-standard-rtx-5060-ti-20261211T201714Z-fc98bbdc/README.md)
is the same machine, day, engine and configuration with one flag changed, `--ple-gguf` pointing at
`Qwen4-35B-A3B-PLE-Q8_0.gguf` (20.3 GiB table) instead of this 10.7 GiB one. The full comparison, including the
community-suite runs of both, is in
[`2026-12-11-community-rtx-5060-ti-qwen4-35b-a3b-ple-q4-k-xl`](../2026-12-11-community-rtx-5060-ti-qwen4-35b-a3b-ple-q4-k-xl/README.md#ab-ple-table-q4_k_xl-the-setup-default-vs-q8_0).

**Why it is `nonconforming`, and the same effect in both runs.** The engine reported `cached_tokens` for the protocol's
4K/16K word-list fixtures — 5 of the 6 were excluded, one 16K repetition got through (3011 tok/s, `n=1`) — so the prompt
rates are mostly missing. The identical thing happened in the Q8_0 run (6 of 6 excluded), which is evidence that this is
the pack's conversation/prefix cache matching repetitive word lists, not the PLE file and not the runner: the same
fixtures carry a unique `[case ...]` tag and the community suite sends them with fresh tags and gets 0 reused tokens.

**The two sanity failures are formatting, not recall.** I2 and R4 both returned the **correct** value inside a
```` ```json ```` fence (R4: `{"north": "N-124", "south": "S-875"}` at 16361 prompt tokens). The Q8_0 run failed only
I2, answering R4 as bare JSON. At the protocol's temperature 1.0 and one sample per case, that difference is a formatting
coin-flip; it is **not** evidence about which table recalls better.

**What this run measures.** Decode from the engine's `predicted_per_second`: short 154.3 tok/s (138.5-158.6, n=3); 4K
155.7 / 138.2 / 144.1; 16K 142.0 / 125.9 / 152.6, of which only the second repetition entered the summary. The protocol's
own recall cases, which the engine did not mark as cached, read 4K/16K prompts at 2565.2 / 3040.8 / 2957.1 tok/s. The 21
measured requests took 1 min 50 s, against 2 min 32 s for the Q8_0 run of the same suite — inside the run-to-run spread
of the individual cases, and both runs are `truncated` on every performance case (the 512-token cap with reasoning still
running).

**Hardware that explains these numbers.** The card is a **PCIe 5.0 x8** part on a Gen3 platform, so the link runs at **Gen3 x8** (the engine's own probe:
6.9 GB/s host-to-device, 88 % of what Gen3 x8 allows), the RAM is 2 x 32 GB DDR4 ECC **running at 2133 MT/s** in 2 of the platform's 4 channels, and
95.7-97.8 % of the expert lookups came from the 9.36 GiB VRAM expert cache. The full part list, and which part
contributes to which number, is in [the community report of this configuration](../2026-12-11-community-rtx-5060-ti-qwen4-35b-a3b-ple-q4-k-xl/README.md#cpu-memory-and-the-pcie-link-detail-the-generated-block-does-not-carry).



**Provenance and integrity.** All model files come from the installer (`./setup.sh --setup`, option 12); Strata's own
`qwen4_split_gguf` and `iq_pack` produced `trunk40-UD-IQ3_XXS.gguf` and the pack, with the digests in the `.prepared.json`
files beside them, and `expert-profile-40x256.bin` is the profile setup ships. The engine is the untouched prebuilt
component; the tree's local patches are in `terminal/serve/` (streaming tool-call parser) only. Nothing was edited after
the run except this prose: `outputs.jsonl`, `config.json`, `engine.log` and `provenance/` are as the runner wrote them,
`SHA256SUMS` records them, and `strata bench report` on this folder still validates against `results.json`.
