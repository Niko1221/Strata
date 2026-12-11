# Strata standard benchmark (draft, nonconforming): RTX 5060 Ti 16 GB / Qwen4-35B-A3B UD-IQ3_XXS + PLE Q8_0

Protocol `strata-qwen38-thinking-v1-draft.1` (draft), run `20261211T201714Z-fc98bbdc`, started 2026-12-11T20:17:14Z. **Status: nonconforming.**

Written by `strata bench run`. The machine-readable result is [results.json](results.json); every request, its raw usage and timings and the client event offsets are in [outputs.jsonl](outputs.jsonl).

This run is not a complete standard result:

- unexpected reuse of the user payload in performance-prompt-4k-r1
- unexpected reuse of the user payload in performance-prompt-16k-r1
- unexpected reuse of the user payload in performance-prompt-4k-r2
- unexpected reuse of the user payload in performance-prompt-16k-r2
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

- Model: qwen4-35b-a3b-ud-iq3_xxs; quantization Q8_0; revision not measured; source revision not measured
- Files: `Qwen4-35B-A3B-PLE-Q8_0.gguf` `d40e5a44c5859d1a...`; `expert-profile-40x256.bin` `2d2b771dcf90d3a9...`; `trunk40-UD-IQ3_XXS.gguf` `65a93afc97bbe7e4...`
- Track: **custom** (Strata 0.2.29 tree with local committed parser patches (branch local/0.2.29, HEAD 2b280a170) that touch terminal/serve only; engine is the prebuilt component 0.1.77-linux-x86_64-cuda-cuda13 (shape q4_lite). Model is a Qwen4-35B-A3B trunk-40 derivative served as a Strata pack: trunk40-UD-IQ3_XXS.gguf as --native and --native-dense-gguf, PLE table swapped from Q4_K_XL to Qwen4-35B-A3B-PLE-Q8_0.gguf and pinned with mlock (memlock unlimited via limits.conf; engine log: PLE table locked in RAM in 68.3 s), custom expert-profile-40x256.bin, --expert-cache auto, --kv int8, --kv-resident 32768, --max-context 131072, --prefill 4096, --vram-reserve-mib 512, MTP draft layer mtp-rt with --spec 3 --spec-min-p 0.5, vision on CPU (mmproj-BF16).)
- Context 131072 tokens; server capacity 1 slot(s)
- Sampling: temperature 1.0, top_p 0.95, top_k 20, min_p 0.0, presence_penalty 0.0, repetition_penalty 1.0, reasoning_effort xhigh; thinking on, preserved
- Engine options: `config.json`; chat template: `provenance/chat_template.jinja`

## Method

The frozen requests of `bench/prompts/standard-v1` (corpus `e75eff8b9feea04f...`) were sent over loopback HTTP, streaming, one at a time, in this order: 1 warm-up (excluded), 3 repetitions of the short, 4K and 16K prompts, and the twelve sanity checks. Prompt and decode speed are the engine's own `timings`; time to first token is the client's monotonic clock from dispatch to the first nonempty reasoning, answer or tool-call delta. No request was retried. Time after the model loaded: 2 min 32 s.

## Results

| Case | Prompt tok/s | Decode tok/s | TTFT s | First answer s | Total s | Capped |
| --- | --- | --- | --- | --- | --- | --- |
| short | n/a | 152.6 (133.7-163.0) n=3 | 0.32 (0.27-0.62) n=3 | 4.27 (4.27-4.27) n=1 | 7.0 (4.4-7.0) n=3 | 3/3 |
| prompt-4k | not measured | not measured | not measured | not measured | not measured | 3/3 |
| prompt-16k | not measured | not measured | not measured | not measured | not measured | 3/3 |

Cells are median (min-max) n=samples. Short is a prompt of about 80 tokens: its prompt rate is dominated by the fixed cost of a request, so it is not shown; read prompt speed from prompt-4k and prompt-16k. Capped = requests that reached the 512-token cap, reasoning and answer together. A capped request's total time is the time to the cap, not to an answer, and it has no first-answer time when it was still reasoning.

| Phase | Planned | Completed | Truncated | Failed | Skipped |
| --- | ---: | ---: | ---: | ---: | ---: |
| warmup | 1 | 0 | 1 | 0 | 0 |
| performance | 9 | 0 | 9 | 0 | 0 |
| sanity | 12 | 12 | 0 | 0 | 0 |
| concurrency | 0 | 0 | 0 | 0 | 0 |

Sanity checks: **11 of 12**.

| Case | Result | Reason |
| --- | --- | --- |
| I1 | pass | the expected JSON value |
| I2 | fail | the answer is not one strict JSON value (Expecting value: line 1 column 1 (char 0)) |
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
- Excluded from speed summaries: performance-prompt-16k-r1: unexpected cache reuse: 16354 cached tokens exceed the 55-token shared template prefix
- Excluded from speed summaries: performance-prompt-16k-r2: unexpected cache reuse: 16354 cached tokens exceed the 55-token shared template prefix
- Excluded from speed summaries: performance-prompt-16k-r3: unexpected cache reuse: 16354 cached tokens exceed the 55-token shared template prefix
- Excluded from speed summaries: performance-prompt-4k-r1: unexpected cache reuse: 4060 cached tokens exceed the 54-token shared template prefix
- Excluded from speed summaries: performance-prompt-4k-r2: unexpected cache reuse: 4060 cached tokens exceed the 54-token shared template prefix
- Excluded from speed summaries: performance-prompt-4k-r3: unexpected cache reuse: 4060 cached tokens exceed the 54-token shared template prefix
- Excluded from speed summaries: performance-short-r1: first_answer_s is not available for this request
- Excluded from speed summaries: performance-short-r2: first_answer_s is not available for this request
- Prompt-prefix reuse is the shared template prefix only; the cache was not emptied between requests, and the expert cache stays warm and evolves. These are not cold-model measurements.
- Output caps include reasoning; a request that reaches its cap is `truncated` and fails its sanity check.
- The runner cannot see other programs on the machine, the repeat-stop and loop-recovery switches of the server, or the quantization repository's revision; see `missing` in results.json for every value it could not read.
- The server had answered no request before this run (a freshly loaded engine).

## Operator notes (added by the submitter, not written by the runner)

**Why it is `nonconforming`, and why the missing prompt rates are a cache-accounting effect.** For the six 4K/16K
performance requests the engine reported `cached_tokens` almost equal to the whole prompt — `cache_n` 4060 of 4064
(4K) and 16354 of 16358 (16K) — **including the first repetition of each**, which the runner therefore refused to count
as a fresh prompt. The fixtures begin with a unique `[case ...]` tag, so an exact-prefix cache cannot explain it; the
words are a highly repetitive list (`record000001: alpha beta gamma ...`), and this pack's conversation/prefix cache
matches them anyway. Nothing in the engine was slow: the protocol's own recall cases, which send comparable 4K/16K
prompts that it did **not** mark as cached, read them at **2650 tok/s** (4K, `sanity-R2`), **3035 tok/s** (16K,
`sanity-R3`) and **3002 tok/s** (16K, `sanity-R4`), at 0 reused tokens. The same prompts with a unique tag in the
companion community run of the same day measure 2734 and 3023 tok/s.

**What this run does measure.** Decode, from the engine's `predicted_per_second`, all three repetitions each:
short 152.6 tok/s (133.7-163.0); 4K prompt 134.7 / 143.9 / 130.8; 16K prompt 152.2 / 131.9 / 129.5. The 21 measured
requests (the warm-up excluded) took 2 min 32 s. Requests capped at 512 tokens are `truncated`, which is a cap
truncation, not an answer: every performance case hit the cap with reasoning still running.

**Hardware that explains these numbers.** The card is a **PCIe 5.0 x8** part on a Gen3 platform, so the link runs at **Gen3 x8** (the engine's own probe:
6.9 GB/s host-to-device, 88 % of what Gen3 x8 allows), the RAM is 2 x 32 GB DDR4 ECC **running at 2133 MT/s** in 2 of the platform's 4 channels, and
95.7-97.8 % of the expert lookups came from the 9.36 GiB VRAM expert cache. The full part list, and which part
contributes to which number, is in [the community report of this configuration](../2026-12-11-community-rtx-5060-ti-qwen4-35b-a3b-ple-q8_0/README.md#cpu-memory-and-the-pcie-link-detail-the-generated-block-does-not-carry).



**What the model is, and what was changed.** `results.json` reports `quantization: Q8_0` because it reads the file name
of the PLE/engram table; the trunk is `UD-IQ3_XXS` (40 layers, 256 experts per layer). Everything comes from the
installer (`./setup.sh --setup`, model-menu option 12), which downloads the GGUF shards, writes this config, and runs
Strata's own preparation: `qwen4_split_gguf` produced `trunk40-UD-IQ3_XXS.gguf` from
`Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf` (17,214,963,808 bytes, sha256 `bbec94bf…`), and `iq_pack` produced the
pack from that trunk (sha256 `5803586…`), each recorded in a `.prepared.json` beside it. Two corrections to the
track-notes text recorded in `results.json`: the model is not a "trunk-40 derivative" of anyone's, it is the installer's
own split of the UD-IQ3_XXS shard; and `expert-profile-40x256.bin` is not a "custom" profile — it is the one setup ships
(10240 ranked pairs) and the engine reads it unchanged.

The operator changed **exactly one thing** in the generated configuration: `--ple-gguf`, from
`Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf` (Q4_K_XL table, 10.7 GiB) to `Qwen4-35B-A3B-PLE-Q8_0.gguf` (Q8_0, ~21
GiB), in the two places the JSON holds it (`args`, `args_written`), with the original kept as `.bak-ple` and the swap,
its RAM cost and its rollback documented in `TUTORIAL-PLE-Q8_0.md`. Nothing else in the JSON or in the run script was
edited. Other settings: `--mtp mtp-rt --spec 3 --spec-min-p 0.5`,
`--kv int8 --kv-resident 32768 --max-context 131072 --prefill 4096 --vram-reserve-mib 512 --expert-cache auto`, vision
on the CPU, PLE `--ple-io ram` **pinned with mlock** (memlock unlimited via `limits.conf`, an OS setting the operator
applied). It is not the `qwen3.8-flash-next-thinking` profile the draft protocol pins, so this run cannot become a
standard Flash-Next result even if it were complete; it is pilot evidence for a Qwen4 configuration.


**The single sanity failure is formatting, not reasoning.** I2 asked for one strict JSON value and the model answered
`[-4, 1, 2, 9]` inside a ```` ```json ```` fence — the correct value, wrapped. That is the same failure mode reported
for another Qwen4 pack (`2026-12-06-community-r9700-qwen4-35b-a3b-ista-gsq-rco`). The other 11 cases (instruction,
recall, tool calls) passed, tool calls 4/4.

**The same suite with the Q4_K_XL table scored 10 of 12** — it failed I2 and R4, both times with the **correct** value
inside the same ```` ```json ```` fence (R4 answered `{"north": "N-124", "south": "S-875"}` at 16361 prompt tokens), so the
11-versus-10 difference between the two tables is a formatting coin-flip at the protocol's temperature 1.0, **not** a recall
difference. That run is
[`2026-12-11-standard-rtx-5060-ti-20261211T231858Z-d98647ea`](../2026-12-11-standard-rtx-5060-ti-20261211T231858Z-d98647ea/README.md);
the A/B of both configurations, community suite included, is in
[`2026-12-11-community-rtx-5060-ti-qwen4-35b-a3b-ple-q4-k-xl`](../2026-12-11-community-rtx-5060-ti-qwen4-35b-a3b-ple-q4-k-xl/README.md#ab-ple-table-q4_k_xl-the-setup-default-vs-q8_0).

**Build.** The engine is the untouched prebuilt component `strata-q4-lite` `0.1.77-linux-x86_64-cuda-cuda13`. The git
tree around it (`2b280a170`, Strata 0.2.29) carries local patches on `terminal/serve/` to the streaming tool-call parser
only; they run in the API server, not in the kernels, and they are the server that answered these requests.

**Integrity.** Nothing in this folder was edited after the run except this prose: `outputs.jsonl`, `config.json`,
`engine.log` and `provenance/` are as the runner wrote them, and `strata bench report` on this folder still validates
against the hashes in `results.json`. The folder was renamed from the local
`2026-12-11-standard-rtx5060ti-qwen4-35b-a3b-ud-iq3_xxs-ple-q8_0` to the repository's date/hardware/run-id convention
(the `--out` path recorded in `run.command` still shows the local name; no artifact changed). The matching
community-format measurement of the same configuration, with the prompt rates that were excluded here, is
[`2026-12-11-community-rtx-5060-ti-qwen4-35b-a3b-ple-q8_0`](../2026-12-11-community-rtx-5060-ti-qwen4-35b-a3b-ple-q8_0/README.md).

