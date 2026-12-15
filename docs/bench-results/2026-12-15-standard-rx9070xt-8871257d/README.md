# Strata standard benchmark: AMD Radeon

Protocol `strata-qwen38-thinking-v1-draft.1` (draft), run `20261215T193136Z-8871257d`, started 2026-12-15T19:31:36Z. **Status: complete.**

Written by `strata bench run`. The machine-readable result is [results.json](results.json); every request, its raw usage and timings and the client event offsets are in [outputs.jsonl](outputs.jsonl).

## Hardware and software

- GPU: AMD Radeon
- CPU: AMD Ryzen 7 5700X 8-Core Processor; RAM: 121.5 GiB
- Storage of the model files: nvme CT1000P310SSD8 (nvme)
- OS: Ubuntu 26.10 7.3.0-15-generic; drivers: not measured; runtime: not measured
- Strata commit: `53f58154dc32c889d34be7ccd2a0985fc4fa97c7`; engine 0.1.81; release build
- Background work: untrimmed GNOME/Wayland desktop session on the same card (compositor ~0.66 GiB VRAM); no other inference clients on this box

## Model and configuration

- Model: qwen3.8-flash-next-iq3_s; quantization GSQ-RCO IQ3_S (ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF, IQ3_S/ subfolder, two shards); revision ed59f92082b1e93c0e96d60a8b11aab089b52f09; source revision not measured
- Files: `Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf` `4c1eb2ceb4915e11...`; `Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00002-of-00002.gguf` `316b46f3a2dbd68c...`
- Track: **custom** (Strata 0.2.32 release binaries (Control 0.1.82 + engine 0.1.81, build fb649f5f43bb+rocm, hip-rx9070). Setup deviations from setup defaults: STRATA_ROUTE_TAIL_SKIP=7 (ON; upstream default OFF since 0.2.17 - ~4 agreement points for +14% decode), STRATA_ARENA_RAM_FALLBACK=0, STRATA_RAM_KEEP_GIB=8; explicit dflash2 drafting --spec 4 --spec-min-p 0.5 (Auto disables dflash2 on gfx1201); --kv k8v4 --kv-resident 32768 --kv-grow; --max-context 262144; --vram-reserve-mib 700; conversation cache OFF (--conversation-cache-mib 0); expert-cache auto; prefill auto (engine chose chunk 24064 at boot); server capacity 1 slot; gfx12 CPU prefill-share default ON.)
- Context 262144 tokens; server capacity 1 slot(s)
- Sampling: temperature 1.0, top_p 0.95, top_k 20, min_p 0.0, presence_penalty 0.0, repetition_penalty 1.0, reasoning_effort xhigh; thinking on, preserved
- Engine options: `config.json`; chat template: `provenance/chat_template.jinja`

## Method

The frozen requests of `bench/prompts/standard-v1` (corpus `e75eff8b9feea04f...`) were sent over loopback HTTP, streaming, one at a time, in this order: 1 warm-up (excluded), 3 repetitions of the short, 4K and 16K prompts, and the twelve sanity checks. Prompt and decode speed are the engine's own `timings`; time to first token is the client's monotonic clock from dispatch to the first nonempty reasoning, answer or tool-call delta. No request was retried. Time after the model loaded: 2 min 26 s.

## Results

| Case | Prompt tok/s | Decode tok/s | TTFT s | First answer s | Total s | Capped |
| --- | --- | --- | --- | --- | --- | --- |
| short | n/a | 69.6 (65.9-77.9) n=3 | 0.57 (0.55-0.61) n=3 | 1.99 (1.97-5.23) n=3 | 5.2 (4.9-7.7) n=3 | 0/3 |
| prompt-4k | 1127.7 (1122.4-1133.8) n=3 | 65.0 (61.2-70.9) n=3 | 3.66 (3.64-3.67) n=3 | 9.77 (8.07-11.11) n=3 | 11.5 (10.9-12.0) n=3 | 3/3 |
| prompt-16k | 1937.6 (1937.5-1948.4) n=3 | 64.6 (62.0-65.0) n=3 | 8.49 (8.44-8.49) n=3 | 14.79 (14.79-14.79) n=1 | 16.3 (16.3-16.7) n=3 | 3/3 |

Cells are median (min-max) n=samples. Short is a prompt of about 80 tokens: its prompt rate is dominated by the fixed cost of a request, so it is not shown; read prompt speed from prompt-4k and prompt-16k. Capped = requests that reached the 512-token cap, reasoning and answer together. A capped request's total time is the time to the cap, not to an answer, and it has no first-answer time when it was still reasoning.

| Phase | Planned | Completed | Truncated | Failed | Skipped |
| --- | ---: | ---: | ---: | ---: | ---: |
| warmup | 1 | 0 | 1 | 0 | 0 |
| performance | 9 | 3 | 6 | 0 | 0 |
| sanity | 12 | 12 | 0 | 0 | 0 |
| concurrency | 12 | 4 | 8 | 0 | 0 |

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
| 1 | 25.602492 | 1714 | 66.946608 | 0 |
| 2 | 31.36207 | 1977 | 63.037931 | 0 |
| 3 | 32.220437 | 2048 | 63.562142 | 0 |

## Failures, exclusions and limitations

- No request failed.
- Excluded from speed summaries: concurrency-r2-c2: first_answer_s is not available for this request
- Excluded from speed summaries: performance-prompt-16k-r2: first_answer_s is not available for this request
- Excluded from speed summaries: performance-prompt-16k-r3: first_answer_s is not available for this request
- Prompt-prefix reuse is the shared template prefix only; the cache was not emptied between requests, and the expert cache stays warm and evolves. These are not cold-model measurements.
- Output caps include reasoning; a request that reaches its cap is `truncated` and fails its sanity check.
- The runner cannot see other programs on the machine, the repeat-stop and loop-recovery switches of the server, or the quantization repository's revision; see `missing` in results.json for every value it could not read.
- The server had answered no request before this run (a freshly loaded engine).

## Operator notes and corrections

The runner could not read some facts about this box (every null has an entry in results.json
`missing`). They are recorded here rather than invented, and the folder name replaces the runner's
`unknown` GPU label with the card identity read from sysfs.

### Hardware identity

| Field | Value | Source |
| --- | --- | --- |
| GPU | AMD Radeon **RX 9070 XT** (Navi 48), 16 GiB, `gfx1201`, Re-Size BAR 16 GiB live | sysfs `PCI_ID=1002:7550`, subsystem `1DA2:E490`; marketing name from the machine's build dossier |
| Dedicated VRAM | `17,095,983,104 B` | `/sys/class/drm/card1/device/mem_info_vram_total` |
| VRAM held by the compositor | ~0.66 GiB of the same card (untrimmed GNOME/Wayland desktop) | `mem_info_vram_used` read with the engine stopped |
| Engine's own VRAM arithmetic at boot | "expert cache auto: **10.61 GiB free, 700 MiB reserved** (+380 MiB for the draft head, +256 MiB for what is allocated after the cache) -> **4882 slots**" | engine log |
| CPU | AMD Ryzen 7 5700X, 8c/16t, **one** Zen 3 CCD, single 32 MiB L3 | `lscpu -C` |
| RAM | 121.5 GiB, DDR4-2666 (4x32 GB dual-rank) = **42.7 GB/s theoretical**, no XMP on the DIMMs | spec sheet + the box's ledger |
| Storage | CT1000P310SSD8 NVMe (model files live here) | runner |
| OS / kernel | Ubuntu 26.10, `7.3.0-15-generic` | runner |

### Why `drivers` and `runtime` are null

Neither `amd-smi` nor `rocm-smi` is installed on this box, and the amdgpu driver is built into the kernel
(`/sys/module/amdgpu/version` is empty), so the protocol's documented probe paths have nothing to read —
and the release engine carries its own HIP runtime. `null` with a reason is the honest answer here. The GPU
name also comes out vendor-only ("AMD Radeon") because the amdgpu `product_name` is empty on this card, the
case the protocol anticipates. No driver version is stated rather than guessed.

### Model identity

Quantization repository `ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF`, revision
`ed59f92082b1e93c0e96d60a8b11aab089b52f09` (read from the Hugging Face API on the run date; repository last
modified 2026-09-29). The runner's hashes of the two GGUF shards (`4c1eb2ceb4915e11…`, `316b46f3a2dbd68c…`)
match the digests pinned in our own store for these files: the bytes measured are the bytes we serve.
Hashing 79 GB took about **53 s**, outside `required_duration_s` as the protocol requires.
`source_revision` and `tokenizer_revision` stay null: the pack's tokenizer comes from the quant repository,
and we did not resolve the upstream weights revision it was derived from.

### Runtime context behind the numbers

The engine boots with fleet pins, all declared in `configuration.track_notes`. Two matter for reading the
sanity score and the speed rows:

- `STRATA_ROUTE_TAIL_SKIP=7` is **ON** while the engine default is off. The engine's own boot line names the
  trade ("answers differ slightly"); our fleet measurement prices it at roughly 4 points of answer agreement
  for about +14 % decode. **The 12/12 is earned with that switch armed**; a default-track run would be a
  separate run.
- DFlash2 drafting is explicit (`--spec 4 --spec-min-p 0.5`) because the engine's Auto rule turns it off on
  `gfx1201`. The draft pack is `dflash2.q4_0-selq4.pack`; rejected speculative drafts are excluded from the
  decode counts as the protocol requires.

Host memory bandwidth (2666 MT/s) and the single-CCX 5700X are the most plausible reason the 4K/16K prompt
rates (1,128 / 1,938 tok/s) sit below the figures in `2026-12-05-community-rx-9070-xt-linux-hip/` for
Flash-Next IQ3_XXS at 131K on a 7800X3D box — **different model, quantization and context length, so those
are not comparable rows**; stated here so nobody divides them.

### The optional stage on a one-slot server

The server runs one slot, so the four released requests **queue**; this is not four-way parallel decoding.
Round aggregates (63.0–66.9 tok/s) land at essentially the single-request decode rate (64.6–69.6), which is
what one slot implies: a round's wall time is the sum of its clients' work. TTFT grows across a round
(0.57 s for the first client to 25.3 s for the last) while each client's own decode rate stays roughly
constant (63.2–78.9 tok/s).

### Runner and corpus provenance

The runner was Terminal **0.2.31** while the serving stack is Control 0.1.82 + engine 0.1.81 (Strata 0.2.32
release binaries, tag v0.2.32). Before firing, the installed fixture bundle was verified byte-identical to
the protocol corpus: `sha256sum terminal/.../bench/prompts/standard-v1/MANIFEST.sha256` →
`e75eff8b9feea04f745520b392c4c17d97aefc1ba185e222aa6740efa8f68407`, matching `protocol.corpus_sha256` and the
copy in `provenance/corpus-manifest.sha256`. Measured `input_tokens` 4,093 and 16,387 sit inside the ±2 %
band, and `cached_tokens` was 0 on every performance request.

### Method boundary

Only the standard protocol ran: 21 measured requests plus one warm-up, then the optional stage. No needle
test, no coding suite, no agent session, and no second protocol run on this engine — a repeat would need a
fresh boot since a second run against the same engine is reuse-flagged. The suite ran against a freshly
loaded engine (the runner reports the server had answered no prior request); the face was left serving
afterwards.
