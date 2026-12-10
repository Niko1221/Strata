> **EXPLORATORY COMMUNITY PILOT DATA — NOT A STANDARD OR OFFICIAL RESULT.**
> These are exploratory community pilot runs of a **draft** protocol
> (`strata-qwen38-thinking-v1-draft.1`, pilot validation pending). Read the
> Disclosure section below before using any number in this report.
**Title:** `[Benchmark] Exploratory community runs of the draft protocol on Intel Arc A750E 16 GB GDDR6 — Qwen3.8-Flash-Next coder IQ1_M & UD-Q4_K_XL (protocol strata-qwen38-thinking-v1-draft.1, NOT a standard result)`

> Title format, verbatim from `.github/CONTRIBUTING.md` (**Titles**): "Every issue and pull request title starts with its area in square brackets, then a short description: `[Engine]`, `[GUI]`, `[TUI]`, `[Benchmark]`, `[Docs]` or `[Other]`." The benchmark issue form adds, verbatim: "The title must start with **[Benchmark]**. Keep it, and add the GPU and model after it."

This is an **exploratory community submission**, not a standard/conforming benchmark result. The full sanitized evidence ships in this pull request as two run directories — `docs/bench-results/2026-12-09-standard-arc-gpu-37c8864f/` and `docs/bench-results/2026-12-09-standard-arc-gpu-7084551e/` — each with `README.md`, `results.json`, `outputs.jsonl`, the sanitized run `config.json`, the launcher and the engine/server logs under `provenance/`.

## Disclosure (read before using these numbers)

1. **The protocol is a draft.** `docs/BENCHMARK_PROTOCOL.md`, verbatim: "**Status: draft, implemented in `strata bench run`; pilot validation pending.** Protocol ID: `strata-qwen38-thinking-v1-draft.1`." and "The draft becomes final only after the measured pilot in the activation checklist." `docs/COMMUNITY_BENCHMARKS.md`, verbatim: "The protocol is still a draft until a pilot has run on two kinds of hardware." We submit these as pilot data "clearly labelled with the draft protocol ID" per the protocol's submit-and-review section, and they must not be treated as standard or approved results.
2. **The measured models do not match the profile's declared model.** The profile under test is `qwen3.8-flash-next-thinking`, but the two models actually served were Coder derivatives — `qwen3.8-flash-next-coder-iq1_m` (IQ1_M) and `qwen3.8-flash-next-coder-q4kxl` (Q4_K_XL) — as recorded in each run's `results.json → model.id`. The runner status `complete` and the sanity 12/12 pass establish runner completeness on the frozen corpus, **not** conformance to the declared Qwen3.8 thinking profile.
3. **Some performance requests were capped/truncated** (`finish_reason: "length"`), so their throughput numbers measure generation up to a cap, not to a natural stop. Per request, from `outputs.jsonl`:
   - Run `20261209T093635Z-37c8864f` (IQ1_M): 6 capped — warmup (max_tokens 128) ×1; performance `prompt-16k` (max_tokens 512) ×3; performance `prompt-4k` (max_tokens 512) ×2.
   - Run `20261209T100223Z-7084551e` (UD-Q4_K_XL): 7 capped — warmup (max_tokens 128) ×1; performance `prompt-4k` (max_tokens 512) ×3; performance `prompt-16k` (max_tokens 512) ×3.
   (Remaining requests: 12 `stop` + 4 `tool_calls` in the IQ1_M run; 11 `stop` + 4 `tool_calls` in the UD-Q4_K_XL run; 22/22 attempted each run.)
4. **GPU/VRAM/driver/runtime metadata is missing** from the machine-readable results — per entry, from each run's `results.json → missing` map (verbatim reasons):
   - `/hardware/gpus/0/memory_bytes` — "the local tools did not report this card's memory" (VRAM absent from results.json; we state it manually below)
   - `/software/drivers` — "no GPU driver version was reported by the local tools"
   - `/software/runtime` — "no CUDA, ROCm or Metal runtime version was reported by the local tools" (this is a SYCL/Level Zero card; the protocol field does not capture the SYCL stack)
   - `/hardware/gpus/0/power_limit_w` — "no power limit available for this card from the local tools"
   - `/software/build_options` — "the server does not report build options; pass --build-options for a source build"
   - `/hardware/background_workloads` — "the runner does not inspect other programs; none were declared with --background"
   - `/protocol/model_card_revision` — "the profile's model-card revision is not pinned yet (protocol draft)"
   - `/model/revision` — not given (quantization-repo / source revisions not pinned)
   - `/run/optional_duration_s` — "the optional concurrency stage was not selected"
   - Additionally `hardware.gpus[0].name` records the generic `"Intel Arc GPU"`, not the exact card model.

## What did you measure, or what went wrong

Hardware (GPU and VRAM, CPU, RAM, OS): **Intel Arc A750E, 16 GB GDDR6** (stated manually; see missing item above) · Intel Xeon 6781P · 236,220,112,896 B RAM (~220 GiB) · Ubuntu 24.04.5 LTS, kernel 7.0.0-44-generic. Our A750E is our own board — not an Arc A750 the maintainer has measured.

Software: Terminal CLI 0.2.28, repo checkout `aeff99dfc2d96d6a5db5fda18f97c553098ba92c`; engine **official stock 0.1.59** SYCL (`results.json → software.engine_version: "0.1.59"`) running in the `strata-sycl-dev` container.

Models and quantization: `qwen3.8-flash-next-coder-iq1_m` (IQ1_M, 2 GGUF shards + PLE; first shard sha256 `bfa3644db4adfff072fc946c20994f2909d2cf89879d83f80a4c811d4016c211`) and `qwen3.8-flash-next-coder-q4kxl` (UD-Q4_K_XL, 4-shard 111.3 GB MoE with DRAM-resident experts; first shard sha256 `4448186216b3af4cc558bbce2c3213f01608f8f8b2e5267a9767971dd3ec8082`). All model files were hashed by the runner into `model.files`.

Exact commands (full untruncated strings, including the custom `--track-notes`, are in each run's `results.json → run.command`; absolute model paths neutralized to `<repo>` / `<model-store>` in the run directories of this pull request):

```text
strata profile create c1-iq1m  --from-config <run-config iq1m>
strata profile create c1-q4kxl --from-config <run-config q4kxl>
strata bench run --profile c1-iq1m  --suite standard-v1 --track custom --quantization IQ1_M
strata bench run --profile c1-q4kxl --suite standard-v1 --track custom --quantization Q4_K_XL
```

Key numbers (every individual request, median/min/max and per-metric table is in `results.json → summaries` and `outputs.jsonl` of the two run directories in this pull request — we do not restate them all here):

| run id | model | status | requests | sanity | duration |
|---|---|---|---|---|---|
| `20261209T093635Z-37c8864f` | coder IQ1_M | `complete`, `extensions.status_reasons: []` | 22/22 attempted, 0 failed/skipped | 12/12 (instruction 4/4, retrieval 4/4, tool_call 4/4) | 915.2 s |
| `20261209T100223Z-7084551e` | coder UD-Q4_K_XL | `complete`, `extensions.status_reasons: []` | 22/22 attempted, 0 failed/skipped | 12/12 (same categories) | 1102.4 s |

Provenance note: earlier attempts with `bench run --url` were `nonconforming` ("no model file could be hashed") because the model path was not host-visible; switching to saved profiles (`strata profile create`) with host-readable paths resolved that with zero source-code changes. A side-by-side comparison against the earlier nonconforming run set was captured at submission time (`C1-R4-vs-C1.txt`: 16 metric rows; 3 outside ±5%: IQ1_M 16k decode +8.45%, IQ1_M short TTFT +9.13%, q4kxl 16k decode −5.96%; that per-round breakdown file is in the submission evidence set and is not part of this results-only PR).

## Reproduction status

Measured locally (single machine; one run per model; corpus sha256 `e75eff8b9feea04f745520b392c4c17d97aefc1ba185e222aa6740efa8f68407`).

## Limits

Draft protocol (Disclosure item 1); model ≠ declared profile (item 2); capped requests in the performance phase (item 3); missing hardware/runtime metadata fields (item 4); the UD-Q4_K_XL model's expert working set is DRAM-resident on this host, so its decode figures are not representative of a VRAM-resident configuration. Per `.github/CONTRIBUTING.md` ("Share a benchmark"): "A results-only PR should contain the human report, raw measurements, sanitized configuration, and supporting logs." — this results-only pull request carries exactly that: this report plus the two run directories `docs/bench-results/2026-12-09-standard-arc-gpu-37c8864f/` and `docs/bench-results/2026-12-09-standard-arc-gpu-7084551e/`.
