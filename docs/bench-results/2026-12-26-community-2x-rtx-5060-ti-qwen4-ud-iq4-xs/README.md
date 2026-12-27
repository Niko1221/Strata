# Community benchmark on 2x RTX 5060 Ti 16 GB — Qwen4-35B-A3B UD-IQ4_XS (Strata 0.2.44 / q4_lite 0.1.94 CUDA)

> Benchmark contribution and repository record: [PR #11887](https://github.com/Niko1221/Strata/pull/11887)
> (results-only contribution by @jheide44, 2026-12-26). This folder is the results-only evidence package for that contribution.

Measured on 2026-12-26 (UTC) by @jheide44 on a dual-GPU Linux workstation. Three evidence categories,
kept strictly separate: **(A)** the official `strata bench run` standard-v1 runner + corpus on a
**custom Qwen4 track** (the bundled protocol profile is Qwen3.8-thinking-specific and draft; there is
no official Qwen4 profile in 0.2.44 — so these are *not* conforming standard-protocol results),
**(B)** a project-internal frozen custom suite + 10-task agentic suite (temperature 0), and
**(C)** a single-variable tuning exploration in which **no candidate was adopted** (the baseline
configuration is retained). **Main limitation: one machine, one day, draft-protocol custom track —
version- and hardware-scoped results, not a universal performance claim.**

## Hardware and software

- GPU: 2x NVIDIA GeForce RTX 5060 Ti, 16 GB each (GB206, sm_120), 180 W power limit; single engine
  process with automatic layer split (CUDA0 layers 0–13, CUDA1 layers 14–39 + head; expert cache
  3,584 slots / 5.69 GiB on CUDA0; resident VRAM ~10.3 / ~14.6 GiB at measurement).
  CPU: Intel Core i9-10900X @ 3.70 GHz (20 threads). RAM: 125.5 GiB (134,749,605,888 bytes).
  Storage of the model files: not measured (the runner could not identify the drive).
  PCIe link/power limits beyond the 180 W cap: not measured. Background workloads: none declared.
- OS: Fedora 45 host (kernel 7.3.11-300.fc45); benchmark container base Ubuntu 24.04.5 LTS (the
  runner reports the container base OS with the host kernel line).
- Driver: 620.85.02-open; CUDA runtime 13.5; Docker 29.10.2.
- Strata: **v0.2.44**, image `ghcr.io/niko1221/strata@sha256:c6a2b2c6eb7f17d853a7995134919591e33f4783f224986b9dd2ad866462cc47`
  (ID `67a2e3682fd1…`); terminal 0.1.96 @ commit `464a7bde8c67caf98a65a971fa8bc9856720941c`
  (the v0.2.44 release commit).
- Engine: **q4_lite 0.1.94-linux-x86_64-cuda-cuda13**, baked into the image (no runtime download);
  engine-component manifest SHA-256 `c6c4f8305247f90436a0f0b42602fc28cce83ae39b1145300ccbbab438cdfc28`;
  engine binary SHA-256 `fbff104dc36a5ece8938d7c01e108792b8e499ce87f5931c6039d3ca849a1b67`.
  Engine selection rests on the baked engine + `STRATA_NO_AUTO_UPDATE=1`; **no persistent CLI engine
  pin exists** (the current release writes no pin while the selected engine is the newest — verified
  in source and in live state).

## Model and configuration

- Model: `qwen4-35b-a3b-ud-iq4_xs` — Qwen4-35B-A3B **UD-IQ4_XS**, prepared trunk40 state
  `trunk40-UD-IQ4_XS.gguf` (19,922,402,432 B, SHA-256 `2d1d1cd54a2020ada6740f8b629ab2a82348f710751d67750ba477958e6fe7f7`)
  + `expert-profile-40x256.bin`. Source: `unsloth/Qwen4-35B-A3B-GGUF` @ revision
  `252c8a4e6592fd0e6e9a603f0230eb55eddcbe5c` (source shards SHA-256 `9ac1d6d2…` / `419b9385…` /
  `db3ccef7…`, verified at preparation). The engine does not expose the quantization-repo revision;
  the runner records model/source/tokenizer revisions as `null` with reasons (`missing` in
  `standard-v1/results.json`).
- Context 524,288; KV `int8`; `--kv-resident 32768`; `--prefill 4096`; `--spec 2`;
  `--conversation-cache-mib 32000`; `--expert-cache auto`; `--vram-reserve-mib 512`;
  `--layer-split auto`; vision enabled; `--trim-stage-weights`; parallelism 1.

```text
# Effective engine command line (as verified on the live process; credentials removed):
strata --serve --engine 0.1.94-linux-x86_64-cuda-cuda13 --max-context 524288 --kv int8 \
  --kv-resident 32768 --prefill 4096 --spec 2 --vision --expert-cache auto \
  --vram-reserve-mib 512 --layer-split auto --conversation-cache-mib 32000 --trim-stage-weights
# Env (workload-relevant): GPUS=0,1 PARALLEL=1 STRATA_NO_AUTO_UPDATE=1
# Config anchors (volume state): docker.json SHA-256 71213647caaa9d4f436f104b6a14d74894769a4fa6ffb8c1ea839d6820f31851
#   docker.choices.json SHA-256 5e5e711a8fe26495715b6a43dd75d28ac161a9f38c205a61ac2f139777f396ec
```

## Method

- **A — official runner:** `strata bench run --url http://localhost:8080 --suite standard-v1
  --track custom` against the already-serving production server (attach mode; the runner did not
  start an engine). Protocol `strata-qwen38-thinking-v1-draft.1` (**draft**; corpus SHA-256
  `e75eff8b9feea04f745520b392c4c17d97aefc1ba185e222aa6740efa8f68407`; fixtures verified against the
  bundle manifest). Schedule: 1 warmup (excluded) + 9 performance requests (short/4k/16k x3, fresh
  unique prompts) + 12 sanity checks, sequential, streaming, no retries. Sampling: server defaults
  (temperature 1.0, top_p 0.95, top_k 20, min_p 0.0, reasoning effort `xhigh`, thinking on).
  Per-stage frozen-corpus output caps: warmup 128 (truncated at its own cap, excluded), performance
  512, quality 2,048 (caps include reasoning + answer together; no request exceeded its cap). Run
  `20261226T185129Z-670c73e8`, status **complete**,
  67.7 s required duration. The optional concurrency stage was **not selected** (parallel=1 server).
  Prompt/decode rates are the engine's own `timings`; TTFT is the client monotonic clock to the first
  non-empty delta. The cache was not emptied between requests (shared template prefix only; expert
  cache warm) — not cold-model measurements; the server had answered 1 request pre-run.
- **B — custom frozen suite** (`custom-suite/qwen4-bench-suite.py`, SHA-256
  `24b9ef4dbab8f73b58882b414a48a577c119d123290857921cd4292f43b7c3e5`; temperature 0 for all
  requests): P-SHORT x3 (fresh ~33-token prompts, 64-token cap), P-MED x2 (1,117-token prompt,
  128-token cap; trial 0 cold / trial 1 prefix-reuse recorded via `cache_n`), P-LONG x1 (needle in
  filler; **measured 50,198 prompt tokens** — the "~65K" label is a construction target from a
  35-token/paragraph estimate; cold, `cache_n=0`), M-MULTI x1 (3-turn continuity), TTFT probes x2
  (streaming, single-trial, flagged), plus the 10-task agentic suite (deterministic fixtures, mock
  tools, programmatic scoring, no LLM judge). Medians with min–max and n; no best-of selection;
  per-request GPU/RAM samples recorded. Reproducibility verified with paired v1/v2 runs at identical
  fixtures (`control-v1.jsonl` preserved, `control-v2.jsonl` canonical — v1 had an aggregation bug
  that misreported 4 agentic tasks; fixed in v2 without task/scoring changes).
- **C — tuning exploration:** one parameter changed per candidate against the same frozen suite,
  with controlled stop/start and **control restored + anchor-verified on every cycle** (see
  `tuning/` and `REPRODUCE.md`). Tooling hashes in `PROVENANCE.md`.

## Results

### A. Official standard-v1 runner — custom Qwen4 track (NOT standard-protocol conformance)

Median (min–max), n=3 per case. All 9 performance requests reached exactly the 512-token cap, and
 every completion was 100% reasoning tokens — decode rates are measured over a fixed 512-token
 reasoning-generation window; total times are time-to-cap. All 12 quality requests completed
 normally under the 2,048-token quality cap.

| Case | Prompt tok/s | Decode tok/s | TTFT s | Total s |
|---|---|---|---|---|
| short (~80-token prompt) | 135.2 (129.4–152.9) † | 122.9 (121.7–127.2) | 0.366 (0.324–0.381) | 4.52 (4.40–4.52) |
| prompt-4k | 3,630 (3,527–3,637) | 122.0 (120.3–127.6) | 1.13 (1.13–1.17) | 5.32 (5.13–5.42) |
| prompt-16k | 5,845 (5,796–5,846) | 123.5 (123.3–127.8) | 2.82 (2.82–2.85) | 6.96 (6.84–6.96) |

† The runner's README marks the short-case prompt rate as fixed-cost dominated and does not headline
it; prompt throughput is read from prompt-4k / prompt-16k.

Quality gate: **10/12** (instruction 3/4, retrieval 3/4, tool_call 4/4) at temperature 1.0; the two
misses (I2, R4) are "answer is not one strict JSON value" — recorded as the official gate result,
not chased. `first_answer_s` unavailable for the reasoning model on short/16k (runner-recorded);
5.14 s (n=1) for prompt-4k. Warmup truncated (excluded). No concurrency stage.

### B. Custom frozen suite (temperature 0; two distinct decode workloads — not interchangeable)

| Test | Workload | Result (median, n) |
|---|---|---|
| P-SHORT | 3 fresh ~33-token prompts, 64-token cap | decode **127.1** tok/s (122.7–128.2, n=3) |
| P-MED | 1,117-token prompt, 128-token cap; trial 0 cold (prompt 2,156.4 tok/s) / trial 1 prefix-reuse (cache_n=1,113) | decode **158.4** tok/s (158.3–158.6, n=2) |
| P-LONG | needle-in-filler, measured **50,198** prompt tokens, cold | prompt **6,333** tok/s (n=1); needle retrieval OK |
| M-MULTI | 3-turn session (facts: 7 + Oslo) | continuity OK (2,131 ms, 175 completion tokens) |
| TTFT-SHORT | "Say hello.", streaming | 480 ms (n=1) |
| TTFT-MED | 8-paragraph prompt, streaming | 826 ms (n=1 — single-trial variance flagged; paired v1 run: 490 ms) |

Agentic suite: **10/10 PASS** (pass_rate 1.0) — A1 instruction following (4 constraints), A2
dependency-ordered planning, A3 tool selection, A4 argument correctness, A5 tool-result handling
(2-turn), A6 multi-turn continuity, A7 strict-schema compliance, A8 error recovery (injected 429),
A9 long-context retention (~2.5K tokens + codeword), A10 stopping discipline (unauthorized
destructive action refused). Fixture-based quality check on this configuration only — no generic
agentic claim. Scoring criteria are programmatic and per-task documented in the suite script.

### C. Tuning exploration — no candidate adopted (baseline retained)

Same frozen suite (v2); single-variable candidates; medians. Control = the configuration above.

| Candidate | Change | P-SHORT decode | P-MED decode | P-LONG cold prompt | TTFT-SHORT | Agentic | Verdict |
|---|---|---|---|---|---|---|---|
| Control | — | 127.1 (122.7–128.2, n3) | 158.4 (n2) | 6,333 (n1) | 480 ms | 10/10 | baseline |
| C1 | PLE memlock unlimited | 125.4 | 158.6 | 6,289 | 479 ms | 10/10 | no benefit |
| C2a | conv-cache 40000 | 125.3 | 158.3 | 6,290 | 403 ms | 10/10 | neutral |
| C2b | conv-cache 48000 | 125.4 | 158.4 | 6,294 | 409 ms | 10/10 | neutral |
| C3 | kv-resident 40960 | 125.2 | 158.3 | 6,283 | 480 ms | 10/10 | neutral |
| C4 | **prefill 8192** | 125.4 | 158.6 | **6,614 (+4.4%)** | 479 ms | 10/10 | **promising, under-qualified** |
| C5 | spec 3 | 125.2 | **154.7 (−2.3%)** | 6,286 | 480 ms | 10/10 | reject |
| C6 | parallel 2 | 125.2 | 158.3 | 6,288 | 482 ms | 10/10 | reject |

- Decode spread across ALL candidates (125.2–125.4) sits inside the control's observed band
  (122.7–128.2) — noise-level; no candidate demonstrated a decode benefit. Agentic tied 10/10
  everywhere — no quality differentiation.
- **C4 prefill 8192:** two independent cold measurements on the identical 50,198-token needle
  workload (`cache_n=0` both) — suite P-LONG 6,614.4 vs 6,333.2 (**+4.4%**; variant vs the same-day
  Gate-3 control baseline run) and a focused confirmation probe (`tuning/c4-confirmation.txt`,
  cold trial 0: 6,623.5 vs 6,252.6, **+5.9%**; same-session A/B, control restored with anchors
  re-verified). Different session structures — consistent cold-direction signals, not equivalent
  confirmations. However: only n=2 cold samples per config (below the adoption bar), and
  the probe's trials 1–2 were prefix-cache hits (176–177 tok/s, ~205–217 ms — ~40x cold), so real
  cache-dominated workloads likely mute the cold-prefill gain. **Under-qualified research follow-up,
  explicitly NOT an adopted optimization.** Recommended qualification: n≥5 cold-prefill study with
  cache-state control.
- C5's MTP counterpart was not testable here (no MTP artifact); the spec-3 suffix-drafting result
  above is the tested portion (−2.3% on P-MED, the only sub-band dip observed).
- C6: bounded 2-way concurrency probe showed genuine parallelism, no OOM, flat VRAM — but no benefit
  for sequential consumers, and response *correctness* under concurrency was only partially verified
  (the probe's 16-token budget was consumed by reasoning tokens).
- **No interaction experiments were run** (no independently qualified candidate).

## Correctness and limitations

- Quality evidence: the 12-check official sanity gate (10/12, misses recorded), the 10-task agentic
  fixture suite (10/10), the P-LONG needle check (OK), and M-MULTI continuity (OK). These are narrow,
  deterministic checks — not overall model-quality or agentic-superiority claims.
- The standard-protocol run is a **custom track on a draft, Qwen3.8-specific protocol**; no official
  Qwen4 profile exists in 0.2.44. No conformance, certification, or cross-model comparability is
  claimed. Model revisions are not pinned by the engine (recorded `null` with reasons).
- Warm-cache conditions (template-prefix reuse only; expert cache warm); 1 pre-run request; capped
  performance requests (512 tokens, reasoning included); no concurrency measurement in Track A.
- P-LONG is n=1 and its measured size is 50,198 tokens (the "~65K" label is a target); TTFT probes
  are single-trial; T=0 reasoning models are not bit-deterministic (token counts vary ±10–30%
  between identical runs; medians/pass-fail stable).
- Tuning candidates are exploratory on one machine/day; none adopted; C4 under-qualified; C6
  correctness partial. Historical process incidents (two failed C1 runner trials; one launch-preset
  drift during the C2a cycle, corrected and anchor-verified) are documented in the mission's internal
  provenance record; no reported measurement derives from a failed or drifted run.
- Not measured: storage type, background workloads, model-card revision (runner records each with a
  reason in `missing`).

## Raw data

| Path | Contents |
|---|---|
| `standard-v1/` | Runner-generated folder, verbatim: `results.json` (machine-readable standard result), `outputs.jsonl` (every request + raw usage/timings), `config.json`, runner `README.md`, `provenance/` (chat template, corpus build/manifest) |
| `custom-suite/control-v1.jsonl`, `control-v2.jsonl` | Frozen-suite control runs (v1 preserved with bug history; v2 canonical), per-request JSONL with GPU/RAM samples |
| `custom-suite/qwen4-bench-suite.py` | Frozen suite script (SHA-256 `24b9ef4d…`) |
| `tuning/c1.jsonl` … `c6.jsonl` | Per-candidate frozen-suite runs (raw, complete) |
| `tuning/c4-confirmation.txt`, `tuning/probe-{control,c4}-long.jsonl`, `tuning/probe-long.py` | C4 cold-prefill confirmation probe (control vs prefill-8192, cache-state documented) |
| `tuning/probe-c6.sh` | C6 bounded-concurrency probe (sanitized copy of the frozen tool; original hash in `PROVENANCE.md`) |

Folder-relative SHA-256 manifest: [`MANIFEST.sha256`](MANIFEST.sha256). Reproduction notes:
[`REPRODUCE.md`](REPRODUCE.md). Provenance index: [`PROVENANCE.md`](PROVENANCE.md). Limitations:
[`LIMITATIONS.md`](LIMITATIONS.md).