# Community benchmark on AMD RX 6800 XT — Qwen4-35B-A3B UD-IQ4_XS, MTP sidecar on vs off

> Canonical benchmark summary: [issue #11763](https://github.com/Niko1221/Strata/issues/11763) (reported by @jheide44, 2026-12-26). This folder is the results-only evidence package for that report.

Measured on 2026-12-26 by @jheide44. A paired, same-machine, same-day comparison of the production
suffix-drafting configuration versus the same configuration with the MTP runtime sidecar enabled
(`qwen4_mtp` key), on Qwen4-35B-A3B UD-IQ4_XS: paired custom workloads (R1) plus the draft
standard-v1 suite (R2). **Main limitation: one machine, one custom ROCm 10.2 engine build (0.1.94,
Strata v0.2.42 base) — these are version- and hardware-scoped results, not a universal performance
claim.** The standard suite used is still a draft protocol; its status is stated wherever it appears.

## Hardware and software

- GPU: AMD Radeon RX 6800 XT, gfx1030, 16 GiB VRAM (single card). CPU: Intel Xeon W-2133 @ 3.60 GHz.
  RAM: 62 GiB (67,069,198,336 bytes). Storage: not measured (the benchmark runner did not report it).
  PCIe link/power limits: not measured.
- OS: host Fedora 45 (kernel 7.3.9-300.fc45 per the reproduction notes; 7.3.11-300.fc45 as reported by
  the runs); benchmark containers on an Ubuntu 24.04.5 LTS base image.
- ROCm: Core SDK 10.2 (custom TheRock toolchain), HIP runtime 7.17.26434. GPU driver version: not
  reported by the local tools (recorded as `null` with reason in the R2 `results.json` files).
- Strata: v0.2.42, commit `64056e7d70b1a39ab2a69bb5bb33896e881a7bfd` (the production base at measurement time).
- Engine: Q4 Lite **0.1.94**, custom `linux-x86_64-hip-rx6000` release build (not an upstream release
  binary; the upstream engine at the time of writing is newer — see Limitations).
- Container image: `strata:0242cand-q4lite-0.1.94-rocm102-gfx1030` =
  `sha256:5a26d2c001f1c1dbcd15bce3b240fc26207ba8608e7ee7c83f35569d234d6853`.
- Background workloads: none declared. The production inference service was stopped for the measurement
  window (~21 min, within the authorized 45–60 min) and restored with full verification afterwards;
  benchmark conditions are therefore cleaner than coexistence conditions.

## Model and configuration

- Model: `qwen4-35b-a3b-ud-iq4_xs`, quantization `UD-IQ4_XS`, `trunk40-UD-IQ4_XS.gguf`
  (SHA-256 `2d1d1cd54a2020ada6740f8b629ab2a82348f710751d67750ba477958e6fe7f7`),
  source `unsloth/Qwen4-35B-A3B-GGUF` rev `252c8a4e6592fd0e6e9a603f0230eb55eddcbe5c`.
- Context 524,288; KV `int8`; `--kv-resident 32768`; `--prefill 4096`; `--vram-reserve-mib 512`;
  `--expert-cache auto`; vision enabled; `--conversation-cache-mib 9472`.
- Sampling (identical both arms): temperature 1.0, top_p 0.95, top_k 20, min_p 0.0, reasoning effort
  `xhigh`, thinking enabled.
- **Baseline arm**: production run config `ac23eacd…584b5` — no `qwen4_mtp` key → engine runs suffix
  drafting (`--spec 2`), no MTP pack (no "draft layer loaded" line in the engine log).
- **Tuned arm**: same config + `"qwen4_mtp": "<mtp-rt-dir>"` (config `eabe0798…bac5`, equal to the
  production install config hash) → engine `--mtp <mtp-rt-dir> --spec 3 --spec-min-p 0.5`; draft layer
  loaded (native Q8_0/Q8_0), 926 MiB VRAM. MTP pack (M019-generated, manifest 6/6): `dense.bin`
  `5c081e3d…`, `experts.bin` `26b132ed…` (full hashes in `config/run-config-comparison.md`).
- The single-variable delta is the `qwen4_mtp` key; the engine drafter settings change accordingly
  (documented in `config/run-config-comparison.md`).

```text
# Disposable benchmark container (sanitized; production directories bound read-only;
# benchmark-local generated API key, never the production key; restart policy "no")
docker create --name strata-m022-{baseline|tuned} --restart no -p 1808{1|2}:8080 \
  --device /dev/kfd:/dev/kfd:rwm --device /dev/dri/renderD128:/dev/dri/renderD128:rwm \
  --device /dev/dri/card0:/dev/dri/card0:rwm \
  -v <model-dir>:/models-cand:ro \
  -v <bench-data-dir>:/data \
  -v <prepared-ud-iq4-xs-dir>:/data/Strata-data/models/qwen4-35b-a3b/prepared/UD-IQ4_XS:ro \
  -v <pack-dir>:/data/Strata-data/packs/qwen4-35b-a3b-ud-iq4_xs:ro \
  -v <mtp-rt-dir>:/data/Strata-data/packs/mtp/rt:ro \
  -e MODEL=ud-iq4_xs -e FAMILY=qwen4-35b-a3b -e MODEL_PATH=/models-cand -e CONTEXT=524288 -e PORT=8080 \
  strata:0242cand-q4lite-0.1.94-rocm102-gfx1030
# R1: m020_bench.py --only <full-workload-name> --reps N --out DIR   (identical script both arms)
# R2: strata bench run --url http://127.0.0.1:8080 --suite standard-v1  (fresh /data → cold cache)
```

## Method

- **R1 — paired custom workloads** (`m020_bench.py`, MISSION-020 evidence script; identical
  invocation, prompts and parameters for both arms): w1_short ×10, w2_p4k ×3, w3_p16k ×3,
  w4_p32k_needle ×2, w5_longgen ×2, w6_greedy ×3 = 23 measured requests per arm (46 across both arms), plus 6 warm-up
  requests per arm (excluded). Unique nonce per request (cache-bust): `cached_tokens = 0` verified
  across all 46 measured requests in both arms (`workloads.jsonl` records per-request usage).
  Decode tok/s from engine-side generation timing; TTFT client-measured. **Fixed baseline→tuned
  order** within one session (not full ABBA; same page-cache regime, identical treatment; order
  effect not separately quantified — disclosed limitation).
- **R2 — draft standard-v1 suite** (`strata bench run --suite standard-v1`, protocol
  `strata-qwen38-thinking-v1-draft.1`, **draft status — not an activated standard**; corpus SHA-256
  `e75eff8b…68407`): fresh benchmark data directory per arm (cold cache at run start); 9 performance
  requests (short, prompt-4k, prompt-16k ×3 reps) + 12 sanity + 1 warm-up per arm; `cached_tokens = 0`
  verified across all requests of both arms; per-case performance, sanity pass/12, and every request
  recorded in the verbatim `results.json` / `outputs.jsonl` under `r2-standard-baseline/` and
  `r2-standard-tuned/`.
- Telemetry: MTP acceptance aggregated from the tuned engine log over the run window
  (chronological correlation; no per-run ID tagging — disclosed limitation).
- Memory: 5 s VRAM/RAM sampling during the window.

## Results

### R1 — paired custom workloads (decode tok/s, median; n per arm)

| Workload | Baseline (suffix drafting) | Tuned (MTP on) | Δ decode | TTFT base→tuned | n |
|---|---|---|---|---|---|
| w1_short (512 cap) | 71.7 (70.3–72.7) | **100.2 (93.1–107.7)** | **+39.7%** | 0.38→0.36 s | 10/10 |
| w2_p4k (4,096± tok) | 69.5 (64.8–71.4) | **96.0 (85.8–97.5)** | **+38.1%** | 2.33→2.37 s | 3/3 |
| w3_p16k (16,245 tok) | 67.1 (66.4–67.9) | **96.1 (93.8–98.7)** | **+43.2%** | 8.65→8.80 s | 3/3 |
| w4_p32k_needle | 100.2 (95.8–104.5) | 100.9 (99.7–102.1) | +0.7%* | 17.39→17.71 s | 2/2 |
| w5_longgen (2048 cap) | 71.0 (70.4–71.6) | 84.0 (84.0–84.1) | +18.4% | 0.58→0.65 s | 2/2 |
| w6_greedy (temp 0) | 70.1 (69.4–70.4) | **101.9 (100.7–106.1)** | **+45.4%** | 0.39→0.40 s | 3/3 |

\* w4 narrow by design: baseline suffix drafts already accept highly on the repetitive short needle
answer. **0 errors / 0 timeouts across all 23 measured + 6 warm-up requests per arm (46 measured + 12 warm-up across both arms).** TTFT equivalent
at equal prompt sizes (no prefill regression in the pairing). Raw per-request records:
`r1-paired/<arm>/<workload>/workloads.jsonl`; summaries: `summary.json`; consolidated machine-readable:
`results-r1-paired.json`.

### R2 — draft standard-v1 suite (medians; n=3 per case per arm)

| Metric | Baseline | Tuned | Δ |
|---|---|---|---|
| short decode | 70.3 (69.5–72.8) | **101.4 (101.3–115.4)** | **+44.2%**† |
| prompt-4k prefill | 1756.4 tok/s | 1725.4 tok/s | −1.8% |
| prompt-16k prefill | 1887.2 tok/s | 1856.0 tok/s | −1.6% |
| TTFT (short/4k/16k) | 0.43/2.33/8.71 s | 0.41/2.38/8.85 s | ≈ |
| sanity | 11/12 | 10/12 | strict-JSON format variance‡ |

† Exact medians from the raw `results.json`: 70.282 → 101.448 tok/s; the +44.2% figure is computed
from the rounded endpoint values as published in the mission report (exact computation from raw medians
gives +44.3% — same measurement, rounding only).
‡ Sanity variance is run-to-run strict-JSON format checking at temperature 1.0 across ALL configurations
(documented in prior missions); per case: I2 (instruction) fails in both arms and the tuned arm
additionally fails R4 (retrieval) — all with the same strict-JSON format error — so tool-call is
4/4 in both arms and retrieval is 4/4 (baseline) → 3/4 (tuned); not an MTP
regression signal. The deterministic quality suite (MISSION-020: 9/9 both configs) is the quality
reference. Verbatim standard-run folders: `r2-standard-baseline/`, `r2-standard-tuned/`
(`results.json`, `outputs.jsonl`, `config.json`, provenance, generated README; run ids
`20261226T030327Z-86ff32dd` and `20261226T031306Z-93e02d6b`; status `complete`).

### Telemetry, memory, stability

- **MTP acceptance (tuned arm, run window):** 9,128 / 16,969 MTP drafts accepted = **53.8%**
  (54 requests); suffix drafts 581 / 947 = 61.4% — within the prior (M020) 53–64% band.
  Recomputed from the preserved engine log: exact match (`engine-logs/mtp-acceptance-summary.txt`).
- **Cache state:** R1 `cached_tokens = 0` across all 46 measured requests both arms (nonce cache-bust
  verified); R2 cold cache at start (fresh data dir), `cached_tokens = 0` across all requests both arms.
- **VRAM:** free during runs min **781** / median **818** MiB (217 samples @ 5 s; ≥768 MiB target held).
  Provenance note: these figures come from the MOTHER-side monitor records (originals retained on
  MOTHER); the local pre-run check recorded 780.6 MiB free, and the local monitor copy (242 samples,
  16 GiB total assumption) gives min 797 / median 834 MiB free — direction and magnitude consistent.
- **RAM:** ≥33.7 GB available throughout (raw `ram_avail_mb` samples); no leaks observed.
- **Stability:** 0 container restarts, 0 OOM events (benchmark and production), 0 request errors,
  0 timeouts. Production was restored after the window and fully verified (image hash, config checksum,
  API-key fingerprint unchanged, health/smoke generation OK).

## Consistency with prior local evidence (context, not upstream claims)

Baseline 70.3–71.7 tok/s vs MISSION-020's 71.2; tuned 100.2–101.4 vs M020's 99.0–100.9 — consistent.
These are local mission cross-references, not upstream results.

## Correctness and limitations

- Quality: R2 sanity 11/12 (baseline) vs 10/12 (tuned) — strict-JSON format variance (see R2 note‡);
  the one-point delta is the tuned arm's additional R4 (retrieval) strict-JSON failure (I2 fails in
  both arms; tool-call 4/4 both arms); deterministic quality suite 9/9 both configs (M020).
- **Version scope:** Strata v0.2.42 (`64056e7d`) + engine Q4 Lite 0.1.94 **custom** ROCm 10.2
  hip-rx6000 build. The upstream release engine at the time of writing is newer (0.1.96 in v0.2.44) and
  was NOT tested for these results. Active upstream work on speculative decoding for q4_lite (e.g.
  #11571) means MTP behaviour may differ in newer builds. **No universal performance claim; no
  guarantee of identical results on other GPUs, engines, or Strata versions.**
- Single machine, single model, single quantization, single MTP runtime pack (M019-generated).
- Production was stopped for the window: cleaner conditions than coexistence (no external traffic, no
  queueing); comparisons to coexistence measurements must note this.
- Fixed baseline→tuned order (not full ABBA); order effect not separately quantified.
- R2 standard suite is a **draft protocol** (`strata-qwen38-thinking-v1-draft.1`); results are pilot
  data, clearly labelled, and are not automatically standard or approved.
- R2 later reps may hit the conversation cache (fresh /data gives cold cache at r1; per-request
  `cached_tokens` recorded in `outputs.jsonl`; all observed values 0). R1 is fully nonce-busted.
- w4 (32K needle) delta is narrow by design (baseline suffix drafts accept highly on the repetitive
  needle answer) — expected, not a defect.
- Acceptance telemetry is chronologically correlated to the run window (no per-run ID tagging).
- Storage type, PCIe link, GPU power limit, and GPU driver version: not measured / not reported.
- No credentials are included anywhere in this package (benchmark-local API keys were generated inside
  the disposable containers, used transiently, and deleted; the production key appears only as a
  SHA-256 fingerprint in the mission evidence, never in content).

## Artifact integrity

Every file in this folder is listed in `MANIFEST.sha256` (SHA-256, verified after creation). The R2
`results.json` files internally reference the SHA-256 of their own `outputs.jsonl`/`config.json`/
provenance artifacts. Original mission evidence (including MOTHER-side originals and production
restoration records) is preserved separately in the MISSION-022 workspace; this package contains only
the sanitized, benchmark-relevant artifacts.