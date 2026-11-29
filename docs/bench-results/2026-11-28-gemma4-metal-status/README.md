# Gemma 4 26B-A4B Metal — status (2026-11-28, Q-MM follow-up 2026-11-29)

Status: **BLOCKED. Parity gate fails. Not a shipped feature.**

Model: `unsloth/gemma-4-26B-A4B-it-GGUF`, `UD-Q4_K_S`, revision `c099eb48e663fd284577b04978a94ffccb261841`, SHA256 `675de4b188a3072c9da8260fe2eddfdb7d03b16f615b6619021989d929a51b2b`. Oracle: llama.cpp (Metal). Machine: Apple Silicon, 64 GB.

## Parity (`engine/metal/tests/check_gemma4.py`)

Pre-Q-MM corrected-scale baseline: the clean-build 512/512 gate passed 42/45 in 502s. Remaining baseline failures: n32 (cos 0.995871, KL 0.059335), n2057 (KL 0.300036), and `zh-tf13@53` (KL 0.025234; top-1 mismatch 79285 vs 44953, gap 0.3429).

**Latest Q-only MPP canonical run (2026-11-29):** 42/45 passed in 456s. Failures: n32 (cos 0.995893, KL 0.060166), n2057 (KL 1.219234, top-1 1262 vs 723, gap 2.9769), and `zh-tf13@53` (KL 0.024900, top-1 79285 vs 44953, gap 0.3429). The pre-Q-MM baseline also failed these cases; n2057 worsened from KL 0.300036.

Before Q-MM integration, layer-0 token-32 native `attn_norm` matched formal-512 bitwise, but raw `Qcur` differed by relative L2 1.37977e-4; the selective n_ubatch=8 oracle differed by 7.54540e-8. GGML used `mul_mm` for the 33-token formal call; native split 32+1 and used GEMV. The isolated M=1 MPP Q probe matched the formal raw-Q row exactly. For rows 0–31, M=32 MPP reduced raw-Q error from GEMV 1.312e-4 to 5.204e-6 relative L2 (max abs 0.003408); its input was saved native `attn_norm`, not formal attention input.

| Case | Pre-Q-MM baseline | Note |
|---|---|---|
| Teacher-forced EN, 16 steps | 16/16 pass | |
| Teacher-forced ZH, 16 steps | 15/16 pass | `zh-tf13@53`: KL 0.025234; top-1 mismatch with gap 0.3429 |
| Prefix n32 | FAIL | cos 0.995871; KL 0.059335 |
| Prefix n1023 | PASS | cos 0.999835; KL 0.008025 |
| Prefix n1024 | PASS | cos 0.999321; KL 0.005110 |
| Prefix n1025 | PASS | cos 0.999887; KL 0.007113 |
| Prefix n2057 | FAIL | KL 0.300036 |

Earlier host-double routing tests used the old embedding scale and chunk-8 diagnostic oracle. They are historical only; the current formal gate uses the corrected scale and 512-token oracle default.

After the scale fix, n32 compares closely to oracle chunks 1/8 (GPU KL 0.000046/0.000048; CPU-ref 0.000019/0.000018) but fails against formal chunk 512 (GPU 0.059335; CPU-ref 0.059782). Chunk 512 remains the acceptance basis. `zh-tf13@53` stays at KL 0.023–0.025 across 1/8/512, so its failure is not explained by batching alone. Data: `/Volumes/Samsung970EVOPlus/dev-projects/strata-gemma4-assets/oracle-batchdiag-scalefix/`.

Before Q-MM integration, layer-0 token-32 native `attn_norm` matched formal-512 bitwise, but raw `Qcur` differed by relative L2 1.37977e-4; the selective n_ubatch=8 oracle differed by 7.54540e-8. GGML used `mul_mm` for the 33-token formal call; native split 32+1 and used GEMV. The isolated M=1 MPP Q probe matched the formal raw-Q row exactly. For rows 0–31, M=32 MPP reduced raw-Q error from GEMV 1.312e-4 to 5.204e-6 relative L2 (max abs 0.003408); its input was saved native `attn_norm`, not formal attention input.

Earlier n8 router-margin analysis was diagnostic only and preceded the scale correction. The current formal gate remains blocked on the three cases above.

Historical n1025 router traces (old scale) showed an expert-set difference at layer 1, token position 42. The corrected formal-512 gate now passes n1025, so this trace does not describe the current failure set.

With the corrected scale, n1025 passes the formal-512 oracle comparison (cos 0.999887, KL 0.007113, argmax 1323). Current formal-gate artifacts: `/Volumes/Samsung970EVOPlus/dev-projects/strata-gemma4-assets/check-formal512-scalefix/`.

With corrected scale and the formal 512-token oracle, CPU-ref n2057 also fails (cos 0.999181893, KL 0.342210, argmax 1262 matches). The long-prefix mismatch is not specific to Metal GPU execution; root cause remains unknown. CPU-ref artifacts: `/Volumes/Samsung970EVOPlus/dev-projects/strata-gemma4-assets/cpuref-n2057-scale512/`.

CPU-ref also fails n32 (cos 0.995887541, KL 0.059782) and `zh-tf13@53` (cos 0.999996534, KL 0.025127; argmax 44953 vs oracle 79285); Metal is nearly identical. This points away from a GPU-only cause but does not identify the oracle or shared implementation root. Artifacts: `/Volumes/Samsung970EVOPlus/dev-projects/strata-gemma4-assets/cpu-ref-shortcases-512/`.

## Bench (`bench_median.tsv`, n=3 each, teacher-forced decode)

Pre-Q-MM corrected-scale engine; the benchmark gate passed all 20 runs. Numerical parity was blocked, so those figures are diagnostic, not release performance claims.

| mode | kind | tps (median) | wall s (median) | arena MiB | reads MiB | hits / misses |
|---|---|---:|---:|---:|---:|---:|
| resident | prefill256 | 22.2 | 11.68 | — | — | — |
| resident | prefill2048 | 21.1 | 97.24 | — | — | — |
| resident | decode256 | 10.7 | 29.59 | — | — | — |
| stream | prefill256 | 18.6 | 15.60 | 4094.69 | 60143.85 | 0 / 0 |
| stream | prefill2048 | 18.0 | 115.44 | 4094.69 | 495557.98 | 0 / 0 |
| stream | decode256 | 7.7 | 41.31 | 4094.69 | 54047.65 | 54135 / 7301 |

`maxrss` was not captured. Live `vmmap` sample: 7.2 GiB physical footprint. System sample: 1,119.62 MB / 2,048 MB swap used, 92% free memory; system-wide values are not attributable solely to Gemma.

Artifacts: `/Volumes/Samsung970EVOPlus/dev-projects/strata-gemma4-assets/bench-scalefix-postdiag/`.

## Q-only MPP follow-up benchmark (2026-11-29)

The Q-MM build passed all 20 runs (0 failures, 0 missing stream-stat lines; 1,117.8 seconds). Detailed median comparison and Q-MM wall/read/cache data are in the [validation report](../../../reports/001-gemma4-metal-validation.md#q-only-mpp-integration-benchmark-2026-11-29). Parity remains blocked, so this benchmark is diagnostic, not a release claim.

Artifacts: `/Volumes/Samsung970EVOPlus/dev-projects/strata-gemma4-assets/qmm-integration-final/` (`bench_summary.json`, `bench_median.tsv`, `bench_raw.tsv`).

## Remaining work

- Resolve the three remaining canonical failures: n32, n2057, and `zh-tf13@53`; the complete run passed 42/45. See exact metrics in the report and artifacts in `qmm-integration-final`.
- The Q-MM benchmark passed 20/20, but is diagnostic until the parity gate passes; rerun on the release candidate after resolving parity failures.
- Q-MM remains diagnostic-only: the normal CLI and server default to GEMV, and `--q-mm` is rejected in server mode. Same-input layer-0 diagnostics completed for n32, n2057, and `zh-tf13@53`; Q-MM post-RoPE Q is closer to the oracle in n32/Chinese, but farther in n2057. This is not a full parity result. Artifacts: `/Volumes/Samsung970EVOPlus/dev-projects/strata-gemma4-assets/qmm-diagnostics-round4/`.

The E2E server and CodeAct smoke check on port 8096 completed. Report: [`reports/001-gemma4-metal-validation.md`](../../../reports/001-gemma4-metal-validation.md); mirrored at `/Users/yhsung/Library/Mobile Documents/iCloud~md~obsidian/Documents/wiki/raw/assets/strata-gemma4/001-gemma4-metal-validation.md`.

## Blocker

Gate thresholds remain fixed (KL ≤ 0.010, cosine ≥ 0.999). Do not relax them to mask the remaining divergence.
