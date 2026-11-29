# Gemma 4 26B-A4B-IT on Apple Silicon

**Status: engineering preview only; parity validation is in progress.** This is not a released Strata model and is not available through `strata launch`.

## Tested configuration

- Model: `unsloth/gemma-4-26B-A4B-it-GGUF@c099eb48e663fd284577b04978a94ffccb261841`
- File: `gemma-4-26B-A4B-it-UD-Q4_K_S.gguf`, 16,487,610,080 bytes; SHA256 `675de4b188a3072c9da8260fe2eddfdb7d03b16f615b6619021989d929a51b2b`
- Scope: native Metal text inference, resident or SSD expert arena. No vision, other quantizations, other GPU backends, or MTP.
- Test machine: Apple M2 Max, 64 GB unified memory. A sampled resident process reported 7.2 GiB physical footprint in `vmmap`; this is process footprint, not total Metal allocation or a general memory requirement.
## Status and limitations

Pre-Q-MM corrected-scale baseline: the clean-build 512/512 gate passed 42/45 in 502 seconds. Remaining baseline failures: n32 (cos 0.995871, KL 0.059335), n2057 (KL 0.300036), and `zh-tf13@53` (KL 0.025234; top-1 mismatch, gap 0.3429). Prefixes n1023, n1024, and n1025 passed. Smaller oracle chunks are diagnostic only.

With the corrected scale, n1025 passes the formal-512 oracle comparison (cos 0.999887, KL 0.007113). Earlier router traces were gathered with the old scale and do not describe the current failures.

The corrected-scale CPU-ref n2057 comparison also fails (cos 0.999182, KL 0.342210, argmax matches); the long-prefix discrepancy is not limited to Metal GPU execution.

CPU-ref also fails n32 (KL 0.059782) and `zh-tf13@53` (KL 0.025127, same top-1 mismatch); Metal is nearly identical. These failures are not isolated to GPU execution.

n32 is batch-sensitive: native CPU/Metal outputs are close to oracle chunks 1/8, but differ at the formal 512-token setting. Acceptance remains 512; diagnostic chunk results do not replace it.

A separate internal-`n_ubatch=8` diagnostic kept each `llama_decode` call at 512 tokens and passed 43/45 (n32 passed; n2057 and `zh-tf13@53` still failed). This changes the oracle's internal microbatch and does not replace the canonical 512/512 acceptance run.

Before Q-MM integration, layer-0 token-32 native `attn_norm` matched formal-512 bitwise, but raw `Qcur` differed by relative L2 1.37977e-4; the selective n_ubatch=8 oracle differed by 7.54540e-8. GGML used `mul_mm` for the 33-token formal call; native split 32+1 and used GEMV. The isolated M=1 MPP Q probe matched the formal raw-Q row exactly. For rows 0–31, M=32 MPP reduced raw-Q error from GEMV 1.312e-4 to 5.204e-6 relative L2 (max abs 0.003408); its input was saved native `attn_norm`, not formal attention input.

The latest full canonical 512/512 run (tokenizer dependencies and frozen assets present) reports 42/45. Failures: n32 (cos 0.995893, KL 0.060166), n2057 (KL 1.219234, top-1 1262 vs 723, gap 2.9769), and `zh-tf13@53` (KL 0.024900, top-1 79285 vs 44953, gap 0.3429). n2057 is worse than the pre-Q-MM baseline KL 0.300036; the gate remains blocked.

The final run used `tokenizers` and `jinja2` through `uv` and the frozen tokenizer/chat-template assets from the pre-Q-MM canonical artifacts.

The same-input layer-0 Q diagnostic completed for n32, n2057, and `zh-tf13@53`: Q-MM post-RoPE Q was closer to the oracle in n32 and the Chinese case, but farther in n2057. See the [diagnostic report](../reports/001-gemma4-metal-validation.md#same-input-layer-0-q-diagnostic). These local traces do not change the formal acceptance thresholds or promote the preview to production.

Do not use this preview for production or treat the n=8 result as full parity. The acceptance limits remain cosine ≥ 0.999, KL ≤ 0.010, and the specified top-1 check.

## Diagnostic performance baseline (teacher-forced decode, n=3; pre-Q-MM)

The Q-only MPP build passed all 20 benchmark runs on 2026-11-29; numerical parity remains blocked, so performance is diagnostic, not release evidence. The table below is the pre-Q-MM baseline; see the full comparison in [`reports/001-gemma4-metal-validation.md`](../reports/001-gemma4-metal-validation.md).

| Mode | Test | tok/s | Arena MiB | Hits | Misses | Read MiB |
|---|---|---:|---:|---:|---:|---:|
| Resident | Prefill 256 | 22.2 | — | — | — | — |
| Resident | Prefill 2048 | 21.1 | — | — | — | — |
| Resident | Teacher decode 256 | 10.7 | — | — | — | — |
| SSD stream, 4 GiB | Prefill 256 | 18.6 | 4094.69 | 0 | 0 | 60143.85 |
| SSD stream, 4 GiB | Prefill 2048 | 18.0 | 4094.69 | 0 | 0 | 495557.98 |
| SSD stream, 4 GiB | Teacher decode 256 | 7.7 | 4094.69 | 54135 | 7301 | 54047.65 |

Pre-Q-MM memory sample only: `maxrss` was not captured; a live `vmmap` sample reported 7.2 GiB physical footprint. System snapshot showed 1,119.62 MB swap used of 2,048 MB and 92% free memory. These system-wide readings do not attribute swap use to Gemma. The Q-MM benchmark did not capture memory samples.

Pre-Q-MM raw artifacts: `/Volumes/Samsung970EVOPlus/dev-projects/strata-gemma4-assets/bench-scalefix-postdiag/`. Q-MM artifacts: `/Volumes/Samsung970EVOPlus/dev-projects/strata-gemma4-assets/qmm-integration-final/`.

## Release gate

Release documentation and availability require the complete numerical parity suite, SSD-stream/resident equality, service/API tests, and real CodeAct execution. Current numerical status is documented in [`docs/bench-results/2026-11-28-gemma4-metal-status/README.md`](bench-results/2026-11-28-gemma4-metal-status/README.md), with the full report at [`reports/001-gemma4-metal-validation.md`](../reports/001-gemma4-metal-validation.md) and raw test artifacts in the external asset directory.
