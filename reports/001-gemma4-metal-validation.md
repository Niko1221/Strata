# Gemma 4 26B-A4B Metal validation

**Status: blocked; parity gate remains incomplete.** This branch is an engineering preview, not a released model and not supported by `strata launch`.
**Execution plan:** [001-gemma4-q-projection-mpp.md](../docs/superpowers/plans/001-gemma4-q-projection-mpp.md)

## Scope and provenance

- Model: `unsloth/gemma-4-26B-A4B-it-GGUF@c099eb48e663fd284577b04978a94ffccb261841`, `UD-Q4_K_S`.
- Artifact: 16,487,610,080 bytes; SHA256 `675de4b188a3072c9da8260fe2eddfdb7d03b16f615b6619021989d929a51b2b`.
- Machine: Apple M2 Max, 64 GB unified memory.
- Reference: llama.cpp Metal oracle; no callback-based logits were used for acceptance because installing the callback changed its numerical output.
- Scope: text inference, resident and SSD expert-stream modes. No vision, other quantizations, GPU backends, or MTP.

## Numerical acceptance

Formal acceptance uses the planned 512-token llama_decode batch; smaller oracle chunks are diagnostics only. The previous hardcoded embedding scale (53.065103) differed from √2816 (53.06599665); it is now derived with `std::sqrt(float(kEmb))`, matching the oracle's embedding and router scaling. Thresholds remain cosine ≥ 0.999 and KL ≤ 0.010, with the existing top-1 mismatch rule.

**Pre-Q-MM baseline (clean build, formal oracle chunk 512):** 42/45 passed in 502 seconds. Failed cases:

| Case | Failure |
|---|---|
| n32 | cosine 0.995871 < 0.999; KL 0.059335 > 0.010 |
| n2057 | KL 0.300036 > 0.010 |
| zh-tf13@53 | KL 0.025234; top-1 mismatch 79285 vs 44953, gap 0.3429 |

Passed checks include n1023 (cos 0.999835, KL 0.008025), n1024 (cos 0.999321, KL 0.005110), n1025 (cos 0.999887, KL 0.007113), all 16 English teacher-forced steps, 15/16 Chinese steps, resident/SSD bitwise equality, greedy generation equality, and expert-profile save/reload/rejection behavior. Before the scale correction, the same formal-512 gate passed 39/45; the corrected scale resolves the n1023/n1024/n1025 failures but leaves n32, n2057, and zh-tf13@53.

**Latest Q-only MPP integration run (2026-11-29; canonical 512/512):** 42/45 passed in 456 seconds with frozen tokenizer/template assets from the pre-Q-MM canonical artifacts. Failures: n32 (cos 0.995893, KL 0.060166; pre-Q-MM KL 0.059335), n2057 (KL 1.219234; top-1 1262 vs 723, gap 2.9769; pre-Q-MM KL 0.300036), and `zh-tf13@53` (KL 0.024900; top-1 79285 vs 44953, gap 0.3429; pre-Q-MM KL 0.025234). All 16 English and 15/16 Chinese teacher steps ran; canonical acceptance remains blocked.

On the saved first 32 layer-0 rows, Q8_0 MPP `gemm_f16` reduced raw-Q error against formal rows from baseline GEMV relative L2 1.312e-4 / max abs 0.06842 to 5.204e-6 / 0.003408. Token 32's M=1 probe matched exactly. The M=32 probe uses the pre-integration native `attn_norm` trace, so residual includes upstream input differences. Better layer-0 raw-Q parity did not translate into passing final n32 logits.

An isolated MPP probe on Apple M2 Max used the saved layer-0 token-32 `attn_norm` row and actual `blk.0.attn_q.weight` (Q8_0, 2816→4096), through `act_f16`, `dq_f16_8`, and `gemm_f16_64_64_4` with M=1. It matched the formal raw-Q row exactly (relative L2 0, max abs 0). This proves row-level feasibility for the existing dense-MM path, not full model parity. Probe inputs/output: `/Volumes/Samsung970EVOPlus/dev-projects/strata-gemma4-assets/densemm-q-probe/`.

Oracle chunk sizes below 512 remain useful diagnostics but are not acceptance settings. The rebuilt oracle now defaults to 512; a direct check confirmed its default output matches an explicit `STRATA_ORACLE_CHUNK=512` run.

Historical router traces (before the embedding-scale correction) found an expert-set mismatch at n1025, layer 1, token position 42, with a small CPU 8th/9th-logit margin. The corrected formal-512 gate now passes n1025, so these traces do not describe the current failure set.

The earlier n8 host-double router experiment and CPU-ref comparisons were diagnostic runs with the old scale and oracle chunk 8; they are superseded by the corrected-scale formal-512 gate and are not acceptance evidence.

The corrected formal-512 full-gate artifacts are in `/Volumes/Samsung970EVOPlus/dev-projects/strata-gemma4-assets/check-formal512-scalefix/`.

With the corrected scale and formal 512-token oracle, CPU-ref n2057 also fails: cosine 0.999181893, KL 0.342210, argmax matches at 1262. The long-prefix divergence is not unique to GPU execution; its root cause remains unknown.

CPU-ref comparison artifacts are in `/Volumes/Samsung970EVOPlus/dev-projects/strata-gemma4-assets/cpuref-n2057-scale512/` (`cpu.f32`, `oracle.f32`, and run logs).

CPU-ref also reproduces the formal-512 mismatches at n32 (cosine 0.995887541, KL 0.059782) and `zh-tf13@53` (cosine 0.999996534, KL 0.025127; argmax 44953 vs oracle 79285). Metal results are nearly identical on these cases. The three remaining failures are therefore not isolated to the GPU path; the mismatch origin is still unproven.

Post-fix batch-sensitivity diagnostics: at n32, oracle chunks 1/8 give GPU KL 0.000046/0.000048 and CPU-ref KL 0.000019/0.000018, while the formal 512-token call gives 0.059335/0.059782. The approved 512-token setting remains the acceptance basis. For `zh-tf13@53`, GPU/CPU-ref KL remains about 0.023–0.025 across chunks 1, 8, and 512, so batch size alone does not explain that failure. Diagnostics: `/Volumes/Samsung970EVOPlus/dev-projects/strata-gemma4-assets/oracle-batchdiag-scalefix/`.

A diagnostic oracle with internal `n_ubatch=8` but `llama_decode` calls still 512 tokens passed 43/45: n32 passes (KL 0.000048), n2057 improves to KL 0.238841, and `zh-tf13@53` still fails (KL 0.023211). Because it changes the oracle's internal microbatch from the established 512/512 configuration, this run is diagnostic; the canonical acceptance remains 512/512.

The native resident prefill chunks at 32 tokens, but a diagnostic oracle with `n_ubatch=32` still fails n32 (CPU-ref KL 0.059938, Metal KL 0.059492). The n_ubatch=8 result is therefore not explained by simply matching the native chunk size. Reusing the saved n2057 oracle row, Metal compares at cosine 0.999179423 and KL 0.300087 (argmax matches 1262); the CPU-ref and `zh-tf13@53` comparisons were not completed.

The full `STRATA_ORACLE_DUMP` callback is invalid for parity tracing: it changed n32 logits (cosine 0.998770416, KL 0.021474 versus the formal no-dump oracle). Single-target callbacks for `attn_norm`, `Qcur_pos`, `Kcur_pos`, `Vcur_normed`, and `kqv_out` each preserved formal logits byte-for-byte. The CPU-ref trace run also produced byte-identical logits to the saved no-trace baseline.

In the validated CPU-ref/oracle trace for the final prompt token (position 32), `inp_scaled` matches bitwise; the first difference is layer-0 `attn_norm` (max delta 3.05e-5; relative L2 3.06e-7). The CPU-ref's sequential FP32 sum gives scale 0.582520366; a 256-lane tree reduction gives 0.582520545, predicting an oracle/CPU output ratio of 1.000000307 versus the observed 1.000000305. This implicates reduction order in the CPU-ref trace; the later native trace shows final-token `attn_norm` matches oracle, so this CPU-ref difference alone does not explain the native formal failure. Relative L2 grows to 1.69e-4 at `Qcur_pos`, 1.48e-4 at `Kcur_pos`, 2.66e-4 at `Vcur_normed`, 3.96e-4 at `kqv_out`, and 2.87e-4 at `attn_out`; router top-8 first differs at layer 3 (expert 45 vs 104; oracle cutoff margin 0.001612). `attn_post_norm` tracing was excluded because its callback changed final logits. Artifacts: `/Volumes/Samsung970EVOPlus/dev-projects/strata-gemma4-assets/n32-dump-one-*/`, `/Volumes/Samsung970EVOPlus/dev-projects/strata-gemma4-assets/n32-cpu-attntrace/`.

Pre-Q-MM temporary native traces preserved final n32 logits byte-for-byte; the clean pre-Q-MM production rebuild reproduced the baseline. At layer 0, token 32, `attn_norm` matched the formal oracle bitwise. The first substantial mismatch was raw `Qcur`, before query norm and RoPE: native vs formal-512 relative L2 1.37977e-4 (max abs 0.01950), but native vs selective n_ubatch=8 oracle only 7.54540e-8 (max abs 3.05e-5). Both selective oracle traces preserved their corresponding logits byte-for-byte.

This matches the pre-Q-MM kernel-path evidence. GGML selects dense `mul_mm` when `ne11 > 8`; the 33-token formal call loads `kernel_mul_mm_q8_0_f32`, while the n_ubatch=8 trace loads `kernel_mul_mv_mma_q8_0_f32`. Pre-Q-MM native `forward_chunk` accepted at most 32 and split the prompt into 32+1; its dense projections used GEMV. Evidence: `ggml-metal-common.cpp:28-35`, `gemma4_metal.cpp:292-318,1187-1193`, `gemma4.cpp:210-229`.

The isolated MPP probe used the saved layer-0 token-32 `attn_norm` row and actual Q8_0 Q weights through `act_f16`, `dq_f16_8`, and `gemm_f16_64_64_4` with M=1; it matched the formal raw-Q row exactly. This establishes row-level feasibility, not full-model acceptance. The Q-only dispatch was later integrated; see the latest gate results above.

In the pre-Q-MM baseline, post-norm/RoPE `Qcur_pos` relative L2 was 1.69253e-4 vs formal-512, 1.07086e-7 vs n_ubatch=8, and 1.18113e-6 vs CPU-ref. The n_ubatch=8 diagnostic improved n32 but did not satisfy the required 512/512 gate. The latest Q-MM n32/n2057 outcomes are recorded above; `zh-tf13@53` was not re-evaluated in that run.

## Performance measurements

Pre-Q-MM three-run medians from the corrected-scale engine, measured 2026-11-28. These were diagnostic baseline results, not release performance claims.

| Mode | Test | tok/s | Wall (s) | Arena (MiB) | Read (MiB) | Cache hits / misses |
|---|---|---:|---:|---:|---:|---:|
| Resident | Prefill 256 | 22.2 | 11.68 | — | — | — |
| Resident | Prefill 2048 | 21.1 | 97.24 | — | — | — |
| Resident | Teacher decode 256 | 10.7 | 29.59 | — | — | — |
| SSD stream, 4 GiB | Prefill 256 | 18.6 | 15.60 | 4094.69 | 60143.85 | 0 / 0 |
| SSD stream, 4 GiB | Prefill 2048 | 18.0 | 115.44 | 4094.69 | 495557.98 | 0 / 0 |
| SSD stream, 4 GiB | Teacher decode 256 | 7.7 | 41.31 | 4094.69 | 54047.65 | 54135 / 7301 |

The pre-Q-MM benchmark gate passed all 20 runs (three measured runs per mode/test, plus warmups); no stream-stat lines were missing. `maxrss` was not captured. A live `vmmap` sample reported 7.2 GiB physical footprint; the system snapshot showed 1,119.62 MB swap used of 2,048 MB and 92% free memory. System-level values do not attribute swap use to Gemma.

Artifacts: `/Volumes/Samsung970EVOPlus/dev-projects/strata-gemma4-assets/bench-scalefix-postdiag/` (`bench_median.tsv`, `bench_raw.tsv`, `bench_summary.json`, `bench_vmmap.txt`, `bench_sysinfo.txt`).

### Q-only MPP integration benchmark (2026-11-29)

The Q-MM build passed all 20 benchmark runs in 1,117.8 seconds, with no failed runs or missing stream-stat lines. These are three-run medians; parity remains blocked, so they are diagnostic only. The Δ column compares runs one day apart and is not a controlled causal estimate.

| Mode | Test | Pre-Q-MM tok/s | Q-MM tok/s | Δ | Q-MM wall (s) | Arena (MiB) | Read (MiB) | Hits / misses |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Resident | Prefill 256 | 22.2 | 24.5 | +10.4% | 10.69 | — | — | — |
| Resident | Prefill 2048 | 21.1 | 22.1 | +4.7% | 93.05 | — | — | — |
| Resident | Teacher decode 256 | 10.7 | 11.1 | +3.7% | 28.68 | — | — | — |
| SSD stream, 4 GiB | Prefill 256 | 18.6 | 17.4 | −6.5% | 16.55 | 4094.69 | 52176.64 | 0 / 0 |
| SSD stream, 4 GiB | Prefill 2048 | 18.0 | 17.1 | −5.0% | 121.43 | 4094.69 | 464491.00 | 0 / 0 |
| SSD stream, 4 GiB | Teacher decode 256 | 7.7 | 7.6 | −1.3% | 42.07 | 4094.69 | 52375.39 | 54186 / 7249 |

`maxrss` was not captured. Artifacts: `/Volumes/Samsung970EVOPlus/dev-projects/strata-gemma4-assets/qmm-integration-final/` (`bench_summary.json`, `bench_median.tsv`, `bench_raw.tsv`).

## Integration and remaining work

- E2E server and CodeAct smoke check completed on `127.0.0.1:8096`; this does not override the unresolved parity gate.
- Keep this branch preview-only. Do not advertise release readiness or relax parity thresholds.
- Resolve n32, n2057, and `zh-tf13@53`; the pre-Q-MM clean default build passed 42/45 on the formal 512-token oracle setting. The derived embedding scale clears n1023/n1024/n1025. Corrected-scale CPU-ref n2057 also failed (cos 0.999181893, KL 0.342210, matching argmax), so the long-prefix discrepancy was not GPU-only. Router override remains removed; layer-0 Q trace capture is available only through explicit diagnostic flags.
- The Q-only MPP integration has not passed the canonical parity gate. Its benchmark passed 20/20 runs; see the comparison above. Runtime now defaults to GEMV; Q-MM remains diagnostic opt-in. Do not treat these measurements as release performance evidence.

## Evidence files

- Formal 512/scalefix gate (canonical): `/Volumes/Samsung970EVOPlus/dev-projects/strata-gemma4-assets/check-formal512-scalefix/check_gemma4_results.tsv` and `/Volumes/Samsung970EVOPlus/dev-projects/strata-gemma4-assets/check-formal512-scalefix/check_gemma4_summary.json`.
- Q-only MPP canonical 512/512 run (2026-11-29): `/Volumes/Samsung970EVOPlus/dev-projects/strata-gemma4-assets/qmm-integration-final/check_gemma4_results.tsv` and `check_gemma4_summary.json` (42/45; n32, n2057, and `zh-tf13@53` failed).
- Post-scalefix benchmark (diagnostic, parity blocked): `/Volumes/Samsung970EVOPlus/dev-projects/strata-gemma4-assets/bench-scalefix-postdiag/`.
- Historical chunk-8/no-override diagnostic: `/Volumes/Samsung970EVOPlus/dev-projects/strata-gemma4-assets/check_gemma4_results.no-override-defaultchunk.tsv` and `/Volumes/Samsung970EVOPlus/dev-projects/strata-gemma4-assets/check_gemma4_summary.no-override-defaultchunk.json`; these predate the scale correction and are not acceptance results.
- Host-double router diagnostic: `/Volumes/Samsung970EVOPlus/dev-projects/strata-gemma4-assets/check_gemma4_results.hostdouble-defaultchunk.tsv` and `/Volumes/Samsung970EVOPlus/dev-projects/strata-gemma4-assets/check_gemma4_summary.hostdouble-defaultchunk.json`; historical, not canonical.
- Corrected-scale CPU-ref n2057 comparison: `/Volumes/Samsung970EVOPlus/dev-projects/strata-gemma4-assets/cpuref-n2057-scale512/`.
- Corrected-scale CPU-ref n32 and `zh-tf13@53` comparisons: `/Volumes/Samsung970EVOPlus/dev-projects/strata-gemma4-assets/cpu-ref-shortcases-512/`.
- Oracle batch-sensitivity diagnostics (corrected scale): `/Volumes/Samsung970EVOPlus/dev-projects/strata-gemma4-assets/oracle-batchdiag-scalefix/`.
- Detailed current gate and measured benchmark notes: [`docs/bench-results/2026-11-28-gemma4-metal-status/README.md`](../docs/bench-results/2026-11-28-gemma4-metal-status/README.md).
- User-facing scope and memory caveats: [`docs/GEMMA4.md`](../docs/GEMMA4.md).

## Same-input layer-0 Q diagnostic

The diagnostic trace run completed for the three unresolved parity cases. It is a layer-0 comparison, not a full-logit or canonical acceptance run. GEMV and Q-MM received byte-identical `attn_norm` traces for every prompt row. Raw-Q relative L2 compares GEMV against Q-MM over all prompt rows. The other oracle comparisons use the matching final `llama_decode` microbatch only; the oracle callback overwrites earlier trace dumps. `qcur` is the post-query-normalization/RoPE tensor (`Qcur_pos-0`).

| Case | Prompt tokens | Oracle rows | Same input | Raw-Q GEMV vs Q-MM rel L2 | `attn_norm` GEMV vs oracle rel L2 | Post-RoPE GEMV vs oracle rel L2 | Post-RoPE Q-MM vs oracle rel L2 |
|---|---:|---:|:---:|---:|---:|---:|---:|
| n32 | 33 | 33 | yes | 1.314e-4 | 6.469e-8 | 1.639e-4 | 7.590e-6 |
| n2057 | 2058 | 10 | yes | 1.315e-4 | 7.798e-8 | 1.759e-7 | 1.573e-4 |
| zh-tf13@53 | 53 | 53 | yes | 1.139e-4 | 7.640e-8 | 1.568e-4 | 1.822e-6 |

Q-MM's layer-0 post-RoPE output is closer to the oracle for n32 and `zh-tf13@53`, but substantially farther for the final n2057 microbatch. The kernel difference is real on exactly the same layer input, but its effect is case-dependent. This is insufficient to promote Q-MM or claim an end-to-end parity fix; keep GEMV as the runtime default and retain the canonical gate.

Summary and raw traces: `/Volumes/Samsung970EVOPlus/dev-projects/strata-gemma4-assets/qmm-diagnostics-round4/qmm_diagnostic_summary.json`.

Reproduction:

```sh
A=/Volumes/Samsung970EVOPlus/dev-projects/strata-gemma4-assets
D="$(mktemp -d "$A/qmm-diagnostics-run.XXXXXX")"
ln -s "$A/tokenizer" "$D/tokenizer"
uv run --python-preference only-managed --no-project --with numpy --with jinja2 \
  --with-requirements terminal/requirements-gemma4.txt \
  python engine/metal/tests/check_gemma4.py --q-diagnose \
  --model "$A/gemma-4-26B-A4B-it-UD-Q4_K_S.gguf" \
  --engine engine/build-metal/strata-gemma4-metal \
  --oracle "$A/gemma4-oracle" --artifacts "$D"
```
