# 2026-12-23 — Flower 3D workload report (DRAFT; Strata runtime attribution unverified)

> **Publication status: NOT READY.** This is a preliminary, manually curated account of a LAPO/Laya-coordinated Flower 3D software-generation workload. The available material does not independently establish that the reported counters came from the stated Strata model/runtime instance. Do not submit this as a verified Strata benchmark or remove the Draft status until the evidence gaps below are resolved.

## Scope and classification

This document records user-reported counters associated with a Flower 3D workload. It is an end-to-end application/workflow observation, **not** a `strata bench run`, not a controlled model-quality comparison, and not evidence of a Strata engine speedup.

The reported components are kept separate:

- **LAPO:** orchestration/accounting counters.
- **Laya:** decision-classification counts.
- **Strata:** output-token and weighted-decode values reported in the prior summary; raw engine evidence was not supplied for independent verification.

The exact run ID, start/end timestamps, LAPO version/commit for this run, raw event records, and full runtime logs are unavailable in the current evidence set.

## Hardware and runtime context

| Item | Reported value | Evidence status |
| --- | --- | --- |
| CPU | Intel Core i5-13600K | User's established PC configuration; not independently captured for this run |
| GPU | NVIDIA GeForce RTX 4070, 12 GB | Visible in a reviewed UI screenshot; screenshot omitted from this bundle |
| System RAM | 32 GB DDR5 (31.8 GiB usable/displayed) | User's established PC configuration / reviewed UI screenshot |
| Strata application | 0.2.38 | Visible in the reviewed UI screenshot only |
| Strata engine | 0.1.84 | Visible in the reviewed UI screenshot only |
| Model label | Qwen4-35B-A3B / Huihui IQ3_XXS (Custom) | UI selection only; active runtime identity not established |
| Context selection | 512K | UI selection only; not proven active during the measured workload |
| Drafting selection | DFlash2 | UI selection only; actual runtime activation not established |

**Runtime evidence warning:** the reviewed screenshot showed `No model loaded` and a model download at 59% (23 GB / 38 GB). It therefore does not prove that the model was loaded or used for the measured workload, nor that DFlash2 was active. That screenshot has deliberately been excluded from this bundle because it is not positive execution evidence. Do not describe the selected UI configuration as a verified runtime configuration.

## Reported workload counters — not independently verified

| Source | Metric | Reported value | Evidence boundary |
| --- | --- | ---: | --- |
| LAPO | Completion tokens | 316,266 | Transcribed from prior summary; raw ledger absent |
| LAPO | Compaction count | 0 | Transcribed from prior summary; raw ledger absent |
| Strata | Output tokens | 320,842 | Transcribed from prior summary; raw engine telemetry absent |
| Strata | Weighted decode telemetry | 116.25 tok/s | Formula/window and raw source absent; not comparable to standard short-chat throughput |
| Laya | SIMPLE classifications | 114 | Transcribed from prior summary; raw decision log absent |
| Laya | COMPLEX classifications | 110 | Transcribed from prior summary; raw decision log absent |
| Laya | Total classifications | 224 | Arithmetic sum of the two reported class counts |

The LAPO completion count (316,266) and Strata output count (320,842) come from different reported measurement layers. Their arithmetic difference is 4,576 tokens (about 1.45% relative to the LAPO count). The available evidence does not explain that difference; it must not be labelled as token loss, duplication, or an accounting defect.

The 116.25 tok/s value is only a reported workload-weighted telemetry figure. Its aggregation window and formula are unavailable. Do not present it as standard chat decode speed or as a `strata bench run` result.

## Metrics intentionally excluded

- **Reasoning Overrides Applied = 114:** excluded because 114 is also the reported SIMPLE classification count; no override-applied event count is available.
- **History Chars Compacted = 948,337:** excluded because the reported compaction count is zero and the character count has a contradictory or unidentified measurement boundary.
- No reasoning-token total, prompt-token total, request count, tool-call count, phase duration, per-phase pass state, or phase count is inferred.

## Model provenance

The two GGUF shard names and SHA-256 values in `model-provenance.txt` were transcribed from the user's PowerShell `Get-FileHash` output. The model bytes were not supplied here, so the hashes were not recomputed. The Hugging Face repository revision is not pinned, and the exact relationship between the local shard files and the UI's download label has not been independently established. No model weights are included.

## Visual result

![Flower 3D visual preview](flower-preview.png)

This is a visual preview supplied with the project context. It is not independently tied to a specific run ID, phase record, model identity, or runtime session, and it is not proof of benchmark completion or application acceptance.

## Evidence gaps and required validation

| Required evidence | Current status |
| --- | --- |
| Raw LAPO usage ledger for this run | Not supplied |
| Raw Laya decision/event log | Not supplied |
| Strata engine log and same-instance telemetry | Not supplied |
| Proof that the stated model was loaded for this run | Not established; reviewed screenshot showed no model loaded |
| Proof of actual DFlash2 activation | Not supplied |
| Run ID and start/end timestamps | Not supplied |
| Phase-level outcomes/timings and output-quality review | Not supplied |
| `strata bench run` standard benchmark result | Not run / not supplied |
| Repeated or controlled A/B comparison | Not run |
| Independent recomputation of model-shard hashes | Not performed in this review |

Until these gaps are addressed, the report should be treated as an **incomplete workflow note**, not a verified Strata community benchmark. In particular, do not claim engine performance, DFlash2 effectiveness, model correctness, or successful runtime attribution from the current evidence.

## Included files

- `lapo-usage-extract.json` — curated partial LAPO counters; not a raw export.
- `strata-telemetry-extract.json` — curated partial Strata values and explicit runtime-evidence limitations; not a raw export.
- `laya-usage-extract.json` — curated partial Laya classification counts; not a raw export.
- `model-provenance.txt` — reported filenames and hashes, with provenance limitations.
- `flower-preview.png` — visual preview only.

---

*Draft prepared 2026-12-23. Values without raw source records remain user-reported and unverified.*
