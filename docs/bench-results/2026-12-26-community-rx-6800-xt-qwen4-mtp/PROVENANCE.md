# Provenance summary

Full provenance is embedded in the artifacts themselves; this file indexes it.

| Item | Value | Where recorded |
|---|---|---|
| Measurement date | 2026-12-26 (UTC), window 02:53:31–03:16:03Z | `results-r1-paired.json`, R2 `results.json` run blocks |
| Hardware | RX 6800 XT gfx1030 16 GiB; Xeon W-2133; 62 GiB RAM; Fedora 45 host; Ubuntu 24.04.5 container base | `README.md`, R2 `results.json` hardware blocks, `REPRODUCE.md` |
| ROCm | Core SDK 10.2 (custom TheRock), HIP runtime 7.17.26434; driver not reported (null + reason in R2 JSON) | `README.md`, `REPRODUCE.md`, R2 `results.json` |
| Strata | v0.2.42, commit `64056e7d70b1a39ab2a69bb5bb33896e881a7bfd` | R2 `results.json` software blocks, `README.md` |
| Engine | Q4 Lite 0.1.94 custom `linux-x86_64-hip-rx6000` release build | engine-log excerpts, R2 `results.json`, `README.md` |
| Container image | `sha256:5a26d2c001f1c1dbcd15bce3b240fc26207ba8608e7ee7c83f35569d234d6853` | `README.md`, `REPRODUCE.md` |
| Model | `qwen4-35b-a3b-ud-iq4_xs` UD-IQ4_XS; `trunk40-UD-IQ4_XS.gguf` SHA-256 `2d1d1cd5…fe7f7`; unsloth rev `252c8a4e…be5c` | R2 `results.json` model blocks, `config/run-config-comparison.md` |
| MTP pack | M019-generated; `dense.bin` `5c081e3d…`, `experts.bin` `26b132ed…` (+ .txt manifests); 6/6 | `config/run-config-comparison.md`, `engine-logs/` |
| Run configs | baseline `ac23eacd…584b5`; tuned `eabe0798…bac5` (single-variable delta) | `config/run-config-comparison.md` |
| R2 protocol | `strata-qwen38-thinking-v1-draft.1` (DRAFT), corpus `e75eff8b…68407` | R2 `results.json` protocol blocks, `README.md` |
| R2 run ids | `20261226T030327Z-86ff32dd` (baseline), `20261226T031306Z-93e02d6b` (tuned) | R2 `results.json` run blocks |
| Sampling/template | identical both arms; template sha256 `50383841…4e78` | R2 `results.json` configuration blocks |
| Cache state | R1: cached_tokens=0 all 46 requests (nonce-bust); R2: cold start, cached_tokens=0 all requests | `workloads.jsonl`, R2 `outputs.jsonl` |
| Original evidence | preserved separately in the MISSION-022 workspace (this package is the sanitized benchmark-only derivative) | mission workspace |

Sanitization: host/user names, local addresses, and credentials are absent or placeholder-ised;
container-internal paths retained (not personal); benchmark-local API keys never recorded; the
production API key appears only as a SHA-256 fingerprint in the mission evidence (not in this package).