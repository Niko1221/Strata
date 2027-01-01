# Proposed PR description (G16 benchmark contribution — NOT submitted)

**Status: DRAFT for future owner-authorized submission. No PR, issue, comment, push, or release
exists or was created by the G16 campaign.**

---

**Title:** benchmark-results: Qwen4-35B-A3B UD-IQ4_XS on Quadro RTX 5000 (sm_75) — standard-v1,
MTP-enabled accepted production configuration (512K context)

**Body:**

Adds one standard-v1 benchmark result for Qwen4-35B-A3B UD-IQ4_XS on NVIDIA Turing
(Quadro RTX 5000 Mobile, 16 GB, sm_75), Fedora 45, engine Q4 Lite 0.1.94-cuda13 (source build),
Strata 0.2.44 (`464a7bde…`).

- **Run:** `20261227T064857Z-f7e75c98`, protocol `strata-qwen38-thinking-v1-draft.1` (draft),
  status complete, 21/21 required requests, 0 failed, 0 skipped; 2 min 29 s after model load.
- **Configuration:** accepted production profile `qwen4-p7750-ctx512k-mtp` — context 524288,
  KV int8, kv-resident 32768, prefill 4096, MTP sidecar with `--spec 3 --spec-min-p 0.5`
  (2 active draft positions), expert-cache auto, vram-reserve 512. Track: custom.
- **Medians:** short decode 85.5 tok/s; prompt-4k 1,395.6 prompt / 80.7 decode / 2.94 s TTFT;
  prompt-16k 1,445.0 prompt / 76.8 decode / 11.36 s TTFT (n=3 each; engine timings + client
  first-token).
- **Sanity:** 10/12 (I2/R4 strict-JSON — known output-contract class for this model on every
  baseline to date; documented in the run README).
- **MTP note:** decode figures are MTP-assisted; the project's pre-MTP baseline on the same GPU
  and suite (same engine lineage, `--spec 2`, no sidecar) measured 65.3/64.2/64.2 decode with
  prefill/TTFT at parity — the delta isolates the MTP effect. Both are project-measured records.
- **Known deviation (disclosed):** the runner was invoked in `--url` mode against the loaded
  server, so `results.json` carries contract-explained nulls for `configuration.kv_cache/mtp/
  prefill` and hashed only `trunk40.gguf` in `model.files`; the effective configuration and full
  model provenance are recorded in the attached sanitized run config and the contribution README.
  A profile-mode re-run is available as a separately authorized follow-up if preferred.
- **Working-tree note:** two pre-existing staged harness edits (`strata-pack-discovery-v1`,
  prepared during earlier contribution staging) were present in the tree used for this run and
  were not modified; happy to include, re-verify without them, or drop per maintainer preference.

Artifacts: `docs/bench-results/2026-12-27-standard-quadro-rtx-5000-20261227T064857Z-f7e75c98/`
(results.json, outputs.jsonl, config.json, README.md, provenance/) — staged locally at
`evidence/g16-benchmark/contribution/benchmark-results/` pending owner authorization.

Checklist before any submission: maintainer submission guidelines (CONTRIBUTING.md) re-read;
redaction re-inspected; `bench_results_index.py --check` run; draft protocol ID labelled; no model
weights or packs included.