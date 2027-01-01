# G16 LOCAL CONTRIBUTION CHECKLIST (Phase 2 audit; execution-prep)

**Status:** checklist prepared; package will be staged at Phase 7. **NO upstream writes in G16**
(no branch, no push, no PR, no issue, no comment, no release, no upload).

## Verified current contribution path (audited 2026-12-27)

- **Destination format:** `docs/bench-results/<UTC-date>-standard-quadro-rtx-5000-<run-id>/`
  (verified current: `docs/BENCHMARK_PROTOCOL.md` line 449 — "Add docs/bench-results/<UTC-date>-
  standard-<hardware>-<run-id>/ containing README.md, results.json, sanitized configuration, engine
  logs, and outputs.jsonl. Small extra provenance files are allowed. Never add model weights or
  generated packs."). Hardware slug `quadro-rtx-5000` consistent with existing `standard-<hardware>`
  folders (e.g., `2026-12-06-standard-gtx-1080-ti-5f7120cf`).
- **Workflow:** the project's benchmark-results PR workflow (C3.39 precedent at
  `strata/reports/C3.39-7750-STRATA-CONTRIBUTION/PR-STAGING/`: benchmark-results/ + provenance/ +
  telemetry/ + bench-report.md + run-config + cover README + MANIFEST.sha256). Submission per
  `docs/BENCHMARK_PROTOCOL.md` "Submit and review" → CONTRIBUTING.md pull-request path.
  **NEVER GitHub Issues** (mission policy + protocol).
- **Draft-phase labeling:** results labelled with draft protocol ID `strata-qwen38-thinking-v1-draft.1`
  (protocol status: draft, implemented in `strata bench run`).
- **Result contract:** `format: "strata-standard-benchmark"`, `schema_version: 1`; runner-generated
  results.json validated with `strata bench report DIR`; index check `tools/bench_results_index.py
  --check`.

## Local package contents (to be staged at Phase 7, mirroring C3.39)

- [ ] `benchmark-results/` — runner output: results.json, outputs.jsonl, config.json, README.md
      (from `evidence/g16-benchmark/standard-v1/run1/`)
- [ ] `provenance/` — chat template, corpus build/manifest references
- [ ] `telemetry/` — campaign resource telemetry (CSV/JSONL)
- [ ] `bench-report.md` — `strata bench report` output
- [ ] run-config (sanitized; Candidate D production config, fingerprint `82c903a0…`)
- [ ] cover `README.md` — Contribution A (standard benchmark) + campaign context
- [ ] proposed PR description (`PR-DESCRIPTION.md`)
- [ ] `MANIFEST.sha256` + verification
- [ ] this checklist (finalized)

## Validation requirements (Phase 7)

- [ ] Required files present; format checks pass (`bench report` rc=0; index `--check` ok).
- [ ] Hashes verified; metadata internally consistent (run id, protocol, corpus sha, model hashes).
- [ ] Results agree with the G16 report (numbers transcribed from runner output, not retyped).
- [ ] Redaction inspection: no home folders, user/host names, private addresses, or keys
      (runner sanitizes; manual review of every staged file).
- [ ] No model weights or generated packs included.
- [ ] Staged bench-harness edits (`strata-pack-discovery-v1`) disclosed in the package
      (state recorded: `bench_facts.py` d92ee0f7…, `bench_standard.py` 330973e3…; +141/+21;
      UNMODIFIED; required for pack model-file discovery; part of the tree since C3.39; used by
      this campaign's runner invocation).
- [ ] Any required field that cannot be generated from actual evidence: marked missing + explained;
      never invented.

## Conflicts check

- No conflict found between contribution requirements and local evidence/approved scope: the
  standard-v1 runner output satisfies the result contract; custom-track labelling matches G4/C3.39
  precedent; the campaign's custom workloads (matrix/probes/functional/stability) are supplementary
  project evidence, NOT part of the standard-v1 contribution folder (optionally referenced in the
  cover README as project-internal evidence, clearly labelled).
## Validation results (executed 2026-12-27)

- [x] Required files present: benchmark-results/{results.json, outputs.jsonl, config.json,
      README.md, provenance/}, run-config-sanitized.json, bench-report.md, telemetry/,
      PR-DESCRIPTION.md, README.md (cover), CHECKLIST.md, MANIFEST.sha256.
- [x] Format checks pass: `strata bench report` rc=0 — "21 of 21 required requests finished,
      0 failed, 0 skipped"; results.json format `strata-standard-benchmark` schema_version 1;
      108 nulls all carry explanatory `missing` entries (contract-compliant).
- [x] Hashes verified: results.json sha256 recorded in campaign summary
      (`g16-summary-d-bench.json` phase_a_bench.results_sha256); package MANIFEST.sha256 verified.
- [x] Metadata internally consistent: run id `20261227T064857Z-f7e75c98` identical across
      results.json / bench-report.md / cover README; protocol `strata-qwen38-thinking-v1-draft.1`;
      corpus `e75eff8b…`; model trunk40 `2d1d1cd5…`; strata commit `464a7bde…`; engine 0.1.94.
- [x] Results agree with the G16 report (numbers transcribed from runner output/bench-report,
      not retyped): medians 109.7/85.5/0.46/6.5; 1395.6/80.7/2.94/9.3; 1445.0/76.8/11.36/18.0;
      quality 10/12.
- [x] Redaction inspection: no home folders/usernames/hostnames/private addresses/keys in
      benchmark-results/ (runner sanitizes command to `<user>`; verified 0 matches for
      [local username]//home/ in config.json, README.md, provenance/, outputs.jsonl; results.json contains
      only the runner-sanitized command string with `<user>` placeholder — project directory name
      retained, judged acceptable and disclosed). run-config-sanitized.json: all absolute paths
      replaced with `<project-root>` placeholders; verified 0 private-path matches.
- [x] No model weights or generated packs included.
- [x] Staged bench-harness edits disclosed (state `d92ee0f7…`/`330973e3…`; UNMODIFIED; required
      for pack discovery; owner decision at submission time).
- [x] Missing-field policy: `--url`-mode configuration nulls are runner-explained (not invented);
      effective configuration recorded from actual campaign evidence (run-config + engine argv +
      fingerprint); model provenance referenced from verified records.
- [x] NO upstream writes: no branch, no push, no PR, no issue, no comment, no release, no upload
      (verified: git status unchanged apart from the pre-existing staged edits; no network writes).
