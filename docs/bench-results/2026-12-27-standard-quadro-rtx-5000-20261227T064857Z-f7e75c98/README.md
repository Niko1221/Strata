# Strata Community Contribution — Qwen4-35B-A3B on NVIDIA Turing (Quadro RTX 5000, sm_75)

**Status:** local staging package prepared 2026-12-27 for a future pull request (G16 campaign).
**NOT submitted; nothing pushed; no branch, PR, issue, comment, or release created.** This cover
document is the contribution README. Engine source untouched (the two pre-existing staged
benchmark-harness edits are disclosed below and were NOT modified by this campaign).

## Contribution A — Performance benchmark (official `standard-v1`)

Fresh official benchmark on the **accepted Candidate D production configuration** (512K context,
MTP-enabled) of the PRECISION7750 deployment.

| Case | Prompt tok/s (median) | Decode tok/s (median) | TTFT s (median) | Total s (median) | Capped |
|---|---:|---:|---:|---:|---|
| short (~80 tok prompt) | n/a (fixed-cost dominated) | 85.5 | 0.46 | 6.5 | 3/3 |
| prompt-4k (4,064 tok) | 1,395.6 | 80.7 | 2.94 | 9.3 | 3/3 |
| prompt-16k (16,358 tok) | 1,445.0 | 76.8 | 11.36 | 18.0 | 3/3 |

- Run `20261227T064857Z-f7e75c98`, **21/21 required requests, 0 failed, 0 skipped**, status
  complete; time after model load 2 min 29 s.
- Quality sanity: **10/12** (instruction 3/4, retrieval 3/4, tool-call 4/4; I2/R4 strict-JSON —
  known output-contract class present in every historical baseline on this model, C3.31C/G4/C3.39;
  model behavior, not an engine failure).
- Protocol `strata-qwen38-thinking-v1-draft.1`, corpus `e75eff8b9feea04f…`, 512-token output cap
  (performance cases), engine-side prompt/decode timings + client first-token time, n=3 medians.
- **MTP context:** this run uses the MTP-enabled accepted production configuration (`--spec 3`,
  sidecar draft model, 2 active draft positions). Decode medians are therefore MTP-assisted; the
  pre-MTP baseline on the same GPU/suite (G4, `--spec 2`, no sidecar) measured 65.3/64.2/64.2
  decode — the +20–31% decode delta is the MTP effect; prefill/TTFT are at parity (MTP does not
  affect prefill). Both figures are from this project's measured records.
- **This is a standard-workload benchmark, NOT a 512K-prompt benchmark.** 512K capacity is
  demonstrated by the project's separate C3.38 record (499,287-token fresh prompt, 7/7 retrievals);
  this campaign's long-context probes (18K–480K exact marker retrieval, prefill 1,101–1,424 tok/s,
  480,086-token prompt) are project-internal supplementary evidence (see below), not part of the
  standard-v1 contribution folder.

## Configuration (effective, from campaign evidence)

- Profile `qwen4-p7750-ctx512k-mtp`; production fingerprint `82c903a0…`
  (`82c903a05469a91558e8ad9ff8f50516bdd6190397819d29755156f062866bf6`).
- Context 524288; KV int8; kv-resident 32768; prefill 4096; expert-cache auto; vram-reserve 512;
  MTP sidecar `mtp-rt-blk40` (hashes 3/3: experts `38878628694d…`, dense `48992cb3…`, draft_vocab
  `b1e1d3a7…`); `--spec 3 --spec-min-p 0.5`; `STRATA_SPEC_DEPTH=1`.
- Engine Q4 Lite 0.1.94-cuda13 (`fbff104d…`), source build; Strata 0.2.44 (commit `464a7bde…`);
  Control 0.1.96.
- Model Qwen4-35B-A3B UD-IQ4_XS: trunk40.gguf `2d1d1cd5…` (hashed in results.json), PLE shard2
  `419b9385…`, expert-profile `2d2b771d…` (provenance recorded in project evidence; see deviation
  note below).
- Sanitized run config: [run-config-sanitized.json](run-config-sanitized.json).

## Deviation note (results.json `--url` mode)

The runner was invoked against the already-loaded campaign server (`--url … --no-start`) rather
than via `--profile`. Consequences, both contract-compliant and disclosed:

1. `results.json` `configuration.kv_cache` / `configuration.mtp` / `configuration.prefill` are
   null **with explanatory `missing` entries** ("engine options are not exposed by a running
   server; start it from a profile or pass --config"). The effective options are recorded above and
   in the sanitized run config (actual evidence, not invented).
2. `model.files` hashed only `trunk40.gguf` (server `/props` path); the C3.39 precedent (profile
   mode) hashed 4 files. Full model provenance (trunk40 + PLE shard2 + expert-profile + sidecar)
   is recorded in the project evidence and referenced above.

No re-run was performed: the 21/21 measurements are complete and valid; a profile-mode re-run
would require a second production interruption window. If the owner prefers a profile-mode
results.json for the eventual PR, that is a separately authorized follow-up.

## Staged bench-harness edits (disclosed, NOT modified)

The working tree contains two pre-existing staged edits (`terminal/strata_cli/bench_facts.py` +141,
`terminal/strata_cli/bench_standard.py` +21 = `strata-pack-discovery-v1` model-file discovery/
hashing for packed models, prepared during C3.39 contribution staging; state recorded 2026-12-27:
`d92ee0f7…` / `330973e3…`). They are part of the tree used by this campaign's runner invocation
and were **not modified** by G16. If this contribution is ever submitted, these edits should be
included or the runner re-verified without them (owner decision at submission time).

## Project-internal supplementary evidence (NOT part of the standard-v1 folder)

The G16 campaign additionally measured (project evidence `evidence/g16-benchmark/`, report
`reports/P7750-STRATA-044-G16-BENCHMARK-RESULTS.md`): 40-run workload matrix (agentic/coding/NL at
G9B caps, NL1 @8192), 6 long-context probes (18K–480K, 30/30 exact markers), 6 functional probes
(6/6), and a 30-minute sustained stability phase (0 aborts, MTP 80.2%). These are custom-track
measurements on the accepted production configuration; they complement but do not replace the
standard-v1 contribution above.

**NL2 completion finding (disclosed):** matrix NL2 completed 4/5 (rep5 truncated at the 4096-token
cap); the sustained-stability phase contained one further truncated NL2 run (iteration 7 @4096).
Overall G16 NL2 completion: **14/16 at cap 4096**. Both truncated outputs contained all five
deterministic concepts but ended mid-final-section; neither receives full-completion credit
(overall matrix: 39/40 completed, 39/40 full-task). G16 does **not** establish reliable NL2
completion at 4096. G13P3's historical NL2 10/10 @4096 (completions ≤3870) remains separately
preserved historical evidence. G15's 8192-token qualification applies to **NL1 only**, not NL2;
any future NL2 8192 qualification requires a separate owner-authorized mission.

**Semantic-review scope (disclosed):** the 40-output matrix received deterministic rubric
evaluation on every run; human semantic review was **sample-based**, not a full deep review of all
40 outputs (selected full reads and truncation inspections are documented in the G16 report
§10.4). Not every completed matrix output received full human review. The optional G13P3 deep
semantic review remains deferred.

These supplementary results are project-internal evidence only; they have not been independently
submitted or upstream-published.

## Files

- `benchmark-results/` — runner output: `results.json` (machine-readable, result contract
  `strata-standard-benchmark` v1), `outputs.jsonl` (per-request raw usage/timings), `config.json`
  (sanitized engine options), `README.md` (runner-generated), `provenance/` (chat template, corpus
  build + manifest).
- `run-config-sanitized.json` — campaign run config (paths placeholdered).
- `bench-report.md` — `strata bench report` validation output (rc=0).
- `telemetry/` — campaign resource telemetry (GPU/host samples; numeric only).
- `PR-DESCRIPTION.md` — proposed pull-request description (for future submission; NOT submitted).
- `CHECKLIST.md` — local contribution checklist + validation results.
- `MANIFEST.sha256` — package integrity (verified at staging; recalculated 2026-12-27 after the
  owner-authorized D1 redaction and D2 disclosure documentation corrections; the original manifest
  SHA-256 `a80d032d…` and its full contents are preserved in the owner-review mission record).
  Distinct from the G16 campaign evidence manifest `evidence/g16-benchmark/MANIFEST.sha256`
  (`4c7ee64e…`, unmodified).