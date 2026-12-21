# DevGate gate suite

This repository runs the DevGate (AIGGP-Agentic-Framework) gate suite against every pull request branch. The tooling is a pinned checkout at `.devgate/`; the project configuration lives in the committed `.guardrails/` overlay. Nothing in `.devgate/` is committed.

## Layout

```
.guardrails/
  scope.json                  scan scope: skip dirs + the repo roots the size gate walks
  openspec-gate-suite.json    this repo's suite: the 21 gates it runs, plus reasoned skips
  pattern-rules/              consumer rule overlay (empty; the framework baseline applies)
  failure-registry.jsonl      project failure registry (empty; the framework baseline applies)
  charset-baseline.json       ratchet: tracked text may only get cleaner
  encoding-baseline.json      ratchet: CRLF/BOM findings may only decrease
  corruption-baseline.json    ratchet: damaged-byte findings may only decrease
  exec-bits-allowlist.json    record of the exec-bit debt (the pinned checker is fail-closed, no allowlist input)
  version-truth.json          why version-truth is not run here
  boundary / manifest-joins / evidence allowlist / checksums contracts
scripts/run-openspec-gates.sh every gate, in manifest order, each printing its gate-report line
CHECKSUMS.sha256              the generated sums the checksums gate verifies
```

## Running it

```sh
git clone https://github.com/TheArchitectit/AIGGP-Agentic-Framework.git .devgate
git -C .devgate checkout <the pin named in .github/workflows/drift-scan.yml>
bash scripts/run-openspec-gates.sh .
```

The runner keeps going after a failure so one red gate never hides the rest; its exit status is non-zero when any gate fails. Each gate prints a uniform `gate-report: <name> <verdict> -- <N> checked (subject ..., standard ...)` line; a verdict of NOT_RUN (exit 3) is an explicit, recorded state, never a green.

The reusable workflows under `.github/workflows/` (drift-scan, text-integrity, guardrails-compliance) are the DevGate templates with the pin filled in. The fleet runs them through the `devgate` self-hosted label; a repo-scoped runner `ucs03-strata` (label `devgate-strata`) was added on the primary CI host for this repository. A direct runner-host job (`~/devgate-gates/strata/run-strata-gates.sh` on ucs03) runs the same suite for branches that cannot dispatch Actions.

## Verdicts on the current head

| gate | verdict | note |
|---|---|---|
| pattern-scan | OK | the 51 original hits were reviewed: runtime session tokens, regex `.exec()`, `STRATA_DEBUG` gating, fallback-guarded `JSON.parse`; line-scoped allowances carry the reason |
| semantic-scan | OK | 108 upstream lint findings annotated per site with the reason |
| exec-bits | OK | every tracked shebang file is 100755 in the index |
| regression | OK | the gate runs with `--no-file-sizes`: owner decision, this project does not gate on splitting its large engine, serve and docs files. Every other regression check still runs; a manual run without the flag still reports the size counts |
| boundary, manifest-join, checksums, not-run-monitor | OK | contracts in `.guardrails/` |
| artifact-hygiene, baseline-ownership, allowlist-health, negative-controls, rules-check, evidence-claim, spec-id-inventory | OK | |
| charset, encoding, corruption | OK | baselines grandfathered the pre-existing upstream debt; they may only decrease |
| failure-registry | NOT_RUN | the project registry is empty; recorded |
| secret-scan | NOT_RUN | gitleaks is not installed on the runner; recorded |
| version-truth | skipped | this repo's identity is `engine/CMakeLists.txt` plus `v*` tags; no root VERSION/CHANGELOG by convention |
| eight OpenSpec gates | skipped | the project has no openspec tree (owner decision) |

Skips are in `.guardrails/openspec-gate-suite.json` with the exact reason; they are excluded from naming a green, not counted as a pass.

## What is not here

- No `.devgate` commit: the checkout is ignored and pinned by the workflows.
- No size-split enforcement: the owner decision records that this project does not gate on file-size splitting; the size warnings remain visible in the regression output.
- OpenSpec: this project is not an OpenSpec project and does not claim the OpenSpec gate set.
