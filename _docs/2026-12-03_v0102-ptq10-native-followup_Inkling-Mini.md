# Implementation Log: Hakua v0.10.2 release follow-up — PTQ1_0 native routing (Inkling Mini)

- **Date**: 2026-12-03 (JST ~16:50)
- **Agent**: Inkling Mini (continuation of `_docs/2026-12-03_hakua-v0101-swarm-q38-hermes-offrail-inkstorage_Antigravity.md` handover + OpenCode evidence log)
- **Worktree**: `H:\Strata\worktrees\hakua-memory-main-release` (branch `main`, base HEAD before this run `bbaa916b8`)
- **Boundary**: No new tag/release was cut. This is an unreleased follow-up commit on `main` only; v0.10.2 release artifacts and publication state remain untouched.

## 1. Intake / verification

- Read the Antigravity handover (`_docs/2026-12-03_hakua-v0101-swarm-q38-hermes-offrail-inkstorage_Antigravity.md`): it describes SemVer `0.10.1 -> 0.10.2` bump, rebuilds, install and tag release as the pending goal, at ~50% release-docs + 80% Q38 work.
- Found that the OpenCode continuation already completed: docs repair, engine rebuild, test gates, installer build (`Strata-0.10.2-windows-x64-setup.exe`), bundle, install and publication, recorded in `_docs/2026-12-03_v0102-build-test-install-publish_OpenCode.md`.
- Confirmed via live remote state (not just the log): `git ls-remote origin refs/heads/main refs/tags/v0.10.2` → main = `bbaa916b8…`, tag v0.10.2 = `2a3149c53ef318f35c07d8940de6adc9f3662f7a`; `gh release view v0.10.2 --repo zapabob/Strata` → non-draft, immutable, published 2026-12-03T06:06:55Z, 10 assets listed (installer + offline 7z + engine archive(s) + jsons/checksums/INSTALL txt).
- Found two post-release uncommitted edits in the worktree (both written ~15:24 JST, after the publication commit `bbaa916b8` at 15:07):
  - `app/host/server/index.mjs` — removed `'PTQ1_0'` from `prismFormats` so natively-supported PTQ1_0 models no longer route through PrismML.
  - `terminal/strata_control/qwen38_dense.py` — added `'PTQ1_0'` to `CODECS` for dense metadata preview/validation.

## 2. Checks performed this run

- `py -3 -m py_compile terminal/strata_control/qwen38_dense.py` → OK (exit 0).
- Node syntax check on `app/host/server/index.mjs` → no error output.
- No full app test suite, installer rebuild or install verification was rerun this run; those gate results remain as recorded in the OpenCode evidence log only.

## 3. Action taken (per user choice)

- Committed and pushed the two pending edits to `origin/main` without creating a new release:
  - commit `f9f432aa7 [Other] Route PTQ1_0 dense models natively (drop Prism routing, allow PTQ1_0 in dense CODECS)`
- After push, re-verified remote: `origin/main = f9f432aa7f0653f509a37c17aa5ba4f121fed17d`; tag v0.10.2 unchanged (`2a3149c53ef318f35c07d8940de6adc9f3662f7a`).

## 4. Not changed / residual risks

- No new `v0.10.2` re-release was performed; the tag and GitHub release were left exactly as published.
- The mutable `latest` alias still points at v0.9.0 (unchanged, per previous logs) — no force-push of the alias without explicit instruction.
- `releaseQualified=false` remains: no end-to-end generation/GPU qualification is claimed by these changes.
- Full app test suite was not run this run; syntax checks and `py_compile` only.
- The current checkout (`C:\Users\downl\Documents\ChatGPT\Strata`, branch `feat/ergo-12gb-vram`) is a separate junction and was not used for any release change.
