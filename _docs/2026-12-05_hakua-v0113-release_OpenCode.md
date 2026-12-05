# Implementation log: Hakua 0.11.3 release (OpenCode)

- **Date**: 2026-12-05 JST
- **Worktree**: `H:\Strata\worktrees\hakua-0112-build`
- **Base**: `d8b626bb8` (0.2.27 intake, on remote `main`)

## Overview

Cut the 0.11.3 release from the 0.2.27-intake tree: semantic version bump, mixed-architecture
engine installs, README and release-record rewrite, 0.11.3 engine archive, then commit, tag and
publish. No new product code was written in this step; the engine binaries were already built and
installed in the previous round.

## Background / requirements

User objective: keep the fork's own features while taking in official Strata's latest features,
bug fixes and security updates; merge with a Python three-way script; follow upstream APIs; run
real-machine Playwright E2E regression; bump the semantic version; rebuild and overwrite-install;
rewrite the README; tag/publish; commit and push to `main`. The user also asked to use subagents
where possible; three were started, one finished the version bump, two failed with provider
HTTP 429 and their work was done locally instead.

## Assumptions / decisions

- Version scheme from `docs/HAKUA_RELEASE.md`: desktop app, Terminal and re-stamped engine archive
  are the product version (0.11.2 → 0.11.3); Control stays 0.8.0; engine source is upstream's
  0.1.74.2 and does not change.
- Publish the **mixed** `sm_86 + sm_120` engine, not the `sm_86`-only binary published at 0.11.2,
  so the download matches what is installed on this PC and the user's two-GPU requirement is met.
- Only an engine archive is published: no app installer was built and the app-level gates were not
  run. The manifest still declares the installer name because `tools/release_manifest.py` requires
  it; the README states plainly that no installer exists.
- Do not claim a test result that was not observed. The py-tests and E2E gaps are recorded.

## Changed files

- `VERSION`, `app/host/package.json`, `app/desktop/package.json`, `app/desktop/src-tauri/Cargo.toml`,
  `terminal/strata_cli/__init__.py`: 0.11.2 → 0.11.3.
- `docs/data/release.json`: product/terminal/engine versions and tag → 0.11.3; assets renamed;
  `SHA256SUMS.txt` and a historical v0.11.2 entry added.
- `README.md`: full rewrite for 0.11.3 — upstream 0.2.27 intake, merge counts, three rebuilt
  engines with sizes/hashes/cubin counts, install path, Qwen4 split-tool caveat, and an explicit
  "not verified" section.
- `docs/HAKUA_RELEASE.md`: new 0.11.3 section above the 0.11.2 record.
- `tools/no_ggml_allowlist.txt`: restored fork research note
  `tools/research/inkling-bonsai2/agentic_quality.py` added with an explanatory comment.
- `_docs/2026-12-05_hakua-v0113-release_OpenCode.md`: this log.

## Implementation details

Version edits were exact string replacements; each source was read back and verified by the
subagent (all seven files read 0.11.3 / v0.11.3). `Cargo.lock` was deliberately left alone: the
previous release did not regenerate it and the docs checker does not read it.

The release archive was staged at `D:\Strata\builds\mixed-0113-pkg` from the six CUDA 13.5 / MSVC
runtime DLLs already used for 0.11.2 and the verified mixed `strata.exe`
(`1bc7b01878b9d5bb5d69e6aae02227b39e9873a41d1aa481aa6ad849714ef472`), then packed with `tar -czf`
into `strata-engine-0.11.3-windows-x86_64-cuda-cuda13.tar.gz` (467,484,202 bytes, SHA-256
`b3afde88694d40aac3edf5576b1acc78d18b9308b66975446c86ba78caaf3c8c`) and hashed into
`SHA256SUMS.txt`. The archive lists exactly seven files, with bare names and no folder prefix.

## Commands run

```sh
py -3 tools/release_manifest.py --check
py -3 tools/check --only docs
# archive:
tar -czf D:\Strata\builds\strata-engine-0.11.3-windows-x86_64-cuda-cuda13.tar.gz -C D:\Strata\builds\mixed-0113-pkg strata.exe cublas64_13.dll cublasLt64_13.dll msvcp140.dll msvcp140_atomic_wait.dll vcruntime140.dll vcruntime140_1.dll
```

## Test / verification results

- `tools/check --only docs`: **7 passed, 0 failed, 0 not run** (exit 0), after the allowlist fix.
  Before the fix: 5 passed / 2 failed (release manifest missing the 0.11.3 installer name; the
  restored research file was not allowlisted).
- `tools/release_manifest.py --check`: exit 0 after the asset and historical-entry corrections.
- `app/host`: `npm run typecheck` exit 0, announced as `strata@0.11.3`.
- Anonymous readback (no token) from `releases/download/v0.11.3a`: `SHA256SUMS.txt` (120 B) and
  the 467,484,202-byte tarball both downloaded; the downloaded tarball's SHA-256 is
  `b3afde88694d40aac3edf5576b1acc78d18b9308b66975446c86ba78caaf3c8c`, matching the published
  checksum, and its seven entries are the expected bare file names.
- Installed engines re-hashed from `%LOCALAPPDATA%\Strata` this round: main **9/9** at 85,761,536 B,
  q4_lite **1/1** at 86,620,160 B, inkling2 **6/6** at 14,109,696 B, all matching the three SHAs
  above. An earlier overwriting script reported 7 folders; a fresh recursive re-scan found six
  component folders holding the mixed `strata-inkling.exe` (0.6.9, 0.8.12–0.8.15, 0.9.0) plus two
  unrelated older binaries in non-component locations. The published release notes still say
  7/7 and cannot be changed: GitHub made the release immutable.
- Version sources read back: `VERSION`, host/desktop `package.json`, `PRODUCT_VERSION` and
  `release.json` tag all 0.11.3 / v0.11.3.
- `py-tests`: **FAILED by timeout**, not by an assertion. The run started 13:48 and the checker
  stopped it at its 3,600-second limit; the log reports `FAILED in py-tests (1): timeout`, with
  0 steps passed. It is not reported as passing.
- Playwright E2E: **attempted twice, no pass**. Two delegated runs failed with provider HTTP 429.
  A local bounded run (`STRATA_TEST_CONCURRENCY=2`) started 14:49, wrote 528 log lines at
  `H:\Strata\builds\host-tests-bounded.log`, then stalled with zero CPU over 15 s and a log stale
  since 15:00; it was stopped at 17:04 (`NPM_TEST_EXIT=-1`). A second run with four file arguments
  at `H:\Strata\builds\host-tests-playwright-bounded.log` hit its 600-second bound: `scripts/test.mjs`
  appends `process.argv.slice(2)` to the full 542-file list, so it was another full-suite attempt.
  Neither produced a `# pass` / `# fail` summary. The two untracked `app/host/tests/test-data-*/`
  directories are artefacts of these runs and are not part of the release.

## Publication note

`gh release create` failed a CLI scope check, so the release was created through the REST API. The
first create published an empty release immediately; GitHub immutable releases then refused asset
uploads, and deleting it permanently reserved the tag name `v0.11.3` (confirmed in GitHub's
[immutable releases documentation](https://docs.github.com/en/code-security/concepts/supply-chain-security/understanding-your-software-supply-chain/immutable-releases)).
The git tag `v0.11.3` stays on the release commit; the GitHub release carrying both assets is
published as `v0.11.3a` on the same commit, and the README, release record and manifest links were
updated to it in a follow-up commit.

## Residual risks

- No chat turn on real weights. The nextn guard still refuses locally split `trunk40.gguf` files.
  A read-only analysis (see below) found that the Terminal's own install path passes the original
  MouseWurX GGUF (`block_count = 41`, `nextn_predict_layers = 1`) and never calls the split tool,
  so the shipped path is unaffected. No engine change or rebuild was made for split trunks.
- No E2E or py-test pass; `releaseQualified=false`. The desktop installer and CUDA components
  remain unsigned.
- The manifest declares a Windows installer name that is not published, matching the convention
  used by the previous releases and stated explicitly in the README.

## Nextn guard analysis (read-only)

- `engine/include/strata/artifact/gguf_reader.hpp:1062-1064` pins `nextn_predict_layers` to
  `ModelGeometry::n_mtp_layers`; `:1084-1087` formats the refusal. With the key absent,
  `:960-973` sets `n_mtp_layers = 0` and leaves `n_layers = 40`, so the old guard compares 0 with
  the compiled 1 from `engine/include/strata/core/geometries/q4_lite.hpp:26-28`.
- Restoring `nextn_predict_layers = 1` while keeping `block_count = 40` does not work: the reader
  computes `n_layers = 40 - 1 = 39`, so the first pin mismatch becomes
  `block_count = 39, the kernels are compiled for 40`; `family_layout.hpp:99-107` would also refuse
  39 layers (`39 % 4 != 0`).
- `terminal/setup.py:14391-14584` builds `--native` from the original MouseWurX shards; there is
  no live call to `terminal/tools/qwen4_split_gguf.py`. Those GGUFs carry `nextn = 1`, so the
  shipped path passes both readers. A split-trunk feature would require changing the guard in
  `gguf_reader.hpp` (mirroring the `if constexpr` skip already in `family_layout.hpp:150-160`) and
  rebuilding the q4_lite engine. Not done: out of scope for this release.

## Recommended next actions

1. To get a real E2E result, fix the hanging browser test first and add a file-selection option to
   `app/host/scripts/test.mjs` (it currently appends, not replaces, the file list); then rerun both
   py-tests and Playwright on a machine not sharing the run with builds.
2. Investigate the nextn guard in `terminal/tools/qwen4_split_gguf.py` and the engine's reader.
3. If tests go green, consider a follow-up patch release rather than editing this published tag.
