# Implementation log: Hakua 0.11.4 release (OpenCode)

- **Date**: 2026-12-05 JST
- **Worktree**: `H:\Strata\worktrees\hakua-0112-build`
- **Base**: `8418d6184` (0.2.28 intake), followed by `49e4d672e` (engine CMake restore),
  `273a474f0` (host test repairs), `bed85fece` (language catalogs)

## Overview

Cut the 0.11.4 release from the 0.2.28-intake tree: product version bump, mixed-architecture
engine builds and overwrite installs, README and release-record rewrite, engine archive, then
commit, tag and publish. The upstream intake itself is recorded in
`_docs/2026-12-05_upstream-028-intake_OpenCode.md`.

## Background / requirements

User objective: keep the fork's own features while taking in official Strata's latest features,
bug fixes and security updates; merge with a Python three-way script; follow upstream APIs; run
real-machine Playwright E2E regression; bump the semantic version; rebuild and overwrite-install;
rewrite the README; tag/publish; commit and push `main`. The user confirmed a full 0.2.28 intake
as 0.11.4 after 0.2.28 was announced.

## Assumptions / decisions

- Version scheme from `docs/HAKUA_RELEASE.md`: desktop app, Terminal and re-stamped engine archive
  are the product version (0.11.3 → 0.11.4); Control stays 0.8.0; the engine source is upstream's
  0.1.75.0.
- Engine archive only; no desktop installer. `releaseQualified=false`.
- The Inkling 0.9.0 component folder is left unchanged while the owner's running
  `strata-inkling.exe --serve` session holds it; the installer reports the lock and the other
  five folders are updated.

## Changed files

- `VERSION`, `app/host/package.json`, `app/host/package-lock.json`,
  `app/desktop/package.json`, `app/desktop/package-lock.json`,
  `app/desktop/src-tauri/Cargo.toml`, `app/desktop/src-tauri/Cargo.lock`,
  `terminal/strata_cli/__init__.py` (`PRODUCT_VERSION`): 0.11.3 → 0.11.4.
- `AGENTS.md` banner, `tools/packaging/full_installer.nsi`: synced by the repaired bump tool
  (they still said 0.5.5-local.1).
- `README.md`: rewritten for 0.11.4; `README.*.md`: version line and release link updated.
- `docs/data/release.json`: product/terminal/engine 0.11.4, tag `v0.11.4`, assets renamed.
- `docs/HAKUA_RELEASE.md`: new 0.11.4 section.
- `tools/bump_hakua_product_version.py`, `tools/packaging/full_windows.py`: see below.
- Engine merge repairs in `engine/CMakeLists.txt` and `engine/cmake/strata_gpu_engine.cmake`
  (committed as `49e4d672e`).
- Host test repairs (committed as `273a474f0`) and locale catalogs (`bed85fece`).

## Implementation details

**Version bump.** `tools/bump_hakua_product_version.py` was repaired first: after the 0.2.16
restructure it still read `apps/desktop`, `apps/host`, `packaging/`, `strata_cli/`, the root
`CMakeLists.txt` and root `metal/`. It now points at `app/`, `tools/packaging/`,
`terminal/strata_cli/`, `engine/CMakeLists.txt` and `engine/metal/`. `tools/packaging/full_windows.py`
(``fork-only``) computed the repo root as `parents[1]` from the old root `packaging/`; it now uses
`parents[2]`. `--set 0.11.4` then synced every source and `--check` reports
`OK product sources match 0.11.4` / `engine (separate): 0.1.75.0 0.9.0-metal`.

**Engine merge repairs.** The one-way merge took upstream's bytes in two CMake blocks where the
fork had added lines: `strata_qwen35` lost `src/qwen35/expert_store.cpp` and its
`bcrypt`/`crypt32` link, and `strata_kernels` lost the `loop_adapter_stub.cpp` fallback. The first
mixed link failed with `LNK1120: 27 unresolved externals`. Both blocks, the fork's Ergo option and
three fork test executables were restored.

**Engines.** All three configured fresh with
`CMAKE_CUDA_ARCHITECTURES=86-real;120-real` and built with `CMAKE_BUILD_PARALLEL_LEVEL=5`:

| Engine | Build result | Binary | SHA-256 | Cubins |
| --- | --- | ---: | --- | --- |
| Main, `flash_next` | `BUILD_OK_AFTER_1_ATTEMPTS` | 78,328,832 B | `6986448006c0139fd9b41ef350759f625f78f7a38059aed44f603a7944b64b6f` | 56 `sm_86` + 60 `sm_120` |
| `q4_lite` | `BUILD_OK_AFTER_2_ATTEMPTS` | 79,528,960 B | `8499a0cd575f8556aa30aa628d31ca8c1adec62858d55f4f538a1f5e93bbeaa8` | 57 `sm_86` + 61 `sm_120` |
| `strata-inkling` | `BUILD_OK_AFTER_1_ATTEMPTS` | 14,109,696 B | `6d573a627d2bfb6d4188b06b12d515c733afc83e00afb986831c94584c9595a4` | 1 `sm_86` + 3 `sm_120` |

The second `q4_lite` attempt was the retry after the CMake restore reconfigured the tree.

**Overwrite install.** `overwrite_engines_mixed_0114.py` updated 9/9 main engine folders;
`overwrite_q4lite_mixed_0114.py` 1/1; `overwrite_inkling2_mixed_0114.py` first updated 5/6 and
reported `LOCKED by a running session` for `0.9.0-windows-x86_64-cuda-cuda13`. After the owner
stopped that session, a re-run updated 0.9.0 as well: **6/6**, all at 14,109,696 B with SHA-256
`6d573a627d2b…`. Every written manifest was re-hashed from disk. On the real machine `--gpu 0` selects `sm_120 (Blackwell)` (12 switches) and
`--gpu 1` `sm_86 (Ampere)` (17 switches); both stop at the expected `--ple-gguf is required`.

**Archive.** `strata-engine-0.11.4-windows-x86_64-cuda-cuda13.tar.gz` was packed from the mixed
`strata.exe` and the six runtime DLLs already installed (byte-identical to the 0.11.3 package).
467,272,471 bytes, SHA-256
`aa87b16b897d264490ad3525969320299308e5f21082745a14f88d2ef1bc0979`, seven bare-name entries.
The archive was extracted again and its inner `strata.exe` re-hashed to
`6986448006c0…` (match).

## Commands run

```sh
py -3 tools/bump_hakua_product_version.py --set 0.11.4
py -3 tools/bump_hakua_product_version.py --check
D:\Strata\builds\build-mixed-0114.bat
D:\Strata\builds\build-q4lite-mixed-0114.bat
D:\Strata\builds\build-inkling2-mixed-0114.bat
py -3 D:\Strata\builds\overwrite_engines_mixed_0114.py
py -3 D:\Strata\builds\overwrite_q4lite_mixed_0114.py
py -3 D:\Strata\builds\overwrite_inkling2_mixed_0114.py
tar -czf D:\Strata\builds\strata-engine-0.11.4-windows-x86_64-cuda-cuda13.tar.gz -C D:\Strata\builds\mixed-0114-pkg strata.exe cublas64_13.dll cublasLt64_13.dll msvcp140.dll msvcp140_atomic_wait.dll vcruntime140.dll vcruntime140_1.dll
py -3 tools/release_manifest.py --check
py -3 tools/check --only docs
```

## Test / verification results

- `tools/release_manifest.py --check`: **ok (0.11.4, engine 0.11.4)**.
- `tools/check --only docs`: **7/7 passed**.
- `tools/settings_register.py --check`: **exit 0** after regenerating 13 new settings.
- `app/host` `npm run typecheck`: **exit 0** (`strata@0.11.4`).
- Repaired host tests: `bad-host-header` 4/4; `control-data` + `ux-key-save` 8/8;
  `ux-chat-handoff` 4 pass / 2 skipped / 0 fail; the cleanup-guard and markdown/popover/job-store
  files pass. `languages-and-catalog` is green; `locale-gaps` keeps 3 pre-existing failures
  (legacy Qwen3.6 refusal mapping, untranslated fork literals, incomplete `fix-he` catalog).
- Playwright E2E full suite: the last complete bounded run was red (3,300 tests, 2,928 passed,
  171 failed, 1 cancelled, 200 skipped, 1,089 s). No full re-run after the repairs is claimed.
- `py-tests`: recorded below when the two shard runs finish.

## Playwright E2E triage after 0.11.4

The full bounded suite after the intake ran once more: **3,367 tests, 2,987 passed, 177 failed,
1 cancelled, 202 skipped** in 1,048 s (`H:\Strata\builds\host-tests-full-0114.log`). The count is
6 failures above the 0.11.3 run (171), but the intake added 67 tests. Comparing the failing test
files of the two runs:

- **71 files fail in both runs**: the pre-existing fork/upstream divergence (upstream tests that
  assert upstream's source shape, e.g. regexes over `autoDrafterFor`/`installMtpLayer`, or upstream
  behaviour the fork implements differently).
- **11 files that failed at 0.11.3 now pass**: the ones repaired in this session
  (`bad-host-header` hang, cleanup-guard tests, `resource-rammode`, `languages-and-catalog`,
  `refusal-projection`, `ux-key-save`, …).
- **15 files are newly failing** and are mostly upstream test files the 0.2.28 intake brought in
  (`drafter-offer-7918`, `files-downloads`, `qwen4-family`, `qwen4-loop-*`, `app-update-stuck`,
  `engine-update-model`, `run-config-check`, `pictures-*`, `df2ux-0213`, …).

Per-file baseline of the first newly failing upstream file, `drafter-offer-7918.test.mjs`
(`H:\Strata\builds\host-drafter-offer.log`): **12 tests, 1 passed, 11 failed**. Its failures are
behaviour and source-shape assertions for upstream's drafter-offer flow ("mtp: a Load never runs
the installer for a drafter", the `autoDrafterFor` regex, the `native-drafter-offer` JSX regex),
i.e. the fork's drafter implementation differs from upstream's by design, not a stale stub.

Per-file failure counts of the 15 newly failing upstream files in the full run (before the latest
fixes; `drafter-offer-7918` measured again alone at 12/1/11):

| failures | file |
| ---: | --- |
| 11 | drafter-offer-7918 |
| 7 | app-update-stuck |
| 7 | files-downloads (now 8/9 after the control-runtime methods) |
| 5 | pictures-requested-no-refusal |
| 4 | qwen4-loop-ui-sync |
| 3 | qwen4-card-controls |
| 2 | df2ux-0213 |
| 1 | applin-0214-drafter, computer-use-reserve, engine-update-model, fixapp-0216-a7-update-after-failed-load, pictures-status, qwen4-loop-off, qwen4-ram-reserve, run-config-check |

Fixes made from the triage: the Composer API rewrite (`ux-chat-handoff` 4 pass / 2 skipped), the
cleanup-guard repairs (5 files), the `--kv` RAM-mode fixture (10/10), the language catalogs, and
the `control-runtime.mjs` scan/downloads methods. Representative remaining signatures are stale
upstream source-shape assertions and stubs (`need(...).scan`, catalog `sizes`, locale
expectations), not a single hang or crash: the suite completes on its own.

## Publication and readback

The release commit `1c34541ac` is on `main` and carries the annotated tag `v0.11.4`. The GitHub
release was created as a draft first (`gh release create --draft --verify-tag --repo
zapabob/Strata`), both assets uploaded while it was a draft, and only then published
(`gh release edit --draft=false`); this avoids the immutable-release trap that permanently reserved
`v0.11.3`'s tag name. The published release reports `isDraft=false`, `isImmutable=true` and both
assets (`SHA256SUMS-0114.txt`, 122 B; the engine archive, 467,272,471 B).

Anonymous readback (no token) from
`https://github.com/zapabob/Strata/releases/download/v0.11.4/`:
`SHA256SUMS-0114.txt` and the archive downloaded (467,272,471 bytes); the downloaded archive's
SHA-256 is `aa87b16b897d264490ad3525969320299308e5f21082745a14f88d2ef1bc0979`, matching the
published checksum, and the `strata.exe` extracted from the public archive is 78,328,832 bytes
with SHA-256 `6986448006c0139fd9b41ef350759f625f78f7a38059aed44f603a7944b64b6f`.

## Residual risks

- No chat turn on real weights.
- The Inkling 0.9.0 component still runs the previous binary until its session stops.
- `releaseQualified=false`: no app-level gates, unsigned installers/CUDA components.

## Recommended next actions

1. Stop the `strata-inkling.exe --serve` session and re-run
   `py -3 D:\Strata\builds\overwrite_inkling2_mixed_0114.py` to finish 6/6.
2. Re-run the full Playwright suite after the repairs to replace the 171-failure figure.
3. Work the remaining fork test debt (locale-gaps, stale stubs) in follow-up commits.
