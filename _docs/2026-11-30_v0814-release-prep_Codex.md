# 0.8.14 release preparation (2026-11-30)

## Overview

Preparing the 0.8.14 Windows release with the full current working tree: the Abiray Unbound v3.1 GGUF catalog addition, the foreground Inkling `--gpu-roles` multi-card work, their tests, and the version/README/installation-documentation updates. Publishing and installation are NOT yet done.

## Background / requirements

User request: build, overwrite-install, rewrite README, release. Scope decisions confirmed with the user: version 0.8.14; include all uncommitted changes; rebuild the app and the Inkling CUDA engine; free H space by deleting old build trees; resume after a PC restart; rewrite both EN/JA READMEs plus installation and release information.

## Assumptions / decisions

- The 0.8.13 engine source is unchanged in 0.8.14; the native rebuild is still performed with five jobs from the same CUDA 13.5 build cache to keep the component provenance fresh. The version in the Inkling component manifest becomes 0.8.14.
- Resource floors are unchanged: C >= 5.5 GB, H >= 20 GB, free RAM >= 10 GB, five compiler jobs.
- Old release trees are deleted, but small receipts (`.json`, `.txt`, `.log`, `.md`, <2 MB) were copied to `H:/Strata/evidence/archived-release-receipts-20261130/` first (651 files).
- The 0.8.13 installer is reused as the source of the frozen node/notices/harness resources for the app build; the deleted 0.8.11 tree cannot be used.
- Historical 0.8.13 measurements are retained but explicitly labelled as not repeated for 0.8.14; no new inference quality or speed is claimed.

## Changed files (preparation)

- Version 0.8.13 -> 0.8.14: `VERSION`, `app/desktop/package.json`, `app/desktop/package-lock.json`, `app/desktop/src-tauri/Cargo.toml`, `app/desktop/src-tauri/Cargo.lock`, `app/host/package.json`, `app/host/package-lock.json`.
- `README.md`, `README.ja.md`: 0.8.14 links, new GGUF list, foreground card roles, historical-measurement caveat.
- `docs/HAKUA_INSTALL.md`: 0.8.14 header and links, catalog and card-role section.
- `docs/data/release.json`: current tag/product/version and asset names to 0.8.14.
- `docs/HAKUA_RELEASE.md`: 0.8.14 section describing the change and its unmeasured status.
- Plus all pre-existing catalog/multi-GPU work and logs already in the working tree.

## Commands run

- `Get-PSDrive C,H`, `Get-CimInstance Win32_OperatingSystem`, `Get-Process`, `gh auth status`, `nvidia-smi`.
- Read-only exploration of 0.8.13 build/bundle/install/publish scripts and `docs/`.
- Receipt preservation and deletion of `H:/Strata/releases/{v088-chips,v0810-harness-chips,v0811-inkling-on-demand,v0812-model-preparation}`.
- Version and documentation edits via verified byte replacements.

## Test / verification results

- H free: 19.03 GB -> 36.45 GB after deletion (gate needs >= 20 GB).
- `gh auth status`: zapabob with repo/workflow scopes.
- Foreground/multi-GPU tests: 20 passed, 1 failed (`test_the_spark_engine_is_built_without_mmq`, an older upstream assertion that conflicts with this fork's deliberate ARM64 MMQ policy; it also failed before the path fix because the old ROOT pointed at a non-existent setup.py). Not weakened.
- No build, install, GPU measurement or release has run yet. Free RAM was 2.52 GB at preparation time, below the 10 GB gate; the user chose a PC restart before the build.

## Residual risks

- The release commit will include unrelated-in-topic but user-approved working-tree changes.
- No new hardware measurement qualifies the 0.8.14 build; installer/components remain unsigned.
- Publishing is irreversible and must wait for checksum, installed-app and preserved-profile verification.

## Next recommended actions

1. Commit the release-prepared tree, adapt the 0.8.13 build scripts to 0.8.14, and after the restart re-check admission gates.
2. Build native + app, package, bundle, checksum, overwrite-install, verify installed app and profiles, then publish tag/assets.
