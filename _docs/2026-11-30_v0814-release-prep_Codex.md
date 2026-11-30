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

## Build and overwrite-install results (2026-11-30 22:25)

- `build-0814.ps1` finished with `BUILD_EXIT=0`. Native engine rebuilt with five jobs; component packaged for sm_86/sm_120/sm_120a; Tauri `verify-release.mjs` accepted `Hakua 0.8.14, engine 0.8.5, Control 0.6.4`; NSIS installer and offline bundle created.
- A stale `INSTALL-v0813.txt` name in the generated bundle script was corrected; the bundle was rebuilt and now contains `INSTALL-v0814.txt`. Public `SHA256SUMS.txt`: installer `73c049707be3ad0084f8f10e47ed4d4c15add8109918ab0c7207345ac8158e64`, tar.7z `ac1619c5969e0ec23dec5790255bf97925da530f3571195cf2c6aa8a8911a9ef`, Inkling component `7488267aac1a7ba8dacff60f03972071c78c900e970f64c921fc825fdc219ab4`.
- The running `strata-desktop` was closed gracefully, then `install-0814.ps1` finished with `INSTALL_EXIT=0`. Receipt `overwrite-installed.json`: version 0.8.14, installerExit 0, app SHA-256 `E5CFC151E8E036F977AF5CD59DF1BBB18D77280C44F6DC4C0C3C553E43A73349`, engine SHA-256 `BBCEC28E1E86D6BC0DA5E1B951617E8B8B392DD93F41227855536948B2A29124`; three profile files preserved byte-for-byte.
- `verify-0814.ps1` printed `INSTALLED_VERIFICATION_OK`. Installed version is 0.8.14; the new `0.8.14-windows-x86_64-cuda-cuda13` component sits beside the older 0.8.8/0.8.12/0.8.13 components.
- Publishing has not been performed. `releaseQualified=false` remains; no new inference measurement was taken for 0.8.14.


## Publication (2026-11-30 22:29)

- `publish-0814.ps1` verified every `SHA256SUMS.txt` line and printed `checksums verified`; the tree was clean.
- `git push origin HEAD:main` advanced `ab631e1af..e2010aa3f`; immutable tag `v0.8.14` created and pushed; mutable `latest` forced from `6bc148d44` to `d921363b7`; `gh release create` exited 0.
- `gh release view v0.8.14 --repo zapabob/Strata`: draft=false, prerelease=false, immutable=true, published `2026-11-30T13:29:42Z`, URL `https://github.com/zapabob/Strata/releases/tag/v0.8.14`, 11 assets (installer, tar.7z, standard 0.8.5 engine, Inkling 0.8.14 component, SHA256SUMS, BUNDLE-SHA256SUMS, INSTALL-v0814, frozen-assets, build-complete, inkling-component, native-build-source).
- Anonymous-download readback was not performed for the new assets. `releaseQualified=false` remains; no 0.8.14 inference measurement was taken.

