# Implementation Log: Hakua v0.10.3 release — rebuild, scheduled overwrite install, docs rewrite, tag release (Inkling Mini)

- **Date**: 2026-12-03 (JST ~20:20)
- **Agent**: Inkling Mini (continuation of `_docs/2026-12-03_v0102-ptq10-native-followup_Inkling-Mini.md`; user goal: 改めてビルド・上書きインストール・READMEリライト・タグリリース)
- **Worktree**: `H:\Strata\worktrees\hakua-memory-main-release` (branch `main`, base HEAD `34326f038` — the PTQ1_0 native-routing follow-up commit)
- **Boundary**: the v0.10.2 tag and GitHub release were not touched; this run cuts a **new** v0.10.3 tag + GitHub release. The local overwrite install is deliberately **deferred to the next reboot/logon** per user instruction (automated, see §3); until it runs, the installed app on this machine stays 0.10.2.

## 1. Intake

- Resumed an interrupted same-day attempt found in `H:/Strata/evidence/v0103/` (18:03–18:09 JST): the engine 0.10.3 package was already built and verified, the app build had stalled (57-byte log). 「改めて」 = finish that attempt from the current state.
- The v0.10.3 release-docs bump (`VERSION`, `README.md` + 8 language files with a 「What's New in 0.10.3」 section, `AGENTS.md`, `app/desktop` and `app/host` package manifests + locks, `src-tauri/Cargo.toml` + lock, `docs/HAKUA_INSTALL.md`) was already staged uncommitted in the worktree (`bump-0103-docs.py` + `repair-0103-rows.py`); verified every language file carries the 0.10.3 section and `VERSION`/package manifests read `0.10.3` before committing.

## 2. Build and gates (evidence: `H:/Strata/evidence/v0103/`)

- Engine source is unchanged since 0.10.2: incremental build reported `ninja: no work to do` (`build-engine-0103.log`); the packaged `strata.exe` SHA-256 stays `a5ba8133b8bf10f545aca13162ba84be322f5c3f25704868428e1bbcde18a913` — the same binary already verified in the 0.10.2 install. It was re-packaged with a fresh component manifest into `strata-engine-0.10.3-windows-x86_64-cuda-cuda13.tar.gz` (489,076,999 bytes, SHA-256 `3a68a2ae19d9f10c07c61bf5634c95d75e231c3d9dfc5409f5eb47510bdb529c`, 16 files, sm_86/sm_120/sm_120a); `package_engine.py --verify` passed (`engine-verify.log`); receipt `engine-0103.json`.
- App: TypeScript typecheck **0 errors** as `strata@0.10.3` (`typecheck-host.log`); focused host unit suite **32/32 pass** (`host-focused-tests.log`); Tauri NSIS installer `Strata-0.10.3-windows-x64-setup.exe` (115,779,520 bytes, SHA-256 `e34f2035c68f02b2d828572431296d3078e633d3199de39e4525633c0cbd0653`) recorded in `build-complete.json`; the release-integrity gate passed: 「Release payload verified: Hakua 0.10.3, engine 0.9.0, Control 0.7.2」 (`verify-release.log`).
- Offline bundle `Strata-0.10.3-windows-x64.tar.7z` (1,103,639,714 bytes, SHA-256 `c97a0f9df113fb9d1ed2964c966b6bd70d87ef8c2c79812e5d0a9b9dee17159b`) plus `SHA256SUMS.txt`, `BUNDLE-SHA256SUMS.txt`, `frozen-assets.json` (frozen 0.9.0 engine source binding), `INSTALL-v0103.txt`, `RELEASE_NOTES_v0103.md`; `7z t` passed on the installer and the bundle (`nsis-test.log`, `archive-test.log`).

## 3. Overwrite install — user-directed scheduling (no kill now)

- `strata-desktop` 0.10.2 (PID 33380) was running when the install step started. The user directed: keep the app running and make the overwrite install happen **automatically after the next restart**.
- Scheduled via `HKCU\Software\Microsoft\Windows\CurrentVersion\RunOnce` value `Strata0103OverwriteInstall` → `powershell.exe -File H:\Strata\evidence\v0103\install-0103-after-reboot.ps1` (registered and read back at 20:19 JST; the value is consumed at the next logon).
- Wrapper behavior: waits ≤5 min for the evidence files; closes the running app with the official `strata-desktop --quit`… (exact binary `strata-desktop.exe --quit`), 45 s grace then force-stop; runs `install-0103.ps1` — the same verified procedure as v0.10.2: silent `installer /S /D=C:\Users\downl\AppData\Local\Programs\Strata`, staged engine component `0.10.3-windows-x86_64-cuda-cuda13` with manifest/entrypoint hash checks, app-settings/shell-prefs profile preservation, hidden `--self-test`, receipt `overwrite-installed.json`; then verifies registry `DisplayVersion` = 0.10.3 and the staged engine, relaunches the app, and writes `install-0103-after-reboot.json` + `install-0103-after-reboot.log`.
- `-CheckOnly` dry run passed (required files present, current installed version 0.10.2 detected, running app detected; no system change). If it ever fires when 0.10.3 is already installed it logs and skips.

## 4. Tag + release publication

- `publish-0103.ps1` re-hashes every release asset against `SHA256SUMS.txt`, guards the worktree against stray staged files, commits the staged release docs as `[Release][Docs] Release Hakua 0.10.3 (PTQ1_0 native dense routing, engine archive re-stamped 0.10.3, docs rewrite)`, pushes `origin/main`, creates the annotated tag `v0.10.3` and pushes it, then `gh release create v0.10.3 --verify-tag --repo zapabob/Strata` with the 10 assets above and `RELEASE_NOTES_v0103.md`, saving the view receipt to `release-view.json`.
- Publication receipt: appended below after the run completes.

## 5. Not changed / residual

- The mutable `latest` alias is untouched (stays v0.9.0 per prior logs).
- Engine source unchanged since 0.10.2; installer and CUDA components remain unsigned (`releaseQualified=false`); `Offrail-27B-12G.gguf` generation / full-window inference / GPU concurrency were not qualified again.
- The overwrite-install evidence (`install-0103-after-reboot.json`) only exists after the user's next reboot/logon; that is the machine-level completion condition for the install deliverable.

## 6. Publication receipt (appended ~20:26 JST, immediately after the run)

- Release commit `df1831620` (`[Release][Docs] Release Hakua 0.10.3 (PTQ1_0 native dense routing, engine archive re-stamped 0.10.3, docs rewrite)`, 19 files) pushed to `origin/main`; remote confirmed `refs/heads/main = df18316205fb4cd4e27ee78001bbcb7f4f73ad4e`.
- Annotated tag `v0.10.3` pushed (tag object `22b99a588fe9145020466a727d747ddac956cda1`, target commit `df1831620` — both verified via `git ls-remote` / `rev-parse v0.10.3^{}`).
- GitHub release published and verified live: https://github.com/zapabob/Strata/releases/tag/v0.10.3 — title 「Hakua 0.10.3」, `isDraft=false`, `isImmutable=true`, **10/10 assets `uploaded`**; server-side digests match the local receipts (installer `e34f2035…`, offline bundle `c97a0f9d…`, engine 0.10.3 archive `3a68a2ae…`); full receipt in `H:/Strata/evidence/v0103/release-view.json`.
- Overwrite install remains scheduled per §3 (RunOnce `Strata0103OverwriteInstall`, registered 20:19 JST); `latest` alias untouched.
