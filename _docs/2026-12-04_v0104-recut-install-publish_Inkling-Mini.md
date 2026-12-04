# Implementation Log: Hakua v0.10.4 re-cut — verified overwrite-install path, re-stamped engine archive, tag release (Inkling Mini)

- **Date**: 2026-12-04 (JST morning; build completed 2026-12-03 ~22:17)
- **Agent**: Inkling Mini (continuation of `_docs/2026-12-03_v0103-build-install-publish_Inkling-Mini.md`; user goal: 上書きインストール経路を実証するための 0.10.4 再カット)
- **Worktree**: `H:\Strata\worktrees\hakua-memory-main-release` (branch `main`, base HEAD `3f666fc4a` — the 0.10.3 publication-receipt commit)
- **Boundary**: the v0.10.3 tag and GitHub release are not touched; this run cuts a **new** v0.10.4 tag + GitHub release whose only product delta is the proven overwrite install.

## 1. Intake

- v0.10.3 was published on 2026-12-03 (10/10 assets), but its local overwrite install failed at 20:44: the after-reboot wrapper saw no running app, yet `install-0103.ps1`'s own check found `strata-desktop` running (logon-race with the app relaunch); registry stayed 0.10.2.
- User direction: re-cut the release as **0.10.4** so the overwrite-install claim is provable, and run the install **once at the next restart**.
- The docs bump (VERSION, AGENTS.md, README + 8 language files, app manifests + locks, `docs/HAKUA_INSTALL.md`) was staged uncommitted on 2026-12-03 ~21:03; machine restarts on 2026-12-04 morning interrupted three install attempts (06:14, 06:18, 06:29) and a foreground run (07:47), all before the installer ran.

## 2. Build and gates (evidence: `H:/Strata/evidence/v0104/`, 2026-12-03 21:02–22:17)

- Engine source unchanged since 0.10.2: incremental build `BUILD_EXIT=0` (`ninja: no work to do`, `build-engine-0104.log`); the packaged `strata.exe` SHA-256 stays `a5ba8133b8bf10f545aca13162ba84be322f5c3f25704868428e1bbcde18a913`. Re-packaged with a fresh component manifest into `strata-engine-0.10.4-windows-x86_64-cuda-cuda13.tar.gz` (489,076,943 bytes, SHA-256 `7b361a90c378e63adc363f0853461c51d8a4dc302d5cafe5984817a2eebb38ad`, 16 files, sm_86/sm_120/sm_120a); `package_engine.py --verify` passed (`engine-verify.log`); receipt `engine-0104.json`.
- App: TypeScript typecheck clean as `strata@0.10.4` (`typecheck-host.log`); focused host unit suite **32/32 pass, fail 0** (`host-focused-tests.log`); Tauri NSIS installer `Strata-0.10.4-windows-x64-setup.exe` (115,776,501 bytes, SHA-256 `5941d75b21af0e3f240f99e8a5043c1740d96b1c04d45423a0b063db13f3b84c`) in `build-complete.json`; release-integrity gate passed: 「Release payload verified: Hakua 0.10.4, engine 0.9.0, Control 0.7.2」 (`verify-release.log`); Control 0.7.2 staged (`control-stage.log`).
- Offline bundle `Strata-0.10.4-windows-x64.tar.7z` (1,103,636,642 bytes, SHA-256 `1b26efd3983457d420192512a5d98f870e8d1e4cd5bacc74beb5c95564759bd6`) plus `SHA256SUMS.txt`, `BUNDLE-SHA256SUMS.txt`, `frozen-assets.json`, `INSTALL-v0104.txt`, `RELEASE_NOTES_v0104.md`; `7z t` passed on the installer and the bundle (`nsis-test.log`, `archive-test.log`).

## 3. Overwrite install — one-shot at next restart (user-directed scheduling)

- Scheduled via `HKCU\Software\Microsoft\Windows\CurrentVersion\RunOnce` value `Strata0104OverwriteInstall` → `powershell.exe -NoProfile -ExecutionPolicy Bypass -File H:\Strata\evidence\v0104\install-0104-runonce.ps1` (registered and read back 2026-12-04 ~07:55; the value is consumed at the next logon).
- RunOnce wrapper behavior: skips with a receipt if 0.10.4 is already installed; resolves real PowerShell 7 (Store package path, alias fallback); calls `install-0104-run.ps1` — captures prestate, quits the app via official `strata-desktop.exe --quit`, force-stops leftovers, holds a **75-second quiet window** killing relaunches (fix for the 0.10.3 logon race), runs `install-0104.ps1` with up to 3 retries (hash-guarded silent install + staged 0.10.4 engine component with manifest/entrypoint hash checks + profile preservation + hidden `--self-test`), verifies registry `DisplayVersion` = 0.10.4 and the staged engine, relaunches the app, restores a captured serve process; receipts `overwrite-installed.json`, `installed-selftest.json`, `install-0104-runonce.json`.
- The RunOnce entry fired at the user's restart on 2026-12-04: wrapper ran 09:17:27 → 09:24:08 (real PowerShell 7 resolved from the Store package path). Prestate `install-0104-prestate.json` (registry 0.10.2 → 0.10.4), `install-0104.log`, receipts `overwrite-installed.json` / `installed-selftest.json` / `install-0104-runonce.json`: `outcome=INSTALLED`, `installerExit=0`, registry `DisplayVersion` **0.10.4** confirmed (`HKCU\...\Uninstall` shows `Strata 0.10.4`), profile files preserved, staged engine component `0.10.4-windows-x86_64-cuda-cuda13` verified (native `strata.exe` SHA-256 `a5ba8133b8bf10f545aca13162ba84be322f5c3f25704868428e1bbcde18a913` unchanged).
- Hidden `--self-test` inside the wrapper reported a transient failure at 09:24 (host did not become healthy: `exit code: 1`, health/UI/`/api/health`/control-reachability steps failed — startup race right after install). An independent re-run recorded in `installed-selftest-recheck-codex.json` (2026-12-04 09:37:20) shows **`ok: true`, 12/12 steps pass**, including `host-healthy` (2xx on `/api/health`), `ui-served`, `api-reachable-on-same-origin` and `host-sees-control-and-forbids-acquiring` (`HTTP/1.1 200 OK; acquisition.forbidden=true; control=true`). The overwrite-install claim is therefore verified on this machine.

## 4. Tag + release publication

- `publish-0104.ps1` re-hashes every release asset against `SHA256SUMS.txt`, guards the worktree against stray staged files, commits the staged release docs as `[Release][Docs] Release Hakua 0.10.4 (verified overwrite-install re-cut, engine archive re-stamped 0.10.4, docs rewrite)`, pushes `origin/main`, creates the annotated tag `v0.10.4` and pushes it, then `gh release create v0.10.4 --verify-tag --repo zapabob/Strata` with the 10 assets and `RELEASE_NOTES_v0104.md`, saving the view receipt to `release-view.json`. Runs only after the install receipts exist (the staged docs claim a completed overwrite install).
- Publication receipt: appended below after the run completes.

## 5. Not changed / residual

- The mutable `latest` alias is untouched (stays v0.9.0 per prior logs).
- Engine source unchanged since 0.10.2; installer and CUDA components remain unsigned (`releaseQualified=false`); `Offrail-27B-12G.gguf` generation / full-window inference / GPU concurrency were not qualified again.
- The 0.10.3 GitHub release and its assets are unchanged; 0.10.4 differs only in version strings plus the locally proven install.

## 6. Receipts (appended after the restart install + publication)

- Overwrite install (2026-12-04 09:24, RunOnce): receipts `install-0104-prestate.json`, `install-0104.log`, `overwrite-installed.json`, `installed-selftest.json`, `install-0104-runonce.json` — `outcome=INSTALLED`, registry `DisplayVersion=0.10.4` (re-confirmed via `HKCU\Software\Microsoft\Windows\CurrentVersion\Uninstall` at 09:4x JST); hidden self-test transient failure superseded by `installed-selftest-recheck-codex.json` (09:37:20) = `ok: true`, 12/12 steps.
- Publication (2026-12-04 09:46 JST = 00:46:38Z): `publish-0104.ps1` verified all `SHA256SUMS.txt` digests, committed the staged release docs as `3f0ad509a76d07b77aa554f9020a42c24d8ad978` `[Release][Docs] Release Hakua 0.10.4 (verified overwrite-install re-cut, engine archive re-stamped 0.10.4, docs rewrite)` (19 files; includes this log), pushed `origin/main`, created annotated tag `v0.10.4` = `0b31f42990990338f975f2b82e7b386b06baba32` and pushed it, then `gh release create v0.10.4 --verify-tag --repo zapabob/Strata` with the 10 assets and `RELEASE_NOTES_v0104.md`.
- GitHub release verified via `gh release view v0.10.4`: **tag `v0.10.4`, name "Hakua 0.10.4", draft=false, immutable=true, published 2026-12-04T00:46:38Z, 10/10 assets `uploaded`** — URL `https://github.com/zapabob/Strata/releases/tag/v0.10.4` (receipt `H:/Strata/evidence/v0104/release-view.json`).
