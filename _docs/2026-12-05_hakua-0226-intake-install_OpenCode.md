# Implementation Log: upstream 0.2.26 intake — engine build, overwrite install (OpenCode)

- **Date**: 2026-12-05 (JST)
- **Worktree**: `H:\Strata\worktrees\hakua-upstream-025` (branch `codex/hakua-basinkv`, HEAD before this work `006f6df20`, the intake itself)
- **Product**: fork product version unchanged (`0.11.1`); Control stays `0.8.0`; the engine binary is replaced in place
- **Goal** (user instruction): "独自機能を公式APIに追従させて残してコンフリクトを解消してビルド上書きインストールREADMEリライトしてタグリリース"

## 1. Engine build

`D:\Strata\builds\build-merge-0226-retry.bat`, from
`cmake -S H:\Strata\worktrees\hakua-upstream-025\engine -B D:\Strata\builds\merge-0226-cuda
-G Ninja -DSTRATA_ENABLE_CUDA=ON -DSTRATA_BUILD_TESTS=OFF -DSTRATA_NATIVE_EXPERTS=ON
-DSTRATA_PORTABLE=OFF -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=86-real`
(CUDA 13.5, MSVC 14.44.35207), serial, with a retry loop.

- `BUILD_OK_AFTER_1_ATTEMPTS` — `D:\Strata\builds\merge-0226-pf4.log`, `exit=0`
- `D:\Strata\builds\merge-0226-cuda\strata.exe` — **49,343,488 bytes**
- SHA-256 `eb6bb78b507ffbf08f4330e5b12dba4c975edd41b9ff7a8f0c1dc0831ed8a80e`
- `--version` → `strata 0.1.74` (upstream 0.2.26's engine version, replacing `0.1.73`)
- `--geometry` → `flash_next`; `--families` → `qwen4exp qwen35moe`

For contrast, the 0.11.1 install's binary was 49,575,424 bytes at
`6ea3bdd7895ec44aabe13453383f3992c0a0646c9d9c6768fcf3c4d9459f3dbb`, so this is a real
replacement and not a re-copy.

Two toolchain notes, both consistent with what the repo's own records say about this PC: several
builds aborted with `cicc.exe` crash dumps and no diagnostic while the same file compiled clean
in isolation, and the parallel run died the same way. The serial retry loop
(`build-merge-0226-retry.bat`, six attempts) is what completed.

## 2. Engine-only overwrite install (user decision, as for 0.11.1: not the app)

**9 installed engine component folders** had `strata.exe` replaced and their manifest rewritten:

```
%LOCALAPPDATA%\Strata\components\engine\{0.10.0, 0.10.1, 0.10.2, 0.10.4, 0.11.1, 0.6.9,
  0.8.5, 0.9.0, strata-engine-0.6.9}-windows-x86_64-cuda-cuda13
```

- every one now holds the 49,343,488-byte build at
  `eb6bb78b507ffbf08f4330e5b12dba4c975edd41b9ff7a8f0c1dc0831ed8a80e`, byte-identical to the build
  output; verified per folder by re-hashing the installed file and comparing it against the
  manifest's own `strata.exe` entry and the build output — 9 of 9 match
- each `engine-component.json`'s entries were re-hashed from what is now on disk; `build_id` is
  `hakua-0226-intake-20261205-sm86` and `notes` names the intake
- a rollback copy `strata.exe.pre-0226-intake.bak` (the previous 49,575,424-byte binary) is left
  in each folder
- the installed binary answers: `--version` → `strata 0.1.74`, `--geometry` → `flash_next`,
  `--families` → `qwen4exp qwen35moe`

The 0.11.0 desktop app, Control `0.8.0` and user profiles were **not** touched.

**Only `strata.exe` was replaced.** The staged release package
(`D:\Strata\builds\intake-0226-pkg`) carries the engine plus the six CUDA/MSVC runtime libraries
for the GitHub release asset, but the libraries themselves are byte-identical to what the 0.11.1
install already placed in each folder — same CUDA 13.5.37 toolchain, same MSVC 14.44.35207 — so
copying them again would have churned 550 MB of DLLs per folder for no change. Their manifest
entries were re-hashed from disk and are unchanged, which keeps the manifests truthful without
the churn.

The installer is `D:\Strata\builds\overwrite_engines_0226.py`. It is Python rather than the
0.11.1 flow's PowerShell because `ConvertFrom-Json` cannot round-trip the manifest's non-ASCII
`notes` field under this PC's cp932 console, and because the manifests carry a UTF-8 BOM
(`utf-8-sig` is needed to read them).

## 3. Residual risk

- `0.11.1-windows-x86_64-cuda-cuda13` is the newly staged package folder, and it holds the same
  intake build as the eight pre-existing ones. Its `engine-component.json` still says
  `version: 0.11.1`; the product version has not been bumped, deliberately, so the app and the
  feed descriptions keep agreeing until the release step decides the number.
- Nothing has run on real weights.
- No app-level gates (host typecheck/tests/build, NSIS bundle, Electron/WebView2).
- `releaseQualified=false`.

## 4. Not done in this log

- the 51 unresolved both-sides-changed conflicts (see
  `_docs/2026-12-05_upstream-026-3way-merge_OpenCode.md` §9);
- the README rewrite and the tag release, which follow.