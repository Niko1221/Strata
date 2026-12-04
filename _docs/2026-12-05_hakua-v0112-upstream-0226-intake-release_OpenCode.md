# Implementation Log: Hakua v0.11.2 — upstream 0.2.26 intake, engine rebuilt and installed in place, docs step green (OpenCode)

- **Date**: 2026-12-05 (JST)
- **Worktree**: `H:\Strata\worktrees\hakua-upstream-025` (branch `codex/hakua-basinkv`, HEAD before this work `006f6df20` — the intake itself)
- **Product**: `0.11.1` → `0.11.2` (desktop, Terminal and the re-stamped engine archive);
  Control stays `0.8.0`; the engine source is upstream 0.2.26's `0.1.74`
- **Goal** (user instruction): take in upstream's latest features and fixes, keep the fork's own
  features and follow the official API, resolve the conflicts, build, overwrite-install, rewrite
  the README and cut a tag release. And separately: "セマンティクスバージョンを統一して".

## 1. The intake

`tools/oneway_upstream_merge.py`, base `781d7d55a` (the previous merge base), theirs
`upstream/main` = `067c61cde`. 438 upstream commits, 8,891 paths the fork had changed against
that base; the driver reported 0 errors over 9,262 paths (392 adopt upstream, 131 three-way
merge, 8,737 retain fork, 2 delete).

A safety branch `backup/pre-upstream-merge-20261205T031823Z` was created at the pre-merge HEAD
and a second baseline worktree checked out from it, so every test run below is a before/after
comparison on this same PC rather than a claim.

Full intake log: `_docs/2026-12-05_upstream-026-3way-merge_OpenCode.md`.

## 2. Two errors of mine, found by measuring and undone

Both came from restoring the merge's first-pass deletions by path instead of by content:

- **`engine/third_party/strata-llama/` (42 files)** — a copy I created. The fork's vendored llama
  tree is at the **root** `third_party/strata-llama/`, where `tools/vision/CMakeLists.txt` points
  `LLAMA_DIR`. The deletion list the apply produced used the relocated path. Removed; the root
  copy was never touched.
- **142 files under `tools/research/{inkling-bonsai2,hy4-bonsai2,nkat-urt-cik}`** — also copies.
  The fork's research corpus is at the **root** `research/` (142 entries, intact) and, from the
  0.2.16 relocation, at `tools/research/` (118 entries). The 142 I restored exist at neither that
  root nor upstream. Removed.

Found by comparing the full tree listings of the backup, `upstream/main` and HEAD, after
`tools/check_no_ggml.py` went from 0 problems to 2 and the page count from 624 to 638. After the
removal: `check_no_ggml` 0 problems, links 628 pages all resolving.

## 3. Version unification

The scheme the release record documents is "the desktop and Terminal product version is X,
Control is Y, the bundled CUDA engine remains Z (a separate re-stamped archive is supplied)".
Before this work three of those disagreed:

| source | before | now |
| --- | --- | --- |
| `terminal/strata_cli/__init__.py` PRODUCT_VERSION | `0.11.0` | `0.11.2` |
| `docs/data/release.json` terminal_version | `0.11.0` | `0.11.2` |
| `docs/data/release.json` engine_version (the re-stamped archive) | `0.11.1` | `0.11.2` |

`VERSION`, `app/host/package.json`, `app/desktop/package.json` and `app/desktop/src-tauri/Cargo.toml`
were already `0.11.2`. Left deliberately separate: Control `0.8.0` and the engine source version
`0.1.74` — the binary was built from upstream 0.2.26's engine and answers `strata 0.1.74`, which
is not the fork's product number — plus the `upstream` reference block, whose `_about` already
declares it independent.

## 4. Engine build and overwrite install

`D:\Strata\builds\build-merge-0226-retry.bat`, serial `sm_86`, CUDA 13.5, MSVC 14.44.35207.
`BUILD_OK_AFTER_1_ATTEMPTS`, `exit=0`.

- `strata.exe` **49,343,488 bytes**, SHA-256
  `eb6bb78b507ffbf08f4330e5b12dba4c975edd41b9ff7a8f0c1dc0831ed8a80e`
- `--version` → `strata 0.1.74`; `--geometry` → `flash_next`; `--families` → `qwen4exp qwen35moe`

**9 installed engine component folders** replaced and each manifest re-hashed from disk
(`0.6.9` … `0.11.1` and `strata-engine-0.6.9`), each with `build_id`
`hakua-0226-intake-20261205-sm86` and a `.bak` of the previous binary beside it. Verified per
folder: the installed file, the manifest's `strata.exe` entry and the build output are the same
hash — 9 of 9.

Only the engine binary was replaced. The CUDA/MSVC runtime libraries are byte-identical to what
0.11.1 placed (same toolchain), so they were not re-copied; their manifest entries were re-hashed
and are unchanged. The app, Control and profiles were not touched.

The installer is `D:\Strata\builds\overwrite_engines_0226.py`. It is Python rather than the 0.11.1
flow's PowerShell because `ConvertFrom-Json` cannot round-trip the manifest's non-ASCII `notes`
field under this PC's cp932 console, and the manifests carry a UTF-8 BOM.

## 5. README rewrite

`README.md` rewritten for 0.11.2. It now leads with what the intake brings, states the build and
install evidence, keeps the Hakua features, and puts the parts that are not done where a reader
will see them first: 51 of 73 conflicts still hold the fork's bytes (with `prefill.cpp` and
`generate.cpp` open by decision and why), no chat turn on real weights, `py-tools` red
identically before and after, no app-level gates, `releaseQualified=false`.

## 6. `tools/check`, step by step

| step | before the intake | after |
| --- | --- | --- |
| `py-tests` | 55 collection errors, 7,749 tests | **0 errors, 10,038 tests** |
| `py-tools` | 138 collection errors | 138 collection errors (unchanged; this fork's own tool modules) |
| `docs` | — | **7/7 passed** |
| `py-serve`, host trio, `cmake-cpu`, `snapshot` | not run here | not run here |

The `docs` step's four failures after the intake, all fixed: link depth in the restored research
reports; the missing `intel_win` column against the adopted upstream assets; 19 register entries
adopted for settings whose reader is in this tree, decided by the register's own `engine_names()`
rather than a substring grep, with the fork's own 35 entries all kept; and the release manifest,
which stayed ok throughout.

## 7. Not verified

- **No chat turn on real weights.** Nothing has been run against a model since the intake.
- The remaining 51 unresolved conflicts; the engine's `prefill.cpp` (53 hunks) and `generate.cpp`
  (12) hold the fork's bytes because a real 3-way was attempted on each twice and both results
  failed to build (`C1075` unmatched brace; `C2039` on a deleted `Options` field).
- No app-level release gates (host typecheck/tests/build, NSIS bundle, Electron/WebView2).
- `py-tools` was already red before this work and still is.
- `releaseQualified=false`. The installer and CUDA components remain unsigned.

## 7. Publication

The tag `v0.11.2` (annotated) is on commit `0f4f9f7fb` and pushed to the fork. The branch
`codex/hakua-basinkv` was then pushed onto the remote `main` as a plain fast-forward
(`a153148c8..0f4f9f7fb`, 35 commits, 0 rewound), so `main` now holds this release.

`main` was **not** switched to in the primary checkout. `git worktree list` shows `main` is
checked out in `H:\Strata\worktrees\hakua-memory-main-release`, which holds uncommitted work — a
modified `engine/src/kernels/cuda/bf16_gemv.cu`, an untracked
`_docs/2026-12-04_shinka_bf16_gemv_optimization_Antigravity.md` and two `research/` trees, 67
untracked files in all. Checking `main` out there would have to overwrite none of them (the
paths do not collide), but it would have rewritten that worktree's tracked files under it, so
the fast-forward push was used instead and that worktree was left exactly as it was. The primary
checkout's own four untracked directories (1,210 files: a `_docs/local-archive` tree, a Python
runtime, `node_modules`, Prism DLLs, notices) were measured against both the branch and `main`
before anything ran: **1,206 of them are on neither ref**, and the single file that is on both
(`_docs/2026-12-03_hakua-v0101-swarm-q38-hermes-offrail-inkstorage_Antigravity.md`) is
byte-identical to the blob git writes (git sha1 `710c0b45`), so nothing could be lost.

The GitHub release `v0.11.2` ("Hakua 0.11.2 — upstream Strata 0.2.26 intake, engine rebuilt and
installed in place") carries two assets, and both were downloaded back anonymously and re-hashed:

| asset | bytes | SHA-256 |
| --- | --- | --- |
| `strata-engine-0.11.2-windows-x86_64-cuda-cuda13.tar.gz` | 448,405,690 | `55f3817f4bb60d8fc9afccc3bb64236ed9b20009523df9c338595e65bb8a849e` |
| `SHA256SUMS.txt` | 122 | matches the line above |

The tarball's own `strata.exe` is 49,343,488 bytes with SHA-256
`eb6bb78b507ffbf08f4330e5b12dba4c975edd41b9ff7a8f0c1dc0831ed8a80e` — the same binary that is
installed in the nine engine component folders. No desktop installer was published: 0.11.2
changes the engine and the Terminal, the app-level release gates were not run, and publishing an
unsigned installer that had not passed them would misstate what was tested.