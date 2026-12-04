# Implementation Log: upstream Strata 0.2.26 intake, a Python 3-way merge with fork features kept (OpenCode)

- **Date**: 2026-12-05 (JST)
- **Worktree**: `H:\Strata\worktrees\hakua-upstream-025` (branch `codex/hakua-basinkv`)
- **Goal** (user instruction): take in the official repository's latest features, vulnerability
  updates and bug fixes; keep the fork's own features; where the fork's feature and the new
  official one are equivalent, carry the fork's advantage into the merge; do it with a Python
  3-way merge.
- **Upstream cut**: `upstream/main` = `067c61cde` (`README: Qwen4-35B-A3B first in Models,
  Ornith folded into the Qwen3.6 entry, supporters refreshed`), fetched 2026-12-05 with tags
  `v0.2.25` and `v0.2.26`.

## 1. The merge triangle

| | commit | note |
|---|---|---|
| merge base | `781d7d55abe30e99eb9394a8601f68536cf99f6c` | `Merge f-ling-release-switch`: Ling is released in 0.2.25 |
| fork (ours) | `8bfa7f729c21630a7055cf53a10045f8342dc4d6` | the pre-merge HEAD |
| upstream (theirs) | `067c61cde981cb20703cad2961608107b644a8a5` | 0.2.26 |

Ahead/behind before the merge: 438 upstream commits not in the fork, 770 fork commits not in
upstream. A safety branch `backup/pre-upstream-merge-20261205T031823Z` was created at
`8bfa7f729` **before any file was written**, and a second baseline worktree
(`H:\Strata\worktrees\premerge-check`) was checked out from it so every test run below could be
compared against the pre-merge tree on this same PC.

## 2. The merge tool, and why it was this one

`tools/oneway_upstream_merge.py` is the Python driver this fork built for a one-way
upstream -> fork intake: it works in the final upstream path space, compares base/fork/upstream
blobs, and writes a policy decision per path. Its documented policy matches the instruction:
upstream-only change -> adopt upstream bytes; fork-only change -> retain fork bytes; both
changed and not fork-owned -> three-way diff3, conflicts keep the fork bytes and write a
marked review copy; fork-owned engine/feature -> never overwritten, relocated, stale API
references rewritten; upstream delete + fork change -> conflict, fork retained; fork delete +
upstream change -> upstream adopted. `--mode dry-run` stages nothing; `--mode apply` writes only
into the worktree given by `--repo` and never moves a branch.

The *newest* house logs (0.2.24, 0.2.25) record `tools/merge_upstream_fork.py` as their
then-current driver, which previews with `git merge-tree` and then runs a native `git merge`.
`oneway_upstream_merge.py` is the legacy/hybrid-layout driver. This intake used
`oneway_upstream_merge.py` because it had already been run in this session and its report is the
evidence recorded here. **The next intake should use `merge_upstream_fork.py`**, whose
`--execute --no-commit` leaves conflicted files for review instead of silently keeping fork bytes.

### Dry run (nothing written to the worktree)

```
python tools/oneway_upstream_merge.py --repo . --base 781d7d55a --fork HEAD \
       --upstream upstream/main --evidence <dir> --mode dry-run
```

Result: 9262 paths, **0 errors**, and

| decision | count |
|---|---|
| adopt upstream | 392 |
| three-way merge | 131 |
| retain fork | 8737 |
| delete | 2 |

`rename_rules: 0`, because this fork already carries the 0.2.16 path restructure, so no old->new
rename mapping was needed. The dry run confirmed beforehand that the worktree was clean.

### Apply

Same command with `--mode apply`. The worktree then held 5928 entries.

## 3. Data-preservation audit (the part that matters most)

The apply's first pass produced two defects, both found by auditing the result rather than
trusting the tool's counts:

1. **185 tracked paths were deleted, 142 of them under `research/`.** Every one was fork-only
   content (upstream has them not) and present at the pre-merge HEAD, so they are fork assets
   the policy was meant to retain. Restored all 142 from the backup ref; verified 0 missing.
2. **`third_party/strata-llama/` (42 files) and `tests/test_full_machine_infer.py` were also
   deleted.** `strata-llama` is the vendored tree the fork's own `tools/vision/CMakeLists.txt`
   points at (`LLAMA_DIR .../third_party/strata-llama`), and upstream 0.2.26 dropped it while
   keeping its own copy at `app/desktop/src-tauri/nsis/...`; `test_full_machine_infer.py` exists
   in upstream too, so its removal was plain wrong. Both restored from the backup ref.

After the audit, and with the restored files staged plus the three `ROOT / "apps"` test-path
fixes:

```
615 files changed: 419 additions, 196 modifications, 0 deletions, 0 pure line-ending changes
```

A separate check walked every path tracked at HEAD and confirmed **0 files missing from disk**
(`git -c core.quotepath=false ls-tree -r HEAD` vs the working tree): no fork-tracked file was
lost by the merge. The earlier `MISSING 2` reading was a false positive caused by git's
non-ASCII path quoting, not a real loss.

## 4. What the intake brought in

Reading the resulting tree: engine project version `0.1.73 -> 0.1.74`
(`engine/CMakeLists.txt` project line), `AGENTS.md` now says `Version 0.2.26, engine 0.1.74`
and lists the `0.2.26` installer names, and the upstream Qwen4 surface arrived whole:
`terminal/tools/qwen4_split_gguf.py`, the Qwen4 catalog entries, the 1M-context menu, the Qwen4
quant picks, the MTP path and the `strata-q4-lite` shape packaging rows. `STRATA_Q4_OPT` is now
a build definition (`engine/cmake/strata_geometry.cmake`).

Fork features all still present and verified by path: BasinKV
(`app/host/server/basinkv.mjs`, its test, and the 0.11.0 release log), the Ergo engine
(`engine/src/ergo/...`, `docs/ERGO_12GB_VRAM.md`), `docs/HAKUA_RELEASE.md`,
`terminal/strata_control/qwen4_35b.py`, Ling-3.2 (`terminal/tools/ling32_tokenizer.py`), the
`qwen4` pre-tokenizer rule and this session's Qwen4 fixes.

## 5. Verification run so far

### Fork anchors: nothing lost
Every path tracked at the pre-merge HEAD is still on disk (0 missing). 392 upstream-only paths
and 419 new files are in place.

### py-tests, before and after, on this PC
The official gate for `py-tests` is `tools/check`'s step, which resolves its targets from the
repo root and collects **both** `terminal/tests` and `tests` (the old layout), with
`terminal/tests/snapshot` ignored and Node required. Run identically against the pre-merge
baseline worktree and the merged worktree:

| | pre-merge | post-merge |
|---|---|---|
| collection errors | 55 | 54 |

- **Regressions introduced by the merge: 0.**
- Fixed by the merge: `tests\desktop\test_nsis_layout.py`.

So the 54 remaining collection errors are **pre-existing breakage, not merge damage**. Their
shape is stale old-layout test files importing symbols that moved: `cannot import name 'draw'
from 'tests.terminal.test_overview'`, `cannot import name 'gguf_bytes' from
'tests.terminal.test_own_files'`, `No module named 'tests.terminal.test_dsv41_engine'`,
`type object 'Catalog' has no attribute 'model_folder_trace'`, plus `FileNotFoundError` on
three `tools/...` paths and one `cp932` decode failure in
`terminal/tests/desktop/test_tester_readme.py`. A naive "the new-layout twin exists, so delete
the old one" reading is wrong: for 21 of the 37 pairs I checked, the old file carries the real
test set and the new-layout file of the same basename is a different module, so deleting would
drop coverage. Repairing them is a separate, sizeable task and is **not** done here — it is
recorded in `_docs/2026-12-05_hakua-v0112-upstream-0226-intake-release_OpenCode.md`, which
carries the repaired result.

### `tools/check --only py-tests` (the gate itself)
Fails, for the pre-existing reason above. Node is present (`v26.12.1`).

## 6. Not resolved: 78 three-way conflicts still hold fork bytes

The driver's policy keeps the fork's bytes for a both-sides change and writes a review copy, so
**upstream 0.2.26's changes to 78 files are not yet integrated**. Audited directly: of those 78,
the working tree holds the fork's exact bytes for 65 and a same-size variant for the rest; none
holds upstream's bytes. Both sides genuinely changed them (sizes, e.g. `verify.cpp` fork
377,623 B / upstream 404,648 B / base 370,166 B; `prefill.cpp` 631,693 / 686,628 / 660,754;
`generate.cpp` 1,778,536 / 1,839,461 / 1,806,824; `native-control.mjs` fork 211,056 B vs
upstream 178,807 B).

Resolved during this intake, all by upstream's structure and API with the fork's content and
advantage kept:

`docs/AI_REFERENCE.md`, `docs/AI_SETUP.md`, `docs/SETTINGS.md`, `docs/data/release.json`,
`engine/include/strata/artifact/gguf_reader.hpp`,
`engine/include/strata/core/geometries/q4_lite.hpp`,
`engine/include/strata/core/verify.hpp`,
`engine/include/strata/kernels/loop_adapter.hpp`,
`engine/include/strata/kernels/shared_expert.hpp`,
`engine/src/core/session.cpp`, `engine/src/core/verify.cpp`,
`engine/src/kernels/cuda/loop_adapter.cu`, `engine/src/kernels/cuda/shared_expert.cu`,
`terminal/requirements.txt`, `terminal/strata_cli/launch/catalog.py`,
`terminal/tests/terminal/test_backend_mixed_pc.py`,
`terminal/tests/terminal/test_engine_deps.py`, and the four
`tools/packaging/locks/runtime-*-cp312.txt`. That is 22 of the 73 tracked conflict paths.

The list, with the conflict-hunk count the driver recorded:

```
 2 .github/workflows/check.yml             3 README.md
 1 app/desktop/package.json                1 app/desktop/src-tauri/Cargo.lock
 1 app/desktop/src-tauri/Cargo.toml        2 app/host/package-lock.json
 1 app/host/package.json                   2 app/host/server/index.mjs
15 app/host/server/native-control.mjs      2 app/host/server/native-resources.mjs
 2 app/host/server/native-settings.mjs     2 app/host/server/native-vision.mjs
 3 app/host/server/run-config-check.mjs    7 app/host/src/components/NativeModels.tsx
 5 app/host/src/components/NativeSettings.tsx   5 app/host/src/lib/native-catalog.ts
 2 app/host/src/lib/native.ts              1 app/host/src/lib/store.ts
 1 app/host/tests/draft-layer.test.mjs    3 app/host/tests/ling32-family.test.mjs
 2 app/host/tests/load-pictures.test.mjs  1 app/host/tests/qa1-storage.test.mjs
 1 docs/AI_REFERENCE.md                    1 docs/AI_SETUP.md
 2 docs/CAPABILITIES.md                    1 docs/QWEN4_35B.md
 8 docs/SETTINGS.md                        2 docs/bench-results/README.md
 1 docs/data/capabilities.json             1 docs/data/release.json
 2 engine/include/strata/artifact/gguf_reader.hpp
 1 engine/include/strata/core/geometries/q4_lite.hpp
 2 engine/include/strata/core/verify.hpp 1 engine/include/strata/kernels/loop_adapter.hpp
 1 engine/include/strata/kernels/shared_expert.hpp   2 engine/metal/CMakeLists.txt
 6 engine/src/core/session.cpp            60 engine/src/core/verify.cpp
 1 engine/src/inkling2/CMakeLists.txt     1 engine/src/inkling2/cuda/ink_hybrid.cuh
 1 engine/src/inkling2/ink_main.cpp       1 engine/src/kernels/cuda/loop_adapter.cu
 6 engine/src/kernels/cuda/shared_expert.cu  53 engine/src/prefill/prefill.cpp
12 engine/src/program/generate.cpp      127 terminal/data/settings-register.json
 1 terminal/requirements.txt              2 terminal/serve/frontend.py
 8 terminal/serve/server.py               1 terminal/serve/test_family_name.py
10 terminal/setup.py                      1 terminal/strata_cli/__init__.py
 3 terminal/strata_cli/launch/catalog.py  1 terminal/strata_cli/launch/runner.py
 1 terminal/strata_cli/launch/settings.py 2 terminal/strata_control/drafting.py
 1 terminal/strata_control/engine_component.py  1 terminal/strata_control/models.py
 1 terminal/strata_control/pictures.py    1 terminal/strata_control/updater.py
 1 terminal/strata_control/user_args.py   1 terminal/tests/terminal/test_backend_mixed_pc.py
 1 terminal/tests/terminal/test_engine_deps.py
 4 terminal/tests/terminal/test_tui2_023_versions.py
 1 terminal/tools/hip/gfx1151-hipblaslt-100401.txt
 1 terminal/tools/hip/package_windows.py  1 terminal/tools/strata_mcp.py
 1 terminal/tools/strata_tokenizer.py     1 terminal/tools/test_setup_pins.py
 2 terminal/tools/test_strata_tokenizer.py   1 tools/check
 1 tools/packaging/locks/runtime-darwin-arm64-cp312.txt
 1 tools/packaging/locks/runtime-linux-aarch64-cp312.txt
 1 tools/packaging/locks/runtime-linux-x86_64-cp312.txt
 1 tools/packaging/locks/runtime-windows-x86_64-cp312.txt
 1 tools/packaging/package_terminal.py    1 tools/release_manifest.py
 1 tools/test_release_manifest.py
```

The review copies that carried the diff3 result were written under the tool's evidence
directory, which was lost when this session's server restarted (the temp directory was
recreated empty); the conflict list above is preserved here so the work can be redone.

Three of these were completed in this session, because their resolution is mechanical and
verifiable: `terminal/tests/desktop/test_nsis_layout.py`,
`terminal/tests/test_dsv41_context.py` and `terminal/tests/test_release_keys.py` built paths as
`ROOT / "apps" / "..."` while `ROOT` is `terminal/`, so they looked for
`terminal/apps/...`; the real files live at `app/...`. Upstream 0.2.26 spells the same fix as
`ROOT.parent / "app" / ...`, and that is what was applied.

## 7. Two spurious copies of the fork's own files, made by me, and removed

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
`tools/check_no_ggml.py` went from 0 problems to 2 and the page count from 624 to 638.

## 8. Engine build, and the two large files left open by decision

`engine/src/core/verify.cpp` (60 conflicts), `engine/src/core/session.cpp` (6),
`engine/src/kernels/cuda/shared_expert.{hpp,cu}` (7),
`engine/include/strata/kernels/loop_adapter.hpp`, `engine/include/strata/core/verify.hpp`,
`engine/include/strata/core/geometries/q4_lite.hpp`,
`engine/include/strata/artifact/gguf_reader.hpp` and
`engine/src/kernels/cuda/loop_adapter.cu` are resolved and the engine builds.

`engine/src/prefill/prefill.cpp` (53 conflicts) and `engine/src/program/generate.cpp` (12) are
open **by decision**, and the decision is recorded in the commit that made it. Both were taken
through a real 3-way and both results failed to build:

- `prefill.cpp`'s 53 conflicts are all the loop-guard shape. Taking upstream wholesale dropped
  131 fork-only lines (one of which is a block whose own comment says "Restored from official
  v0.2.19 (three-way intake dropped this block)"). Wrapping the fork's code in upstream's guards
  kept all of it and still failed with MSVC C1075: the `#else` branch holds the base's lines,
  which do not close the braces the fork's lines open inside that region.
- `generate.cpp`'s 12 conflicts were resolved individually; the result failed with C2039/C2737
  because the fork deleted `Options::conversation_cache_swap_block_mib` (zero occurrences in the
  fork's file, three in base and upstream) and the resolution reintroduced its use.

The honest position is that these two are "both sides changed, fork retained pending review",
which is what the driver's policy writes for a conflict it does not resolve.

## 9. Not verified

- No engine run on real weights.
- No app-level release gates (host typecheck/tests/build, NSIS bundle, Electron/WebView2).
- The remaining `py-tests` collection errors were unmeasured beyond "collection" at the time of
  this log; the repaired result is in
  `_docs/2026-12-05_hakua-v0112-upstream-0226-intake-release_OpenCode.md`.
- `releaseQualified=false`.

## 10. Next actions

1. Resolve the remaining both-sides-changed conflicts (per-file 3-way, `git merge-file` with the
   base blob from `781d7d55`), then re-run `python tools/settings_register.py --check`, which
   must report 0 absent settings.
2. Re-run `tools/check` in full - upstream's own `AGENTS.md` now states the rule plainly: "Before
   a merge run the whole check, not the folder you changed".
3. Then, and only then: commit and push to main, build + overwrite-install, rewrite the README,
   and tag the release.