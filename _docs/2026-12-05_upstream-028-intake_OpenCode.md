# Implementation Log: upstream Strata 0.2.28 intake (OpenCode)

- **Date**: 2026-12-05 (JST)
- **Worktree**: `H:\Strata\worktrees\hakua-0112-build`
- **Fork before the intake**: `1433b8a3b` (`main`, the 0.11.3 tests follow-up)
- **Goal** (user instruction): "0.2.28がでた" → full 0.2.28 intake as 0.11.4, confirmed by the user.

## 1. What 0.2.28 is

`v0.2.28` = `ea6895db0` (the release tag; `upstream/main` = `f60fcb314` has the same tree).
221 commits past `v0.2.27` (`f73230dbd`), 345 files, +36,943/−3,733. The release stamp moves
product 0.2.26 → 0.2.28 and Control 0.1.74 → 0.1.75.0; the engine project version moves
`0.1.74.2` → `0.1.75.0` and 98 engine paths change (CUDA kernels, prefill, Metal, generate).

Main themes from the commit list: the Downloads panel and a background download service,
a "Use model files I have" picker, Qwen4 Mac Metal drafting, engine-version gating of
Qwen4 engine-head features, and HIP one-stream speculative rounds for q4_lite.

## 2. The merge

`tools/oneway_upstream_merge.py`, base `781d7d55a` (the fork/upstream merge base),
fork `1433b8a3b`, upstream `v0.2.28`. Dry run, then apply; both 9,433 paths, 0 errors:

| decision | count |
|---|---|
| retain fork | 8,676 |
| three-way merge | 555 |
| adopt upstream | 197 |
| delete | 2 |
| binary_conflict | 3 |

Evidence: `H:\Strata\evidence\upstream-0228-20261205-{dryrun,apply}\manifest.json`.
The apply wrote 9,288 files and removed 42 "stale" paths.

## 3. Audit of the apply, the same two defect classes as the 0.2.27 intake

**The 42 removed paths were the fork's tracked `third_party/strata-llama` tree**, relocated
to `engine/third_party/strata-llama` (untracked) by the rename rule. Upstream has no
`third_party/strata-llama` at the base, `v0.2.27` or `v0.2.28` (0 files each), so a one-way
merge has no basis to remove the fork's copy. Restored all 42 from `HEAD` with
`git checkout -- third_party/strata-llama`; the relocated copy was byte-identical (42/42)
and was removed as an apply artifact. This is the mirror image of the 0.2.27 intake, where
the stray copy appeared at `engine/third_party/strata-llama`.

**The 2 `delete` decisions are the same two fork-only non-ASCII `_docs` paths**
("upstream deleted; fork untouched"). They are tracked and were already on disk; a
tracked-vs-disk audit after the restore is 0 missing.

**Fork-owned engine files kept:** `engine/src/kernels/cuda/loop_adapter.cu` and
`engine/include/strata/kernels/loop_adapter.hpp` are "fork bytes retained pending resolution".
`fused_gr.cu` and `iq_kernels.cu` merged cleanly with the fork's loop lines intact.
`loop_adapter_stub.cpp` shows as modified in `git status` but is stat-only dirt (no content
diff), as is `terminal/data/experimental-speed-projection/LICENSE`.

**Binary conflicts (3), fork bytes kept:** `engine/tests/q4lite/data/golden_codec.bin`,
`engine/tests/qwen4/data/pic_448.png`, `terminal/tools/qwen4_intake_fixtures/qwen4_35b_ud_q4_k_xl.json.gz`.

## 4. Intake follow-ups

- `docs/data/release.json`: `engine_source_version` 0.1.74 → 0.1.75 (the merged
  `engine/CMakeLists.txt` says 0.1.75.0; `tools/release_manifest.py --check` now passes).
- The settings register was regenerated: 13 new `STRATA_*` switches from the merged engine
  sources (`STRATA_GDN_TC_TILES4`, `STRATA_GR_DOWN_RPW`, `STRATA_GU_NT512`,
  `STRATA_METAL_EMULATE_PRE26`, `STRATA_PF_FUSED_KQD`, `STRATA_PF_S120_MID_ALL`,
  `STRATA_Q4_GDN_TC_TILES`, `STRATA_Q4_MOE_1PASS`, `STRATA_Q4_PACK_FORCE`, `STRATA_Q4_PF_I8_DIRX`,
  `STRATA_Q4_PLD`, `STRATA_Q4_TRUNK_1PASS`, `STRATA_SY_L0_V2`); 0 removed; 1,434 entries
  refreshed for new line numbers/commits. `docs/SETTINGS.md` rewritten from the register.
- 172 paths are "fork bytes retained pending resolution" (35 app/host, 31 engine/src,
  24 terminal/tests, 13 terminal/tools, 9 terminal/strata_control, …). The build and the
  host typecheck are what validate them.

## 5. Checks after the intake

| check | result |
|---|---|
| `tools/release_manifest.py --check` | **ok (0.11.3, engine 0.11.3)** |
| `tools/settings_register.py --check` | **exit 0** after regeneration |
| `tools/check --only docs` | **7/7 passed** |

## 6. Not verified

- The merged engine build and the app-host checks are recorded in the 0.11.4 release log.
