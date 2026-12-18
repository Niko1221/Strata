# Implementation Log: upstream Strata v0.2.34 three-way merge into Hakua (SubQ)

- **Date**: 2026-12-18
- **Worktree**: `.worktrees/hakua-0127-release`, branch `merge/upstream-0234` (from `main-merge` at `fbe75d951`)
- **Upstream cut**: tag `v0.2.34` = `dcfc26ac607f8c44bc1d4879bd8611eaa8d5c231` (312 upstream commits after the merge base)
- **Merge base**: `16d6fc8dbcb26c95d048ff3df13a059909858bdb` (the last upstream cut the fork had merged)
- **Goal**: 3-way merge upstream v0.2.34 into the Hakua fork, keeping every fork feature, and adapting fork code to upstream's renamed or moved APIs.

## 1. What was merged

A plain `git merge --no-ff v0.2.34` with `merge.conflictStyle=zdiff3` (the base block inside each
conflict, which made every resolution reviewable). 429 files changed in the merge,
64,648 insertions and 27,879 deletions.

| status | count |
|---|---|
| conflicted paths (content) | 54 |
| modified | 281 |
| added | 91 |
| deleted (upstream's own removals) | 16 |

The 16 deletions are upstream files the fork never modified (`.github/ci/intel0178/*`,
`terminal/serve/test_qwen4_picture_queue.py`, `test_qwen4_serve_e2e.py`,
`terminal/tools/q4s_mock_engine.py`, `terminal/tools/qwen4_argv_probe.py`,
`tools/packaging/build_sycl_port_linux.sh`, `build_sycl_port_windows.py`). No fork-owned path
was deleted.

## 2. Resolution rules (as instructed)

- Every fork-only feature kept (native kernels, spin8, hyper photon, certified-KV planner,
  ergo engine, Hakua UI / Control, settings, locales).
- Fork code adapted to renamed or moved upstream APIs instead of resurrecting old upstream code.
- Where both sides changed the same logic, upstream's implementation was taken and the fork's
  delta re-applied on top.
- No fork feature was deleted silently.

## 3. Files resolved, by rule

### Fork identity kept (versions are the fork's own)
- `app/desktop/package.json`, `app/desktop/src-tauri/Cargo.toml`, `Cargo.lock`,
  `app/host/package.json`, `app/host/package-lock.json` (0.12.7; the Cargo.lock `time-macros`
  dependency bump merged cleanly).
- `app/host/tests/qa1-storage.test.mjs` (asserts against `VERSION`, the fork's improvement).
- `README.md`, `tools/packaging/README.md`, `app/host/src/components/SettingsUpdates.tsx`
  (fork rewrites; upstream's change was an installer-name or comment line).
- `terminal/strata_cli/__init__.py` (`PRODUCT_VERSION = "0.12.7"`).
- `engine/src/inkling2/CMakeLists.txt`, `engine/src/inkling2/ink_main.cpp`,
  `engine/src/hy4flash/run/hy4_main.hip.cpp` (fork component versions 0.9.0, not upstream's 0.1.83).

### Upstream implementation taken
- `terminal/strata_cli/launch/catalog.py`: upstream's `Computer.line()` (it restores the
  `width` argument the fork's own `app.py` caller passes - the fork's copy raised TypeError on
  that path).
- `terminal/tests/snapshot/world.py`: upstream pins `runner.WINDOWS = False` for golden parity;
  the fork's `launch_runner.sys` patch was kept on top.
- `terminal/serve/test_qwen4_vision_features.py`: upstream's trimmed `HasVision` class (both
  sides agree q4s no longer counts for `has_vision`).
- `engine/src/core/expert_source.cpp`: upstream's `fs_waits` event sync block. The fork's side
  had lost the `!P.device_hits_only` wrapper a fork commit (`a14c910fe`) had added, so upstream's
  block restores the fork's own earlier code as well.
- `engine/sycl/src/core/layer.cpp`: upstream's real shared-KV implementation replaces the
  fork's "not available" abort; the fork's `native_bytes` parameter and early return stay.
- `terminal/serve/server.py`: 17 hunks; upstream's structure with the fork's pieces re-applied
  (see below).

### Fork feature re-applied
- `terminal/strata_control/cfg_paths.py`: the fork's `_DSV41` (`engine-dsv41`) path repair
  re-applied inside upstream's new `resolve_path`/`_current` structure.
- `terminal/strata_cli/launch/runner.py`: the fork's `deepseek_set_in` / `deepseek_files`, the
  `dsv41_engine_missing` guard (re-applied to upstream's safer config read), and the
  `qwen38_dense` branch, beside upstream's `move_saved_tier` and `split_across_card_families`.
  `drafter_part` exists once (the fork's copy) and now carries upstream's
  `drafter_fetch_allowed` guard.
- `terminal/strata_cli/launch/cmd.py`: the fork's `DEEPSEEK_RX7000_NOTE` beside upstream's
  `split_across_card_families`.
- `terminal/serve/server.py`: fork's q4s sampling-key block (upstream retired the standalone
  Qwen4 engine from serve), the dense sampling keys, the rid / cache-scope key and the Japanese
  output-language suffix; upstream's `kqp_skv_default` kept with the fork's `!native_config`
  gate; fork's `startup_squeeze` and Hakua admission environment beside upstream's
  `setup_lanecell_dropped`, `monitor_backend` and `hip_graph_env`.
- `terminal/strata_control/shape_engine.py`: upstream's pinned / previous package handling plus
  the fork's `dsv41_paths.in_use`.
- `terminal/strata_control/vram_fit.py`: upstream's `mtp_note` return plus the fork's deepseek41
  skip.
- `terminal/tools/strata_mcp.py`: the fork's `ready_pack_dir` beside upstream's `models_base`
  search; `download_gb` is 0 for any local folder (fork rule) and upstream's variable otherwise.

### Adaptations to a renamed / moved upstream API
- `terminal/serve/server.py`: `qwen4_kind.is_strata_q4_exe` (removed upstream) ->
  `qwen4_family.program_of(exe) == qwen4_family.STRATA_PROGRAM`.
- `terminal/serve/server.py`: the stale duplicate `start_failure_hint` and
  `learned_profile_args` copies removed; both are imported from the official
  `serve.server_parts.engines` (upstream's versions are supersets).
- `terminal/serve/server.py`: upstream's Strix Halo / Metal coalesce block placed after
  `COALESCE_PREFILL` / `COALESCE_WAIT_MS` are defined (the fork's file defines them later than
  upstream's did); the Halo block was already present once.

### Generated file
- `terminal/data/settings-register.json`: started from upstream's register plus the fork's
  53 fork-only entries, then regenerated with `tools/settings_register.py --no-git`
  (2,381 settings). `--check` exits 0. No fork-only name was dropped; 14 upstream-only names
  are no longer read by the merged source and are correctly left out.

### Release data
- `docs/data/release.json`: the fork's top level kept (tag `v0.12.7`), its `upstream` block
  synced to v0.2.34, the house rule of `tools/merge_upstream_0221.py`.

## 4. Commands run

```
git switch -c merge/upstream-0234            # from main-merge fbe75d951
git branch backup/pre-upstream-0234-20261218
git -c merge.conflictStyle=zdiff3 merge --no-ff v0.2.34
# per file: hunkresolve.py / line3way.py / json3way.py (temp helpers) or a one-off script
python tools/settings_register.py --no-git
python tools/settings_register.py --check
```

## 5. Tests and checks

| check | result |
|---|---|
| conflict-marker scan (`git grep` on the index and the worktree) | no merge markers; only the pre-existing `<<<<<<< SEARCH` / `>>>>>>> REPLACE` prompt templates in `headless_prompts/` |
| `git status` unmerged paths | 0 |
| app/host `tsc --noEmit` | **exit 0** |
| host tests: languages-and-catalog, native-settings, native-settings-file, run-config-check, qwen4-on-main | **44 passed, 0 failed** |
| host tests: native-control, custom-models, drafting, ui-r3, qwen4-family | **all passed** (native-control after the `customModelArgs` fix) |
| `terminal/serve/test_qwen4_vision_features.py` | **5 passed** |
| `terminal/serve/test_server.py` | **421 passed, 6 failed, 3 skipped** - the 6 failures are exactly the pre-merge baseline's (RestartWindow::test_failed_restart_keeps_the_known_context, OpenAIChunksTerminal::test_a_cancelled_run_that_stops_early_is_not_an_error, AmdTelemetry x2, SilentEngine x2); the baseline was 415 passed / 6 failed |
| cfg_paths tests (3 files) | **29 passed, 1 failed** - the same failure as the baseline (StaleConfigPaths::test_a_deepseek_config_is_left_exactly_as_it_was) |
| `tools/settings_register.py --check` | **exit 0** |

## 6. Residual risks

- The engine was not compiled (cmake configure only was optional; not run). `generate.cpp`,
  `expert_source.cpp`, `layer.cpp` and the version macros are unbuilt.
- `tools/check` was not run in full; only the steps above.
- 6 pre-existing failures in `terminal/serve/test_server.py` and 1 in
  `terminal/tests/terminal/test_cfg_paths.py` remain, unchanged from the baseline.
- Upstream's new POSIX-only test `test_death_note_reports_abort_on_posix_sigabrt_without_memory_evidence`
  was left out: on a Windows host `signal.SIGABRT` is 22 while the test asserts on `-6`, so it can
  only pass on POSIX. The fork's check runs on Windows.
- Upstream retired the standalone Qwen4 engine in 0.2.34 and deleted its serve tests and tools
  (`test_qwen4_picture_queue.py`, `test_qwen4_serve_e2e.py`, `q4s_mock_engine.py`,
  `qwen4_argv_probe.py`); the fork still carries the q4s runtime code in `server.py`, now
  without upstream's tests for it.
- 14 upstream-only settings names are unread by the merged source (their engine code did not
  survive the fork-preferred resolutions); the register lists none of them.
- The merge was done in a worktree another agent is concurrently using for its own
  (NemoChonk) work; those uncommitted changes were left untouched and are not part of this merge.
- `releaseQualified=false`: no app build, NSIS bundle, Electron/WebView2 run or real-model chat.

## 7. Next actions

1. Run `python tools/check` in full on a quiet machine.
2. Configure and build the engine (the CPU preset first, then the CUDA/HIP/SYCL/Metal backends
   the changed engine files touch).
3. Repair the pre-existing failures separately, not in this merge.
4. Only then: push `merge/upstream-0234` for review and tag a Hakua release.
