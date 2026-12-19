# The NemoChonk placement flags in `strata launch` and the app

- Date: 2026-12-19
- Agent: SubQ (SubQ Savant 1.4 Free, OpenCode)
- Worktree: `.worktrees/hakua-0127-release` (branch `main-merge`)
- Status: implemented and tested; not committed.

## Summary

The NemoChonk runner's expert-placement options (`--vram-experts N`, `--reserve-mib M`, `--ram-budget M`,
`--nvme-dir DIR`, `--print-placement`; `engine/src/nemochonk/nemochonk_main.cpp`) are now flags of `strata launch`.
They are kept as the engine's own words in the launch's `extra` table, written into the run config's `"args"`
and the person's `"user_args"` by the NemoChonk branch, and `--plan` shows them together with whether the
first-load knapsack profile (`knapsack_profile.bin`, `engine/src/plan/knapsack_profile.cpp`) is computed now or
read back. The app shows the same summary for the family under the engine warning.

## Background and requirement

NemoChonk's CUDA path places its experts in tiers (VRAM, pinned RAM, RAM, NVMe spill, CPU lane) and its budgets
are set with the five flags above. The first load of a model also plans the placement with the shared knapsack
and caches it as `<model dir>/knapsack_profile.bin`; later loads read it back unless `STRATA_KNAPSACK_REFRESH=1`.
Before this change `strata launch` had no way to pass any of the five flags (the NemoChonk branch of
`build_config` copied the installed config and returned, so `--set` did not reach it either), and the plan said
nothing about the profile.

## Preconditions and decisions

- The canonical pre-implementation prompt `C:\Users\downl\_docs\prompts\CLAUDE-FABLE-5.md` is MISSING on this PC
  (the same blocker the knapsack module log records); work continued under the stricter applicable rules
  (PC-wide `AGENTS.md`, project `AGENTS.md`, MILSPEC baseline).
- The flags are NemoChonk-only: another engine refuses unknown options, so `derive_config` drops them (with no
  other family ever seeing them) and the NemoChonk branch is the only writer.
- Repeated `--nvme-dir` is kept as a JSON list inside the one `extra` string (the engine takes one pair per
  folder); `runner.nvme_dirs` reads it back. One folder is stored plain.
- The flags go through `arg_layers.layer`, so an option given once is not remembered as the person's standing
  choice (`"launch_set"`), and `"user_args"` stays authoritative for serve at every start.
- The profile check is file existence only (no plan is run, nothing is written): the model file's folder (the
  engine's `model_dir`) and the model's data folder are checked for `knapsack_profile.bin`.

## Changed files

- `terminal/strata_cli/launch/runner.py`
- `terminal/strata_cli/launch/cmd.py`
- `terminal/tests/terminal/test_launch.py`
- `app/host/src/components/EngineWarning.tsx`
- `app/host/src/components/MoePlacement.tsx` (new)
- `app/host/src/lib/moe-placement.ts` (new)
- `app/host/tests/languages-and-catalog.test.mjs`

## Implementation details

- `runner.py:43`: `NEMOCHONK_PLACEMENT_FLAGS`, `KNAPSACK_PROFILE_FILE`, `KNAPSACK_REFRESH_ENV`; `nvme_dirs` and
  `placement_flag_words` format the values.
- `runner.py:1048`: `derive_config` leaves the five options out for every other engine.
- `runner.py:3054`: the NemoChonk branch of `build_config` reads the earlier launch config and calls
  `apply_nemochonk_placement` (`runner.py:4630`): `arg_layers.layer` plus the per-folder `--nvme-dir` pairs, then
  `arg_layers.stamp`. The values come from `S.as_argv_changes`, with `--print-placement` in the engine's
  bool set (it takes no value).
- `runner.py:4148`: `plan()` adds `"moe_placement"` for NemoChonk only. `moe_placement_plan` (`runner.py:4651`)
  lists this launch's flags, the flags saved with the model, the reserve default (1024 MiB when `--reserve-mib` is
  not set), the profile line (computed / reused / refresh) and one explanation line. `nemochonk_model_file`
  (`runner.py:4587`) and `knapsack_profile_folders` (`runner.py:4612`) find the model file and the folders checked.
- `cmd.py:124`: `_count` (whole number, 0 allowed). `cmd.py:218-227`: the five options. `cmd.py:495-505`: they are
  kept in `s.extra` (`--print-placement` as `on`, with a warning outside `--plan` that the engine exits instead of
  serving). `cmd.py:592` renders the new plan section, called at `cmd.py:1316`.
- `app/host/src/lib/moe-placement.ts`: pure summary (`moePlacementSummary`, `placementFlagWords`,
  `localEnginePresent`) so the host test reads the same words the card shows.
  `app/host/src/components/MoePlacement.tsx` draws it for the NemoChonk family when a local engine can run it
  (`EngineWarning.tsx:4`, `EngineWarning.tsx:32`).

## Commands run

- `py -m pytest terminal/tests/terminal/test_launch.py -k "nemochonk" -q` -> 4 passed
- `py -m pytest terminal/tests/terminal/test_launch.py -q` -> 140 passed, 1 skipped (POSIX modes), 270.69 s
- `py -m pytest terminal/tests/terminal -k "launch or catalog or nemochonk" -q` -> 879 passed, 47 failed,
  36 errors, 10 skipped, 5341 deselected (2694.85 s). Every failure and error is outside `test_launch.py` and none
  names the placement options: the errors are pytest's `tmp_path` base folder refusing access on this PC
  (`PermissionError: ... pytest-of-downl`), and the failures come from other in-progress changes in this shared
  worktree (e.g. `LaunchSettings` has no `draft_vocab`, `DRAFT_VOCAB_MODES` has an extra `arabic`, a Qwen4 PLE
  notice) plus Hy4-Flash fixtures that need an engine this PC does not have. The same failures are expected
  without this change.
- `npm`/`node --test tests/languages-and-catalog.test.mjs` (in `app/host`) -> 12 tests, 12 pass.
- `npx tsc --noEmit` (in `app/host`) -> clean, exit 0.

## Residual risk

- The app cannot check `knapsack_profile.bin` itself: the profile line in the card says the first load computes
  it and later loads reuse it, and the card's summary function already takes `profilePresent` / `refresh` /
  `flags` for when a host endpoint reports them. The Terminal's `--plan` does the real check.
- The installed-model plan path (flags saved in a real run config) is covered by unit-level reads of the config
  helpers but not by a test that writes an installed NemoChonk config.
- The engine side that actually calls `load_or_plan` is another agent's change; this side only reads the file.
- Only the touched test files ran; `python tools/check` was not run in this round.

## Next recommended actions

1. Have the host expose the model folder's `knapsack_profile.bin` presence (and the saved placement options) so
   `MoePlacement` shows the same checked state as the Terminal.
2. Run the full `python tools/check` before the merge.
3. Document the five flags in `docs/TERMINAL_LAUNCH.md` with the other engine-specific options.
