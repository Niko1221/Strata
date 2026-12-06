# Strata macOS parity, resident memory, and small-machine models — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make the macOS app and Terminal share all configuration except chats, give Full performance a verified 12 GB resident-memory mode on a 16 GB Mac, and offer Inkling-2-Mini SQ-10 through the existing Mac installer, without changing the default path.

**Architecture:** A shared `app-settings.json` contract is read and written by both front ends; a one-time bidirectional import merges existing installs by section timestamp. A Python planner (`mac_memory.py`) computes and applies a launch-only memory plan; the app calls it before a load and reports the measured resident/control numbers. Inkling is added to the app catalog, not to the Qwen install tables.

**Tech Stack:** Node 24 ESM, React/TypeScript, Python 3, pytest/unittest, macOS `sysctl`/`ps`/`vmmap`/`vm_stat`/`memory_pressure`, existing Strata Control and Metal engine.

**Spec:** `docs/superpowers/specs/2026-11-29-strata-macos-parity-swap-design.md`

## Global Constraints

- Upstream rules from `AGENTS.md` and `.github/CONTRIBUTING.md`: one problem per PR; title prefix `[GUI]`, `[TUI]`, `[Other]`, `[Docs]`; opt-in only; default path byte-identical; no invented measurements; build every backend touched.
- Do not push to `Niko1221/Strata`. Fork under `Giathinh1234`; every PR targets upstream `main` from the fork.
- Default profile remains `work`; `ui_mac_memory` is applied only when the saved profile is `performance` on Darwin arm64 with >=16 GB.
- A run config without `ui_mac_memory` must launch with exactly its current arguments and environment.
- 12 GB is the default **inside Full performance**; safe is an option; pressure is a separate opt-in.
- Never set `STRATA_METAL_KEEP_FREE_GB` below 5.0 GB or `STRATA_METAL_ARENA_GB` above the engine’s computed cap. Never claim 12 GB from virtual size, mapped file size or swap.
- Chats, agent sessions and attachments are never imported by the settings sync.
- Keep `APP_FAMILIES` unchanged; Inkling must not enter the Qwen repack path.

## Review Focus

- **Existing installs:** a config/file without the new keys must behave exactly as before; import is idempotent and never overwrites a newer section.
- **Explicit CLI flags:** `--model`, `--port`, `--api-key`, `--resource`, `--mac-memory` and `--plan` must beat shared values; `--plan` writes nothing.
- **12 GB safety:** the mode must not force an over-cap arena or a 2.5 GB/300 MB OS floor; it must report RSS and swap/compressor honestly.
- **Inkling routing:** it must reach `mac_inkling_setup`/`install_inkling2`, never `iq_pack`/`metal_repack.py`/`APP_FAMILIES`.
- **Dialog layout:** long model names and two actions must not overflow at 360/768/desktop widths, and compact dialogs elsewhere must stay 440 px.

---

### Task 1: Widen the Manage models dialog

**Files:**
- Modify: `app/host/src/components/NativeModels.tsx` (the `<Dialog open={manage} compact ...>` near line 299)
- Modify: `app/host/src/styles/annotation-fixes.css` (compact rule near line 184; `.native-manage` near line 752)
- Test: `app/host/tests/native-manage-dialog.test.mjs` (new)

**Interfaces:**
- Produces: class name `native-manage-dialog` on the dialog surface; no change to `Dialog`’s API or other compact dialogs.

- [ ] **Step 1: Write the failing test**

```js
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';

const source = readFileSync(new URL('../src/components/NativeModels.tsx', import.meta.url), 'utf8');
const css = readFileSync(new URL('../src/styles/annotation-fixes.css', import.meta.url), 'utf8');

test('Manage models uses its own wide dialog surface', () => {
  assert.match(source, /<Dialog open=\{manage\}[\s\S]{0,120}className="native-manage-dialog"/);
  assert.doesNotMatch(source, /<Dialog open=\{manage\} compact/);
  assert.match(css, /\.dialog-surface\.native-manage-dialog\s*\{[^}]*width:\s*min\(760px/);
  assert.match(css, /\.native-manage\s*\{[^}]*min-width:\s*0/);
});
```

- [ ] **Step 2: Run it and verify it fails**

Run: `cd app/host && npm test -- --test-name-pattern="Manage models uses"`

Expected: FAIL because the dialog still uses `compact` and `.native-manage` still has `min-width:min(560px,100%)`.

- [ ] **Step 3: Implement the wide surface**

In `NativeModels.tsx`, replace `compact` on the Manage models dialog with `className="native-manage-dialog"`. In `annotation-fixes.css`:

```css
.dialog-surface.native-manage-dialog { width:min(760px,calc(100dvw - 32px)); height:auto; max-height:calc(100dvh - 48px); }
.native-manage { min-width:0; }
```

Keep the mobile `@media(max-width:600px)` row rule. Do not change `.dialog-surface--compact`.

- [ ] **Step 4: Run the test and the typecheck**

Run: `cd app/host && npm test -- --test-name-pattern="Manage models uses" && npm run typecheck`

Expected: PASS; typecheck exits 0.

- [ ] **Step 5: Commit**

```bash
git add app/host/src/components/NativeModels.tsx app/host/src/styles/annotation-fixes.css app/host/tests/native-manage-dialog.test.mjs
git commit -m "[GUI] widen the Manage models dialog"
```

---

### Task 2: Share serving/setup settings and import existing installs

**Files:**
- Create: `app/host/server/shared-settings.mjs`
- Create: `terminal/strata_control/shared.py`
- Modify: `app/host/server/store.mjs`
- Modify: `app/host/server/serving.mjs`
- Modify: `app/host/server/native-control.mjs` (one-time import at startup; write `last_model`/`last_profile`)
- Modify: `terminal/strata_control/discovery.py` (expose `terminal_settings_file()` if not already public)
- Tests: `app/host/tests/shared-settings.test.mjs` (new); `terminal/tests/terminal/test_shared_settings.py` (new)

**Interfaces:**
- JS: `readShared(file) -> object`; `mergeShared(file, patch, writer, now = Date.now()/1000) -> { data, changed, conflict }`; `sharedOverlay(state) -> state`; `importExisting({ appFile, terminalFile, stateFile, installs, now }) -> { imported, backup, conflicts }`.
- Python: `read(path=None) -> dict`; `merge(patch, writer, path=None, now=None) -> dict`; `import_existing(app_file=None, terminal_file=None, state_file=None, now=None) -> dict`.
- Both use the schema in the spec: `schema_version`, `serving`, `setup`, `install_sync`, per-section `updated_at`/`writer`, atomic temp+rename, mode `0600`.
- `serving.port` is the model-serving port (CLI 8080 / app native-host model port), never the app UI listener 8791. `serving.access` is not shared; only `other_devices` is a hint. The API key is read live; the port needs a restart.

- [ ] **Step 1: Write the failing tests**

JS test cases:
```js
test('merging serving keeps unknown keys and advances only that section', ...);
test('an older writer cannot overwrite a newer section', ...);
test('the app overlay reads CLI-written serving and setup values', ...);
test('the app API key and the CLI model port stay distinct', ...);
test('import from the CLI backs up and copies no chat keys', ...);
test('a second import does not copy again', ...);
test('legacy state.json is migrated once and is never written again', ...);
test('a stale legacy block cannot win over a newer shared section', ...);
```

Python test cases:
```python
def test_round_trip_each_section(): ...
def test_stale_writer_is_refused(): ...
def test_import_from_app_excludes_chats(): ...
def test_import_is_idempotent_and_keeps_a_backup(): ...
def test_app_only_and_cli_only_files_keep_their_shape(): ...
```

- [ ] **Step 2: Run them and verify they fail**

Run: `cd app/host && npm test -- --test-name-pattern="shared settings"`  
Run: `python -m pytest terminal/tests/terminal/test_shared_settings.py -q`

Expected: FAIL because the modules do not exist.

- [ ] **Step 3: Implement the shared modules**

`shared-settings.mjs`:
- `sharedSettingsFile(env = process.env)` returns `STRATA_SETTINGS_FILE` or `~/.local/share/strata/app-settings.json` (use `terminalSettingsFile` for the CLI path).
- `readShared` parses with a `{}` fallback and preserves unknown keys.
- `mergeShared` does read-modify-write, refuses a section whose `updated_at` is newer than `now`, stamps `writer` and `updated_at`, writes `file.<pid>.tmp` then `renameSync`, mode `0600`.
- `sharedOverlay(state)` maps `serving.api_key` to `serving.apiKey`, `pause_serving` to `pauseServing`, and setup keys to `beginner`/`setup`; it must not mutate `state`.
- `importExisting` compares `state.json` and `app-settings.json`/`settings.json` section timestamps, copies only `serving`/`setup`/`install_sync` and CLI-visible profiles, writes `app-settings.backup-<ts>.json` first, and returns a report. Allow-list keys; never walk chat objects.

`shared.py` mirrors the same names and semantics using `discovery.app_settings_file()` / `discovery.own_settings_file()`. Use `json.dump` + `os.replace` and `0o600`.

- [ ] **Step 4: Wire the app and the CLI**

- `store.mjs`: `read()` overlays shared `serving`/`setup`; `update()` detects those keys and calls `mergeShared` before `save()`. Do not write shared sections into `state.json` again. Stop `engine.mjs`/`index.mjs` from writing legacy `beginner`/`serving` back into `state.json`.
- `serving.mjs`: no duplicate write needed if `store.update` handles it; keep the existing state response shape. The API key is live; model port changes are pending until restart.
- `native-control.mjs`: on startup, call `importExisting` once and record `serving.last_model`/`last_profile` when a model is loaded.
- `discovery.py`: call `shared.import_existing` from the Terminal’s first-run/setup path; import before writing new values. Use `app_settings_file()`/`own_settings_file()`, not a literal Mac path.

- [ ] **Step 5: Run the tests**

Run: `cd app/host && npm test -- --test-name-pattern="shared settings"`  
Run: `python -m pytest terminal/tests/terminal/test_shared_settings.py -q`  
Run: `python -m pytest terminal/tests/terminal -q` (no regressions)

Expected: all pass.

- [ ] **Step 6: Commit**

```bash
git add app/host/server/shared-settings.mjs app/host/server/store.mjs app/host/server/serving.mjs app/host/server/native-control.mjs app/host/tests/shared-settings.test.mjs terminal/strata_control/shared.py terminal/strata_control/discovery.py terminal/tests/terminal/test_shared_settings.py
git commit -m "[Other] share app and Terminal settings and import existing installs"
```

---

### Task 3: Make `strata launch` honor the shared settings

**Files:**
- Modify: `terminal/strata_cli/cli.py` (`_launch_plan` and `_effective`)
- Modify: `terminal/strata_cli/launch/cmd.py` (shared fallback and `--force`)
- Modify: `terminal/strata_cli/launch/runner.py` (`derive_config`)
- Modify: `terminal/strata_cli/launch/app.py` only if the plan screen shows the origin
- Tests: `terminal/tests/terminal/test_launch_shared_settings.py` (new)

**Interfaces:**
- Consumes: `strata_control.shared.read()` / `merge()` from Task 2.
- Produces: explicit flag > preset > run config > shared `serving` > default; `--plan` performs no writes. The model-serving port is the shared port; the app UI port 8791 is untouched.

- [ ] **Step 1: Write the failing tests**

```python
def test_explicit_model_and_port_beat_shared_values(): ...
def test_shared_last_model_is_used_when_no_model_flag(): ...
def test_shared_api_key_and_pause_are_read_by_show_key_and_stop(): ...
def test_paused_serving_refuses_unless_force(): ...
def test_plan_writes_nothing(): ...
def test_show_key_and_stop_use_shared_model_port(): ...
def test_preset_and_explicit_flags_still_win_over_shared(): ...
def test_work_profile_still_applies_ui_budget_work_gib(): ...
```

- [ ] **Step 2: Run them and verify they fail**

Run: `python -m pytest terminal/tests/terminal/test_launch_shared_settings.py -q`

Expected: FAIL for the shared-value cases.

- [ ] **Step 3: Implement resolution**

In `cli.py`/`launch/cmd.py`/`runner.py`, read shared settings once after argument parsing. Precedence is explicit flag > preset > run config > shared > generated default. Use `serving.last_model` only when no preset/run config/flag chooses a model. Refuse a paused serve unless `--force`. `--show-key`/`--stop` use the shared model port and key only when no running launch/preset supplies them. `--plan` must not call `merge`. Add a `--force` parser flag near the existing launch flags.

- [ ] **Step 4: Run the tests**

Run: `python -m pytest terminal/tests/terminal/test_launch_shared_settings.py -q`  
Run: `python -m pytest terminal/tests/terminal -q`

Expected: all pass.

- [ ] **Step 5: Commit**

```bash
git add terminal/strata_cli/cli.py terminal/strata_cli/launch/runner.py terminal/tests/terminal/test_launch_shared_settings.py
git commit -m "[TUI] honor shared app settings in strata launch"
```

---

### Task 4: Add the macOS resident-memory planner

**Files:**
- Create: `terminal/strata_control/mac_memory.py`
- Modify: `terminal/strata_control/mac_fit.py` (descriptor/capability entry; do not add Inkling to `APP_FAMILIES`)
- Tests: `terminal/tests/terminal/test_mac_memory.py` (new); `terminal/tests/terminal/test_mac_descriptor.py` (new)

**Interfaces:**
- `plan(ram_gb: float, model: str, mode: str = "max", capability: dict | None = None) -> MemoryPlan`
- `MemoryPlan(mode, target_resident_gb, keep_free_gb, arena_gb, system_floor_gb, estimated)`
- `apply(plan: MemoryPlan, cfg: dict) -> dict` (returns a copy; never mutates saved args)
- `measure(pid: int) -> dict` (`rss_gb`, `phys_footprint_gb`, `swap_used_gb`, `compressor_pages`)
- `pressure(plan: MemoryPlan, timeout_s: float = 30.0) -> dict` (Popen, hard timeout, terminate/kill, before/after counters)
- `capability(family: str, model: str) -> dict | None` in `mac_fit.py` with `memory_style` (`arena`/`mapped`), `args_provider`, `engine_component`, `overhead_gb`, `min_ram_gb`, `min_engine_version`, `resident_metric`.

- [ ] **Step 1: Write the failing tests**

```python
def test_max_on_16gb_targets_12_and_keeps_about_5(): ...
def test_safe_on_16gb_uses_engine_default_7gb_and_targets_about_10(): ...
def test_max_never_sets_arena_above_the_computed_cap(): ...
def test_unsupported_or_small_machine_returns_no_plan(): ...
def test_apply_only_changes_the_launch_copy(): ...
def test_measure_reports_rss_and_swap_separately(): ...
def test_pressure_times_out_and_kills_the_child(): ...
def test_qwen_is_arena_and_inkling_is_mapped(): ...
```

Use a fake `ram_gb=16.0`, a fake `capability`, and injected `run`/`popen` callables. Do not run real pressure in unit tests.

- [ ] **Step 2: Run them and verify they fail**

Run: `python -m pytest terminal/tests/terminal/test_mac_memory.py terminal/tests/terminal/test_mac_descriptor.py -q`

Expected: FAIL because the module/capability does not exist.

- [ ] **Step 3: Implement the planner**

- `max`: `keep_free_gb = max(5.0, 0.30 * ram_gb)`; `target = min(12.0, ram_gb - keep_free_gb)`; `arena_gb = None` unless the caller explicitly sets one below `min(0.75*ram, ram-keep)`.
- `safe`: `keep_free_gb = max(7.0, 0.15 * ram_gb)`; `target = min(10.0, ram_gb - keep_free_gb)`; `arena_gb = None`.
- `system_floor_gb` is `keep_free_gb`; never 0.3.
- `apply` copies `cfg`, merges `STRATA_METAL_KEEP_FREE_GB`, removes/does not add `STRATA_METAL_ARENA_GB` unless `arena_gb` is set, and leaves `args` untouched.
- `measure` uses `ps -o rss= -p`, `vmmap -summary` (best effort), `vm_stat`, `vm.swapusage`; parse defensively and report missing fields as `None`.
- `pressure` uses `/usr/bin/memory_pressure -l warn -Q` only on Darwin; no `-S`; 30 s hard timeout; SIGTERM then SIGKILL; return before/after counters.
- `mac_fit.capability` maps `qwen`/`unsloth`/`gyro` to `arena`, `inkling-2-mini` to `mapped`; unknown family returns `None`.

- [ ] **Step 4: Run the tests**

Run: `python -m pytest terminal/tests/terminal/test_mac_memory.py terminal/tests/terminal/test_mac_descriptor.py -q`  
Run: `python -m pytest terminal/tests/terminal -q`

Expected: all pass. Do not run real pressure here.

- [ ] **Step 5: Commit**

```bash
git add terminal/strata_control/mac_memory.py terminal/strata_control/mac_fit.py terminal/tests/terminal/test_mac_memory.py terminal/tests/terminal/test_mac_descriptor.py
git commit -m "[TUI] add the macOS resident-memory planner"
```

---

### Task 5: Expose the memory mode in the app

**Files:**
- Modify: `app/host/server/native-control.mjs` (plan before load; write `ui_mac_memory`; measure after ready)
- Modify: `app/host/server/native-resources.mjs` (gate the descriptor; do not change non-Mac behavior)
- Modify: `app/host/src/components/NativeModels.tsx` (Model memory sub-row)
- Modify: `app/host/src/styles/annotation-fixes.css` or the native-model stylesheet
- Tests: `app/host/tests/mac-memory-mode.test.mjs` (new); `app/host/tests/native-control.test.mjs` extension

**Interfaces:**
- Consumes: `mac_memory.py` via the app’s Python environment; `capability()` from Task 4.
- Produces: run-config key `ui_mac_memory` with `mode` (`max`/`safe`), `target_resident_gb`, `control_reserve_mb`, `keep_free_gb`, `warning_acknowledged_at`, `verify_resident`, `at`.

- [ ] **Step 1: Write the failing tests**

```js
test('Full performance on a 16GB Mac defaults to the 12GB plan', ...);
test('safe mode leaves the engine reserve at its default', ...);
test('a config without ui_mac_memory launches with identical args/env', ...);
test('the app applies the plan to the launch copy only', ...);
test('the post-load readout reports RSS and control memory separately', ...);
```

- [ ] **Step 2: Run them and verify they fail**

Run: `cd app/host && npm test -- --test-name-pattern="memory mode"`

Expected: FAIL.

- [ ] **Step 3: Implement the UI and host**

- `NativeModels.tsx`: under the Full performance card, add “Model memory” with three choices: `12 GB (default)`, `Safe (about 10 GB)`, `Free inactive memory first`. Show the plan and the measured result. The 12 GB choice is preselected only when the profile is performance on a supported Mac; existing configs without the key keep the old UI.
- `native-control.mjs`: when `resourceProfile === 'performance'` and the model descriptor supports it, call `mac_memory.py --json` with the model/ram/mode. Merge its env into the launch config only. After ready, measure and include `memory` in the instance/public state. Write `ui_mac_memory` when the person chooses a mode, not on every load.
- `native-resources.mjs`: do not add the Qwen memory flags for Hy4/Inkling; only merge the descriptor’s env keys. Keep the existing early return for arguments.
- Pressure: require a confirmation every load; pass `--allow-pressure` only then.

- [ ] **Step 4: Run the tests**

Run: `cd app/host && npm test -- --test-name-pattern="memory mode"`  
Run: `cd app/host && npm test`  
Run: `cd app/host && npm run typecheck`

Expected: all pass.

- [ ] **Step 5: Commit**

```bash
git add app/host/server/native-control.mjs app/host/server/native-resources.mjs app/host/src/components/NativeModels.tsx app/host/src/styles/annotation-fixes.css app/host/tests/mac-memory-mode.test.mjs app/host/tests/native-control.test.mjs
git commit -m "[GUI] add the macOS 12GB memory mode"
```

---

### Task 6: Offer Inkling-2-Mini SQ-10 on a 16 GB Mac

**Files:**
- Modify: `terminal/tools/strata_mcp.py` (`_mac_model_table`, `_mac_recommend`, `_mac_sizes`)
- Modify: `app/host/server/native-control.mjs` only if the catalog shape needs the Inkling family title
- Tests: `terminal/tools/test_setup_feed_models.py` or new `terminal/tests/terminal/test_mac_inkling_catalog.py`; `app/host/tests/native-models.test.mjs` extension

**Interfaces:**
- Consumes: `inkling_family`/`inkling_fit` (already installed) and `mac_inkling_setup` (already dispatched).
- Produces: a Mac catalog family `inkling-2-mini` with SQ-10 recommended for 16 GB, sizes SQ-10/SQ-15/SQ-20, fit labels and install dispatch.

- [ ] **Step 1: Write the failing test**

```python
def test_mac_catalog_offers_inkling_sq10_on_16gb(): ...
def test_inkling_is_not_in_app_families(): ...
def test_inkling_install_uses_install_inkling2_not_iq_pack(): ...
```

- [ ] **Step 2: Run it and verify it fails**

Run: `python -m pytest terminal/tests/terminal/test_mac_inkling_catalog.py -q`

Expected: FAIL because the Mac table has no Inkling family.

- [ ] **Step 3: Implement the catalog entry**

In `strata_mcp.py`, after the current Mac families, add an Inkling family from `inkling_family`/`inkling_fit` only on Darwin. Build the same size dict shape as `_mac_model_table`; use `inkling_fit.recommend()` for the 16 GB recommendation (SQ-10). Do not append to `mac_fit.APP_FAMILIES`; do not route to `mac_control_setup`. The existing setup dispatch sends `family=inkling-2-mini` to `mac_inkling_setup`.

- [ ] **Step 4: Run the tests**

Run: `python -m pytest terminal/tests/terminal/test_mac_inkling_catalog.py -q`  
Run: `python -m pytest terminal/tests/terminal -q`  
Run: `cd app/host && npm test -- --test-name-pattern="Inkling"`

Expected: all pass.

- [ ] **Step 5: Commit**

```bash
git add terminal/tools/strata_mcp.py terminal/tests/terminal/test_mac_inkling_catalog.py app/host/tests/native-models.test.mjs
git commit -m "[GUI] offer Inkling-2-Mini SQ-10 on 16GB Macs"
```

---

### Task 7: Document and validate

**Files:**
- Modify: `docs/MAC.md`
- Modify: `docs/TERMINAL.md` (shared settings and `--mac-memory`)
- Modify: `docs/TERMINAL_LAUNCH.md`
- Test: documentation examples checked against `--help`; no invented numbers.

- [ ] **Step 1: Write the docs**

Explain: shared settings and import order; 12 GB default in Full performance (only on Apple silicon >=16 GB); safe option; pressure opt-in; 300 MB control target vs ~5 GB macOS reserve; RSS is measured, not guaranteed; Inkling SQ-10 is experimental and may have no drafter.

- [ ] **Step 2: Verify the commands**

Run: `strata launch --help | rg "mac-memory|resource"`  
Run: `python -m pytest terminal/tests/terminal -q`  
Run: `cd app/host && npm test`

Expected: commands match the docs; tests pass.

- [ ] **Step 3: Commit**

```bash
git add docs/MAC.md docs/TERMINAL.md docs/TERMINAL_LAUNCH.md
git commit -m "[Docs] document shared settings and the macOS memory mode"
```

---

## Execution Handoff

Each task is its own branch and PR from the fork:

1. `feat/gui-wide-manage-models`
2. `feat/shared-settings-import`
3. `feat/cli-shared-launch` (based on 2 until it merges)
4. `feat/mac-resident-memory` (based on 2)
5. `feat/gui-mac-memory` (based on 4)
6. `feat/gui-inkling-mac` (based on 2)
7. `docs/macos-parity`

Before the first PR: `gh repo fork Niko1221/Strata --clone=false`, add the fork as `fork`, fetch, and branch from `origin/main`. Never push to `origin`.

Validation split: the agent runs CLI/code tests and the live 12 GB/pressure check with the owner present; the owner runs the GUI steps from the spec and reports the resident/control numbers.
