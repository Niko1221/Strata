# Strata macOS: one configuration for the app and Terminal, resident model memory, and small-machine models

Status: approved by the owner (2026-11-29): 12 GB is the default inside Full performance; safe mode
remains an option; settings and install import are one PR; live pressure testing is allowed with the
owner present.

## Intent and why

The desktop app and the Terminal are two front ends over the same Control package and engine, but
they do not share all of a person's choices. The model folder is shared (`data_dir`); the serving
setup, first-run answers, saved performance profile and last model are not. Setting up the app and
then running `strata launch` gives a different Strata, and installing in the other order has the same
problem.

On a 16 GB Mac the owner wants the model process to hold about 12 GB of **real resident memory**,
not 12 GB of swap. macOS cannot swap its kernel or wired memory, and a 300 MB total system budget is
not viable. The honest design is: keep a measured macOS floor (about 5 GB on 16 GB), make the model
process use the rest, push other user-space pages toward compression/swap as far as macOS allows,
and report the resident number instead of guessing. The non-model Strata process is targeted at
about 300 MB; that is not the floor for the whole operating system.

Inkling-2-Mini SQ-10 already has a Mac installer and Metal engine path. What is missing is offering
it in the app. The memory mode must work for Qwen, Inkling and future models without changing the
default path on any machine.

## Goals

1. The CLI reads the app's serving setup, setup answers, model choices, performance profile and
   first-run choices, and the app reads choices made by the CLI. Everything except chats is shared.
2. Installing the CLI after the app imports the app's configuration; installing the app after the
   CLI imports the CLI's configuration. Import is merge-by-recency, with a backup, never a blind
   overwrite.
3. Full performance on a Mac can target 12 GB of resident model working set on 16 GB, verify what it
   actually got, and report paging honestly.
4. Full performance targets 12 GB by default. The engine's safe cap remains available as an option.
   Pressure reclaim stays opt-in and bounded by the caller.
5. A model capability descriptor drives Qwen, Inkling and future models. Unsupported machines keep
   today's behavior byte for byte.
6. Inkling-2-Mini SQ-10 is offered on a 16 GB Mac through the existing installer.
7. The "Manage models" dialog is wide enough for real names and actions.
8. Every change is opt-in; default paths do not change.

## Non-goals

- Chat history, agent sessions and attachments stay in the app.
- No privileged helper, no `vm_*` private API, no claim that macOS itself can be swapped out.
- No claim that mapped file pages are durable resident memory. They are clean pages macOS can drop.
- No new engine kernels or model formats.
- No success claim based on virtual size, mapped file size, model file size or swap reservation.

## Constraints found in the code

- `app/host/server/model-folder.mjs` and `terminal/strata_control/discovery.py` share only `data_dir`.
  The app's settings file is `~/.local/share/strata/app-settings.json` on macOS; the Terminal's is
  `~/.config/strata/settings.json`.
- The app's state is `~/.strata/data/state.json`: `setup`, `beginner`, `serving {otherDevices,
  apiKey, pauseServing}`, chats. The CLI does not read it. `store.mjs` owns it; `serving.mjs` and
  `supervisor.mjs` use it.
- Per-model run configs `~/.local/share/strata/install/strata-*.json` carry `args`, `env`, `port`,
  `api_key`, `ui_resource_profile`, `ui_budget_work_gib` and model-specific keys. Profiles/presets
  live in `~/.config/strata/{profiles,presets}`.
- `native-resources.mjs`: `resourceSettings` returns early for Hy4/Inkling; `launchBudgetArgs` only
  swaps the work budget; `saferStart` treats Hy4 specially. `STRATA_RAM_KEEP_GIB` is work-only.
- `engine/metal/src/engine/arena_budget.h`: default `arena_keep = max(7 GB, 15% phys)`; on 16 GiB
  `footprint_cap = min(12.88, 17.18 - 7) = 10.18 GB`. `resident_cap` uses a 30% leave on >=64 GB.
  `STRATA_METAL_ARENA_GB` is an absolute override and bypasses shrink/grow. `STRATA_METAL_LEAVE_SHARE`
  only changes the anonymous cap on >=64 GB. `window.cpp` reads all three with `atof`.
- `mac_fit.py`: `gpu_budget_gb(16) = 10.18 GB`; `OVERHEAD_GB = 12 GiB`; `model_need_gb = shard1 +
  OVERHEAD_GB`; Q2_0 is 37.6 GB, so it streams. `engine_args()` is Qwen-specific. `APP_FAMILIES`
  excludes Inkling.
- Inkling Mac path already exists: `terminal/setup.py:11717 mac_inkling_setup` is dispatched at
  `:11974-11979` before CONTROL, calls `install_inkling2` (`:11076`) with `unified=True`, downloads
  `.strata`, resolves the `strata-inkling` shape engine, extracts tokenizer and writes a Metal run
  config. It runs no `iq_pack` and no repack. Do not put Inkling in `APP_FAMILIES`.
- `inkling_fit.recommend()` selects SQ-10 for unified RAM below 22 GiB; `compute_unified()` only
  computes placement. SQ-10 is 10.47 GB. Metal DFlash 2 is vetoed unless the pack is 16 KiB-aligned
  SQ-20 on an M5 Max >=64 GB; SQ-10 on 16 GB may load without a drafter.
- `strata launch` config derivation is `terminal/strata_cli/launch/runner.py:derive_config` (~732);
  `serve/server.py:child_env` (~4164) merges `cfg["env"]`. `cli.py` uses `profiles.resolve` and
  `_launch_plan` (~870). There is no Python `native_resources.py`.
- `NativeModels.tsx` uses `<Dialog open={manage} compact>` (~299). `annotation-fixes.css:184` makes
  compact 440 px; `:752` forces `.native-manage { min-width:min(560px,100%) }`.
- App Mac catalog comes through `terminal/tools/strata_mcp.py` (`mac().all_families()` ~1436), not
  directly from `mac_fit` in TypeScript.
- `purge` needs root. `memory_pressure` is user-level. `-l` allocates until a low-memory notification;
  `-Q` is only quiet; there is no duration flag, so the caller must kill it. `-S` is simulated, not
  reclaim.
- Upstream rules: one problem per PR, area titles, opt-in features, default byte-identical, build
  every backend touched, no invented measurements.

## Design

### 1. Shared settings contract

`app-settings.json` becomes the cross-front-end settings file:

```json
{
  "schema_version": 1,
  "data_dir": "/Users/me/Documents/Strata",
  "data_dir_at": 1795789191.378,
  "installs": ["/Users/me/.local/share/strata/install"],
  "serving": {
    "host": "127.0.0.1", "port": 8080,
    "api_key": "sk-strata-...", "no_key": false,
    "pause_serving": false, "other_devices": false,
    "last_model": "q2_0", "last_profile": "performance",
    "updated_at": 1795789191.378, "writer": "gui"
  },
  "setup": {
    "complete": true, "flow_version": 2, "step": 4,
    "priority": "balanced", "context_length": "recommended",
    "read_images": false, "gpu_idle": "never",
    "updated_at": 1795789191.378, "writer": "cli"
  },
  "install_sync": {
    "gui_seen_at": 1795789191.378, "cli_seen_at": 1795789191.378,
    "imported_from": "gui", "imported_at": 1795789191.378,
    "backup": "/Users/me/.local/share/strata/app-settings.backup-1795789191.json"
  },
  "updated_at": 1795789191.378
}
```

Rules:

- Unknown keys preserved; read-modify-write; temp file + rename; mode `0600`.
- `serving.port` means the **model-serving port** the CLI writes today (8080 by default) or the
  app's native model port (`native-host.json`, 18500 by default), not the app UI listener (`8791`,
  which is environment-only). The shared value is used by `strata launch`; the app's model port is
  stored in its own native-host file. `serving.access` is not shared: the app has `otherDevices`
  and the CLI has `local|lan|address|cloudflare|tailscale`; tunnel state is runtime state, not a
  setting. Only `other_devices` is shared, as a display hint.
- App writes `serving` and `setup`; CLI writes the same keys. Last write wins per section; a stale
  writer is refused by `updated_at`. Legacy `state.json` has no timestamps: its file mtime is the
  fallback, and a tie goes to the CLI.
- The app's API key is read live on each request (`serving.mjs`); a key change takes effect without a
  restart. Only the port needs a restart. The UI shows shared values as pending until then.
- Per-model context, vision, KV, resource profile and Mac memory mode stay in the run config.
- `state.json` remains private for chats, agent sessions and UI state. Its `serving`/`setup` blocks
  are migrated once into `app-settings.json`, then read through an overlay; the legacy blocks are
  kept as a backup. Stop writing those legacy blocks so an old copy cannot win later.
- CLI profiles/presets are imported once as configuration; the app need not render every field but
  must not discard it.

### 2. Install-time import, both directions

- Detection: GUI present when `/Applications/Strata.app` or `~/.strata/data/state.json` exists; CLI
  present when `~/.config/strata/settings.json` or an install record exists.
- CLI first run after GUI: read `state.json` and `app-settings.json`; import serving (key, port,
  pause, last model), setup answers, performance profile, model choices and CLI-visible presets.
  Newer CLI values are not overwritten. Timestamped backups before merge.
- GUI first run after CLI: same detection against `settings.json`, run configs and profiles/presets.
  The app's "never adopt an older install" rule still applies; only newer sections import.
- Both used: per-section newest `updated_at` wins; loser kept in backup and log; conflict shown in
  the app and printed by the CLI. Legacy data uses file mtime; a tie goes to the CLI.
- Idempotent via `install_sync`; removing one front end does not delete the other's settings.
- Chats are excluded by an allow-list of keys, not a deny-list of guessed chat fields.

### 3. App and Terminal behavior

- New `app/host/server/shared-settings.mjs`: schema, `read()`, `merge(patch, writer)`, migration and
  import. `store.mjs` overlays shared `serving`/`setup`; writes go through. `native-control.mjs`
  records `last_model`/`last_profile` on load.
- New `terminal/strata_control/shared.py`: the same schema, using `discovery.app_settings_file()`.
- `strata launch` resolution: explicit flag, then model run config, then shared `serving`, then
  preset/generated. `--show-key`/`--stop` use the same key/port. App pause refuses a CLI start unless
  `--force`.
- Saved profile is honored: `performance` keeps setup args; `work` applies `ui_budget_work_gib` and
  `STRATA_RAM_KEEP_GIB`; `--resource` overrides once.
- First-run setup writes `setup` and `serving`; if the other front end is detected, import first.
- Running server keeps its current key/port until restart; new values show as pending.

### 4. Mac memory mode

Stored per model in the run config:

```json
"ui_mac_memory": {
  "mode": "max",
  "target_resident_gb": 12.0,
  "control_reserve_mb": 300,
  "keep_free_gb": 5.15,
  "warning_acknowledged_at": "2026-11-29T...",
  "verify_resident": true,
  "at": "2026-11-29T..."
}
```

`mode` is `max` (the 12 GB default) or `safe` (the engine's own cap); absence means off. Only the
`performance` profile applies it, so the app's default `work` profile and non-Mac machines are
unchanged. The planner is `terminal/strata_control/mac_memory.py`, used by CLI and app host.

- **12 GB (default in Full performance).** Leave 30% of physical RAM to macOS
  (`keep_free_gb = max(5.0, 0.30 * phys)`; 5.15 GB on 16 GiB), which raises the engine's cap to about
  12.03 GB. Target 12.0 GB. Do not set `STRATA_METAL_ARENA_GB` unless the engine's own plan is
  clearly short; if it is needed, keep it below the cap and show the number. Warn once (the
  acknowledgement is stored), then load without a prompt; the measured result is always reported.
  This is not a guarantee: 12 GB process plus a 5 GB macOS reserve is essentially the whole machine,
  and macOS may refuse.
- **Safe (option).** Do not override the engine's arena. Keep the engine's default
  `max(7 GB, 15% phys)` for macOS. On 16 GB this caps the anonymous footprint at about 10.18 GB.
  Target 10.0 GB and report the actual number. No pressure.
- **300 MB control target.** Measure the non-engine Strata process separately. It is not the OS
  floor. The planner never sets the engine's keep-free to 0.3 GB; that is unsafe and would not
  produce 12 GB anyway.
- **Planner inputs.** `hw.memsize`, `vm_stat`, `vm.swapusage`, `mac_fit.gpu_budget_gb`, the model
  descriptor's expected footprint and the engine's documented working set. Do not pretend a
  pre-load engine report exists; the engine prints it after init.
- **Start.** Mutate only the launch copy (`native-control.mjs` config, `serve/server.py child_env`);
  never rewrite saved args. Merge `STRATA_METAL_KEEP_FREE_GB`; set `STRATA_METAL_ARENA_GB` only in
  the experimental path and only under the cap. `saferStart` remains the fallback; no automatic
  retry of the mode.
- **Verification.** After ready, sample the engine PID's RSS (`ps -o rss=`) once a second for 10 s;
  read `vmmap -summary`/`footprint` for physical footprint when available; read `vm_stat` and
  `vm.swapusage` before and after. Report “12.0 GB RSS measured” separately from “clean mapped pages
  may still be evicted”. Never gate a load on a number that only proves transient RSS. If the target
  is not met, say so and offer safe mode.
- **Pressure (separate switch).** Only after confirmation for this load. Run
  `/usr/bin/memory_pressure -l warn -Q` in a child, hard timeout 30 s, then SIGTERM/SIGKILL; poll
  `vm_stat`/`vm.swapusage`; abort the load if free memory is below the floor. `-S` is never used for
  reclaim. Log before/after counters to `~/.local/share/strata/logs/mac-memory.log`.
- **Guards.** Darwin arm64; performance only; >=16 GB; the 12 GB mode warns once and stores the
  acknowledgement; pressure is confirmed every load; CLI `--mac-memory max|safe --allow-pressure`.
  `off` disables for one start.
- **UI.** Full performance card: “Model memory” with 12 GB (default) / Safe (about 10 GB) / Free
  inactive memory first. Show the plan, the control-process number and the measured result
  separately. Pressure repeats its warning each load.
- **CLI.** `strata launch --resource performance --mac-memory max|safe [--allow-pressure]`; saved
  mode used when no flag; plan and post-load result printed. `max` is the default for a new
  performance choice; a run config without `ui_mac_memory` keeps today's arguments.

### 5. Model capability descriptor

A thin descriptor plus per-shape adapters, not one boolean:

```json
"mac_small_machine": {
  "supported": true,
  "engine_component": "strata-inkling",
  "memory_style": "mapped",
  "args_provider": "inkling",
  "overhead_gb": 1.5,
  "min_ram_gb": 16,
  "min_engine_version": "0.1.70",
  "resident_metric": "rss",
  "default_target_resident_gb": 12.0
}
```

- `memory_style` is `arena` (Qwen) or `mapped` (Inkling).
- `args_provider` keeps the existing Qwen/Inkling argument builders; the descriptor selects one.
- `engine_component` and `min_engine_version` prevent offering a mode the installed engine cannot
  run.
- `overhead_gb` replaces the single global 12 GiB guess for the planner; it may be a range.
- The descriptor is per family/model and may be overridden in the run config.
- `native-resources.mjs`, `mac_fit.py` and `mac_memory.py` ask the descriptor. Remove the
  Hy4/Inkling early return only where the descriptor is known; otherwise keep today's path.
- `mac_fit` gets a Mac entry for Inkling and future families with Metal engines. A model without a
  descriptor stays unchanged: no option, no changed arguments.
- Option visible only for performance + Apple silicon >=16 GB + supported descriptor. Tests cover
  8/16/24/32/64 GB and non-arm64.

### 6. Inkling-2-Mini on a 16 GB Mac

- The installer is already there: `mac_inkling_setup` -> `install_inkling2`; no Qwen repack.
- The gap is the app/GUI catalog: `strata_mcp.py` `all_families()` must include an Inkling entry
  without putting `inkling-2-mini` into `mac_fit.APP_FAMILIES` (that would route it to the Qwen path).
  Add a separate catalog family with `family="inkling-2-mini"`, sizes SQ-10/SQ-15/SQ-20, fit labels
  and the existing install dispatch.
- SQ-10 is recommended for 16 GB; larger builds are "pages/streams", not hidden. Untested builds
  say so; no speed claim.
- The memory mode uses the `mapped` descriptor. DFlash 2 may be absent on SQ-10/16 GB; the config
  says so.
- Tests: Mac catalog includes Inkling; a 16 GB fit recommends SQ-10; install dispatch chooses the
  Inkling path; Qwen install unchanged; `APP_FAMILIES` unchanged.

### 7. Manage models dialog

- Give the dialog a dedicated class instead of `compact`; keep compact for short dialogs.
- CSS: `.dialog-surface.native-manage-dialog { width:min(760px,calc(100dvw - 32px));
  height:auto; max-height:calc(100dvh - 48px); }` and `.native-manage { min-width:0; }`.
- Rows keep the three-column grid with `minmax(0,1fr)`.
- Test long names and two actions at desktop, 768 px, 360 px.

## PR split and order

Each PR is one problem, based on `main`, from a fork under `Giathinh1234`.

1. `[GUI]` widen the Manage models dialog. Independent.
2. `[Other]` share `serving`/`setup` settings between the app and the Terminal and import an existing
   install in either direction, with timestamps, backups and conflict reporting. This is one
   coherent problem: the same configuration, installed in either order. It includes the schema, the
   app/CLI writers, the migration and the tests.
3. `[TUI]` `strata launch`/setup read/write the shared settings, honor the saved profile and last
   model. Depends on 2.
4. `[TUI]` macOS memory planner: `max` (12 GB default in Full performance) and `safe`, resident
   verification, pressure, descriptor adapters. Shared by CLI and app host. Depends on 2.
5. `[GUI]` expose the memory mode, write `ui_mac_memory`, show resident/control readouts. Depends on 4.
6. `[GUI]` offer Inkling SQ-10 on 16 GB Macs through the existing installer. Depends on 2 for shared
   model choices; independent of 4/5.
7. `[Docs]` document shared settings, install import and Mac memory. Can be folded into 2/4/6.

If PR 4 grows too large, split the descriptor into its own `[TUI]` PR before it.

## Validation

- Python: `python -m pytest terminal/tests/terminal`; `python -m unittest
  terminal/tools/test_setup_mac.py test_setup_rammode.py test_setup_config.py`; new tests for
  `shared.py`, `mac_memory.py`, descriptors and Inkling catalog.
- App: `npm test` in `app/host`; tests for shared overlay, install import, dialog layout and
  descriptor gating.
- Metal: if any `engine/metal` file changes, build `metal/tests/arena_budget_test` and run the 16 GB
  rows; no CUDA/HIP/SYCL change planned. If the Inkling path needs an engine change, build the Metal
  engine.
- Agent: unit tests, plan-only run, a 12 GB default load, resident sampling and the safe option.
  Pressure runs only with the owner present and after the warning.
- Owner GUI steps: set model/key/port/profile; run `strata launch` with no flags and confirm the
  same values; change a CLI setting and reopen the app; repeat in reverse; choose 12 GB and read the
  resident/control numbers; then try Safe and the pressure switch after confirming the warning.
- Check a CLI-only and app-only install for byte-identical default behavior.

## Risks and limits

- macOS can refuse to swap or compress, or kill an app under pressure. No number is guaranteed.
- 12 GB process on 16 GB leaves about 5 GB for macOS and everything else. That is the default in
  Full performance and the main risk; the UI says it once and stores the acknowledgement.
- RSS includes clean mapped pages that macOS can drop without swap growth. RSS is a measurement, not
  proof of durable residency. The design reports it as such.
- 300 MB is the control-process target, not the macOS floor. The floor is about 5 GB in the 12 GB
  mode and the engine default (7 GB) in safe mode.
- The shared file is written by two processes; atomic rename and per-section timestamps reduce races;
  conflicts are reported.
- Inkling SQ-10 on 16 GB is untested; DFlash 2 may be unavailable; no speed/quality claim.

## Open items for the owner

None. The owner approved 12 GB by default in Full performance, the 7-PR split, and live pressure
testing with the owner present. Implementation starts with the GUI width PR, then the shared
settings/import PR.
