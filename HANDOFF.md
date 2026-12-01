# Strata GUI & Harness Execution Handoff (`owner/app`)

**Date:** 2026-12-01  
**Branch:** `owner/app` (local-only; remote pushes intentionally blocked; **56 commits ahead** of `origin/main` `8db8753d55850a1e36cf61db19faf8f08fa90f30` before final handoff doc commit)  
**Target Spec:** `C:\Users\AI-Server\Desktop\STRATA_HARNESS_UI_HANDOFF.md` + owner follow-up UX, Harness, performance diet, and localization passes  
**Live Test Environment:** Windows (x64), NVIDIA GeForce RTX 5070 (11.9 GB VRAM), 63.1 GB RAM, Strata Engine `0.1.67` → `0.1.70` (with shape `inkling2` `0.1.69` → `0.1.71`), Control `0.1.67` → `0.1.70`, DeepSeek Harness (`DSH`) `0.2.1-alpha.3`, Node `v24.12.0`, sandboxed in `C:\Users\AI-Server\Desktop\Strata\owner\sandbox`.

---

## 0. Porting to `main` — Quick-Start & PR Slicing Guide

- **Merge-base with `origin/main`:** `8db8753d55850a1e36cf61db19faf8f08fa90f30` (`239 files changed` across `app/host`, `app/desktop`, `terminal`, and `tools/packaging`; zero new runtime npm dependencies).
- **Recommended PR slices for `main` (following `.github/CONTRIBUTING.md` area tags & single-scope PRs):**
  1. **`[TUI]` Control, Serve & Packaging (`terminal/`, `tools/packaging/` — 18 files):**
     - Local `.strata` on-disk discovery (`terminal/setup.py`, `terminal/tools/strata_mcp.py`, `terminal/tools/test_strata_mcp.py`).
     - Engine `active + 1 previous` retention & auto-pruning (`terminal/strata_control/updater.py`, `engine_library.py`, `drafting.py`, `drafting_fetch.py`, `runtime.py`, `terminal/tests/terminal/test_diet_l2_l3.py`, `test_engine_library.py`, `test_updater.py`).
     - Serve tool-markup retry, prompt prefix stability & telemetry/packaging diet (`terminal/serve/server.py`, `server_parts/core.py`, `frontend.py`, `telemetry.py`, `test_tool_markup_retry.py`, `terminal/tools/strata_tokenizer.py`, `tools/packaging/package_terminal.py`).
  2. **`[GUI]` Desktop Tauri Shell & NSIS Updater (`app/desktop/src-tauri/` — 8 files):**
     - Stop Strata host/Control processes before NSIS extraction (`#7396`, `nsis/installer.nsi`, `src/updater.rs`, `src/main.rs`).
     - OS login autostart helpers, window title sync, one-click update handoff, empty-dist shell diet & bounded desktop logs (`src/shell.rs`, `src/supervisor.rs`, `src/desktoplog.rs`, `tauri.conf.json`, `empty-dist/index.html`).
  3. **`[GUI]` Host Server, Harness Runtime, Cognitive Memory & Visual Browser (`app/host/server/` — ~36 files):**
     - SSD write-amplification fix (`chat-store.mjs`), Docker `/v1/*` guard (`request-guard.mjs`), full skill deletion (`skill-files.mjs`), task deletion (`tasks.mjs`), and lightweight subprocess/telemetry/storage diet (`windows-poll.mjs`, `windows-gpu.mjs`, `monitor.mjs`, `system-telemetry.mjs`, `timeskip-fork.mjs`, `artifacts.mjs`).
     - Harness P0/P1 upgrades: SQLite FTS5 cognitive memory (`cognitive-memory.mjs`, `agent/strata-memory-mcp.mjs`), RRF workspace index (`workspace-index.mjs`), tool-markup recovery & superseded tool/browser screenshot pruning (`agent/llm-shape.mjs`), context optimizer/budget, and skill selection (`skill-selection.mjs`).
     - Headless CDP visual browser + Bezier cursor + `captureLlmFrame` downscaling (`visual-browser.mjs`, `visual-browser-snapshot.mjs`, `visual-browser-tools.mjs`, `visual-agent-loop.mjs`, `agent/visual-browser-mcp.mjs`) + seamless `update-resume.json` state restore (`app-updater.mjs`).
  4. **`[GUI]` Host Web UI, Liquid Glass Studio System, Models/Chat/Tasks UX & 10-Language Catalogs (`app/host/src/`, `app/host/scripts/`, `app/host/tests/`):**
     - Architectural Liquid Glass shell & de-greened Studio controls (`liquid.css`, `app.css`, `annotation-fixes.css`, `board.css`, `audit-ui.mjs`).
     - Chat & agent UX (`Chat.tsx`, `ComposerControls.tsx`, `ModeDuotoneIcon.tsx`, `StageChecklist.tsx`, `StatusLine.tsx`, `ReasoningBlock.tsx`, `Deliverables.tsx`, `Markdown.tsx`, `LiveBrowserPanel.tsx`, `ArtifactPanel.tsx`, `TelemetryPopover.tsx`, `FolderChip.tsx`, `UsageDashboard.tsx`, `Sidebar.tsx`, `SidebarUpdateCard.tsx`).
     - Models & quantization curation (`NativeModels.tsx`, `VersionPicker.tsx`, `GuidedSetup.tsx`, `PcFitCard.tsx`, `native-catalog.ts` — `Inkling-2-Mini` top-3 + dropdown, `Qwen3.6-35B-A3B` + `Ornith` finetune, `Hy4-Flash` `SQ-128` first) and Tasks Board/Schedule polish (`Tasks.tsx`, `TaskBoard.tsx`).
     - Complete 10-language catalog sync (`locales/*.json` and `locales/gtui-*.json` for `en`, `zh`, `ja`, `de`, `fr`, `es`, `ru`, `pt`, `ko`, `he` — `0` missing `tr()` keys, French typography clean, German formal `Sie` clean).
- **Note before landing on `main`:** Exclude `HANDOFF.md` itself (or move any enduring architecture notes into `docs/`) if `main` should not carry branch handoff logs.

### Commits Added After Section 15 (`ec2c65eca6` → `bd0655bb92`)

| Commit | Area | Summary |
| --- | --- | --- |
| `ec2c65eca6` | `[GUI]` | Add one-click seamless update resume (`update-resume.json`, `ui-resume.ts`, `updater.rs`) and live sidebar CDP visual browser (`visual-browser*.mjs`, `LiveBrowserPanel.tsx`) |
| `274e11105b` | `[GUI]` | Refine neutral sidebar update pill, move `Skills`/`Serving` into `More`, and polish live browser cursor |
| `70eeac8a2a` | `[GUI]` | Polish artifact cards, fix 2D code scroll, inline stream dot, compact errors, and Bezier browser cursor |
| `ef4e758908` | `[GUI]` | Implement P0–P3 visual audit roadmap, de-green controls, and polish all screens |
| `b80ba34135` | `[GUI]` | Second-pass visual polish across composer, wizards, sub-dialogs, settings, and responsive layouts |
| `29a71cda48` | `[GUI]` | Elevate interactive update card, make code copy icon-only, and unify `Settings` in `More` |
| `849c6c15d5` | `[GUI]` | Enable full skill deletion, unify `About` engine/update UI, refine `Serving` controls, and redesign `Context` dropdown |
| `73286687dd` | `[GUI]` | Move `Tasks` to bottom sidebar above `Monitor`, default to `Board` view, and add task deletion |
| `918c906292` | `[GUI]` | Add sidebar-stage gutter and upgrade page headers to frosted Liquid Glass with bar shadow |
| `a0fb0aa89f` | `[GUI]` | Implement P0/P1 harness upgrades, SQLite cognitive memory, RRF workspace index, and tool-markup recovery |
| `b7357be0dd` | `[GUI]` | Cut RAM, VRAM, idle CPU, startup latency, and disk bloat across UI, host, Tauri shell, and packaging |
| `02d2159d86` | `[TUI]` | Keep active plus one previous engine in `Settings -> Engine` and auto-prune older versions |
| `7ebb1b600d` | `[GUI]` | Add live stage checklist (`StageChecklist.tsx`), mid-turn file previews, browser thumbnails, and engine-backed status line |
| `423c54c48b` | `[GUI]` | Show folder picker on every new chat, move mid-chat folder change to top-right `...` menu, and unify new-chat activity screen |
| `f32fad4a0b` | `[GUI]` | Redesign `Manage Models` modal and `Expert` settings layout, and refine `Inkling-2-Mini`, `Qwen3.6-35B-A3B`/`Ornith`, and `Hy4-Flash` quant lists |
| `0f3a1755de` | `[GUI]` | Prune superseded browser screenshots (`pruneSupersededToolImages` + `captureLlmFrame`), deduplicate deliverables, and polish live chat UX |
| `9f91850039` | `[GUI]` | Replace cramped file badge box with clean vector icon and add breathing room around inline file pills and activity rows |
| `5a263249a6` | `[GUI]` | Streamline `Tasks` Board, add icons and plain descriptions to Chat modes, and complete 10-language translations (`tr01`–`tr37`) |
| `dd13cebdd5` | `[GUI]` | Add `Schedule` info popover (`tr38`), default archived chat search with 7-day expiry, and unboxed animated duotone mode icons (`ModeDuotoneIcon.tsx`) |
| `bd0655bb92` | `[GUI]` | Fix French no-break punctuation (`fr.json:s9215`), German formal `Sie` strings (`gtui-de.json`), and 4 updated source-contract tests for a 100% green `npm test` |

---

## 1. Summary & Commit Log on `owner/app`

All changes were implemented cleanly on `owner/app` with **zero** new server runtime npm dependencies and without mutating `%LOCALAPPDATA%\Strata`, `%APPDATA%\Strata`, or `Documents\Strata`.

| Commit | Area | Summary & Files Touched |
| --- | --- | --- |
| `c67ac5924` | `[GUI]` | Recognize local `Inkling-2-Mini-SQv2-20.strata` and dropped-in weight files on disk (`terminal/setup.py`, `terminal/tools/strata_mcp.py`, `terminal/tools/test_strata_mcp.py`, `app/host/server/store.mjs`, `app/host/server/native-control.mjs`, `app/host/src/lib/native.ts`, `app/host/src/components/VersionPicker.tsx`, `app/host/src/components/NativeModels.tsx`, `app/host/tests/sqv2-recognition.test.mjs`) |
| `62064d707` | `[GUI]` | Reduce chat persistence SSD write amplification (`#7435` PR 1): skip per-checkpoint `fsync()`, defer `chats/index.json` rewrite via `indexDirty` until flush/drain, use `15s`/`30s` checkpoint debouncing for streaming (`app/host/server/chat-store.mjs`, `app/host/server/index.mjs`, `app/host/src/lib/chat-sync.ts`, `app/host/src/lib/session-persist.ts`, `app/host/src/lib/store.ts`, `app/host/tests/chat-store.test.mjs`, `app/host/tests/session-persist.test.mjs`) |
| `e7150c30f` | `[GUI]` | Isolate `<Composer>` draft state to stop full chat re-renders on keystroke, remove duplicate `height = 'auto'` forced reflows with `@supports (field-sizing: content)` + single-rAF non-collapsing fallback, and preserve native `Ctrl+Z`/`Cmd+Z` undo (`#5245`, `#7390`) (`app/host/src/screens/Chat.tsx`, `app/host/src/lib/commands.ts`, `app/host/src/styles/app.css`, `app/host/tests/composer-perf.test.mjs`) |
| `d74ec5206` | `[GUI]` | Stop Strata host & Control child processes before Windows NSIS update extraction (`#7396`) (`app/desktop/src-tauri/nsis/installer.nsi`, `app/desktop/src-tauri/src/main.rs`, `app/desktop/src-tauri/src/updater.rs`) |
| `a90de49ff` | `[GUI]` | Fix `continuable` helper resume & snapshot replay guard (`#7456`, `#6516`, `#7196`), skill delete API & modal (`#7209`), interactive `/goal` user questions (`#7265`), Docker `host.docker.internal` `/v1/*` access with Serving API key (`#7425`), updated port copy (`#7244`), pre-existing `app.css` audit tokens + `#7069`, `#7276`, `#7254` (`app/host/server/agent/agent-bridge.mjs`, `app/host/server/index.mjs`, `app/host/server/request-guard.mjs`, `app/host/server/skill-files.mjs`, `app/host/src/components/GoalBar.tsx`, `app/host/src/components/SubagentRow.tsx`, `app/host/src/lib/store.ts`, `app/host/src/locales/en.json`, `app/host/src/screens/Serving.tsx`, `app/host/src/screens/Skills.tsx`, `app/host/src/styles/app.css`, + 5 test files) |
| `ca245320d` | `[GUI]` | Simplify sidebar/toolbar/settings disclosures, live `/api/agent/status` & About Harness version, clearer mode labels (`Chat only`, `Ask first`, `Read only`, `Auto`), `Chat only` fast path, `tool-skill` omission when 0 skills enabled, default compaction `reasoningEffort: 'none'` (`#7385`), `agent.forget(id)` on chat delete (`ChatToolbar.tsx`, `TaskTree.tsx`, `Sidebar.tsx`, `ContextPanel.tsx`, `SettingsUpdates.tsx`, `Settings.tsx`, `ComposerControls.tsx`, `ChatDefaultsSetting.tsx`, `NativeModels.tsx`, `types.ts`, `store.ts`, `server/index.mjs`, `strata-context.mjs`, `preset.mjs`, `profile.mjs`, `tests/agent-kv-prefix.test.mjs`) |
| `883743e12` | `[GUI]` | Sync & translate new UI strings (`s9162`–`s9186`) and updated `portReservedBody` across all 10 locales (`en`, `zh`, `ja`, `de`, `fr`, `es`, `ru`, `pt`, `ko`, `he`) |
| `3528b4fe5` | `[GUI]` | Resolve 6 test-compatibility regressions caught by full `npm test` (`Chat.tsx`, `SettingsUpdates.tsx`, `NativeModels.tsx`, `ComposerControls.tsx`, `Serving.tsx`, `store.ts` discrete flush vs streaming debounce, `s9187`–`s9189` in 10 locales) |
| `f78708934` | `[GUI]` | Default `ComposerControls` fallback mode to `chatDefaults.mode` (`Ask first`) when no session is open yet (`app/host/src/components/ComposerControls.tsx`) |
| `18c62f1d0` | `[GUI]` | Wire `Set up & load` for unregistered `On disk` models through `local_files_path` -> `gguf_dir` so local `.strata`/`.gguf` setup does not trigger a full re-download (`app/host/server/native-control.mjs`, `app/host/src/lib/native.ts`, `app/host/tests/sqv2-recognition.test.mjs`) |

---

## 2. `Inkling-2-Mini-SQv2-20.strata` Recognition Fix & Live RTX 5070 + Harness Results

### Root Causes & Fixes
1. **Models directory & weight detection:** `pickModelsDirectory` (`app/host/server/store.mjs`) used `hasGguF` which only checked `.gguf` and missed `.strata`; updated to `hasWeights` checking `.gguf` and `.strata`.
2. **UI & MCP on-disk detection:** `terminal/tools/strata_mcp.py`, `terminal/setup.py`, and `markLocalFilesOnDisk` (`app/host/server/native-control.mjs`) did not surface `Inkling-2-Mini-SQv2-20.strata` (`19,374,768,128` B) and `Inkling-2-Mini-Vision-v2.strata` (`636,551,168` B) + `dflash2.safetensors` (`551,600,700` B) when present in `Models/inkling-2-mini` without a prior install config. Added size-pinned discovery surfacing **`On disk`** badge in `VersionPicker.tsx`, **`Model files on disk`** / **`Set up & load`** in `NativeModels.tsx`.
3. **In-place setup wiring (`18c62f1d0`):** Live browser testing caught that clicking **`Set up & load`** on an unregistered `On disk` model previously omitted `gguf_dir`, causing `strata_install` to start a 19.4 GB download instead of registering the local `.strata` file. Fixed `markLocalFilesOnDisk` to record `local_files_path` and `installArgs` to automatically supply `gguf_dir: size.local_files_path`.

### Observed Live Sandboxed Results (RTX 5070, `http://127.0.0.1:18791`)
- **Direct `Set up & load` on `Inkling-2-Mini -> SQ-20` (post-`18c62f1d0`):**
  - Initial UI state: badge `On disk` (`Needs 19 GB of memory`), status `Model files on disk · 0.6 GB extra download`, button `Set up & load`.
  - After clicking `Set up & load`: `POST /api/native/plan` returned HTTP `200` with `download_gb: 0`, `partly_downloaded: true`, `disk_needed_gb: 8`, and `--gguf-dir C:\...\sandbox\data\Models\inkling-2-mini\Inkling-2-Mini-SQv2-20.strata`.
  - Setup registered `SQ-20` as `Downloaded`; clicking `Load model` loaded onto **NVIDIA GeForce RTX 5070** (`Ready`, free VRAM moved from `11 GB` to `1 GB free of 11.9 GB`, free RAM `50.4 GB` to `32.1 GB`).
  - `Unload` cleanly released the model back to `Load model`, restoring `11.1 GB free of 11.9 GB` VRAM and `50.5 GB free of 63.1 GB` RAM.
- **Live Inference (`Chat only` fast path):**
  - Mode `Chat only` (`PONG` prompt) generated `"OK"` (post-`18c62f1d0`) and `"PONG"` (pre-`18c62f1d0`) at **`27 tok/s · last reply`** with **`0` Harness warning notices**.
- **Live Harness Tool Turn (`Ask first`):**
  - Verified on `http://127.0.0.1:18791` (pre-`18c62f1d0`): generated at **`27 tok/s`**, executed read-only command & file search tools (`Work log · 12`, `Ran a command, searched a search`), and rendered tool summaries cleanly.
  - Note: in that test run, the sandbox profile's existing persisted chat workspace pointed to `C:\Users\AI-Server\Documents\Strata\Workspace` rather than `owner\sandbox\workspace`, so `README.txt` was absent in the listed folder; `Ask first` correctly permitted read-only inspection without prompting.
- **Settings -> About & Skills in Live Sandboxed Host:**
  - `Settings -> About` displayed exact version string: `Strata v0.2.23 · Engine 0.1.67 · Harness 0.2.1-alpha.3`.
  - `Skills`: created `"Temp Check"`, opened `Delete skill?` confirmation dialog citing `skills-removed`, and deleted cleanly.
  - **0 uncaught JS console errors** observed across both live runs.

---

## 3. Feature & Bug Triage Matrix (vs `STRATA_HARNESS_UI_HANDOFF.md`)

| Item | Status | Notes |
| --- | --- | --- |
| **SQv2-20.strata recognition + setup** | **Done** | Recognized on disk, wires `--gguf-dir` on `Set up & load`, verified live on RTX 5070 |
| **BUG-1 (`#7435` PR 1)** | **Done** | 15s/30s streaming debounce, deferred `index.json` writes, non-`fsync` checkpoints, immediate flush for discrete actions (`patchSession(..., false)`). PR 2 (SQLite/JSONL/blobs) deferred |
| **BUG-2 (`#5245`, `#7390`)** | **Done** | Isolated `<Composer>`, removed duplicate `height = 'auto'` reflows, preserved native `Ctrl+Z` undo |
| **BUG-3 (`#7396`)** | **Done** | NSIS `StrataStopOwnProcesses` + Rust `stop_host` before installer launch |
| **BUG-4 (`#7414`)** | **Deferred** | Overlaps open PR `#7453` (`zhangkom`) — left to avoid duplicating contributor work |
| **BUG-5 (`#7456`, `#7196`, `#6516`)** | **Done** | Re-attach `session/follow` & reset `ChildProjector` on `continuable` resume; translated log modal + browser-mode inline notice |
| **BUG-6 (`#7209`)** | **Done** | `DELETE /api/skills/:id`, `archiveSkillFolder` (`skills-removed`), bundled guard, Trash button & confirmation dialog in `Skills.tsx` |
| **BUG-7 (`#7265`)** | **Done** | Interactive `/goal` runs route `user-questions/request` to `QuestionCard`; `GoalBar` displays `Waiting for your answer` |
| **BUG-8 (`#7425`, `#7426`, `#7063`)** | **Done (PR `#7425`)** | Allow `host.docker.internal` / `*.docker.internal` on `/v1/*` with Serving API key or `STRATA_ALLOW_DOCKER_HOST=1` + Docker note in `Serving.tsx`; `/api/*` remains loopback-only (`terminal/serve/web` `#7063` not modified) |
| **BUG-9 (`#7053`)** | **Deferred** | Control/host structured progress `{ key, values }` localization requires coordinated `strata_control` + host protocol change |
| **BUG-10 (`#7244`)** | **Done (Copy)** / **`[Confirm with owner]` (Port)** | Updated `portReservedBody` & busy-port copy across all 10 locales to state chats stay safe on disk; preserved `PREFERRED_PORT = 47831` pinned by `tests/port-reserved-7244.test.mjs` |
| **BUG-11 (`#7058`, `#5380`)** | **Deferred** | V100 capability matrix / dual-GPU `GpuRoles` headroom alignment not touched in this pass |
| **BUG-12 (`#7069`, `#7276`, `#7184`, `#7254`, `#7277`)** | **Mostly Done** | Fixed all 7 pre-existing `app.css` audit errors + `#7069`, `#7276`, `#7254` (`#7184` already present in `tool-cards.ts`; `.enginechip__dot` `#7277` untouched) |
| **UI-1..UI-4 & H-1, H-4** | **Done (Core)** | Empty Subagents hidden; empty Tasks collapsed; single-workspace Chats flattened; live `/api/agent/status`; About Harness version; mode labels (`Chat only`, `Ask first`, `Read only`, `Auto`) + fast path; `Token limit` disclosure; `Connect an API model` link; Settings `Advanced` disclosures; `tool-skill` omitted when 0 enabled skills (`STRATA_AGENT_ALL_TOOLS=1` override); default compaction `reasoningEffort: 'none'` (`STRATA_COMPACTION_REASONING=on` override); `agent.forget(id)` on chat delete. Owner-declined items strictly untouched (`More`, `PANELS`, `Tuning`, no Settings search, no CPU/GPU temp, no extra nav icon). Deferred: full H-2/UI-5 turn file checkpoints + inline diff UI, H-3 OS sandbox rewrite, H-5 DSH monkey-patch removal / Stage 2 RFC, collapsing `NativeModels` Expert controls into `<details>` |
| **10-Locale Sync** | **Done** | Updated `portReservedBody` + `s9162`–`s9189` across all 10 locales |

---

## 4. Visual GUI Audit Summary (`preview:ui` at `http://localhost:5272`)

Audited via headless Chromium browser subagent across **Light & Dark themes** and **1440x900 desktop / 390x844 mobile** viewports:
- **Chat:** Flattened `Chats` list under single workspace, collapsed empty `Tasks`, hidden empty Subagents toolbar button, native `Ctrl+Z` composer undo restored `"Undo check text"` cleanly, mode menu showed all 4 humanized options + hints, Reasoning menu kept `Token limit` collapsed by default and expandable on click.
  - Caught initial-landing fallback bug where `#/chat` with no open session displayed `Chat only` instead of `Ask first`; fixed in `f78708934` and re-verified on `http://127.0.0.1:18791`.
- **Models & Settings:** `Connect an API model` card routed to `Settings -> Models`; all 7 Settings tabs (`Appearance`, `Models`, `Context and memory`, `Tools`, `Storage`, `Engine`, `About`) kept exact order; `Advanced` disclosures toggled cleanly.
- **Themes, Responsive & Console:** Clean wrapping/contrast at 1440px and 390px in both Dark and Light themes; **0 uncaught JS console errors**.

---

## 5. Verification Matrix (Strictly Observed Results)

### Passed After Final Code Commit (`18c62f1d0`)
- **`python scripts/fr_sync.py check`** (`app/host`): exit `0` — `French catalogs complete`.
- **`npm.cmd run audit`** (`app/host`): exit `0` — `ui audit: clean` (all tokens, 5/5 motion tokens, kit copy sync, keyframes, materials, elevation, capsules, 49/56 icons, no native `<select>`, CSS classes).
- **`npm.cmd run typecheck`** (`app/host`): exit `0` (`tsc --noEmit`).
- **`npm.cmd run build`** (`app/host`): exit `0` (`vite build`, 551 modules).
- **Full `npm.cmd test`** (`app/host`, `node scripts/test.mjs`): exit `0` — **2439 tests | 2291 passed | 0 failed | 148 skipped** (skipped tests require `STRATA_HARNESS_DIR`, `STRATA_TEST_BROWSER`, or `STRATA_TEST_PI_AI_DIR`).
- **Live Sandboxed GUI (`http://127.0.0.1:18791`)**: Verified direct `Set up & load` on `Inkling-2-Mini-SQv2-20.strata` (`download_gb: 0` plan, `--gguf-dir`), RTX 5070 `Load model` -> `Ready`, `Chat only` generation (`"OK"`, `27 tok/s`), `Unload` freeing VRAM (`11.1 GB free of 11.9 GB`), and `0` uncaught JS console errors.

### Passed Earlier on `owner/app` (Unchanged Areas Since Their Commit)
- **`npm.cmd run contrast` / `measure` / `luminance`** (against `http://localhost:5272` on `3528b4fe5`; UI tokens/CSS unchanged in `f78708934` and `18c62f1d0`):
  - `contrast`: PASS (all Light & Dark WCAG AA pairings).
  - `measure`: PASS (`10px`, `16px`, `22px` normal & focus: 46–68 chars/line).
  - `luminance`: PASS (all 9 screens `ok`).
- **`python terminal/tools/test_strata_mcp.py`** (on `f78708934`; Python untouched afterwards): **59 tests | 57 passed | 0 failed | 2 skipped** (`Ran 59 tests in 41.440s`).
- **Real Harness Integration Batch 1** (`STRATA_HARNESS_DIR=C:\Users\AI-Server\AppData\Local\Programs\Strata\harness`, 6 files: `agent-kv-prefix`, `agent-skills`, `agent-tools`, `agent-tools-settings`, `agent-bridge`, `agent-subagents`, on `3528b4fe5`): **55 tests | 54 passed | 0 failed | 1 skipped** (`STRATA_TEST_BROWSER`).

### Failed (Pre-Existing / Environment-Specific)
- **Rust Tauri `cargo test`** (`app/desktop/src-tauri` with `TAURI_CONFIG='{"bundle":{"resources":[]}}'`, on `f78708934`): **56 tests | 55 passed | 1 failed** — all 7 `updater::tests` (including `#7396` `nsis_install_section_stops_own_processes_before_extract`) passed; 1 pre-existing unrelated failure in `desktoplog::tests::logs_are_pruned_and_saved_into_one_file` at `src\desktoplog.rs:572`.
- **Real Harness Integration Batch 2** (`STRATA_HARNESS_DIR` set, 12 files on `3528b4fe5`): **93 tests | 91 passed | 2 failed**:
  - `tests/agent-compaction.test.mjs:45` (`a long chat on a small window compacts before it overflows`) — confirmed still fails with `STRATA_COMPACTION_REASONING=on`.
  - `tests/agent-working-memory.test.mjs:176` (`the packaged Harness recalls work across restarts and requires a fresh Read after a stale edit`) — pre-existing failure (working-memory plugin untouched).

### Not Run / Skipped
- Full remaining `tests/agent-*.test.mjs` files under `STRATA_HARNESS_DIR` beyond the 18 files in Batches 1–2 (they run their unit assertions in `npm.cmd test`, while their live-Harness cases are included in the 148 skipped tests).
- Live OS-native desktop shell window (`sandbox.cmd npm run dev` in `app/desktop`) and full NSIS installer build (tested via Chromium + `cargo test`, not full MSI/NSIS packaging).
- Multi-language screenshot capture (`node scripts/language-shots.mjs`).

---

## 6. Deferred Items (`[Confirm with owner]`)

1. Change default app port away from `47831` (`#7244`, e.g., `17831`/`27831`) for fresh installs (updating `tests/port-reserved-7244.test.mjs` assertion `PREFERRED_PORT = 47831`).
2. `NativeModels.tsx`: collapse Expert controls (`KV`, `Low-RAM`, `Layer split`, `GPU roles`, `Drafter`) inside `"Advanced run settings"` disclosure without breaking `ui-r3` / `models-installed-pending` assertions.
3. Optional header polish: `CPU/GPU temp` readout in `ChatToolbar` (`#7270`), `i-settings` icon in `.nav__bottom`, Settings search bar.
4. Structural follow-ups: **BUG-1 PR 2** (`node:sqlite` WAL / JSONL chat journal + external media blobs), **BUG-4 (`#7414`)** via PR `#7453`, **BUG-9 (`#7053`)** Control progress localization, **BUG-11 (`#7058`/`#5380`)** V100 / dual-GPU fit alignment, **PR H-2 / UI-5** checkpoints & turn undo, **PR H-3** OS command sandbox, and **PR H-5** Stage 1/2 Harness refactor.

---

## 7. UX, Navigation & Auto-Settings Pass (`owner/app`)

Implemented across commits `2009e4d0e` through `f930e34d3`:

| Area | Commit | Summary |
| --- | --- | --- |
| **Models Picker Layout** | `2009e4d0e` | Placed `FamilySwitch` (`Model`) directly above `VersionPicker` inside `.native-choice`; full-width `.family-trigger` dropdown styled with kit tokens |
| **Sidebar, Icons & Title** | `55413488a` | Moved app + engine version (`formatWindowTitle`) into document title and Tauri main window title (`POST /api/shell/title`); removed redundant `Models` nav link (active state moves to `.enginechip`); collapsed secondary nav links (`Skills`, `Monitor`, `Serving`) uniformly behind `More` when height `< 760px` or sidebar collapsed and showed all three directly above `min-height: 760px` expanded; replaced footer light/dark toggle with Settings shortcut button (`i-settings`, moving theme switch inside `More`); enlarged `i-skills` puzzle tabs and simplified `i-models` to the triangular node network |
| **Chat UX Polish** | `b2b519657` | Made deliverable filenames and folder names clickable links (`FileCard` `.fcard__link` -> `openInApp`, `FilesSummary` `.fsum__link` -> `openFolder`) matching `Open`; added `.photo-lightbox` centered `<Dialog wide>` preview on clicking attached `.chat-photo__btn` thumbnails (`ChatPhotos.tsx`); added 4th hardware telemetry chip (`CPU / GPU / VRAM / RAM` + `System load` popover, `TelemetryPopover.tsx`); added `.jumplatest--prompt` (`Jump to your last prompt`) beside `.jumplatest` using `i-arrow-up` (`Chat.tsx`) |
| **Opt-In Auto Settings** | `d3a4d9e20`, `6b3d5dab8` | Added four opt-in switches (all default `false`): `Auto-run Strata at startup` (`shell-prefs.mjs`, `POST /shell/autostart`, OS login helpers in `shell.rs`), `Check for updates automatically` (daily 24h quiet startup check in `App.tsx`), `Auto-load last used model` (`native-control.mjs` `lastLoaded` + `/api/native/auto-load`), and `Auto-generate short chat titles` (`server/chat-title.mjs` + `POST /api/chat/title` + first-turn hook in `store.ts`) |
| **10-Locale Sync** | `942119656` | Added keys `s9190`–`s9202` across all 10 locale catalogs (`en`, `zh`, `ja`, `de`, `fr`, `es`, `ru`, `pt`, `ko`, `he`) |
| **UI Probe Scripts** | `f930e34d3` | Updated `scripts/contrast.mjs` and `scripts/luminance.mjs` dark-theme switch helper to open `More` when the standalone footer toggle is absent |

### Verification Results (Section 7)

- **`python scripts/fr_sync.py check`** (`app/host`): exit `0` — `French catalogs complete`.
- **`npm.cmd run audit`** (`app/host`): exit `0` — `ui audit: clean` (50 icons across 57-symbol sprite, 5/5 motion tokens, kit copy synced).
- **`npm.cmd run typecheck`** & **`npm.cmd run build`** (`app/host`): exit `0` (`vite build`, 551 modules).
- **Full `npm.cmd test`** (`app/host`, commit `6b3d5dab8`): exit `0` — **2446 tests | 2298 passed | 0 failed | 148 skipped** (Harness/browser/pi-ai suites skipped when env vars unset).
- **Rust `cargo test -- --test-threads=1`** (`app/desktop/src-tauri`, `TAURI_CONFIG='{"bundle":{"resources":[]}}'`, commit `942119656`, no Rust changes afterward): exit `0` — **57 passed | 0 failed** (parallel run hit pre-existing `desktoplog::tests::logs_are_pruned_and_saved_into_one_file` shared-env race once).
- **UI Preview Probes (`http://localhost:5272`, commit `f930e34d3`)**:
  - `contrast`: PASS across all Light & Dark WCAG AA text, focus-ring (`5.90` vs `3.0`), border, and hover checks.
  - `measure`: PASS (`10px`, `16px`, `22px` normal & focus: 46–68 chars/line).
  - `luminance`: PASS across all 9 routes (`launch`, `chat`, `models`, `serving`, `monitor`, `tuning`, `workspace`, `skills`, `settings`).
- **Browser Visual Audit (`preview:ui` `http://localhost:5272`)**: Verified window title (`Strata v0.1.0 · Engine 0.1.55`), `1440×900` vs `1440×680` uniform `More` collapse, Dark/Light theme switch inside `More`, redesigned `i-skills`/`i-models` icons, `Model` above `Version`, all 4 settings default `false`, and `390×844` zero horizontal overflow.
- **Live Sandboxed RTX 5070 + `SQ-20` Run (`http://127.0.0.1:18791`)**: Loaded `Inkling-2-Mini SQ-20` (`Ready`, `29 tok/s`), verified `.photo-lightbox` image preview pre-send and post-send, verified opt-in auto-generated short title (`"KV-cache quantization explanation"`), verified live 4th telemetry chip (`CPU 19% · GPU 2% · VRAM 10.8/12 GB · RAM 32.3/63 GB` + `System load` popover), verified `.jumplatest--prompt` / `.jumplatest` scrolling, toggled setting back OFF, and unloaded cleanly. Note: clickable deliverable filename (`FileCard` `.fcard__link`) is covered by `tests/chat-ux-polish.test.mjs`, as the live KV-cache chat produced prose rather than a file deliverable.

## 8. 5-Phase Liquid Glass & UI/UX Overhaul (`owner/app`)

Completed and verified across commits `396946a54` through `12885eebd` on local branch `owner/app` (preserving Anron duotone SVG sprite icons and `GT Walsheim Pro` + monospace typography):

- **Phase 1 — Foundation, Chrome & Liquid Material System (`396946a54`, `791790d81`, `6cc49999f`, `12885eebd`)**:
  - Fixed `.st-btn` cascade and dark hover bug; unified 4 liquid button tiers and 7/7 capsule segmented tabs; restored Liquid Glass blur, inner specular highlight, and hairline treatments across menus, popovers, slashmenu, composer, and sticky headers while keeping overlay menus (`slashmenu`, mobile `nav` drawer) opaque to prevent background bleed-through.
  - Fixed toast stacking (`--layer-toast`) positioned top-right clear of composer (`top: 68px; right: 20px`), adaptive dialog `max-height`, and WCAG AA focus rings (`--st-focus: var(--st-accent-text)` in Light mode, `--st-focus: var(--st-accent)` in Dark mode).
  - Fixed `FloatingMenu`/`Popover` scroll + resize tracking and focus preservation, `More` menu placement, `CommandPalette` search icon + active `scrollIntoView`, collapsed-rail `Tasks` icon (`Sidebar.tsx` + `TaskTree.tsx`), and `Settings` active state.
- **Phase 2 — Chat, Composer & Multi-Turn Ergonomics (`b096c09f6`, `0cab36fb6`)**:
  - Added calm centered hero (`"Hello, I’m Strata."`) with 4 starter chips and toggleable `Activity` heatmap/chart panel using emerald accents (`UsageDashboard.tsx`).
  - Normalized 36px `Send`/`Stop` sizing, moved `+` leftmost in composer, placed `Tools` after Thinking without silently forcing `bypass`, removed duplicate key listener, hid `FolderChip` in `Chat only` mode, unified `composer-attachments` pill chips, and placed `#composer-dictation-slot` above composer.
  - Restyled conversation canvas (neutral-tinted user bubble, borderless assistant prose, inline `Copy`/`Ask again`, and outside-menu `response-stats` across all assistant turns).
- **Phase 3 — Agentic Flows, Approvals, Questions, Plans & Deliverables (`0da76d0c1`, `0cab36fb6`)**:
  - Added `data-risk="high"` visual treatment on destructive shell/delete/install `ApprovalCard` prompts.
  - Quiet `QuestionCard` without autofocusing `.askq__own`, added `"Stop task"` action, and styled rounded-square multi-select checkboxes (`--check`).
  - Added `Enter`/`Escape` keyboard step editing (IME-safe via `useImeKeys`) and `"Start as goal"` clarity tooltip on `PlanCard.tsx`; deduplicated empty `EditedFiles` diffs and disabled empty `"See all"` in `Deliverables.tsx`; exposed active-tab `.artifact-tab__close`; decluttered `SubagentRow.tsx`.
- **Phase 4 — Models, Setup & Monitor (`f2db6bf89`, `0cab36fb6`)**:
  - Moved `NativePresets` (`Saved settings`) behind Expert mode, removed abrupt Expert `scrollIntoView` jump, styled `Model files` and `Connect an API model` as secondary pills, added plain-English hints to `VersionPicker.tsx` (`"Highest quality pack"`, `"Balanced quality & speed"`, etc.), and added `"{0} used · {1} free"` tooltip on `PcFitCard.tsx`.
  - Added `Overview | Detailed` segmented toggle and `"Save snapshot"` header action on `Monitor.tsx`, removed duplicate GPU temp bar, and expanded `monitor-context` full-width in Overview.
- **Phase 5 — Serving, Skills, Tasks, Settings & 10-Locale Sync (`05b4dba1d`, `0cab36fb6`)**:
  - Updated `Serving.tsx` (`Tools` `.st-toggle`, `"Connect an app"`, clickable request rows), `Skills.tsx` (empty validation hint, `"New skill"` / `"Add skill"` actions, bordered `.skill-row`, responsive mobile search), `Tasks.tsx` + `TaskEditor.tsx` (`"All tasks"` back button in `TaskDetail`, loaded-native-model AI-draft fix, `Bypass permissions` hint), `Settings.tsx` (cross-panel `"Search settings…"` filter), `SettingsStorage.tsx` (deduplicated rows), `SettingsTools.tsx` (token error text, `variant="danger"` delete, collapsible `"Safety & advanced"` disclosure), and `Shortcuts.tsx` (desktop-aware copy).
  - Synchronized 40 new localization keys (`guic83`–`guic122`) across all 10 locales (`en`, `zh`, `ja`, `de`, `fr`, `es`, `ru`, `pt`, `ko`, `he`).

### 5-Phase Verification Summary (`12885eebd` unless noted)

- **`python scripts/fr_sync.py check`**: exit `0` (`French catalogs complete`).
- **`npm.cmd run audit`**: exit `0` (`ui audit: clean`, 50 icons in 57-symbol sprite, 5/5 motion tokens, kit copy synced, 7/7 capsules).
- **`npm.cmd run typecheck`** & **`npm.cmd run build`**: exit `0` (`vite build`, 551 modules, 4.08s).
- **Full `npm.cmd test`** (`app/host`): exit `0` — **2446 tests | 2298 passed | 0 failed | 148 skipped** (Harness/browser/pi-ai suites skipped when env vars unset).
- **Rust `cargo test -- --test-threads=1`** (`app/desktop/src-tauri`, `TAURI_CONFIG='{"bundle":{"resources":[]}}'`, commit `6cc49999f`, no Rust changes afterwards): exit `0` — **57 passed | 0 failed**.
- **UI Preview Probes (`http://localhost:5272`, `12885eebd`)**:
  - `contrast.mjs`: **PASS** across all Light & Dark WCAG AA pairings (Light focus rings `5.12`, Dark focus rings `9.11–9.86`, buttons, chrome, bubbles).
  - `measure.mjs`: **PASS** (`10px`, `16px`, `22px` normal & focus: `46–68 chars/line`).
  - `luminance.mjs`: **PASS** across all 9 routes (`launch`, `chat`, `models`, `serving`, `monitor`, `tuning`, `workspace`, `skills`, `settings`).
- **Live Sandboxed RTX 5070 + `SQ-20` & Preview Visual Audit (`http://127.0.0.1:18791`)**:
  - Verified Light/Dark `390×844` & desktop responsive layouts, loaded `Inkling-2-Mini SQ-20`, ran multi-turn chats (`27.7–28.2 tok/s`), verified syntax highlighting, inline `Copy`, `Activity` heatmap, `FolderChip` visibility (`Chat only` vs `Ask first`), live `Monitor` `Overview | Detailed` + `Save snapshot`, `Settings` search filter, `Serving` + `Tasks` create/detail/delete, Dark slashmenu and mobile nav drawer without bleed-through, zero uncaught console errors, clean model unload, and clean daemon shutdown.

## 9. Liquid Glass × Unsloth Studio Enterprise Design Overhaul (`owner/app`)

Documented in `app/host/docs/LIQUID_GLASS_STUDIO_REDESIGN.md` and executed across 4 parallel Neon workers plus coordinator visual polish:

- **Material Language, Concentric Radii, Borders, Shadows & Scrollbars (`app/host/src/styles/liquid.css`, `app/host/scripts/audit-ui.mjs`)**:
  - Replaced heavy `#dee5ee` / `#2a3036` card & table borders with whisper-quiet `--st-card-edge` hairlines (`7%` light / `10%` dark ink) and top specular rims (`inset 0 1px 0 var(--st-specular-soft)`).
  - Applied concentric corner radii (`24px` `--st-r-xl` on `.composer .st-composer`, `.dialog-surface`, `.modal`, `.setupmodal__surface`; `20px` `--st-r-lg` on `.select__pop`, `.menu`, `.telepop`, `.slashmenu`, `.st-toast--toned` with `6px` padding around `14px` `--st-r-md` items).
  - Differentiated **buttons** from **value pickers**: secondary buttons use soft translucent neutral fills (`--st-btn-wash` / `--st-btn-wash-hover`) with specular top rims instead of wireframe outlines, primary buttons (including Dark-mode composer `Send`) carry crisp emerald Liquid Glass tints (`6.02:1` dark / `5.48:1` light AA contrast, `0.05` dark luminance), active Dark-mode segmented tabs lift cleanly above recessed tracks, and value pickers (`.select__trigger`, `.family-trigger`, `.version-trigger`) carry `--st-picker-edge`.
  - Fixed Chromium Windows native scrollbar stepper arrows (`▲`/`▼`) across Light & Dark modes (`scrollbar-width: unset !important; scrollbar-color: unset !important` under `@supports selector(::-webkit-scrollbar)` + `::-webkit-scrollbar-button { display: none }`), leaving sleek `6px` pill thumbs and a bottom edge fade on `.nav__scroll`.
- **Fluid Chat Animations & Progressive Information Hierarchy (`Chat.tsx`, `UsageDashboard.tsx`, `ReasoningBlock.tsx`, `liquid.css`)**:
  - Replaced the `7×15px` step-blinking block `.caret` with a `2px × 1.1em` rounded emerald capsule caret (`st-blink` `var(--st-ease-in-out)`), emerald `.typing` dots, and frosted Liquid Glass `.jumplatest` floating scroll pills (`backdrop-filter: var(--st-material-thin)`).
  - Applied Unsloth Studio-inspired `--st-trace-ink` hierarchy to `ReasoningBlock` (`.rz`), `ActivityLine` (`.act`), and `activity-history` (`Work log`, now collapsed by default during streaming so answers stay anchored), paired with a compact `.live-status` pill, `24px` `.telemetry` whisper bar, actionable `"Models"` button on the no-model hint, and rounded glass `.first-chat-starter` tiles with circular `.first-chat-starter__icon` discs.
- **Calm Error Hygiene & Enterprise Screen Fluency (`App.tsx`, `ui.tsx`, `store.ts`, `Models.tsx`, `NativeModels.tsx`, `Serving.tsx`, `Skills.tsx`, `tests/liquid-studio-overhaul.test.mjs`)**:
  - Added an `1800ms` grace window on `ConnectionBar` (`connecting` state) to eliminate startup/reconnect banner flashes while keeping `offline` immediate; deduplicated identical active toasts in `pushToast` (`store.ts`); upgraded `ErrorNotice` (`ui.tsx`) with 1-click `Copy` inside `Details` and optional `onDismiss`; replaced the `!hardware` red alert in `Models.tsx` with a calm `.status-notice` card; unwrapped `"Connect an API model"` in `NativeModels.tsx` into a clean `.native-api-link` ghost row and wired `onDismiss` across transient screen errors.
- **Verification**:
  - `python scripts/fr_sync.py check`: exit `0`.
  - `npm.cmd run audit`, `npm.cmd run typecheck`, `npm.cmd run build`: exit `0` (`ui audit: clean`).
  - `npm.cmd test`: exit `0` — **2452 tests | 2304 passed | 0 failed | 148 skipped** (includes 6/6 in `tests/liquid-studio-overhaul.test.mjs`).
  - `contrast.mjs` (**PASS**, Light focus `5.12–5.35`, Dark focus `9.11–9.86`, Light primary `5.48`/`5.08`, Dark primary `6.02`), `measure.mjs` (**6/6 PASS**, `46–68 chars/line`), `luminance.mjs` (**9/9 routes `ok`**, zero nested glass).
  - Visually verified on `preview:ui` (`1440×900` Light/Dark + `390×844` mobile) and live sandboxed RTX 5070 + `Inkling-2-Mini` `SQ-20` (`http://127.0.0.1:18791`: `27.3–27.6 tok/s`, live capsule `.caret`, collapsed `Work log`, frosted `.jumplatest`, Dark `Settings`/sidebar scrollbars with zero `▲`/`▼` arrows, clean `Unload`, `0` uncaught JS console errors).

## 10. True Architectural Liquid Glass, Layered Palette, Reasoning & Studio Code Pass (`owner/app`)

- **True Architectural Glassmorphism & Inset Stage (`app/host/src/styles/liquid.css`, `app/host/src/screens/Chat.tsx`, `app/host/scripts/audit-ui.mjs`)**:
  - Upgraded `body`'s fixed ambient depth mesh (`22%` emerald, `15%` sky, `9%` indigo pools in Light; `18%` emerald, `13%` sapphire, `9%` indigo over `#070a0e` obsidian in Dark) paired with a `52%`/`48%` frosted `.nav` sidebar (`saturate(205%) blur(44px)`) and a desktop `20px` rounded inset `.main` stage (`#fafbfd` Light / `#0d1218` Dark) so the sidebar visibly refracts ambient light like ChatGPT Desktop / macOS Liquid Glass.
  - Restructured `.chatcol` so `.main__body.chat` runs full height underneath both the floating frosted `.chat-toolbar` (top) and the floating frosted `.composer .st-composer` + `.folderchip` capsules (bottom), dynamically tracking composer height via `ResizeObserver` (`--st-composer-clearance`) and applying a bottom `mask-image` dissolve so messages and dark code blocks visibly refract through both glass bars without ever overlapping `.telemetry`.
  - Upgraded `.dialog-surface` (Settings & modals), `.modal` (`⌘K`), `.slashmenu`, `.select__pop`, `.menu`, `.telepop`, `.quote-selection`, and compact slide-over `.nav` to translucent frosted glass (`74%–78%` tint + `backdrop-filter` + specular rims) while maintaining **zero nested `backdrop-filter`** (`luminance.mjs`).
- **Colour Hierarchy & Chat Choreography (`liquid.css`)**:
  - Refined 4-plane Light (`#eef2f7` → frosted `.nav` → `#fafbfd` stage → `#ffffff` cards) and Dark (`#070a0e` → smoked `.nav` → `#0d1218` stage → `#141b23` cards) palettes, deep slate/cool-white 4-tier ink contrast, emerald glass primary CTAs (`6.14:1` Light / `6.47:1` Dark AA contrast), sculpted user bubbles, compact inline `Work log` capsule, smooth `st-stream-in` streaming block entrance, and haloed emerald capsule `.caret`.
- **Interactive Glass Reasoning & Studio Code Blocks (`ReasoningBlock.tsx`, `Markdown.tsx`, `SyntaxCode.tsx`, `CopyBtn.tsx`, `code-language.ts`)**:
  - Upgraded `ReasoningBlock` with a frosted/tinted summary pill, live ticking elapsed timer badge (`.rz__time`) + icon pulse & label shimmer while thinking, and a rounded glass disclosure panel (`.rz__panel`) with paragraph splitting, top/bottom scroll-edge masks, and floating glass `Jump to latest` pill.
  - Upgraded fenced code blocks (`CodeFenceBlock` in `Markdown.tsx`) with an elevated `#0d1117` / `#090d13` obsidian glass panel, sticky header bar, human-readable language badge (`Python`, `TypeScript`, `Shell`, etc.) + emerald dot + line count, per-block **Wrap lines** toggle, automatic subtle line-number gutter on `≥ 6`-line snippets, labelled **Copy code / Copied** capsule (`CopyBtn` `showLabel`), and a 10-token Studio syntax palette.
- **Verification**:
  - `npm.cmd run audit`, `npm.cmd run typecheck`, `npm.cmd run build`: exit `0` (`ui audit: clean`, 23 approved materials, 31 floating surfaces).
  - `npm.cmd test`: exit `0` — **2453 tests | 2305 passed | 0 failed | 148 skipped**.
  - `luminance.mjs` (**9/9 routes `ok`**, zero nested glass) & `contrast.mjs` (**100% WCAG AA PASS** across Light & Dark).
  - Live browser & `Inkling-2-Mini` `SQ-20` streaming verification on `http://127.0.0.1:18791` across Light & Dark modes (`0` console/page errors).

## 11. Preview Sidebar & Work Log Studio Overhaul (`owner/app`)

- **Work Log Phase Coalescing & Studio Timeline (`app/host/src/lib/work-log.ts`, `app/host/src/lib/store.ts`, `app/host/src/screens/Chat.tsx`, `app/host/src/styles/liquid.css`)**:
  - Added `isProgressiveActivityUpdate` and `summarizeWorkLog` (`work-log.ts`) plus streaming status coalescing in `store.ts` so repetitive progressive frames (such as 15+ `"Thinking... N tokens"` updates) collapse into a single timed step (`Thought · 578 tokens · 24s`) for both live streams and previously saved sessions.
  - Upgraded `<details className="activity-history">` with an interactive glass-tinted capsule summary (`Work log · N steps · Xs`) and a smooth `::details-content` vertical Studio timeline (`.worklog-list`, `.worklog-step`, semantic tinted step badges, monospace detail/token pills, and tabular per-step durations).
- **Preview Sidebar Overhaul (`app/host/src/components/ArtifactPanel.tsx`, `ChatToolbar.tsx`, `PreviewResizeHandle.tsx`, `CopyBtn.tsx`, `Chat.tsx`, `liquid.css`)**:
  - Replaced the disjointed DOM portal actions with a self-explanatory `.artifact-subbar` directly above the preview canvas featuring a kind badge (`HTML`, `Markdown`, language name, `Table`, `Image`, `PDF`, `Website`), contextual detail (`Live preview`, line/row count, zoom mode, or hostname), `Preview | Code` toggle for HTML (`srcDoc` and local HTML deliverables), `Read | Source` toggle for Markdown, `Fit | 100%` zoom for images, line-wrap toggle (`st-code__wrap`), full-bleed `.st-code--panel` syntax highlighting, and labelled `Copy / Copied` capsule.
  - Resolved conflicting `.artifact-tabs` CSS rules into clean Studio pill tabs, added a labelled `.chat-preview-toggle` (`Preview N`) header badge when the sidebar is collapsed, lowered the desktop inline split threshold from `1120px` to `840px`, kept `.chat-toolbar` floating across split-screen mode so opening/closing Preview causes zero transcript jump, added a centered `.preview-resize-handle__grip`, and tracked zoom-aware `--st-under-composer` height so wrapped 2-line `.telemetry` rows never overlap scrolled messages.
- **Deliverable & Artifact Cards (`app/host/src/components/Deliverables.tsx`, `ArtifactCard.tsx`, `liquid.css`)**:
  - Added one-click `.fcard__preview` (`Preview`) buttons on previewable deliverable file cards and upgraded `.artifact-card` with tinted icon tiles and a trailing `Preview` CTA pill.
- **Verification**:
  - `npm.cmd run audit`, `npm.cmd run typecheck`, `npm.cmd run build`: exit `0` (`ui audit: clean`, 24 approved materials, 33 floating surfaces).
  - `npm.cmd test` + `locale-gaps.test.mjs` + `liquid-studio-overhaul.test.mjs`: exit `0` — **2455 tests | 2307 passed | 0 failed | 148 skipped**.
  - `luminance.mjs` (**9/9 routes `ok`**, zero nested glass) & `contrast.mjs` (**100% WCAG AA PASS** across Light & Dark).
  - Live `Inkling-2-Mini` `SQ-20` verification on `http://127.0.0.1:18791` across Light & Dark modes (`0` console/page errors, clean 2-line split-screen telemetry mask).

## 12. Sidebar Motion, Softened Light Mode, Header Context Meter, Unseen Preview Cue & Tasks Polish (`owner/app`)

- **Lag-Free Sidebar Collapse & Seamless Preview Tab Chips (`app/host/src/app/Sidebar.tsx`, `app/host/src/styles/liquid.css`)**:
  - Removed `background-attachment: fixed` on `body`, switched `.nav` to `contain: layout paint; transform: translateZ(0)` with a transient `data-rail-animating="true"` compositor guard during `.nav__collapse` toggles so collapsing/expanding the left sidebar glides at 60fps without backdrop-blur lag, and pared `[data-leaving]` on `.artifact-panel` down to a clean hairline exit without leaving a semi-opaque curtain over expanded chat content.
  - Overrode `.artifact-tabs .artifact-tab__select[aria-selected='true']` background so `.artifact-tab` pills (`Markdown preview ×`, `HTML preview ×`) render as a single seamless capsule without a seam between the label and close button.
- **Softened Light Mode Palette, Light Studio Code Blocks & Blended Settings Modal (`liquid.css`)**:
  - Replaced glaring `#fafbfd` / `#ffffff` Light surfaces with a low-glare porcelain palette (`--st-bg: #e5ebf2`, `--st-stage-bg: #f0f3f7`, `--st-surface: #f7f9fc`, `--st-surface-2: #e7ecf3`; `7.05:1` primary CTA contrast) while keeping Dark mode completely unchanged.
  - Converted Light-mode `.st-code` blocks and preview source panes to a balanced light Studio editor (`--st-code-bg: #e8edf4`, `--st-code-head-bg: #dfe6ef`, light syntax tokens) and harmonized Light-mode `.dialog-surface` / `.settings-dialog` inner cards, search pill, tabs, and dropdowns so Settings blends seamlessly.
- **Squircle Checkboxes, Top-Right Context Meter & Animated Unseen Preview Icon (`TelemetryPopover.tsx`, `ChatToolbar.tsx`, `Chat.tsx`, `code-preview.ts`, `liquid.css`)**:
  - Upgraded `input[type='checkbox']:not([role='switch'])` to tactile `20×20` rounded checkboxes with animated checkmark scale-in and refined `.st-toggle` switches.
  - Added `HeaderContextMeter` (`3.5k / 131.1k` + rounded emerald/warn/danger progress bar + rich `Context length` / `Session statistics` / `System load` popover) in the top-right corner of `.chat-toolbar__conversation` and removed the bottom `.telemetry` strip from under `.st-composer`.
  - Simplified `.chat-preview-toggle` to a clean icon-only button (`[◫]`) with per-session unseen preview tracking (`allCodePreviews` + `data-unseen="true"` emerald pulse & corner dot when new previewable blocks/files arrive, clearing back to standard once opened).
- **Tasks Area Polish (`Tasks.tsx`, `TaskBoard.tsx`, `TaskEditor.tsx`, `TaskTree.tsx`, `liquid.css`)**:
  - Upgraded `.task-row` schedule items into Studio cards with clickable titles (`TaskDetail`), `.task-cadence-badge` pills, and stateful `.task-icon` tiles; added `Scheduled tasks` and `Task board` links with icons in `TaskTree`; polished 4-column `TaskBoard` lanes/cards; unwrapped JSON error payloads in `TaskBoard` `ReasonText`; and suppressed false `"Example model · sample answers."` copy when a native GPU model is ready.
- **Verification**:
  - `npm.cmd run audit` (`ui audit: clean`), `npm.cmd run typecheck`, `npm.cmd run build`: exit `0`.
  - `contrast.mjs` (**100% WCAG AA PASS** in Light & Dark) & `luminance.mjs` (**9/9 routes `ok`**, zero nested glass).
  - `npm.cmd test`: exit `0` — **2455 tests | 2307 passed | 0 failed | 148 skipped**.
  - Live `Inkling-2-Mini` `SQ-20` end-to-end verification on `http://127.0.0.1:18791` across Chat, Preview, Settings, Checkboxes, and Tasks (`Run now` + `TaskDetail` + `Task board`, `0` console/page errors).




## 13. Chat De-Greening, Unified Antigravity Thought Trace, Live `tok/s` + `ppts` Header Meter & Concentric Switches

- **Chat De-Greening (`liquid.css`)**:
  - Removed emerald tint/borders/halos from active and welcome-screen `.st-composer:focus-within` (`--st-composer-focus-halo`), `.st-msg--user .st-bubble` (neutral sculpted slate pill in Light & Dark), `.typing`, `.live-status`, `.caret`, `.st-code__dot`, `.rz`, and `.activity-history`, reserving emerald strictly for primary CTAs, active switches/checkboxes, and semantic status indicators.
- **Single-Row User Bubbles & Left-Aligned Assistant Stats (`liquid.css`)**:
  - Fixed `.st-msg--user { width: 100%; max-width: 100%; }` + `.st-msg--user .st-bubble { width: fit-content; max-width: min(78%, 560px); }` so `max-width: 78%` resolves against the full chat column instead of shrink-wrapping short single-sentence prompts onto two rows.
  - Set `.st-msg--assistant .st-msg__meta { justify-content: flex-start; gap: 10px; }` and `.st-msg--assistant .response-stats { margin-left: 0; }` so token/speed stats sit inline beside the assistant's `[Copy] [Retry] [...]` controls instead of invading the right-hand user-prompt lane.
- **Unified Antigravity-Style Inline Thought & Step Trace (`ReasoningBlock.tsx`, `work-log.ts`, `Chat.tsx`, `liquid.css`)**:
  - Added `hasMeaningfulWorkSteps` in `work-log.ts` so boilerplate lifecycle steps (`Started`, `Read your message`, `Thought`, `Wrote answer`) never spawn a redundant `Work log` disclosure on plain chat turns.
  - Folded meaningful tool/work steps (`○ N steps`) directly into `ReasoningBlock` when reasoning is present, rendering a single borderless inline row (`Thinking… · Ns ›` while live; `Thought for Ns ›` or `Thought for Ns ›  ○ N steps` when complete) with a quiet left-hairline disclosure panel.
- **Live `tok/s` + `ppts` Header Telemetry & Concentric `42×24` Switches (`TelemetryPopover.tsx`, `liquid.css`)**:
  - Extended `HeaderContextMeter` to poll `refreshNative()` every `700ms` during active generation and display live generation speed (`tok/s`) and prompt processing speed (`ppts`) alongside context usage (`23.2 tok/s · 152 ppts | 149 / 131.1k`) plus `Prompt reading` in the `Context length` popover.
  - Rebuilt `.st-toggle` as a zero-border `42×24` capsule (`inset 0 0 0 1px` ring) with an `18×18` circular knob (`top: 3px; left: 3px; translateX(18px)` when checked) so all four sides maintain an exact `3px` concentric margin at every UI zoom scale (`80%`–`125%`).
- **Verification**:
  - `npm.cmd run audit` (`ui audit: clean`), `npm.cmd run typecheck`, `npm.cmd run build`: exit `0`.
  - `contrast.mjs` (**100% WCAG AA PASS**) & `luminance.mjs` (**9/9 routes `ok`**).
  - `npm.cmd test`: exit `0` — **2455 tests | 2307 passed | 0 failed | 148 skipped**.
  - Live `Inkling-2-Mini (SQ-20)` browser verification on `http://127.0.0.1:18791` confirming single-row `"Just curious what is your name"`, zero green focus/streaming chrome, unified `Thought for 2s ›` trace, left-aligned `.response-stats`, live `tok/s · ppts` header readout, and concentric `42×24` `.st-toggle` switches (`0` console/page errors).

## 14. Antigravity-Style Markdown Hierarchy, File/Location Split Pills, Auto-Hidden `Select a folder` & Minimal Composer

- **Structured Markdown Hierarchy, Nested Step Lists & File/Location Split Coloring (`Markdown.tsx`, `Deliverables.tsx`, `liquid.css`)**:
  - Upgraded `Markdown.tsx` list parsing (`parseList`) so numbered steps (`1.`, `2.`, `3.`) containing indented sub-bullets (`  - ...`), nested ordered lists, continuation lines, and `- [x]` / `- [ ]` task checkboxes render inside a single continuous `<ol>` / `<ul>` without resetting step numbering back to `1.`.
  - Added `parseInlineFileRef` + `.md-code--file` in `Markdown.tsx` and `liquid.css` (`--st-file-*` tokens in Light & Dark modes) so inline file paths (`` `src/screens/Chat.tsx:42` ``, `` `app/host/src/styles/liquid.css` ``, and `[file](file:///...)` links) render with a language/type micro-badge (`TS`, `JS`, `{}`, `PY`, `MD`), muted slate-steel directory location (`.md-file__dir`), crisp cobalt/sky-blue filename (`.md-file__name`), and warm amber line anchor (`.md-file__loc`), while general inline code (`.md-code`) renders as an intact cool slate-indigo pill (`--st-inline-code-*`).
  - Extended split filename + directory coloring across `FileCard` (`.fcard__dir`), `EditedFiles` (`.edited__fname` + `.edited__fdir`), `ActivityLine` (`.act__fname` + `.act__fdir`), `FilesSummary`, and `.tool-summary__target`.
- **Auto-Hidden `"Select a folder"` Pill (`FolderChip.tsx`, `chat-folder.ts`, `ComposerControls.tsx`)**:
  - Persisted initial folder selection (`strata.folder.initially-chosen`) and hid `FolderChip` above the composer once a folder has been initially chosen or a conversation has messages (unless a configured folder path is missing), while adding `Select a folder` / `Project folder: {0}. Change it.` + `Use the default folder` directly inside the `+` (`Add or open`) menu.
- **Minimal Composer Bar: Bare `+` / Mic Icons, Swapped Thinking & Voice Positions & Conditional Circular `Send` (`ComposerControls.tsx`, `Chat.tsx`, `liquid.css`)**:
  - Removed button circles/outlines from `.composer-add` (`+`) and `.composer-mic` (microphone) so both sit as clean bare icons with subtle hover feedback.
  - Swapped Thinking effort (`composer-effort`) to the left beside `+` (where voice-to-text sat) and moved `DictationControl` (`composer-mic`) to the right (where Thinking effort sat).
  - Replaced the text `Send` pill with a `32×32` circular icon-only `.composer-send` (`arrow-up`) button that appears only when sendable text or attachments exist (and `.composer-stop` while streaming).
- **Verification**:
  - `npm.cmd run audit` (`ui audit: clean`), `npm.cmd run typecheck`, `npm.cmd run build`: exit `0`.
  - `contrast.mjs` (**100% WCAG AA PASS**) & `luminance.mjs` (**9/9 routes `ok`**).
  - `npm.cmd test`: **2456 tests | 2308 passed | 0 failed | 148 skipped**.
  - Live `Inkling-2-Mini (SQ-20)` Light & Dark verification on `http://127.0.0.1:18791` confirming continuous numbered step lists with nested bullets, intact `.md-code` pills, split-color `.md-code--file` badges/paths/filenames/lines, hidden `.folderchip` + `+` menu folder access, bare `+` & mic icons, swapped Thinking/mic positions, and conditional circular `Send` / `Stop` buttons (`0` console/page errors).

## 15. Subtle Stop/Send Chrome, Sidebar Update Card, Interactive File/Location Pills, Wide Chat Column & Direct Quote/Branch Actions

- **Subtle `Stop` & Balanced `Send` Buttons (`liquid.css`)**:
  - Replaced dark/black Light-mode and stark white Dark-mode `.composer-stop` fills with a calm, subtle neutral ring pill (`--st-stop-bg`, `--st-stop-edge`, `--st-stop-ink`), and softened Dark-mode `.composer-send` (`rgba(255, 255, 255, 0.14)` + specular hairline) so neither button glares or screams in either theme.
- **Celebratory Sidebar Update Card (`SidebarUpdateCard.tsx`, `agent-pause.ts`, `Sidebar.tsx`, `ChatToolbar.tsx`, `liquid.css`)**:
  - Moved the update-waiting indicator and `Pause for update` / `Resume agents` control out of the top-right chat header into a dedicated Liquid Glass `.nav-update` card in the left sidebar footer (`Update available` + version badge + `Get update` shortcut straight to `Settings -> About`, collapsing cleanly to `.nav-update-rail` when the sidebar is minimized).
- **Interactive File-Name (`Open in Sidebar`) & File-Location (`Show in Explorer`) Clicks + Step Leads (`Markdown.tsx`, `Chat.tsx`, `liquid.css`)**:
  - Turned split file pills (`src/LighthouseScene.tsx`, `styles/ocean.css`) in chat into two independent buttons: clicking `.md-file__dir--btn` (`src/`, `styles/`) opens that directory/file in File Explorer (`fileAction.open(..., 'folder')`), while clicking `.md-file__name--btn` (`LighthouseScene.tsx`, `ocean.css`) opens the file directly in the Preview Sidebar (`previewOf`, with automatic fallback to matching fenced code blocks in the reply).
  - Added `.md-step-lead` styling so standalone `Step N — …` headings written by models render with crisp semibold hierarchy above bullet lists.
- **Generous Chat Measure (`88ch`), Cohesive Older-Turn Meta Hiding & Direct `Quote` + Named `Branch` Dialog (`Chat.tsx`, `store.ts`, `ui.tsx`, `sprite.svg`, `liquid.css`)**:
  - Increased `--st-measure` to `88ch` (`112ch` / `1120px` in `Wide`, `100%` in `Full width`) so assistant replies span comfortably across the `864px` conversation column instead of wrapping narrowly at `56ch`.
  - Hid `.response-stats` (`tokens · tok/s · s`) on older assistant messages alongside `.st-msg__actions` (`opacity: 0` at rest, revealing together on hover/focus while `[data-last='true']` stays visible).
  - Replaced the `...` (`MessageMenu`) dropdown and `Continue` item with direct `Quote` (`#i-quote` added to `sprite.svg?v=2`) and `Branch from here` icons next to `Copy` and `Ask again`/`Rewind`, plus an IME-safe `BranchChatDialog` that prompts for `Chat name` (`branchFrom(messageId, customTitle)`) and opens the newly named chat window immediately.
- **Verification**:
  - `npm.cmd run audit` (`ui audit: clean`, `51/58` sprite symbols), `npm.cmd run typecheck`, `npm.cmd run build`: exit `0`.
  - `contrast.mjs` (**100% WCAG AA PASS**) & `luminance.mjs` (**9/9 routes `ok`**).
  - `npm.cmd test`: **2456 tests | 2308 passed | 0 failed | 148 skipped**.
  - Live `Inkling-2-Mini (SQ-20)` multi-turn verification on `http://127.0.0.1:18791` using a Lighthouse canvas scene prompt + multi-file `.tsx`/`.css` architecture prompt, confirming live HTML canvas preview, syntax-highlighted `LighthouseScene.tsx` & `ocean.css` sidebar tabs on click, subtle Light/Dark `Stop` button, sidebar `Update available` card, `864px` column width, hidden old-turn stats, visible `Quote` icon, and named `"Lighthouse Architecture"` chat branching (`0` console/page errors).

## 16. Seamless One-Click Update Resume & Live Sidebar Visual Browser (`ec2c65eca6`, `274e11105b`, `70eeac8a2a`)

- **One-Click Seamless Update & Automatic State Restore (`updater.rs`, `app-updater.mjs`, `native-control.mjs`, `ui-resume.ts`, `SidebarUpdateCard.tsx`)**:
  - Wired `SidebarUpdateCard` so clicking the sidebar update card checkpoints active Harness work, writes `update-resume.json` (active route, open chat ID, unsent composer drafts, scroll position, and previously loaded model + run parameters), runs the Control/App update, and automatically reloads the model, restores the exact chat/draft, and resumes paused agents on restart (`tests/seamless-update-resume.test.mjs`).
- **Headless CDP Visual Browser & Live Sidebar Stream (`visual-browser.mjs`, `visual-browser-snapshot.mjs`, `visual-browser-tools.mjs`, `visual-agent-loop.mjs`, `visual-browser-mcp.mjs`, `LiveBrowserPanel.tsx`, `browser-view.ts`)**:
  - Built a zero-dependency headless Chrome/Edge CDP visual browser MCP server (`strata-visual-browser`) with SSRF target validation (`validateBrowserTarget` blocking cloud metadata, internal Strata ports, and out-of-workspace `file://` URLs), numbered `@eN` interactive element ref snapshots, cubic Bezier cursor trajectories with click/scroll ripple telemetry, `browser_inspect_design` contrast/overflow/computed-style auditing, and live `1280×800` JPEG frame streaming into `LiveBrowserPanel.tsx` (`Desktop | Mobile` viewport toggle, URL bar, cursor overlay, and recent action log; `tests/visual-browser.test.mjs`).
- **Artifact Cards, 2D Code Scroll & Inline Stream Dot (`ArtifactCard.tsx`, `ui.tsx`, `liquid.css`)**:
  - Fixed horizontal + vertical 2D scrolling inside code blocks without clipping, refined compact `ErrorNotice` cards, and smoothed Bezier cursor interpolation in `LiveBrowserPanel.tsx`.

## 17. Full-App Visual Audit Roadmaps, Frosted Glass Headers, Sidebar Tasks & Skill/Serving Polish (`ef4e758908`, `b80ba34135`, `29a71cda48`, `849c6c15d5`, `73286687dd`, `918c906292`)

- **P0–P3 Full-App Visual Audit & Second-Pass Polish (`ef4e758908`, `b80ba34135`)**:
  - Completed two full-app visual audit passes across `Chat`, `Models`, `Monitor`, `Serving`, `Skills`, `Tasks`, `Settings`, wizards, sub-dialogs, and `390×844` responsive layouts; de-greened non-CTA controls and unified spacing/typography tokens in `liquid.css`.
- **Sidebar Hierarchy, Unified `More` Menu & Frosted Headers (`29a71cda48`, `73286687dd`, `918c906292`)**:
  - Moved `Skills`, `Serving`, and `Settings` cleanly into `More`, placed `Tasks` in the bottom sidebar rail directly above `Monitor` (defaulting `#/tasks` to the 4-lane Kanban `Board` view, with task deletion support in `tasks.mjs` and `Tasks.tsx`), made fenced-code copy icon-only, added a dedicated sidebar-stage gutter, and upgraded `.main__head` page headers to frosted Liquid Glass with subtle bar shadow.
- **Full Skill Deletion, Unified `About` Engine/Update Card & Redesigned `Context` Popover (`849c6c15d5`)**:
  - Enabled deletion of any installed skill card with confirmation, unified engine + Strata update controls in `Settings -> About`, refined `Serving` sharing toggles, and redesigned `TelemetryPopover.tsx` (`Context` dropdown) into structured metric sections.

## 18. Harness P0/P1 Upgrades, SQLite Cognitive Memory, RRF Workspace Index & Tool-Markup Recovery (`a0fb0aa89f`)

- **SQLite FTS5 Cognitive Memory (`server/cognitive-memory.mjs`, `server/agent/strata-memory-mcp.mjs`)**:
  - Added built-in `node:sqlite` WAL + FTS5 persistent cognitive memory (`memory_remember`, `memory_recall`, `memory_forget`) scoped safely per workspace/user profile with BM25 ranking, decay-aware scoring, and zero external npm packages.
- **Hybrid RRF Workspace Search Index (`server/workspace-index.mjs`)**:
  - Added incremental workspace indexing combining trigram/token lexical matching and path/symbol heuristics via Reciprocal Rank Fusion (RRF) for fast local codebase retrieval.
- **Tool-Markup Recovery, KV Prefix Stability & Context Optimizer (`llm-shape.mjs`, `context-optimizer.mjs`, `strata-edit-recovery.mjs`, `strata-working-memory.mjs`, `skill-selection.mjs`, `terminal/serve/server.py`)**:
  - Added automatic recovery when local models emit raw XML/JSON tool markup in assistant text (`terminal/serve/test_tool_markup_retry.py`), stabilized system/tool prompt prefixes to preserve KV cache reuse across turns, and added dynamic relevant-skill selection (`tests/harness-p0-p1.test.mjs`).

## 19. Full-Stack Lightweight Resource Diet & Engine `Active + 1` Retention (`b7357be0dd`, `02d2159d86`)

- **Host, UI, Tauri Shell & Python Serve Resource Diet (`b7357be0dd` — 72 files)**:
  - **Host & Subprocesses:** Added idle visibility/activity backoff on `windows-poll.mjs`, `windows-gpu.mjs`, `monitor.mjs`, and `system-telemetry.mjs`; idle auto-close & frame ring-buffer caps on `visual-browser.mjs`; prepared-statement reuse and bounded caches in `cognitive-memory.mjs` and `workspace-index.mjs`; bounded child-process buffers in `timeskip-fork.mjs` and `agent-bridge.mjs` (`tests/lightweight-host.test.mjs`).
  - **Frontend UI & Vite Bundle:** Lazy-loaded heavy routes/modals (`CommandPalette`, `SyntaxCode`, `KaTeX`, `PDF`), paused background polling (`Tasks`, `use-board`, `TelemetryPopover`, `native`) when `document.visibilityState === 'hidden'`, memoized markdown/code blocks, and trimmed compositor layers (`tests/lightweight-ui.test.mjs`).
  - **Tauri Shell, Serve & Packaging:** Pointed `tauri.conf.json` `frontendDist` to `empty-dist` (avoiding duplicate bundled web assets alongside `app/host/dist`), capped `desktoplog.rs` rotation, trimmed `package_terminal.py` payload bloat, and reduced idle Python `serve/telemetry.py` overhead.
- **Engine `Active + 1 Previous` Auto-Pruning (`02d2159d86`)**:
  - Updated `terminal/strata_control/updater.py` (`prune_old_engines(keep_previous=1)`) and `engine_library.py` so `Settings -> Engine` retains only the active engine plus at most one rollback version and automatically prunes older multi-hundred-MB engine directories (`terminal/tests/terminal/test_diet_l2_l3.py`).

## 20. Live Stage Checklist, New-Chat Folder Flow, Models/Quants Lineup & Multi-Step Screenshot Pruning (`7ebb1b600d`, `423c54c48b`, `f32fad4a0b`, `0f3a1755de`, `9f91850039`)

- **Live Multi-Step Progress & Mid-Turn Deliverables (`7ebb1b600d`)**:
  - Added `StageChecklist.tsx` + `stage-checklist.ts` (live step checklist during multi-step tool/browser turns), mid-turn `FileCard` previews, clickable historical browser thumbnails in `Deliverables.tsx`, and engine-backed prompt/generation phase readouts in `StatusLine.tsx` (`tests/chat-visual-progress.test.mjs`).
- **New-Chat Folder Picker & Unified Activity Welcome (`423c54c48b`)**:
  - Showed `FolderChip` above the composer on every empty new conversation (`!hasMessages`), moved mid-chat folder switching into the top-right `...` conversation menu (`ChatToolbar.tsx`) alongside an active header `.chat-folder-pill`, and unified the new-chat empty state on `UsageDashboard.tsx` (`What do we start with?`), removing the duplicate `"Hello, I’m Strata."` hero.
- **Manage Models Modal, Expert Settings Alignment & Curated Quant Lists (`f32fad4a0b`)**:
  - Rebuilt `.local-models-dialog` (`GuidedSetup.tsx`), aligned `Expert` settings rows/switches (`NativeModels.tsx`, `NativeSettings.tsx`, `NativeSettingsFile.tsx`), and explained `Run multiple models` (`Keep loaded models running when loading another` — side-by-side multi-instance serving when RAM + VRAM fit).
  - Updated quantization curation in `native-catalog.ts` & `VersionPicker.tsx`:
    - **Inkling 2 Mini:** Top 3 primary options (`SQ-20` -> `GSQ-RCO IQ3_S` -> `UD-Q4_K_XL`, without redundant `Unsloth · ` prefix) + collapsible `Other quantizations (N)` dropdown for the remaining packs.
    - **Qwen3.6-35B-A3B:** Merged `Ornith` finetune (`Ornith · IQ4_XS`) into `Qwen3.6-35B-A3B`'s secondary quantizations while keeping `UD-Q4_K_XL` first.
    - **Tencent Hy4-Flash:** Promoted `SQ-128` to first recommended option.
- **Multi-Step Browser Screenshot Pruning & Deliverable/File-Pill Polish (`0f3a1755de`, `9f91850039`)**:
  - Added `pruneSupersededToolImages(messages, 1)` in `server/agent/llm-shape.mjs` and `captureLlmFrame` (`~800px` wide, JPEG quality `62`) in `server/visual-browser.mjs` so multi-step visual browser loops send only the latest compact tool screenshot to the LLM while preserving user-uploaded chat photos and crisp `1280×800` UI frames.
  - **Measured RTX 5070 (`Inkling-2-Mini SQ-20`) impact:** A 4-step visual browser + canvas edit turn dropped from **`31m 44s` / `56K` context tokens** (before pruning) down to **`1m 57s` / `13.9K` context tokens** (`~16×` faster end-to-end).
  - Deduplicated `<EditedFiles>` below `FileCard` (moving `+added −removed` inline onto `FileCard`), fixed `"ran N file searches"` / `"made N edits"` grammar, pinned historical browser frame clicks (`pinnedFrameRef`), docked `.jumplatest` to `right: 28px` clear of `.response-stats`, separated multi-attempt reasoning blocks with `\n\n`, made composer mode changes sticky (`setChatDefaults({ mode })`), switched `PcFitCard` meter to remaining free memory (`free / total`), and replaced cramped inline `<>` badge boxes with a clean `13px` vector `<Icon name="file" />` and taller `:is(p, li):has(.md-code--file)` line-height (`1.86`).

## 21. Tasks Info Popovers, Default Archived Chat Search + 7-Day Expiry, Duotone Mode Icons, Complete 10-Language Sync & Final Verification (`5a263249a6`, `dd13cebdd5`, `bd0655bb92`)

- **Tasks Board & Schedule Header Popovers (`Tasks.tsx`, `TaskBoard.tsx`)**:
  - Removed `'Tasks run on a model loaded on this computer. Load one in Models.'` from both `Board` and `Schedule` tabs, removed the duplicate upcoming-schedule (`upnext`) strip from `TaskBoard.tsx`, and moved both explanatory notes (`'Cards move on their own as things happen...'` on `Board` and `'Runs while Strata’s host is open...'` on `Schedule`) into hover/focus `<TasksInfoPopover>` `(i)` buttons next to the `Tasks` title.
- **Default Archived Chat Search & 7-Day Retention (`Sidebar.tsx`, `store.ts`, `types.ts`)**:
  - Removed the `'Include archived chats'` checkbox from the `All chats` search modal (`Sidebar.tsx`) so archived chats are searched by default (`Archived` badge shown on matches), stamped `archivedAt` on archive, and added automatic 7-day expiry pruning (`ARCHIVED_CHAT_RETENTION_MS = 7 * 86_400_000`, `splitExpiredArchivedSessions`, `pruneExpiredArchivedSessions`) on startup and every hour (`deleteChatOnServer` + `agentForget`).
- **Unboxed Animated Duotone Mode Icons & Complete 10-Language Translations (`ModeDuotoneIcon.tsx`, `ComposerControls.tsx`, `ChatDefaultsSetting.tsx`, `locales/gtui-*.json`, `locales/fr.json`)**:
  - Added `ModeDuotoneIcon.tsx` with custom unboxed two-layer duotone SVGs and plain-English subtitles for `Chat only`, `Ask first`, `Read only`, and `Auto`, with slow `700ms cubic-bezier(0.22, 1, 0.36, 1)` hover micro-animations on `.mode-menu-item`.
  - Added `tr01`–`tr38` across all 10 `locales/gtui-*.json` catalogs (`en`, `zh`, `ja`, `de`, `fr`, `es`, `ru`, `pt`, `ko`, `he`), fixed French no-break spacing on `fr.json:s9215`, and enforced formal German `Sie` across `gtui-de.json` (`0` missing `tr()` strings across the entire `src/` tree).
  - Also evaluated external request `Burntgogi/qwen38-fn-ko-output` (CJK/Hangul token leak mitigation on Qwen3.8): requires ~90% C++/CUDA engine UTF-8 FSM logit masking + `serve/server.py` request plumbing and ~10% GUI toggle (not a GUI-only workaround).

### Final Verification Matrix on `bd0655bb92` (2026-12-01)

- **`npm.cmd run audit`** (`app/host`): exit `0` — `ui audit: clean` (all `--st-*` tokens resolved, `5/5` motion tokens, kit copy in sync, `27` keyframes, `25` approved materials, `40` floating surfaces, `7/7` capsules, `52/58` sprite icons, `0` native `<select>`, all CSS classes defined).
- **`npm.cmd run typecheck`** (`app/host`): exit `0` (`tsc --noEmit`, `0` errors).
- **`python scripts/fr_sync.py check`** (`app/host`): exit `0` (`French catalogs complete`).
- **`npm.cmd run build`** (`app/host`): exit `0` (`vite build`, `559` modules transformed in `5.14s`).
- **Full `npm.cmd test`** (`app/host`, `node scripts/test.mjs`): exit `0` — **`2,492` tests | `2,343` passed | `0` failed | `149` skipped** (skipped tests are gated on `STRATA_HARNESS_DIR`, `STRATA_TEST_BROWSER`, or `STRATA_TEST_PI_AI_DIR`).
- **Python Control & Serve `pytest`** (`terminal/tests/terminal/test_diet_l2_l3.py`, `terminal/tests/terminal/test_engine_library.py`, `terminal/serve/test_tool_markup_retry.py`): exit `0` — **`43` passed, `99` subtests passed, `0` failed**.
- **Live Sandboxed RTX 5070 + `Inkling-2-Mini SQ-20` Visual Showcase (`http://127.0.0.1:18791`)**: Verified Dark & Light chat + HTML live preview split pane, Dark & Light unboxed duotone mode menus, `Tasks` Board/Schedule `(i)` popovers, `All chats` archived search, and live CDP visual browser Bezier cursor click + contrast/overflow audit (`0` uncaught JS console errors).

