# First-Setup Linking Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** On first run, The Stats asks whether to link to an existing Strata/CLI setup or start separate; a later clean CLI install auto-links to an existing GUI setup, and conflicting config asks before merging.

**Architecture:** Add a read-only link-state detector and an explicit choice endpoint to the host, backed by the existing `app-settings.json` shared sections and `syncDataFolder`. Defer the host's automatic one-time import until the choice is recorded. Mirror the same clean/conflicting rules in Python `strata_control/shared.py`, which the CLI already calls at startup.

**Tech Stack:** Node host (`app/host/server`), React/TypeScript (`app/thestats`), Python (`terminal/strata_control`, `terminal/strata_cli`).

**Spec:** `docs/superpowers/specs/2026-12-05-native-the-stats-design.md` (“First-setup linking (approved)”)

## Global Constraints

- No model files move; linking only syncs settings pointers and the data/model folder choice.
- Chats, agent sessions, and attachments are never imported or synced.
- Link state is recorded in `install_sync` (`link_mode: linked|separate`, `link_source`, timestamps); writes stay atomic, mode `0600`, newest-section-wins.
- A “clean” install has no own settings sections and no own `data_dir`; anything else is conflicting config and must ask first.
- Existing installs that already imported/shared before this feature keep working unchanged.

## Review Focus

- Existing shared file with `imported_at` already set: The Stats must still offer link/separate rather than silently assuming.
- User chooses “separate” while a shared file exists: no later automatic import or data-folder sync may override that choice.
- CLI is clean but non-interactive (scripts/CI): auto-link, never block on a prompt.
- CLI has its own `data_dir` pointing at a missing/unplugged folder: treat as conflicting config, do not adopt or lose the GUI folder.
- Host startup races the choice: detection/import must not run before the recorded choice exists.

---

### Task 1: Shared link-state primitives (JS + Python parity)

**Files:**
- Modify: `app/host/server/shared-settings.mjs`
- Modify: `terminal/strata_control/shared.py`
- Test: `app/host/tests/` (existing shared-settings test file), `terminal/tests/terminal/test_shared_settings.py`

**Interfaces:**
- Produces (JS): `detectLinkState({appFile, terminalFile, stateFile}) -> {state:'none'|'existing'|'linked'|'separate'|'conflict', clean:boolean, app:object, terminal:object}` and `recordLinkChoice(mode, {appFile, writer})`.
- Produces (Py): `detect_link_state(...)` / `record_link_choice(mode, ...)` with the same return shape.

- [ ] **Step 1: Write failing tests** for: no files → `none/clean`; terminal-only config → `existing/clean`; both with different `data_dir` → `conflict`; `install_sync.link_mode` already set → that mode wins.
- [ ] **Step 2: Run** the JS and Python shared-settings tests; expect failures naming the missing functions.
- [ ] **Step 3: Implement** read-only detection (no writes) and `recordLinkChoice` merging only `install_sync` via the existing atomic write path.
- [ ] **Step 4: Run** both test suites; expect PASS, including the existing import/merge tests unchanged.

### Task 2: Gate host auto-import behind the choice; expose choice endpoints

**Files:**
- Modify: `app/host/server/store.mjs:35-37` (defer `importExisting` when no recorded choice and existing config is detected)
- Modify: `app/host/server/index.mjs` (`setupState()` + routes near `/api/setup`)
- Test: existing host tests around `store.mjs`/`setupState`

**Interfaces:**
- Consumes: Task 1 `detectLinkState`/`recordLinkChoice`.
- Produces: `GET /api/setup/link-state` → `{state, clean, hasExisting, dataFolder?, modelsDir}`; `POST /api/setup/link-choice {mode:'linked'|'separate'}` → runs `importExisting` + `syncDataFolder` only for `linked`, records the choice either way, returns the new `setupState()`.

- [ ] **Step 1: Write failing tests**: startup with terminal-only config does not create/merge `app-settings.json` before a choice; POST `separate` records the mode and imports nothing; POST `linked` imports and syncs the data folder.
- [ ] **Step 2: Run** host tests; expect FAIL (import still automatic, routes missing).
- [ ] **Step 3: Implement** the deferral and both routes; `linked` reuses `importExisting`/`syncDataFolder` unchanged.
- [ ] **Step 4: Run** host tests; expect PASS.

### Task 3: The Stats first-run choice screen

**Files:**
- Create: `app/thestats/src/features/setup/SetupLinkDialog.tsx`
- Modify: `app/thestats/src/core/host.ts` (`setupLinkState()`, `chooseSetupLink(mode)`), `app/thestats/src/app/App.tsx` (render once when state is `existing`/`conflict` and no choice recorded)

**Interfaces:**
- Consumes: Task 2 endpoints. `linked` is the focused default button; `separate` is secondary. Shows the detected data folder and model count when available; a host-offline/browser build never shows it.

- [ ] **Step 1: Write/extend the smoke test** (`app/thestats/scripts/smoke.mjs`) to assert the dialog appears against a host with existing config and that choosing link dismisses it without console errors.
- [ ] **Step 2: Run** `npm run typecheck` in `app/thestats`; expect FAIL until the client functions exist.
- [ ] **Step 3: Implement** the dialog with the existing `Modal`/`Button` primitives and copy: “Use the same Strata setup” / “Start separate”, plus one line that no files move and chats stay separate.
- [ ] **Step 4: Run** `npm run typecheck`, `npm run build`, and the smoke test against the dev host; expect PASS with `console-errors []`.

### Task 4: CLI clean auto-link / conflict prompt

**Files:**
- Modify: `terminal/strata_control/shared.py` (use Task 1 detection in `import_existing` callers)
- Modify: `terminal/strata_cli/cli.py:2391-2396` (startup hook)
- Test: `terminal/tests/terminal/test_shared_settings.py`, `terminal/tests/terminal/test_launch_shared_settings.py`

**Interfaces:**
- Consumes: Task 1 detection. Clean CLI + linked/existing GUI config → adopt silently. Conflicting config + interactive stdin → prompt once (`[L]ink to GUI setup / [K]eep separate`); non-interactive → keep separate and print one notice line. Records the outcome via `record_link_choice`.

- [ ] **Step 1: Write failing tests** for clean-adopt, conflict-prompt (mocked input), and conflict-non-interactive (no prompt, no merge).
- [ ] **Step 2: Run** the two Python test files; expect FAIL.
- [ ] **Step 3: Implement** the startup decision using detection only; keep `import_existing` idempotent and read-only paths (`status`/`monitor`/`config`) untouched.
- [ ] **Step 4: Run** both test files plus `test_app_isolation.py`; expect PASS.

### Task 5: Package + verify end to end

**Files:**
- Modify: `app/thestats/README.md` (first-run linking section), design doc verification list

**Interfaces:**
- Consumes: Tasks 1–4. Produces the rebuilt `The Stats.app` via the existing desktop build.

- [ ] **Step 1:** `cd app/desktop && npm run build:app` (with `CARGO_PROFILE_RELEASE_STRIP=none` on this toolchain).
- [ ] **Step 2:** Launch the app against a scratch `STRATA_HOME` with terminal-only config; confirm the choice appears, linking loads the existing models, and a chat turn streams.
- [ ] **Step 3:** Relaunch with the CLI clean against the same home; confirm it adopts the GUI folder without prompting. Repeat with conflicting CLI config; confirm it asks.
- [ ] **Step 4:** Run `BASE=http://127.0.0.1:47831 node scripts/smoke.mjs`; expect no console errors or overflow.
- [ ] **Step 5:** Commit only with the user's explicit go-ahead (prior work is uncommitted on `feat/mac-tune-arena`).
