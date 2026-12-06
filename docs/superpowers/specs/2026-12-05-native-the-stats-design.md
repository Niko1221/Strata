# Native The Stats.app — design and implementation

## Intent

Make **The Stats** the real macOS app, not a browser page. The `.app` and the `strata`
CLI are one product: same App Host, same model inventory, same shared settings, same
launch semantics. The app is the UI; the host is the backend; the CLI is the terminal
front end.

## What shipped

- A launchable `The Stats.app` built from the Tauri 2 shell in `app/desktop`.
- The new `app/thestats` UI is the app's root screen; it is built into `app/host/dist`
  by `app/desktop/scripts/build-ui.mjs`.
- Stats, Chat, Models and Settings all use the App Host. Chat is real: it streams
  `/api/chat/stream`, persists through `/api/chats`, and stops through `/api/chat/stop`.
  Models reads `/api/models` + `/api/native` and loads installed models through
  `/api/native/operations`.
- Thermal is served by the host at `/api/thermal/*` (the standalone helper keeps
  `/thermal-api/*` for web development). Pressure and battery need no permission; the
  die sensor uses one administrator prompt and stores neither password nor sudoers.
- The app and CLI share `app-settings.json` through the existing #7470/#7471 modules.
- The bundle carries the same Control, engine component and Node runtime as the installed
  Strata app, so installed models and their settings are the ones the terminal uses.

## Architecture

```
The Stats.app
└── Contents/Resources
    ├── host/dist            # The Stats UI (built from app/thestats)
    ├── host/server          # one App Host: API, chats, models, engine owner
    ├── control              # Strata Control: the same component store as the CLI
    ├── engine-bundle        # the engine component the installer shipped
    └── node                 # private Node runtime for the host
```

The Tauri shell starts the bundled Node on `host/server/index.mjs` with
`STRATA_DIST=host/dist`, `STRATA_PACKAGED=1`, `STRATA_REAL_ENGINE=1` and
`STRATA_CONTROL_DIR=…/control`, opens one window at the host origin, and stops the host
when the app exits. The page and the API share an origin, so relative `/api` calls and
the host's request guard work without a proxy.

### Real Chat

`src/core/host.ts` is the only client for the App Host. It reads the per-launch
`<meta name="strata-token">` the host injects and sends `x-strata-token` on mutating
requests, which is what makes same-origin browser requests pass the host's CSRF guard.
Chat streams NDJSON frames (`start`, `status`, `reasoning`, `delta`, `stats`, `error`,
`done`) into the transcript and saves the session back to `/api/chats/:id`.

### Real Models

`src/features/models/ModelsScreen.tsx` prefers the installed models from `/api/native`
(`installed.models`) over the download catalogue. Load calls
`POST /api/native/operations {kind:'load', args:{model}}`; unloaded catalogue entries are
shown as “install in the terminal first” rather than pretending the app can download them.

### Stats

The host's monitor is the source. While a turn runs, `outputTps` is live; between turns
The Stats shows the last answer's `totals.avgTps` instead of dropping to zero. The native
chat path records tokens, time to first token and decode speed into the same monitor the
rest of the app reads.

## Build

```
cd app/desktop
npm ci
CARGO_PROFILE_RELEASE_STRIP=none npm run build:app
```

`build:ui` runs `app/thestats`'s Vite build and copies its `dist` into `app/host/dist`.
`CARGO_PROFILE_RELEASE_STRIP=none` is required on this Rust 1.96 toolchain: the release
profile's `strip = true` makes proc-macro dylibs unloadable (`E0463: can't find crate for
phf_macros`). The bundle is about 276 MB because it carries the real Control, engine and
Node runtime.

For a self-contained local build, stage the installed app's `control`, `engine-bundle`
and `node` into `app/desktop/src-tauri/resources/`. They are build inputs, ignored by
git. A distribution build should fetch the pinned Node with
`app/desktop/scripts/fetch-node.sh` and stage Control with
`app/desktop/scripts/stage-control.py` instead of copying an installed app.

## First-setup linking (approved)

- When The Stats first runs and finds an existing Strata/CLI setup, it asks whether to
  **link to that setup** or **start separate**. Linking is the default.
- Linking means one ongoing setup: shared `serving`/`setup`/`install_sync` sections,
  profiles/presets, model run-configs, and the same data/model folder. No model files
  move. Chats and agent sessions remain separate, matching the existing #7470/#7471
  privacy boundary.
- If the GUI is installed first, a later clean CLI install (no settings/data folder of
  its own) automatically links to the GUI setup. A CLI with conflicting existing config
  asks before anything is merged or overwritten.
- The host's current one-time automatic import at startup must be deferred until this
  choice is made; detection is read-only until the user chooses.
- "Separate" records that choice and must not import or sync the other front end's
  data folder afterwards.

## Verification

- `app/thestats`: `tsc --noEmit`, `vite build`.
- Host: `node --check server/index.mjs`; `GET /api/thermal/state` returns pressure and
  battery; `POST /api/chat/stream` returns a real turn when a model is loaded and a clear
  “No model is loaded” error when none is.
- Native app: launch, load an installed model, send a chat turn, confirm tokens stream
  and the Stats decode number is non-zero; close the app and confirm the host exits.
- Smoke: `BASE=http://127.0.0.1:47831 node scripts/smoke.mjs` — no console errors, no
  failed responses, no horizontal overflow at 1440 and 390×844.

### Verified 2026-12-05 (controller takeover run)

- Identity: bundle `ai.strats.desktop` / “The Strats” / port 47837 (PlistBuddy +
  live launch); copied-bundle launch from another folder with stripped `PATH`
  healthy (host + machine-guard live, no repo/Homebrew paths).
- Isolation/import: scratch `.app` + CLI — old Strata files byte-identical
  (hash-checked) across boot, GET, Import, separate, and quit; choice recorded
  only in our file (`imported`/`separate`); “Start fresh” is the focused default.
- Modes/guard: canonical `app/machine-guard` (19/19 tests); host endpoints +
  live swap step-down observed (swap ≥1 GB → effective cap 7.9→7.4 GB);
  power honestly `null` on this M5 (unified GPU, no invented watts).
  Sport+ prompt: confirm disabled during 5 s countdown, Cancel focused,
  cancel leaves mode unchanged (smoke-asserted).
- Models page placement: mode toggle + Context inside the “Memory fit”
  performance box; Process-cap (“Memory selector”) card at the page bottom
  (browser-verified in dev and in the `.app`; screenshot `15-g-models-placement.png`).
- Unload: live load → chat → unload via host API; UI button wired with busy
  state and refresh (not browser-click-verified).
- Bundle completeness: Node (real Mach-O), control, engine-bundle, host/dist,
  host/server, machine-guard, and harness (286 MB, v0.2.1-alpha.3, staged from
  the official installed copy; `prepare-harness-bundle` patch verified) —
  final bundle 500.5 MiB; harness resolves from the bundle (`resolveHarness` ok).
- Full smoke vs rebuilt `.app` on 47837: exit 0, no console errors, no failed
  responses, no overflow (desktop + mobile).

## Non-goals

- Publishing/signing/notarizing a distribution build. This is a local, runnable app.
- Replacing Strata Control's installer or model download UI. The app uses the same
  Control store the terminal uses; downloads stay in the terminal for now.
- Changing engine/model tuning or the Qwen4 performance work.

## Rollback

The new UI is a build artifact in `app/host/dist`; rebuilding `app/host` restores the old
UI. The Tauri changes are small and reversible. No user data or model files are touched.
