# The Strats

A separate, modular front end for Strata. It keeps the original shell's feel — the
same brand, type, dark/light themes, sidebar and command palette — and rebuilds the
screens so the layout, focus handling and small-screen behaviour are predictable.

The original app in `app/host` is untouched.

![The Strats](docs/shots/03-stats-clean.png)

## What is live

| Piece | Source | State |
| --- | --- | --- |
| Host monitor (CPU, memory, disk, engine) | Strata host `/api/monitor` | Live when the host is running |
| Thermal pressure | `NSProcessInfo.thermalState` | Live, no permission |
| Battery temperature | `ioreg` / `AppleSmartBattery` | Live, no permission |
| CPU/GPU die temperature | `smctemp`, `osx-cpu-temp`, or `powermetrics` | One-shot, after an administrator prompt |
| Chat | Strata host `/api/chat/stream` | Live; streams a loaded native model, persists to `/api/chats` |
| Model library | Strata host `/api/models` + `/api/native` | Live; shows installed models and loads them through Strata Control |

When the host is not running the app falls back to demo telemetry. That fallback can
be turned off in **Settings → Demo data when the host is offline**; the app then says
"Host offline" and shows zeroes instead of inventing activity.

## Quick start

Dependencies are shared with `app/host` through a `node_modules` symlink, so a second
copy is not installed.

```sh
cd app/thestats
npm run dev
```

`npm run dev` starts, in order:

1. the thermal helper on `127.0.0.1:8792`,
2. the Strata host from `app/host` on `127.0.0.1:8791` when it exists and the port is free,
3. Vite on `http://127.0.0.1:5288`.

Any piece that is already running is left alone. Open <http://127.0.0.1:5288>.

For a single production process:

```sh
npm run build
npm start            # http://127.0.0.1:5288
```

`npm start` serves `dist/`, proxies `/api` to the host and `/thermal-api` to the
thermal helper, and starts the helper itself if the port is free.

## Native app

The same UI is the root screen of the native **The Strats.app** built from
`app/desktop` — a distinct app from Strata in macOS's eyes (its own bundle
id `ai.strats.desktop`, its own port 47837, its own settings file and home
folder under its app-data dir). That build puts the UI in `app/host/dist`,
starts the one App Host with the bundled Control/engine/Node runtime, and
opens the window on the host's own origin. It shares the model inventory
and engine with the `strata` CLI; what it never does is write to the old
Strata app's server, config, or system settings (see First-run import).

```sh
cd app/desktop
npm ci
CARGO_PROFILE_RELEASE_STRIP=none npm run build:app
open "src-tauri/target/release/bundle/macos/The Strats.app"
```

`CARGO_PROFILE_RELEASE_STRIP=none` is needed on the current Rust toolchain: the
release profile's `strip = true` makes proc-macro dylibs unloadable. See
`docs/superpowers/specs/2026-12-05-native-the-stats-design.md`.

## First-run import (baked into setup)

The Strats is a separate app with its **own** settings file and home folder.
It never changes anything belonging to the old Strata app — not its server,
not its config, not system settings. Old files are only ever **read**.

If setup finds an existing Strata config on this computer (old shared app
settings, Terminal settings, or the old `~/.strata` state) and no choice has
been recorded in The Strats' own file yet, the first run asks one question
during setup: **Import from Strata?**

- **Start fresh** (the focused default) imports nothing. The Strats keeps
  its own setup from then on.
- **Import from Strata** makes a one-time, read-only copy **into The Strats'
  own file only**: the `serving`/`setup` sections, saved profiles/presets/
  installs (only where ours has none), and the newest existing model-folder
  pointer. Strata's own files are byte-identical afterwards (the test suite
  hash-checks this), **no model files move**, and chats/agent sessions are
  never copied.

Dismissing the dialog with the close button, Escape, or the backdrop records
nothing. The choice is simply asked again on the next launch. Afterwards it
is never asked again: the recorded `link_mode` (`imported`/`separate`) lives
in `install_sync` inside **The Strats' own** app-settings file (its app-data
dir, e.g. `~/Library/Application Support/ai.strats.desktop/app-settings.json`
when launched from the `.app`). Startup never auto-imports.

From the terminal side: a plain `strata` CLI (default paths) behaves exactly
as it always did. When the CLI is pointed at The Strats' own settings file,
a clean first run adopts/imports the same way, a conflict asks once
(`[L]ink to GUI setup / [K]eep separate`), and every write still lands only
in The Strats' file — the Terminal settings file is read-only there too.

## Temperature permission

The app never reads a die temperature silently. The first visit to **Stats** opens a
short consent dialog; it can be dismissed and reopened from Settings or `⌘K`.

- **Pressure** — macOS thermal state, no prompt, always on.
- **Battery sensor** — a real sensor, no prompt, labelled as the battery, not the die.
- **Die sensor** — one click on *Allow* runs the sensor through a single
  `osascript … with administrator privileges` prompt. Nothing is installed, no
  sudoers file is written, and no password is stored. A dismissed prompt is treated
  as a refusal, not an error.

On recent Apple silicon and macOS, `powermetrics` may not expose an SMC/die sampler.
In that case the app says the reading is unavailable and keeps pressure and the
battery sensor live. It does not make up a number.

## Structure

```
src/
  app/        App, Sidebar, Topbar, CommandPalette
  core/       types, formatting, telemetry provider, demo data, settings store
    host/     host API by domain: client (transport/token), health, setup,
              chats, models, guard, chat — index.ts barrel keeps `core/host`
  features/
    stats/    StatsScreen
    chat/     ChatScreen
    models/   ModelsScreen (performance box: mode + context; memory selector at page bottom)
    settings/ SettingsScreen
    machineguard/ MachineModeControl + useMachineGuardState (shared by Settings and Models)
    setup/    SetupLinkDialog (first-run import choice)
    thermal/  ThermalPermissionDialog
  ui/         Button, Card, Badge, Progress, Sparkline, Modal, Field, …
  styles/     tokens, base, app
server/
  thermal.mjs consent-first thermal helper
  serve.mjs   production static server + proxies
scripts/
  dev.mjs     thermal + host + Vite
  smoke.mjs   Playwright smoke test and screenshots
```

Each feature owns its screen; shared primitives live in `src/ui`, telemetry
(app-wide) lives in `src/core/telemetry.tsx`, and every host call goes through
the domain modules in `src/core/host/` (transport in `client.ts`). Features
do not import each other — shared behavior between screens (the mode control,
guard state) lives in its own feature folder (`machineguard/`) and is used by
both. The layout is CSS-grid based, with one breakpoint for the mobile drawer
and no fixed-width content columns.

The machine guard itself is the separate portable package in
`app/machine-guard` (Doom-style layers: `core/` pure logic, `platform/` OS
readers, `runtime/` controller) — the host imports it, it imports nothing from
this app. Host-side additions follow the same rule: `machine-guard.mjs`
(adapter), `thermal.mjs`, `shared-settings.mjs` are separate modules; the
upstream host's routing file is untouched in structure.

## Environment

| Variable | Default | Used by |
| --- | --- | --- |
| `PORT` | `5288` | production server |
| `HOST` | `127.0.0.1` | production bind address |
| `STRATA_HOST` | `http://127.0.0.1:8791` | Vite and production proxy |
| `THERMAL_HOST` | `http://127.0.0.1:8792` | Vite and production proxy |
| `THERMAL_PORT` | `8792` | thermal helper |
| `STRATA_PORT` | `8791` | host started by `scripts/dev.mjs` |

## Verification

```sh
npm run typecheck
npm run build
BASE=http://127.0.0.1:5288 npm run smoke
```

The smoke test checks both desktop and 390 × 844 mobile for horizontal overflow,
the consent dialog, the four KPI cards, the nine stats cards, chat send, models,
settings and the mobile drawer. It writes screenshots to `docs/shots/` and fails on
browser console errors or failed responses.

Screenshots: `01-stats.png`, `02-permission.png`, `03-stats-clean.png`,
`04-chat.png`, `05-chat-reply.png`, `06-models.png`, `07-settings.png`,
`08-mobile-stats.png`, `09-mobile-nav.png`.

## Notes

- The thermal helper is local-only (`127.0.0.1`) and has no persistence.
- The 95 °C guard is a UI/setting contract for the engine; the engine remains
  responsible for actually backing off.
- **Modes:** Normal mode backs the effective RAM cap down when swap reaches
  1 GB or power nears 30 W (Performance never does; Sport+ also turns the
  thermal guard off, behind a 5-second timed prompt). The guard logic is the
  shared, portable package in `app/machine-guard` (core/platform/runtime
  layers + porting docs) — see its README. On Apple Silicon the engine may
  report no power number; the UI then says "not reported" and only swap is
  watched. Swap step-downs round to whole-GiB steps in the engine reserve.
- Chat and Models call the App Host. They fall back to a clearly labelled demo
  only when the host is not running; the native app always uses the real host.
- The host injects a per-launch `strata-token` meta tag. Mutating browser calls send
  it as `x-strata-token`; without it the host correctly refuses them with 403.
