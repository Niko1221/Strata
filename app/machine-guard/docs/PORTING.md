# Porting machine-guard (Doom-style)

Like a classic Doom source port: **the core game logic never touches the
machine.** Everything OS-specific sits behind a thin platform layer, so
the same core runs on a new device by writing only platform glue — the
core file is copied, not edited.

## Layers

```
┌─────────────────────────────────────────────────────────────┐
│ APP        your UI/settings/persistence, apply-at-load rule  │
├─────────────────────────────────────────────────────────────┤
│ RUNTIME    runtime/controller.mjs — state, cooldown, timers │
│            (timers/readers injected by the host app)         │
├─────────────────────────────────────────────────────────────┤
│ PLATFORM   platform/*.mjs — the only OS calls:              │
│            macos.mjs (sysctl) · linux.mjs (/proc) ·          │
│            telemetry.mjs (power from your engine/monitor)    │
├─────────────────────────────────────────────────────────────┤
│ CORE       core/guard.mjs — presets, thresholds,            │
│            decideBackdown(), Sport+ ack timing.              │
│            ZERO imports. ZERO OS calls. Copy, don't edit.    │
└─────────────────────────────────────────────────────────────┘
```

Dependency rule: arrows point **down only through injected functions**.
`core/` imports nothing. `runtime/` imports `core/` only — its clock,
swap reader, and power reader are constructor-injected. `platform/`
imports Node/OS APIs. The app wires them together.

## What "ported" means

A port is complete when, on the new device:

1. `core/guard.mjs` runs **unchanged** (byte-identical behaviour; the
   conformance cases in `../test/guard.test.mjs` pass against your port).
2. Exactly two readers exist (swap MB, power W) — or honest `null`s.
3. The app has modes (Normal/Performance/Sport+), the timed Sport+
   prompt, and applies `effectiveCapGb` at load boundaries.
   (INTEGRATION.md §§3–7.)

If you find yourself editing `core/` for a device-specific quirk, the
quirk belongs in `platform/` or in `defaults` overrides instead.

## Devices & runtimes

- **Any ECMAScript host** (Node, Deno, browser, Tauri/Electron webview,
  game-mod JS VMs): the core runs as-is. Browser-only constraint: no
  `sysctl`/`/proc` — swap/power readers return `null` (or a host bridge
  provides them); the guard then holds/recoveries only, which is safe,
  never wrong-but-loud. Display unreported readings as such.
- **Windows:** write `platform/windows.mjs` — swap used from
  `GlobalMemoryStatusEx` (pagefile-backed total − available) or
  performance counters, MB out; power usually `null` unless a sensor
  library exists. Nothing in core/runtime changes.
- **Linux:** `platform/linux.mjs` (already here).
- **Consoles / embedded / other languages:** core is one dependency-free
  file plus a fixed contract (`API.md` §Decision-function contract).
  Transliterate it, then run the same test cases (1024 MB boundary,
  28 W boundary, cooldown, floor, recovery band, mode gating, ack
  timing) as your acceptance suite. That is the Doom-port model:
  behaviour is defined by the shared test vectors, not by the language.

## Release bundle: “everything in the GitHub install”

For **The Strats** itself, a downloaded release must be self-contained —
nothing resolved from the build machine or a repo checkout at runtime.
The `.app` bundle's Resources must include, after staging:

- built UI (`host/dist`) + host server (`host/server`, incl. thermal +
  machine-guard wiring) + `host/package.json`
- a **bundled Node** (`resources/node/node` via the desktop fetch script)
  — never `/opt/homebrew/bin/node` wrappers for a release build
- control, harness, and engine-bundle resources staged by the existing
  desktop scripts (empty placeholders are a dev-build shortcut only and
  must be labelled as such, never shipped as “the release”)

Verification for a release bundle: list `Contents/Resources` and confirm
each entry exists and is non-trivial; launch a **copied** bundle from a
different folder with a stripped `PATH` (no Homebrew) and confirm the app
serves healthy; confirm no bundled file is a symlink into the checkout.
If any component cannot be staged (download/size/toolchain), the build
report must say which part is missing — a partial bundle is never
silently “done”.
