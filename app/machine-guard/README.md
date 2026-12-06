# machine-guard — modular RAM/power guard for any app

A small, dependency-free guard that protects the machine your app runs on:
in its safe mode it **backs the memory cap down when swap passes 1 GB or
power draw nears 30 W**, and it offers a **Performance** mode (no back-down)
and a **Sport+** mode (all safety features off, behind a timed warning).

This package is the canonical, app-independent implementation of the guard
used by **The Strats** (see `../thestats`, wired through `../host`). It is
deliberately split so another app — a desktop shell, a CLI, a game mod like
Doom, a background worker — can implement the identical behaviour by
importing (or copying) only what it needs:

| File | What it is | Depends on |
|---|---|---|
| `core/guard.mjs` | **CORE** (Doom-style): pure decision logic — mode presets, thresholds, `decideBackdown()`, Sport+ timed-ack helpers. Imports nothing, touches no OS. This is the portable part: it runs unchanged on any device/runtime that can execute plain ECMAScript. | nothing |
| `runtime/controller.mjs` | Stateful `MachineGuard`: cooldowns, hysteresis restore, listeners, optional polling loop. Readers are injected functions — the controller itself makes no OS calls. | `core/` |
| `platform/macos.mjs` | **PLATFORM:** macOS swap (`sysctl vm.swapusage`, no privileges). | Node built-ins |
| `platform/linux.mjs` | **PLATFORM:** Linux swap parsing (`/proc/meminfo`). | nothing |
| `platform/telemetry.mjs` | **PLATFORM:** power extraction from telemetry-shaped objects. | nothing |
| `index.mjs` | Barrel export. | the above |
| `rust/` | **Rust port** of the same core: `machine_guard` library (decision logic + swap readers, zero dependencies, test-vector parity with the JS) and the `machine-guardd` binary (one-shot CLI, or `--serve` stdin/stdout JSON-line protocol). The Strats host drives this binary in the packaged app when the shell sets `STRATA_MACHINE_GUARD_BIN`; the JS package remains the fallback. Logic can also be embedded directly in a Rust host (e.g. a Tauri shell) with no extra process. | Rust std only |
| `test/` | `node --test` suites for every rule above. | Node built-ins |
| `examples/fake-app.mjs` | Runnable scripted adopter demo. | the above |
| `docs/INTEGRATION.md` | Step-by-step porting guide for any app, incl. a worked game example. | — |
| `docs/API.md` | Settings/state JSON schemas + optional HTTP contract. | — |

## Modes

| Mode | Preset cap* | Thermal guard | Swap/power back-down |
|---|---|---|---|
| **Normal mode** (née “Leave space for my work”) | 7.9 GB | on | **on** — the only mode that backs down |
| **Performance mode** | 12.0 GB | on | off |
| **Sport+** | 12.0 GB | **off** | **off** — all lifespan-protecting safety features disregarded |

\* Presets are The Strats' values for a 16 GB Mac. Adopters keep the
*behaviour* and substitute their own caps (see INTEGRATION.md).

Sport+ can only be entered through a warning prompt whose confirm button
stays disabled for a **5-second countdown** (Cancel is immediate and
focused). Helpers: `sportAckReady(openedAt, now)`,
`sportAckRemainingMs(openedAt, now)`.

## Back-down rules (Normal mode only)

Defaults (`GUARD_DEFAULTS` in `core/guard.mjs`; all overridable):

| Rule | Value |
|---|---|
| Swap trigger | used ≥ **1024 MB (1 GB)** |
| Power trigger | ≥ **28 W** (“close to 30 W”) |
| Step | **−0.5 GB** of effective cap per step |
| Cooldown | ≥ 30 s between steps |
| Floor | effective cap never below **5.0 GB** |
| Recovery | swap < 512 MB **and** power < 25 W (or unreported) → step back up, one step per cooldown |
| Hysteresis | between recover and trigger thresholds: hold (no flapping) |

Unreported sensors are a first-class state: `powerW: null` never triggers
and never blocks recovery, and must be displayed as “not reported” — never
replaced with an invented number. (On Apple Silicon with a unified GPU,
engines commonly report no watts; swap via `sysctl` needs no privileges and
always works on macOS.)

## Quick start (Node)

```js
import { MachineGuard, readSwapUsedMb, extractPowerW } from './index.mjs';

const guard = new MachineGuard({
  mode: 'normal',                                   // or 'performance' | 'sport'
  swapReader: () => readSwapUsedMb(),               // macOS; Linux: parseLinuxSwapUsedMb(text)
  powerReader: () => extractPowerW(myTelemetry()),  // null when unreported — fine
});

guard.on((s) => applyCapAtNextLoadBoundary(s.effectiveCapGb));
guard.start(10_000); // poll every 10 s; or call guard.poll() from your own loop
```

Non-Node adopters: `core/guard.mjs` is plain ECMAScript with zero imports —
copy it into a browser bundle, a game-mod runtime with JS, or port the
~120-line decision function (contract in `docs/API.md`).

## Tests & example

```sh
cd app/machine-guard
npm test       # node --test test/
npm run example
cd rust && cargo test --release && cargo build --release
./target/release/machine-guardd            # one-shot decision with real swap reading
```

## Docs

- **Porting to your app:** [`docs/INTEGRATION.md`](docs/INTEGRATION.md)
- **Porting to another device/runtime (Doom-style layers):** [`docs/PORTING.md`](docs/PORTING.md)
- **Schemas & optional HTTP contract:** [`docs/API.md`](docs/API.md)
