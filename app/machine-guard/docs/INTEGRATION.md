# Integrating machine-guard into any app

Goal: your app gets the exact Normal / Performance / Sport+ behaviour —
Normal backs the memory cap down at swap ≥ 1 GB or ≈30 W, Performance
doesn't, Sport+ additionally drops the safety features behind a timed
warning — without taking a dependency on The Strats' UI or host.

The guard decides; your app applies. It never touches your allocations,
windows, or frames directly.

## 1. Take the core

Pick one:

- **Copy one file:** `core/guard.mjs` (zero imports, ~120 lines of logic).
  Enough if your app already polls sensors and owns its timers.
- **Import the package:** `runtime/controller.mjs` + the `platform/` readers for the
  stateful controller and ready-made sensor readers (Node ≥ 18).

## 2. Provide two readers

| Reading | macOS | Linux | Windows / elsewhere |
|---|---|---|---|
| Swap used (MB) | `readSwapUsedMb()` — `sysctl vm.swapusage`, no privileges | `parseLinuxSwapUsedMb(meminfoText)` — SwapTotal−SwapFree | your platform API; return MB or null |
| Power (W) | `extractPowerW(telemetry)` if your engine/monitor reports watts; often **null** on unified-GPU Apple Silicon — that is expected, display “not reported” | same | same; a hardware sensor library if you have one |

Rules: readers return `number | null`. `null` = unreported. Never
estimate, average-guess, or hardcode a wattage. A thrown reader is treated
as `null` by the controller.

## 3. Map modes to your settings

Persist one field (schema in `API.md`):

```json
{ "mode": "normal" }
```

On mode change, apply the preset that fits your app, e.g.:

| Your knob | Normal | Performance | Sport+ |
|---|---|---|---|
| Memory cap / arena | your safe preset (The Strats: 7.9 GB) | your full preset (12.0 GB) | full preset |
| Your thermal guard | on | on | **off entirely** |
| Back-down | on | off | off |

Keep the user's manual overrides working: presets apply on mode switch;
the controller only ever *reduces by `reducedGb`* from whatever preset cap
is current (`effectiveCapGb = presetCapGb − reducedGb`, floored).

## 4. Apply the effective cap at load boundaries only

Subscribe and stash the latest value; consume it where your app naturally
(sizes) memory:

```js
let pendingCapGb = guard.getState().effectiveCapGb;
guard.on((s) => { pendingCapGb = s.effectiveCapGb; showBackdownBadge(s); });

// at your next model load / level load / job start:
launch({ memoryCapGb: pendingCapGb });
```

Never resize live buffers, textures, arenas, or a running engine mid-task
because the guard stepped. The next load/level/job picks the new value up —
that is the whole contract. (Raising back up follows the same rule.)

## 5. Drive the controller

Any loop you already own works. Poll every ~10 s:

```js
// Node service / desktop host
guard.start(10_000);

// Game loop / CLI / worker (example shape)
if (frameCount % 600 === 0) void guard.poll();        // ≈ every 10 s at 60 fps
// or from telemetry you already fetch:
guard.tick({ swapUsedMb, powerW });                   // synchronous, no readers needed
```

## 6. Sport+ entry prompt (required UX)

When the user picks Sport+, before applying the preset show a modal:

- Title/body say plainly: Sport+ **disregards all safety features** —
  thermal guard off, no RAM/power back-down — the machine will run hotter,
  may throttle, and battery/Mac lifespan may suffer.
- **Confirm disabled for 5 s** with a visible countdown
  (`sportAckRemainingMs(openedAt, Date.now())`); then enabled.
  Label it e.g. “Enable Sport+ anyway”.
- **Cancel enabled immediately and focused first.** Escape/X = Cancel.
- Nothing is persisted until confirm. Leaving Sport+ needs no prompt.

## 7. Surface state honestly

Show, wherever you show resource usage: mode label, swap used, power
(or “not reported”), preset vs effective cap, and `reason`
(`swap` / `power` / `swap+power` / `recovered` / `cooldown` / `floor`).
Full state shape: `API.md`. If users can't see *why* the cap dropped,
they'll file it as a bug — the `reason` field exists precisely for this.

## 8. Worked example — a game like Doom

A Doom-style engine/mod hosting this guard (e.g. a JS mod runtime, an
Electron front-end, or a native shell polling over IPC):

- Readers: swap from the host OS wrapper (§2); power from the engine's own
  perf overlay if it exposes watts, else `null` (most will — fine).
- Presets: Normal = “laptop-safe” texture/arena pool 7.9 GB; Performance =
  max pool 12.0 GB; Sport+ = max pool, thermal throttle guard off.
- Apply point: pool size is read **at level load** (§4) — a mid-level
  back-down takes effect next level, never hitch-resizes live textures.
- Loop: the mod's 10-second timer calls `guard.poll()` (§5); the settings
  menu has the three modes + Sport+ timed prompt (§3, §6); the HUD shows
  `effectiveCapGb` + `reason` (§7).

An eleven-line runnable version of exactly this shape is
`examples/fake-app.mjs` — swap the scripted readings for your readers.

## 9. If you fork the decision logic instead of importing

Keep these invariants identical, or you haven't implemented the same guard:

1. Back-down exists **only** in Normal mode; Performance/Sport+ forced to
   zero reduction.
2. Triggers: swap ≥ 1024 MB; power ≥ 28 W. Steps: −0.5 GB, ≥30 s apart,
   floor 5.0 GB effective (substitute your floor, keep the concept).
3. Recovery needs swap < 512 MB and power < 25 W (null power = recovered);
   hold in between (hysteresis).
4. Unreported ≠ 0 and ≠ invented. Nulls appear in your UI as such.
5. Sport+ entry needs the timed prompt; its preset disables thermal
   guarding in the host app, not just back-down.

## 10. Testing your port (conformance checklist)

- [ ] Script readings: swap 1023 MB → hold; 1024 MB → −0.5 GB once, then
      `cooldown` holds; after cooldown → another −0.5 GB; at floor → `floor`.
- [ ] Power 27.9 W → hold; 28 W → step; `null` → no power trigger ever.
- [ ] Swap back to 100 MB (+cooldown) → step up toward preset.
- [ ] Performance and Sport+ → no steps under any readings; Sport+ reports
      thermal guard off.
- [ ] Sport+ prompt: confirm disabled at +0 s, enabled at +5 s; Cancel
      leaves mode/persisted settings untouched.
- [ ] Cap changes land only at a load boundary in your app.
- [ ] `npm test` in this package passes as your reference suite
  (`test/guard.test.mjs`) — port those cases to your stack.
