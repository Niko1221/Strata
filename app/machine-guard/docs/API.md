# machine-guard — schemas & optional HTTP contract

Transport-agnostic: embed the core in-process (preferred), or expose the
same shapes over HTTP/IPC. Field names below are the contract; adopters
may add fields, not rename these.

## Settings (persisted by the adopter)

```json
{
  "mode": "normal"
}
```

| Field | Type | Notes |
|---|---|---|
| `mode` | `"normal" \| "performance" \| "sport"` | Old aliases accepted on read: `"leave-space"`, `"Leave space for my work"` → normal; `"sport+"` → sport. Unknown → normal (safe). |

Your app's own preset caps / thermal settings live in your settings as
today; only `mode` is new. Applying a mode means applying that mode's
preset (your values) — see INTEGRATION.md §3.

## State (returned by `MachineGuard.getState()`)

```json
{
  "mode": "normal",
  "label": "Normal mode",
  "thermalGuard": true,
  "backdown": true,
  "presetCapGb": 7.9,
  "reducedGb": 0.5,
  "effectiveCapGb": 7.4,
  "swapUsedMb": 1400,
  "powerW": null,
  "lastAction": "step-down",
  "reason": "swap",
  "at": 1733404800000
}
```

| Field | Type | Notes |
|---|---|---|
| `mode`, `label` | string | `label`: “Normal mode” / “Performance mode” / “Sport+” |
| `thermalGuard` | bool | false only in Sport+ (host app must honour this) |
| `backdown` | bool | true only in Normal |
| `presetCapGb` | number | mode preset currently in force (adopter-supplied) |
| `reducedGb` | number | current back-down amount; 0 outside Normal |
| `effectiveCapGb` | number | `presetCapGb − reducedGb`, ≥ floor; apply at next load boundary |
| `swapUsedMb` | number \| null | last swap reading; null = unreported |
| `powerW` | number \| null | last power reading; null = unreported (common on unified GPUs) |
| `lastAction` | `"step-down" \| "step-up" \| "hold" \| "off"` | result of the last decision |
| `reason` | string | `swap`, `power`, `swap+power`, `recovered`, `cooldown`, `floor`, `recovery-band`, `within-thresholds`, `mode-no-backdown`, `not-polled` |
| `at` | number \| null | timestamp (ms) of last decision; null before first poll |

## Optional HTTP contract (for apps with a local host process)

The Strats' host exposes exactly this; other adopters with a server may
mirror it so front-ends stay dumb:

```
POST /api/machine-guard/settings
  body: { "mode": "normal" }            // capGb/thermal fields optional, host-specific
  resp: 200 { ...state }                // state after applying

GET  /api/machine-guard/state
  resp: 200 { ...state }
```

Rules: GET never mutates. POST with Sport+ from an API client still
requires the *client* to have shown the timed prompt — the endpoint is a
transport, not a substitute for the §6 UX in INTEGRATION.md.

## Decision-function contract (for ports)

`decideBackdown({ mode, swapUsedMb, powerW, reducedGb, presetCapGb, nowMs, lastStepAtMs, defaults? })`
→ `{ mode, reducedGb, effectiveCapGb, action, reason, triggeredBy }`.

- Trigger: `swapUsedMb >= 1024` or `powerW >= 28` (Normal mode only).
- Step-down: `min(stepGb, presetCapGb − floorCapGb − reducedGb)`,
  blocked during cooldown and at the floor.
- Step-up: when `swapUsedMb < 512` (or null) and `powerW < 25` (or null),
  one step per cooldown.
- Otherwise hold (`recovery-band` if a reduction is active, else
  `within-thresholds`).
- Non-Normal modes: `{ action: "off", reducedGb: 0, reason: "mode-no-backdown" }`.
