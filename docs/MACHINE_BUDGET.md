# Machine budget: the part another app can import

`terminal/strata_control/machine_budget.py` is the memory ceiling and the thermal
guard on their own.  It imports nothing from the CLI and nothing from the
desktop shell, and every probe is injectable, so a front end can use it without
taking the rest of Strata with it.

```python
from strata_control import machine_budget as mb

# 1. a hard footprint ceiling: "the engine may use 7.9 GB of this 17.18 GB Mac"
keep_free = mb.keep_free_for_cap(17.18, 7.9)          # -> 9.28
env = {"STRATA_METAL_KEEP_FREE_GB": f"{keep_free:.2f}"}   # the engine's own knob

# 2. say honestly whether a context still fits beside the weights
mb.cap_fits_context(17.18, 7.9, base_gb=4.0, kv_gb=2.1, min_arena_gb=1.0)

# 3. the thermal guard, in one call per poll
guard = mb.ThermalGuard(limit_c=95)
action = guard.observe(mb.probe_thermal_state())      # "ok" | "backoff" | "pause"
mb.apply_action(action, pid)                          # taskpolicy -b, SIGSTOP, SIGCONT
```

`mb.watch(pid, limit_c=95)` loops the last two steps on a thread, and
`mb.guard_engines(95)` starts one such thread per engine process it finds by
name.  `strata launch --thermal-limit 95` and `--max-ram-gb 7.9` are the CLI's
front ends to the same two numbers.

## What the guard can and cannot see

macOS on Apple silicon exposes no die temperature without root.  So the guard
reads `NSProcessInfo.thermalState` (through the ObjC runtime: instant, no
password): `nominal`, `fair`, `serious`, `critical`.  `serious` is the step
where the OS is already shedding work, which is what a 95 °C limit is protecting
against.  A real Celsius reading is available two ways and both are optional:

* `mb.probe_celsius()` runs `powermetrics --samplers smc`, which needs root;
* `pmset -g therm` reports a `CPU_Speed_Limit` on the Intel Macs that have one.

The policy is the same either way: **back off** on the first hot sample
(`taskpolicy -b`: the process yields to everything else), **pause** if it stays
hot (`SIGSTOP`), **resume** after two samples at least 5 °C under the limit.  A
paused engine is always resumed by `ok`, never by `backoff`.

## Why the ceiling has a price

The engine caps its own footprint at `RAM - STRATA_METAL_KEEP_FREE_GB`, and the
expert arena is what is left after the dense weights, the KV cache and the
prompt scratch.  A 7.9 GB ceiling on a 16 GB Mac leaves about 1–4 GB for the
arena at a 32k context, so it is a safe setting, not a fast one: 128k of context
plus a 37 GB model does not fit at 7.9 GB at any arena size.  `cap_fits_context`
is there so a front end can say that before the launch instead of after.

## Measured on the M5 16 GB (Qwen4-35B-A3B)

Qwen4-35B-A3B (UD-Q2_K_XL, 27.7 GB across two shards) runs through the q4_lite
Metal window with its experts streamed from the GGUF — no 28 GB rewrite —
using `--spec 2` and `STRATA_METAL_PREFETCH=10`.  A 64-token greedy
continuation, repeated runs:

| context | arena | decode | planned footprint |
| --- | --- | --- | --- |
| 32k | 7.0 GB | 16.1–16.3 tok/s | 11.9 GB |
| 64k | 6.6 GB | 14.5–17.1 tok/s | 11.9 GB |
| 128k | 6.0 GB | 14.8–15.3 tok/s | 12.1 GB (at the cap) |

32k at 7.0 GB is the reliable 15+ setting and the overnight default.  64k at
6.6 GB doubles the context and averages about the same, but varies more (page
cache and the SSD).  128k sits on the cap and is usable, not the default.  The
engine needs `--expert-profile` (a 40×256 ranking) for `--spec`, and the pack
is built with `tools/iq_pack.py --compat-bf16`, which skips the four fused
Qwen4exp tensors and the in-file MTP block.
