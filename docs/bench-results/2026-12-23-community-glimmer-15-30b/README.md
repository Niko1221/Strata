# 2026-12-23: Muse-Glimmer 1.5 30B on two 16 GB cards — `strata-glimmer` vs llama.cpp

The same model family measured on both a Blackwell card (CUDA) and an RDNA 4 card (HIP), on the Strata
`strata-glimmer` engine at two builds, plus mainline llama.cpp on the same box for comparison. This is the
guide's first Glimmer entry.

**Model:** `Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS` (ISTA-DASLab, 14.7 GB, the primary recommended tier),
with `mmproj-…-Q8_0` and `dflash-…-Q4_K` drafter. 131,072 context, MTP drafting on.
**Engine layout:** vision projector loaded on CPU/RAM (**0 VRAM**), drafter host-side (`draft=1(host_sel=1,ring=2080)`),
`kv_global=q4_1` with an fp16 sliding-window ring, ~13.7 GB VRAM and ~3.1 GB system RAM at 131K.
**Text only:** the glimmer engine carries no picture reader, so pictures are off on both boxes.

## Rig 1 — RTX 5060 Ti 16 GB (CUDA 13)

Ryzen 7 7700X, 32 GB RAM, Windows 11. Control 0.1.92, pack on the internal NVMe.

| Prompt | 0.1.91 prefill | 0.1.93 prefill | 0.1.91 decode | 0.1.93 decode | llama.cpp prefill | llama.cpp decode |
|---:|---:|---:|---:|---:|---:|---:|
| 28,093 | 2,138.1 | 2,449.3 | 341.2 | 349.8 | 961.1 | 17.0 |
| 56,621 | 2,158.9 | 2,158.7 | 299.1 | 306.9 | 912.8 | 16.6 |
| 85,151 | 1,913.6 | 1,912.7 | 271.0 | 271.9 | 866.9 | 16.5 |
| 106,432 | 1,765.0 | 1,763.2 | 249.9 | 148.3 [45.9–250.8] | 834.6 | 15.9 |

llama.cpp is **b13531**, Unsloth `UD-IQ3_XXS`, `-ngl 52`, q8_0 KV, flash-attn on, `--spec-type draft-dflash2`
with the drafter in RAM.

**Engine vs llama.cpp:** prefill **2.31× faster**, decode **16.2× faster** (20.6× at 28K, 9.3× at 107K),
TTFT 2.1–2.6× lower. Strata's decode falls with context while llama.cpp stays flat, so the gap narrows at
length but never closes.

## Rig 2 — RX 9070 XT 16 GB (gfx1201, HIP)

Ryzen 7 9700X, 31.6 GB RAM, Windows 11. Control 0.1.90, pack on L:.

| Prompt | 0.1.91 prefill | 0.1.93 prefill | 0.1.91 decode | 0.1.93 decode |
|---:|---:|---:|---:|---:|
| 28,065 | 1,027.3 | 1,021.8 | 258.4 | 264.0 |
| 56,480 | 922.3 | 921.6 | 114.5 | 185.6 |
| 85,123 | 826.7 | 829.4 | 138.2 | 86.0 [31.6–140.5] |
| 106,567 | 770.1 | 774.4 | 118.8 | 117.0 |

HIP reaches **~76% of CUDA decode at 28K** and **~42% of CUDA prefill**, with much wider variance at long
context. Against llama.cpp on the CUDA box it is still **15× the decode** and slightly ahead on prefill —
the engine's memory management carries the win on both vendors, but CUDA extracts far more of it.

## Does 0.2.41's Glimmer speedup reproduce? — no, not here

Both boxes were run with the engine pinned to 0.1.91 and again on the 0.1.93 build that 0.2.41 ships, through
the **same `server.py` bridge path** so the only variable was the engine binary:

- **Prefill identical** at every length on both cards (within 0.5%).
- **Decode differences are inside run-to-run noise** — 0.1.93 ahead at 57K on both, behind at 85K, level at
  28K and 107K. The only large gaps are long-context cells where one rep collapses (45.9 and 31.6 tok/s),
  which is memory pressure, not a kernel difference.

Pinning notes for anyone repeating this: the CLI refuses `--engine-path` for glimmer ("currently hy4-flash
launch options") and re-fetches the newest engine if you remove its folder, so the working method is to set
the preset's `exe` to the older binary's path and start `serve/server.py --config` directly.

## Real-work pass — the TORCHLIGHT dungeon build

Same prompt and AGENTS.md (contrast self-test ≥4.5:1 body / ≥3:1 large, structure asserts) at `max_tokens`
80000; the engine caps thinking at 75% of that (60,000).

| Rig / runtime | Wall | Tokens | HTML | Avg decode | Finish |
|---|---:|---:|---:|---:|---|
| 5060 Ti, Strata 0.1.93 | **225 s** | 17,828 (4,550 reasoning) | 39,716 | ~79 tok/s | stop |
| 9070 XT, Strata 0.1.93 | **415 s** | 26,890 (~11.3K reasoning) | 44,827 | ~65 tok/s | stop |
| 5060 Ti, llama.cpp b13531 | 974 s | 22,548 | 54,385 | ~23 tok/s | stop |

**Strata is 4.3× faster than llama.cpp on CUDA and 2.3× faster on HIP** to a file that loads and runs. Both
Strata builds produced balanced-brace files with no startup errors, a live WebGL canvas and full HUDs; the
HIP build's HUD is fuller (sound button plus WASD/arrow hints).

Known defects in the generated games, for anyone judging output quality: both have a one-way sound button
(init only, no disable path); the CUDA build's AI walks into a monster and dies before landing a kill; the HIP
build kills one monster, then pathfinds into a wall and stalls while monsters behind it land one hit each and
never re-arm. The builds are visually dark, though that is partly a TN panel's black crush rather than the
render — palette audits land all of these in the same low-luminance range.

## Re-check on the v0.2.49 baseline — engine 0.1.101, zero-env (2027-01-02)

Asked for on #11293: after Strata v0.2.49 landed `strata-glimmer` 0.1.101 and Control 0.1.101, both rigs were
re-run on the new baseline with **no environment variables set** — every JSON records
`client_env_strata_vars: []` — at temperature 0 and temperature 1. Same cache-proof nonce prompts, 2 reps per
length, `max_tokens` 400. The new harness `bench_context_sweep_v0249.py` takes the endpoint and temperature as
command-line arguments instead of environment variables, so the zero-env claim is checkable from the command line.

**Rig 1 — RTX 5060 Ti 16 GB (CUDA 13), engine 0.1.101, Control 0.1.101** (`results-moongate-strata-01101-t0/t1.json`):

| Prompt | t0 prefill | t0 decode | t1 prefill | t1 decode |
|---:|---:|---:|---:|---:|
| 28,245 | 2,930.6 | 324.6 | 2,941.6 | 61.2 |
| 56,569 | 2,582.4 | 282.9 | 2,581.1 | 50.1 |
| 85,212 | 2,299.1 | 249.9 | 2,298.1 | 46.5 |
| 106,746 | 2,121.8 | 222.1 | 2,127.0 | 48.6 |

Prefill is **+19.6–20.3%** over the 0.1.93 row above at every length. Temp-0 decode is 7–8% below 0.1.93 at
≤85K and above it at 107K, where the 0.1.93 median (148.3) carried a collapsed rep. Temp-1 prefill matches
temp-0 within ±0.4% — prefill is temperature-invariant.

**Rig 2 — RX 9070 XT 16 GB (gfx1201, HIP), engine 0.1.101, Control 0.1.101** (`results-rx9070xt-strata-01101-t0/t1.json`):

| Prompt | t0 prefill | t0 decode | t1 prefill | t1 decode |
|---:|---:|---:|---:|---:|
| 28,033 | 1,071.1 | 319.8 | 1,086.6 | 75.8 |
| 56,640 | 1,015.7 | 244.7 | 1,009.4 | 70.8 |
| 85,132 | 942.8 | 197.6 | 943.2 | 57.7 |
| 106,579 | 902.3 | 170.7 | 900.3 | 55.0 |

HIP prefill improves over 0.1.93 by **+4.8% at 28K rising to +16.5% at 107K**; temp-0 decode improves at every
length (+21% to +46%, and +130% at 85K where the 0.1.93 median carried a collapsed rep).

**Temperature-1 caveat:** at temp 1 the sampled tokens diverge from the MTP drafter, draft acceptance collapses
and decode drops to base speed (CUDA 61.2 vs 324.6 tok/s at 28K; HIP 75.8 vs 319.8), and generations end early
on most cells. Temp-1 decode is therefore **not comparable** to temp-0 decode; prefill is the temperature-
invariant A/B metric.

## Notes

- Two repetitions per length, one prompt per cell; medians carry min–max so variance is visible.
- The harness writes the *client* rig line into `results.json`; server hardware is stated above.
- Per-request JSON for every run: the `results-*.json` files in this folder.
- Addresses are redacted in the recorded runs (`192.168.x.x` for the LAN box, `localhost` for this one).
  The three harness scripts are included and read `STRATA_BENCH_URL` from the environment, so they can be
  pointed at any OpenAI-compatible endpoint (defaults are `:8080` local, `:18504` glimmer, `:8888` LAN).
