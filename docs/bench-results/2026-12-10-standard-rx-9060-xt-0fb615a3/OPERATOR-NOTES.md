# Operator notes for run `20261210T094930Z-0fb615a3` (custom track)

The generated files are unedited. Companion run on the same machine, default track: `../2026-12-10-standard-rx-9060-xt-1798ba05/`.

- `results.json` says "release build" and commit `d0974216d`. Those describe the Control (0.1.78). The engine is a source build of main `7db50583b` (0.1.78) with the gfx1200 table of #9194 and four opt-in local changes, all off in this run. It was built with AMD TheRock ROCm SDK wheels `10.2.0a20260930`.
- The track note lists a "tuned DFlash2 drafter (q4_0-selq4)" as a change. It is not: the default run loaded the same file.
- `STRATA_HIP_WMMA` and `STRATA_ROUTE_TAIL_SKIP` can change the answers.
- The expert arena loaded, with `STRATA_RAM_KEEP_GIB=6`. 4,494 experts were in VRAM, with `--vram-reserve-mib 1024` (2,560 by default on this card).
