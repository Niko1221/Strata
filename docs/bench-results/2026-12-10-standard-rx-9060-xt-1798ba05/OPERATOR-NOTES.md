# Operator notes for run `20261210T094215Z-1798ba05` (default track)

The generated files are unedited. Companion run on the same machine, custom track: `../2026-12-10-standard-rx-9060-xt-0fb615a3/`.

- The config is a copy of the one the app wrote for this PC, with my own additions removed: engine arguments (`--draft-model`, `--spec`, `--vram-reserve-mib`), the thinking budget and the environment switches. Only the app's `STRATA_RAM_KEEP_GIB=8` was kept.
- `config.json` names the drafter pack `qwen3.8-flash-next-dflash2.q4_0.pack`. The engine loaded `qwen3.8-flash-next-dflash2.q4_0-selq4.pack` (see `engine.log`): Auto picks it when the engine can read it.
- The expert arena did not load. With the 8 GiB RAM reserve it was 1.86 GiB short, so the engine used its file-backed mode with 42.4 GiB of experts in RAM. Giving the PLE table's lock back did not raise the available RAM (52.98 GiB before and after), as in #8918.
- 3,653 experts were in VRAM.
