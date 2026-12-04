# Operator notes for run `20261130T030827Z-1b5e5a37`

Two cards, local patch stack (v0.2.17). Two cards, layer split 27/21, prompts of 9,216 tokens and more read by both cards together.

## Machine

- 2x AMD Radeon RX 6900 XT (gfx1030, 16 GB each), 245 W power cap, stock voltage, PCIe 4.0 x8 per card; the one-card runs use GPU 0 and leave the other card idle.
- Ryzen 5 5600X, 128 GB DDR4-3200 (4 DIMMs), model files on an NVMe SSD.
- Ubuntu 26.04, kernel 7.0.0-44-generic, ROCm 10.0.
- No other client used the server during the run; no display attached to either card.

## Build

This box's production build `strata-0217i8-e9d69da0`: upstream v0.2.17 (12d491da4) plus a local patch stack, published as
[`patches/strata/0005` and `0006`](https://github.com/Vop3p/dual-6900xt-flash-next-tuning/tree/main/patches/strata) (on-demand data-parallel prompt reading on two cards, a batch of gfx1030 kernels, slot / hc int8-only / VRAM calibration changes, decode fusions, int8 expert variants, and the dense prompt GEMMs of #7519 ported to 0.2.17), with a locally tuned rocBLAS table. Same CMake options as the main build plus `-DSTRATA_BUILD_TESTS=ON`.
It is not an upstream commit, so the runner found no commit and marked the run **nonconforming**; that is the only reason listed. The client (`strata bench`) was main 8db8753d5, the same as for the main runs.

## Configuration

`engine-config.json` is the production configuration as run (the `serve/server.py` config, home folder replaced with `<user>`; the runner's own `config.json` only records what the server exposes) (64 environment switches, several of which exist only in the patch stack), with vision off, one slot and `--batch-mtp` removed so it matches the main runs. Engine flags otherwise as in the main runs.

## How this run was made

The engine was started cold by `serve/server.py --engine strata --config config.json` (the tree's own server), and `strata bench run --url http://127.0.0.1:8089 --track custom --optional-concurrency` ran as the first client right after it reported ready. The full command and track notes are in `results.json`. The generated `README.md`, `results.json`, `outputs.jsonl`, `config.json` and `provenance/` are unedited; in `engine.log` and `engine-config.json` the home folder is replaced with `<user>`. One run per configuration, in the order M2o, M2i, M1o, M1i, P2, P1 within about 50 minutes (M2o repeated at the end, see below).

## All runs in this set

| Run | Configuration | Status | Prompt 4K / 16K tok/s | Decode short / 4K / 16K tok/s |
|---|---|---|---|---|
| [`67a300a9`](../2026-11-30-standard-2x-rx-6900-xt-67a300a9/) | two cards, main (#7519 switches off) | complete | 1,161 / 1,703 | 91.8 / 80.2 / 76.0 |
| [`e7792053`](../2026-11-30-standard-2x-rx-6900-xt-e7792053/) | two cards, main + #7519 on | complete | 1,318 / 1,896 | 87.7 / 85.3 / 85.3 |
| [`1b5e5a37`](../2026-11-30-standard-2x-rx-6900-xt-1b5e5a37/) | two cards, local patch stack (v0.2.17) | nonconforming | 1,388 / 2,403 | 88.2 / 86.6 / 94.4 |
| [`cbaab89f`](../2026-11-30-standard-2x-rx-6900-xt-cbaab89f/) | two cards, local patch stack + DP RoPE-table sharing (17:38Z, later the same day) | nonconforming | 1,395 / 2,623 | 92.7 / 83.1 / 85.4 |
| [`a51931cf`](../2026-11-30-standard-rx-6900-xt-a51931cf/) | one card, main (#7519 switches off) | complete | 1,043 / 1,344 | 51.5 / 47.4 / 48.1 |
| [`a283558b`](../2026-11-30-standard-rx-6900-xt-a283558b/) | one card, main + #7519 on | complete | 1,055 / 1,636 | 51.5 / 48.8 / 49.9 |
| [`cc92b433`](../2026-11-30-standard-rx-6900-xt-cc92b433/) | one card, local patch stack (v0.2.17) | nonconforming | 1,079 / 1,726 | 55.5 / 51.1 / 55.4 |

Medians of three repetitions each, from the runner's summary. Single runs, not interleaved pairs: differences of a few percent between runs are within what this box shows between sessions.
