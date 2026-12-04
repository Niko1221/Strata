# Operator notes for run `20261130T173816Z-cbaab89f`

Two cards, local patch stack with DP RoPE-table sharing. The same build and configuration as [`1b5e5a37`](../2026-11-30-standard-2x-rx-6900-xt-1b5e5a37/) plus one change; run about 14 hours later, after this box's production moved to it.

## Machine

- 2x AMD Radeon RX 6900 XT (gfx1030, 16 GB each), 245 W power cap, stock voltage, PCIe 4.0 x8 per card; the one-card runs use GPU 0 and leave the other card idle.
- Ryzen 5 5600X, 128 GB DDR4-3200 (4 DIMMs), model files on an NVMe SSD.
- Ubuntu 26.04, kernel 7.0.0-44-generic, ROCm 10.0.
- No other client used the server during the run; no display attached to either card.

## Build

This box's production build `strata-0217i8r-a404e076`: the `strata-0217i8-e9d69da0` build of `1b5e5a37` plus
[`patches/strata/0007`](https://github.com/Vop3p/dual-6900xt-flash-next-tuning/tree/main/patches/strata) (two commits, `engine/src/program/generate.cpp` only, also the branch [`Vop3p/Strata:prod/0217i8r`](https://github.com/Vop3p/Strata/tree/prod/0217i8r)):

- `STRATA_DP_ROOM_ROPE_SHARE=1`: with `STRATA_DP_LAZY=1`, each two-card prompt read builds the other card's session in borrowed slots. That session used to rebuild two 262K-position RoPE tables on the host in float64 (about 215 ms each, one card after the other) on every read; it now shares the table the card already has. Generated text is byte-identical with the switch on and off under a fixed-slot recipe.
- The same switch frees the previous read's pinned staging buffers and state array, which were leaked once per two-card read.

It is not an upstream commit, so the runner found no commit and marked the run **nonconforming**; that is the only reason listed. The client (`strata bench`) was main 8db8753d5, as for the other runs in this set.

## Configuration

`engine-config.json` (the `serve/server.py` config, home folder replaced with `<user>`; the runner's own `config.json` only records what the server exposes) is `1b5e5a37`'s configuration plus `STRATA_DP_ROOM_ROPE_SHARE=1` (65 environment switches), vision off, one slot. The engine log shows the switch's confirmation line and the freed buffers.

## How this run was made

As for `1b5e5a37`: the engine was started cold by `serve/server.py --engine strata --config config.json`, and `strata bench run --url http://127.0.0.1:8089 --track custom --optional-concurrency` ran as the first client right after it reported ready. The generated `README.md`, `results.json`, `outputs.jsonl`, `config.json` and `provenance/` are unedited; in `engine.log` and `engine-config.json` the home folder is replaced with `<user>`.

Only the 16K prompt is long enough for the two-card read (it starts at 9,216 tokens), so 4K is expected to match `1b5e5a37` and does (1,395 against 1,388). At 16K the read went from 2,403 to 2,623 tok/s (+9%). On this box, with the production benchmark (`bench/benchmark.py` in the tuning repository, two cold starts per side, same binary, switch off/on), the change measured 16K +8.5% / +9.9%, 32K +4.5% / +5.3%, 128K +1.1% / +1.6%, 4K unchanged. Decode differences between these single runs (sampling at temperature 1.0) are within their ranges.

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
