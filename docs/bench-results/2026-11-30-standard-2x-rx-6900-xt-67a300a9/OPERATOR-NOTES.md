# Operator notes for run `20261130T032321Z-67a300a9`

Two cards, main (#7519 switches off). Differs from M2i only by the six #7519 switches being off.

## Machine

- 2x AMD Radeon RX 6900 XT (gfx1030, 16 GB each), 245 W power cap, stock voltage, PCIe 4.0 x8 per card; the one-card runs use GPU 0 and leave the other card idle.
- Ryzen 5 5600X, 128 GB DDR4-3200 (4 DIMMs), model files on an NVMe SSD.
- Ubuntu 26.04, kernel 7.0.0-44-generic, ROCm 10.0.
- No other client used the server during the run; no display attached to either card.

## Build

Source build of upstream `main` 8db8753d5 plus draft PR #7519 (5dec392d9, opt-in dense prompt GEMMs as W8A8 int8 on `v_dot4`, off unless `STRATA_DENSE_I8=1`). With the #7519 switches off the engine runs main's code paths.
CMake: `-DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_HIP=ON -DCMAKE_HIP_ARCHITECTURES=gfx1030 -DSTRATA_AMD_COMMUNITY_TUNING=ON -DSTRATA_GEOMETRY=flash_next -DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_OWN_CPU_QUANT=ON -DSTRATA_Q6K_EXPERTS=ON`, ROCm 10.0 clang.

The runner takes the Strata commit from `terminal/.git` or `terminal/COMMIT`; in a source checkout `.git` sits one level up, so a `terminal/COMMIT` file with the checkout's `HEAD` (5dec392d9f45707af7823c928b6d914eabc0cab7) was written before the run.

## Configuration

`engine-config.json` is the engine configuration as run (the `serve/server.py` config, home folder replaced with `<user>`; the runner's own `config.json` only records what the server exposes). It is this box's hand-tuned 256K production configuration reduced to what main has: the 35 of its environment switches that exist on main are kept (with `STRATA_HIP_ADAPT_KERNEL_COPY=0` and main's own rocBLAS table), plus `STRATA_HIP_DYNAMIC_QUEUES=1`: 36 in all. Engine flags: `--spec 3 --spec-min-p 0.6 --pipeline-windows 2 --prefill 16384 --prefill-pipe 1600 --mtp-q4 head`, KV int8 with 32,768 tokens resident, conversation cache 0, `--expert-cache auto` with an expert profile from this box, 262,144 context, vision off, one slot.

## How this run was made

The engine was started cold by `serve/server.py --engine strata --config config.json` (the tree's own server), and `strata bench run --url http://127.0.0.1:8089 --track custom --optional-concurrency` ran as the first client right after it reported ready. The full command and track notes are in `results.json`. The generated `README.md`, `results.json`, `outputs.jsonl`, `config.json` and `provenance/` are unedited; in `engine.log` and `engine-config.json` the home folder is replaced with `<user>`. One run per configuration, in the order M2o, M2i, M1o, M1i, P2, P1 within about 50 minutes (M2o repeated at the end, see below).

## Repeat

The first M2o run (21:37 local) was nonconforming only because the commit file was not yet in place (12/12, prompt 4K / 16K 1,162 / 1,710 tok/s). It was repeated with the commit file after P1; this folder is the repeat (1,161 / 1,703). The first run is not included; its numbers are within 0.4% of the repeat.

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
