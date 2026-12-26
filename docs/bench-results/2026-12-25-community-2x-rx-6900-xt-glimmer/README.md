# Community benchmark: Muse-Glimmer 1.5 30B GSQ-RCO IQ3_S on 2x RX 6900 XT 16 GB (gfx1030), stock main and an opt-in branch

**Evidence status: source builds, not a release.** Two columns are untouched `main`; the others are a public branch on top of the same commit
whose changes are all opt-in and not merged. The suite is `strata bench run` standard-v1, but the runner marks every run `nonconforming`:
it counts Glimmer's ordinary prefix reuse as "unexpected reuse of the user payload" (the same finding as #11251), and I ran it with
`--skip-model-hash` (the hashes are below). All 21 required requests finished in all five runs.

## Summary

Medians of three requests; temperature 1.0, reasoning `xhigh`, 512-token cap. The DFlash-2 drafter is loaded except where the column says so.

| | main, two cards, defaults | main, two cards, no drafter | branch, two cards (run 1 / run 2) | branch, one card |
|---|---:|---:|---:|---:|
| 4K prompt, tok/s | 129.1 | 132.0 | 747.5 / 742.9 | 454.3 |
| 16K prompt, tok/s | 127.3 | 128.6 | 925.2 / 920.0 | 446.5 |
| decode, short prompt, tok/s | 17.1 | 27.8 | 64.0 / 63.5 | 47.2 |
| decode after 4K, tok/s | 15.2 | 25.1 | 56.8 / 56.6 | 42.1 |
| decode after 16K, tok/s | 15.6 | 24.6 | 59.2 / 58.8 | 41.2 |
| decode in the 12 sanity checks, median (min-max) | 26.5 (20.4-54.2) | 27.4 (24.6-29.0) | 91.3 (72.1-133.3) / 90.8 (71.6-131.8) | 66.7 (51.4-99.4) |
| sanity checks passed | 11/12 | 11/12 | 11/12, 11/12 | 11/12 |
| whole suite after loading | 16 min 16 s | 14 min 19 s | 3 min 9 s / 3 min 10 s | 5 min 9 s |

T3 (tool arguments) fails in all five runs. Against `main` without the drafter, its faster setting here, the branch on two cards decodes 2.3 to 2.4 times as fast.

## Not measured, and what limits the comparison

- **`main`'s defaults are not its best decode setting on this card**: 15 drafts a round, and a width-16 verification reads the weights six
  times (see below). The second column is the same build without `--draft`.
- Each `main` setting was run once. The order was branch, main, branch, branch on one card, and main without the drafter five hours later.
- K/V differs: `--kv auto` on `main`, `--kv q8_0` on the branch.
- Prompts longer than 16K, vision, more than one request at a time, other cards, Windows. No Golden-36 run.
- Quality beyond the 12 sanity checks was checked outside this suite and is not part of this data: teacher-forced NLL of each step of the branch
  against the path it replaces, on 3K-token prompts and, for the attention and the decode steps, also after 31K tokens. The differences were at most 0.003 nats.

## Hardware and software

| Item | Value |
|---|---|
| GPU | 2x AMD Radeon RX 6900 XT 16 GB (Navi 21, gfx1030, no matrix cores), PCIe 4.0 x8 each, no display attached, stock clocks and power |
| CPU / RAM | Ryzen 5 5600X / 128 GB DDR4-3200 |
| OS / runtime | Ubuntu 26.04, Linux 7.0.0-48-generic with a self-built amdgpu module (one SVM fix), ROCm 10.0 |
| `main` | `464a7bde8c67caf98a65a971fa8bc9856720941c`, `engine/src/glimmer` built for gfx1030 |
| branch | `47979c1cbc0bf15a36dcea4bd545bd42fefc001a`, [`Vop3p/Strata` `glimmer-rdna2`](https://github.com/Vop3p/Strata/tree/glimmer-rdna2), based on that `main` |
| Model | `Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_S.gguf`, sha256 `646f88d3fc5837a5d1c2a5e698c26669c800ca3a693ad069301708849ea984a5` |
| Drafter | `dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf`, sha256 `c3e5501f312c505bd77debe4094e45a192aa7b06ec0d7e3a7a3ce0492b15d076` |

## Settings

Context 131072, one slot. Exact arguments and environment: `data/*/server-config.json`.

- `main`: `--gpus 2 --kv auto` (the layer split), with and without `--draft`.
- Branch, two cards: `--gpus 1 --kv q8_0 --draft-k 7`, `STRATA_GLIMMER_I8_PREFILL=2 STRATA_GLIMMER_PA_RDNA2=2 STRATA_GLIMMER_DP=1 STRATA_GLIMMER_TP=1`.
  `--gpus 1` is right: each card holds all the weights.
- Branch, one card: the same without `_DP` and `_TP`.

## What the branch changes

| Switch | What it does |
|---|---|
| `STRATA_GLIMMER_I8_PREFILL=1` | prompt matrix products with int8 dot products on the GGUF rows |
| `=2` | also drafts and verification: 4 to 16 columns with one read of the weights (`main` does three columns at a time) |
| `STRATA_GLIMMER_PA_RDNA2` | attention with packed FP16 dot products, after #10118 (`=1` prompts, `=2` also decode steps) |
| `STRATA_GLIMMER_DP=1` | the prompt's chunks go to two cards in turn, K/V rows copied layer by layer |
| `STRATA_GLIMMER_TP=1` | decode steps on two cards, half the output rows each |
| `--draft-k 7` | on HIP, `main` silently uses 15 when 7 is asked for |

The branch also contains the draft sampling of #11602; it was off here. The int8 parts overlap with #11436, #11292 and #11601.

## Reproduce

```sh
cmake -S engine -B build-q4_lite -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_HIP=ON -DSTRATA_ENABLE_CUDA=OFF -DCMAKE_HIP_ARCHITECTURES=gfx1030 \
  -DSTRATA_GEOMETRY=q4_lite -DSTRATA_HIP_WAVE32_GFX103=ON -DSTRATA_BUILD_TESTS=ON
cmake --build build-q4_lite --target i8_rows_bench          # builds the kernels library the next step links
cmake -S engine/src/glimmer -B build-glimmer -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_HIP=ON -DSTRATA_ENABLE_CUDA=OFF -DCMAKE_HIP_ARCHITECTURES=gfx1030 \
  -DSTRATA_GLIMMER_KERNELS_LIB="$PWD/build-q4_lite/libstrata_kernels.a;$PWD/build-q4_lite/libstrata_core.a"
cmake --build build-glimmer
# serve with data/branch-2cards-1/server-config.json, then
strata bench run --url http://127.0.0.1:8089 --track custom --quantization GSQ-RCO-IQ3_S
```

## Data

`data/main-2cards`, `data/main-2cards-nodraft`, `data/branch-2cards-1`, `data/branch-2cards-2`, `data/branch-1card`: the runner's `results.json`, `outputs.jsonl`, `config.json` and
`README.md` unchanged, the server configuration with the model folder replaced by `MODELS/`, and the engine's own log lines.

Developed with an AI coding assistant; every number above was measured on the machine described here.
