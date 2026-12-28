# Community benchmark: NemoChonk Nano 95B-A7B GSQ-RCO IQ3_S on 2x RX 6900 XT 16 GB (gfx1030), stock main and an opt-in branch

**Evidence status: source builds, not a release.** One column is untouched `main`; the others are a public branch on top of the same commit
whose changes are opt-in and not merged. The suite is `strata bench run` standard-v1. The runner marks every run `nonconforming`: I ran it with
`--skip-model-hash` (the hashes are below), and the branch runs started from a copy of the build outside a git checkout, so the runner did not
find the commit (it is in the table below). All 21 required requests finished in every run.

**Updated 2026-12-28:** the branch columns are new runs of the branch at `979eb1d14`. The `main` column is the run of 2026-12-27; `main` has not
changed since. The first version of this report had the branch at `5a30ac5ac`; its numbers are in the last section.

## Summary

Medians of three requests; temperature 1.0, reasoning `xhigh`, 512-token cap. The DMTP-5 head is loaded in every run.

| | main, one card | branch, one card | branch, two cards (run 1 / run 2) |
|---|---:|---:|---:|
| 4K prompt, tok/s | 618.1 | 1,518.9 | 2,063.0 / 2,069.3 |
| 16K prompt, tok/s | 575.4 | 1,590.9 | 2,896.0 / 2,897.1 |
| first token after the 16K prompt, s | 21.14 | 7.81 | 4.21 / 4.21 |
| decode, short prompt, tok/s | 61.2 | 78.4 | 105.9 / 104.4 |
| decode after 4K, tok/s | 58.7 | 70.2 | 98.0 / 96.2 |
| decode after 16K, tok/s | 58.7 | 68.3 | 95.6 / 93.0 |
| decode in the 12 sanity checks, median (min-max) | 63.2 (55.9-66.6) | 89.4 (72.6-101.3) | 121.6 (104.8-135.4) / 119.3 (107.4-138.7) |
| sanity checks passed | 12/12 | 12/12 | 12/12, 12/12 |
| whole suite after loading | 3 min 52 s | 2 min 14 s | 1 min 27 s / 1 min 29 s |

Against `main` on one card, the branch on two cards reads a 4K prompt 3.3 times as fast and a 16K prompt 5.0 times as fast, and decodes 63 to 73% faster.
On one card the branch reads 2.5 to 2.8 times as fast and decodes 16 to 28% faster.

`NCX_OVERLAP=1` is in the two-card runs and not in the one-card column. One card with it (`data/branch-1card-overlap`, one run): prompt
1,552.9 / 1,593.9 tok/s, decode 70.2 / 68.3 / 68.0. So on this card it helps with the layer split and not without it.

## Not measured, and what limits the comparison

- **`main` runs this engine on one card.** The layer split is an open pull request (#10694), so there is no stock two-card column.
- `main` and each one-card branch setup were run once. The branch runs are from one afternoon, in the order two cards, one card with `NCX_OVERLAP`, one card, two cards. `main` was run the day before.
- K/V differs: the default on `main`, `--kv q8` on the branch. `main` with `--kv q8` was not run.
- `main` was not run with `NCX_SPEC_SAMPLED=1`, `NCX_OVERLAP=1` or `NCX_SERVE_SUPER=1`, which are its own switches. Part of the gap comes from them and not from new code.
- One card decodes slower than two because it holds 32% of the experts in VRAM, against 75% with the split.
- Prompts longer than 16K, pictures, more than one request at a time, other cards, Windows.
- No quality measurement in this suite beyond the 12 sanity checks.

## Hardware and software

| Item | Value |
|---|---|
| GPU | 2x AMD Radeon RX 6900 XT 16 GB (Navi 21, gfx1030, no matrix cores), PCIe 4.0 x8 each, no display attached, stock clocks and power |
| CPU / RAM | Ryzen 5 5600X / 128 GB DDR4-3200 |
| OS / runtime | Ubuntu 26.04, Linux 7.0.0-48-generic with a self-built amdgpu module (one SVM fix), ROCm 10.0 |
| `main` | `464a7bde8c67caf98a65a971fa8bc9856720941c`, `engine/src/nemochonk/hip` built for gfx1030 |
| branch | `979eb1d14f960adaa6ee44406767bc199f031a6e`, [`Vop3p/Strata` `nemochonk-rdna2`](https://github.com/Vop3p/Strata/tree/nemochonk-rdna2), based on that `main` |
| Model | `NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ3_S.gguf`, 39,965,122,144 bytes, sha256 `39f1a2f2c07d827973a198e65a7ede995d5e137cf6562e0012c11c0c21276409` |
| DMTP-5 head | `NemoChonk-Nano-95B-A7B-DMTP5.strata`, sha256 `af6e03223b72cf7533fee38bd378751f35c94bb081b6051ea75d68ab227aa86a` |

## Settings

Context 131072, one request at a time. Exact arguments and environment: `data/*/server-config.json`.

- `main`: `--dmtp5` and nothing else.
- Branch, both setups: `--kv q8 --copy-window 256`, `NCX_SPEC_MTP=1 NCX_SPEC_MTPGATE=0 NCX_SPEC_SAMPLED=1 NCX_MQA_R2=1 NCX_IDX_R2=1 NCX_HIP_IQ_2D=1 NCX_HIP_IQ_2D_COLWAVE=1` and `NCX_ROCBLAS_TUNING` pointing at `data/rocblas-tuning-gfx1030-5.6.0.txt`.
- Branch, one card: plus `NCX_SERVE_SUPER=1`.
- Branch, two cards: plus `--layer-split 20 --split-device 1 --vram-gib 16` and `NCX_TMAX=2048 NCX_ELASTIC_POOL=1 NCX_OVERLAP=1`.

Each card had 15.2 to 15.6 GiB in use after loading.

## What the branch changes

| Part | What it does |
|---|---|
| #11686, #11609, #11685, #11698 (Alon-W), open pull requests taken into the branch | RDNA2 prompt and decode kernels |
| #11918 (Alon-W), taken into the branch; the token order inside a group is made fixed, and `NCX_HIP_IQ_2D_COLWAVE=1` skips waves that hold only padding | `NCX_HIP_IQ_2D=1`: 2D expert kernels for prompt groups of more than 16 tokens |
| #11923, #11941, #11912, #11932 (Alon-W), taken into the branch | decode and verify kernels |
| #10694 (ShualYearot), taken into the branch and opened to the HIP build and GGUF files | `--layer-split 20 --split-device 1`: blocks 0 to 19 on card 0, 20 to 39 on card 1, each card with its own expert pool |
| #11637 (ShualYearot), taken into the branch and opened to the HIP build and the layer split | `--copy-window 256`: long verify windows for answers that repeat text of the request; this suite has none |
| `NCX_ROCBLAS_TUNING=<file>` | the FP16 trunk products take the rocBLAS solution a table names; the table is valid for gfx1030 with rocBLAS 5.6.0.8d1ae90e only |
| `NCX_ELASTIC_POOL=1` | with the layer split, K/V takes VRAM as the conversation grows and not at start |
| `--kv` on the later stage | the split did not pass the K/V type to the second card, which stayed BF16 |
| `NCX_MQA_R2=1` (#12018) | prompt attention over the int8 K/V in a one-wave kernel, laid out after #10118 |
| `NCX_IDX_R2=1` (#12017) | the prompt's indexer scores in a one-wave kernel |

`NCX_TMAX`, `NCX_SPEC_MTP`, `NCX_SPEC_MTPGATE`, `NCX_SPEC_SAMPLED`, `NCX_OVERLAP` and `NCX_SERVE_SUPER` are switches `main` already has. The new switches are off by default.
The branch also holds picture and conversation-parking work that this suite does not use.

## Reproduce

```sh
cmake -S engine/src/nemochonk/hip -B build-ncx -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH=/opt/rocm \
  -DCMAKE_HIP_COMPILER=/opt/rocm/llvm/bin/clang++ -DNC_HIP_ARCH=gfx1030
cmake --build build-ncx --target ncx          # writes build-ncx/strata-nemochonk
# serve with data/branch-2cards-1/server-config.json, then
strata bench run --url http://127.0.0.1:8089 --track custom --quantization GSQ-RCO-IQ3_S
```

In the engine log of a branch run, look for `KV cache type: q8_0`, one `NCX_MQA_R2`, one `NCX_IDX_R2` and one `NCX_ROCBLAS_TUNING` line for each card, and one `NCX_HIP_IQ_2D=1` line.
`NCX_OVERLAP` prints no line.

## Data

`data/main-1card` (2026-12-27), `data/branch-1card`, `data/branch-1card-overlap`, `data/branch-2cards-1`, `data/branch-2cards-2` (2026-12-28): the runner's
`results.json`, `outputs.jsonl`, `config.json` and `README.md` unchanged, the server configuration with the model and build folders replaced by `MODELS/` and
`BUILD/`, and the engine's log with the same replacements and the run folder as `RUN/`. `data/rocblas-tuning-gfx1030-5.6.0.txt` is the table the branch runs used.

## The first version of this report

The branch at `5a30ac5ac`, 2026-12-27, same suite and settings without the 2D kernels, the table, `NCX_SPEC_SAMPLED`, `NCX_OVERLAP`, `NCX_SERVE_SUPER`,
`NCX_ELASTIC_POOL` and `--copy-window`: one card 1,304.0 / 1,238.8 tok/s prompt and 62.1 / 58.8 / 58.9 decode; two cards 1,593.9 / 2,354.9 and 67.8 / 64.3 / 63.7.
Those files are in this pull request's history.

Developed with an AI coding assistant; every number above was measured on the machine described here.
