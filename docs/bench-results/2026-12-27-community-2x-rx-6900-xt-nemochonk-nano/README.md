# Community benchmark: NemoChonk Nano 95B-A7B GSQ-RCO IQ3_S on 2x RX 6900 XT 16 GB (gfx1030), stock main and an opt-in branch

**Evidence status: source builds, not a release.** One column is untouched `main`; the others are a public branch on top of the same commit
whose changes are opt-in and not merged. The suite is `strata bench run` standard-v1. The runner marks every run `nonconforming`: I ran it with
`--skip-model-hash` (the hashes are below), and the branch runs started from a copy of the build outside a git checkout, so the runner did not
find the commit (it is in the table below). All 21 required requests finished in all four runs.

## Summary

Medians of three requests; temperature 1.0, reasoning `xhigh`, 512-token cap. The DMTP-5 head is loaded in every run.

| | main, one card | branch, one card | branch, two cards (run 1 / run 2) |
|---|---:|---:|---:|
| 4K prompt, tok/s | 618.1 | 1,304.0 | 1,593.9 / 1,594.7 |
| 16K prompt, tok/s | 575.4 | 1,238.8 | 2,354.9 / 2,356.8 |
| first token after the 16K prompt, s | 21.14 | 9.92 | 5.16 / 5.16 |
| decode, short prompt, tok/s | 61.2 | 62.1 | 67.8 / 67.9 |
| decode after 4K, tok/s | 58.7 | 58.8 | 64.3 / 64.3 |
| decode after 16K, tok/s | 58.7 | 58.9 | 63.7 / 63.8 |
| decode in the 12 sanity checks, median (min-max) | 63.2 (55.9-66.6) | 64.1 (56.0-67.4) | 68.3 (64.1-69.9) / 68.3 (64.1-69.9) |
| sanity checks passed | 12/12 | 12/12 | 12/12, 12/12 |
| whole suite after loading | 3 min 52 s | 2 min 42 s | 2 min 6 s / 2 min 6 s |

Against `main` on one card, the branch on two cards reads a 4K prompt 2.6 times as fast and a 16K prompt 4.1 times as fast, and decodes 8 to 11% faster.
On one card the branch reads 2.1 to 2.2 times as fast and decodes at the same speed.

## Not measured, and what limits the comparison

- **`main` runs this engine on one card.** The layer split is an open pull request (#10694), so there is no stock two-card column.
- `main` and the one-card branch were run once each. The order was branch on two cards, `main`, then 50 minutes later branch on two cards again and branch on one card.
- K/V differs: the default on `main`, `--kv q8` on the branch. `main` with `--kv q8` was not run.
- Decode here is sampling at temperature 1. Outside this suite, greedy requests on the same two-card setup wrote at 80 to 100 tok/s. Why sampling does not get that was not investigated.
- Prompts longer than 16K, pictures, more than one request at a time, other cards, Windows.
- No quality measurement beyond the 12 sanity checks. In particular, int8 K/V was not compared with the default K/V on NLL.

## Hardware and software

| Item | Value |
|---|---|
| GPU | 2x AMD Radeon RX 6900 XT 16 GB (Navi 21, gfx1030, no matrix cores), PCIe 4.0 x8 each, no display attached, stock clocks and power |
| CPU / RAM | Ryzen 5 5600X / 128 GB DDR4-3200 |
| OS / runtime | Ubuntu 26.04, Linux 7.0.0-48-generic with a self-built amdgpu module (one SVM fix), ROCm 10.0 |
| `main` | `464a7bde8c67caf98a65a971fa8bc9856720941c`, `engine/src/nemochonk/hip` built for gfx1030 |
| branch | `5a30ac5ac66ca468e6f33d7c0c40ae5cd00c50b8`, [`Vop3p/Strata` `nemochonk-rdna2`](https://github.com/Vop3p/Strata/tree/nemochonk-rdna2), based on that `main` |
| Model | `NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ3_S.gguf`, 39,965,122,144 bytes, sha256 `39f1a2f2c07d827973a198e65a7ede995d5e137cf6562e0012c11c0c21276409` |
| DMTP-5 head | `NemoChonk-Nano-95B-A7B-DMTP5.strata`, sha256 `af6e03223b72cf7533fee38bd378751f35c94bb081b6051ea75d68ab227aa86a` |

## Settings

Context 131072, one request at a time. Exact arguments and environment: `data/*/server-config.json`.

- `main`: `--dmtp5` and nothing else.
- Branch, one card: `--kv q8`, `NCX_SPEC_MTP=1 NCX_SPEC_MTPGATE=0 NCX_MQA_R2=1 NCX_IDX_R2=1`.
- Branch, two cards: the same plus `--layer-split 20 --split-device 1 --vram-gib 16` and `NCX_TMAX=2048`.

Each card had 15.2 to 15.6 GiB in use after loading. With the split, 74% of the experts are in VRAM; on one card 31 to 32%.

## What the branch changes

| Part | What it does |
|---|---|
| #11686, #11609, #11685, #11698 (Alon-W), open pull requests taken into the branch | RDNA2 prompt and decode kernels |
| #10694 (ShualYearot), an open pull request taken into the branch and opened to the HIP build and GGUF files | `--layer-split 20 --split-device 1`: blocks 0 to 19 on card 0, 20 to 39 on card 1, each card with its own expert pool |
| `--kv` on the later stage | the split did not pass the K/V type to the second card, which stayed BF16 |
| `NCX_MQA_R2=1` | prompt attention over the int8 K/V in a one-wave kernel, laid out after #10118 |
| `NCX_IDX_R2=1` | the prompt's indexer scores in a one-wave kernel |

`NCX_TMAX`, `NCX_SPEC_MTP` and `NCX_SPEC_MTPGATE` are switches `main` already has. The new switches are off by default.
The branch also holds picture and conversation-parking work that this suite does not use.

## Reproduce

```sh
cmake -S engine/src/nemochonk/hip -B build-ncx -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH=/opt/rocm \
  -DCMAKE_HIP_COMPILER=/opt/rocm/llvm/bin/clang++ -DNC_HIP_ARCH=gfx1030
cmake --build build-ncx --target ncx          # writes build-ncx/strata-nemochonk
# serve with data/branch-2cards-1/server-config.json, then
strata bench run --url http://127.0.0.1:8089 --track custom --quantization GSQ-RCO-IQ3_S
```

In the engine log of a branch run, look for `KV cache type: q8_0` and one `NCX_MQA_R2` and one `NCX_IDX_R2` line for each card.

## Data

`data/main-1card`, `data/branch-1card`, `data/branch-2cards-1`, `data/branch-2cards-2`: the runner's `results.json`, `outputs.jsonl`, `config.json` and
`README.md` unchanged, the server configuration with the model folder replaced by `MODELS/`, and the engine's log with the model and build
folders replaced by `MODELS/` and `BUILD/`.

Developed with an AI coding assistant; every number above was measured on the machine described here.
