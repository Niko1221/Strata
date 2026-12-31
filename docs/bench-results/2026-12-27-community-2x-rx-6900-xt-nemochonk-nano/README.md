# Community benchmark: NemoChonk Nano 95B-A7B GSQ-RCO IQ3_S on 2x RX 6900 XT 16 GB (gfx1030), stock main and an opt-in branch

**Evidence status: source builds, not a release.** One column is untouched `main`; the others are a public branch on top of the same commit
whose changes are opt-in and not merged. The suite is `strata bench run` standard-v1. The runner marks every run `nonconforming`: I ran it with
`--skip-model-hash` (the hashes are below), and the branch runs started from a copy of the build outside a git checkout, so the runner did not
find the commit (it is in the table below). All 21 required requests finished in every run.

**Updated 2026-12-30 (evening):** the branch columns are new runs of the branch at `ee8ae2138`, built with two build options for the 2D expert kernels (see Reproduce). The `main` column is still the run of 2026-12-27 on
`464a7bde8`, the commit the branch is based on; `main` has moved on since (v0.2.47) and was not run again. The earlier versions of this
report had the branch at `5a30ac5ac`, `979eb1d14` and `4721ee8c2`; their numbers are in the last section.

**The branch now runs part of the prompt path as int8 (`NCX_TRUNK_I8=1`), which is lossy.** Decode is unchanged. Our accuracy check is under
"What the branch changes"; this suite itself only has the 12 sanity checks.

## Summary

Medians of three requests; temperature 1.0, reasoning `xhigh`, 512-token cap. The DMTP-5 head is loaded in every run.

| | main, one card | branch, one card | branch, two cards (run 1 / run 2) |
|---|---:|---:|---:|
| 4K prompt, tok/s | 618.1 | 2,010.6 | 2,792.4 / 2,794.2 |
| 16K prompt, tok/s | 575.4 | 1,852.7 | 3,367.2 / 3,366.7 |
| first token after the 16K prompt, s | 21.14 | 6.74 | 3.62 / 3.63 |
| decode, short prompt, tok/s | 61.2 | 74.4 | 101.4 / 106.4 |
| decode after 4K, tok/s | 58.7 | 69.8 | 95.7 / 95.6 |
| decode after 16K, tok/s | 58.7 | 68.8 | 95.9 / 97.0 |
| decode in the 12 sanity checks, median (min-max) | 63.2 (55.9-66.6) | 87.5 (70.5-98.4) | 116.4 (104.7-136.6) / 123.4 (108.5-138.0) |
| sanity checks passed | 12/12 | 12/12 | 12/12, 12/12 |
| whole suite after loading | 3 min 52 s | 2 min 2 s | 1 min 23 s / 1 min 21 s |

Against `main` on one card, the branch on two cards reads a 4K prompt 4.5 times as fast and a 16K prompt 5.9 times as fast, and decodes 63 to 74% faster.
On one card the branch reads 3.2 to 3.3 times as fast and decodes 17 to 22% faster.

Against the morning's runs at `4721ee8c2`, the two build options read 2.4% faster on two cards and 2.0 to 2.4% on one; decode has no direction.
Against the 12-28 runs, two cards read 4K 35% and 16K 16% faster. One card's short-prompt decode is 74.4 against 78.4 on 12-28, one run each, and I have not looked into that.

`NCX_OVERLAP=1` is in the two-card runs and not in the one-card column. One card with it was run on the 12-28 build only
(`data/branch-1card-overlap`, `979eb1d14`): prompt 1,552.9 / 1,593.9 tok/s, decode 70.2 / 68.3 / 68.0, against 78.4 / 70.2 / 68.3 without it on that
build. So on this card it helps with the layer split and not without it.

## Not measured, and what limits the comparison

- **`main` runs this engine on one card.** The layer split is an open pull request (#10694), so there is no stock two-card column.
- `main` and the one-card branch setup were run once. The branch runs are from one evening (2026-12-30), in the order two cards, one card, two cards. `main` was run on 2026-12-27 and not on its current head.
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
| branch | `ee8ae21386956a5bce7625d25833cc064f961126`, [`Vop3p/Strata` `nemochonk-rdna2`](https://github.com/Vop3p/Strata/tree/nemochonk-rdna2), based on that `main` |
| Model | `NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ3_S.gguf`, 39,965,122,144 bytes, sha256 `39f1a2f2c07d827973a198e65a7ede995d5e137cf6562e0012c11c0c21276409` |
| DMTP-5 head | `NemoChonk-Nano-95B-A7B-DMTP5.strata`, sha256 `af6e03223b72cf7533fee38bd378751f35c94bb081b6051ea75d68ab227aa86a` |

## Settings

Context 131072, one request at a time. Exact arguments and environment: `data/*/server-config.json`.

- `main`: `--dmtp5` and nothing else.
- Branch, both setups: `--kv q8 --copy-window 256`, `NCX_SPEC_MTP=1 NCX_SPEC_MTPGATE=0 NCX_SPEC_SAMPLED=1 NCX_MQA_R2=1 NCX_IDX_R2=1 NCX_IDX_R2_MIN_T=1 NCX_HIP_IQ_2D=1 NCX_HIP_IQ_2D_COLWAVE=1 NCX_CW_PIPE=1 NCX_CW_GEMM=1 NCX_EKV_DRM=1 NCX_EKV_REMAP=1 NCX_PP_AUTO=1`, `NCX_ROCBLAS_TUNING` pointing at `data/rocblas-tuning-gfx1030-5.6.0.txt`, and new on 12-30: `NCX_TRUNK_I8=1 NCX_TRUNK_I8_REUSE=1 STRATA_DENSE_I8_ROT=1 STRATA_DENSE_I8_ROT_BLOCK=256 STRATA_DENSE_I8_QV2=1 STRATA_DENSE_I8_WPAD=1 STRATA_DENSE_I8_SKIP_K=1536,4096,12288 NCX_PF_CPU=4`.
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
| `NCX_PP_AUTO=1` | with the layer split, the prompt chunk follows the number of new tokens (512, 1,024 or 2,048 rows); this is most of the 4K gain since 12-28 |
| `NCX_TRUNK_I8=1` with the `STRATA_DENSE_I8_*` settings above | **lossy**: the FP16 trunk products of prompt chunks run as row-scaled W8A8 int8 (`v_dot4`), both operands rotated by 256-wide Hadamard blocks first; products with K = 1536, 4096 or 12288 stay on FP16 because they carried the largest error. `_WPAD` keeps the int8 weight rows in a side buffer (same values); `_REUSE` quantizes activations that several products share once (same bytes) |
| build options `-DNCX_AQ_STRIDE=4224u -DNCX_ZQ_STRIDE=896u` | the 2D expert kernels keep their activation rows at these strides (defaults 4096 and 768); same values, 4 test texts byte-identical to the default build, prompts read about 2% faster on this card |
| `NCX_PF_CPU=4` | while a prompt is read, an expert that is not in VRAM and serves at most 4 (token, expert) pairs of the chunk is computed by the CPU pool and not uploaded |
| `NCX_EKV_DRM=1`, `NCX_EKV_REMAP=1` | elastic K/V follows the driver's memory counters and maps its chunks again after the driver moves buffers to system memory (garbled output at a nearly full card otherwise) |

Accuracy of the lossy part, our own check and not part of this suite: teacher-forced on 36 pieces of 4,096 tokens (147,456 positions), same binary with
and without `NCX_TRUNK_I8` and `NCX_PF_CPU`, the mean NLL moved by +0.00006 (z 0.30) and the mean KL between the two is 0.0025, which is what swapping any
one kernel gives on this build. A single int8 product is 16 to 93 times less exact against an FP64 reference than the FP16 product it replaces.

`NCX_TMAX`, `NCX_SPEC_MTP`, `NCX_SPEC_MTPGATE`, `NCX_SPEC_SAMPLED`, `NCX_OVERLAP` and `NCX_SERVE_SUPER` are switches `main` already has. The new switches are off by default.
The branch also holds picture and conversation-parking work that this suite does not use.

## Reproduce

```sh
cmake -S engine/src/nemochonk/hip -B build-ncx -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH=/opt/rocm \
  -DCMAKE_HIP_COMPILER=/opt/rocm/llvm/bin/clang++ -DNC_HIP_ARCH=gfx1030 \
  "-DCMAKE_HIP_FLAGS=-DNCX_AQ_STRIDE=4224u -DNCX_ZQ_STRIDE=896u"
cmake --build build-ncx --target ncx          # writes build-ncx/strata-nemochonk
# serve with data/branch-2cards-1/server-config.json, then
strata bench run --url http://127.0.0.1:8089 --track custom --quantization GSQ-RCO-IQ3_S
```

In the engine log of a branch run, look for `KV cache type: q8_0`, one `NCX_MQA_R2`, one `NCX_IDX_R2`, one `NCX_ROCBLAS_TUNING` and one `NCX_PF_CPU=4` line for each card, and one line each for `NCX_HIP_IQ_2D=1`, `NCX_TRUNK_I8=1` and `STRATA_DENSE_I8_SKIP_K`; `expert activation row strides (build option): intermediate 4224 B, input 896 B` appears when the two build options took.
`NCX_OVERLAP` prints no line.

## Data

`data/main-1card` (2026-12-27), `data/branch-1card-overlap` (2026-12-28, the earlier build), `data/branch-1card`, `data/branch-2cards-1`, `data/branch-2cards-2` (2026-12-30, evening): the runner's
`results.json`, `outputs.jsonl`, `config.json` and `README.md` unchanged, the server configuration with the model and build folders replaced by `MODELS/` and
`BUILD/`, and the engine's log with the same replacements and the run folder as `RUN/`. `data/rocblas-tuning-gfx1030-5.6.0.txt` is the table the branch runs used.

## Earlier versions of this report

The branch at `5a30ac5ac`, 2026-12-27, same suite and settings without the 2D kernels, the table, `NCX_SPEC_SAMPLED`, `NCX_OVERLAP`, `NCX_SERVE_SUPER`,
`NCX_ELASTIC_POOL` and `--copy-window`: one card 1,304.0 / 1,238.8 tok/s prompt and 62.1 / 58.8 / 58.9 decode; two cards 1,593.9 / 2,354.9 and 67.8 / 64.3 / 63.7.

The branch at `979eb1d14`, 2026-12-28, without `NCX_PP_AUTO`, `NCX_TRUNK_I8`, `NCX_PF_CPU` and the elastic K/V fixes: one card 1,518.9 / 1,590.9 tok/s prompt
and 78.4 / 70.2 / 68.3 decode; two cards 2,063.0 / 2,069.3 at 4K, 2,896.0 / 2,897.1 at 16K and 105.9 / 98.0 / 95.6 decode.

The branch at `4721ee8c2`, 2026-12-30 morning, the same settings as now and the default build options: one card 1,962.8 / 1,816.8 tok/s prompt and
73.8 / 71.2 / 67.2 decode; two cards 2,727.1 / 2,721.7 at 4K, 3,288.1 / 3,282.3 at 16K and 104.4 / 96.7 / 92.0 decode.

Those files are in this pull request's history.

Developed with an AI coding assistant; every number above was measured on the machine described here.
