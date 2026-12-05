# Implementation Log: the 0.11.2 engine rebuilt for both GPUs on this PC, and overwrite-installed (OpenCode)

- **Date**: 2026-12-05 (JST)
- **Worktree**: `H:\Strata\worktrees\hakua-0112-build` (a fresh worktree added at `origin/main`,
  HEAD `fe2e84a97`), because the previous intake worktree `hakua-upstream-025` had been removed
  with its branch after the work was merged into `main`
- **Goal** (user instructions): "ビルド上書きインストール", then "BlackwellとAmpereで混合", then
  "RTX5060tiとRTX3080で最適化高速化"

## 1. Why the previous engine could not use the RTX 5060 Ti

The 0.2.26-intake build used `CMAKE_CUDA_ARCHITECTURES=86-real` alone. Measured on the binary that
build produced:

```
cuobjdump --list-elf strata.exe        (installed sm_86-only build, 49,343,488 bytes)
  -> 56 images, all *.sm_86.cubin, 0 sm_120
```

`86-real` emits SASS for `sm_86` only and no PTX to JIT forward, so a Blackwell card (`sm_120`,
the RTX 5060 Ti) has no native code to run. The engine still *detects* the card — it prints
`strata: sm_120 (Blackwell): 12 speed switches on by default` — but nothing loads. The fork's own
record says why it was left that way: `_docs/2026-12-04_qwen4-35b-gguf-support_OpenCode.md`
lines 124-128 state that `cicc` died with `0xC0000374` (heap corruption) compiling
`src/kernels/cuda/iq_kernels.cu` for `compute_120` under CUDA 13.5, and that "a Blackwell card
would need a different toolkit version or a source split of that file".

## 2. The mixed build

`D:\Strata\builds\build-mixed-0112.bat`, configured fresh at
`D:\Strata\builds\mixed-0112-cuda` from `H:\Strata\worktrees\hakua-0112-build\engine`:

```
cmake -S engine -B ... -G Ninja -DCMAKE_BUILD_TYPE=Release
      -DCMAKE_CUDA_ARCHITECTURES=86-real;120-real
      -DSTRATA_GEOMETRY=flash_next -DSTRATA_ENABLE_CUDA=ON -DSTRATA_BUILD_TESTS=OFF
```

Result: **`BUILD_OK_AFTER_1_ATTEMPTS`**, `[151/151] Linking CXX executable strata.exe`, exit 0,
with `CMAKE_BUILD_PARALLEL_LEVEL=5`.

- `strata.exe` **85,761,536 bytes** (1.74x the `sm_86`-only build), SHA-256
  `1bc7b01878b9d5bb5d69e6aae02227b39e9873a41d1aa481aa6ad849714ef472`
- `--version` -> `strata 0.1.74`; `--geometry` -> `flash_next`; `--families` -> `qwen4exp qwen35moe`
- `cuobjdump --list-elf` -> **56 `sm_86` cubins and 56 `sm_120` cubins** (112 images), against the
  installed build's 56 and 0

**The documented `compute_120` crash did not reproduce.** `iq_kernels.cu` compiled for both
architectures in one `nvcc` pass (`--generate-code=arch=compute_86,code=[sm_86]` plus
`arch=compute_120,code=[sm_120]`) and produced a 14,624,559-byte object; the `cicc` process for its
`compute_120` stage took several minutes of CPU and finished. That is a measurement on this PC with
this toolkit, not a claim that the 2026-12-04 report was wrong.

### Two configure failures first, neither caused by the arch flags

The first configure failed twice over, both times before any compilation:

1. `STRATA_ENABLE_CUDA` is **not auto-detected**. The first attempt configured with CUDA off
   ("strata tests: ON - cpu (gpu tests not registered: neither STRATA_ENABLE_CUDA nor
   STRATA_ENABLE_HIP is on)"). The intake build's `CMakeCache.txt` has
   `STRATA_ENABLE_CUDA:BOOL=ON` explicitly, and that is what is now passed.
2. `STRATA_BUILD_TESTS` defaults **ON**, which reached
   `engine/cmake/backends/cpu.cmake:432`'s `add_executable(q36_bounded_cpu_parity_test
   tests/qwen35/q36_bounded_cpu_parity_test.cpp)` and failed the generate step with
   "Cannot find source file". The release build uses tests off.

That second failure is a real defect, not a local mistake, and it is **pre-existing**: the same
line is in the fork's pre-merge `cpu.cmake` (checked at
`backup/pre-upstream-merge-20261205T031823Z`), and `engine/tests/qwen35/` has **0 tracked files**
at `origin/main`, `upstream/main` and the pre-merge backup alike. The file lives at
`terminal/tests/qwen35/q36_bounded_cpu_parity_test.cpp` (blob `dede1f5a8…`, present in every
worktree). Its blast radius is narrow: it is reached only with `STRATA_NATIVE_EXPERTS=ON` **and**
`STRATA_BUILD_TESTS=ON`, which is exactly the `cpu-check-native` preset (it inherits
`cpu-check`'s `STRATA_BUILD_TESTS=ON` and adds native experts). `tools/check`'s `cmake-cpu` step
runs `cpu-check`, which has `STRATA_NATIVE_EXPERTS=OFF`, so the check step passes and this went
unnoticed. **Not fixed here** — the source was left untouched while a build was in flight, because
ninja re-runs the configure step when a `.cmake` file changes.

## 3. The overwrite install

`D:\Strata\builds\overwrite_engines_mixed_0112.py`. Only `strata.exe` is replaced in each folder:
the CUDA and MSVC runtime libraries are byte-identical to what 0.11.1 placed (same CUDA 13.5.37
toolchain, same MSVC 14.44.35207), so re-copying them would churn hundreds of MB for no change;
their manifest entries are re-hashed from disk so they stay truthful.

**9 of 9 installed engine component folders** (`0.6.9` … `0.11.1` and
`strata-engine-0.6.9-windows-x86_64-cuda-cuda13`), each with `build_id`
`hakua-0112-mixed-20261205-sm86-sm120`, a `.bak` of the previous binary, and verified afterwards by
re-hashing from disk: `strata.exe` **and** its manifest entry match the build output in 9 of 9.

Before, for the record: every folder held `strata.exe` at 49,343,488 bytes with `build_id
hakua-0226-intake-20261205-sm86`.

## 4. What each card now selects

Run as `strata.exe --pack <any> --gpu N --tokens 1`; the run stops at `--ple-gguf is required`
after device selection, since this PC has no model pack.

- `--gpu 0` (RTX 5060 Ti, `sm_120` Blackwell): `strata: sm_120 (Blackwell): 12 speed switches on
  by default` — `HC_UPMIX Q80_ROWS1 EXP_MODE SIDE_MIXER DEQUANT_SIDE QFUSE LFUSE PLE_COMPACT
  PLE_COMPACT PLE_COPY_STREAM PREFILL_CPU_SHARE_NT PREFILL_NVFP4 ADAPT_FETCH`
- `--gpu 1` (RTX 3080, `sm_86` Ampere): `strata: sm_86 (Ampere): 17 speed switches on by default` —
  `ADAPT_LAG CPU_IQ_ALL_EXACT1 SIDE_MIXER ATTN_DAILY GR_UP75 GU_SWIGLU QSA_ROWS B6_MMVQ_ROWS
  DEQUANT_SIDE LFUSE PLE_COMPACT PLE_COPY_STREAM HC_UPMIX Q80_ROWS1 EXP_MODE
  PREFILL_CPU_SHARE_NT ADAPT_FETCH`

Blackwell gets `PREFILL_NVFP4` (NVFP4 prefill) and `QFUSE`; Ampere gets `ATTN_DAILY`, `GU_SWIGLU`,
`QSA_ROWS`, `B6_MMVQ_ROWS` and `ADAPT_LAG`. Both names are real switches the engine enables per
card, and neither list is a claim about measured throughput.

## 5. The download the model run needed, and how it was verified

The Qwen4-35B-A3B-Uncensored GGUF on this PC is a **`q4_lite`-geometry** model, so it runs on the
`strata-q4-lite` shape component, not on the Flash-Next engine above. The recipe for it
(`docs/bench-results/2026-12-04-community-rtx-2080-ti-qwen4-35b-a3b-q4km/README.md`) needs one
thing this PC did not have: the MTP drafter.

`H:\Strata\models\MTP\mtp-Qwen4-35B-A3B-Q8_0.gguf` was downloaded from
`unsloth/Qwen4-35B-A3B-GGUF` at the pinned revision
`85a51187d937d87d799be9a10fa30732ee31432c`, and **verified against the repository's own LFS oid**:

```
size   2,006,805,984 bytes   (the API reports the same)
sha256 397b01d27efe1fc0f3f53bafb33f9d4f065cb1c22d7e4b5d042823e03b571f89
lfs    oid 397b01d27efe1fc0f3f53bafb33f9d4f065cb1c22d7e4b5d042823e03b571f89  -> MATCH
```

**A defect in the download path, found and avoided.** The first attempt used the
`resolve/main/...` URL and its SHA-256 (`00a7e41e…`) matched neither the API's `lfs.oid` nor the
bytes served later from the pinned revision (`397b01d2…`). The file also appeared to change under
me: an early hash read `75b16231…`, the same file moments later read `00a7e41e…`, and its mtime
(`09:41:09`) was *after* the first reading — the copy was still being written while I measured it,
so both early readings were of an incomplete file. The download was removed and redone once, from
the pinned revision, and only that copy is on disk. A second download from the same pinned
revision is what the hash above was taken from, after curl reported completion and the file was
unlocked.

Everything else the run needs was already local: the model GGUF
(`H:\Strata\models\Qwen4-35B-A3B-Uncensored-v2-AD-Q4_K_M.gguf`, 38,576,714,016 bytes).

## 6. Not verified

- **No tokens/s on either card.** The engine needs a pack and a `--ple-gguf`/`--native` model, and
  this PC had no model file until one was supplied; the run above stops at device selection. The
  Qwen4-35B-A3B-Uncensored GGUF at `H:\Strata\models\` is a **`q4_lite`-geometry** model, so it runs
  on the `strata-q4-lite` shape component, not on this Flash-Next engine — a separate geometry build
  is in progress and its result is recorded separately.
- The published GitHub asset at the `v0.11.2` tag is still the `sm_86`-only archive
  (448,405,690 bytes, SHA-256 `55f3817f…`), so **the installed engine and the published one now
  differ**. No new release was cut for the mixed build.
- No app-level release gates were run for this binary.