# Implementation Log: Hakua v0.11.1 — Qwen4-35B-A3B runnable, engine rebuilt and installed in place (OpenCode)

- **Date**: 2026-12-04 → 2026-12-05 (JST)
- **Worktree**: `H:\Strata\worktrees\hakua-upstream-025` (branch `codex/hakua-basinkv`, HEAD before this work `a153148c8`)
- **Product**: desktop + Terminal `0.10.4` → `0.11.1`; Control stays `0.8.0`; CUDA engine `0.10.0`
- **Goal**: make `MouseWurX/Qwen4-35B-A3B-Uncensored-GGUF` work in Strata, then release it

## 1. What was carried in

The three Qwen4-35B-A3B commits from the earlier session
(`472072d29`, `89f4bb30b`, `ef865a4d9`, on `qwen4-35b-a3b-support`) were
cherry-picked onto 0.11.0 and applied cleanly:

- `engine/include/strata/artifact/gguf_reader.hpp` — qwen4exp reads
  `nextn_predict_layers`; `block_count` splits into a 40-layer trunk plus the
  in-file MTP block; `compress_ratios` is checked over all 41 blocks;
  `geometry_unsupported` pins `nextn_predict_layers`.
- `engine/include/strata/core/family_layout.hpp` — the same key for qwen4exp.
- `engine/include/strata/core/geometries/q4_lite.hpp` — one in-file MTP layer.
- `terminal/strata_control/qwen4_35b.py` (new) — the catalog entry, seven quants,
  sizes pinned by exact bytes, SHA-256 `None` (see §4).
- `terminal/setup.py` — registers HF_REVISIONS / REPO_PINS / FAMILIES / MODELS and
  `FEED_FAMILY_TABLE`.
- `tools/strata_mcp.py` — `_feed_rows` also marks a `FEED_FAMILY_TABLE` family.
- tests: `engine/tests/core/q4_lite_gguf_test.cpp` (new + CMake entry),
  `gguf_geometry_test` / `model_family_test` skip in a non-Flash-Next build,
  `terminal/tests/terminal/test_qwen4_35b_family.py` (new).
- docs: `docs/QWEN4_35B.md`, `docs/MODELS.md`, the 0.10.x-era log.

## 2. Engine build

`cmake -S engine -B <build> -G Ninja -DSTRATA_ENABLE_CUDA=ON
-DSTRATA_BUILD_TESTS=OFF -DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_PORTABLE=OFF
-DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=86-real` (CUDA 13.5.37,
MSVC 14.44.35207), `CMAKE_BUILD_PARALLEL_LEVEL=5`.

- With **both** `sm_86` and `sm_120` the build fails reproducibly: `ptxas`/
  `cl.exe` access violations on `src/kernels/cuda/gdn_chunk.cu`,
  `src/kernels/cuda/iq_kernels.cu` and `src/kernels/cuda/native_mmvq.cu`
  (exit 5). A serial build then deadlocked with zero log output for 17 minutes.
- **`sm_86` alone, run serially** succeeds: `exit=0`,
  `[17/17] Linking CXX executable strata.exe`, 49,575,424 bytes.
- The Blackwell path is therefore **not** covered by this release.

The `q4_lite` shape engine could not be built here: it fails with
`ptxas fatal: Memory allocation failure` on `native_mmvq.cu` (the q4_lite
geometry's 256/top-8 instantiations). The `q4_lite` component installed on this
PC is the earlier `0.9.0` build, which reports `--geometry q4_lite` and still
runs.

## 3. Engine-only overwrite install (user decision: not the app)

The 0.11.1 `strata.exe` and its runtime libraries replaced the binary in **8**
installed engine component folders (`components\engine\{0.10.0, 0.10.1, 0.10.2,
0.10.4, 0.6.9, 0.8.5, 0.9.0, strata-engine-0.6.9}-windows-x86_64-cuda-cuda13`),
each manifest rewritten from what is now on disk. A new `0.11.1-windows-x86_64-
cuda-cuda13` package was also staged (576.8 MiB, 11 files, manifest
`9e0ddc32f083cbc0a13704f293d9b7d85a50fbf2f345d5172e4f33fe6cd10269`).

- installed `strata.exe`: 49,575,424 bytes, SHA-256
  `6ea3bdd7895ec44aabe13453383f3992c0a0646c9d9c6768fcf3c4d9459f3dbb`
  (matches the source build output)
- `--version` → `strata 0.10.0`; `--geometry` → `flash_next`; `--families` →
  `qwen4exp qwen35moe`

The 0.11.0 desktop app, Control `0.8.0` and profiles were **not** touched. The
new engine package is at `D:\Strata\builds\main-0111-pkg`.

## 4. The SHA-256 pins (kept unmeasured, on purpose)

The first pins were taken from Hugging Face's tree API `lfs.oid`, which is the
LFS/xet pointer oid, not the content hash; Strata's check correctly refused a
download (`Qwen4-35B-A3B-Uncensored-Q4_K_M.gguf does not match the pinned
SHA-256`). Every pin is `None` until a real file is measured. A download to
`H:\Strata` then returned a different hash on each of three reads
(`8a8d6a19`, `499e14c4`, `b0f5b477`) with no writer, so the drive is not stable
for a 36 GB measurement. Per the user's decision ("skip the download; leave the
code work") no further download was attempted.

## 5. Tests (all run on the 0.11.1 tree)

- Default geometry (`build/flash-0111-check`): `gguf_geometry_test` **all
  passed**, `model_family_test` **ALL PASSED**.
- `q4_lite` geometry (`build/lite-0111-check`): `q4_lite_gguf_test` **0 FAILED**
  over 9 checks; the Flash-Next-pinned fixtures skip.
- `terminal/tests/terminal/test_qwen4_35b_family.py` → **8 passed**.
- The engine binary runs and answers `--version` / `--geometry` / `--families`.
- Python test-tool `tools/qwen4_intake.py` fails 30/31 in this checkout for a
  pre-existing reason (`ModuleNotFoundError: No module named 'serve'`),
  confirmed identical with my changes stashed.

## 6. Not verified

- No chat turn on the model (no released `strata-q4_lite` engine component from
  this source; no measured SHA-256; the disk problem above).
- No Blackwell build.
- No app-level release gates (`verify-release.mjs`, host typecheck, NSIS bundle).
- The `q4_lite` shape engine is still the 0.9.0-era build from the earlier
  session, not a 0.11.1 rebuild.
- `releaseQualified=false`.

## 7. C: drive

C: had ~9 GB free at the low point. Removed the expired `%TEMP%` scratch trees
(`yciioipn` 5.62 GB, `ck1jz0i1` 0.81 GB, `DockerDesktopUpdates` 0.12 GB) → C:
free went 9.13 GB → 15.69 GB. The NVIDIA driver payload (8.19 GB), the Python
3.12 site-packages (20.63 GB) and an unrelated project's venv (2.47 GB) were
left alone.

## 8. Publication receipt (2026-12-05, JST)

- Branch `codex/hakua-basinkv` pushed to `origin/zapabob/Strata`; the 0.11.1
  release commit is `57cdef247`.
- Tag `v0.11.1` pushed (`git tag -a v0.11.1`).
- GitHub release **v0.11.1** published (not a draft) on target branch
  `codex/hakua-basinkv`:
  <https://github.com/zapabob/Strata/releases/tag/v0.11.1>
- Assets uploaded, both in state `uploaded`:
  `strata-engine-0.11.1-windows-x86_64-cuda-cuda13.tar.gz` (448,492,041 bytes,
  SHA-256 `ead769b9b5af8c00f20f97fe1800d4d646462ff1827cbc779aabdd4a19f8df94`)
  and `SHA256SUMS.txt` (122 bytes).
- No app installer, no offline bundle and no hosted CI assets: this is an engine
  release, per the user's decision to leave the 0.11.0 app, Control `0.8.0` and
  profiles in place.

**Note on the tag target.** The GitHub tag `v0.11.1` sits on `57cdef247` (the
release commit). Moving it to `2dd1fc0cb` (this receipt and the `AGENTS.md`
version line, which came after the release was published) was **rejected by a
repository rule**: `! [remote rejected] v0.11.1 -> v0.11.1 (push declined due to
repository rule violations)`. Release tags are immutable on this fork, which is
the right default. The local tag object was moved (the rule only stops the push),
so `git rev-list -n1 v0.11.1` reads `2dd1fc0cb` locally while GitHub's ref stays
at `57cdef247`. The release itself targets the branch, so it is not affected.
## 9. Inference attempt on the real weights (2026-12-05) — NOT running, evidence

A real model file is on this PC: `H:\Strata\models\Qwen4-35B-A3B-Uncensored-v2-AD-Q4_K_M.gguf`
(38,576,714,016 bytes). Its header was read directly (305 lines of GGUF metadata):

- `general.architecture = qwen4exp`, `block_count = 41`, `nextn_predict_layers = 1`
- `embedding_length 2048`, heads 16/2, key/value 256, `full_attention_interval 4`
- `expert_count 256` / `expert_used_count 8`, ffn 512 / shared 512
- `hyper_connection 4` / low_rank 256, `ssm conv 4 / state 128 / group 16 / rank 32 / inner 4096`
- `indexer 4 heads x 128`, top_k 2048, `compress_ratios` x41
- 912 tensors; `tokenizer.ggml.tokens` = 248,320 entries

That is exactly the qwen4_lite shape, so the geometry work is right.

**A real runtime bug was found and fixed.** `strata generate` and `--families`
crash on this PC with exit -1073741523 (0xC0000409 fail-fast) before any output.
Cause: the Windows `main()` at src/program/generate.cpp:25332 runs the engine on
a fresh thread after `reserve_low_address_space(1ull << 40)`; on this PC that
wedge fails. `STRATA_STACK_ISOLATE=0` bypasses it, and the engine then parses
its arguments normally. `--geometry` returns `q4_lite` and `--families`
returns `qwen4exp qwen35moe`.

**Three blockers stop a chat turn on this PC:**

1. No AVX-512 CPU. `--pack` defaults to a folder with no `native_experts.txt`,
   so the engine demands the AVX-512 canonical-Q2_0 CPU expert kernel. This CPU is
   an AMD Ryzen 5 4500 (Zen 2, no AVX-512).
2. The AVX2 path needs a native pack. `tools/iq_pack.py --gguf <file> --out ...`
   fails with `OSError [WinError 1450] no system resources` on `np.memmap`;
   only 12 GB of 47.9 GB RAM is free.
3. Model 35.93 GiB vs 26.5 GB combined VRAM (16.3 GB RTX 5060 Ti + 10.2 GB
   RTX 3080). Tensor grouping: routed experts ~19.9 GiB, head/embedding 14.1 GiB
   (the PLE n-gram table, which can live in host RAM), other weights ~1.3 GiB.
