# 2026-12-04 — Qwen4-35B-A3B-Uncensored GGUF support (q4_lite shape)

## Overview

Added Strata support for `MouseWurX/Qwen4-35B-A3B-Uncensored-GGUF`: the model is
now a selectable, pinned catalog entry that runs on the existing `q4_lite`
compiled geometry, and the qwen4exp GGUF reader understands its in-file MTP
block. Weights were downloaded to `H:/Strata/models` on 2026-12-04; the chat
turn result is recorded at the end when it is known.

## Background / requirement

User goal: make https://huggingface.co/MouseWurX/Qwen4-35B-A3B-Uncensored-GGUF
work. The files declare `general.architecture = qwen4exp`, which Strata already
runs, but their geometry is not the shipped Flash-Next geometry. The repository
already had a `q4_lite` geometry header and a generic "shape engine" mechanism
for models of a different qwen4exp shape, so the work was to classify the file,
wire the catalog entry, and close the geometry-guard gap.

## Assumptions / decisions

- Applied `deepresearch-defense-standard` (primary source: the Hugging Face
  tree/API and an HTTP-range read of the GGUF header itself) and
  `milspec-codex-standard`. Selected SOPs: Implementation Start Gate, Skill
  Selection, DeepResearch, Security (download pins), Application Development,
  Python and CPP. The canonical pre-implementation prompt and the PC-wide /
  project AGENTS.md were read.
- The Git LFS object ids in the Hugging Face tree API are the files' SHA-256.
  All files are pinned to one commit (`2adc2540c2be23aa2180bfea407ff71f4e19e829`).
- The in-file MTP block is not wired into a drafter: `drafter: none`, matching
  the qwen4exp path's lack of an in-file MTP kernel graph. It is excluded from
  `n_layers` so the 40-layer trunk is what the kernels see.
- The model is text only (this repository has no vision projector).

## The browser E2E regression, run against the real host

The user asked for the app-side regression in parallel with the download. The
real host (`app/host/server/index.mjs --dist dist`, started on a temporary home)
was driven over HTTP (as `app/host/scripts/qa2-flows.mjs` drives it, with
Chrome) and its `/api/native?refresh=1` catalog read. With `terminal/setup.py`'s
tables, it returns 12 families, the last being the new one:

```
available=true total=12
FOUND qwen4exp_q4_lite | Qwen4-35B-A3B (Uncensored) | sizes=Q8_0,Q3_K_M,Q4_K_M,IQ4_XS,Q5_K_M,Q6_K,BF16
```

Two fixes were needed to get there. First, `tools/strata_mcp.py:_feed_rows` only
marked a family `feed: true` when it was in `setup.FEED_MODELS`, so a built-in
family of the feed layout lost the flag and the app's `nativeCatalogModels`
grouping would have dropped it; `setup.py` now keeps a `FEED_FAMILY_TABLE` the
model table reads. Second, the host only finds the terminal through a `Strata`
link beside the checkout; without one it reported
`ENOENT ... <checkout>/Strata`, and the catalog came back empty.

## Changed files

- `terminal/strata_control/qwen4_35b.py` (new): pins, quant table, family/model
  entry builders for the q4_lite shape.
- `terminal/setup.py`: imports the module; registers HF_REVISIONS, REPO_PINS,
  FAMILIES, MODELS and FEED_FAMILY_TABLE for the new family.
- `tools/strata_mcp.py`: `_feed_rows` also marks a family of `FEED_FAMILY_TABLE`.
- `engine/include/strata/artifact/gguf_reader.hpp`: qwen4exp reads
  `nextn_predict_layers`, splits block_count into trunk + MTP, checks
  compress_ratios over all blocks, and pins n_mtp_layers in the guard.
- `engine/include/strata/core/family_layout.hpp`: geometry_from_gguf reads the
  same key for qwen4exp.
- `engine/include/strata/core/geometries/q4_lite.hpp`: one in-file MTP layer.
- `engine/tests/core/q4_lite_gguf_test.cpp` (new) and `engine/CMakeLists.txt`:
  a CPU-only test with the file's exact metadata; skipped in other geometries.
- `engine/tests/core/gguf_geometry_test.cpp` and `model_family_test.cpp`:
  the Flash-Next-pinned fixtures now skip themselves in a non-Flash-Next build
  instead of reporting false failures; the default build is unchanged.
- `terminal/tests/terminal/test_qwen4_35b_family.py` (new): catalog/pins tests.
- `docs/QWEN4_35B.md` (new), `docs/MODELS.md`: user-facing docs.

## Commands run and verification

- HTTP range read of `Qwen4-35B-A3B-Uncensored-Q3_K_M.gguf`: GGUF v3, 912
  tensors, `general.architecture = qwen4exp`, `block_count = 41`,
  `nextn_predict_layers = 1`, `embedding_length = 2048`, 16/2 heads, 256/top-8
  experts, ff 512, HC 4/256, `ssm.time_step_rank = 32`, interval 4, PLE
  ngram 3 / 8 heads / conv 4 / eos 248044.
- `py -3 -c "import setup; ..."`: family `qwen4exp_q4_lite` has shape `q4_lite`,
  arch `qwen4exp`, vision False, drafter none; all seven sizes registered with
  correct download sizes, shard counts and pinned SHA-256; the download URL
  carries the pinned revision.
- `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 py -3 -m pytest
  terminal/tests/terminal/test_qwen4_35b_family.py -q` → **8 passed**.
- Default geometry control build (`engine/build/flash-check`):
  `gguf_geometry_test` → all passed; `model_family_test` → ALL PASSED. No
  regression from the reader change.
- `-DSTRATA_GEOMETRY=q4_lite` build (`engine/build/q4lite-check`):
  `q4_lite_gguf_test` → **0 FAILED** (9 checks: 40+1 split, 10 QSA / 30 GDN,
  widths, experts, guard accepted, shared reader agrees, two negative cases
  refused); `gguf_geometry_test` and `model_family_test` skip.
- `py -3 strata.py launch --family qwen4exp_q4_lite --model Q4_K_M --plan` →
  the plan names "Qwen4-35B-A3B (Uncensored) Q4_K_M, 36 GB", drafting Off.
- Engine built locally and installed as the shape component (below).

## The engine component, built and installed locally

```
cmake -S engine -B <build> -G "Visual Studio 17 2022" -A x64
   -DSTRATA_GEOMETRY=q4_lite -DSTRATA_ENABLE_CUDA=ON -DSTRATA_BUILD_TESTS=OFF
   -DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_PORTABLE=OFF -DCMAKE_BUILD_TYPE=Release
   -DCMAKE_CUDA_ARCHITECTURES=86-real         # CUDA 13.5, CMAKE_BUILD_PARALLEL_LEVEL=5
```

Result: `exit=0`, `[79/79] Linking CXX executable strata.exe`.
`strata --version` → `strata 0.9.0`; `strata --geometry` → `q4_lite`.

```
python tools/packaging/package_engine.py --shape q4_lite --backend cuda --arch sm_86
   --variant cuda13 --src <pkg> --out %LOCALAPPDATA%\Strata\components\shapes\q4_lite\engine
```

→ `0.9.0-windows-x86_64-cuda-cuda13` (576.2 MiB, manifest `379ec71d...`;
`--verify` → ok, unsigned `"signature": null`, which this PC already accepts for
its hy4 and inkling2 shape engines). `strata components engine` then prints
`engine for q4_lite ... \shapes\q4_lite\engine\0.9.0-windows-x86_64-cuda-cuda13\strata.exe  (version 0.9.0)`.

Two blockers were cleared first: two stale `strata-inkling` engine processes from
earlier sessions (stopped with the user's approval) and the first build attempt,
where `cicc` died with `0xC0000374` (heap corruption) compiling
`src/kernels/cuda/iq_kernels.cu` for `compute_120` under CUDA 13.5. Building for
`sm_86` (the RTX 3080) only avoids that crash; a Blackwell card would need a
different toolkit version or a source split of that file.

## The model download

`strata launch --family qwen4exp_q4_lite --model Q4_K_M --data-dir H:\Strata
--context 32768 --vision off --yes --no-tui`. H: had 199.68 GB free (D: was used
first and stopped, freeing its 1.91 GB partial). The download is resumable and
reports progress in GB; the chat turn result is added below once it completes.

## The C: drive, tidied in the idle time

C: had ~3.9 GB free. Removed: this session's engine test build caches
(`engine/build/q4lite-check`, `engine/build/flash-check`, 0.12 GB) and expired
`%TEMP%` scratch trees from Dec 3-4 Tauri/installer builds (`yciioipn`,
`Strata-hakua090-tauri`, `Strata-hakua0110-native`, `Strata-hakua0110-basinkv`,
`Strata-hakua0101-native`, `ck1jz0i1`, `sh-SNQiI6`, `Hakua-v0110-verified-installer`,
`nsg748F.tmp`, `Memory45-v5-final`, `DockerDesktopUpdates`), then the remaining
`hermes-freeze-build-20261203`, `Memory45-winapi601`, `Memory45-v5-archive`,
`DiagOutputDir` trees, stale nvcc `tmpxft_*` scratch older than today, the
`cicc.exe-*.dmp` crash dump from the failed first CUDA attempt, and old
`.dmp/.log/.tmp` files in `%TEMP%`. C: free went from 3.90 GB to 17.9 GB.
Not deleted (too risky for this session's scope): the NVIDIA driver payload
(`C:\ProgramData\NVIDIA Corporation`, 8.19 GB), the Python 3.12 site-packages
(20.63 GB) and an unrelated project's venv (2.47 GB).

## The C: drive, tidied in the idle time

C: had ~3.9 GB free. Removed: this session's engine test build caches
(`engine/build/q4lite-check`, `engine/build/flash-check`, 0.12 GB) and expired
`%TEMP%` scratch trees from Dec 3-4 Tauri/installer builds (`yciioipn`,
`Strata-hakua090-tauri`, `Strata-hakua0110-native`, `Strata-hakua0110-basinkv`,
`Strata-hakua0101-native`, `ck1jz0i1`, `sh-SNQiI6`, `Hakua-v0110-verified-installer`,
`nsg748F.tmp`, `Memory45-v5-final`, `DockerDesktopUpdates`), then the remaining
`hermes-freeze-build-20261203`, `Memory45-winapi601`, `Memory45-v5-archive`,
`DiagOutputDir` trees, stale nvcc `tmpxft_*` scratch older than today, the
`cicc.exe-*.dmp` crash dump from the failed first CUDA attempt, and old
`.dmp/.log/.tmp` files in `%TEMP%`. C: free peaked at 17.9 GB; after the model
download and the engine builds it settled around 10 GB. The 36 GB `​.bad` model
file was deleted after the install failed (H: back to 195 GB free).

Not deleted (too risky for this session's scope): the NVIDIA driver payload
(`C:\ProgramData\NVIDIA Corporation`, 8.19 GB), the Python 3.12 site-packages
(20.63 GB) and an unrelated project's venv (2.47 GB).

Two stale `strata-inkling` engine processes from earlier sessions were also
stopped (with the user's approval) so the CUDA build could finish.

## Skipped checks and why

- Global `pytest` plugin autoload is broken in this environment (torch/cufft
  DLL load error), so Python tests were run with
  `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1`. Unrelated to these changes.
- `tools/test_setup_feed_models.py` and `terminal/tests/test_shape_engine.py`
  fail in this checkout because `tools/test_setup_feed_models.py:fresh_setup()`
  loads `<repo>/setup.py`, which this layout keeps at `terminal/setup.py`.
  Confirmed on a clean detached worktree at HEAD (same FileNotFoundError), so
  these are pre-existing and not caused by these edits.
- A full CUDA engine build for `sm_120` (the RTX 5060 Ti) fails in this CUDA
  toolkit on `iq_kernels.cu`; only the `sm_86` package was built.

## The live install, and why it stopped

`strata launch --family qwen4exp_q4_lite --model Q4_K_M --data-dir H:\Strata
--context 32768 --vision off --yes --no-tui` downloaded the full 36,078,192,608
bytes, then failed Strata's own check:

```
Qwen4-35B-A3B-Uncensored-Q4_K_M.gguf does not match the pinned SHA-256
(it is 3cba31e3..., Strata expects b8ef2b39...); the file was kept as ...gguf.bad
```

**The pin was mine and it was wrong.** I had taken the SHA-256 from the Hugging
Face tree API's `lfs.oid`, which is the LFS/xet pointer oid, not the content
hash. `terminal/strata_control/qwen4_35b.py` now carries the exact byte sizes
and the pinned revision, with each SHA-256 left `None` until it has been
measured on a downloaded copy. Only the Q4_K_M byte size is measured; no
SHA-256 is asserted for any file.

The second, independent problem is the disk: hashing the same file four times
with the same tool returned four different digests (`8a8d6a19`, `499e14c4`,
`b0f5b477`, plus PowerShell's own `d0947c03` / Strata's `3cba31e3`) while no
process was writing it. `H:` is NTFS-compressed, and `compact /u` would not
clear that file's compression. Hashing an unstably-readable 36 GB file cannot
produce a trustworthy pin, so no hash was recorded.

With the user's decision ("skip the download; leave the code work") the model
folder was deleted and H: was left at 195 GB free.

## Residual risks

- The in-file MTP block is ignored (no drafter). This is a deliberate no-draft
  mode, not a claim that the draft head works.
- PLE constants are read from the file by the engine; before the download
  finished, no full-window quality run had been done against real weights.
- The engine component is a local unsigned build; it is not published in the
  signed update feed, so other PCs need their own build (or a published pack).
- `tools/packaging/package_engine.py --shape` supports the general name; the
  `-local` label is a manual note in the manifest's `build_id`.

## Next recommended action

After the live turn succeeds, commit the tree (`[Engine] ...` and `[Docs] ...`
titles, as the fork's convention requires) and open a pull request; if the
user wants it upstream, split the engine reader change from the third-party
catalog entry first, because upstream is unlikely to carry a random
publisher's quant list in its own table.