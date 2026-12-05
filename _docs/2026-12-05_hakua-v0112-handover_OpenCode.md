# Handover: Hakua 0.11.2 — upstream 0.2.26 intake, mixed-architecture engine, Qwen4 on both GPUs (OpenCode)

- **Written**: 2026-12-05, ~10:00 JST, mid-flight
- **Branch/main**: `main` on `zapabob/Strata` is at `c0e3761a8` (pushed)
- **Checkout in play**: `H:\Strata\worktrees\hakua-0112-build` (detached at `c0e3761a8`), used for engine work
- **Primary checkout**: `C:\Users\downl\Documents\ChatGPT\Strata` — on `feat/ergo-12gb-vram` with
  the user's own untracked work (`_docs/`, `app/desktop/src-tauri/resources/…`); **do not switch or clean it**.
- **Hardware**: NVIDIA RTX 5060 Ti (Blackwell, compute capability 12.0, 16 GiB) as `--gpu 0`;
  NVIDIA RTX 3080 (Ampere, compute capability 8.6, 10 GiB) as `--gpu 1`. 12 CPUs, 47.87 GiB RAM.

## 1. What is done

### The fork and the release
- Official Strata 0.2.26 was merged into the fork, fork features kept, with a 3-way merge tool; conflicts that could not be resolved stayed as the fork's bytes and are listed in
  `_docs/2026-12-05_upstream-026-3way-merge_OpenCode.md` (§9 holds the open list).
- 0.11.2 was published: tag `v0.11.2` at `0f4f9f7fb`, release on `zapabob/Strata` with two assets
  (`strata-engine-0.11.2-windows-x86_64-cuda-cuda13.tar.gz` 448,405,690 B, SHA-256 `55f3817f…`,
  and `SHA256SUMS.txt`). Both downloaded back anonymously and re-hashed OK.
- `main` was fast-forwarded to the release, and again for the docs/README/mixed-arch follow-ups
  (currently `c0e3761a8`).
- README.md rewritten for 0.11.2 (the non-existent 0.11.2 app installer link removed; every claim
  checked: engine version, byte counts, hashes, installed vs published difference). The seven
  translated READMEs were brought to 0.11.2 versions/links (bodies unchanged; their install text
  still describes a setup that 0.11.2 does not ship — flagged, not silently rewritten).
- The seven translations and the English README were the only README-scope; anything else about
  0.11.x staleness is left for later.

### The mixed-architecture engine (built, installed, verified)
The intake build was `sm_86`-only, with **no sm_120 SASS and no PTX**, so the RTX 5060 Ti had no
native code. Rebuilt with `CMAKE_CUDA_ARCHITECTURES=86-real;120-real`:

- `strata.exe` **85,761,536 bytes**, SHA-256 `1bc7b01878b9d5bb5d69e6aae02227b39e9873a41d1aa481aa6ad849714ef472`
- `cuobjdump --list-elf`: **56 `sm_86` + 56 `sm_120` cubins** (the installed 0.11.2 build had 56 and 0)
- Installed in-place into **all nine** engine component folders
  (`%LOCALAPPDATA%\Strata\components\engine\{0.6.9,0.6.9-strata-engine,0.8.5,0.9.0,0.10.0,0.10.1,0.10.2,0.10.4,0.11.1}-windows-x86_64-cuda-cuda13`)
  with `build_id hakua-0112-mixed-20261205-sm86-sm120`, a `.bak` per folder, and 9/9 re-hashed from
  disk including the manifest's own hash.
- Per-card profiles reported by the engine: Blackwell `sm_120` 12 speed switches (`PREFILL_NVFP4`,
  `QFUSE`, …), Ampere `sm_86` 17 switches (`ATTN_DAILY`, `GU_SWIGLU`, `QSA_ROWS`, …).
- The documented `compute_120` `cicc` heap corruption did **not** reproduce (`iq_kernels.cu` compiled for both archs).
- Not measured: tokens/s on either card. Nothing has run a model yet.

### Model assets staged
- Model: `H:\Strata\models\Qwen4-35B-A3B-Uncensored-v2-AD-Q4_K_M.gguf` — 38,576,714,016 bytes,
  `general.architecture = qwen4exp`, `block_count` 41 (40 trunk + 1 MTP), **not** the pinned
  MouseWurX Q4_K_M (36,078,192,608 B); it is a different v2/AD file. `strata launch --model` will
  reject it on size grounds; it must be run from the unpacked trunk with the shape engine.
- MTP drafter (needed by the recipe): `H:\Strata\models\MTP\mtp-Qwen4-35B-A3B-Q8_0.gguf` —
  **2,006,805,984 bytes, SHA-256 `397b01d27efe1fc0f3f53bafb33f9d4f065cb1c22d7e4b5d042823e03b571f89`, matching the repo's LFS oid**.
  Do not "re-download to check" casually: `resolve/main` served bytes that matched neither the LFS oid nor the pinned revision; the pinned revision
  `85a51187d937d87d799be9a10fa30732ee31432c` is the correct source and is what was kept.
- `H:\Strata\models\trunk40.gguf` — the trunk split the engine needs (`qwen4_split_gguf.py`),
  in progress, at ~18.4 GB written by 10:00 JST.

## 2. In flight right now

| item | state |
|---|---|
| `trunk40.gguf` split | **DONE**: 23,581,236,576 B (21.96 GiB), 1021 tensors, 40 trunk layers, written to `H:\Strata\models\trunk40.gguf` |
| q4_lite geometry engine build (`D:\Strata\builds\q4lite-mixed-0112-cuda`, source `H:\Strata\worktrees\hakua-0112-build\engine`) | previously failed (`ninja: subcommand failed`, `BUILD_GAVE_UP_AFTER_6_ATTEMPTS`) at peak memory pressure; rerunning with output to `D:\Strata\builds\q4lite-mixed-0112.log` |
| MTP runtime build (`mtp_qwen4_rt.py`) | ready to run once the engine exists |

Both were started from this session; both are detached, and both processes are still listed in `psutil`-style enumeration (cicc/nvcc for the build; the split's Python).

## 3. What has to happen next, in order

1. **Finish the split** (`trunk40.gguf`, ~35.9 GB). Check `H:` free space (~108 GiB free at 09:55); the split needs ~36 GB for output.
2. **Build the q4_lite engine** — it must finish; check `strata.exe` at `D:\Strata\builds\q4lite-mixed-0112-cuda\strata.exe` and `cmd /c "D:\Strata\builds\build-q4lite-mixed-0112.bat"` if interrupted. Verify with `D:\Strata\builds\verify_mixed_0112.py`-style checks: size, sha256, `cuobjdump --list-elf` (expect 56 sm_86 + 56 sm_120 cubins), `--version`/`--geometry` (`q4_lite`)/`--families` (`qwen4exp qwen35moe`), and CUDA init on both cards.
3. **Install the shape engine** with `D:\Strata\builds\overwrite_q4lite_mixed_0112.py` (keeps the folder name `0.9.0-windows-x86_64-cuda-cuda13` so the app's component resolution still finds it; backs up `strata.exe`, re-hashes the manifest).
   - **Do not** install this into the nine main engine folders — the shapes folder is the `q4_lite` component's, resolved separately.
4. **Build the pack and the rest** from the worktree:
   - `py -3 terminal/tools/iq_pack.py --gguf H:\Strata\models\trunk40.gguf --compat-bf16 --out H:\Strata\models\pack-trunk40`
   - `py -3 terminal/tools/make_profile.py --no-base --n-expert 256 --n-layer 40 --out H:\Strata\models\expert-profile-40x256.bin`
     (this GGUF ships **no** routing trace; `--no-base` makes a default ranking without one)
   - `py -3 terminal/tools/mtp_qwen4_rt.py --gguf H:\Strata\models\MTP\mtp-Qwen4-35B-A3B-Q8_0.gguf --out H:\Strata\models\mtp-rt`
5. **Run the model on both cards** (commands below). The engine is not a server; it runs one prompt and exits.

## 4. Engine invocations

The community recipe (from the gated benchmark in this repo) for Qwen4-35B-A3B-Q4_K_M:

```
strata --pack H:\Strata\models\pack-trunk40 --native H:\Strata\models\trunk40.gguf \
       --native-dense-gguf H:\Strata\models\trunk40.gguf \
       --ple-gguf H:\Strata\models\Qwen4-35B-A3B-Uncensored-v2-AD-Q4_K_M.gguf \
       --expert-profile H:\Strata\models\expert-profile-40x256.bin \
       --expert-cache auto --prefill 4096 --max-context 32768 --kv fp16 \
       --mtp H:\Strata\models\mtp-rt --spec 2 --gpu 0   # 0 = RTX 5060 Ti, 1 = RTX 3080
```

The MTP path is optional for a correctness run; `--spec 2` changes the answer path, so run once with and once with spec off for a clean comparison.

## 5. Known defects and gotchas (do not rediscover)

- **`engine/cmake/backends/cpu.cmake:432`** requires `tests/qwen35/q36_bounded_cpu_parity_test.cpp`, resolved under `engine/`; that directory has **0 tracked files**. The file lives at `terminal/tests/qwen35/q36_bounded_cpu_parity_test.cpp`. Breaks CMake generate only for `STRATA_NATIVE_EXPERTS=ON` **and** `STRATA_BUILD_TESTS=ON` (`cpu-check-native` preset). Unfixed, deliberately: ninja re-runs configure when a `.cmake` file changes mid-build.
- **`STRATA_BUILD_TESTS` defaults to ON** and **`STRATA_ENABLE_CUDA` is not auto-detected** — every fresh configure here needed both explicitly (`-DSTRATA_BUILD_TESTS=OFF -DSTRATA_ENABLE_CUDA=ON`).
- **`py-tests` in `tools/check`: 10,038 passed, 0 errors** (after the earlier repair in this intake); `py-tools` was already red (138 collection errors) before the intake and still is.
- **51 of 73 both-sides-changed files still carry the fork's bytes**, including `engine/src/prefill/prefill.cpp` (53 hunks) and `engine/src/program/generate.cpp` (12 hunks). Both were attempted with a real 3-way merge twice and failed to build (`C1075` unmatched brace; `C2039` on the deleted `Options::conversation_cache_swap_block_mib`), so they keep fork bytes by decision. `_docs/2026-12-05_upstream-026-3way-merge_OpenCode.md` lists all of them.
- **Release record vs published asset**: the `v0.11.2` tarball is the `sm_86`-only 49,343,488-byte engine; the engine now installed is the 85,761,536-byte mixed build. README and `docs/HAKUA_RELEASE.md` both say so; do not let a reader think they match.
- **`cpu-check-native` fails at CMake generate** for the reason in the first bullet. `tools/check --only cmake-cpu` does not exercise it.
- `docs/QWEN4_35B.md` pins MouseWurX's exact file by size/SHA-256; **this PC's file is a different v2/AD file and will not match those pins** — the Terminal will reject it by size. Run it via the split/pack path, not `--model`.

## 6. Safety notes

- `main` is checked out in `H:\Strata\worktrees\hakua-memory-main-release` (uncommitted user work, including a modified `bf16_gemv.cu`). Never check out `main` there or run `git checkout .` in it. The earlier fast-forward push of the branch to `main` was done from a different worktree for exactly this reason.
- `C:\Users\downl\Documents\ChatGPT\Strata` is on `feat/ergo-12gb-vram` with untracked `_docs/` etc. Do not clean it.
- The nine engine folders' previous engines are kept as `strata.exe.bak`/`strata.exe.pre-0112-mixed.bak`; do not delete until the mixed build is accepted on real weights.
- Hosts/power: this is an 11–16 GiB VRAM machine pair; the Qwen4-35B-A3B at ~36 GB weights needs the `pack-trunk40` expert arena plus expert caching, and the PLE table locked in RAM. Watch RAM: free was 10.99 GiB during a two-arch build, 21–23 GiB idle.
- All SHA-256s in this document and in `docs/` were measured on this machine on 2026-12-05.
