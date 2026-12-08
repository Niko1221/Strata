# Strata on the NVIDIA Jetson AGX Thor (Linux ARM64, sm_110)

The Jetson AGX Thor is an embedded module with a Blackwell-class GPU that NVIDIA numbers as compute capability **11.0** (`sm_110`) — a
different part from the DGX Spark's GB10 (`sm_121`), even though both are ARM64 Linux with one shared memory. Machine code for one does
not run on the other: CUDA keeps each card's own image, and `sm_121` code cannot run on `sm_110`. Since 0.2.10 the `linux-aarch64`
engine package therefore carries **machine code for both** (an `sm_121` cubin, an `sm_110` cubin and `compute_110` PTX), built and checked
on the two machines.

This page was written on one Jetson AGX Thor Developer Kit:

| Item | Value |
|------|-------|
| GPU | NVIDIA Thor, compute capability 11.0 (`sm_110`) |
| Memory | 122 GiB unified (the CPU's RAM is the GPU's memory; `nvidia-smi` gives no separate figure) |
| SoC / OS | L4T R38 rev 2.2, Ubuntu 24.04.4, kernel 6.8.12-tegra, aarch64 |
| Driver / CUDA | 580.00 / CUDA 13.0 (nvcc 13.0.48, sbsa-linux) |

## What works, and what does not

- **Works from source:** the engine build (`spark/build_engine.sh`), the CUDA kernel parity tests on the
  GPU, and the Terminal reading the machine (`strata doctor`, `setup.py --check`: the Thor is found, counted as unified memory and asked
  for `sm_110`).  One test fix came with it: on any ARM64 host the `quantize_act_parity` host references now compile `-ffp-contract=off`
  (CMake sets it) - gcc on aarch64 fuses the host's `iscale * xb[j]` into the rounding trick that follows, which stops it matching the
  device's barriered `__fmul_rn` on exact .5 ties; the device bytes were right all along.
- **Serving a real model, in the container (smoke, not a benchmark):** inside the official CUDA 13.0 devel image
  (`--runtime nvidia --ulimit memlock=-1`) with the container-built engine package as the component, `strata launch --model iq3_s
  --context 32k --vision off --drafting mtp --tune skip` found the already-downloaded 84 GB Qwen3.8-Flash-Next IQ3_S pack and nothing
  to download, loaded it in about 5 minutes and served: 17*23 answered 391, a 450-token completion came back in 13.3 s (~34 tok/s),
  `nvidia-smi` showed the Thor at 98 % during generation, `strata status` reported the model ready at context 32768 with four parallel
  slots and 105.7 of 131.9 GB used, and the running binary was the container-built `strata --serve` from the package folder. The full
  benchmark shape of docs/COMMUNITY_BENCHMARKS.md is still open (#4560).
- **Measured since (2026-11-05):** both served model families ran the standard protocol suite (`strata bench run`,
  `standard-v1`) on this machine - sanity 12/12 on each. IQ3_S at 32K/4 slots: decode 38.3/34.0/35.6 and prompt
  769/1000 tok/s (short/4K/16K), four at once 51-54 tok/s in total; Qwen3.6-35B-A3B UD-Q4_K_XL at 32K/4 slots:
  decode 50.7/37.4/20.2 and prompt 1375/1221 tok/s, four at once ~100.5 tok/s in total. Qwen3.6 at 128K and
  4 slots is refused by the engine itself with exact numbers on this pool; the Tegra page-cache accounting note
  and the full data are in [the report](bench-results/2026-11-05-community-jetson-thor-sm110/README.md).
- **Re-measured on 0.2.27-integrated code (2026-12-05):** the same Qwen3.6 pack at the same shape runs the standard
  suite again on an engine twenty releases newer - decode 49.7/38.2/20.8, prompt 1508/1354 tok/s (9.7 % and 10.9 %
  faster prefill than November), sanity 11 of 12 (the `R4` strict-JSON check failed). The sm_110 switch table was
  re-measured against `STRATA_SM110_PERF=0` and switch by switch, interleaved over three rounds: the set is worth
  -4.6 % serial / -6.8 % four-up when switched off, and no single switch is worth dropping. Hy4-Flash SQ-64
  (`.strata`, 62 GB) serves on the part with its own shape engine built for `sm_110`. Data and commands:
  [the December report](bench-results/2026-12-05-community-jetson-thor-sm110-0227/README.md).
- **Fixed on the way (2026-12-05), three things that stopped a Thor working:**
  - *A 14-core machine got one CPU-pool worker.* `physical_cores()` keyed the physical core as
    (`physical_package_id`, `core_id`), and every Thor core reports `core_id` 0 (each in its own `cluster_id`), so
    14 logical processors collapsed into one core: `physical_cores(false)` answered `{0}`. The core is now what
    sysfs' sibling list says it is, and the same call answers `{0..13}`.  Same finding as PR #7028 (@2b-rs,
    reported on DRIVE AGX Thor).
  - *A warm page cache took the batch slots away.* On one memory for the CPU and the GPU, `cudaMemGetInfo`
    subtracts the kernel's page cache - which is full of the model files the engine just read. With 101 GiB of
    cache on a 122.8 GiB pool the driver reported 1.6 GiB free and the q36 engine refused four slots at 32768
    (exit 1, the server restarting it). The engine now credits `MemAvailable` back, bounded by the tightest cgroup
    and never above the pool, for a device that says it is integrated: same warm cache, 97.52 GiB seen, four slots
    served.  Inkling-2 already did this (`ink_cuda_mem_info`); it is now one tested rule (`core/uma_mem.hpp`).
  - *The first long prompt could ask for memory after the pool was gone.* The int8 experts' q8_1 activations and
    their group record are now made during the load on an integrated CUDA device, as they already were for
    integrated gfx11.  Same fix as PR #7029 (@2b-rs); this part did not reproduce the failure itself.
  - A fourth, for anyone building the tests on ARM64: the `dp4a_rdna1` host emulation's `"+v"` barriers are AMDGPU
    asm, and gcc on aarch64 cannot compile them (`impossible constraint in 'asm'`), which stopped the whole CUDA
    test build.
- **Run since, with data in the report:** DFlash2 drafting (correct, sanity 12/12, but slower than the MTP on this part - so `_TESTED`
  keeps `sm_110` out and the Terminal still says the default pairing was never measured); serving a DeepSeek-V4.1 set
  (ISTA-DAS Coder, 191 GB, at 8K and 64K context - speed cells in the report; whether a given set downloads is a link-speed
  question, not an engine one); the locked-clock pair; NVFP4 (correct, slower).
- **Not run on this part yet:** picture reading (including Inkling-2-Mini's, whose reader is on the card by default), Qwen3.6 UD-Q6_K_XL / Q8_0 (the same install path as UD-Q4_K_XL, each a further
  33/38 GB download), the other DeepSeek sets (239-274 GB), more than one module, a long soak.
  For Qwen4-35B-A3B all three `.strata` tiers (Compact / Balanced / Ultra) and contexts up to 262144 were served and
  measured here; not exercised are the Vision shard, the `Loop` adapter, the `PLE-Q4` table (the fit rule picked
  `PLE-Q8_0` for all three tiers on this machine) and the family's GGUF builds. For Inkling-2-Mini only the **SQ-20**
  `.strata` tier at 32768 was measured; `SQ-15` / `SQ-10`, the `Vision-v2` shard, the GGUF builds (UD-Q4_K_XL,
  GSQ-RCO IQ3_S) and contexts past 32768 were not.
- **Qwen4-35B-A3B (the `q4_lite` shape, family `qwen4exp_q4_lite`): measured on the Thor, with this branch's engine.**
  It does **not** run with the published aarch64 shape package: `strata-q4-lite-0.1.74-linux-aarch64-cuda-cuda13.tar.gz`
  (v0.2.26) has `archs ["sm_121","compute_121"]`, `min_driver nvidia 580.65` and 32 `sm_121` cubins with no `sm_110`,
  and the Terminal on this machine says of it *“not for this computer — it does not include support for this
  computer's graphics card”*. Built by this branch (`SHAPE=q4_lite ARCHS="121;110" engine/spark/build_engine.sh`,
  engine 0.1.75.0) the same component reads `in use, newest`, and the family **serves on the Thor**. Three `.strata`
  tiers at 32768 with four slots (`standard-v1`, medians of 3): `Compact` decode 43.3 / 41.5 / 42.3 and prompt 903 /
  853, `Balanced` 44.0 / 44.3 / 40.1 and 890 / 850, `Ultra` 47.2 / 41.3 / 42.4 and 879 / 840 (short / 4K / 16K),
  sanity 9/12 for Compact and 10/12 for the two bigger ones. The context is free: with the same four slots,
  `serving-smoke` measures 28.4 serial / 43.0 four-up at 32768, 29.4 / 43.7 at 131072 and 29.3 / 43.6 at 262144, and
  the `standard-v1` cells move less than 2 % from 32768 to 262144 — the arena simply grows (2.1 GiB → 12.8 GiB for
  four slots). All of it is [the December report](bench-results/2026-12-05-community-jetson-thor-sm110-0227/README.md),
  folders `qwen4-{compact,balanced,ultra}-32k-standard/` and `qwen4-compact-{128k,256k}-{standard,smoke}/` (the
  `standard-v1` runs are marked nonconforming by the suite because a `.strata` pack gives it no model file to hash). Two traps, both learned here: a shape package needs `--include 'strata-q4-lite'` or the
  Terminal answers *“needs a newer engine than the one installed”* for a package that only lacks a program; and the
  shape's arch list must be `121-real;110-real;110-virtual`, like the hy4 one. The published aarch64 rows of
  `q4_lite`, `hy4` and `inkling2` all still carry the Spark-only archs and the 580.65 floor; whether they are
  re-published for `sm_110` is a release decision. (While reading that feed: the `ling32` aarch64 row names
  `sm_75, sm_80, sm_86, sm_89, sm_120, compute_120`, which is not the arm64 card list either.)
- **Inkling-2-Mini (the `inkling2` shape, `strata-inkling`, family arch `inkling2_loop`): measured on the Thor, with this branch's engine.**
  Built `ARCHS="121-real;110-real;110-virtual"` (engine 0.1.75.1, `strata-inkling` version string `0.1.74` like the hy4
  one — cosmetic, `_test_start` only checks the first line): 1 `sm_110` cubin + 3 `sm_121`/`sm_121a` + `sm_110` PTX, RUNPATH
  `$ORIGIN`, `package_engine.py --verify ok`, and the component reads `in use, newest` where the published `inkling2`
  aarch64 row would not. **`SQ-20` serves on the Thor** (`.strata` SQv2-20, DFlash2 drafter auto-on: the Terminal's own probe
  measured 1.35x, code 1.82x, chat 1.01x): `standard-v1` at 32768 / four slots gives decode **24.7 / 24.3** and prompt
  **833** tok/s (short / 4K), TTFT 0.4 / 4.1 s, and **sanity 12 of 12**; `serving-smoke` gives 22.9 serial / 28.2 four-up,
  TTFT 0.20 s serial / 2.69 s four-up. The engine places it all on the card itself: `trunk=3.67 GB (0.48s), experts=3072
  VRAM / 0 host (2.17s)`, 98377 MiB free after the load, picture reader held back 1025 MiB on the card, DFlash2 943 MiB,
  elastic global K/V 4096 → 16384 tokens for four slots. **One honest gap:** the suite's `prompt-16k` cell is unusable on
  this engine — the completion returns `truncated` and the engine reports no prompt-token count, so the tool prints
  64,700 tok/s, which cannot be true (TTFT 16.4 s on a 16K prompt says ~1.0K tok/s); the same happens with the conversation
  cache on and off, so it is the cell, not the cache. Data: `bench-results/2026-12-05-community-jetson-thor-sm110-0227/inkling2-sq20-32k-{standard,standard-nocache,smoke}/`.
- **Not built for ARM64 at all:** the desktop app, the HIP, SYCL and CPU-only engines, and the Q2_0 and Gyro packs, whose CPU kernels are
  x86-only.

## Install with the Terminal

```sh
curl -fsSL https://github.com/Niko1221/Strata/releases/latest/download/install.sh -o install.sh && sh install.sh
strata launch
```

`install.sh` maps the machine to `linux-aarch64` and names both ARM machines (DGX Spark, Jetson AGX Thor) in its note. `strata launch`
fetches the signed `linux-aarch64` engine package; since 0.2.10 its feed entry declares `sm_121, sm_110, compute_110` and its minimum
NVIDIA driver is 580.00 — the figure L4T R38 reports (DGX OS's Spark reports 580.65 or newer; it is the same r580 branch). The package
needs glibc 2.39 or newer (Ubuntu 24.04, L4T R38, DGX OS 7).

## Build the engine yourself

You need the CUDA 13.0 toolkit (`/usr/local/cuda`, in L4T's JetPack), cmake, ninja and Python 3.10 or newer.

```sh
python3 -m venv .venv-build
.venv-build/bin/pip install -r requirements.txt -r requirements-build.txt
PATH="$PWD/.venv-build/bin:/usr/local/cuda/bin:$PATH" PYTHON="$PWD/.venv-build/bin/python" JOBS=14 sh spark/build_engine.sh
cp -r out-spark/engine ./engine
```

Without `ARCHS` the build asks the machine (nvidia-smi's compute capability): a Thor answers 11.0 and compiles `sm_110`, a Spark answers
12.1 and compiles `sm_121`. `ARCHS="121;110"` makes one binary with both cards' machine code — what the release package is built with
(`packaging/build_cuda_linux_aarch64.sh`).

Then start a model with `./setup.sh` (or `./setup.sh --setup ...`, see docs/SOURCE_INSTALL.md). Setup finds the Thor, counts its memory
as unified, takes `sm_110` from the engine or compiles it, and gives it the unified-memory expert placement (`--mmap-experts`) for the
same reason the Spark gets it: the RAM copy and the GPU's cache are the same memory. The Spark's per-part speed settings (`--prefill
auto:32768`, `--mtp-q4 all`, `--mtp-hnorm stream`) are **not** applied to the Thor: they were measured on the Spark. Nothing is measured
on the Thor yet; `docs/COMMUNITY_BENCHMARKS.md` explains how to add a run.

## What was checked on this machine (2026-11-04, main @ ffa80d73, engine 0.1.56)

1. `ARCHS="121;110" spark/build_engine.sh` end to end: all 179 targets, `strata 0.1.56` and `strata-dsv41 0.1.56` link and print their
   versions on the Thor. `cuobjdump` on the binary: 70 `sm_121` cubins, 70 `sm_110` cubins, 70 `compute_110` PTX modules.
2. The engine and C++ test suite built with `-DCMAKE_CUDA_ARCHITECTURES=110` and run with the GPU in place:
   **193 of 195 ctest tests pass** on the Thor, the CUDA kernel parity suites among them. The two that do not pass
   here fail the same way from unmodified `main` (they are not Thor regressions): `expert_cache_segmented_test`
   asks the driver to show the freed memory in `cudaMemGetInfo` and Tegra gives the pages back to the shared pool
   without moving that number (the cache's own slot and size checks pass), and `ple_parity` wants a Q2_0 model
   file as a fixture that is not on this machine - and cannot be installed on this architecture, since the Q2_0
   pack's CPU kernels are x86-only.
3. The Terminal and Control test suites (`tests/terminal`): the two aarch64 files pass fully (33 tests, the new
   Thor cases among them); the whole folder shows 2426 passed with 65 failures that appear identically on
   unmodified `main` on this machine (environment, not Thor). `tools/test_setup_*.py`: 56 of 61, the 5 the same
   on unmodified `main`.
4. `setup.py --check` on the Thor: `GPU: NVIDIA Thor, unified memory (117 GB usable by the GPU), compute capability 11.0,
   driver 580.00`, and the ARM64 path (feed engine or a local compile). `strata doctor` runs; its `--live` device probe wants a saved
   profile, which needs a model (not installed on this machine).
5. `COMMIT=<hex> packaging/build_cuda_linux_aarch64.sh` end to end on the Thor: both engine packages made, `package_engine.py
   --verify` and `binary_deps.py` pass on each, and `engine_component.resolve` on this machine (`sm_110`, driver 580.00) picks the
   package it just built (`sm_121, sm_110, compute_110`; floor 580.00) and its `strata` runs from the package folder.
6. The container path NVIDIA's Thor guide describes (arm64 CUDA 13.0 containers; here the community Thor image
   `eugr/spark-vllm`, CUDA 13.0 + Ubuntu 24.04, run with `--runtime nvidia`): inside it `strata` and `strata-dsv41`
   print their versions, `cuobjdump` counts the 70 `sm_121` + 70 `sm_110` cubins and 70 `compute_110` PTX modules,
   and a small `sm_121 + sm_110` CUDA program compiled inside the container runs on the Thor (20 SMs, cc 11.0).

## What was checked again on 0.2.27-integrated code (2026-12-05, main @ f73230dbd, engine 0.1.74.2)

1. `ARCHS="121;110" engine/spark/build_engine.sh` on the machine: `strata 0.1.74.2` and `strata-vision` build, and
   `cuobjdump --list-elf` counts 56 `sm_110` and 56 `sm_121` cubins (plus 4 `sm_121a`) with `compute_110` PTX present.
   The script now reads the card from `nvidia-smi`'s compute capability when `ARCHS` is not given (a Thor answers
   11.0, a Spark 12.1).
2. `tools/packaging/build_cuda_linux_aarch64.sh` end to end: the package's manifest says `platform linux-aarch64`,
   `variant cuda13`, **`archs: sm_121, sm_110, compute_110`**, **`min_driver.nvidia: 580.00`**, and
   `package_engine.py --verify` plus the library check pass on the machine. Upstream `main` at this commit builds
   `sm_121` only and floors the driver at **580.65**, which an L4T R38 Thor does not report (it says `580.00`, same
   r580 branch as DGX OS), so without this the package is both unrunnable (no `sm_110` code) and uninstallable
   (driver floor too high).
3. The Hy4-Flash shape engine on ARM64: `-DSTRATA_BUILD_HY4=ON` builds `strata-hy4` for `sm_110`, and
   `package_engine.py --shape hy4` packages it as `linux-aarch64` / `id strata-hy4` / `archs sm_121, sm_110,
   compute_110` / floor 580.00. Three build notes the packaging checks forced, all worth knowing when packaging it
   elsewhere:
   - the arch list must be `121-real;110-real;110-virtual`, the same shape `engine/spark/build_engine.sh` uses, or the
     binary carries only `sm_110` machine code while the manifest advertises `sm_121` too (an `ARCHS="121;110"`
     configure without the `-virtual` half produces cubins and **no PTX** — checked here with
     `cuobjdump --list-elf` / `--list-ptx` on the packaged file: 2 `sm_110` + 2 `sm_121` cubins, 2 `compute_110` PTX);
   - the binary must be linked with `-DCMAKE_INSTALL_RPATH='$ORIGIN'` (an RPATH of the build machine is refused);
   - and with `STRATA_HY4_ZSTD_INCLUDE_DIR=`/`STRATA_HY4_ZSTD_LIBRARY=` empty so it uses the bundled
     `third_party/zstd-dec` instead of `libzstd.so.1`, which is not a driver library and so cannot ship unbundled.
   `package_engine.py --verify` passes on the machine for that package, and it serves (`17.1 tok/s serial, 16.2
   four-up`, the December arms' baseline within a rounding step). One thing to leave to the maintainers: `strata-hy4
   --version` prints **`0.1.67`**, because `HY4_VERSION` in `engine/src/hy4flash/run/hy4_main.hip.cpp` defaults to
   the 0.2.21-era engine numbering and nothing in the build passes it, while the package's version is the engine
   release (0.1.74.2 here). Nothing compares the two (`shape_engine._test_start` only wants the first line to start
   with `strata-hy4`), so this is cosmetic — and it is cosmetic on x86 today too.

   Upstream releases the hy4 shape package for x86 only (`tools/docker/Dockerfile.src`); there is no aarch64
   `strata-hy4` in the feed, which is why hy4-flash on a Thor is otherwise a source build — this branch makes the
   package buildable here, and whether it is *released* for aarch64 is the maintainers' call.
4. `ctest` on the Thor with the machine's architectures: **419 of 423**. The four failures are named, with what each
   one needs; they were **not** re-baselined against unmodified `main` in this pass (a second full test build on this
   machine was not run), so they are listed as findings, not as claims that `main` fails the same way here:
   `neon_dot_cmp` and `neon_dot_cmp_nonfinite` (the NEON `q8_0` × `q8_0` kernel disagrees with its oracle on this
   CPU - an ARM64 kernel finding, worth its own issue), `expert_cache_segmented_test` (`FAIL VRAM not given back`:
   Tegra returns pages to the shared pool without moving `cudaMemGetInfo`, the cache's own slot and size checks
   pass), and `ple_parity` (its parity oracle is the GSQ-RCO **Q2_0** pack, required at `../Q2_0/…-00002-of-00002.gguf`
   beside the checkout: that pack is not on this machine, and its CPU kernels are x86-only, so no Thor or Spark can
   install it. Unlike its neighbour `ple_iq4nl_dequant_test` it has no `SKIP_RETURN_CODE 77` — on purpose, per the
   comment in `engine/cmake/strata_gpu_engine.cmake` ("a missing input is a hard error INSIDE the test"), so the
   suite is not green on arm64 by design. Naming it here rather than flipping it to a skip from a community branch;
   the minimal gate, if maintainers want it, is `SKIP_RETURN_CODE 77` plus a 77 exit for arm64 hosts where the pack
   cannot exist).
   The November run on the 0.2.15-era branch reported the last two as identical failures from unmodified `main`.
5. The spill guard (`tools/check_cuda_spills.py`): the sm_110 allowances this branch carries were measured on the
   0.2.15-era engine, and the current engine has grown, so they were re-measured over the fat `sm_121;sm_110`
   release libraries on this machine (see the December report for the table and the count of kernels with a stack
   frame on each architecture).  Note that upstream's baseline covers sm_120, sm_86, sm_75 and sm_60 - the arm64
   architectures (`sm_121`, `sm_110`) have no entries there at all, and the gate is skipped unless the release
   libraries are present, which is why it has not been read for either ARM part before.
6. `terminal/setup.py --check` and `strata launch --plan` on the machine: the Thor is found as unified memory
   (117 GB usable of 123 GB), `sm_110`, driver 580.00; `strata launch` resolves the locally built package (via
   `STRATA_COMPONENTS_DIR`) and downloads nothing for a pack that is already there.

## The container build reproduces the host build

The whole chain was built a second time from scratch inside the official `nvcr.io/nvidia/cuda:13.0.0-devel-ubuntu24.04`
image, whose `nvcc` is the same `V13.0.48 / compiler.36260728` this Thor runs (`--runtime nvidia`; the source is a
`git archive` of the branch, and the container only apt-installs `cmake ninja-build git python3`):

- The fat release build (`ARCHS="121;110"`, `spark/build_engine.sh`) completes in the container and matches the host build
  where it matters: same file size, same kernel name set, and the same multiset of per-kernel REG/STACK/SHARED figures over
  all 140 cubins and 70 PTX modules (`cuobjdump -res-usage`, path-hashes normalized). It is not byte-equal to the host
  binary and cannot be: `nvcc` hashes the compile path into anonymous-namespace symbol names, and `strata-dsv41` stamps
  its own build time by design.
- `packaging/build_cuda_linux_aarch64.sh` end to end in the container: both packages build, `package_engine.py --verify`
  and `binary_deps.py` pass on each inside the container and re-verify from the host, and `engine_component.resolve` on
  this machine picks the container-built package - its `strata` runs on the Thor.
- `ctest` there is 190 of 193 on the Thor GPU. Two failures are the same two environment ones as the host run; the third,
  `platform_memory_test`, is Docker's default 64 KiB memlock refusing its `mlock` - it passes with `--ulimit memlock=-1`,
  which is how NVIDIA's own container instructions run. `iq_parity` is not registered in a container without a
  numpy-bearing python (CMake's probe), which is by design.

## Speed: measured defaults and drafting depth

The engine now carries an sm_110 speed table of five switches (`STRATA_SPEC_COST`, `STRATA_HC_Q8`, `STRATA_PF_FUSED`,
`STRATA_HC_UPMIX`, `STRATA_SIDE_MIXER`) - each measured on a Thor before it went in, `STRATA_SM110_PERF=0` turns the set
off. Suite run against suite run - different sessions, labeled as such in the report: prompt +20% (4K) and +10% (16K),
first answer 27% sooner at 4K, decode +8% at 4K and about -6% at 16K; the paired within-session evidence is the
`ab-iq3s-*.jsonl` arm alternation.

### Acceleration A/B across all served families (2026-12-08)

Full paired drafter / spec-window / `STRATA_SM110_PERF=0` measurements are in
[`docs/bench-results/2026-12-08-community-jetson-thor-sm110-accel/README.md`](bench-results/2026-12-08-community-jetson-thor-sm110-accel/README.md)
([decode figure](images/thor-accel-decode.png), [long-prompt figure](images/thor-accel-longprompt.png)).
Recommended Thor settings backed by those measurements:

| Model | Recommended Thor setting | Evidence |
| --- | --- | --- |
| Qwen4-35B-A3B Compact (`strata-q4-lite`) | `--spec 0` (turn MTP off) | `standard-v1` 4K/16K decode **44.35 / 44.23** vs 41.41 / 42.08; 216K prefill **958 vs 780 tok/s** (+23%) |
| Inkling-2-Mini SQ-20 (`strata-inkling`) | drafter off (disable DFlash 2) | `serving-smoke` serial **23.0 vs 20.1 tok/s** (+14% faster with DFlash 2 off; 4-up flat 28.9 vs 29.2) |
| Hy4-Flash SQ-64 (`strata-hy4`) | keep `--draft dfly2` | 4-up **15.8 vs 14.7 tok/s** (+7%); 210K prefill **277 vs 258 tok/s** (TTFT 757.4 vs 812.3 s) |
| Qwen3.6-35B-A3B UD-Q4_K_XL (`strata`) | keep `--mtp 2` (or test off for your workload) | `serving-smoke` serial **46.9 vs 39.1** (+20%), but `standard-v1` decode is identical (41.79 vs 41.77 / 24.67 vs 24.68) |

For drafting: at 120 W Qwen3.6 wants a deeper MTP window than the shipped default
(`--mtp 7` measured best, +5%; the default 2 even loses to drafting off), and at locked MAXN clocks depths 3-6 sit level
with drafting off while the default 2 stays the worst cell - `--mtp 3` is the advice that survives both clock states.
IQ3_S peaks at `--spec 4` with the cost rule on,
and DFlash2's drafter works (sanity 12/12) but is slower than the model's own MTP layer on this part. One machine behavior
to know: after an engine has run, Tegra's `cudaMemGetInfo` can report only a few GiB free while the OS has tens free,
until the machine restarts - the engines' sizing reads that number, so a restart before a measuring run is part of the
method here.  (The current q36 engine instead credits `MemAvailable` back, so a warm page cache no longer takes the
batch slots away - see the 2026-12-05 checks above; a restart before a measuring run is still how two sessions are
kept comparable.) Long context measured too ([longctx](bench-results/2026-11-05-community-jetson-thor-sm110/longctx/README.md)):
IQ3_S at 128K (2-4 slots) and 256K (1 slot), decode flat 36-38 tok/s through 256K context, and at T=0 long prompts none
of the switches separates from the defaults - leave them on. All the tables, pairs and caveats: [bench/results/2026-11-05-community-jetson-thor-sm110/README.md](bench-results/2026-11-05-community-jetson-thor-sm110/README.md).

## Hy4-Flash on the Thor (SQ-64, `.strata`)

Hy4-Flash is the second served family measured here: the `.strata` SQ-64 build (62.03 GB) with the shared Engram
shard (67.58 GB, read from the SSD, never loaded whole) and the Vision shard (0.93 GB) - the file names, sizes and
SHA-256 the Terminal pins in `terminal/strata_control/hy4_family.py`, all three verified on disk on this machine.
Three things it takes on ARM64 that are not obvious:

- **which hy4 this is**: Strata has two Hy4-Flash paths. The Terminal's `hy4-flash` family with the SQ-64 / SQ-96 /
  SQ-128 builds and the Engram + Vision shards (`hy4_family.py`, component `strata-hy4`, `-DSTRATA_BUILD_HY4=ON`) is
  what runs here. The other one - the GGUF path of [docs/hy4-flash/README.md](hy4-flash/README.md),
  `-DSTRATA_BUILD_HY4_FLASH=ON` - was **not built or run** on the Thor.

- **the shape engine**: `strata-hy4` built for `sm_110` (check 3 above). The release feed carries an aarch64
  `strata-engine` only, so today hy4-flash on a Thor is a source build - this branch makes the package buildable,
  and whether it is *released* for aarch64 is the maintainers' call.
- **the tokenizer**: Tencent's `tencent/Hy4-flash` `tokenizer.json` + `chat_template.jinja`, which is what
  `hy4_family.tokenizer_sources()` downloads. A tokenizer borrowed from another model is read as a DeepSeek
  tokenizer and `strata_control/retired.py` stops the server before the engine starts - the message says so, and
  the fix is the tokenizer, not the config.
- **the wait**: loading the 62 GB pack on this NVMe took about 15 minutes to a healthy server. `strata launch` says
  the first start takes minutes; it is not a hang.

The pool is the whole machine, so the expert split is the setting that matters: `--vram-experts-gb` / `--ram-experts-gb`
both address the same 122.8 GiB, and the arm below (`40` / `48`) at context 32768 left room for the KV and the
workspace. What the arms measured ([the December report](bench-results/2026-12-05-community-jetson-thor-sm110-0227/hy4-sq64/README.md),
serving-smoke, interleaved, twice each, warm cache): **keep the drafter** (`--draft dfly2` 17.2 tok/s against 13.9
with `--draft off`); **give the resident expert budget all the room the pool can spare** (40 GiB → 24 GiB costs a
quarter of the throughput, 12.5 against 17.2); **leave the Engram shard off** unless its recall is wanted - reading
it on demand costs 10-17 %; **take the long context** - `--max-context 131072` measured the same as 32768 (17.3
against 17.2), which is what `hy4_fit.py`'s one-pool rule predicts. A cold 62 GB pack takes ~15 min to a healthy
server, 15-45 s once the page cache holds it.

## Context size: 32768 / 131072 / 262144 (2026-12-06)

The tables are in [`docs/bench-results/2026-12-06-community-jetson-thor-sm110-ctx/`](bench-results/2026-12-06-community-jetson-thor-sm110-ctx/README.md);
what the sweep established, in the order it matters on this machine. The figure is drawn from those run
records (`tools/thor/make_thor_figures.py`), not typed:

![Thor models against context size](images/thor-context-sweep.png)

* **Qwen4-35B-A3B: the window is free.** All three `.strata` tiers at 32768, 131072 and 262144 decode at
  40.1-45.3 tok/s and prompt at 840-922 tok/s, and the first token after a 16K prompt arrives in 18.8-19.5 s in
  every cell. The differences are smaller than the min-max spread of the three repeats, so the rows cannot be
  ranked against each other. Four requests at once stay at 41.8-43.7 tok/s in total. What a bigger window
  costs is memory for the mixers, and the engine says so at load:
  `q4lite: mixers state arena 2121.6 / 6685.4 / 12770.4 MiB for 4 slot(s)` at 32768 / 131072 / 262144. On a
  122 GiB pool that is nothing; on a 32 GB card it is most of the card.
* **Qwen3.6 (GGUF): four 262144-token slots fit on one 122 GiB pool - with the page-cache credit.** Measured on
  the shipped `0.1.75.2` package: 32768 / 131072 / 262144 all prompt at 1,422-1,641 tok/s and decode at
  21.3-23.7 tok/s after a 16K prompt, twelve sanity checks passing in all three. The same model and settings on
  a package built before the credit refuse 131072 outright, and the engine's own load line shows why:
  `22.23 GiB in all, 6.84 GiB free before them` (0.1.74.2) against `22.23 GiB in all, 82.41 GiB free before them`
  (0.1.75.2). To tell two packages apart without running them:

  ```sh
  nm -C <component folder>/engine/*/strata | grep -cE 'credit_reclaimable|q36_mem_info|mem_available_bytes'
  ```

  0 without the fix, 1 with it.
* **Hy4-Flash: `standard-v1` cannot be run against this engine at all.** Every request the suite sends is
  refused - `[strata] 400 invalid request: reasoning_effort error : max, should be no_think/high` - and the bench
  tool offers no way to change the suite's sampling profile. What was measured instead (`serving-smoke`, plus
  `tools/thor/hy4_long_prompt_probe.py` for the long-prompt cells) is at the three contexts: ~320 tok/s of
  prefill, 10.4-10.5 s to the first token after a ~3.3K-token prompt, 41.8 s after a ~13.6K-token one, ~19 tok/s
  of decode, serial 17.3-17.8 tok/s and 15.7-16.5 tok/s for four at once. Prefill, not decode, is what makes
  Hy4 slow here - 320 tok/s against 850-920 for Qwen4 and 1,430-1,640 for Qwen3.6 on the same machine.
* **Inkling-2-Mini: no long-prompt cell could be measured, at any context or slot count.** With four slots or
  two, at 32768, 131072 and 262144, every measured request of `standard-v1` comes back `truncated` with no token
  counts, while the twelve sanity checks (short prompts) pass. The engine's own lines:
  `[InkElastic] off: 2 parallel slots` / `off: 4 parallel slots (a slot's K/V cannot grow alone inside one address
  range)` and `Elastic global KV grown: 4096 -> 16384 tokens` whatever `--context` asks for - so a slot keeps
  roughly 4096 tokens (four slots) or 8192 (two), and longer prompts are cut. An earlier note here blamed the
  slot count; measuring `--parallel 2` showed that reading was wrong. What is not explained: the same build,
  same settings, measured on the afternoon of the same day did produce a 4K cell (833 tok/s prompt, 24.3 decode)
  and cut only the 16K one, with 98 GiB free after the load instead of 71. The cause is open; the four-at-once
  round (short prompts) completes at 31.5-31.6 tok/s in these same arms.
* **Two build traps on a machine upgraded from an older checkout.** A `build-vision-spark` directory left over from
  before the 0.2.16 layout move stops `packaging/build_cuda_linux_aarch64.sh` with
  `CMake Error: The source "terminal/tools/vision/CMakeLists.txt" does not match the source "tools/vision/CMakeLists.txt"`
  - `engine/spark/build_engine.sh` now detects that cache and starts the directory over. And `strata bench run`
  refuses `--request-timeout` on `standard-v1` (the protocol fixes the workload) and caps it at 600 s for the
  serving suites; passing 900 makes the arm exit with `concurrency must be 1..16, repeat 1..5 and request timeout
  1..600 seconds` and leave no run folder, which is how a whole Hy4 round was once lost.

## Real long-prompt scaling: 4K to 248K target tokens (2026-12-07)

The context sweep above held `standard-v1`'s prompts at 4K / 16K while varying `--context`. To measure real
prompt filling up to the 256K ceiling, `tools/thor/long_prompt_sweep.py` was run with `--context 256k`,
1 slot, `T=0`, `max_tokens=128`, and a unique prefix per repeat across 4K / 16K / 32K / 64K / 128K / 200K /
248K target tokens (observed 3.5K–216K prompt tokens, 0 errors across all 21 cells; `repeats=2` for Qwen4 and
Qwen3.6, `repeats=1` with `reasoning_effort=no_think` for Hy4). Full tables and raw JSONs:
[`docs/bench-results/2026-12-07-community-jetson-thor-sm110-longprompt/`](bench-results/2026-12-07-community-jetson-thor-sm110-longprompt/README.md).

![Thor real long-prompt scaling up to 248K target tokens](images/thor-long-prompt-256k.png)

* **Qwen4-35B-A3B Compact** (`.strata`, `0.1.75.2`): prefill stays nearly linear (`861.2 -> 784.2 tok/s`,
  TTFT `4.14 -> 275.25 s`) and decode stays flat (`42.8–46.8 tok/s`, `43.37 tok/s` at `215,851` prompt tokens).
* **Qwen3.6-35B-A3B UD-Q4_K_XL** (GGUF, `0.1.75.2`): leads at 4K–32K prefill (`1,867 -> 1,508 tok/s`, TTFT
  `1.90 -> 18.92 s`), ties Qwen4's TTFT near 57K (`68.94 s` vs `69.23 s`), and slows to `862.84 s` TTFT
  (`250.1 tok/s`) and `2.17 tok/s` decode at `215,839` tokens.
* **Hy4-Flash SQ-64** (`.strata`, `0.1.75.2`, `no_think`): slower prefill (`296.9 -> 255.1 tok/s`, TTFT
  `11.67 -> 822.80 s`), but decode holds steady at `18.2–21.9 tok/s` (`19.54 tok/s` at `209,934` tokens),
  overtaking Qwen3.6 on both TTFT and decode at 248K target.

## Limits

One Thor was used. Contexts, memory figures and speeds above are the machine's own, not the Spark's: the Spark's measured settings and
DeepSeek speed lines are deliberately not claimed for the Thor (the DeepSeek fit says so on purpose). If you run a model on a Thor, a
run in the shape of docs/COMMUNITY_BENCHMARKS.md is welcome on the issue.

See also [DGX_SPARK_LINUX.md](DGX_SPARK_LINUX.md) (the other ARM64 machine) and issue #4559.
