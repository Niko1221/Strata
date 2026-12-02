# Intel Arc on Linux

Strata runs on Intel Arc cards on Linux through its own engine ported to SYCL (Intel oneAPI). This page is for people with
an Arc A-series (Alchemist) or B-series (Battlemage) card. It covers the released Terminal route, what you need, how to
build the engine from source, and which cards were tested. The port's workflow and measurements are in [INTEL.md](INTEL.md).

maxfridbe wrote the port in [#423](https://github.com/Niko1221/Strata/pull/423). The code is in `sycl/`. Intel Arc is an
official platform since 0.1.40.2. The maintainers test on an Arc Pro B70 (32 GB, `xe` driver) and an Arc A750 (8 GB, `i915`
driver); results from other cards are community reports. The Mac and Windows builds have no Intel engine upstream; this fork adds a native Windows build for the
B-series (see "Windows" below), with its measurements in the tested-cards table.

## Quick start

Install the [Terminal](INSTALL.md#the-terminal), then point `strata launch` at the folder that holds the model's `.gguf` files
(the Qwen3.8-Flash-Next files from ISTA-DASLab, for example IQ3_S or IQ2_XS):

```sh
strata launch --model-path /path/to/the/gguf/folder --plan    # shows what would happen, changes nothing
strata launch --model-path /path/to/the/gguf/folder
```

The first launch does everything itself: it downloads the Intel engine package `linux-x86_64-sycl` from the signed feed, builds the
pack for your model from the GGUF files (a few minutes, once), writes the run settings and starts the server. Nothing is installed by hand.

- **A PC with an NVIDIA or AMD card as well** uses that card by default, and `--plan` says the Intel cards exist. To use the Intel cards
  add `--backend intel` once: the choice is remembered (in the settings file) for the next launch, `strata update` and the app's engine
  check. `strata launch --backend auto` goes back to the PC's own choice. Nothing is refused either way.
- **Models are not downloaded for Intel cards yet.** Give the folder with `--model-path`; Strata does not touch your files.
- **The draft layer (MTP) is not built for Intel cards**, so answers are a little slower than on a card with the full setup. An
  existing `mtp/rt` folder in the data folder is used.
- `strata doctor --live` checks the driver, the render group and the card, and `strata update --check` shows the engine package.

On Linux, `strata update` (Terminal) and Settings > Update (app) download the Intel engine package for a PC
whose graphics card is made by Intel. One package serves Alchemist and Battlemage: the GPU code is compiled from SPIR-V at the
first start, because the A-series cards have no FP64 units. The package carries oneAPI's runtime libraries. The Level Zero
loader and the compute runtime stay the PC's own (see [What you need](#what-you-need)), and your user must be in the `render`
group (`strata doctor` says so). It was tested on an Arc A750 and, in 0.2.10, on two Arc Pro B65 cards. The package is built by
`tools/packaging/build_sycl_linux.sh`.

The source and container workflow ([INTEL.md](INTEL.md#setup)) still exists for building the engine yourself; the Terminal does not need it.

Docker: the ready-made image is `ghcr.io/niko1221/strata:0.2.3-sycl`, published only for a release that carries a Linux Intel
engine package. Otherwise [build the image yourself](DOCKER.md#build-it-yourself). The image needs prepared model files
([Docker: Intel Arc](DOCKER.md#intel-arc)).

## What you need

- **Linux**, for example Ubuntu 24.04, with Intel's GPU driver: the `xe` or `i915` kernel driver plus the compute runtime and
  Level Zero. On Ubuntu: `intel-opencl-icd libze1 libze-intel-gpu1`, or follow Intel's
  [client GPU guide](https://dgpu-docs.intel.com/driver/client/overview.html).
- **The CPU and the model folder.** The CPU does not need AVX-512. A Ryzen 3000-5000 or an Intel Core 12th-14th generation runs the
  experts that do not fit on the card with AVX2 (measured on an A750 with a Ryzen 5 5600X, [INTEL.md](INTEL.md)). This applies to
  model folders that contain `native_experts.txt` (IQ3_XXS, IQ3_S, NVFP4, Unsloth). An older Q2_0 folder has no such file, and its
  CPU kernel needs AVX-512. With that folder the engine stops with "this CPU cannot run the expert kernel", and `strata doctor`
  warns about it before the start. Building the model folder again with `strata setup` (or `terminal/tools/iq_pack.py`) fixes it.
- For a source build without Docker: **Intel oneAPI** with the DPC++ compiler (`icpx`, **2026.1 or newer**; 2025.3 does not build the engine) and **oneMKL**
  (about 5 GB), `cmake` 3.24+, `ninja`, `git`, Python 3.
- For `./setup.sh --backend sycl`: **Docker** and the GPU driver, nothing else from the list above. `engine/sycl/setup_intel.py`
  builds and runs the engine in the `strata-sycl-dev` image from `engine/sycl/tools/Dockerfile`, which starts from a community
  llama.cpp SYCL image (`ghcr.io/snailium/...`), not an Intel or Strata image. On Ubuntu:
  `sudo apt install docker.io git`, then `sudo usermod -aG docker,render $USER` and log in again.
- VRAM: the port keeps the experts on the card (`--stream-experts`). A 32 GB card holds the Coder IQ1_M or IQ2_XS. Smaller
  cards mirror part of the experts in RAM and are slower.
  Under the wrapper's `STRATA_VERIFY_NO_HOST=1` there is no SSD expert tier on `xe`: every expert must
  be in VRAM or in the pinned RAM mirror (`STRATA_MIRROR_MIB`), and the engine refuses to start when
  the two do not cover the model. Size the RAM accordingly, or lower `--max-context`.

## Build with Docker (what `setup --backend sycl` uses)

About 10 minutes the first time. From the checkout, called `Strata` here:

```sh
cd Strata
docker build --pull -t strata-sycl-dev engine/sycl/tools     # once: about 6 minutes, a 13 GB image
H=$(basename "$PWD")
# Arc B-series: bmg-g31 (Pro B70), bmg-g21 (B580, B570, Pro B60). Arc A-series (Alchemist): leave out AOT (JIT) and use build-sycl
docker run --rm -u $(id -u):$(id -g) -v "$PWD/..:/work" -e AOT=bmg-g31 -e REPO=/work/$H \
    -e BUILD_DIR=/work/$H/build-sycl-aot strata-sycl-dev "cd /work/$H && bash engine/sycl/tools/build.sh strata"
```

`--pull` matters: [INTEL.md](INTEL.md#how-to-build-it) says why. Then run `./setup.sh --backend sycl`. Do not run
`python3 engine/sycl/setup_intel.py` by hand: on Ubuntu it fails with `externally-managed-environment`; `setup.sh` runs it in its own
`.venv`.

## Build without Docker

This builds the engine for running it by hand ([INTEL.md](INTEL.md#how-to-run-it-by-hand)). `setup` itself uses the Docker build.
Install oneAPI from Intel's apt repository:

```sh
wget -qO- https://apt.repos.intel.com/intel-gpg-keys/GPG-PUB-KEY-INTEL-SW-PRODUCTS.PUB \
  | sudo gpg --dearmor -o /usr/share/keyrings/oneapi-archive-keyring.gpg
echo "deb [signed-by=/usr/share/keyrings/oneapi-archive-keyring.gpg] https://apt.repos.intel.com/oneapi all main" \
  | sudo tee /etc/apt/sources.list.d/oneAPI.list
sudo apt update
sudo apt install intel-oneapi-compiler-dpcpp-cpp intel-oneapi-mkl-devel ninja-build cmake git
```

Build the engine through the top-level CMake option or by configuring the `sycl/` project directly:

```sh
source /opt/intel/oneapi/setvars.sh
cmake -S engine -B build-sycl -G Ninja -DCMAKE_C_COMPILER=icx -DCMAKE_CXX_COMPILER=icpx -DSTRATA_ENABLE_SYCL=ON
#   or: cmake -S engine/sycl -B build-sycl -G Ninja -DCMAKE_C_COMPILER=icx -DCMAKE_CXX_COMPILER=icpx
cmake --build build-sycl --target strata
```

| Option | Effect |
| --- | --- |
| `-DSTRATA_SYCL_AOT=bmg-g31` | Compile ahead of time for Arc Pro B70. Needs `ocloc` (Intel's `intel-ocloc` package). Without it the first start JIT-compiles every kernel (about 47 s). |
| `-DSTRATA_SYCL_AOT=bmg-g21` | The same for B580, B570 and Pro B60 |
| `-DSTRATA_SYCL_PARITY=OFF` | Skip the kernel tests (on by default). Run them with `ctest --test-dir build-sycl` on the card. |

`setup_intel.py` looks for `build-sycl-aot/strata` or `build-sycl/strata` in the checkout. With the top-level option the
engine is at `build-sycl/sycl/strata`, so use `-S sycl` or set `STRATA_SYCL_BIN`.

## Setup and running

```sh
./setup.sh --backend sycl [setup's usual options, e.g. --model IQ2_XS --context 32768]
```

Setup continues with `engine/sycl/setup_intel.py`, which finds the Arc in sysfs, uses the SYCL engine you built, and writes the
config and `run-<model>.sh`. On a card under 12 GB or an `i915` card (the A-series) it writes the small-card config
([INTEL.md](INTEL.md#arc-a750-and-the-other-alchemist-cards)). It downloads and packs the model the usual way. Windows has no
path: `setup --backend sycl` on Windows stops and points here.

Things that matter on an Arc (details in [INTEL.md](INTEL.md)):

- **Do not ask for more VRAM than the card has.** On the `xe` driver an allocation past VRAM can push buffers into RAM until
  the machine runs out of memory and stalls. Leave about 1.5 GB free.
- `SYCL_CACHE_PERSISTENT=0`: the persistent JIT cache crashed on Xe2 during the first compile.
- Two cards: `ONEAPI_DEVICE_SELECTOR=level_zero:*` (the image pins `level_zero:0`; `strata-sycl.sh` passes the variable
  through) and `--layer-split`.
- `--layer-split auto` on two equal cards takes the split that leaves the fullest card the most VRAM to spare, within 0.2% of
  the best predicted time (`STRATA_SPLIT_HEADROOM_TOL`). `STRATA_SPLIT_HEADROOM=0` turns that off. A full card under `xe` moves
  buffers to system memory instead of failing. The startup line names both splits when the choice moves.
- **Two Arc B-series cards decode faster by default.** With exactly two B-series cards (B50, B60, B65, B70, B570, B580) in a layer
  split, the first card starts the next window while the second still checks this one (`--pipeline-windows 2`), and setup writes
  `--spec 2` for the pair. On 2x Arc Pro B65 this decodes 17% to 23% faster than the old serial `--spec 4` setup, 5 pairs out of 5:
  chat 71-74 tok/s against 60-63, JSON 80-83 against 67-68, code 72-78 against 59-65, plain text 67-68 against 56-57. The answers are
  those of a serial `--spec 2` run (100 of 100 agent requests); a serial `--spec 4` run differs in a rare near-tie (3 of 100).
  One card, an A-series card, a mixed pair and three or more cards run as before. `--pipeline-windows 0` turns it off, and a
  `--spec` of your own, put in the config's `user_args`, is kept.
- **Arc Pro B60:** PCI id `8086:e211` (`lspci -nn`), `sycl-ls` prints `Intel(R) Arc(TM) Pro B60 Graphics 20.1.0`, so
  `-DSTRATA_SYCL_AOT=bmg-g21` is the right target. `setup_intel.py` knows both B60 ids, `e211` and `e221`. On a `--layer-split`
  the startup line "N experts are neither in VRAM nor mirrored" counts the other card's layers; read the following
  `100% of the experts resident` lines. Set `STRATA_MIRROR_MIB=0` there, or the pinned mirror is allocated and not used.
- **`setvars.sh` and `set -u`:** `source /opt/intel/oneapi/setvars.sh` in a shell with `set -u` stops at
  `OCL_ICD_FILENAMES: unbound variable` (oneAPI 2026.1.1). Source it before `set -u`.
- **Without Docker:** `engine/sycl/serve/strata-sycl.sh` needs Docker. Natively, `source setvars.sh`, export `SYCL_CACHE_PERSISTENT=0`,
  `ZES_ENABLE_SYSMAN=1` and `STRATA_VERIFY_DEVICE_PLAN=1`, then run `build-sycl-aot/strata` or `engine/sycl/serve/server_intel.py`
  with an `exe` that does this. A normal user is not in the `render` group on Ubuntu, and then `sycl-ls` shows only the CPU.
- `STRATA_VERIFY_NO_HOST=1` (set by `strata-sycl.sh` unless the config's `"env"` says otherwise) is needed on `xe` cards when part
  of the experts is not in VRAM, and is left off on the `i915` A-series ([INTEL.md](INTEL.md)). The config's `"env"` block and
  any `STRATA_*`, `ONEAPI_*`, `UR_*`, `IGC_*`, `SYCL_*` or `ZES_*` variable of the server's environment reach the engine
  through `strata-sycl.sh`.

## Tested cards

> **Measured on:** the hardware in each row, Linux. Versions are the engine version of that report, not the current release.

| Who | Hardware | Result | Reported in |
| --- | --- | --- | --- |
| Port author | Arc Pro B70 32 GB, Ubuntu 24.04, 0.1.31-sycl | Coder IQ1_M: 70-78 tok/s decode, about 790 tok/s prompt; IQ2_XS: 51-64 tok/s; 256K context | #423, [INTEL.md](INTEL.md) |
| Community | 2x Arc Pro B70, `--layer-split` | Flash-Next IQ3_XXS 66 tok/s decode, 394 tok/s prompt | #423 |
| Community | Arc Pro B50 16 GB | Coder IQ1_M about 23 tok/s, IQ2_XS about 25-27 tok/s, up to 128K | #423 |
| Community | Arc B580 12 GB, WSL2 | IQ2_XS about 21 tok/s, Coder about 15 tok/s; device loss also seen | #423 |
| Community | 2x Arc Pro B60 24 GB, `--layer-split`, Ryzen 5 5600, 64 GB, PCIe 3.0 x8 per card | Coder IQ1_M: 56.6 tok/s decode, 428 tok/s prompt (2,129 tokens); Flash-Next IQ2_XS: 58.6-61.3 tok/s decode, 436 tok/s prompt; all experts in VRAM; 8K context | [report](bench-results/2026-10-04-community-2x-arc-pro-b60/README.md) |
| Community | One Arc Pro B60 24 GB | Coder IQ1_M with 4,042 of 12,288 experts mirrored in RAM: 11.9 tok/s decode | same |
| Strata on Windows (this fork's native port; app and engine numbers measured on 0.1.47, rebuilt and parity-checked on 0.1.51, 0.1.52, 0.1.54, 0.1.56, 0.1.57, 0.1.58 and 0.1.59.1) | Arc Pro B70 32 GB (xe), Core i9-9900, 64 GB, Windows 11 25H2, oneAPI 2026.2, Level Zero V2 | Coder IQ1_M: prompt 1,451 / 1,407 tok/s (4K / 16K) as installed and 1,340 / 1,351 tuned; decode 51 / 62 on the chat questions, 66 / 79 on nine short-answer questions, agent session 58 / 64. IQ3_XXS with its experts streaming: 40.3 tok/s on the mirror path, 64.6 on the arena path (the default now when they do not fit). See "Windows" below | [Coder IQ1_M](../bench/results/2026-10-21-community-arc-pro-b70-coder-iq1_m/), [all experts resident](../bench/results/2026-10-21-community-arc-pro-b70-coder-iq1_m-all-resident/), [IQ3_XXS](../bench/results/2026-10-21-community-arc-pro-b70-iq3_xxs/) |
| Maintainers | Arc Pro B70 32 GB (xe), 0.1.40.2 and later | Flash-Next IQ3_S with 11.5k of 24.6k experts resident: 10-prompt gate passes, prompt 980-1,000 tok/s on 4K tokens, decode 30 (prose) to 41 (code) tok/s | [INTEL.md](INTEL.md#arc-pro-b70-with-a-model-that-does-not-fit-flash-next-iq3_s) |
| Maintainers | Arc A750 8 GB (i915) | Flash-Next IQ3_XXS about 10-19 tok/s decode | [INTEL.md](INTEL.md#arc-a750-and-the-other-alchemist-cards) |
| Maintainers | 2x Arc Pro B65 32 GB (xe), 0.2.8 | Flash-Next IQ3_S, every expert in VRAM, the JIT package build: decode 71-83 tok/s (chat, JSON, code), prompts 1,261 / 1,511 / 1,628 tok/s at 4K / 8K / 16K | the bullet above |

Two cards on `xe` (2x Arc Pro B70, IQ3_S, 0.1.44): `--layer-split auto` picked a split at about 11 tok/s where
`--layer-split 30` ran about 54. The auto choice now prefers the split with the most VRAM headroom (above).

**Not tested by anyone:** Arc on WSL2 with the current engine, integrated Intel GPUs other than the Arc B390 (see
[Integrated Arc GPUs](#integrated-arc-gpus-the-b390-panther-lake)), and pictures on a Battlemage card with a GPU
reader. Pictures work on the A750 (on by default, read on the CPU). This fork adds a native Windows path for the
B-series, with the measurements in the table above and in the Windows section below. See
[INTEL.md](INTEL.md#pictures-on-an-arc).

## Integrated Arc GPUs: the B390 (Panther Lake)

A GPU built into the processor, such as Panther Lake's Arc B390, has no memory of its own: what the engine calls VRAM is the PC's
RAM. On Linux the engine plans such a GPU as one pool of memory with the system (#6448). Discrete cards are not affected.

- **The cache is sized from the RAM.** The room is `MemAvailable`, plus the pages the GPU driver keeps pooled from an earlier
  load (`GPUReclaim` in `/proc/meminfo`; a kernel that reports 0 there, as 7.0 did in #2412, adds nothing), less a headroom left
  for the rest of the system (`STRATA_UMA_HEADROOM_GIB`, 6 GiB unless set). The start prints these figures in one line. Level
  Zero's own free figure is not used on such a GPU.
- **No second copy in the same RAM.** With `--expert-cache auto` there is no pinned mirror: the experts the cache cannot hold
  are read from the file by the host (or, with `STRATA_VERIFY_NO_HOST`, refused, below). The prompt loan's mirror is off
  (`STRATA_LEND_MIRROR=N` turns it on, with `STRATA_MIRROR_MIB` for its room when the cache is automatic). With a cache size
  you give, the mirror gets the rest of the pool less `--vram-reserve-mib`. KV streaming is not turned on by itself.
- **A model that does not fit is refused at once.** With `--stream-experts` and `STRATA_VERIFY_NO_HOST`, an automatic cache that
  cannot hold every expert ends the start as soon as it is sized, with how many experts and GiB are short, instead of after
  the fill.
- `STRATA_UMA=0` plans the GPU as a card, as before; `STRATA_UMA=1` plans any GPU as one that shares the RAM.

`./setup.sh --backend sycl` still stops at built-in graphics, so such a GPU runs from a run config written by hand.

> **Measured on:** Arc Pro B390 (Panther Lake, 8086:b086, xe), Core Ultra X9 388H, 62 GiB LPDDR5X shared, Linux 7.2, compute
> runtime 26.35, Swift 1.5 IQ3_XXS with `--expert-cache auto --stream-experts` at a 128K context. At each of three starts all
> 24,576 experts were in one 39.97 GiB cache with no mirror, and at least 6.2 GiB of RAM stayed available. Decode: 26.3 tok/s on
> a code prompt and 20.4 on the answer to a 6K prompt (19.1 and 13.3 before this planning, with a cache of 8,400-13,400 slots
> and a 19-25 GiB mirror). A 6K prompt is read at about 335 tok/s, against about 394 before.

## Windows

Windows has a native path: no Docker, no WSL, no bash. `START-HERE.bat` finds an Intel Arc through the display
registry and offers it beside NVIDIA / AMD when both are present, then hands the run to `engine/sycl/setup_intel.py`
as on Linux. The engine is `build-sycl-win\strata.exe`, which setup builds with `engine\sycl\tools\build_windows.bat`
when it is missing (`sycl\tools\` before the 0.2.17 layout move), and the run config carries the oneAPI runtime
folders in `lib_dirs` instead of the container's `sycl_root`. The build uses MSVC and oneAPI (`icx` + oneMKL); SYCL's
GCC-style flags are spelled for icx on Windows in `engine/sycl/CMakeLists.txt` (`/fp:precise`, `/Qmkl:sequential`),
and the few POSIX calls are behind `#ifdef _WIN32`.

What has been run ÃƒÂ¢Ã¢â€šÂ¬Ã¢â‚¬Â measured on 2026-10-20 on Windows 11 25H2, Core i9-9900, Arc Pro B70 32 GB, driver 32.0.101.8976,
oneAPI 2026.2, MSVC 14.51 (Visual Studio 18):

- `sycl\tools\build_windows.bat`: the whole `sycl` project, 232 targets, 0 errors, 50 executables, among them
  `strata.exe` (40 MB) and the kernel parity tests.
- `positioned_file_test.exe`: PASS ÃƒÂ¢Ã¢â€šÂ¬Ã¢â‚¬Â 8 threads on one shared handle, an offset past 4 GiB, short reads, end of file,
  an invalid handle, a missing file.
- `python tools\test_setup_*.py`: all pass except `test_setup_golden.py` (19) and `test_setup_unsloth.py` (4), which fail
  the same way on upstream main without the Windows work (0.2.3.1: 46 of 48 files pass).
- the model: Coder IQ1_M on the B70 through Level Zero (11,264 experts resident, 21.46 GiB of VRAM, ready in about
  58 s from a cold start), `tools/strata_bench.py`, 3 runs per test, medians: chat decode 51.3 tok/s (34.1-66.6),
  first token 0.45 s; a 4K prompt 1,451 tok/s, first token 2.81 s; a 16K prompt 1,407 tok/s, first token 11.47 s; an
  agent session 57.7 tok/s decode (26.8-74.4), 69.3% of each turn's prompt read from the conversation cache. The
  Linux B70 row for the same model is 70-78 tok/s decode and ~790 tok/s prompt: prompt reading is clearly ahead on
  Windows, and decode depends heavily on the question mix (see the next line). This PC is a Core i9-9900 with 64 GB
  of RAM and the JIT build (`STRATA_SYCL_AOT` not set); the 32K prompt test skipped itself because the context is
  exactly 32,768 tokens.
- Two follow-ups on that decode figure. The AOT build (`STRATA_SYCL_AOT=bmg-g31`, built beside the JIT one) measured
  the same (chat 50.0 vs 51.3 tok/s, 4K prompt 1,394 vs 1,451, agent decode 61.4 vs 57.7: within run-to-run noise), so
  JIT is not what the decode number is about. And the chat median moves with the questions asked: a fixed nine-question
  set (three prompts, three rounds) gave 66.0 tok/s (56.6-70.5) on the same server, which overlaps the Linux figure.
  `--spec 2` instead of 4 gave 56.3 tok/s on those nine, so the default T=4 is the better setting here.
- Fitting every expert changes the balance. The default `--prefill 4096` and 1 GiB reserve leave 11,264 of the Coder
  IQ1_M's 12,288 experts in VRAM (21.46 GiB of 31.16). With `--prefill 2048 --vram-reserve-mib 512` the cache holds
  12,131 (23.12 GiB), and on the same suite chat decode is 61.6 tok/s (53.2-82.8, against 51.3), the agent session
  63.8 (57.7), first token 0.39 s (0.45); the 4K prompt falls to 1,340 tok/s (from 1,451) and 16K to 1,351 (from
  1,407), because the chunk is half the size. On the nine fixed short questions the same change is 78.6 against 66.0.
  That is a trade for chat-heavy use, not a default: the prompt path wants the bigger chunk. The tuned figures are
  engine 0.1.47; the default ones they compare against are 0.1.46.1, and the engine measured the same on both
  (chat 61.8 -> 61.6).
- Three tuning checks on the same unit, so nobody has to repeat them. The prompt chunk trades directly against decode:
  `--prefill 2048` holds 12,219 experts and gives 76.9 tok/s on the nine questions with 1,284 tok/s on 4K; 4096 holds
  11,524 and gives 71.2 / 1,350; 8192 holds 10,015 and gives 53.3 / 1,423; `auto` holds 12,086 and gives 75.9 / 1,244.
  `--batch 4` is a loss on this port: four concurrent 100-token requests total 29.5 tok/s (7-9 each) against 71 for
  one stream, and the batch path drops the cache to 10,223 slots, so serial is the setting for agents here. The card
  is not clock-limited: under decode Sysman reports the GPU at its 2,800 MHz TDP ceiling (driver request 4,250, no
  throttle reasons) and memory at 19,000 MHz, so power and clocks leave nothing on the table.

**Check Level Zero first: the engine needs it.** The port's config asks for the free-VRAM query and command graphs,
so `sycl/setup_intel.py` refuses a card that SYCL offers only through OpenCL. `sycl-ls` is the check: a
`[level_zero:gpu]` line for the card means the engine will run, an `[opencl:gpu]` line on its own means it will not.
On the PC measured here it works: `sycl-ls` lists the Arc as `[level_zero:gpu] ... Unified Runtime over Level-Zero V2
... 20.2.0 [1.15.39183+4]`, and `strata.exe --list-devices` reports `"driver":"level_zero"` with
`free_memory_supported` and `command_graph_supported` both true, against the driver's Level Zero API 1.15.

If the card appears as OpenCL only, check `HKLM\SOFTWARE\Intel\oneAPI\LevelZero\1\LevelZeroLoaderPath`: it has to be
the **folder** that holds `ze_loader.dll` (`C:\Windows\System32`), not the DLL itself. The 2026 adapter carries a
static loader that appends `ze_loader.dll` to that value (`create_library_path` in `source/inc/ze_util.h` of Level
Zero), so a file path makes it look for `...\ze_loader.dll\ze_loader.dll`, `zeInit` then answers
`ZE_RESULT_ERROR_UNINITIALIZED`, and SYCL reports no Level Zero platform while a direct `zeInit` through the loader
still succeeds. That was the whole failure measured here: the value had been written by hand as a file path.
`UR_L0_DEBUG=1 sycl-ls` prints the adapter's own reason, and `ZEL_LIBRARY_PATH` set to the folder is the per-process
equivalent. Fixing it needs an administrator:

```powershell
Set-ItemProperty 'HKLM:\SOFTWARE\Intel\oneAPI\LevelZero\1' -Name LevelZeroLoaderPath -Value 'C:\Windows\System32'
```

The kernel parity tests that need no model were run on the B70 through Level Zero the same day with `ctest`, which
applies each test's own arguments and environment: 30 of 31 pass (rope, sampler, elementwise, cvec, kv_q8 / q4 /
hybrid / steps / stream, quantize_act, router_top10, s_gemv and its q8k form, s2_gemv and its q8 form, bf16_gemv,
dequant_s2, gr_multi, gdn, verify, qsa, esimd_moe, resident_plan, shared_expert, sycl_router_fast, esimd_moe_mode and
sycl_payload_pairs; `xmx_group` skips itself without the AOT build). One fails: `s2_expert_grouped_parity`'s 20-group
`moe_grouped_s2` and resident cases, where the new grouped kernel differs bitwise from the previous one on Battlemage.
Measured: the worst absolute difference is 5.7e-06 on an output scale of 38 (1.5e-7, one to two float32 ULPs), it is
identical across runs (deterministic, not a race), and with an fp16 output the result is bit-identical; both kernels
also stay within 1e-7 of the host reference, and the "hit" variants are bitwise identical. So it is how the new kernel
associates the sum, not a wrong answer; the test's bitwise contract is left as it is. `gr_parity`'s
`STRATA_QFUSE` block prints `SKIP (the SYCL port does not build STRATA_QFUSE)` instead of failing, because the kernels
return false with "SYCL port: never writes the q8_1 images". Run them through `ctest`: `sycl_payload_pairs`
needs `STRATA_DOORBELL_CHECK=1`, because its resident-publish path copies `x` only with that check, and a bare run then
reports 120 failures that are not there. `qsa_prompt_attn_parity` prints PASS for int8 and fp16 at 32K and exits 2.

**If the engine dies with `0xC0000005` at startup, look at `C:\Windows\System32\ze_loader.dll`.** Windows keeps one
Level Zero loader there and every process uses it. A graphics driver installed from a manual extraction can leave an
old one behind (1.2.3, 2021, in the case measured here) while the driver ships its own beside `ze_intel_gpu64.dll` in
the DriverStore (1.32.0, the same driver that ships `ze_intel_gpu64.dll` 32.0.101.8976). The old loader has no
`zeInitDrivers`, which the 2026 SYCL runtime asks for, so the runtime crashes instead of reporting no device. Compare
the two `FileVersion`s; replacing the System32 copy with the driver's needs an administrator, and the file is owned by
`TrustedInstaller` and usually mapped by Intel Graphics Software, so it has to be renamed aside rather than
overwritten. `sycl-ls` stops crashing with the driver's loader in place.

**Ship Intel's oneAPI runtime DLLs; a self-built SYCL runtime is not a drop-in.** A report on PR #3607 (Arc Pro B60
24 GB and a GPU-less Windows VM) built intel/llvm v7.2.0's Windows SYCL runtime (`sycl9.dll` plus the UR adapters)
from the same sources as their cross-built compiler. It loads standalone and `sycl-ls` finds the OpenCL CPU device
through it, but beside `strata.exe` the engine dies at startup with `0xC0000142` because `mkl_sycl_blas.6.dll` fails
to initialize (LoadLibrary error 1114) - the same without a GPU, so Level Zero is not the deciding factor. With Intel's
genuine oneAPI 2026.2 runtime DLLs beside the same binary, it runs. While oneMKL is in the link, the package needs
Intel's redistributable runtime; setup copies it.

Re-checked after merging upstream's 291 commits (0.2.2, engine 0.1.47) on 2026-10-21: the build is clean again (234
targets, 51 executables, upstream's new `tq_sycl_parity` among them and passing on the B70), `positioned_file_test`
passes, 30 of 31 model-free parity tests pass, and the tuned figures above come from that engine. The default
configuration was re-measured too and did not move either: chat decode 50.1 tok/s against 51.3, first token 0.45 s both
times, 4K prompt 1,436 against 1,451, 16K 1,387 against 1,407, agent session 62.1 against 57.7, cache 11,258 experts
against 11,264 - every pair inside the run-to-run spread, which is wider than the difference between the two engines
(the same question measured 34 to 68 tok/s within one configuration). Upstream's trellis and Gyro kernels do not apply
to the models measured here. One workflow note: a running server holds
`build-sycl-win\strata.exe`, so the link fails with `LNK1104` until it is stopped.

**0.1.48.1 (0.2.3.1, 2026-10-23).** Upstream's release made Intel Arc a released engine package on Linux and turned
pictures on for every Arc card, B-series included. The merge needed one conflict resolved in this file (upstream's
Linux paragraph kept, the Windows sentence restored) and one decision: on Windows pictures stay off by default,
because no picture request has been run on this port. Rebuilt with `sycl\tools\build_windows.bat`: 234 targets, 0
errors, 51 executables, and `strata.exe --version` answers `strata 0.1.48.1` (upstream added `--version` to the SYCL
engine). `positioned_file_test` passes. Of the 39 model-free parity tests in ctest, 37 pass:
`s2_expert_grouped_parity` fails as it did before (about 1.5e-7, 1-2 float32 ULP, deterministic, fp16 output
bit-identical), and `ple_parity` cannot open the Q2_0 fixture it names by default on this PC; pointed at the Coder
IQ1_M PLE shard it reports 0 failures. A request through `serve/server.py` on this build answered normally (32 tokens,
42.6 tok/s decode on a cold cache). The model was not re-benchmarked on 0.1.48.1.

**0.1.51 (0.2.6, 2026-10-25).** Rebuilt against 0.2.6: 234 targets, 0 errors, 51 executables, `strata.exe --version`
prints `strata 0.1.51`; `positioned_file_test` passes and 37 of 39 model-free parity tests pass (the two known ones:
the grouped-MoE difference, worst 7.91e-08 of sum|term|, and `ple_parity`'s missing Q2_0 fixture). The benchmark suite
against this 256K serving configuration (prefill 2048, 512 MiB reserve, all 12,288 experts resident) measured chat
decode 62.6 tok/s (59.3-94.2, n=9), an agent session of six turns 69.2 (58.3-84.0, n=15) with 69.2% of each turn's
prompt from the cache, and prompts of 4K / 16K / 32K at 1,086 / 1,192 / 1,175 tok/s. Long-context retrieval found the
code at 36.7K, 89.2K, 149.2K, 200.9K and 231.2K tokens (1,132 down to 822 tok/s). The full report is
`bench/results/2026-10-25-community-r-arc-tm-pro-b70-qwen3-8-flash-next-coder-iq1-m`.

**0.1.52 (0.2.7, 2026-10-27).** Rebuilt against 0.2.7: 241 targets, 0 errors, and ctest now lists 52 tests (upstream added thirteen host-only ones). 50 pass. The two failures are the ones this PC has always had: `ple_parity` cannot open the Q2_0 fixture it names, and `s2_expert_grouped_parity` differs from the previous kernels on the grouped path only, worst 1.06e-07 of sum|term|, with every cache-hit path bitwise identical. `positioned_file_test` passes. The merge needed two conflicts resolved: `sycl/CMakeLists.txt` keeps this fork's `positioned_file_test` and gains upstream's new tests, and `setup.py` keeps the Windows SYCL start branch. Upstream's start path probed CUDA before it reached the Intel branch, so `setup.py` now sets `found = []` on that path; `tools/test_setup_sycl.py` is 48 of 48 again.

The same 256K serving configuration as 0.1.51 (prefill 2048, 512 MiB reserve, all 12,288 experts resident), run twice on one server, measured prompt 1,094 tok/s at 4K and 1,198 at 16K (0.1.51: 1,072 and 1,172), decode 75.4 / 69.8 / 65.4 tok/s on the short / 4K / 16K prompts (73.7 / 68.2 / 63.9), and first token 0.58 / 3.78 / 13.72 s (0.59 / 3.86 / 14.03). Sanity checks 12 of 12, as before. That is about +2% on everything: the two runs agree within 0.2% on every median, and the 16K prompt rate is outside 0.1.51's range (1,196.5-1,198.0 and 1,197.3-1,199.7 against 1,170.3-1,173.2), so this is a real gain, small as it is. None of the 0.2.7 performance notes names Intel or SYCL and this port's own changes in the release are checkpoint and park handling, the PLE reader and the sampler, so the gain sits in shared code. Reports: `bench/results/2026-10-27-dev-256k-standard-v1` and `-b`.

**0.1.54 (0.2.8, 2026-10-30).** Rebuilt against 0.2.8: 245 targets, 0 errors, and ctest is 53 tests, 51 passing Ã¢â‚¬â€ the same two failures this PC has always had (`ple_parity`'s missing Q2_0 fixture and `s2_expert_grouped_parity`, worst 1.06e-07 of sum|term|), plus the new `pipeline_auto_test`, which passes. The merge was clean; `tools/test_setup_sycl.py` is 48 of 48.

0.2.8's headline numbers are for two Arc B65 cards (decode 71-74 tok/s against 60-63). On one B70 at 256K the decode is unchanged (75.6 / 70.0 / 65.5 on the short / 4K / 16K prompts, against 75.4 / 69.8 / 65.4 on 0.1.52), but **prompts came out slower**: 1,030 and 1,019 tok/s at 4K against 1,094, and 1,078 and 1,071 at 16K against 1,198 Ã¢â‚¬â€ 5.8% and 10.6% down, the two runs within 0.5% of each other, first token 15.3 s against 13.7. `STRATA_ATTN_BATCH=128` Ã¢â‚¬â€ the prompt attention batch is new in 0.2.8, budgeted and 32 by default Ã¢â‚¬â€ recovers about 2% (1,038 at 4K, 1,094 at 16K) with decode unchanged and all 12,288 experts still resident; 256 is no better (1,067 at 27K against 128's 1,073), so the serving config sets 128. The rest of the difference is not the batch and I did not trace it; this release's SYCL work is the verify window (verify.cpp +109, generate.cpp +196), the attention budget and the decode attention kernel. Sanity checks 12 of 12 in all three runs. Reports: `bench/results/2026-10-30-dev-256k-standard-v1`, `-b` and `-attn128`.

**0.1.56 (0.2.10, 2026-11-04).** Rebuilt against 0.2.10: 262 targets, 0 errors, and ctest is 57 tests, 55 passing. The 0.2.9 and 0.2.10 prompt work reaches this port and it shows on the same 256K configuration: prompt 1,249 tok/s at 4K and 1,444 at 16K (0.1.52: 1,094 and 1,198; 0.1.54: 1,030 and 1,078), decode 81.6 / 72.9 / 74.2 on the short / 4K / 16K prompts (75.4 / 69.8 / 65.4 on 0.1.52), first token 0.61 / 3.33 / 11.39 s (0.59 / 3.86 / 14.03), sanity checks 12 of 12. That is +14% and +20% on prompts over 0.1.52 and +8%, +4% and +13% on decode; the serving config also sets `STRATA_ATTN_BATCH=128` (see 0.1.54), which is part of it.

The ESIMD int8 prompt attention (new in 0.2.10, on by default for Battlemage) is worth keeping: the same 27K-token prompt reads at 1,448 tok/s with it and 1,251 without, 13.6%. It is also the one new parity failure: `qsa_prompt_attn_parity` measures 3.4e-4 against FP64 on an output scale of 3.56 (1.6e-4 against the old kernel, where the test allows 1e-4), and passes with `STRATA_PROMPT_ATTN_ESIMD=0`. The likely cause is this build's flag handling - icx warns that `-ffp-contract=off` is ignored under clang-cl, so FP contraction differs from upstream's Linux build - and not a wrong kernel, but that is unconfirmed until a rebuild with the flag in a form clang-cl accepts.

Two fixes came out of the merge and are in the branch: `sycl/serve/server_intel.py`'s `engine_args` wrapper forwards the argument `serve/server.py` added in 0.2.10 (`announce=`), without which no start worked after the merge; and an integrated GPU beside the Arc no longer stops setup (budiony, #3607). Report: `bench/results/2026-11-04-dev-256k-standard-v1`.

**0.1.57 (0.2.11, 2026-11-05).** Rebuilt against 0.2.11: 262 targets, 0 errors, `strata 0.1.57`. ctest grew to **85 tests** (0.2.11 adds 28) and **83 pass**; the two failures are the ones this PC has always had (`ple_parity`'s missing Q2_0 fixture and `qsa_prompt_attn_parity` on the ESIMD int8 path, which passes with `STRATA_PROMPT_ATTN_ESIMD=0`). `test_setup_sycl` 52/52 and `test_vram_fit` 50/50; the six setup-suite failures fail identically on a clean `v0.2.11` worktree (verified for `mac` and `menu` there, and for the other four on 0.2.10). The merge needed one resolution, in this port's `sycl/serve/server_intel.py`: upstream fixed the same start crash as `543147d0` (`engine_args(cfg, exe, announce=)`), so its wrapper was taken and the fork's `*args/**kwargs` variant dropped. Two fork-visible lines survive: `wintrust.dll` among the Windows OS libraries in `packaging/binary_deps.py`. The `sycl` row in `BACKEND_MATRIX` was left as upstream has it (`linux-x86_64` only): upstream's own tests assert that Windows is not a committed SYCL target - `tests/terminal/test_sycl_package.py::Recipe::test_a_sycl_package_needs_an_arch_tag_and_only_linux`, `::ArcChoice::test_windows_has_no_intel_package_and_says_why` and `tests/tuning/test_components.py::TestCompatibility::test_a_backend_that_is_not_committed_to_on_a_platform_is_refused` all fail with `windows-x86_64` added, on Linux and on Windows CI alike. This fork's Windows path does not consult that table (`sycl/setup_intel.py` and `sycl/serve/server_intel.py` start the engine directly), so nothing here needs it; publishing a Windows engine component (option (b) in #5236) would need the row back together with those three tests changed, which is the product decision that issue asks for. The serving configuration was not re-measured on this build; the 0.1.56 numbers above stand. The server answered a request on 0.1.57 (`7`, 2.1 s).

**0.1.58 (0.2.12, 2026-11-07).** Rebuilt against 0.2.12: 262 targets, 0 errors, `strata 0.1.58`. The SYCL port changes by three lines in this release (`sycl/src/prefill/prefill.cpp`), and the merge was clean. ctest is 85 tests with **83 passing** â€” the same two failures (`ple_parity`'s missing Q2_0 fixture; `qsa_prompt_attn_parity` on the ESIMD int8 path, `FAILURES: 0` with `STRATA_PROMPT_ATTN_ESIMD=0`). `test_setup_sycl` 52/52 and `test_vram_fit` 50/50; the six setup-suite failures are the ones that fail on a clean upstream tree on this PC. Serving was not re-measured; the 0.1.56 numbers stand, and the server answered over the LAN on 0.1.58 with the 256K configuration.

**0.1.59.1 (0.2.13, 2026-11-10).** Rebuilt against 0.2.13: 262 targets, 0 errors, `strata 0.1.59.1` (the merge carried a hotfix suffix). One conflict, in `setup.py`: upstream added `intel_control_setup()` for the app's control mode while this fork has `auto_sycl_setup()` for source setup on Windows; both were kept, and the file now differs from upstream by 40 added and 6 removed lines, all of it this fork's branch. ctest is 85 tests with **83 passing** (the `ple_parity` fixture and the ESIMD int8 prompt attention). The setup suite is **65 of 66 files**: only `test_setup_download_length.py` fails, which fails on clean upstream too; the five that used to fail here (`coder`, `dsv41`, `mac`, `menu`, `unsloth`) pass on 0.2.13.

**0.1.63 (the 0.2.16 and 0.2.17 port, 2026-11-21).** This fork's Windows SYCL engine, rebased from 0.2.14 onto
upstream 0.2.16 plus 0.2.17 (the layout move, `sycl/` into `engine/sycl/`, and upstream's own engine code replacing the
ggml matrix kernels). Build: 0 errors, 299 targets, `strata.exe` reports `strata 0.1.63`. ctest: **76 of 98**. The 22
failures are the same ones 0.1.62 had and none is this port's: 19 `native_expert_parity_*` (upstream removed the ggml
matrix kernels and their test still uses `ggml_get_type_traits_cpu(...)->vec_dot` as its reference; the vendored
`engine/third_party/ggml` in 0.2.16 and 0.2.17 has no `vec_dot` at all, so the reference reads ~0), `window_wait_test`
(6 of its checks, all of the "names its site and step" kind, while its row and bounded-time checks pass), and the two
this PC always fails (`ple_parity` needs a Q2_0 model it does not have, `qsa_prompt_attn_parity` hashes differ).

**The answers did not change.** On the four greedy prompts the leak work used (19 to 3,022 prompt tokens, temperature
0, seed 7), 0.1.63 gives the same four SHA-256s as 0.1.60.1: `2689367b…`, `54c2832e…`, `54c2832e…`, `1bd229a9…`.

**It is faster than 0.1.60.1 on this card.** `standard-v1` at 256K, two runs per engine, the same serving config and
model, 12 of 12 sanity checks in all four runs:

| Case | 0.1.60.1 (run 1 / run 2) | 0.1.63 (run 1 / run 2) | Change (median) |
|---|---|---|---|
| prompt 4K, tok/s | 1,167.2 / 1,178.4 | 1,199.2 / 1,214.5 | **+2.9%** |
| prompt 16K, tok/s | 1,363.8 / 1,365.0 | 1,406.5 / 1,406.9 | **+3.1%** |
| decode short, tok/s | 80.8 / 80.8 | 82.7 / 82.8 | **+2.4%** |
| decode 4K, tok/s | 72.1 / 72.3 | 74.1 / 74.0 | **+2.5%** |
| decode 16K, tok/s | 75.1 / 75.1 | 77.1 / 77.0 | **+2.6%** |
| first token, 4K / 16K | 3.55 / 12.07 s | 3.45 / 11.70 s | −0.10 / −0.37 s |

Measured on an Arc Pro B70 32 GB, Core i9-9900, Windows 11 25H2 (10.0.26300), drive 32.0.101.8976, oneAPI 2026.2, Coder
IQ1_M at 256K with the serving config the section below describes (`STRATA_ATTN_BATCH=128`,
`UR_L0_CMD_BUFFER_USE_IMMEDIATE_APPEND_PATH=1`, the two Level Zero pins). The engines were
`build-sycl-win\strata.exe` built from this branch; the bench client ran from the 0.2.14 checkout, so the four result
reports name commit `e0d84f2c6` — read the **engine** line, 0.1.60.1 or 0.1.63, as the distinguishing fact. Reports:
`docs/bench-results/2026-11-21-dev-256k-port-0160-{a1,a2}` (0.1.60.1) and `-0163-{b1,b2}` (0.1.63).

**0.1.60.1 (0.2.14, 2026-11-16).** Merged upstream 0.2.14. The release keeps the published Intel package at 0.1.59; the source tree is 0.1.60.1 and this build reports `strata 0.1.60.1`. Three conflicts: `data/settings-register.json` and `docs/SETTINGS.md` (taken from upstream and regenerated with `tools/settings_register.py`, 1,073 settings, both of this fork's switches still registered) and `sycl/src/core/gguf_expert_source.cpp` (both includes kept: this port's `positioned_file.hpp` and the batch's `b60_layout_state.hpp`). The merge brought today's SYCL batch - PR #4185 and PR #3153, the single-B70 IQ2_XS preview from xiangyuT (67.1 to 94.85 tok/s decode on Linux) - and with it one Windows build break: the new `b60_gdn_split_local_kernel` declares `template <bool OUT>`, and the Windows SDK defines `OUT` as an empty macro, so `verify_kernels.dp.cpp` failed with `expected expression` until the parameter took this port's `WRITE_OUTPUT` name (the older GDN kernel was renamed for the same reason). Build: 0 errors, `strata.exe` 50.8 MB (was 43.4). ctest: 86 tests, **84 passing** - `ple_parity` (needs a Q2_0 model this PC does not have) and `qsa_prompt_attn_parity` (`FP32HASH` and `NEWHASH` differ, as on 0.1.58/0.1.59); `esimd_moe_parity` and the batch's new `gemm_stride_parity` pass once the loader in System32 is the driver's own (below). The full standard suite at 256K, two runs: prompt **1,197.2** and **1,180.8** tok/s at 4K and **1,384.3** and **1,378.0** at 16K, decode **79.5** and **78.6** on the short prompt, **70.7** and **70.0** at 4K, **73.3** and **72.4** at 16K, first token 0.66, 3.46 and 11.89 s, 12 of 12 sanity checks in each run. That is about **4% behind 0.1.56** on prompts (1,249.3 and 1,443.7) and 1-3% behind on decode, the same in both runs. The Level Zero command-buffer append path, `UR_L0_CMD_BUFFER_USE_IMMEDIATE_APPEND_PATH=1`, is worth **+2.8% to +3.7% decode** here and leaves prompt speed unchanged within the baseline's own spread (1,161.6 and 1,184.6 at 4K, 1,363.2 and 1,373.7 at 16K, against 1,197.2 and 1,180.8 and 1,384.3 and 1,378.0), so the serving config carries it; on a B60 the same setting was reported at +3-8% on prompts, which does not reproduce on this card.

**The engine stops on any prompt over about 69 tokens (measured 2026-11-15, Arc driver 32.0.101.8976).** 59 to 69 prompt tokens work; 70 exits the engine with code 2 in about 0.8 s with nothing in its log, and the 75-token standard warm-up and a 188-token prompt do the same. It is **not this branch**: the 0.1.56 engine built here on 11-04 fails identically. `STRATA_TRACE=1` and a temporary marker around the hyper-connection read put the death in its down projection - the first oneMKL bf16 GEMM after the norm; `STRATA_SYCL_BF16_DET=2`, the engine's own drift-free kernel, gets past that block and the run then dies in the GDN projections. The test suite names the cause: `esimd_moe_parity` prints `Intel oneMKL FATAL ERROR: Error on loading function 'zeDeviceGetSubDevices'` and exits 2, the same code the server reports. The same happens with the driver's loader v1.32.0, the 2021 v1.2.3, a v1.35.0 built from Intel's source, and with oneMKL 2026.2.1 from Intel's conda channel (`mkl_sycl_blas.6.dll`), so it is neither the loader nor the MKL version. The Arc driver that Windows Update installed on 11-11 (`setupapi.dev.log`, 01:14-01:16) exports only the table-based DDI (`zeGet*ProcAddrTable`) and no per-function `zeDeviceGetSubDevices`; the 2021 driver package still exports it, and oneMKL resolves that function directly. **Fixed on 2026-11-16 by the Arc Pro driver installer**, which did not change the display driver at all (still 32.0.101.8976) but replaced `C:\Windows\System32\ze_loader.dll` - the iGPU package's 2021 **v1.2.3** - with the Arc driver's **v1.32.0**. oneMKL evidently resolves through that copy: after the install `esimd_moe_parity` prints `all OK` and exits 0, the engine serves a 188-token prompt (21.6 s cold, 1.7 s warm), `gemm_stride_parity` passes, and ctest is 84 of 86. The V2 adapter, which is built for the table DDI, aborts with `0xC0000409` here and is not the answer. So the symptom to remember is a **stale `ze_loader.dll` in System32 after an iGPU driver update**, not the Arc driver version.

**Alchemist (A-series) support merged from shenef's fork PR #1.** Their finding is the one that matters on that hardware: an Alchemist refuses a single device allocation above **4.0 GiB**, so the expert cache stopped at 4 GiB and 5.4 GiB of an A770 stayed unused; `UR_L0_ENABLE_RELAXED_ALLOCATION_LIMITS=1` lifts it, which they measured as **+16% decode** (11.8 to 13.7 tok/s) in a one-variable A/B. Also merged: `NEO_FP64_EMULATION=1` (the `IGC_*` keys alone make the fp64 aspect answer yes while `double` kernels still fail), `STRATA_SYCL_ALLOW_NO_GRAPH_ASPECT=1` for a card that does not advertise `ext_oneapi_graph` but runs command graphs, the monitor and bench probe naming an Intel card on Windows instead of "unknown GPU", and a clearer engine error that tells the 4 GiB cap apart from a short page file. Tests were added for all of it (the PR had none): `test_setup_sycl` is 55/55.

**A test-lifetime bug fixed** (reported against this port by my1stlabs-del on an A770): `xmx_group_parity` copied from loop-local host vectors asynchronously and let them die before the queue wait, so it read freed memory where the copies were slow. The blobs now live for the whole case. It still SKIPs on this Battlemage build (it needs the AOT bmg / sub-group-16 kernels), so the fix could not be exercised here.

Serving was not re-measured on 0.1.59.1; the 0.1.56 numbers stand, and the 256K server answered over the LAN on this build.

**Batched expert staging copies, and where the Windows host leak actually is (2026-11-17, engine 0.1.60.1).** oneAPI
2026.2's `queue::memcpy` keeps about 1.4 KiB of host heap per call on this adapter and never frees it (#6162): the
prompt path's 200/516/680 B heap classes grow in lockstep, so the number of copies can be read directly from
`STRATA_MEM_TRACE=1`. `STRATA_PF_BATCH_COPY=N` (default **0**, off, the single-copy path unchanged) folds up to `N`
consecutive experts of one layer into one `ext_oneapi_memcpy2d`, taking the source pitch and the ring's slot pitch apart
(the ring borrows expert-cache slots, so its stride is `max_blob + 256`, not `max_blob`), and the stager allocates its 16
host buffers in one block so its rows are contiguous too. It folds **566 of 618** and **658 of 715** staging copies per
chunk (92%) into **160** and **157** 2D copies, with greedy answers byte-identical on four fixed prompts and ctest
unchanged at 84 of 86. **It does not reduce the leak**: three cold 5,250-token prompts grew private bytes by
+0.330/+0.129/+0.111 GiB against +0.324/+0.131/+0.113 with the switch off, and the heap's 200/516/680 B counts after
the same prompts changed by under 2%. The staging ring is about 2% of the prompt path's copies. Phase probes
(`STRATA_MEM_TRACE` now also samples each of the first three layers and the chunk's end) put the growth at **~100
blocks per layer** at a 1.5K-token chunk - far more than the ~13 staging copies a layer makes - so the leak is per
**queue command**, dominated by kernel launches, not per expert copy. Batching copies cannot fix it; the runtime is
where it has to be fixed.

**Two Windows traps after an OS or driver update (2026-11-11).** Windows updates KB5132061/KB5132688 left `C:\Windows\System32\ze_loader.dll` at **v1.2.3 (2021-06-18)** while the installed Arc driver ships **v1.32.0** in its driver store. That file is owned by `NT SERVICE\TrustedInstaller`, so an administrator cannot overwrite it with a plain copy (the copy is refused; take ownership first, or leave it alone). The engine died with `0xC0000005` inside `sycl9.dll` on the first device call, and `strata --list-devices` printed nothing. Two mechanical facts made it confusing: the registry value this port relies on, `HKLM\SOFTWARE\Intel\oneAPI\LevelZero\1\LevelZeroLoaderPath`, named System32, and a per-user copy of the value is ignored, so only the machine-wide one counts. Pointing that value at a folder holding the driver's own loader (`C:\ProgramData\Strata\levelzero`) fixed the crash.

With the loader fixed, the oneAPI 2026.2 runtime then switched to its **Level Zero V2** adapter, where this engine fails at startup with `UR_RESULT_ERROR_UNKNOWN` - although a plain SYCL program of the same toolkit enumerates the card on that platform. `SYCL_UR_USE_LEVEL_ZERO_V2=0` and `UR_LOADER_USE_LEVEL_ZERO_V2=0` in the run config's `env` put it back on the legacy adapter, after which the 256K server served normally (first request 5.8 s on a cold cache). **ctest needs the same two variables**: without them 65 of 85 tests fail on this machine, with them 82 of 85 (the two known, plus one below). Both settings are in the serving config now. Whether the engine should work on the V2 adapter is open (#5914).

**One test does not survive the driver's loader.** With v1.32.0 in place, `esimd_moe_parity` stops with `Intel oneMKL FATAL ERROR: Error on loading function 'zeDeviceGetSubDevices'`, though both loaders export that symbol and the engine serves normally. **The old loader is not a way out** (run 2026-11-14): with `LevelZeroLoaderPath` back at System32 (v1.2.3) and the V2 pin in place, both `strata --list-devices` and `esimd_moe_parity` die with `0xC0000005` - the same crash the loader swap fixed. So the driver's own v1.32.0 loader is required, the V2 pin is a second and independent requirement, and the oneMKL failure is the price of the pair on this machine (open in #5914).

**Arena copy import on Windows, and the Intel name (from Harshkamdar67's B60 branch, merged).** On Windows the arena stayed pageable (`cudaHostRegister` is a no-op in DPCT), so every expert the prompt path streamed went through a stager memcpy: ~6 GB/s on an Arc Pro B60 against 15-23 GB/s straight from an imported arena. The arena is now imported with `sycl_ext_oneapi_copy_optimize` after it is locked, and the prompt path DMAs from it directly (a new `ExpertSource::copy_ready`), with the imported range kept apart from `registered_bytes`, which also hands out device aliases, because the extension promises copies only. Measured on their B60, same binary, import on/off: **841 vs 699 tok/s** at 4K, **897 vs 809** at 16K, **5.5 vs 6.7 s** to the first token of an agent turn. `STRATA_ARENA_COPY_REGISTER=0` keeps the stager path and a refused import falls back with a note. The same merge fixes the Monitor and the bench report naming a GeForce instead of the Arc on a PC with both, and adds the test for it (`test_setup_sycl` 56/56). **Not exercised on this B70**: the serving model here has all 12,288 experts resident, so there is no arena; the arena path is the IQ3_S configuration, whose 47.9 GiB lock may refuse the import on a 64 GB machine - the fallback covers it.

**Their settings worth testing here:** `--prefill auto:32768` (worth +40% on 16K-32K prompts on a B60 that reports 23.3 GB, just under `PREFILL_BMG_MIN_GB`; this card reports 31.8 GB so the threshold does not bite) and `UR_L0_CMD_BUFFER_USE_IMMEDIATE_APPEND_PATH=1` (+3-8% on prompts there).

**Installing this branch's engine as a component.** `sycl/tools/package_windows_component.ps1` builds the engine into the component format Control and the app understand: it stages `strata.exe` with a `BUILD.json`, lets `packaging/package_engine.py` copy the oneAPI and MSVC runtime DLLs it imports, and writes `engine-component.json` with every file's SHA-256. On this machine it produced `0.1.59.1-windows-x86_64-sycl`, 196.8 MiB in 13 files, manifest `07298ede...`; `-Verify` passes, and the packaged `strata.exe` answers `strata 0.1.59.1` with **only its own folder on PATH**, so a clean PC needs no oneAPI install. Two things it cannot do from the fork side: Control *lists* the package but calls it "It was made for a different kind of graphics card than this computer has" (`engine_library._unfit` refuses at `backend_supported("sycl", "windows-x86_64")`, the row reverted above), and the app's engine picker uses the same table. A run config whose `exe` is the package's `strata.exe` starts and serves today - that is how this PC runs - but making the *app* choose it is the change #5236 has to decide, together with the three tests named above.

**Two settings that bite on a 24 GB card** (measured by an Arc Pro B60 owner, 2026-10-24). `--vram-reserve-mib` below
about 1024 moves the card's memory out from under the engine: decode fell from 36.3 to 3.76 tok/s at 512, and the
700 MiB default is already near the edge there. `--prefill 8192` helps only with `--prefill-borrow` and below about
32K context: at 8K it lifted a 16,000-token prompt to 852 tok/s (19.1 s to first token); at 64K the same pair gave
51 tok/s prefill and 7.9 tok/s decode, against 687 and 37.0 with `--prefill auto`.

**The expert profile tools default to 512 experts; the Coder has 256.** Pass `--n-expert 256` to
`make_profile_mix.py`: a profile traced on eight code prompts (`collect_profile_traces.py --mode routing`) measured
+12% on that B60 (38.35/36.92 to 42.04/42.04 tok/s) and removed the run-to-run spread.

**A build note.** A CMake shim that translates MSVC flag spellings into icpx's GNU dialect compiles and links, then
fails at the first prompt with `No kernel named ... native_q6_k_planar_adopt` (`native_mmvq.dp.cpp`) and
`iq_embed_rows` (`iq_kernels.dp.cpp`), in JIT and in AOT. The direct `icx` path in `build_windows.bat` emits them: a
Windows build is not one recipe, the flag dialect decides whether some kernels exist.

**Experts that do not fit: the arena, not the mirror (2026-10-24).** When a model's experts do not fit the card, setup
used the `--stream-experts` mirror on every xe card, so the experts the cache lacked were read from pinned host memory
over PCIe on most tokens. An Arc Pro B60 24 GB (Coder IQ1_M, 8K) measured 14.88 tok/s that way with 8% of drafts
accepted, against **36.29 tok/s and 62%** with the experts in ordinary RAM and the CPU computing the cache misses
(`STRATA_VERIFY_NO_HOST=0`, `--spec 2`): +88%. The same A/B on this B70 with IQ3_XXS (about 58% of its experts
resident) gave **40.30 tok/s with the mirror and 64.60 with the arena** (+60%), drafts accepted 86% to 100%, expert
cache hit rate 94-96% (one prompt, one warm-up, three requests, medians). Setup now chooses by fit on Windows
(B-series): `vram_fit.experts_fit_mib()` compares the room left for the experts with the model's `arena_gb`, and a
model that does not fit uses the arena and drafts 2 tokens per round instead of 4 (`--spec 4` cost 18% on that path on
the B60). The B70 with Coder IQ1_M at 256K leaves 26.5 GB for 23.4 GB of experts, so its config is byte-identical to
the previous generator (checked at 256K and 32K). Linux and the A-series keep their tested paths.

Token-for-token, the two paths are not the same, and the arena is not repeatable within one session. With the same
`--spec 2` on both (a native IQ pack refuses less) and greedy decoding: prompt A was byte-identical in all three
repeats on the mirror, identical across the paths in the first two, and the arena's third repeat diverged at character
174; prompts B and C gave the same answers with different wording (prose against a numbered list). That is the
near-tie rounding the engine already documents, amplified by the cache: the arena computes some experts on the CPU,
the mirror computes all of them on the GPU, and which experts the cache holds changes as a session goes on. The speed
is the trade: +60% on the B70 and +88% on the B60.

**The arena needs RAM, and it starts faster.** The engine locks the whole expert set in RAM: 40,927 MiB for IQ3_XXS
here (`expert arena: locked 40927 MiB`). On the same card the cache filled in 4.9 s with the arena against 43.0 s with
the mirror, which also builds an 18.29 GiB pinned copy in 37-40 s. Setup therefore takes the arena only when the PC has
the RAM for it (the model's `ram_gb`, or the arena plus 6 GB, whichever is larger) and otherwise keeps the mirror,
which is slower but needs less memory.

The estimate is close to the engine's own measurement: `experts_fit_mib()` leaves 24.7 GB for the experts on the B70
with IQ3_XXS, and the engine printed `expert cache auto: 25.68 GiB free`; on the B60 report it leaves 17.3 GB against
their 19.00 GiB. `--ple-io` stays at its default (`direct`) here: the engine's probe measured 62,991-66,681 rows/s
("fine"; the warning bar is 15,000), and on Windows the engine does not switch to mapped reads by itself - a slow probe
warns instead. `mmap`/`ram` are for a slow drive, not for the expert path.

**The arena and `STRATA_VERIFY_NO_HOST` do not mix unless the arena is imported** (#4698). Measured on the B70 with
Coder IQ3_XXS at 32K: with a pageable host arena (no `--stream-experts`) and `STRATA_VERIFY_NO_HOST=1` the reply is
256 `!` characters and an empty answer; with `=0` the same request answers 391. The device plan reads each routed
expert's rows from the arena and no host fills them. The engine now refuses that combination at the start, naming the
setting, and still allows a fully imported arena (the B60 case `prepare_for_device_copy` was added for). Two things
found on the way: a config from before the Level Zero V2 investigation needs `SYCL_UR_USE_LEVEL_ZERO_V2=0` and
`UR_LOADER_USE_LEVEL_ZERO_V2=0`, or it dies in the V2 adapter's UMF path (`zeMemAllocHost` null dereference, #5914);
and on this machine the 40 GiB import itself costs the device (`UR_RESULT_ERROR_DEVICE_LOST` at the first profile
fill), so the arena here runs with `STRATA_ARENA_COPY_REGISTER=0`.

**Serve needs an expert profile, and a mirror that holds everything.** The verifier refuses to start without the
profile-filled VRAM expert tier: with `--expert-cache auto` and no `--expert-profile`, the start ends with `verify:
needs the profile-filled VRAM expert tier (--expert-profile and --expert-cache)`. Setup passes
`terminal/data/expert-profile-sycl.bin`, a ranking of expert pairs that changes speed and not tokens, and adds it when
a config has none; a config written by hand should pass it too, or let the engine write one with
`--expert-profile-save`. On a 24 GiB card under `STRATA_VERIFY_NO_HOST` the pinned mirror must hold every expert the
cache does not: IQ3_S's 24,576 experts need `STRATA_MIRROR_MIB=61440` (53.3 GiB), while 30,720 MiB left 10,749 of
them unplaced and the start was refused (report on #3607, Arc Pro B60 24 GB).

What has **not** been run on Windows: pictures and the Docker path. Two cards have now run (2x A770 16 GB with a layer split, below), as has the Arc A-series (an A770 16 GB, below). WSL2 with an Arc has been used by one tester (the B580 row above), but setup cannot detect the
card there, because it reads `/sys/class/drm`, which WSL2 does not have.

Pictures are therefore off by default on Windows: setup passes `--vision none` unless `--vision yes` is given. (0.2.3
turns them on by default on Linux, where the A750 has run them; this port has not run one yet.)

### Arc A770 16 GB on Windows

An Alchemist runs on Windows through Level Zero like a B-series, with these differences.

- **A single device allocation above 4 GiB is refused.** `sycl::malloc_device` returns NULL at 4.0 GiB and succeeds
  at 3.5 GiB; host allocations are not capped. The expert cache is one allocation, so it was held to 3.15 GiB while
  5.4 GiB of the card stayed unused. `UR_L0_ENABLE_RELAXED_ALLOCATION_LIMITS=1` removes that check rather than
  granting memory: the cache then takes what is free (e.g. 7.48 GiB). Setup writes it for an Alchemist on Windows.
- **`ext_oneapi_graph` is not advertised, but command graphs work.** Setup and the engine skip the card on the aspect
  alone. `STRATA_SYCL_ALLOW_NO_GRAPH_ASPECT=1` opts in, and setup writes it for an Alchemist on Windows. Capture and
  replay run on oneAPI 2026.2; on oneAPI 2026.1 capture has crashed instead, where `STRATA_VERIFY_EAGER=1` without
  `--mtp` serves (#5505).
- **FP64 needs `NEO_FP64_EMULATION=1` on a Windows driver.** The `IGC_*` keys alone make the `fp64` aspect answer yes
  while a kernel that uses `double` fails to compile; with it they run. Setup writes it for an Alchemist on Windows.
  The test binaries need it, serving does not (#5505).

Decode and prompt, Coder IQ1_M, 16K context, 3 runs of 256 tokens each (`relaxed alloc` is
`UR_L0_ENABLE_RELAXED_ALLOCATION_LIMITS`):

| relaxed alloc | Expert cache | Decode | Short prompt | 4.4K prompt |
| ---: | --- | ---: | ---: | ---: |
| 0 | 3.15 GiB | 11.6 tok/s | 20.7 tok/s | 226 tok/s |
| 1 | 7.48 GiB | **14.2 tok/s** | **25.3 tok/s** | **235 tok/s** |

Measured on an Arc A770 16 GB, driver 32.0.101.9150, oneAPI 2026.2, engine 0.1.57. The answers do not change.
The shrink message's page-file advice does not apply to this failure: the request failed with 28.9 GiB of commit
free, and the limit reproduces with no model loaded. What the limit is worth depends on the bottleneck: on a Linux
A770 bound by the PLE table it moved the expert-cache hit rate from 60% to 80% with decode unchanged (#5578).

**A Windows A-series card now starts on the arena + stepped path**, not the pinned mirror. Setup cannot see an
A-series driver name on Windows (it reads `unknown`), so the card fell through the B-series rule's A-series exclusion
and kept the mirror. The rule now covers it: when the RAM holds the experts, the config takes the RAM arena,
`STRATA_VERIFY_NO_HOST=0`, `STRATA_VERIFY_STEPPED=1`, `STRATA_VERIFY_SPLIT=0`, `STRATA_ARENA_COPY_REGISTER=0`, and
`--spec 2` instead of 4; when the PC cannot hold the arena, it keeps the mirror exactly as before. The basis is the two
A770 runs on #3607 above (with MTP: 21.4-23.6 tok/s for the arena against 19.1-19.5 for the mirror on one box;
22.0 against 11.72 on shenef's). Linux is unchanged.

Three things to expect on this card.

- **Host-served experts (`STRATA_VERIFY_NO_HOST=0`) need segmented windows, not the doorbell.**
  The mode waits at every layer for a plan the CPU publishes into host-mapped memory, and on this driver a kernel
  inside a captured command graph never observes host-memory writes: a plain kernel sees a host store in 218 ms, the
  same kernel launched from a `command_graph` runs a 200,000,000-read bound (211 s) and never sees it. Arming the
  flags to `0xFFFFFFFF` before every window does not clear the wait either, so it is the read, not the value.
  `STRATA_VERIFY_STEPPED=1` records a window as segments and serves the CPU experts between them, with no kernel
  spinning: that is the mode to use. It could not run until 0.1.66 because the shared-expert join submitted a
  barrier on another queue's event while a segment was being recorded (`Event dependency from handler::depends_on
  does not correspond to a node within the graph`, then `0xC0000409`); the fix is in `verify.cpp` and is a PR
  candidate. Measured, Arc A770 16 GB, 16K INT8, 512 tokens, `--mtp`: arena with `NO_HOST=0` +
  `STRATA_VERIFY_STEPPED=1` + `STRATA_ARENA_COPY_REGISTER=0` + `STRATA_VERIFY_SPLIT=0` and `--spec 2` decodes at
  **22.0 tok/s** (two runs: 22.01, 21.82) with `pcie experts 0.00` per layer, against **11.72** for the pinned
  mirror with `NO_HOST=1`. Fewer, larger segments is most of it: `STRATA_VERIFY_SPLIT=0` took `--spec 4` from
  14.36 to 18.57, and `--spec 2` took it to 22.0 (`--spec 6`: 17.80, `--spec 3`: 16.21; `--spec 1` is refused
  because a native pack needs `T >= 2`). At those settings only ~4 experts per layer are CPU-served and the pool costs 14-16 ms/round, so the dominant
  term is "wait for rings" (56-58 ms/round): the engine is GPU-bound, which is why context size barely matters -
  8K decodes at 22.77, 16K at 22.0-22.55, and **64K at 21.42** (k8v4 KV, 512 tokens). `--pcie-frac` has no effect on
  the arena: the share is computed (90/256) but `pcie experts` stays 0.00 because the PCIe share is staged from the
  mirror and the arena has none.

  Reproduced on the branch, not just in the fork: 2x A770 16 GB, engine 0.1.69 (`aeb2e3b`), an IQ2_XS abliterated
  pack (18,742 experts), greedy, 128 tokens, one run per arm (reported on #3607). Without a drafter the stepped arm
  is only slightly ahead - 14.8 / 16.3 tok/s at 3.4 K / 15.5 K against 13.8 / 16.1 for the pinned mirror - and
  `22 tok/s` does **not** reproduce: every arm proposed at most 3 drafts and accepted 0 of 0, because that pack
  carries no MTP artifacts. With `--mtp` the figure does reproduce: 21.4 / **23.6** tok/s on the arena arm against
  19.1 / 19.5 on the mirror (+21%), drafts accepted 62/63 and 52/63. The `--mtp` layer is what the earlier arms were
  missing, and it costs 813 MiB of VRAM (5,839 -> 5,045 cache slots on one card).
- **The arena needs `STRATA_ARENA_COPY_REGISTER=0` on a 16 GB card.** The arena is imported wholesale for device
  copies, which a 16 GB card cannot hold: cache fill dies with `UR_RESULT_ERROR_OUT_OF_DEVICE_MEMORY` whatever the
  cache size. With the import off it loads and runs (prompt streaming goes through the stager at ~6 GB/s instead of
  the imported arena's 15-23).
- **The configuration depends on the free VRAM at the start.** On a 16 GB card a busy desktop can leave too little for
  the cache, and the engine then refuses with `N experts are neither in VRAM nor mirrored` - lower `--max-context` or
  raise `STRATA_MIRROR_MIB`.
- **Do not leave `UR_L0_DEBUG=1` set.** It writes millions of lines and seconds per handshake, and looks like a driver
  hang (#5505).

Measured on 0.1.65 and reported by an Arc A770 owner with **two** A770 16 GB cards (issue #5236), Coder IQ2_XS
(68 GB, 18,558 experts) with the mirror: `18558 of 18558 experts mirrored (24.95 GiB)`, 6018 slots on card 0. A
3137-token prompt with 128 greedy tokens read at **174.2 tok/s** and decoded at **12.90 tok/s** on card 0 (166.3 and
10.80 on card 1). Two limits on that configuration:

- A 16K prompt stops at the first verify window (`--spec 4`, position 12189 of 12194) - the window's wait, not the
  prompt; `--spec 0` and the wait's exact text are the next checks.
- `--layer-split 2` is refused **under `STRATA_VERIFY_NO_HOST`**: the second card's 6773 slots leave 16,779 experts
  neither resident nor mirrored, `STRATA_STAGE_TRIM=1` does not close it, and with no host the later stages' experts
  have nobody to serve them. With `NO_HOST=0` + `STRATA_VERIFY_STEPPED=1` the host serves the later stages and the
  split starts: `layer split: 6244 experts of the later stages are not in VRAM (served by the host)`. `--layer-split 23`
  read 15,469 tokens at **449.8 tok/s** (against 252.1 on one card) and decoded at 17.3; `--layer-split 2` is lopsided
  (card 0 keeps layers 0-1 and 1,024 slots) and lands at 15.7.
- **With MTP on, the split stops paying.** The draft head's 813 MiB costs cache slots (6,556 -> 5,970 on the split),
  so the split decodes 20.7 against 23.6 on one card and reads at 312.7 against 449.8 without MTP. On that box the
  fastest decode is one card + arena + MTP, the fastest prompt read is the split without MTP, and split + MTP is the
  worst of both.

Two build-environment traps, reported on the same run: `api-ms-win-crt-*.dll` are not in the root of `System32` but
under `System32\downlevel\`, and `vc_redist.x64` returns `0x80070666` when a newer runtime is already installed.

### Inkling-2-Mini (`strata-inkling`) on Windows

The shape engines build here too. `strata-inkling` is a separate CMake project with a SYCL backend that names Windows
and the B70 (`intel_gpu_bmg_g31`) in its own target list:

```sh
cmake -S engine/src/inkling2 -B build-inkling-win -G Ninja -DCMAKE_CXX_COMPILER=icx -DSTRATA_ENABLE_SYCL=ON
cmake --build build-inkling-win --target strata-inkling
```

**Build the drafter variant without oneMKL.** Two builds are possible, and they differ by more than link flags on this
card (measured here, SQ-15, Terminal server, `temperature 0`, 3 runs per arm):

| build | drafter | code prompt, 400 max | 6.4K prompt prefill |
|---|---|---:|---:|
| default (oneMKL) | off | 36.3 tok/s | 423.5 tok/s |
| default (oneMKL) | DFlash 2 | **3.8** | 65.9 |
| `-DSTRATA_SYCL_NO_ONEMKL=ON` (the CI build) | off | 36.9 | 195.1 |
| `-DSTRATA_SYCL_NO_ONEMKL=ON` (the CI build) | DFlash 2 | **66.1** | 97.5 |

So the drafter is a +79% decode win on the zero-oneMKL build (in line with CUDA and HIP) and a 10x loss on the oneMKL
build, where it also crashed once (`0xC0000409`). The oneMKL build keeps a much faster prefill, so which to run depends
on the workload: long prompts -> the default build without a drafter; interactive decode -> the noMKL build with DFlash 2.
Issue #7334 has the evidence.

One change was needed for the default build: on Windows oneMKL ships its SYCL domain as DLL import libraries
(`mkl_sycl_blas_dll.lib` -> `mkl_sycl_blas.6.dll`), and the backend's link block skipped oneMKL on Windows, so the link
stopped at `unresolved external symbol oneapi::mkl::blas::row_major::gemm`. It now links the import library and the
three core libraries. Like the main engine, it needs Intel's redistributable oneAPI runtime beside the exe.

Served by the Terminal server (`--engine strata --config <json>` with `"arch": "inkling2_loop"`), SQ-15
(14.35 GB) on this B70: loaded in 5.7 s, 14.85 GiB of device memory, KV 1184 MiB at 32K, 1 slot; a 317-token code
reply came out in 8.7 s (36.6 tok/s end to end), and a 29-token arithmetic question in 1.8 s. The vision file
(0.64 GB) loads with it.

**DFlash 2** (the 551.6 MB `strata-engine/Inkling-2-Mini-DFlash2` mix, as `dflash2.safetensors` beside the model) needs
both `"drafting": "dflash2"` and `STRATA_INK_DRAFTER=dflash2` in the config's env on SYCL - `--draft dflash2` alone
leaves the engine at `dflash2=0`. `--bench` never loads it on this backend (the B70 CI gate that uses it therefore
measures the plain path), so only the serve route exercises it.

**GGUF files serve directly (measured 2026-11-29).** The shipped `strata-inkling.exe` reads `.strata v1.1`, `.gguf` and
HF safetensors through the same `InkModelFile` path (`ink_main.cpp` -> the SYCL plugin), and the backend keeps GGUF
experts native instead of transcoding them: GSQ-RCO IQ3_S (11.43 GB, `ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF`, commit
`3570516`, SHA-256 `8a3515…`) printed `native lossless GGUF_RAW SG16+XMX kernels active for 3072/3072 experts (zero
S_K transcode)`, loaded in **7.05 s**, `VRAM experts=3072/3072 (8.87 GiB, 3 slabs)`, `DevAlloc=14.02 GiB`, KV 1184
MiB at 32K, one slot. A 45-token prompt's greedy code answer (210 tokens, correct) came out at **21.0 tok/s** with no
drafter. `--info` on the same file: `arch=inkling2_loop format=gguf build=GGUF-IQ1_S layers=24 visits=48 hidden=2304
vocab=200058 experts=128` (the file's own build label says IQ1_S although the repository calls the quant IQ3_S).
The standalone `ink_sy_main.cpp` CLI (Linux's `strata-inkling-sycl`) was the one `.strata`-only entry point; it now opens
through `InkModelFile` and dispatches to `load_from_model_file` like the plugin does.

**Tess-4.5, an Inkling-2-Mini fine-tune, runs from its NVFP4 GGUF (measured 2026-11-29).**
`migtissera/Tess-4.5-26B-A3B-GGUF`, `Tess-4.5-Inkling-2-Mini-NVFP4.gguf` (17,627,963,520 bytes, SHA-256 `e9c96d…`,
llama.cpp layout: NVFP4 experts in layers 0-19, Q8_0 non-expert tensors, F32 loop controllers). The engine reports
`build=GGUF-NVFP4`, loads in **9.64 s**, `VRAM experts=3072/3072 (14.71 GiB, 5 slabs)`, `DevAlloc=19.28 GiB`, KV 1184
MiB at 32K, one slot, and `native lossless GGUF_RAW SG16+XMX kernels active for 512/3072 experts` (the other 2560 go
through the S_K transcode). Greedy answers: a code prompt (150 tokens) at **32.0 tok/s**, and a hash-table explanation
with `17*23` (270 tokens) at **35.3 tok/s**, both correct. It uses Inkling-2-Mini's tokenizer and chat template (the
fine-tune publishes neither) and the Vision shard above; Tess's own `mmproj` and DSpark draft are not read on this
backend.

### Hy4-Flash (`strata-hy4`) on Windows

The biggest shape engine builds here too: `engine\src\hy4flash\sycl\build_hy4_sycl_windows.bat` is the Windows form of
the Linux `build_hy4_sycl.sh` - icx for all of it, the vendored zstd-dec instead of libzstd, no oneMKL. It needed one
Windows flag, `/DNOMINMAX` (Windows' `min`/`max` macros otherwise break `sycl::max`/`std::max` in the kernels), and
`/DZSTD_DISABLE_ASM=1`; `/arch:AVX2` is what gives the CPU expert pool its fast kernels (without it the pool reports
`isa=scalar`). Result: `strata-hy4 0.1.67`, 18.7 MB, 0 errors.

Files: `Hy4-Flash-SQ-64.strata` 62.03 GB, `Hy4-Flash-Engram-Q8.strata` 67.58 GB (streamed), `Hy4-Flash-Vision.strata`
0.93 GB. The tokenizer comes out of the model with `--export-tokenizer`, and the Terminal server drives it with
`"arch": "hy4flash"` (`--serve --native SQ --engram ENG`).

**Measured on this PC (63.8 GB RAM, Arc Pro B70, 8K context):** the default pool puts 6,268 experts in VRAM
(21.67 GiB) and 14,724 in RAM (35.42 GB, 0 cold), loads in 60 s - but the process commits about 70 GB on a 63.8 GB
machine, so decode pages at **0.6-1.1 tok/s**. `--ram-experts-gb 28` leaves 24 GiB free (11,404 in RAM, 3,320 cold on
the SSD, 7.42 GB) and gives **1.6 tok/s**; with `/arch:AVX2` as well, **2.0 tok/s** and correct answers (`391`,
`$0.05`). So the "64 GB RAM" in the model table is a floor with no headroom on Windows: either the pool pages or part of
it streams. It runs, but not at a speed for interactive use (the Coder IQ1_M is 73 tok/s and IQ3_S 17.7 on the same
card). One bug seen: `--info` on an Engram file crashes (`0xC0000409`, no output) while `--info` on the model file works
and the engine serves the Engram normally.

### Long-context coding on a 64 GB Windows PC: the commit wall

An agent session against the Coder IQ1_M at 256K (91 requests, prompts growing to 130K tokens) started showing client
retries although every request returned 200. The cause was Windows **commit**, not the model: 78.8 of 79.3 GiB
committed with 24.6 GiB of RAM free, so the engine's conversation-cache admission failed (`skip parking (physical RAM
admission; need 1673 MiB plus 2560 MiB floor)`), its mapped pack pages were evicted, and prefill fell from about
600 tok/s to **27-35**. A 132K-token turn read 122,651 tokens in 840 s and was cancelled by the client, and a 63K turn
decoded at **9.2 tok/s**.

The same 63K-token prompt on a lean config - `--kv-resident 65536` (was 32768) and `--conversation-cache-mib 2048`
(was 8192) - reached its first token in **35.5 s** (about 1,760 tok/s) and decoded at **74 tok/s**; the same prompt
again, with its prefix cached, reached the first token in **0.4 s** and decoded 172 tokens at **80.9 tok/s**. Commit
was 18.4 GiB after the restart and 56.8 GiB with the model loaded and one 63K request behind it; free VRAM fell from
1,520 to 654 MiB, the extra 32K of resident KV.

**The resident-KV size has an optimum, and it is not the maximum.** Four fresh-engine arms, each a 19,897-token probe
then a 62,587-token one, temperature 0, one slot:

| fresh engine | 20K: first token | 20K: decode | 63K: first token | 63K: decode |
|---|---|---|---|---|
| kv 65536, cache 2 GiB | 138 s | 58-66 tok/s | 35.5 s | 74-81 tok/s |
| **kv 32768, cache 2 GiB** | **15 s** | **82-89 tok/s** | **45 s** | **80-87 tok/s** |
| kv 65536, cache 0 | 137 s | 62-66 tok/s | - | - |
| kv 65536, expert cache 11000 | 88 s | 72-76 tok/s | - | - |

At 20K, doubling the resident KV to 65536 costs VRAM the expert cache needs: nine times slower to the first token and
about a quarter off decode, for a context that already fits in 32K. At 63K the two are equal. Removing the conversation
cache changed nothing, so it was not the cause of the original slowdown; keep it at 2 GiB for prefix reuse.

**An engine that has been serving for hours degrades.** The same kv 65536 config that reads 20K in 15 s fresh took
**385-428 s** after about two hours and 101 requests and decoded at **3.5-13 tok/s**; a restart restored it. Commit had
risen from 54 to 66.8 GiB and the engine's private memory to 50.2 GiB. Restart the engine when turns slow down, between
long sessions.

**A 128K cap is free.** `--max-context` sizes only the streamed KV pool at load, so halving 262144 to 131072 halves that
pinned allocation and nothing else:

| max-context | pinned KV at load | commit at load | 20K | 63K | 119K |
|---|---|---|---|---|---|
| 262144 | 3.09 GiB | 54.0 GiB | 15 s / 82-89 tok/s | 45 s / 80-87 tok/s | not measured |
| 131072 | 1.55 GiB | 52.2 GiB | 16.7 s / 68.5 tok/s | 36.1 s / 82.6 tok/s | 57.8 s / 83.1 tok/s |

The speed is unchanged within run-to-run noise at 128 output tokens, the pinned RAM halves, and a request over the cap
is refused instead of starting a five-minute prefill. The 119K probe completed with a correct answer.

**A client timeout looks like a server failure but is not.** A harness pointed straight at 8080 failed a 29.5K-token
prompt five times with nothing wrong on this side: the prompts never reach the proxy's capture, and the log shows each
attempt completing at 39-115 s (prefill 32-71 s, generation 7-44 s at 11-28 tok/s because the engine had been up ~14 h).
The client's roughly 60 s timeout explains exactly which attempts passed and which failed; each retry also re-read the
context cold. Point clients at the proxy, raise their timeout to minutes, cut retries, and restart the engine first.

**Output length dominates a working day, and the conversation cache must fit one snapshot.** A second day of client work
fell from ~105 tok/s in the morning to 12-19 by the afternoon for three stacked reasons: the client asked for
`max_tokens: 65536` (turns of 5,824-15,592 tokens, a 15K answer taking 19 minutes at 13 tok/s and blocking the single
slot); the engine had aged (private 59 GiB, commit 75.6 of 78.3 GiB, prefill down to ~209 tok/s); and the 2 GiB
conversation cache refused the 2,527 MiB snapshot (`skip parking (snapshot 2527 MiB exceeds available budget)`), with
128 evictions and `reused_kv_bytes=0`, so turns re-read their context. Restarting (128K context, kv 32768,
`--conversation-cache-mib 2048`) put commit at 52.1 GiB and a 20K prompt at 16.6 s to first token and 68.7 tok/s, and
the 2 GiB cache then parked two conversations of 1.33 GB with no eviction and no `skip parking`. Cap clients at
4,096-8,192 output tokens and keep the cache budget above the largest conversation's snapshot: the 2,527 MiB one needs
4096. **The launcher runs `args_written`, not `args`**, so an edit to `args` alone changes nothing - a config was edited
to 4096 and the engine ran at 2048 for a day. The engine's start line and `/metrics` `engine.conversation_cache_mib` are
the check.

**Two conversation-cache flags are missing from the SYCL port.** `--conversation-cache-min-tokens` and
`--conversation-cache-park-gain` exist in the shared engine (`engine/src`) and in upstream's docs, but not in this
engine, which has only `--conversation-cache-mib` (default 0 = off), `--conversation-cache-slots` (default 4) and
`--conversation-cache-min-free-mib` (default 2560). Passing either missing flag makes the engine print usage and exit.
Still true at 0.2.24: `engine/sycl/src/program/generate.cpp` parses those three and no more. Porting them is a small
follow-up.

**A degraded engine can be recycled between requests.** The server's `POST /unload?wait=1` stops the engine only when no
request is running or queued (it answers "busy" otherwise) and the next request loads it again, and `/metrics` carries
the numbers to decide with: `history.tok_s`, `history.prefill_tok_s_mean`, `live.state`. On this PC fresh is
90-105 tok/s decode, ~40 GiB engine private, 55 of 78 GiB commit; degraded is 12-19 tok/s, 59 GiB, 75.6 of 78.3. A small
watchdog (decode < 40 tok/s, or private > 45 GiB, or commit > 88 %, acting only at idle with a 30-minute cooldown,
then optionally a 1-token prewarm) recycles automatically instead of letting turns run 10-19 minutes; it refuses to act
while a turn is running, which was checked with a forced threshold.

**The Coder buys 1.9x the speed for one arithmetic trap (2026-12-02).** Twenty objective tasks - nine code tasks run
against their tests, nine arithmetic questions checked by value, two factual - went to both packs on a fresh engine:
**Coder IQ1_M 19 of 20 in 98.6 s, IQ3_XXS 20 of 20 in 187.1 s**. Every check was proved against a reference solution
before use, so a wrong test could not decide the result. **All nine code tasks passed on both packs**, and so did eight
of the nine arithmetic ones. The single difference is bat-and-ball: the Coder answers `$0.10` where the ball costs
`$0.05`, in 81 tokens, the same answer on every run, and one line of instruction fixes it - "set up an equation, solve
it" answers correctly in 230 tokens, "check your answer by substituting it back" in 128. So the weak spot is one class
of question and not arithmetic in general; the ten-task Python set is 34 of 36 for the same pack, failing only where the
budget went to thinking. Code took 79.6 s against 140.1 s over the nine tasks.

What keeps IQ3_XXS a second-opinion profile rather than the default is commit: its **40.9 GiB** locked host expert
arena put Windows at **85.5 of 86.2 GiB**, 0.7 GiB of headroom, and grew the page file from 14.8 GB allocated to 24 GB,
while the Coder loads at **51.8 of 79.1 GiB**. IQ3_XXS read 2,047 tokens in 7.2 s (**284 tok/s**, against the Coder's
717-1,216), decodes at 40-59 tok/s with an 83-93 % expert-cache hit, and loads in 100 s. Route a hard pass to it
deliberately, with the guard stopped, since its commit use would otherwise trip the watchdog.

**`STRATA_VERIFY_NO_HOST=1` stops the engine with a host expert arena.** The pack would not start at all: `strata.exe`
exited at once with no message and Windows logged `0xc0000005` in `ze_loader.dll` 1.32. With a host arena that is not
imported for device copies the engine crashes in the Level Zero loader, and where it does reach the arena it refuses
with `REFUSED: STRATA_VERIFY_NO_HOST=1 with a host expert arena (no --stream-experts) that is not imported for device
copies`. What serves is `STRATA_VERIFY_NO_HOST=0` with `SYCL_UR_USE_LEVEL_ZERO_V2=0`,
`UR_LOADER_USE_LEVEL_ZERO_V2=0` and `STRATA_ARENA_COPY_REGISTER=0`, the settings the experts-streaming arena path was
measured with; the Coder's config carries the two V2 pins and never hit this. A crash with no output at all, at the
start of load, is this signature: check the log for a single `engine started` line and the event log for
`ze_loader.dll`.




**0.2.24 (engine 0.1.72) is faster here, and the answers are unchanged.** The merge touched two generated files and
nothing else: `terminal/data/settings-register.json` and `docs/SETTINGS.md` are rebuilt from the merged tree with
`tools/settings_register.py` (1,620 settings, `--check` clean) rather than hand-merged, and every SYCL file, including
`engine/sycl/src/program/generate.cpp`, merged automatically. On the same config (Coder IQ1_M, 128K,
`--kv-resident 32768`, `--conversation-cache-mib 4096`), a fresh engine reaches the first token sooner and decodes
faster with each version:

| Engine | 20K prompt: first token / decode | 63K prompt: first token / decode |
|---|---:|---:|
| 0.1.60.1 | 16.6 s / 68.7 tok/s | 36.1 s / 82.6 tok/s |
| 0.1.70 | 17.3 s / 71.7 | 33.3 s / 82.7 |
| **0.1.72** | **15.7 s / 82.3** | **32.1 s / 84.7** |

Twenty objective tasks (nine code run against their tests, nine arithmetic checked by value, two factual) score 19 of
20 on all three engines, with the same 7,845 output tokens and the same single failure, so no answer changed. A
49-request agent session over 47.6 minutes ran at a **97.8 tok/s median** with **8.9 s** to the first token (the
longest prompt was 40,121 tokens), and restored 13,000-36,000-token snapshots from the parked cache in 74-94 ms.

**A long session still drifts, and a reload still fixes it.** Over about 55 minutes of that session the engine's
private memory went from 36 to 45.7 GiB and decode fell from ~98 to 78 tok/s; `POST /unload?wait=1` at idle and a
reload restored both. Expect this on this PC at every version measured: the ceiling is commit, and the growth is the
host-side cost of keeping a 24 GB pack resident.

Measured on the B70, Core i9-9900, 64 GB RAM, Windows 11 25H2 (10.0.26300), driver 32.0.101.8976, engine 0.1.60.1
unless a paragraph names another version, Coder IQ1_M, temperature 0, one slot, `--prefill 2048`,
`--vram-reserve-mib 512`. On a 64 GB machine the ceiling for this workload is **commit**, not free RAM: read
`TotalVirtualMemorySize - FreeVirtualMemory` before blaming the network, and keep the client's planned context at
about 96K or below. A cold 63K prefill is 45 s of silence, which is enough for a client's idle timeout to retry the
whole turn; a recording proxy that answers a streaming request immediately and sends an SSE `: keepalive` comment
every 8 s makes those retries visible and prevents them.

## Reporting a problem

Open an issue with the card, the driver version, the `sycl-ls` output, the oneAPI version, the model and flags, and the engine's
stderr. Results from real cards are what move more cards from tested to validated.

## History / older measurements

The first port (0.1.39) compiled with 0 errors on Ubuntu 24.04 (WSL2) with oneAPI DPC++ 2026.1.1 and oneMKL 2026.1: the
`strata` engine plus 157 targets, as SPIR-V (JIT). Kernel parity tests on a CPU (`ONEAPI_DEVICE_SELECTOR=opencl:cpu`, Ryzen 5
7600) passed 14 of 25, the same set as the 0.1.38 port; the failures were tight float tolerances, missing model fixtures and two
CPU timeouts. That was a compile-and-compute check, not a test of an Arc. The CUDA engine's greedy output stayed byte-identical.

The two B60 rows ran commit `6f32ec0` plus two small `sycl/` fixes, AOT `bmg-g21`, Ubuntu 24.04, `xe`, Level Zero V2, NEO
26.09.37435.12 and oneAPI 2026.1.1, without Docker. No one ran an unpatched 0.1.39 port on an Arc; the other rows were measured on
earlier versions.







**0.1.65 (0.2.19, 2026-11-22).** Merged upstream 0.2.19; the tree moves to `app/`, `engine/`, `terminal/`,
`tools/`, and `data/` becomes `terminal/data/` (expert profiles, draft vocabularies, the settings register).

One Windows SYCL build break, fixed in the merge: the new `strata_quant` (`engine/src/quant/x86`) resolves
`std::ldexp(float, int)` to `ldexpf`, which the `-fsycl` link cannot import - `LNK2019: unresolved external
symbol __imp_ldexpf` in `g_ue4m3_table`'s dynamic initializer, so `strata.exe` and `quant_bench.exe` both failed.
The same program links with `icx` alone and fails with `icx -fsycl`. The table is now built from double `ldexp`
and narrowed; a 256/256 comparison finds no differing bit pattern. Build: 0 errors, `strata.exe` 49.7 MB.
The SYCL server also needed `sampling_keys(sampling, **kw)`: the merge added `hy4`/`inkling` sampling options, and
every request returned HTTP 400 until the logprobs wrapper passed them through.

Decode on an Arc A770 16 GB, driver 32.0.101.9150, 16K context, INT8 KV, pinned mirror, `NO_HOST=1`, one cold
start per arm, a 65-token chat prompt, 256 tokens:

| Arm | Decode |
| --- | ---: |
| `--spec 4`, no `--mtp` | 5.41 tok/s |
| **`--spec 4` + `--mtp`** | **14.07 / 13.93** (two runs) |
| `--spec 6` + `--mtp` | 13.47 tok/s |
| `--spec 8` + `--mtp` | 11.14 tok/s |

MTP is worth 2.6x here and deeper drafting loses: acceptance is good at depth 3 and the extra verify work is not
paid back. `UR_L0_CMD_BUFFER_USE_IMMEDIATE_APPEND_PATH=1` fast-fails (`0xC0000409`) during window capture on
this card in **both** 0.1.60.1 and 0.1.65, so its +3% elsewhere is not available here. The host-served handoff and
the arena are covered in the Arc A770 section above: `NO_HOST=0` no longer faults, it stops on the wait guard.



**The CPU side is settled (2026-11-23).** The expert pool defaults to one worker per physical core, and that is
the right choice: on this i5-12600K, `--pool-affinity auto` (P-cores then their SMT siblings) decodes at 19.73
tok/s and `--pool-affinity p-cores` at 19.51, against **22.0** for the default, with the pool rising from 14 to
20-21 ms/round. SMT contention costs ~10% here, the same conclusion llama.cpp reached.

A real 128K serving session on the tuned arena (58 requests, 71,727 tokens, no errors) ran at a median of **18.75
tok/s**, mean 18.31, max 25.70. Prompts reached **62,892 tokens** (the server shortened `max_tokens` to fit the
131,072 context) and one generation produced **21,111 tokens** at 13.50 tok/s. Expert-cache hits rose from 31.9% at
the start to 70.6% at the end (mean 65.6%), and the per-quarter medians were 16.20 / 19.50 / 19.30 / 18.50 tok/s -
it warms up and then holds, with no drift over a two-hour session.

