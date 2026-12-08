## What this is

Jetson AGX Thor (`sm_110`) support, rebuilt on top of current `main` (0.2.27) and re-measured on the machine.
The previous version of this PR stopped at the 0.2.15 layout; this one is ported into the `app/ engine/ terminal/
docs/ tools/` tree, and every number in it was taken on the machine on this code.

Machine: one **NVIDIA Jetson AGX Thor** developer kit — L4T R38, Ubuntu 24.04.4, `6.8.12-tegra`, aarch64,
NVIDIA Thor `sm_110` (20 SMs), **122.8 GiB unified** (the CPU's RAM is the GPU's memory; `nvidia-smi` gives no
separate figure), driver **580.00**, CUDA 13.0 (nvcc 13.0.48, sbsa-linux), 14 CPU cores, NVMe WD PC SN5000S 1 TB.
NV power mode **MAXN** (`nvpmodel -q`).

Base: `origin/main` = **`f60fcb314` (v0.2.28)**. Every measurement in this PR was taken on **`f73230dbd` (v0.2.27) +
these commits**, and each report says so in its own header. The branch then took v0.2.28: that release changed none
of the engine files this PR changes, and on the Terminal side only `terminal/setup.py`, which merged cleanly around
the Thor code. Nothing was re-measured on a v0.2.28 build — re-running the engine build, `ctest` and the suites
against v0.2.28 is a follow-up pass, and rows below are labelled with what they actually cover.

## Why the part does not work today

Three independent things, each measured on the machine:

1. **The arm64 package has no `sm_110` code and its driver floor is one the Thor does not report.**
   `tools/packaging/build_cuda_linux_aarch64.sh` builds `--arch sm_121` / `compute_121` with
   `min_driver nvidia=580.65`. An L4T R38 Thor reports `580.00` (same r580 branch DGX OS reports as 580.65), and
   `sm_121` cubins cannot execute on `sm_110`. So the machine can neither install nor run the package.
   This branch builds `sm_121` + `sm_110` + `compute_110` and floors at 580.00.
2. **A 14-core Thor got one CPU-pool worker.** `physical_cores()` keyed the physical core by
   (`physical_package_id`, `core_id`); every Thor core reports `core_id` 0 — each sits in its own `cluster_id` —
   so 14 logical processors collapsed into one core. Measured here before/after the change, one probe against
   `libstrata_kernels_cpu.a`: `logical=14 physical_cores=1 / 0` → `logical=14 physical_cores=14 / 0..13`.
   *The same finding as PR **#7028** (@2b-rs, reported on DRIVE AGX Thor): this is #4559's measurement on the
   Jetson AGX Thor kit, plus a test that compares the engine's core key with sysfs' sibling lists, which asks
   nothing of the machine.*
3. **A warm page cache took the batch slots away.** On one memory for CPU and GPU, `cudaMemGetInfo` reports the
   pool minus used *and* minus the whole page cache — which is full of the model files the engine just read.
   Measured on this machine, same command, same pack, cache warm (101 GiB of it):

   ```
   strata-q36: 4 sessions (--batch): 1.43 GiB of VRAM each at a context of 32768 (5.73 GiB in all), 1.73 GiB free before them
   strata-q36: not enough VRAM for 4 slots at a context of 32768 (1.43 GiB each, 1.73 GiB free): use fewer slots ...   → exit 1
   ```

   `MemAvailable` at that moment was 97 GiB (the kernel hands that memory back when asked). Inkling-2 already
   credits it (`ink_cuda_mem_info`); this puts the rule in one portable, unit-tested header
   (`core/uma_mem.hpp`) and uses it for every device-memory question the q36 engine asks (11 sites). Same warm
   cache after the change: `97.52 GiB free before them`, four slots at 32768, every routed expert in VRAM
   (18.75 GiB). This is why a Thor serves after a boot and then stops serving.

Plus two fixes that were in the way of testing: `dp4a_rdna1`'s `"+v"` barriers are AMDGPU asm and stop the CUDA
test build on an aarch64 host (`impossible constraint in 'asm'`), and the first prompt's int8 expert buffers on an
integrated CUDA device (*the same fix as PR **#7029** @2b-rs*; this kit did not reproduce the failure itself, so
it is carried as their measurement — see the table).

## What is in it

Commits, in review order (the first is the integration of `main` under the old branch; the rest are the work):

| commit | what |
| --- | --- |
| `fc629a548` | integrate `main`@`f73230dbd` under the 0.2.15-era branch: the layout move resolved by reporting our changes into their new homes, not by picking hunks |
| `b4b736b68` | integrate `main`@`f60fcb314` (v0.2.28) so the PR sits on current main: clean, no measured engine file touched |
| `2db563d74` | `dp4a_rdna1`: the barriers are AMDGPU asm, so the host emulation builds on an ARM64 host |
| `950c150e3` | CPU pool: a core is what sysfs' sibling list says (credits **#7028**) |
| `b955c3c96` | prefill: an integrated CUDA GPU gets its first prompt's int8 buffers during the load (credits **#7029**) |
| `d7918c408` | q36: credit the page cache back on one-memory machines, + `core/uma_mem.hpp` + `uma_mem_test` |
| `07448c6d7`, `b48d84313`, `7e8ece7b8`, `5f9a69f6f` | the December measurements (standard suite, the switch set re-measured, the Hy4 arms, the spill census) + the Thor page + raw test outputs |
| `773fb1cd6`, `3cd9038fe`, `307ec2993`, `d234e1bfb`, `e90b953b1` | the hy4 shape package's arch list, why `ple_parity` cannot be green on arm64, the bench folder slimmed, the Qwen4 `q4_lite` row of the arm64 feed, and Qwen4-35B-A3B Compact served on the Thor |
| `dc15bda04` | README / model tables / packaging table wording |

Engine and Terminal: `engine/spark/build_engine.sh` reads the card from `nvidia-smi` when `ARCHS` is not given;
`tools/packaging/build_cuda_linux_aarch64.sh` carries `ARCHS="121;110"`, records
`--arch sm_121 --arch sm_110 --arch compute_110` and floors at 580.00; the release matrix pins
`pkg("linux-aarch64", "cuda", "cuda13", ("sm_121", "sm_110", "compute_110"), "580.00")`; `install.sh`, `doctor.py`,
`setup_config.py`, `targets.py`, `serve/server.py` (`drafting_vram_mib` treats `sm_110` as unified like `sm_121`);
`nv_defaults.cpp` carries the sm_110 speed table (`STRATA_SM110_PERF=0` off, `STRATA_DEFAULTS=026` omits it) with
assertions in `nv_defaults_test.cpp`.

## Validation (this machine, this code)

| check | result | how |
| --- | --- | --- |
| fat engine build on the Thor | **Passed** | `ARCHS="121;110" JOBS=12 engine/spark/build_engine.sh` → `strata 0.1.74.2`; `cuobjdump --list-elf`: 56 `sm_110` + 56 `sm_121` cubins (+4 `sm_121a`), `compute_110` PTX present |
| aarch64 engine package | **Passed** | `COMMIT=$(git rev-parse HEAD) tools/packaging/build_cuda_linux_aarch64.sh`; manifest `platform linux-aarch64`, `variant cuda13`, `archs sm_121, sm_110, compute_110`, `min_driver nvidia 580.00`; `package_engine.py --verify` and the library check pass on the machine |
| Terminal resolves and serves with that package | **Passed** | `STRATA_COMPONENTS_DIR=<locally built> strata launch --family qwen36 --model ud-q4_k_xl --context 32k --parallel 4` → engine 0.1.74.2, model already installed, served |
| Qwen3.6-35B-A3B standard suite, 32K/4 slots | **Passed (11 of 12 sanity)** | `strata bench run --suite standard-v1`: decode 49.7 / 38.2 / 20.8, prompt 1508 / 1354 (short/4K/16K), TTFT 0.20 / 2.71 / 12.13 s; `R4` failed ("the answer is not one strict JSON value"). Data: `docs/bench-results/2026-12-05-community-jetson-thor-sm110-0227/qwen36-32k-standard/` |
| CPU pool fix | **Passed** | probe against `libstrata_kernels_cpu.a`: 1 core before, 14 after; `pool_cores_test` now checks the engine's key against sysfs |
| page-cache credit | **Passed** | same command, warm cache: refuses at 1.73 GiB before, serves at 97.52 GiB after; `uma_mem_test` covers the arithmetic |
| sm_110 switch table on current code | **Passed, table kept** | IQ3_S 32K/4: 7 arms + 12 interleaved paired rounds; off = −4.6 % serial / −6.8 % four-up; `HC_UPMIX=0` +1.6 % four-up 6/6, `SPEC_COST=2` −1.9 % serial 0/3. Data in the same folder |
| Hy4-Flash SQ-64 (`.strata`, 62 GB) on `sm_110` | **Passed (serving), measured (settings), partial (suites)** | own shape engine built for `sm_110` and packaged (`--shape hy4`, `id strata-hy4`, bundled zstd, `RUNPATH $ORIGIN`, arch list `121-real;110-real;110-virtual` so the binary matches the manifest, `--verify` ok); served at 32768 with experts 40/48 GiB of the one pool, `--draft dfly2`: **17.2 tok/s serial, 16.5 four-up, TTFT 0.62 s** (serving-smoke, repeat 3, arms interleaved twice each, warm cache). Arms: `--draft off` −19.5 % serial, `--vram-experts-gb 24` −27 %, `--engram` on −17 % serial, `--max-context 131072` +0.7 % (free), `--chunk 2048` −0.1 % (no effect). `parallel-mixed-v1` did **not** complete 4-way (7 of 10 phases at `--request-timeout 600`). Data + reading: `docs/bench-results/2026-12-05-community-jetson-thor-sm110-0227/hy4-sq64/` |
| C++ test suite on the Thor | **Passed 419 / 423** | named failures: `neon_dot_cmp`, `neon_dot_cmp_nonfinite` (**opened separately as #8314** — measured here: 76,151 of 1,200,000 q8_0×q8_0 rows differ from the oracle by 1-2 ULP, 1,217 of 300,000 in the non-finite variant; the arm64 dispatcher hands out the oracle for that pair today, so nothing in serving is affected), `expert_cache_segmented_test` (`FAIL VRAM not given back` — Tegra returns pages without moving `cudaMemGetInfo`), `ple_parity` (its oracle is the GSQ-RCO **Q2_0** pack at `../Q2_0/…-00002-of-00002.gguf`: not on this machine, and that pack's CPU kernels are x86-only, so no arm64 machine can install it). **Not** re-baselined against unmodified `main` in this pass |
| Focused tests + feed tests, raw output kept | **Passed** | `pool_cores_test`, `uma_mem_test`, `nv_defaults_test`, `q36_context_fit_test`, `q36_expert_info_test`, `prefill_fused_q36_test` (exit 0 each); `test_release_matrix.py` + `test_linux_aarch64.py` 31 passed. Transcripts in `docs/bench-results/2026-12-05-community-jetson-thor-sm110-0227/tests/` |
| Terminal tests around feed / matrix / setup, on the v0.2.28 merge | **Passed (81, 2 skipped)** | `pytest terminal/tests/terminal/test_release_matrix.py test_linux_aarch64.py test_feed_aarch64.py test_install_scripts_env.py test_install_sh_cards.py test_install_engine_file.py test_fixapp_0217_setup_backend.py test_gh_0217_installed.py` on `b4b736b68`; transcript `tests/feed-tests-on-v0.2.28-merge.txt`. **Not** the whole Terminal suite, and no engine rebuild on v0.2.28 |
| spill guard on the fat ARM build | **counted, not gated** | `check_cuda_spills.py` over the seven release libraries this build produces: **76 instances not allowed — 34 `sm_110`, 42 `sm_121`** (`libstrata_kernels.a` 20, `libstrata_qwen35.a` 6, `libstrata_pf_own.a` 50; all `LOCAL 0`, `STACK` 8-88 B; 38 of them in `strata::prefill::fused_q36`). The script reports `no baseline for sm_110/sm_121` (upstream's `cuda_spill_baseline.json` carries sm_120/86/75, sm_60 stated as none), while this branch's code-side tables cover 35 `sm_110` keys and 33 `sm_121` ones. **The gate never runs on arm64 in CI**: in a test build the release CUDA libraries are absent, so the tool exits 77 and ctest skips it — the numbers above exist because they were run by hand over a fat release build. Nothing widened from here; `--print-baseline` is the documented way if you want the gate on ARM |
| `jetson_clocks` | **Not run** | needs root; the machine was already at MAXN (`nvpmodel -q`), so clocks are the mode's own |
| Qwen4-35B-A3B (`q4_lite` shape component) on the Thor | **Failed with the published package, Passed with this branch's build** | the official aarch64 shape package (`v0.2.26` asset `strata-q4-lite-0.1.74-linux-aarch64-cuda-cuda13.tar.gz`) declares `archs sm_121, compute_121` + `min_driver nvidia 580.65` and `cuobjdump --list-elf` shows 32 `sm_121` cubins, no `sm_110`; this machine's Terminal says *“q4_lite 0.1.74 … not for this computer — it does not include support for this computer's graphics card”*. Built here (`SHAPE=q4_lite ARCHS="121;110" engine/spark/build_engine.sh`, engine 0.1.75.0; `strata --geometry` → `q4_lite`; 57 `sm_110` + 57 `sm_121` cubins + 57 `compute_110` PTX in `strata`, 33 + 33 + PTX in `strata-q4-lite`; `--verify` ok; the package needs `--include 'strata-q4-lite'` or Terminal reports a misleading "needs a newer engine") the same inventory says *“in use, newest”*. **All three `.strata` tiers serve and measure** at 32768 / 4 slots, decode short/4K/16K: Compact **43.3 / 41.5 / 42.3** (prompt 903 / 853, experts 8.00 GiB, load 1.5 s), Balanced **44.0 / 44.3 / 40.1** (890 / 850, 18.20 GiB, 10.3 s), Ultra **47.2 / 41.3 / 42.4** (879 / 840, 23.27 GiB, 23.1 s); sanity 9/12 Compact, 10/12 for both bigger ones. **Context is free**: `serving-smoke` 28.4 / 43.0 (serial / four-up) at 32768, 29.4 / 43.7 at 131072, 29.3 / 43.6 at 262144 with the same four slots (arena 2.1 GiB → 12.8 GiB), and the `standard-v1` cells move under 2 % out to 262144. Data `docs/bench-results/2026-12-05-community-jetson-thor-sm110-0227/qwen4-*/`; the `standard-v1` runs are marked `nonconforming` because a `.strata` pack gives the suite no model file to hash. Not run: the GGUF builds, Vision, `Loop`, `PLE-Q4` |
| Inkling-2-Mini SQ-20 (`.strata`, the `inkling2` shape) on the Thor | **Failed with the published row, Passed with this branch's build** | built `ARCHS="121-real;110-real;110-virtual"` (package 0.1.75.1, `strata-inkling` version string `0.1.74`): 1 `sm_110` cubin + 3 `sm_121`/`sm_121a` + `sm_110` PTX, RUNPATH `$ORIGIN`, `--verify ok`; the published `inkling2` aarch64 row is Spark-only (`sm_121`+`compute_121`, 580.65) like `q4_lite`/`hy4`. SQ-20 serves with four slots at 32768: decode **24.7 / 24.3**, prompt **833** tok/s, TTFT 0.4 / 4.1 s, **sanity 12 of 12** (instruction 4/4, retrieval 4/4, tool_call 4/4); `serving-smoke` 22.9 serial / 28.2 four-up, TTFT 0.20 / 2.69 s. Engine placement: `trunk=3.67 GB (0.48s), experts=3072 VRAM / 0 host (2.17s)`, 98377 MiB free after load, DFlash2 drafter auto-on (its probe measured 1.35x). **The suite's `prompt-16k` cell is unusable here and is left out**: its requests return `truncated` with `duration 0` and no `prompt_tokens`, and the tool then prints ~64,700 tok/s for a 16K prompt that took TTFT 16.4-18.9 s (~1.0K tok/s from the TTFT); same with the conversation cache on and off. Runs `20261206T163950Z-84d7173f` (cache on), `20261206T164846Z-3d82a6bd` (cache off), `c164664f87e54b39815ff29c429eabf8` (smoke); data `docs/bench-results/2026-12-05-community-jetson-thor-sm110-0227/inkling2-sq20-32k-{standard,standard-nocache,smoke}/` |
| Hy4-Flash GGUF engine (`STRATA_BUILD_HY4_FLASH`) on the Thor | **Not run** | the `.strata` shape engine is what was built and served here |
| Upstream CI on this PR | **Not run (parked)** | eight check-suites on the current head `275cb4663` sit at `action_required` (nine on the earlier `e90b953b1`); no run has been started for any of them: fork PRs need an owner to approve runs, and this branch touches no `.github` file (`git diff --name-only origin/main...HEAD -- .github` is empty). Separately, upstream's `Intake` ends in `startup_failure` on the last **100** consecutive `pull_request_target` events (other PRs too, e.g. run 47555188084) while its `issues` runs pass — so the needs-format label and the first-timer note are not being posted at all. On our fork the two workflows it has are green on the same commits (`Minimal serving runtime` 19m47s, `Portable monitor client` 1m15s) |
| About the size of this PR | data, not code | most of the ~47.6k insertions are benchmark evidence: 300 files under `docs/bench-results/`, biggest of them the November and December `results.json` per-request records. The retention rule (what raw data is kept, what is summarised, and why) is in `docs/bench-results/2026-12-05-community-jetson-thor-sm110-0227/README.md`, section "What raw data is in this folder" |
| DeepSeek sets, picture reading on Qwen3.6,

## Overlap with other open PRs

#7028 (CPU pool cores) and #7029 (integrated-GPU first-prompt int8 buffers) are other contributors' Thor fixes that
are still open. Both are carried here, credited in their commit messages, because without them a Thor is single
worker / restarts and nothing else could be measured. Happy to drop either commit if the maintainers take those PRs
first (the `pool_cores_test` addition and the `cudaDevAttrIntegrated` wording are ours).

## What to set on a Thor (measured here, not copied from the Spark)

- **Build** `sm_121;sm_110` with `compute_110` PTX (`ARCHS="121;110"`, or let `build_engine.sh` read the card), floor 580.00.
- **Qwen3.6 (q36)**: the sm_110 default table as it stands (`SPEC_COST HC_Q8 PF_FUSED HC_UPMIX SIDE_MIXER`) — dropping the set measured −4.6 % serial / −6.8 % four-up. Contexts 32768 at 4 slots is the shape measured (49.7 tok/s short decode; 1508/1354 tok/s prompt at 4K/16K).
- **Qwen4-35B-A3B (`q4_lite`)**: the shape build works on the Thor (`SHAPE=q4_lite ARCHS="121;110"` + `--include 'strata-q4-lite'`), all three `.strata` tiers measured at 32768 (decode 43-47 tok/s, prompt 840-920) and contexts to 262144 cost nothing measurable. The published aarch64 package does not run here — see the table.
- **Hy4-Flash SQ-64**: keep `--draft dfly2`, give `--vram-experts-gb` all the room the pool can spare, **leave the Engram shard off** unless its recall is wanted (−10-17 %), and take `--max-context 131072` — it measured the same as 32768.
- Do not expect `nvidia-smi` numbers, and do not read a low `cudaMemGetInfo` on a warm machine as an outage: it is the page cache, which the q36 change now credits.

## Split, if you prefer it that way

The stack separates cleanly: (a) build + package + feed/driver floor + release-matrix pins, (b) the three engine
fixes, (c) the sm_110 defaults table, (d) Terminal/docs/measurements. Say the word and I'll send them as separate
PRs.

## Known rough edges I did not paper over

- `neon_dot_cmp` / `neon_dot_cmp_nonfinite` failing on this CPU is an ARM64 kernel-correctness finding — **filed as #8314** with the counts, the ULP sizes and the fact that the dispatcher does not select the failing kernel on arm64 today.
- **`ple_parity` cannot be green on arm64, by design**: its required oracle is the GSQ-RCO Q2_0 pack, and that pack's CPU kernels are x86-only (`docs/JETSON_THOR.md` says so). `engine/cmake/strata_gpu_engine.cmake` makes a missing required fixture a hard error on purpose ("a test that passes by finding nothing to compare is the failure mode this project keeps re-learning"), so this branch does **not** flip it to a skip from a community PR. If you want arm64 ctest green, the minimal gate is `SKIP_RETURN_CODE 77` plus a 77 exit on hosts where the pack cannot exist — your call, one line.
- The spill guard: the current engine has kernels with stack frames on both arm64 architectures and neither architecture has a baseline, and in a test build the guard exits 77 (no release CUDA libraries) so it never runs on arm64 at all. Census in the December report; no allowance widened here.
- The suite labels this machine's `memory_kind` as `dedicated` because `nvidia-smi` has no separate figure; it is one pool.
- The hy4 shape package must be built `121-real;110-real;110-virtual`: a plain `121;110` configure emits cubins for both but **no PTX**, and the manifest then advertises `sm_121`/`compute_110` the binary does not carry. Rebuilt and checked here (`cuobjdump --list-elf` / `--list-ptx` on the packaged file, `package_engine.py --verify` ok, serves at 17.1 tok/s). Related and cosmetic: `strata-hy4 --version` prints `0.1.67` because `HY4_VERSION` in `engine/src/hy4flash/run/hy4_main.hip.cpp` defaults to the 0.2.21 engine numbering and nothing passes it, while the package version is the engine release — the same mismatch exists in today's x86 packages.
- A hand-written Hy4-Flash run config needs `"arch": "hy4flash"`: without it `retired.config_reason` reads Hy4's own tokenizer (`"pre": "deepseek3"`) as a retired DeepSeek config and the server stops before the engine starts. The Terminal writes it (`hy4_family.ARCH`); a bare config does not. Worth knowing for anyone scripting a Thor.
- The suite labels this machine's `memory_kind` as `dedicated` because `nvidia-smi` gives no separate figure; it is one pool.
- The **shape-engine rows of the aarch64 feed carry the same three-part problem as the main engine**: `q4_lite` (Qwen4-35B-A3B), `hy4` and `inkling2` are published for `linux-aarch64` with `sm_121`+`compute_121` and a 580.65 floor, so a Thor can neither install nor run them — measured, not inferred: the official `strata-q4-lite-0.1.74-linux-aarch64-cuda-cuda13.tar.gz` is refused by this machine's Terminal, and this branch's own fat build of the same geometry is accepted and serves Qwen4-35B-A3B Compact. Re-publishing those shapes with `sm_110` is a release decision — and now `inkling2` is measured the same way: this branch's fat `strata-inkling` (0.1.75.1) reads `in use, newest` on this machine and serves SQ-20 with sanity 12 of 12, where the published aarch64 row would not load here. Separately, the `ling32` aarch64 row lists `sm_75…sm_120/compute_120`, which is not the arm64 card list either.
- A shape package must be given its second program: `package_engine.py` ships only the entrypoint unless you pass `--include 'strata-q4-lite'`, and a component without it makes the Terminal say *“needs a newer engine than the one installed”* for a package that is merely missing a program. Cost me one confused launch.

Fixes #4559.
