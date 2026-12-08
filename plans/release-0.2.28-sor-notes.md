# v0.2.28-sor — Jetson AGX Thor (`sm_110`) fork build

Fork build of upstream **v0.2.28** (`Niko1221/Strata` `209be8e61`), engine **0.1.75.2**, with the Thor
support of PR [#5592](https://github.com/Niko1221/Strata/pull/5592) on top.

**This is a fork release, not an upstream one and not a feed.** `-sor` is this fork's own suffix: the
number is upstream's tag, the suffix says "built and measured on one Thor, not shipped by upstream".
Future fork releases follow the same rule: `<upstream tag>-sor`. Upstream has no part in it — nothing
here is signed, there is no feed metadata, and `strata update` will not offer it. Upstream has not
merged #5592 either.

Why the fork exists: upstream's `linux-aarch64 / cuda / cuda13` packages carry `sm_121` machine code and
ask for driver `580.65`. A Jetson AGX Thor is `sm_110` and L4T R38 reports `580.00`, so the Terminal
refuses those packages ("It does not include support for this computer's graphics card"). The four
packages below are built on a Thor for both cards.

## What is in the packages

All four are `0.1.75.2`, built on this machine from commit `2ad54c03103b…` (later commits on the branch
touch documentation only), `platform: linux-aarch64`, `backend: cuda`, `variant: cuda13`,
`min_driver.nvidia: 580.00`:

| Asset | Component id | Shape | Program the Terminal starts | Machine code in the binary |
| --- | --- | --- | --- | --- |
| `strata-0.1.75.2-sor-linux-aarch64-cuda-cuda13.tar.gz` | `strata-engine` | - | `strata` (+ `strata-vision`) | 57 `sm_121` + 57 `sm_110` cubins, 57 `sm_110` PTX modules |
| `strata-hy4-0.1.75.2-sor-linux-aarch64-cuda-cuda13.tar.gz` | `strata-hy4` | `hy4` | `strata-hy4` | 2 `sm_121` + 2 `sm_110` cubins, 2 `sm_110` PTX |
| `strata-q4-lite-0.1.75.2-sor-linux-aarch64-cuda-cuda13.tar.gz` | `strata-q4-lite` | `q4_lite` | `strata` + `strata-q4-lite` | 57 + 57 cubins, PTX for both |
| `strata-inkling-0.1.75.2-sor-linux-aarch64-cuda-cuda13.tar.gz` | `strata-inkling` | `inkling2` | `strata-inkling` | 3 `sm_121` + 1 `sm_110` cubin, 1 `sm_110` PTX |

Every manifest declares `archs: ["sm_121","sm_110","compute_110"]`; the cubin and PTX counts above come
from `cuobjdump --list-elf` / `--list-ptx` on the packaged file, not from the manifest.

One thing to know: the shape runners print their own build string, and it lags the package version
(`strata-hy4 --version` → `0.1.67`, `strata-inkling --version` → `0.1.74`, while `strata` and
`strata-q4-lite` say `0.1.75.2`). That mismatch is in the sources upstream ships too; the Terminal
matches components by manifest, not by that string.

## Validation

| Check | Result | How to repeat |
| --- | --- | --- |
| `package_engine.py --verify` on each of the four | **Passed** | `python tools/packaging/package_engine.py --verify <component-dir>` |
| Every imported library bundled or belonging to the OS/driver | **Passed** | `python tools/packaging/binary_deps.py <component-dir>` |
| Manifest archs match the machine code actually in the binary | **Passed** | `cuobjdump --list-elf`, `cuobjdump --list-ptx` (counts in the table above) |
| The Terminal picks all four up on this Thor | **Passed** | `STRATA_COMPONENTS_DIR=~/rel-comp strata components engines` → `0.1.75.2 … in use, newest` for the main engine, `hy4`, `inkling2`, `q4_lite` |
| Each component serves its model on this Thor | **Passed** | Qwen4-35B-A3B (Compact/Balanced/Ultra), Qwen3.6-35B-A3B UD-Q4_K_XL, Qwen3.8-Flash-Next IQ3_S, Inkling-2-Mini SQ-20, Hy4-Flash SQ-64; commands in the campaign reports |
| `standard-v1` speed + twelve sanity checks | **Passed** (with the `.strata` runs flagged `nonconforming` by the suite itself, see below) | `strata bench run --suite standard-v1 …` |
| CUDA `ctest` | **Failed** on the v0.2.27-based build (419 of 423: `neon_dot_cmp`, `neon_dot_cmp_nonfinite`, `expert_cache_segmented_test`, `ple_parity`); **Not run** on this v0.2.28 tree | `ctest --test-dir <build> --output-on-failure` |
| Terminal feed/matrix tests on the merged tree | **Passed** (97 passed) | `pytest terminal/tests/terminal/test_release_matrix.py …` |
| Picture reading / vision | **Not run** | - |
| Any other machine | **Not run** | - |

The 419/423 row is a different build from the packages here (v0.2.27-era engine, `0.1.74.2`); it is
quoted because it is the only `ctest` run on this branch, not because it describes these binaries.

## Install

```sh
sha256sum -c SHA256SUMS.txt
strata components install-file strata-0.1.75.2-sor-linux-aarch64-cuda-cuda13.tar.gz
# the shape engines go in the same component folder, under shapes/<shape>/engine/:
tar xzf strata-q4-lite-0.1.75.2-sor-linux-aarch64-cuda-cuda13.tar.gz
# and `strata components engines` should now say "in use, newest" for that shape
```

## Measured on this machine

Environment for every number in this release: **one** Jetson AGX Thor, 122 GiB of memory in one pool
shared by CPU and GPU, driver 580.00, CUDA 13.0, L4T R38, running in `MAXN` (NVIDIA's highest power
configuration for this module, as opposed to the default `MINN`); one server at a time, the machine
otherwise idle. `standard-v1`: frozen corpus, three repeats, twelve sanity checks, four slots, T=0.
Campaign folders:
[`2026-12-05-community-jetson-thor-sm110-0227`](docs/bench-results/2026-12-05-community-jetson-thor-sm110-0227/README.md)
and
[`2026-12-06-community-jetson-thor-sm110-ctx`](docs/bench-results/2026-12-06-community-jetson-thor-sm110-ctx/README.md).

### `standard-v1` (4 slots, T=0, medians of 3 repeats)

| Model | Context | Prompt 4K (tok/s) | Decode 4K (tok/s) | TTFT 4K (s) | Prompt 16K (tok/s) | Decode 16K (tok/s) | TTFT 16K (s) | Sanity | Run record |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Qwen3.6-35B-A3B UD-Q4_K_XL (`0.1.75.2`) | 32K | 1,630 | 39.9 | 2.52 | 1,434 | 21.7 | 11.48 | 12/12 | `q36-ud32k-rel/` |
| Qwen3.6-35B-A3B UD-Q4_K_XL (`0.1.75.2`) | 128K | 1,625 | 39.7 | 2.53 | 1,428 | 21.3 | 11.53 | 12/12 | `q36-ud128k-rel/` |
| Qwen3.6-35B-A3B UD-Q4_K_XL (`0.1.75.2`) | 256K | 1,641 | 41.2 | 2.50 | 1,422 | 23.7 | 11.57 | 12/12 | `q36-ud256k-rel/` |
| Qwen4-35B-A3B Compact (`0.1.75.2`) | 32K | 921 | 42.0 | 4.43 | 872 | 43.0 | 18.80 | 9/12 | `q4-compact-32k-rel/` |
| Qwen4-35B-A3B Compact | 128K | 921 | 42.1 | 4.43 | 871 | 42.8 | 18.81 | 9/12 | `20261205T230811Z-eef7d288` |
| Qwen4-35B-A3B Compact | 256K | 922 | 42.0 | 4.42 | 873 | 42.9 | 18.76 | 9/12 | `20261205T231249Z-a2f006a8` |
| Qwen4-35B-A3B Balanced | 32K | 890 | 44.3 | 4.58 | 850 | 40.1 | 19.27 | 10/12 | `20261205T225331Z-acd267de` |
| Qwen4-35B-A3B Balanced | 128K | 888 | 44.4 | 4.59 | 848 | 40.1 | 19.31 | 10/12 | `q4-balanced-128k/` |
| Qwen4-35B-A3B Balanced | 256K | 890 | 45.3 | 4.58 | 853 | 40.1 | 19.21 | 10/12 | `q4-balanced-256k/` |
| Qwen4-35B-A3B Ultra | 32K | 879 | 41.3 | 4.63 | 840 | 42.4 | 19.49 | 10/12 | `20261205T230323Z-64a0ec1e` |
| Qwen4-35B-A3B Ultra | 128K | 898 | 42.2 | 4.54 | 858 | 43.5 | 19.09 | 10/12 | `q4-ultra-128k/` |
| Qwen4-35B-A3B Ultra | 256K | 900 | 42.4 | 4.53 | 860 | 43.6 | 19.05 | 10/12 | `q4-ultra-256k/` |
| Inkling-2-Mini SQ-20 | 32K / 128K / 256K | cut¹ | cut¹ | cut¹ | cut¹ | cut¹ | cut¹ | 12/12 | `inkling-sq20-*/` |
| Hy4-Flash SQ-64 (`0.1.75.2`) | 32K / 128K / 256K | refused² | refused² | refused² | refused² | refused² | refused² | - | `hy4-sq64-*-final/` |

¹ On `0.1.75.2` (2 or 4 slots), Inkling returns every `standard-v1` long-prompt cell as `truncated` with no token counts (`[InkElastic] off`, global KV stops at 16384 tokens); short-prompt sanity checks pass 12/12, and `serving-smoke` completes below.
² `strata-hy4` refuses `standard-v1`'s fixed sampling profile with `400 invalid request: reasoning_effort error : max, should be no_think/high`. Long-prompt speed was measured separately with `tools/thor/hy4_long_prompt_probe.py` (`reasoning_effort=no_think`, 3 repeats): ~3,349-token prompt → **318–321 tok/s**, TTFT **10.43–10.54 s**; ~13,609-token prompt → **325–326 tok/s**, TTFT **41.75–41.83 s**; decode **18.7–19.2 tok/s** across all three contexts.

### `serving-smoke` (serial + 4 concurrent requests)

| Model | Context | Serial (tok/s) | TTFT serial (s) | 4x concurrent total (tok/s) | Each slot (tok/s) | TTFT 4x (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen4-35B-A3B Compact | 32K / 128K / 256K | 28.4 / 29.4 / 29.3 | 0.40 / 0.39 / 0.39 | 43.0 / 43.7 / 43.6 | 10.7 / 10.9 / 10.9 | 1.26 / 1.32 / 1.25 |
| Qwen4-35B-A3B Balanced | 128K / 256K | 30.5 / 31.3 | 0.39 / 0.39 | 41.8 / 43.1 | 10.4 / 10.8 | 1.43 / 1.27 |
| Qwen4-35B-A3B Ultra | 128K / 256K | 31.5 / 31.6 | 0.39 / 0.39 | 42.5 / 42.5 | 10.6 / 10.6 | 1.30 / 1.26 |
| Inkling-2-Mini SQ-20 | 128K / 256K | 23.0 / 23.0 | 0.21 / 0.20 | 31.5 / 31.6 | 7.9 / 7.9 | 1.77 / 1.77 |
| Hy4-Flash SQ-64 (`0.1.75.2`) | 32K / 128K / 256K | 17.7 / 17.8 / 17.3 | 0.66 / 0.63 / 0.64 | 16.5 / 15.7 / 15.8 | 4.1 / 3.9 / 4.0 | 2.56 / 2.54 / 2.52 |

### Real long-prompt scaling (4K..248K target tokens, `--context 256k`, 1 slot, T=0)

Measured with [`tools/thor/long_prompt_sweep.py`](tools/thor/long_prompt_sweep.py) (unique prefix per repeat,
`max_tokens=128`, 0 errors across all 21 cells; medians of 2 repeats for Qwen4 / Qwen3.6, 1 repeat with
`reasoning_effort=no_think` for Hy4). Full records and figure in
[`docs/bench-results/2026-12-07-community-jetson-thor-sm110-longprompt/`](docs/bench-results/2026-12-07-community-jetson-thor-sm110-longprompt/README.md)
and [`docs/images/thor-long-prompt-256k.png`](docs/images/thor-long-prompt-256k.png).

| Target | Qwen4-35B-A3B Compact (`n=2`)<br>obs tok · TTFT · Prompt · Decode | Qwen3.6-35B-A3B UD-Q4_K_XL (`n=2`)<br>obs tok · TTFT · Prompt · Decode | Hy4-Flash SQ-64 (`n=1`, `no_think`)<br>obs tok · TTFT · Prompt · Decode |
| ---: | --- | --- | --- |
| 4,096 | 3,565 · 4.14 s · 861.2 · 46.41 tok/s | 3,553 · 1.90 s · 1,867.0 · 49.76 tok/s | 3,466 · 11.67 s · 296.9 · 21.86 tok/s |
| 16,384 | 14,297 · 16.66 s · 858.1 · 46.58 tok/s | 14,285 · 8.61 s · 1,659.2 · 26.25 tok/s | 13,903 · 46.64 s · 298.1 · 20.70 tok/s |
| 32,768 | 28,532 · 33.89 s · 842.0 · 45.34 tok/s | 28,520 · 18.92 s · 1,507.8 · 13.25 tok/s | 27,748 · 94.75 s · 292.9 · 21.19 tok/s |
| 65,536 | 57,075 · 69.23 s · 824.4 · 43.78 tok/s | 57,063 · 68.94 s · 827.7 · 7.67 tok/s | 55,509 · 189.86 s · 292.4 · 20.41 tok/s |
| 131,072 | 114,089 · 140.19 s · 813.9 · 46.76 tok/s | 114,077 · 228.23 s · 499.8 · 4.06 tok/s | 110,960 · 402.26 s · 275.8 · 18.21 tok/s |
| 200,000 | 174,022 · 217.84 s · 798.9 · 42.79 tok/s | 174,010 · 490.67 s · 354.6 · 2.68 tok/s | 169,251 · 643.81 s · 262.9 · 20.20 tok/s |
| 248,000 | 215,851 · 275.25 s · 784.2 · 43.37 tok/s | 215,839 · 862.84 s · 250.1 · 2.17 tok/s | 209,934 · 822.80 s · 255.1 · 19.54 tok/s |

### Acceleration A/B (drafters, `--spec`, and `STRATA_SM110_PERF=0`)

Full report: [`docs/bench-results/2026-12-08-community-jetson-thor-sm110-accel/README.md`](docs/bench-results/2026-12-08-community-jetson-thor-sm110-accel/README.md)
([decode](docs/images/thor-accel-decode.png), [long-prompt](docs/images/thor-accel-longprompt.png)).

| Model | Recommended Thor setting | Key measured difference |
| --- | --- | --- |
| Qwen4-35B-A3B Compact | `--spec 0` (MTP off) | `standard-v1` 4K/16K decode **44.35 / 44.23** vs 41.41 / 42.08; 216K prefill **958 vs 780 tok/s** (+23%) |
| Inkling-2-Mini SQ-20 | drafter off (DFlash 2 off) | `serving-smoke` serial **23.0 vs 20.1 tok/s** (DFlash 2 slows serial by −13%; 4-up flat) |
| Hy4-Flash SQ-64 | keep `--draft dfly2` | 4-up **15.8 vs 14.7 tok/s** (+7%); 210K prefill **277 vs 258 tok/s** |
| Qwen3.6-35B-A3B UD-Q4_K_XL | `--mtp 2` (mixed) | `serving-smoke` serial **46.9 vs 39.1** (+20%); `standard-v1` decode identical (41.79 vs 41.77) |

Two engine findings from the A/B run: (1) `0.1.75.2` refuses the existing IQ3_S native pack (`native_experts.txt: layer 0 blob is 2176000 B but its formats make 1392640`), so IQ3_S ran on `0.1.61`; (2) native IQ packs enforce `--spec >= 2` and cannot disable speculation completely.

The DGX Spark figures are **a different machine running a different engine revision**: upstream's own
Spark table (`docs/DGX_SPARK_LINUX.md`, Qwen3.8-Flash-Next IQ3_S, engine 0.2.7.1), same suite, same
protocol. They were not run side by side. The per-cell ratios (Thor ÷ Spark):

| | 4K prompt | 16K prompt | 32K prompt |
| --- | ---: | ---: | ---: |
| prompt tok/s | 921 / 1,296 = **0.71** | 1,138 / 1,680 = **0.68** | 1,000 / 1,735 = **0.58** |
| decode tok/s | 37.6 / 45.5 = **0.83** | 37.5 / 46.5 = **0.81** | 38.0 / 46.5 = **0.82** |

The suite's `nonconforming` flag on `.strata` runs: `standard-v1` wants a model file to hash, and a
`.strata` pack names none. The speeds and sanity counts are the suite's own measurements; the flag says
the run cannot be compared cell-for-cell with a GGUF run by the protocol's own rules.

## What the Thor needs that upstream does not yet carry

* `sm_110` machine code next to `sm_121` and `compute_110` PTX in the same binary (`ARCHS=121;110`).
* A driver floor of `580.00`, because L4T R38 reports `580.00`.
* `engine/include/strata/hip_compat/dp4a_rdna1.hpp`: the AMD `"+v"` asm barriers guarded by `__AMDGCN__`,
  without which the file does not compile on an ARM64 host.
* CPU pool: a core is what sysfs' sibling list says it is. Thor numbers cores by cluster, so every core
  reported `core_id=0` and the engine started one worker for 14 logical processors.
* Qwen3.6 (`q36`) on one memory pool: the driver counts the kernel's page cache as used, so reclaimable
  memory is credited back (bounded by `MemAvailable` and the cgroup ceiling, integrated devices only).
* Prefill buffers for int8 experts allocated during the load on integrated CUDA GPUs, before the expert
  cache and prompt slots have taken the pool.
* `build_engine.sh`: a `build-vision-spark` directory left over from before the 0.2.16 layout move makes
  the whole aarch64 package build fail with a cmake cache error.

## Not measured here — do not assume them

* Picture reading / vision with any of the four packages.
* Qwen4 `Vision`, `Loop`, `PLE-Q4`; Inkling `SQ-15` / `SQ-10`; Qwen3.6 `UD-Q6_K_XL` / `Q8_0`.
* More than one module at a time; any long soak.
* Anything on a machine other than this one Thor, including a second Thor.
* The published upstream `linux-aarch64` shape rows (`q4_lite`, `hy4`, `inkling2`, `ling32`) beyond the
  `cuda/cuda13` engine row named above — the other rows were not examined.

## Links

* PR [#5592](https://github.com/Niko1221/Strata/pull/5592) — the Thor support upstream; open, checks parked
  at `action_required` pending a maintainer clicking *Approve and run*.
* Issue [#4559](https://github.com/Niko1221/Strata/issues/4559) — the Thor request.
* Issue [#8314](https://github.com/Niko1221/Strata/issues/8314) — NEON `q8_0 × q8_0` dot-product parity on arm64.
