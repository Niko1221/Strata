# NVIDIA Jetson AGX Thor (Linux ARM64, `sm_110`)

The Jetson AGX Thor is the second ARM64 Linux machine on the ARM64 feed. It is **not** the DGX Spark:
the Spark's GB10 is `sm_121`, the Thor is `sm_110` (compute capability 11.0) - a different machine
code, so an `sm_121`-only binary cannot run on it. One `linux-aarch64` CUDA engine package carries
machine code for both: `sm_121` + `sm_110` cubins plus `compute_110` PTX.

**Before the install below, know what it does and does not buy you.** This is the packaging half of Thor
support: the binary that lands on the machine carries `sm_110` machine code and stops the installer from
refusing the driver a Thor reports. A Thor still does not serve out of the box with this alone, because two
more pieces live in other pull requests: the provider table has to answer `tuning_for(110)` instead of
returning `unsupported` (otherwise the engine stops at `CUDA provider configuration unavailable` - #10933,
by @cliz5219), and Terminal has to recognise `sm_110` as supported hardware rather than fall back to CPU
(#10947, by @irjie). Those two are this machine's remaining path to "download and run"; everything below
assumes the engine's own CUDA path, which is what this change unblocks.

## Install

```sh
curl -fsSL https://github.com/Niko1221/Strata/releases/latest/download/install.sh -o install.sh && sh install.sh
export PATH="$HOME/.local/bin:$PATH"
strata update
strata launch --model iq3_s --context 32k
```

The package's driver floor is **580.00** - what L4T R38 reports for the same r580 branch DGX OS
names 580.65. `nvidia-smi` on the Thor gives no separate VRAM figure: the CPU's RAM is the GPU's
memory (122 GiB on the developer kit), like the Spark's one pool. A low `cudaMemGetInfo` free number
on a warm machine is the page cache holding the model files, not an outage.

## Build from source on the Thor

`engine/spark/build_engine.sh` asks the machine which card it has (`nvidia-smi` compute capability:
Spark 121, Thor 110), so a plain `engine/spark/build_engine.sh` on the Thor builds the `sm_110`
engine. The release package is built by
`tools/packaging/build_cuda_linux_aarch64.sh`, which defaults to `ARCHS="121;110"`:

```sh
ARCHS="121;110" tools/packaging/build_cuda_linux_aarch64.sh   # one package for both ARM64 cards
```

## Measured on one Thor developer kit (L4T R38, driver 580.00, CUDA 13.0.48, 122 GiB unified)

Standard protocol suite (`strata bench run`, profile `standard-v1`), context 32768, four slots,
engine built on the machine with `ARCHS="121;110"`:

| pack | decode short/4K/16K (tok/s) | prompt 4K/16K (tok/s) | sanity |
| --- | ---: | ---: | :-: |
| Qwen3.8-Flash-Next IQ3_S | 38.3 / 34.0 / 35.6 | 769 / 1000 | 12/12 |
| Qwen3.6-35B-A3B UD-Q4_K_XL | 50.7 / 37.4 / 20.2 | 1,375 / 1,221 | 12/12 |

Four Qwen3.8-Flash-Next IQ3_S sessions at once: 51-54 tok/s in total. Locking the clocks
(`sudo nvpmodel -m 0 && sudo jetson_clocks`) measures +10-15% across the board (same scripts, same
engine, runs a day apart - a clock state cannot share a session with its own control).

Two machine facts the Terminal and the engine account for: the pool's physical-core key must come
from sysfs' sibling lists (every Thor core reports `core_id` 0, one per `cluster_id`; without this
a 14-core machine starts one CPU worker), and `cudaMemGetInfo` subtracts the whole page cache.
