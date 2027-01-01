# NVIDIA Jetson AGX Thor (Linux ARM64, `sm_110`)

The Jetson AGX Thor is the second ARM64 Linux machine on the ARM64 feed. It is **not** the DGX Spark:
the Spark's GB10 is `sm_121`, the Thor is `sm_110` (compute capability 11.0) - a different machine
code, so an `sm_121`-only binary cannot run on it. One `linux-aarch64` CUDA engine package carries
machine code for both: `sm_121` + `sm_110` cubins plus `compute_121` PTX.

**Before installing**, check that the release includes the Thor CUDA provider (#10933), Terminal
recognition (#10947) and an ARM64 engine package with a compatible driver floor. Packaging alone
cannot add those features to an older release. An older Spark-only build cannot run on Thor.

## Install

```sh
curl -fsSL https://github.com/Niko1221/Strata/releases/latest/download/install.sh -o install.sh && sh install.sh
export PATH="$HOME/.local/bin:$PATH"
strata update
strata launch --model iq3_s --context 32k
```

The package's driver floor is **580.00** - what L4T R38 reports for the same r580 branch DGX OS
names 580.65. `nvidia-smi` on the Thor gives no separate VRAM figure: the CPU's RAM is the GPU's
memory (122 GiB on the developer kit), like the Spark's one pool.

## Build from source on the Thor

The default build targets both GPUs. For a local Thor-only build use
`ARCHS=110 engine/spark/build_engine.sh`. For the shared package, keep the release targets
in this order: the last entry also supplies the PTX.

```sh
ARCHS="110;121" tools/packaging/build_cuda_linux_aarch64.sh
```

On Thor, each cluster can report the same `core_id`. The CPU worker pool uses the Linux
sibling lists to distinguish physical cores instead of counting every cluster as one core.
