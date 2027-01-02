# Which model runs on which hardware

This page is built by `tools/capability_table.py` from [docs/data/capabilities.json](data/capabilities.json) and the package names of release v0.2.49 ([docs/data/release.json](data/release.json)). Do not edit it by hand.

- **Packaged**: the engine packages in the release for that hardware. Read from the release's file names.
- **Supported**: what these docs commit to. *untested* means a package exists and nothing is claimed.
- **Measured**: where numbers for that combination are published. Empty means none are published; it does not mean the combination fails.

App and Terminal 0.2.49, Control and engines 0.1.101; these packages stay at 0.1.97: engines linux-aarch64-cuda-cuda13, linux-x86_64-cuda-cuda12, linux-x86_64-cuda-cuda13, linux-x86_64-sycl, windows-x86_64-cuda-cuda12, windows-x86_64-cuda-cuda13, windows-x86_64-sycl; these packages stay at 0.1.98: engines linux-x86_64-hip-halo, linux-x86_64-hip-rx6000, linux-x86_64-hip-rx7900, linux-x86_64-hip-rx9070, macos-arm64-metal, windows-x86_64-hip; these packages stay at 0.1.99: DeepSeek engines linux-aarch64-cuda-cuda13, linux-x86_64-cuda-cuda12, linux-x86_64-cuda-cuda13, linux-x86_64-hip-halo, linux-x86_64-hip-rx6000, linux-x86_64-hip-rx7900, linux-x86_64-hip-rx9070, linux-x86_64-sycl, macos-arm64-metal, windows-x86_64-cuda-cuda12, windows-x86_64-cuda-cuda13, windows-x86_64-hip, windows-x86_64-sycl. App, Control and engine versions differ on purpose.

## At a glance

| Model | NVIDIA on Windows | NVIDIA on Linux | NVIDIA DGX Spark | AMD on Windows | AMD on Linux | Intel Arc on Linux | Intel Arc on Windows | Apple silicon |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| [Qwen3.8-Flash-Next](#qwen38) | yes | yes | yes | yes | yes | yes | untested | yes |
| [Qwen3.6-35B-A3B](#qwen36) | yes | yes | untested | yes | yes | no | no | no |
| [Qwen4-35B-A3B](#qwen4) | yes | yes | yes | yes | yes | yes | yes | yes |

<a id="qwen38"></a>

## Qwen3.8-Flash-Next

Model guide: [MODELS.md](MODELS.md#qwen38-flash-next).

| Hardware | Packaged | Supported | Limits | Measured |
| --- | --- | --- | --- | --- |
| NVIDIA on Windows | `cuda-cuda12`, `cuda-cuda13` | supported | - | [README](../README.md) speed table; [DETAILS.md](DETAILS.md) |
| NVIDIA on Linux | `cuda-cuda12`, `cuda-cuda13` | supported | - | [DETAILS.md](DETAILS.md) |
| NVIDIA DGX Spark | `cuda-cuda13` | supported: GB10 | - | [DGX_SPARK_LINUX.md](DGX_SPARK_LINUX.md) |
| AMD on Windows | `hip` | supported: RX 6000, 7000 and 9000, Ryzen AI Max | - | [STRIX_HALO_WINDOWS.md](STRIX_HALO_WINDOWS.md); [AMD_HIP.md](AMD_HIP.md) |
| AMD on Linux | `hip-halo`, `hip-rx6000`, `hip-rx7900`, `hip-rx9070` | supported: RX 6000, 7000 and 9000, Radeon AI PRO R9700, Ryzen AI Max | RX 6000 is validated differently from the newer cards ([AMD_HIP.md](AMD_HIP.md)). | [AMD_HIP.md](AMD_HIP.md); [STRIX_HALO.md](STRIX_HALO.md) |
| Intel Arc on Linux | `sycl` | supported: Arc A-series and B-series | Linux only (Ubuntu 24.04 or newer); the model is prepared for the card first, with per-card limits ([INTEL_ARC.md](INTEL_ARC.md)). | [INTEL_ARC.md](INTEL_ARC.md) |
| Intel Arc on Windows | `sycl` | package present, untested | A Windows Intel package ships, but no run of this engine on Windows is documented; only `strata-inkling` is documented there ([INTEL_ARC.md](INTEL_ARC.md#windows)). | - |
| Apple silicon | `metal` | supported: M1 or newer, macOS 15 or newer | On macOS 15 the Qwen engine reads prompts more slowly (about 10x on our measurement) because a macOS 26 feature is off ([MAC.md](MAC.md#limits-this-version)). | [MAC.md](MAC.md#measured-m5-max-128-gb) (M5 Max, 128 GB) |

<a id="qwen36"></a>

## Qwen3.6-35B-A3B

Model guide: [QWEN36.md](QWEN36.md).

| Hardware | Packaged | Supported | Limits | Measured |
| --- | --- | --- | --- | --- |
| NVIDIA on Windows | `cuda-cuda12`, `cuda-cuda13` | supported | - | [QWEN36.md](QWEN36.md) |
| NVIDIA on Linux | `cuda-cuda12`, `cuda-cuda13` | supported | - | [QWEN36.md](QWEN36.md) |
| NVIDIA DGX Spark | `cuda-cuda13` | package present, untested | The engine package is the same one; no page states a Qwen3.6 run on the Spark. | - |
| AMD on Windows | `hip` | supported | - | [QWEN36.md](QWEN36.md) |
| AMD on Linux | `hip-halo`, `hip-rx6000`, `hip-rx7900`, `hip-rx9070` | supported | - | [QWEN36.md](QWEN36.md) |
| Intel Arc on Linux | none | does not run | The Intel Arc engine does not run this family ([QWEN36.md](QWEN36.md)). | - |
| Intel Arc on Windows | none | does not run | The Intel Arc engine does not run this family ([QWEN36.md](QWEN36.md)). | - |
| Apple silicon | none | does not run | The Mac engine does not run this family ([QWEN36.md](QWEN36.md)). | - |

<a id="qwen4"></a>

## Qwen4-35B-A3B

Model guide: [QWEN4_35B.md](QWEN4_35B.md).

| Hardware | Packaged | Supported | Limits | Measured |
| --- | --- | --- | --- | --- |
| NVIDIA on Windows | `cuda-cuda12`, `cuda-cuda13` | supported: RTX 20, 30, 40 and 50 series | MTP draft layer on by default (adaptive backoff on tight cards); dynamic elastic vision across all VRAM sizes. | [QWEN4_35B.md](QWEN4_35B.md) |
| NVIDIA on Linux | `cuda-cuda12`, `cuda-cuda13` | supported: RTX 20, 30, 40 and 50 series, Hopper/Blackwell | MTP draft layer on by default; multi-GPU `--layer-split` supported. | [QWEN4_35B.md](QWEN4_35B.md) |
| NVIDIA DGX Spark | `cuda-cuda13` | supported: GB10 | Unified memory; MTP draft layer and auto prefill supported. | [QWEN4_35B.md](QWEN4_35B.md) |
| AMD on Windows | `hip` | supported: RX 6000, 7000 and 9000, Radeon AI PRO R9700, Ryzen AI Max | MTP draft layer on by default; dynamic elastic vision on discrete and UMA GPUs. | [QWEN4_35B.md](QWEN4_35B.md); [AMD_HIP.md](AMD_HIP.md) |
| AMD on Linux | `hip-halo`, `hip-rx6000`, `hip-rx7900`, `hip-rx9070` | supported: RX 6000, 7000 and 9000, Radeon AI PRO R9700, Ryzen AI Max | ROCm 7.14.1; MTP draft layer on by default; dynamic elastic vision. | [QWEN4_35B.md](QWEN4_35B.md); [AMD_HIP.md](AMD_HIP.md) |
| Intel Arc on Linux | `sycl` | supported: Arc A-series and B-series (B580, B60, Pro B70) | Battlemage auto-enables DFlash2; Alchemist uses MTP/plain ([INTEL_ARC.md](INTEL_ARC.md)). | [INTEL_ARC.md](INTEL_ARC.md) |
| Intel Arc on Windows | `sycl` | supported: Arc B-series (Pro B70, B65, B580, B570, B60) | Windows SYCL package targets Battlemage (`bmg-g31`, `bmg-g21`); A-series uses Linux or SPIR-V builds ([INTEL_ARC.md](INTEL_ARC.md)). | [INTEL_ARC.md](INTEL_ARC.md) |
| Apple silicon | `metal` | supported: Apple Silicon (M1 or newer, macOS 15 or newer) | Metal engine supports `.strata` tiers and GGUF builds with MTP drafting and vision ([MAC.md](MAC.md)). | [QWEN4_35B.md](QWEN4_35B.md); [MAC.md](MAC.md) |
