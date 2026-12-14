# Hakua / Strata 0.12.4

![Hakua / Strata v0.11.21 Qwen4-35B-A3B 2-GPU Pseudo-P2P/SI Benchmark](docs/images/qwen4-v01121-2gpu-benchmark.jpg)

![Hakua / Strata v0.11.22 HC 4-Stream Residual & Light-Cone Guard](docs/images/qwen4-hc-pidgin-guard.jpg)

> 本翻译为摘要。完整变更与基准数据请参阅[英文 README](README.md) 或 [日本語 README](README.ja.md)。

面向 Windows 的 Strata 分支，支持本地聊天、文件分析与代理任务，桌面应用与 Terminal 共享同一模型库。

## 0.12.4 核心更新

- **零 ggml 原创 CPU 引擎 + CUDA 13.5 (`V13.5.37`) `strata-dsv41.exe`**：彻底移除 `ggml-base` / `ggml-cpu` 依赖，直连 Strata 原创 `strata_quant`（AVX2/FMA/F16C）与 `strata_kernels_cpu` 引擎，面向 DeepSeek-V4.1-Flash (`GSQ-RCO IQ2_XXS`) 编译 `sm_86;120a`（RTX 3080 + RTX 5060 Ti Blackwell FP4/FP8）。
- **Windows 原生伪 P2P / 伪 SI (SLI) 多卡统一架构 (`ds4_main.cpp`)**：集成 `win_pseudo_p2p_si.hpp` 与 `--p2p-si-info`，未指定 `--gpus` 时自动将异构双卡统一为逻辑 SLI 架构（实测：RTX 5060 Ti 16GB 24 层 + RTX 3080 10GB 16 层 = 40 层，可用 VRAM 21.29 GiB）。
- **Hakua 独有优化与硬件自适应调优 (`ds4_pcie.cuh`, `ds4_main.cpp`)**：`sm_86`/`sm_120a` 旁路 L1 的 PCIe 流式传输（`__ldcg`/`__stcs`）+ 自适应退避轮询（`64ns → 500ns`），默认启用 mHC 4 通道残差护栏 + 光锥 v2.3、WDDM 1536 MiB 预留、物理核心线程绑定、`lfulru` 缓存与 `--mmap-experts on`。
- **Qwen4 2-GPU 131K 实测性能**：Prefill 约 **3,200 tok/s** · Decode 约 **150 tok/s**（RTX 5060 Ti 16GB + RTX 3080 10GB，零 NaN），并完整保留 SafeConstellations、Hakua-memory 0.5.1、speech.cpp 0.18.1 与 RustXNG 0.40.1。

## 安装与更新

结束进行中的请求，从托盘退出 Strata，并核对 SHA-256 校验值。

[Release files](https://github.com/zapabob/Strata/releases/tag/v0.12.4) - [English](README.md) - [日本語](README.ja.md) - [安装指南](docs/HAKUA_INSTALL.md)
