# Hakua / Strata 0.12.5

![Hakua / Strata v0.11.21 Qwen4-35B-A3B 2-GPU Pseudo-P2P/SI Benchmark](docs/images/qwen4-v01121-2gpu-benchmark.jpg)

![Hakua / Strata v0.11.22 HC 4-Stream Residual & Light-Cone Guard](docs/images/qwen4-hc-pidgin-guard.jpg)

> 本翻译为摘要。完整变更与基准数据请参阅[英文 README](README.md) 或 [日本語 README](README.ja.md)。

面向 Windows 的 Strata 分支，支持本地聊天、文件分析与代理任务，桌面应用与 Terminal 共享同一模型库。

## 0.12.5 核心更新

- **全引擎打包发布（`Strata-All-Engines-v0.12.5-windows-x64-cuda135.zip`）**：完整包含零 ggml CUDA 13.5 `strata-dsv41.exe`、`strata.exe`（Qwen4 / Q4-Lite）、Dense 引擎（`strata_dense` / `strata-q38.exe`）、`strata-hy4.exe`、`strata-inkling.exe`、`strata-inkling2.exe`、`strata-q36.exe`，以及最新 Host/UI 与 SafeConstellations。
- **`strata-dsv41.exe` 物理层深度优化（`27bdea234`）**：启用 L2 持久缓存（RTX 5060 Ti 32 MiB L2 最高预留 16 MiB）与最高优先级 CUDA 流、Roofline 带宽加权双卡层切分（RTX 5060 Ti 448 GB/s 19 层 + RTX 3080 760 GB/s 21 层）、Engram Direct I/O（`DS4_EG_DIRECT=1` + 1 GiB 缓存），以及**仅首次加载执行的背包算法专家配置缓存（`hakua_knapsack_profile.bin`）**。
- **快捷键解锁的本地多模态相机与麦克风面板（`Ctrl+Shift+M`）**：默认界面零占用，显式 Start/Stop 与系统硬件指示灯联动，支持 `Capture -> Chat`（Vision `mmproj` 截图直附）、实时麦克风电平表、`Voice -> Draft` 语音输入与本地录音。
- **全套零 ggml + Pseudo-P2P/SI (SLI) + Hakua 稳定护栏**：保留 mHC 4 通道残差护栏、光锥 v2.3、Qwen4 2-GPU 131K（~3,200 tok/s Prefill / ~150 tok/s Decode）及全部自定义功能。

## 安装与更新

结束进行中的请求，从托盘退出 Strata，并核对 SHA-256 校验值。

[Release files](https://github.com/zapabob/Strata/releases/tag/v0.12.5) - [English](README.md) - [日本語](README.ja.md) - [安装指南](docs/HAKUA_INSTALL.md)
