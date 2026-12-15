# Hakua / Strata 0.12.6

![Hakua / Strata v0.12.6 Showcase — Cat-Eared Hakua (はくあ)](docs/assets/strata_hakua_v0_12_6_banner.jpg)

> 本翻译为摘要。完整变更、实机基准与验证记录请参阅[英文 README](README.md) 或 [日本語 README](README.ja.md)。

面向 Windows 的 Strata 分支，支持本地聊天、文件分析与代理任务，桌面应用与 Terminal 共享同一模型库。

## 0.12.6 核心更新

- **全引擎可移植 CUDA 13.5.37 + C++20 + AVX-512 + 内存安全加固重建**：覆盖 8 代 GPU 架构（`sm_75..sm_120` + `compute_120` PTX）、MSVC 安全加固（`/GS /guard:cf /CETCOMPAT`）与运行时 `AVX-512 ⇔ AVX2 ⇔ Scalar` 自动调度。
- **原生 `Q8_0` Engram (`fmt=4`) 与实机双卡 `DeepSeek-V4.1-Flash-1214` (332.28 GiB) 推理验证 PASS**：RTX 5060 Ti 16GB + RTX 3080 10GB 实测零 NaN、零 OOM，SATA 读取 `194.56 GiB` `Q8_0` Engram 等待仅 `20.38 ms/tok`。
- **独立硬件转换内核 SDK（[`zapabob/hakua-hw-bridge`](https://github.com/zapabob/hakua-hw-bridge)）**：集成 `AVX-512 ⇔ AVX2` 与 `PCIe 3.0 ⇔ 伪 PCIe 4.0`（BF16 `3.02 GB/s` 1.87× / Q8_0 `5.39 GB/s` 3.34×）及多卡 Ring 通信。
- **Qwen4 论文实现、Lean 4.37.0 形式化证明（15/15 定理）与 1M NIAH / Pagoda / Pelican 基准套件**：保留 `dsv41` 原生 mHC + 光锥 v2.3 并提供官方目录结构 All-in-One 完整包与 `SHA256SUMS`。

## 安装与更新

结束进行中的请求，从托盘退出 Strata，并核对 `SHA256SUMS` 校验值。

[Release files](https://github.com/zapabob/Strata/releases/tag/v0.12.6) - [English](README.md) - [日本語](README.ja.md) - [安装指南](docs/HAKUA_INSTALL.md)
