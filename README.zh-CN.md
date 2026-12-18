# Hakua / Strata 0.13.0

> **Hakua 0.13.0 已作为未签名的 Windows x64 手动发布版发布。0.13.0 All-Engines 一体化 ZIP 正在准备中。**

[English](README.md) · [日本語](README.ja.md) · [Deutsch](README.de.md) · [Español](README.es.md) · [Français](README.fr.md) · [Polski](README.pl.md) · [Português (Brasil)](README.pt-BR.md) · [简体中文](README.zh-CN.md)

![Hakua / はくあ · 0.12.6](docs/assets/strata_hakua_v0_12_6_banner.jpg)

你好，我是猫耳向导 Hakua（はくあ）。这个 Strata 分支主要面向 Windows。无论是本地聊天还是接入编程助手，第一步都是选一个适合你电脑的模型。

## Windows x64 · 仅限手动安装（未签名）

**Hakua 0.13.0 已发布。** [v0.13.0 发布版](https://github.com/zapabob/Strata/releases/tag/v0.13.0) 提供了 Windows x64 安装程序和 `SHA256SUMS`；0.12.7 系列的 All-Engines 包位于 [v0.12.7a](https://github.com/zapabob/Strata/releases/tag/v0.12.7a) 和 [v0.12.7b](https://github.com/zapabob/Strata/releases/tag/v0.12.7b)，0.13.0 的 All-in-One 包位于 [v0.13.0a](https://github.com/zapabob/Strata/releases/tag/v0.13.0a)。

**All-Engines 一体化包已发布。** v0.12.7a 和 v0.12.7b 包含八个引擎可执行文件（`strata`、`strata-q36`、`strata-hy4`、`strata-ling32`、`strata-inkling`、`strata-dsv41`、`strata_q38`、`strata-ergo`）以及 CUDA 13.5 运行时；v0.13.0a 是 0.13.0 All-in-One，包含 0.1.84 引擎组件、桌面安装程序和便携 ZIP。

本发布系列包含以下内容：

- Control 0.8.2，搭载 hakua-memory 0.5.1，这是 PyPI 上的最新版本（Memory45 作用域和 harness 读取的 Ebbinghaus schema 与 0.4.0 相比没有变化）。
- 适用于 Windows 的 Irodori TTS v0.2.0，使用 clang 22.1.8 从 `208be31a` 处的源码构建（worker 应答 JSONL 协议 4）。
- `strata::plan` 中的原生 certified-KV 规划器：只有当 `2 * joint bound` 低于在重新计算的表上观测到的裕度时，才接受整数计划（即 Lean `KVReload` 证明的假设）。生产环境的 Qwen4 路径仍会获取每一个选中的页。
- 来自 `research/moe-routing` 的可选 16 专家路由：模型配置中的 `moe_topk_select` 和 `moe_topk_denom` 可选择更多专家，并可按前 N 个专家做除法。默认仍是选择 8 个、除以 8。
- 一个不依赖 ggml 构建的 CUDA 13.5 Windows 引擎。llama.cpp 仅在测试中作为外部 oracle 使用，绝不会被链接或复制进引擎。
- CUDA 覆盖范围从 `sm_70` 到 `sm_121`。验证程度因代际而异：`sm_70`、`sm_86`、`sm_120` 和 `sm_121` 拥有各自实测的默认切换表，而其他代际运行共享路径，实测数据少得多。此处的 Windows 引擎针对 `sm_86` 和 `sm_120` 构建。
- PQ2 内核扫描（`engine/tests/pq2_sweep.py`，9 种布局，每种重复 8 次，使用精确 Wilcoxon 符号秩检验并进行 Holm 校正）。在 RTX 5060 Ti 上，最佳布局 `2x8x1` 耗时 98.9 微秒，而默认的 `4x4x1` 为 214.7 微秒。在 RTX 3080 上，调优后的布局耗时 91.0 微秒，对比 114.0 微秒（p = 0.0078）。四种无效布局已被排除。
- Volta（V100）：CUDA 12 是官方引擎。CUDA 13.5 只能通过社区提供的 `volta-forever` 变通方案运行，该方案不受支持（仅有一份用户报告，未获独立复现）。

0.13.0 是手动发布版：更新来自其发布页面，而不是自动更新源。[Hakua 安装指南](docs/HAKUA_INSTALL.md) 描述的仍是较早版本。

安装之前：

1. 只使用 Hakua 0.13.0 的 Windows x64 安装程序或便携 ZIP。在 PowerShell 中，请替换 `Get-FileHash -Algorithm SHA256 -LiteralPath '.\installer.exe'` 里的示例文件名。将完整的 SHA-256 与 Hakua 为该文件公布的值进行比对。如果值缺失或不一致，请停止。
2. 哈希一致并不能确认发布者身份。安装程序没有 Authenticode 签名。如果 Microsoft Defender SmartScreen 发出警告，请停止并核实来源。不要绕过该警告。
3. 先完成正在进行的请求，从系统托盘退出 Strata，并停止随附的服务器。在手动更新之前，请将设置和聊天记录备份到安装文件夹之外。

模型权重需另行下载。上游的 Windows、Linux 和 macOS 安装包属于 Strata 0.2.32，并非 Hakua。

## 桌面应用还是终端？

[Hakua · Windows x64](docs/HAKUA_INSTALL.md) · [上游项目 · Strata 0.2.32](docs/INSTALL.md)

如果已安装 Strata Terminal，请先预览计划，再下载任何内容。检查 GPU、磁盘可用空间和上下文长度。最后一条命令只列出客户端连接方式，不会启动服务器。

```sh
strata launch --plan --family qwen --model q2_0
strata connect
```

## 模型与记忆

- [上游项目](docs/MODELS.md): Qwen3.8-Flash-Next · Qwen3.6-35B-A3B
- [GGUF](docs/AI_REFERENCE.md): ISTA-DASLab → Unsloth → Gyro

请选择兼容的模型包。使用本地 GGUF 文件时，还需检查推理引擎是否匹配。每轮对话可分别授权 Hakua 读取笔记和保存摘要。仅做私密测试时，请关闭这两项。

[BasinKV](docs/BASINKV.md) · [Multi-GPU](docs/MULTI_GPU.md)

## 历史记录

插图来自 0.12.6。该版介绍了 CUDA 13.5 和 DeepSeek Q8_0 Engram 流式读取。下方双 GPU 图表仅覆盖 Qwen4。两者都不能证明本发布系列的速度或硬件支持情况。

[Qwen4 · 2 GPU · **0.11.21**](docs/images/qwen4-v01121-2gpu-benchmark.jpg) · [Hakua](docs/HAKUA_RELEASE.md)

## 帮助与源码

本地使用兼容 OpenAI 或 Anthropic 的客户端时，请将服务器限制在 127.0.0.1。模型另有各自的许可条款。

[Terminal](docs/TERMINAL_LAUNCH.md) · [FAQ](docs/TROUBLESHOOTING.md) · [Strata](docs/SOURCE_INSTALL.md) · [MIT](LICENSE)
