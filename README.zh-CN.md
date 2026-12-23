# Hakua / Strata

> Windows 测试候选版本 `Strata-0.13.6a-windows-x64-setup.exe` 尚未发布。

> **发布：** [v0.13.6b](https://github.com/zapabob/Strata/releases/tag/v0.13.6b)（Control）· [v0.13.6a](https://github.com/zapabob/Strata/releases/tag/v0.13.6a) · 详情见 [English](README.md) / [日本語](README.ja.md)

> **Hakua 0.13.0 已作为未签名的 Windows x64 手动发布版发布，0.13.0a All-Engines 一体化包也已发布。**

[English](README.md) · [日本語](README.ja.md) · [Deutsch](README.de.md) · [Español](README.es.md) · [Français](README.fr.md) · [Polski](README.pl.md) · [Português (Brasil)](README.pt-BR.md) · [简体中文](README.zh-CN.md)

![Strata Hakua / はくあ v0.13.6 · Muse-Glimmer 30B MoE-4 · CUDA 13.5 · Multi-GPU](docs/assets/strata_hakua_v0_13_2_banner.png)

你好，我是猫耳向导 Hakua（はくあ）。这个 Strata 分支主要面向 Windows。无论是本地聊天还是接入编程助手，第一步都是选一个适合你电脑的模型。


### v0.13.5 主要更新（Universal Runner 预言机奇偶校验达成 + 统一引擎重建）
- **纯原生 Universal GGUF 运行器（C11 multi-ISA + C++20 + CUDA 13.5）**：支持 Dense/MoE Transformer、QSA、Mamba-2 与 **GDN（Gated DeltaNet）混合层**，覆盖全部 27 种 GGUF 量化格式（GSQ-RCO 混合 I/K-quant、MXFP4、NVFP4、TQ1_0/TQ2_0），**零 llama.cpp 依赖**。运行时 ISA 分发覆盖 AVX-512 / AVX2+FMA+F16C / 标量，并配备 `--dump-logits` / `--dump-hidden` 预言机工具。
- **达成 llama.cpp v1.2.0 logits 预言机奇偶校验**：Qwen3.5-2B 混合架构（18 层 GDN + 6 层门控注意力，Q8_0）达到 **corr 0.9998 且 argmax 完全一致**（“The capital of France is” → “ Paris”），Pythia-70m gptneox/Q2_K 达到 **corr 1.00000**，同一二进制的 AVX2↔标量 ISA 奇偶校验 top-100 Jaccard 为 1.000。
- **post_attention_norm 层流修正**：注意力后归一化现在作用于残差和（即 FFN 输入），符合 llama.cpp / Strata-q36 语义——此前它包裹了 mixer 的增量，破坏了所有带 post-norm 的架构（qwen35 系）。
- **从源码重建 11 家族统一引擎**：`strata --families` 报告 `qwen4exp qwen35moe qwen35 nemochonk muse-glimmer deepseek41 ncx ling32 hy4 inkling2 ergo` — DeepSeek-V4.1（dsv41）随 Universal 运行器与 Muse-Glimmer 引擎回归 CUDA 13.5（`86;120a`）统一构建。
- **Muse-Glimmer Top-2 实测物理**：Roofline 规划器自动再平衡双 GPU 层分割（19/33 → 26/26，对应 760+448 GB/s），以质量受控的 Top-2 路由达到 **45.5 tok/s 解码**——超越 dense 4/4 约 37 tok/s 的带宽天花板。


## Windows x64 · 仅限手动安装（未签名）

**Hakua 0.13.0 已发布。** [v0.13.0 发布版](https://github.com/zapabob/Strata/releases/tag/v0.13.0) 提供了 Windows x64 安装程序和 `SHA256SUMS`；0.12.7 系列的 All-Engines 包位于 [v0.12.7a](https://github.com/zapabob/Strata/releases/tag/v0.12.7a) 和 [v0.12.7b](https://github.com/zapabob/Strata/releases/tag/v0.12.7b)，0.13.0 的 All-in-One 包位于 [v0.13.0a](https://github.com/zapabob/Strata/releases/tag/v0.13.0a)。

**All-Engines 一体化包已发布。** v0.12.7a 和 v0.12.7b 包含引擎可执行文件以及 CUDA 13.5 运行时；v0.13.0a 是 0.13.0 All-in-One，包含 0.1.84 引擎组件、桌面安装程序和便携 ZIP。

本次发布新增：

- **一个引擎承载所有模型家族。** `strata.exe --families` 输出 `qwen4exp qwen35moe nemochonk muse-glimmer`。NemoChonk 和 Muse-Glimmer 在同一个引擎内部分派；独立的 `strata-nemochonk` 可执行文件已移除。
- **Muse-Glimmer 1.5 30B。** 新家族：52 个块、隐藏维度 6656、头维度 128 下 32 个查询头和 2 个 KV 头、RoPE 500000、每三个滑动窗口层（窗口 2048）配一个全注意力层，以及带软上限的 logits。在小型测试模型上，CUDA 前向（C++20、CUDA 13.5）与 CPU 参考一致：最差相对 logit 差异在 RTX 5060 Ti（sm_120）上为 2.74e-09，在 RTX 3080（sm_86）上为 2.79e-09。量化矩阵保持 GGUF 块格式并通过 `iq_mmvq` 计算：在 Q8_0/Q5_K 测试样本上最差相对差异为 0.00303，两张卡相同。一个真实的 Q4_K 模型（15.69 GB）在两张卡上都运行过。
- **大模型装进小显卡。** Muse-Glimmer 和 NemoChonk 把权重分布到 VRAM、锁定 RAM、RAM 和 NVMe 溢出文件。`--print-placement` 会显示决策表：每个层级的矩阵数、字节数、每 GiB 成本和估算的每 token 毫秒数。NemoChonk 规划器还会为 CPU 通道计价。价格来自实测的分层成本：PCIe 25 GB/s、NVMe 顺序读取 6 GB/s，以及 CPU 专家通道在拷贝同时进行时实测每 token 等待 19.1 秒。
- **首次加载规划器。** 共享的背包规划器只决定一次放置方案，并保存在模型旁的 `knapsack_profile.bin` 中。之后的加载直接读取它；`STRATA_KNAPSACK_REFRESH=1` 会重新计算。
- **MXFP4 权重。** CUDA 量化内核可以读取 ggml 类型 39（MXFP4），并为 RTX 30 显卡提供软件路径。一致性检查在 RTX 5060 Ti 和 RTX 3080 上都发现 0 个错误值，反量化对全部 256 个 E8M0 指数字节都逐位精确。
- **模型文件工具。** 流式 GGUF 分割器可把 DSV41 文件分成 trunk、Engram 和 MTP 部分（可断点续传），把 NemoChonk 文件分成 dense、experts、shared、MTP 和 DFlash2 部分；`--delete-consumed` 会在一个分片的所有字节写完后删除它。精确的 dense-to-MoE 专家化工具把稠密 GGUF 的前馈块转换成用于放置的专家堆栈。
- **寻找模型。** `strata models remote` 和 Models 界面中的“Browse HF Hub”对话框会列出引擎可运行的 Hugging Face GGUF 仓库。不会下载任何内容；列表会被缓存。

本系列还包括：

- Control 0.8.2，搭载 hakua-memory 0.5.1，这是 PyPI 上的最新版本（Memory45 作用域和 harness 读取的 Ebbinghaus schema 与 0.4.0 相比没有变化）。
- 适用于 Windows 的 Irodori TTS v0.2.0，使用 clang 22.1.8 从 `208be31a` 处的源码构建（worker 应答 JSONL 协议 4）。
- `strata::plan` 中的 certified-KV 规划器：只有当 `2 * joint bound` 低于在重新计算的表上观测到的裕度时，才接受计划（即 Lean `KVReload` 证明的假设）。生产环境的 Qwen4 路径仍会获取每一个选中的页。
- 来自 `research/moe-routing` 的可选 16 专家路由：模型配置中的 `moe_topk_select` 和 `moe_topk_denom` 可选择更多专家，并可按前 N 个专家做除法。默认仍是选择 8 个、除以 8。
- 一个不依赖 ggml 构建的 CUDA 13.5 Windows 引擎。llama.cpp 仅在测试中作为外部 oracle 使用，绝不会被链接或复制进引擎。它覆盖 `sm_70` 到 `sm_121`：`sm_70`、`sm_86`、`sm_120` 和 `sm_121` 拥有各自实测的默认切换表，此处的 Windows 引擎针对 `sm_86` 和 `sm_120` 构建。PQ2 内核扫描（9 种布局，每种重复 8 次，使用精确 Wilcoxon 符号秩检验并进行 Holm 校正）中，最佳布局 `2x8x1` 在 RTX 5060 Ti 上耗时 98.9 us，默认 `4x4x1` 为 214.7 us；在 RTX 3080 上为 91.0 us 对 114.0 us（p = 0.0078）。四种无效布局已被排除。
- Volta（V100）：CUDA 12 是官方引擎。CUDA 13.5 只能通过社区提供的 `volta-forever` 变通方案运行，该方案不受支持（仅有一份用户报告，未获独立复现）。

0.13.0 是手动发布版：更新来自其发布页面，而不是自动更新源。[Hakua 安装指南](docs/HAKUA_INSTALL.md) 描述的仍是较早版本。

安装之前：

1. 只使用 Hakua 0.13.0 的 Windows x64 安装程序或便携 ZIP。在 PowerShell 中，请替换 `Get-FileHash -Algorithm SHA256 -LiteralPath '.\installer.exe'` 里的示例文件名。将完整的 SHA-256 与 Hakua 为该文件公布的值进行比对。如果值缺失或不一致，请停止。
2. 哈希一致并不能确认发布者身份。安装程序没有 Authenticode 签名。如果 Microsoft Defender SmartScreen 发出警告，请停止并核实来源。不要绕过该警告。
3. 先完成正在进行的请求，从系统托盘退出 Strata，并停止随附的服务器。在手动更新之前，请将设置和聊天记录备份到安装文件夹之外。

模型权重需另行下载。上游的 Windows、Linux 和 macOS 安装包属于 Strata 0.2.34，并非 Hakua。

## 桌面应用还是终端？

[Hakua · Windows x64](docs/HAKUA_INSTALL.md) · [上游项目 · Strata 0.2.34](docs/INSTALL.md)

如果已安装 Strata Terminal，请先预览计划，再下载任何内容。检查 GPU、磁盘可用空间和上下文长度。最后一条命令只列出客户端连接方式，不会启动服务器。

```sh
strata launch --plan --family qwen --model q2_0
strata connect
```

## 模型与记忆

- [上游项目](docs/MODELS.md)：Qwen3.8-Flash-Next · Qwen3.6-35B-A3B
- [GGUF](docs/AI_REFERENCE.md)：ISTA-DASLab → Unsloth → Gyro

选择一个兼容的包。对于本地 GGUF 文件，除了文件格式，还要检查引擎是否兼容。Hakua 在每一轮中把“读取笔记”的许可与“保存摘要”的许可分开。只想私下试用时，两项都保持关闭。

[BasinKV](docs/BASINKV.md) · [Multi-GPU](docs/MULTI_GPU.md)

## 以往成果

插图来自 0.12.6。该版本描述的是 CUDA 13.5 和 DeepSeek 的 Q8_0 Engram 流式加载。下面的双 GPU 图表只针对 Qwen4。两者都不能说明本发布系列的速度或硬件支持。

[Qwen4 · 2 GPU · **0.11.21**](docs/images/qwen4-v01121-2gpu-benchmark.jpg) · [Hakua](docs/HAKUA_RELEASE.md)

## 帮助与源码

在本机使用 OpenAI 或 Anthropic 兼容客户端时，请让服务器保持在 127.0.0.1。模型许可证另行适用。

[Terminal](docs/TERMINAL_LAUNCH.md) · [FAQ](docs/TROUBLESHOOTING.md) · [Strata](docs/SOURCE_INSTALL.md) · [MIT](LICENSE)
