<p align="center">
  <img src="docs/media/hakua-v0101-release-cute.jpg" alt="Hakua / Strata v0.10.2" width="900">
</p>

# Hakua / Strata 0.10.2

[English](README.md) · [日本語](README.ja.md) · **简体中文** · [Deutsch](README.de.md) · [Français](README.fr.md) · [Español](README.es.md) · [Português](README.pt-BR.md) · [Polski](README.pl.md)

**0.10.2 新功能**：在 **设置 → 上下文与记忆 → 记忆文档** 中管理私有的 `SOUL.md` 与 `MEMORY.md`（支持拖放预览、保存、编辑与删除，每个文件最高 64 KiB UTF-8，本地聊天与本地原生智能体各读取前 4,000 字符）；并在 Hakua 记忆聊天中支持按轮次选择工作区读取 Agent memory（与 Hakua 摘要保存独立管理）。

此版本同时承接官方 Strata 0.2.24（工作区搜索、本地 SQLite 记忆、可视化浏览器、默认保留归档对话）与 CUDA 0.9.0 引擎（Hy4-Flash GGUF 与 Inkling KV 缓存扩展）。

Hakua / Strata 是 [Niko1221/Strata](https://github.com/Niko1221/Strata) 面向 Windows 的分支，可使用本地模型聊天、编写代码和执行智能体任务。对于兼容的混合专家模型，原生引擎可将专家权重分配到显存、系统内存和 SSD。


## What's New in 0.10.2

| Area | Verified content / limit |
| --- | --- |
| **CUDA engine archive (`0.10.2`)** | Rebuilt `strata.exe` with `--loop-adapter`, `--loop-passes` and `--loop-cd-omega`, verified under an isolated `PATH=C:\Windows\System32`. The archive is named `0.10.2`; the app-side engine source version remains `0.9.0`. |
| **Q38 Dense (`qwen35`)** | Multi-architecture support for RTX 3080 (`SM 8.6`) and RTX 5060 Ti (`SM 12.0`); native PrismML `PTQ1_0` (`type=143`, e.g. `Offrail-27B-12G.gguf`); opt-in `STRATA_Q38_RH_OPT=1` (`__dp4a` / `BlockQ8_1`, fused `Add+RMSNorm+Q8_1`, FA4 `exp2f` GQA) with an RH-inspired evolution heuristic calibrated empirically on both GPUs. The default path stays byte-identical. |
| **Inkling MoE storage integrity** | `InkColdStore` rejects truncated reads and propagates I/O errors through `ink_hybrid.cuh`; the host passes `STRATA_INK_SCRATCH_DIRS` while preserving `user_args`. |
| **Measured vs pending** | Standalone CUDA 13.5 kernel microbenchmarks only (`_docs/q38_rh_evolve_receipt.json`, `ctx=2048`), not end-to-end generation: RTX 3080 `PQ2_0 __dp4a` 1.29x, `PTQ1_0` 1.04x, GQA Split-K 22.75x, layer proxy 4.00x; RTX 5060 Ti `Add+RMS+Q8_1` 2.08x, `PTQ1_0` 1.03x, GQA Split-K+`exp2f` 17.28x, layer proxy 3.25x. Host argument passing 2/2 and `InkColdStore` integrity 0 failures. Full generation on `Offrail-27B-12G.gguf` and final SHA-256 sums are recorded in [docs/HAKUA_RELEASE.md](docs/HAKUA_RELEASE.md). |
| **Carried forward** | `SOUL.md` / `MEMORY.md` documents, per-turn scoped Agent memory recall, Strata 0.2.24, Control `0.7.2`, and bundled **RustXNG v0.40.1** local search. |

## 向 RustXNG 致敬与致谢

我们向由 **sahenjp** 开发的开源 Rust 元搜索引擎 **[RustXNG](https://github.com/RustXNG/RustXNG)**（及 GitLab 镜像 **[sahenjp/rustxng-mirror](https://gitlab.com/sahenjp/rustxng-mirror)**，AGPL-3.0-or-later）致以最诚挚的敬意与感谢。凭借 40 个搜索引擎支持、按引擎熔断器、跨引擎排序以及本地 Content/MCP API，RustXNG 让本地 AI 智能体无需外部 API 密钥或追踪即可完成高速网页搜索。Hakua 0.10.2 内置从 GitLab 镜像构建并经 SHA-256 校验的 **RustXNG v0.40.1**（随附完整 AGPL 对应源码），直接为 Strata 智能体提供搜索能力。

## 开始使用（v0.10.2）

[Windows x64](https://github.com/zapabob/Strata/releases/download/v0.10.2/Strata-0.10.2-windows-x64-setup.exe) · [SHA-256](https://github.com/zapabob/Strata/releases/tag/v0.10.2) · [Windows](docs/HAKUA_INSTALL.md)

## 复用智能体工作流程

在「设置 → 工具」启用按需查找技能，智能体即可按需加载可编辑的 `SKILL.md` 流程。[工作流程指南](docs/WORKFLOW_SKILLS.md)

组件兼容性、安装程序签名和验证范围见[发布记录](docs/HAKUA_RELEASE.md)。Hakua 采用 [MIT 许可证](LICENSE)，RustXNG 采用 AGPL-3.0-or-later。
