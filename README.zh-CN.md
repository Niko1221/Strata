<p align="center">
  <img src="docs/media/hakua-v0101-release-cute.jpg" alt="Hakua / Strata v0.10.4" width="900">
</p>

# Hakua / Strata 0.10.4

[English](README.md) · [日本語](README.ja.md) · **简体中文** · [Deutsch](README.de.md) · [Français](README.fr.md) · [Español](README.es.md) · [Português](README.pt-BR.md) · [Polski](README.pl.md)

**0.10.4 新功能**：0.10.4 是对 0.10.3 已验证内容的重新打包发布（无产品代码变更）。应用主机将 `PTQ1_0` dense 模型（如 `Offrail-27B-12G.gguf`）直接路由到 Q38 native 路径（不再经 PrismML），Control 的 dense CODECS 也接受 `PTQ1_0`；本地 `0.10.2 → 0.10.4` 覆盖安装已完整验证（组件哈希校验、自检通过、配置保留）。更新前请先从托盘退出 Strata。

此版本同时承接官方 Strata 0.2.24（工作区搜索、本地 SQLite 记忆、可视化浏览器、默认保留归档对话）与 CUDA 0.9.0 引擎（Hy4-Flash GGUF 与 Inkling KV 缓存扩展）。

Hakua / Strata 是 [Niko1221/Strata](https://github.com/Niko1221/Strata) 面向 Windows 的分支，可使用本地模型聊天、编写代码和执行智能体任务。对于兼容的混合专家模型，原生引擎可将专家权重分配到显存、系统内存和 SSD。


## What's New in 0.10.4

| Area | Verified content / limit |
| --- | --- |
| **Verified overwrite install (re-cut)** | The installer and offline bundle are rebuilt from the same verified source as 0.10.3 (no product code change); the local overwrite install `0.10.2 → 0.10.4` completed with installer exit 0, `strata-desktop.exe` and the registry at `0.10.4`, the `0.10.4-windows-x86_64-cuda-cuda13` engine component staged and hash-verified, profile settings preserved and the self-test passed. Quit Strata from the tray before updating — the 0.10.3 attempt was blocked because the app was still running. |
| **PTQ1_0 native dense routing** | The app host routes `PTQ1_0` dense models (e.g. `Offrail-27B-12G.gguf`) through the native Q38 dense path instead of PrismML, and Control accepts `PTQ1_0` in dense CODECS. Verified by host typecheck, focused host tests and the release-integrity gate. |
| **CUDA engine archive (`0.10.4`)** | The engine source is unchanged since 0.10.2; the `0.10.4` archive re-packages the verified engine binary with a `0.10.4` component manifest. `--loop-adapter`, `--loop-passes`, `--loop-cd-omega`, `PTQ1_0` (`type=143`) decoding and the opt-in `STRATA_Q38_RH_OPT=1` kernel path remain; the app-side engine source version stays `0.9.0`. |
| **Measured vs pending** | This re-cut re-ran the host typecheck, the focused host tests and the release-integrity gate; the 0.10.2 kernel microbenchmarks (`_docs/q38_rh_evolve_receipt.json`, `ctx=2048`) were not re-run. End-to-end generation on `Offrail-27B-12G.gguf` remains unqualified. Final SHA-256 sums are recorded in [docs/HAKUA_RELEASE.md](docs/HAKUA_RELEASE.md). |
| **Carried forward** | Looped `Qwen3.8-Flash-Next` CUDA, multi-architecture Q38 Dense (`SM 8.6` / `SM 12.0`), `InkColdStore` storage integrity, `SOUL.md` / `MEMORY.md` documents, per-turn scoped Agent memory recall, Strata 0.2.24, Control `0.7.2`, and bundled **RustXNG v0.40.1** local search. |

## 向 RustXNG 致敬与致谢

我们向由 **sahenjp** 开发的开源 Rust 元搜索引擎 **[RustXNG](https://github.com/RustXNG/RustXNG)**（及 GitLab 镜像 **[sahenjp/rustxng-mirror](https://gitlab.com/sahenjp/rustxng-mirror)**，AGPL-3.0-or-later）致以最诚挚的敬意与感谢。凭借 40 个搜索引擎支持、按引擎熔断器、跨引擎排序以及本地 Content/MCP API，RustXNG 让本地 AI 智能体无需外部 API 密钥或追踪即可完成高速网页搜索。Hakua 0.10.4 内置从 GitLab 镜像构建并经 SHA-256 校验的 **RustXNG v0.40.1**（随附完整 AGPL 对应源码），直接为 Strata 智能体提供搜索能力。

## 开始使用（v0.10.4）

[Windows x64](https://github.com/zapabob/Strata/releases/download/v0.10.4/Strata-0.10.4-windows-x64-setup.exe) · [SHA-256](https://github.com/zapabob/Strata/releases/tag/v0.10.4) · [Windows](docs/HAKUA_INSTALL.md)

## 复用智能体工作流程

在「设置 → 工具」启用按需查找技能，智能体即可按需加载可编辑的 `SKILL.md` 流程。[工作流程指南](docs/WORKFLOW_SKILLS.md)

组件兼容性、安装程序签名和验证范围见[发布记录](docs/HAKUA_RELEASE.md)。Hakua 采用 [MIT 许可证](LICENSE)，RustXNG 采用 AGPL-3.0-or-later。
