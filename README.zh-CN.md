# Hakua / Strata 0.10.0

[English](README.md) · [日本語](README.ja.md) · [简体中文](README.zh-CN.md) · [Deutsch](README.de.md) · [Français](README.fr.md) · [Español](README.es.md) · [Português](README.pt-BR.md) · [Polski](README.pl.md)

此版本合并了官方 Strata 0.2.24，加入工作区搜索、本地 SQLite 记忆和可视化浏览器。记忆与浏览器可分别开启。归档的对话默认保留，可在设置中选择七天后自动删除。CUDA 引擎支持 Hy4-Flash GGUF 和 Inkling KV 缓存扩展。

Hakua / Strata 是 [Niko1221/Strata](https://github.com/Niko1221/Strata) 面向 Windows 的分支，可使用本地模型聊天、编写代码和执行智能体任务。对于兼容的混合专家模型，原生引擎可将专家权重分配到显存、系统内存和 SSD。

## 向 RustXNG 致敬与致谢

我们向由 **sahenjp** 开发的开源 Rust 元搜索引擎 **[RustXNG](https://github.com/RustXNG/RustXNG)**（及 GitLab 镜像 **[sahenjp/rustxng-mirror](https://gitlab.com/sahenjp/rustxng-mirror)**，AGPL-3.0-or-later）致以最诚挚的敬意与感谢。凭借 40 个搜索引擎支持、按引擎熔断器、跨引擎排序以及本地 Content/MCP API，RustXNG 让本地 AI 智能体无需外部 API 密钥或追踪即可完成高速网页搜索。Hakua 0.10.0 内置从 GitLab 镜像构建并经 SHA-256 校验的 **RustXNG v0.40.1**（随附完整 AGPL 对应源码），直接为 Strata 智能体提供搜索能力。

## 开始使用（v0.10.0）

[Windows x64](https://github.com/zapabob/Strata/releases/download/v0.10.0/Strata-0.10.0-windows-x64-setup.exe) · [SHA-256](https://github.com/zapabob/Strata/releases/tag/v0.10.0) · [Windows](docs/HAKUA_INSTALL.md)

## 复用智能体工作流程

在「设置 → 工具」启用按需查找技能，智能体即可按需加载可编辑的 `SKILL.md` 流程。[工作流程指南](docs/WORKFLOW_SKILLS.md)

组件兼容性、安装程序签名和验证范围见[发布记录](docs/HAKUA_RELEASE.md)。Hakua 采用 [MIT 许可证](LICENSE)，RustXNG 采用 AGPL-3.0-or-later。
