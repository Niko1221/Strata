# Hakua / Strata

**版本：** [v0.13.7b](https://github.com/zapabob/Strata/releases/tag/v0.13.7bb) · 上游基线：[Niko1221/Strata v0.2.40](https://github.com/Niko1221/Strata/releases/tag/v0.2.40)（`715c2c3b1`） · [English](README.md) · [日本語](README.ja.md)

[English](README.md) · [日本語](README.ja.md) · [Deutsch](README.de.md) · [Español](README.es.md) · [Français](README.fr.md) · [Polski](README.pl.md) · [Português (Brasil)](README.pt-BR.md) · [简体中文](README.zh-CN.md)

![Strata Hakua v0.13.7 · DeepSeek-V4.1 · Muse-Glimmer 30B MoE-4 · CUDA 13.5 · Multi-GPU](docs/assets/strata_hakua_v0_13_2_banner.png)

Hakua 是面向 Windows 的 Strata 分支，支持本地模型、多 GPU 部署和自有工具。Windows 构建未签名，通过 GitHub Releases 手动发布。不包含模型权重。

## v0.13.7 更新

- **合并上游 v0.2.40：** 在完整保留 Hakua 独有功能和设置的前提下，合入了目录列表、模型选择器和高级模式功能设置。
- **DeepSeek-V4.1-Flash-1214：** 官方 5 分片 GSQ-RCO 构建 `IQ1_S`（默认）、`IQ1_M` 和 `IQ2_XXS`，配套 DSpark-3、Engram 与 Vision。
- **保留的 Hakua 功能：** Muse-Glimmer MoE-4/QSA/Engram、DSV4.1 与 Qwen4 分割工具、RustXNG 1.2.0、Hakua Memory、speech.cpp + Irodori、GPU 角色和服务策略。

## 安装与校验

- [Windows 安装指南](docs/HAKUA_INSTALL.md) · [模型列表](docs/MODELS.md) · [发布说明](_docs/RELEASE_NOTES_v0.13.7.md)
- **未签名的 Windows 安装程序：** [Strata-0.13.7-windows-x64-setup.exe](https://github.com/zapabob/Strata/releases/download/v0.13.7b/Strata-0.13.7-windows-x64-setup.exe)（NSIS 3.13，130,567,120 字节，SHA-256 `85b0ee039375c0ab3bd72836ecb3eab60d960fe3cae8a7730774df9fcf58b100`）和 [SHA256SUMS](https://github.com/zapabob/Strata/releases/download/v0.13.7b/SHA256SUMS)。
- 本版本**未签名**。运行前请用 `Get-FileHash -Algorithm SHA256` 对照 `SHA256SUMS` 校验下载文件，不要绕过 SmartScreen 警告。
- 手动覆盖前请备份设置和聊天记录；模型与聊天数据存放在程序目录之外。

## 文档

[Terminal](docs/TERMINAL_LAUNCH.md) · [故障排除](docs/TROUBLESHOOTING.md) · [源码安装](docs/SOURCE_INSTALL.md) · [Hakua 发布历史](docs/HAKUA_RELEASE.md) · [MIT 许可证](LICENSE)
