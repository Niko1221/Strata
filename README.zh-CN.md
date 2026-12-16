# Hakua / Strata 0.12.7

> **集成候选版，尚未发布。这里不提供 0.12.7 的下载或性能测试结果。**

[English](README.md) · [日本語](README.ja.md) · [Deutsch](README.de.md) · [Español](README.es.md) · [Français](README.fr.md) · [Polski](README.pl.md) · [Português (Brasil)](README.pt-BR.md) · [简体中文](README.zh-CN.md)

![Hakua / はくあ · 0.12.6](docs/assets/strata_hakua_v0_12_6_banner.jpg)

你好，我是猫耳向导 Hakua（はくあ）。这个 Strata 分支主要面向 Windows。无论是本地聊天还是接入编程助手，第一步都是选一个能装进电脑内存和显存的模型。

## 桌面应用还是终端？

在 Windows x64 上，请查阅对应版本的 Hakua 安装指南。更新前从系统托盘退出应用，核对安装程序的 SHA-256。模型权重需另行下载。上游指南中的 Windows、Linux 和 macOS 安装包属于 Strata 0.2.32，并非 Hakua。

[Hakua · Windows x64](docs/HAKUA_INSTALL.md) · [上游项目 · Strata 0.2.32](docs/INSTALL.md)

如果已安装 Strata Terminal，请先预览计划，下载前检查 GPU、磁盘可用空间和上下文长度。最后一条命令只列出客户端连接方式，不会启动服务器。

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

插图来自 0.12.6。该版记录了 CUDA 13.5 和 DeepSeek 的 Q8_0 Engram 流式读取。下方双 GPU 图表仅针对 Qwen4。这些记录不能证明本候选版的性能或硬件兼容性。

[Qwen4 · 2 GPU · **0.11.21**](docs/images/qwen4-v01121-2gpu-benchmark.jpg) · [Hakua](docs/HAKUA_RELEASE.md)

## 帮助与源码

本地使用兼容 OpenAI 或 Anthropic 的客户端时，请将服务器限制在 127.0.0.1。模型另有各自的许可条款。

[Terminal](docs/TERMINAL_LAUNCH.md) · [FAQ](docs/TROUBLESHOOTING.md) · [Strata](docs/SOURCE_INSTALL.md) · [MIT](LICENSE)
