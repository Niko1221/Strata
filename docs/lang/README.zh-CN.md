<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../../app/host/public/brand/strata-lockup-dark.svg">
    <img src="../../app/host/public/brand/strata-lockup-light.svg" alt="Strata" width="340">
  </picture>
</p>

<h3 align="center">在你自己的电脑上运行强大的 AI。</h3>
<p align="center">本地聊天、写代码、处理图片。</p>

<p align="center">
  <a href="#模型">模型</a> · <a href="#安装"><b>安装</b></a> ·
  <a href="#硬件">硬件</a> · <a href="#工具">工具</a> ·
  <a href="#帮助">帮助</a> · <a href="#支持-strata">支持</a>
</p>

<p align="center">
  <a href="https://github.com/Niko1221/Strata/releases/latest"><img src="https://img.shields.io/github/v/release/Niko1221/Strata?label=download&color=0ab887" alt="下载 Strata"></a>
  <a href="../../LICENSE"><img src="https://img.shields.io/github/license/Niko1221/Strata" alt="MIT 许可证"></a>
  <a href="https://github.com/sponsors/Niko1221"><img src="https://img.shields.io/badge/Sponsor-EA4AAA?logo=githubsponsors&logoColor=fff" alt="在 GitHub Sponsors 上支持 Strata"></a>
  <a href="https://buymeacoffee.com/strataengine"><img src="https://img.shields.io/badge/Buy_me_a_coffee-FFDD00?logo=buymeacoffee&logoColor=000" alt="在 Buy Me a Coffee 上支持 Strata"></a>
</p>

<p align="center"><sub><a href="../../README.md">English</a> · <b>简体中文</b> · <a href="README.ja.md">日本語</a> · <a href="README.de.md">Deutsch</a> · <a href="README.fr.md">Français</a> · <a href="README.es.md">Español</a> · <a href="README.pt-BR.md">Português</a> · <a href="README.pl.md">Polski</a></sub></p>

**免费、开源，由你自己运行。** 在桌面上使用 Strata，或搭配你喜欢的编程工具。无需账号。

## 模型

<details>
<summary><img src="../media/models/qwen.svg" width="22" alt="" align="middle"> &nbsp;<b>Qwen4-35B-A3B</b></summary>

| 提供方 | 可选项 |
| --- | --- |
| **Strata** | Compact (11.49 GB · 12 GiB 显卡), Balanced (22.64 GB · 24 GiB 显卡), Ultra (28.08 GB · 32 GiB 显卡) |
| **ISTA-DASLab · GSQ-RCO（推荐 GGUF）** | Q3\_K\_XXS (14.46 GB), Q3\_K (16.61 GB), Q3\_K\_XL (18.77 GB), Q4\_K\_S (20.92 GB)，以及 IQ2\_S, Q2\_K\_XL, IQ3\_XXS, IQ3\_S |
| **Unsloth · Dynamic v3.5（兼容 v2）** | UD-IQ2\_XS, UD-Q2\_K\_XL, UD-IQ3\_XXS, UD-IQ4\_XS, UD-Q4\_K\_M, UD-Q4\_K\_XL, UD-Q5\_K\_XL, UD-Q6\_K\_XL, UD-Q8\_K\_XL（双版 v3.5 + v2），以及完整 UD/Q8 目录 |

内置扩展文件：**MTP / DFlash-2 草稿器**（默认开启）、**Vision 视觉模块**（全显存动态弹性 GPU 视觉）和可选 **Loop（2 步）** 适配器。

每个版本包都能在 6 GiB 显卡或 16 GiB 内存的 Mac 上启动，匹配的双 NVIDIA 显卡自动启用 2 卡张量并行（`TP=2`），内存越多运行越快。

[Hugging Face 上的 Strata 版本包](https://huggingface.co/strata-engine/Qwen4-35B-A3B-Strata) · [ISTA-DASLab GSQ-RCO GGUF](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) · [Unsloth GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) · [模型指南](../QWEN4_35B.md)

</details>

<details>
<summary><img src="../media/models/mistral.svg" width="22" alt="" align="middle"> &nbsp;<b>Mistral 5 NemoChonk Nano</b></summary>

| 提供方 | 可选项 |
| --- | --- |
| **ISTA-DASLab · GSQ-RCO（推荐 GGUF）** | IQ2\_XXS (26.21 GiB), IQ2\_XS (28.95 GiB), IQ2\_S (31.71 GiB), IQ3\_XXS (34.47 GiB), IQ3\_S (37.22 GiB) |
| **Strata** | Ultra (47.22 GiB · 完整 4.25-bit MXFP4), Compact (35.53 GiB)，以及 Kujirachan CHiPS-Abliterated Ultra & Compact |
| **社区 GGUF / Safetensors** | Unsloth UD-Q4\_K\_XL (49.72 GiB 原生 MXFP4，24 GB Mac 亦可流式运行), Q4\_K\_M, MXFP4\_MOE, Q8\_0，官方 BF16 + MXFP4 |

可选扩展文件：**DMTP-5 草稿器**（1.00 GiB，支持的显卡默认开启）和 **Pixtral Vision 视觉模块**（1.62 GiB，NVIDIA、AMD 与 Apple Silicon 原生 GPU 加速）。

最低 8 GiB 显卡即可配合内存或 SSD 溢出启动，支持双卡自动张量并行（`TP=2`）、单卡 CUDA 连续批处理（`--parallel 1..4`）以及最高 1M 上下文。

[ISTA-DASLab GSQ-RCO GGUF](https://huggingface.co/ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF) · [Hugging Face 上的 Strata 版本包](https://huggingface.co/strata-engine/NemoChonk-Nano-95B-A7B-Preview-Strata) · [引擎指南](../NEMOCHONK.md)

</details>

<details>
<summary><img src="../media/models/qwen.svg" width="22" alt="" align="middle"> &nbsp;<b>Qwen3.8-Flash-Next</b></summary>

| 提供方 | 可选项 |
| --- | --- |
| **ISTA-DASLab · 推荐** | Q2\_0, IQ2\_XS, IQ3\_XXS, IQ3\_S。[Coder：IQ1\_M](../MODELS.md#coder)，适合写代码。 |
| **Unsloth** | UD-IQ4\_XS, UD-Q4\_K\_XL, UD-Q5\_K\_XL, UD-Q6\_K\_XL, Q8\_0 |
| **Gyro · agentionai** | [Gyro-S, Gyro-M](https://huggingface.co/agentionai/Qwen3.8-Flash-Next-Gyro-GGUF)。占用内存更少，但速度更慢。 |
| **其他选项** | [Swift 1.5](../MODELS.md#swift-15), [NVFP4](../NVFP4.md), [OrcaRouter](../ORCA.md) |

[比较大小、内存需求和兼容性](../MODELS.md)。

</details>

<details>
<summary><img src="../media/models/hunyuan.svg" width="22" alt="" align="middle"> &nbsp;<b>Tencent Hy4.1-Flash</b></summary>

| 提供方 | 可选项 |
| --- | --- |
| **ISTA-DASLab · GSQ-RCO（推荐 GGUF）** | IQ2\_XXS (41.36 GiB), IQ2\_S (50.38 GiB), Q2\_K\_XL (54.88 GiB), Q3\_K\_S (63.95 GiB) + 共享 BF16 (118.0 GiB) 或紧凑 IQ4\_NL (33.19 GiB) Engram |
| **AngelSlim GGUF** | IQ2\_CH (58.43 GiB), IQ2\_AH (66.72 GiB), Q4\_K\_M (97.78 GiB) + 共享 FP8 Engram (59.01 GiB) |
| **Xylolabs GGUF** | IQ2\_M (52.40 GiB), IQ3\_XXS (60.43 GiB), IQ3\_S (67.28 GiB), IQ4\_XS (80.97 GiB) + 共享 IQ4\_NL Engram (33.19 GiB) |
| **旧版 Hy4.0 `.strata`** | 继续支持本地 SQ-64、SQ-96、SQ-128 版本包 |

内置扩展文件：**DFly2.1 草稿器**（`Q8_0`，默认开启）和 **Vision 视觉模块**（`mmproj-Q8_0`，748 MiB）。支持 NVIDIA、AMD、Intel Arc 和 Apple Silicon，最高 1M 上下文。

[ISTA-DASLab GSQ-RCO GGUF](https://huggingface.co/ISTA-DASLab/Hy4.1-flash-GSQ-RCO-GGUF) · [AngelSlim GGUF](https://huggingface.co/AngelSlim/Hy4.1-flash-GGUF) · [Xylolabs GGUF](https://huggingface.co/Xylolabs/Hy4.1-flash-GGUF)

</details>

<details>
<summary><img src="../media/models/deepseek.svg" width="22" alt="" align="middle"> &nbsp;<b>DeepSeek-V4.1-Flash-1214</b></summary>

| 提供方 | 可选项 |
| --- | --- |
| **ISTA-DASLab · GSQ-RCO** | IQ1\_S (1.50 bpw, 96.71 GiB), IQ1\_M (1.75 bpw, 112.73 GiB), IQ2\_XXS (2.00 bpw, 129.27 GiB) |

内置扩展文件：**DSpark-3 MoE 草稿器**（7.92 GiB，默认自适应开启）、**Engram 表**（IQ4\_NL GGUF 103.0 GiB、Q8\_0 GGUF 或官方 1214 MXFP8 safetensors 189.1 GiB）和 **Vision 视觉模块**（`mmproj-Q8_0` 0.48 GiB / `mmproj-BF16` 0.91 GiB）。

支持 NVIDIA、AMD、Intel Arc（Windows）和 Apple Silicon，直接从 GGUF 在 **12 GiB 及以上显卡**上运行，并自动启用内存溢出与热点专家显存池。

[DeepSeek-V4.1-Flash-1214 模型卡](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) · [ISTA-DASLab GSQ-RCO GGUF](https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF) · [模型指南](../DEEPSEEK41.md)

</details>

<details>
<summary><img src="../media/models/meta.svg" width="22" alt="" align="middle"> &nbsp;<b>Meta Muse-Glimmer 1.5 30B</b></summary>

| 提供方 | 可选项 |
| --- | --- |
| **ISTA-DASLab · 推荐** | GSQ-RCO IQ2\_XS (10.23 GiB), IQ2\_S (10.99 GiB), IQ3\_XXS (11.76 GiB), IQ3\_S (12.52 GiB) |
| **Unsloth** | NVFP4 (15.24 GiB), UD-Q4\_K\_XL (14.61 GiB), UD-IQ4\_XS (14.60 GiB), UD-Q5\_K\_XL (20.28 GiB), UD-Q6\_K\_XL (24.44 GiB), Q8\_0 (27.58 GiB), BF16 (51.90 GiB)，以及完整 UD 目录 |
| **Meta** | INT4-Q4\_K (14.61 GiB) |
| **Kujirachan** | CHiPS-Abliterated GSQ-RCO 与 Unsloth 变体 |

内置扩展文件：**DFlash-2 草稿器**（1.53 GiB）和 **Vision 视觉模块**（`mmproj-Q8_0`，1.91 GiB）。

支持 NVIDIA、AMD、Intel Arc 和 Apple Silicon，适合 11–32 GiB 显卡，显存更小的显卡也可配合内存溢出启动。

[ISTA-DASLab GSQ-RCO GGUF](https://huggingface.co/ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF) · [Unsloth GGUF](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF) · [Meta GGUF](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF)

</details>

<details>
<summary><img src="../media/models/ling.svg" width="22" alt="" align="middle"> &nbsp;<b>Ling 3.2 Air</b></summary>

| 版本包 | 大小 | 适合 |
| --- | --- | --- |
| **Strata SQ-96** | 80.88 GiB | 96 GiB 及以上内存，或 128 GiB 统一内存 |

可选扩展文件：**MTP 草稿器**（0.92 GiB）和 **Vision 视觉模块**（0.81 GiB）。

同一个版本包可在所有支持的电脑上运行，按需将专家权重分配到显卡、内存或 SSD。

[Hugging Face 上的 Ling-3.2-Air 版本包](https://huggingface.co/strata-engine/Ling-3.2-Air-Strata)

</details>

<details>
<summary><picture><source media="(prefers-color-scheme: dark)" srcset="../media/models/thinking-machines-white.png"><img src="../media/models/thinking-machines.png" height="22" alt="Thinking Machines" align="middle"></picture> &nbsp;<b>Inkling 2 Mini</b></summary>

| 提供方 | 可选项 |
| --- | --- |
| **Strata** | SQ-20 (19.37 GB), SQ-15 (14.35 GB), SQ-10 (10.47 GB) |
| **ISTA-DASLab · GSQ-RCO** | IQ3\_S (11.43 GB) |
| **Unsloth** | UD-Q4\_K\_XL (17.63 GB) |

内置扩展文件：**DFlash-2 草稿器**（0.55 GB）和 **Vision 视觉模块**（0.64 GB）。

SQ-20 适合 24 GiB 显卡，SQ-15 适合 16 GiB，SQ-10 适合 12 GiB。最低 4 GiB 显卡即可起步。

[Hugging Face 上的 Strata 版本包](https://huggingface.co/strata-engine/Inkling-2-Mini-Strata) · [GSQ-RCO IQ3_S](https://huggingface.co/ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF) · [Unsloth GGUF 文件](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF)

</details>

<a id="the-other-sizes"></a>

不确定哪个放得下？[为你的电脑选择模型](../MODELS.md#pick-by-memory)。

## 安装

<a id="option-a-the-strata-app"></a>

### 桌面应用

**[下载适用于 Windows、Linux 或 Mac 的 Strata →](https://github.com/Niko1221/Strata/releases/latest)**

安装应用，选择模型，就可以开始聊天。每个系统只有一个安装程序。首次启动时，应用会下载适合你显卡的引擎。[安装程序帮助](../INSTALL.md#the-app)。

**Windows (WinGet):**

```powershell
winget install Niko1221.Strata
```

<sub>文件: `Strata-0.2.49-windows-x64-setup.exe` · `Strata-0.2.49-linux-x86_64.AppImage` · `Strata-0.2.49-macos-arm64.dmg`</sub>

<p align="center">
  <img src="../media/app-chat.png" width="900" alt="Strata 桌面应用，聊天和实时代码预览并排显示">
  <br><sub>聊天、文件和实时预览都在一个窗口里。</sub>
</p>

<a id="option-b-the-terminal-one-line"></a>

### 终端应用

更喜欢终端？安装 Strata，然后运行 **`strata launch`**。

<details open>
<summary><b>安装命令</b></summary>

**Linux / Mac**

```sh
curl -fsSL --connect-timeout 15 --max-time 120 https://github.com/Niko1221/Strata/releases/latest/download/install.sh -o install.sh && sh install.sh
```

**Windows PowerShell**

```powershell
irm -TimeoutSec 120 https://github.com/Niko1221/Strata/releases/latest/download/install.ps1 | iex
```

在 Windows 上，安装后请打开一个新的终端。然后运行：

```sh
strata launch
```

按提示下载并启动模型。[终端指南](../TERMINAL_LAUNCH.md)。

</details>

<p align="center">
  <img src="../media/terminal-monitor.png" width="900" alt="Strata 终端应用，显示模型活动、速度、内存和最近的请求">
  <br><sub>模型运行时，随时查看模型和硬件状态。</sub>
</p>

<a id="build-from-source"></a>

[从源码构建](../SOURCE_INSTALL.md) · [Docker](../DOCKER.md) · [完整安装指南](../INSTALL.md)

<a id="what-you-need"></a>

## 硬件

| 支持的硬件 | 指南 |
| --- | --- |
| **NVIDIA GeForce RTX 20 / 30 / 40 / 50 系列** · Windows & Linux | [NVIDIA 安装](../INSTALL.md#what-you-need) |
| **NVIDIA GTX 10 (Pascal)、Tesla P40、Tesla V100** · Windows & Linux | [较早的 NVIDIA 显卡](../OLDER_GPUS.md) · [V100](../NVIDIA_V100.md) |
| **AMD Radeon RX 9060 / 9070 与 AI PRO R9700 (RDNA 4)、RX 7600 / 7700 / 7800 / 7900 (RDNA 3)** · Windows & Linux | [AMD 安装](../AMD_HIP.md) |
| **AMD Radeon RX 6700 / 6800 / 6900 (RDNA 2)** · Windows & Linux | [RX 6000 安装](../AMD_HIP.md#rdna2-gfx1030) |
| **AMD Ryzen AI Max · Strix Halo** · Windows & Linux | [Strix Halo 安装](../STRIX_HALO.md) |
| **Intel Arc Pro B70 / B 系列** · [Maxsun](https://www.maxsun.com/) · Windows & Linux | [Intel 安装](../INTEL_ARC.md) |
| **Apple Silicon · M1 或更新** · macOS | [Mac 安装](../MAC.md) |
| **NVIDIA DGX Spark** · Linux ARM64 | [DGX Spark 安装](../DGX_SPARK_LINUX.md) |

<a id="using-it"></a>

## 工具

**Claude Code · Codex CLI · OpenCode · oh-my-pi · pi.dev · Hermes Agent · OpenClaw**，也可以通过兼容 OpenAI 和 Anthropic 的 API 使用更多工具。

运行 **`strata connect`**，查看你所用工具的设置方法。[连接指南](../TERMINAL_LAUNCH.md#connect-your-apps-strata-connect)。

<a id="guides"></a>
<a id="how-fast-is-it"></a>
<a id="how-does-it-work"></a>
<a id="something-went-wrong"></a>

## 帮助

[全部指南](..) · [故障排查](../TROUBLESHOOTING.md) · [报告问题](https://github.com/Niko1221/Strata/issues/new/choose) ·
[基准测试](../COMMUNITY_BENCHMARKS.md) · [工作原理](../HOW_IT_WORKS.md) · [参与贡献](../../.github/CONTRIBUTING.md)

## Strata 赞助商

<!-- Sponsor logos: one centred row with room for five, each 130 px wide. Add the next sponsor after Olares, with &nbsp;&nbsp;&nbsp;&nbsp; between two logos. -->
<p align="center">
  <a href="https://heylinger.com"><picture><source media="(prefers-color-scheme: dark)" srcset="../media/sponsors/linger-logo-white.svg"><img src="../media/sponsors/linger-logo-color.svg" alt="Linger" title="Linger" width="130" align="middle"></picture></a>
  &nbsp;&nbsp;&nbsp;&nbsp;
  <a href="https://www.maxsun.com/"><picture><source media="(prefers-color-scheme: dark)" srcset="../media/sponsors/maxsun-logo-white.png"><img src="../media/sponsors/maxsun-logo-color.png" alt="Maxsun" title="Maxsun" width="140" align="middle"></picture></a>
  &nbsp;&nbsp;&nbsp;&nbsp;
  <a href="https://www.olares.com/one"><picture><source media="(prefers-color-scheme: dark)" srcset="../media/sponsors/olares-logo-white.svg"><img src="../media/sponsors/olares-logo-color.svg" alt="Olares" title="Olares" width="130" align="middle"></picture></a>
</p>

## 支持 Strata

**帮助本地 AI 保持开放。** GitHub 赞助或一杯咖啡，都能帮助我们在更多硬件上开发和测试。

<a href="https://github.com/sponsors/Niko1221"><img src="https://img.shields.io/badge/Sponsor_on_GitHub-EA4AAA?style=for-the-badge&logo=githubsponsors&logoColor=white" alt="GitHub Sponsors：支持 Strata" height="48"></a>
<a href="https://buymeacoffee.com/strataengine"><img src="https://cdn.buymeacoffee.com/buttons/v2/default-yellow.png" alt="Buy Me a Coffee：支持 Strata" height="48"></a>

### 忠实支持者

感谢每一位支持 Strata 的人。

<!-- supporters:start (generated from the public GitHub sponsors: one row per level, the biggest supporters first and largest; private sponsors are not listed) -->
<a href="https://github.com/codeconduit-official"><img src="https://images.weserv.nl/?url=github.com/codeconduit-official.png&w=240&h=240&fit=cover&mask=circle&output=png" width="120" height="120" alt="codeconduit-official" title="codeconduit-official"></a>

<a href="https://github.com/kod88vn"><img src="https://images.weserv.nl/?url=github.com/kod88vn.png&w=160&h=160&fit=cover&mask=circle&output=png" width="80" height="80" alt="kod88vn" title="kod88vn"></a>
<a href="https://github.com/router0mail"><img src="https://images.weserv.nl/?url=github.com/router0mail.png&w=160&h=160&fit=cover&mask=circle&output=png" width="80" height="80" alt="router0mail" title="router0mail"></a>
<a href="https://github.com/kingdonb"><img src="https://images.weserv.nl/?url=github.com/kingdonb.png&w=160&h=160&fit=cover&mask=circle&output=png" width="80" height="80" alt="kingdonb" title="kingdonb"></a>
<a href="https://github.com/Daisame"><img src="https://images.weserv.nl/?url=github.com/Daisame.png&w=160&h=160&fit=cover&mask=circle&output=png" width="80" height="80" alt="Daisame" title="Daisame"></a>
<a href="https://github.com/monta42"><img src="https://images.weserv.nl/?url=github.com/monta42.png&w=160&h=160&fit=cover&mask=circle&output=png" width="80" height="80" alt="monta42" title="monta42"></a>
<a href="https://github.com/sudocarlos"><img src="https://images.weserv.nl/?url=github.com/sudocarlos.png&w=160&h=160&fit=cover&mask=circle&output=png" width="80" height="80" alt="sudocarlos" title="sudocarlos"></a>
<a href="https://github.com/dronemapper-io"><img src="https://images.weserv.nl/?url=github.com/dronemapper-io.png&w=160&h=160&fit=cover&mask=circle&output=png" width="80" height="80" alt="dronemapper-io" title="dronemapper-io"></a>

<a href="https://github.com/ryan4yin"><img src="https://images.weserv.nl/?url=github.com/ryan4yin.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="ryan4yin" title="ryan4yin"></a>
<a href="https://github.com/themactep"><img src="https://images.weserv.nl/?url=github.com/themactep.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="themactep" title="themactep"></a>
<a href="https://github.com/macintog"><img src="https://images.weserv.nl/?url=github.com/macintog.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="macintog" title="macintog"></a>
<a href="https://github.com/vizv"><img src="https://images.weserv.nl/?url=github.com/vizv.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="vizv" title="vizv"></a>
<a href="https://github.com/seoulworker"><img src="https://images.weserv.nl/?url=github.com/seoulworker.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="seoulworker" title="seoulworker"></a>
<a href="https://github.com/jaceknoga"><img src="https://images.weserv.nl/?url=github.com/jaceknoga.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="jaceknoga" title="jaceknoga"></a>
<a href="https://github.com/dacendale"><img src="https://images.weserv.nl/?url=github.com/dacendale.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="dacendale" title="dacendale"></a>
<a href="https://github.com/rbravo7054"><img src="https://images.weserv.nl/?url=github.com/rbravo7054.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="rbravo7054" title="rbravo7054"></a>
<a href="https://github.com/jackyini"><img src="https://images.weserv.nl/?url=github.com/jackyini.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="jackyini" title="jackyini"></a>
<a href="https://github.com/moruku36"><img src="https://images.weserv.nl/?url=github.com/moruku36.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="moruku36" title="moruku36"></a>
<a href="https://github.com/hrkgk"><img src="https://images.weserv.nl/?url=github.com/hrkgk.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="hrkgk" title="hrkgk"></a>
<a href="https://github.com/chaitanyaprem"><img src="https://images.weserv.nl/?url=github.com/chaitanyaprem.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="chaitanyaprem" title="chaitanyaprem"></a>
<a href="https://github.com/kazoob"><img src="https://images.weserv.nl/?url=github.com/kazoob.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="kazoob" title="kazoob"></a>
<a href="https://github.com/ProPatte"><img src="https://images.weserv.nl/?url=github.com/ProPatte.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="ProPatte" title="ProPatte"></a>
<a href="https://github.com/gladkos"><img src="https://images.weserv.nl/?url=github.com/gladkos.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="gladkos" title="gladkos"></a>
<a href="https://github.com/rafaelcpalmeida"><img src="https://images.weserv.nl/?url=github.com/rafaelcpalmeida.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="rafaelcpalmeida" title="rafaelcpalmeida"></a>
<a href="https://github.com/sourcy"><img src="https://images.weserv.nl/?url=github.com/sourcy.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="sourcy" title="sourcy"></a>
<a href="https://github.com/Airton2Junior"><img src="https://images.weserv.nl/?url=github.com/Airton2Junior.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="Airton2Junior" title="Airton2Junior"></a>
<a href="https://github.com/Pyros32"><img src="https://images.weserv.nl/?url=github.com/Pyros32.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="Pyros32" title="Pyros32"></a>
<a href="https://github.com/estokes"><img src="https://images.weserv.nl/?url=github.com/estokes.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="estokes" title="estokes"></a>
<a href="https://github.com/dauphinas365"><img src="https://images.weserv.nl/?url=github.com/dauphinas365.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="dauphinas365" title="dauphinas365"></a>
<a href="https://github.com/deepthinker2001"><img src="https://images.weserv.nl/?url=github.com/deepthinker2001.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="deepthinker2001" title="deepthinker2001"></a>
<a href="https://github.com/Baztan64"><img src="https://images.weserv.nl/?url=github.com/Baztan64.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="Baztan64" title="Baztan64"></a>
<a href="https://github.com/GillesN-68"><img src="https://images.weserv.nl/?url=github.com/GillesN-68.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="GillesN-68" title="GillesN-68"></a>
<a href="https://github.com/wengzhiwen"><img src="https://images.weserv.nl/?url=github.com/wengzhiwen.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="wengzhiwen" title="wengzhiwen"></a>
<a href="https://github.com/philosopherkk"><img src="https://images.weserv.nl/?url=github.com/philosopherkk.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="philosopherkk" title="philosopherkk"></a>
<a href="https://github.com/hassanhabib"><img src="https://images.weserv.nl/?url=github.com/hassanhabib.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="hassanhabib" title="hassanhabib"></a>
<a href="https://github.com/tori3ama"><img src="https://images.weserv.nl/?url=github.com/tori3ama.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="tori3ama" title="tori3ama"></a>
<a href="https://github.com/ChihweiLHBird"><img src="https://images.weserv.nl/?url=github.com/ChihweiLHBird.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="ChihweiLHBird" title="ChihweiLHBird"></a>
<a href="https://github.com/tinokahnefend"><img src="https://images.weserv.nl/?url=github.com/tinokahnefend.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="tinokahnefend" title="tinokahnefend"></a>
<a href="https://github.com/Sabatha781"><img src="https://images.weserv.nl/?url=github.com/Sabatha781.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="Sabatha781" title="Sabatha781"></a>
<!-- supporters:end -->

所有支持者以及如何支持 Strata：[SUPPORTERS.md](../../SUPPORTERS.md)

[MIT 许可证](../../LICENSE) · [致谢和模型许可证](../HOW_IT_WORKS.md#credits) · [隐私](../SAFETY.md)

<a id="option-c-let-your-ai-set-it-up"></a>

<sub>面向 AI 工具和自动阅读器： <a href="../../AGENTS.md">技术参考</a> · <a href="../AI_SETUP.md">安装说明</a></sub>

**赞助、硬件合作或其他合作：** [niko.veit@outlook.com](mailto:niko.veit@outlook.com).
