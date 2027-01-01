<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../../app/host/public/brand/strata-lockup-dark.svg">
    <img src="../../app/host/public/brand/strata-lockup-light.svg" alt="Strata" width="340">
  </picture>
</p>

<h3 align="center">IA potente en tu propio ordenador.</h3>
<p align="center">Chatea, programa y trabaja con imágenes, en local.</p>

<p align="center">
  <a href="#modelos">Modelos</a> · <a href="#instalación"><b>Instalación</b></a> ·
  <a href="#hardware">Hardware</a> · <a href="#herramientas">Herramientas</a> ·
  <a href="#ayuda">Ayuda</a> · <a href="#apoya-strata">Apoyar</a>
</p>

<p align="center">
  <a href="https://github.com/Niko1221/Strata/releases/latest"><img src="https://img.shields.io/github/v/release/Niko1221/Strata?label=download&color=0ab887" alt="Descargar Strata"></a>
  <a href="../../LICENSE"><img src="https://img.shields.io/github/license/Niko1221/Strata" alt="Licencia MIT"></a>
  <a href="https://github.com/sponsors/Niko1221"><img src="https://img.shields.io/badge/Sponsor-EA4AAA?logo=githubsponsors&logoColor=fff" alt="Patrocina Strata en GitHub Sponsors"></a>
  <a href="https://buymeacoffee.com/strataengine"><img src="https://img.shields.io/badge/Buy_me_a_coffee-FFDD00?logo=buymeacoffee&logoColor=000" alt="Apoya Strata en Buy Me a Coffee"></a>
</p>

<p align="center"><sub><a href="../../README.md">English</a> · <a href="README.zh-CN.md">简体中文</a> · <a href="README.ja.md">日本語</a> · <a href="README.de.md">Deutsch</a> · <a href="README.fr.md">Français</a> · <b>Español</b> · <a href="README.pt-BR.md">Português</a> · <a href="README.pl.md">Polski</a></sub></p>

**Gratis, de código abierto y tuyo para ejecutar.** Usa Strata en tu escritorio o con tus herramientas de programación favoritas. No necesitas cuenta.

## Modelos

<details>
<summary><img src="../media/models/qwen.svg" width="22" alt="" align="middle"> &nbsp;<b>Qwen4-35B-A3B</b></summary>

| Proveedor | Opciones |
| --- | --- |
| **Strata** | Compact (11.49 GB · tarjeta 12 GiB), Balanced (22.64 GB · tarjeta 24 GiB), Ultra (28.08 GB · tarjeta 32 GiB) |
| **ISTA-DASLab · GSQ-RCO (GGUF recomendado)** | Q3\_K\_XXS (14.46 GB), Q3\_K (16.61 GB), Q3\_K\_XL (18.77 GB), Q4\_K\_S (20.92 GB), más IQ2\_S, Q2\_K\_XL, IQ3\_XXS, IQ3\_S |
| **Unsloth · Dynamic v3.5 (y v2)** | UD-IQ2\_XS, UD-Q2\_K\_XL, UD-IQ3\_XXS, UD-IQ4\_XS, UD-Q4\_K\_M, UD-Q4\_K\_XL, UD-Q5\_K\_XL, UD-Q6\_K\_XL, UD-Q8\_K\_XL (v3.5 + v2), más catálogo ampliado UD/Q8 |

Archivos integrados: **borrador MTP / DFlash-2** (activado por defecto), **Vision** (visión GPU elástica dinámica en todos los tamaños de VRAM) y adaptador opcional **Loop (2 pasos)**.

Todos los paquetes arrancan con una tarjeta gráfica de 6 GiB o un Mac con 16 GiB, admiten paralelismo de tensores automático en 2 GPU (`TP=2`) en tarjetas NVIDIA emparejadas y funcionan más rápido con más memoria.

[Paquetes de Strata en Hugging Face](https://huggingface.co/strata-engine/Qwen4-35B-A3B-Strata) · [ISTA-DASLab GSQ-RCO GGUF](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) · [Unsloth GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) · [Guía del modelo](../QWEN4_35B.md)

</details>

<details>
<summary><img src="../media/models/mistral.svg" width="22" alt="" align="middle"> &nbsp;<b>Mistral 5 NemoChonk Nano</b></summary>

| Proveedor | Opciones |
| --- | --- |
| **ISTA-DASLab · GSQ-RCO (GGUF recomendado)** | IQ2\_XXS (26.21 GiB), IQ2\_XS (28.95 GiB), IQ2\_S (31.71 GiB), IQ3\_XXS (34.47 GiB), IQ3\_S (37.22 GiB) |
| **Strata** | Ultra (47.22 GiB · MXFP4 completo de 4.25 bits), Compact (35.53 GiB), más Kujirachan CHiPS-Abliterated Ultra y Compact |
| **GGUF / Safetensors de la comunidad** | Unsloth UD-Q4\_K\_XL (49.72 GiB MXFP4 nativo, funciona en streaming incluso en Mac de 24 GB), Q4\_K\_M, MXFP4\_MOE, Q8\_0, BF16 + MXFP4 oficiales |

Archivos opcionales: **borrador DMTP-5** (1.00 GiB, activado por defecto en GPUs compatibles) y **Pixtral Vision** (1.62 GiB, GPU nativa en NVIDIA, AMD y Apple Silicon).

Arranca desde una tarjeta gráfica de 8 GiB con desbordamiento a RAM o SSD, admite paralelismo de tensores automático en 2 GPU (`TP=2`), procesamiento por lotes continuo (`--parallel 1..4` en CUDA) y hasta 1M de contexto.

[ISTA-DASLab GSQ-RCO GGUF](https://huggingface.co/ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF) · [Paquetes de Strata en Hugging Face](https://huggingface.co/strata-engine/NemoChonk-Nano-95B-A7B-Preview-Strata) · [Guía del motor](../NEMOCHONK.md)

</details>

<details>
<summary><img src="../media/models/qwen.svg" width="22" alt="" align="middle"> &nbsp;<b>Qwen3.8-Flash-Next</b></summary>

| Proveedor | Opciones |
| --- | --- |
| **ISTA-DASLab · recomendado** | Q2\_0, IQ2\_XS, IQ3\_XXS, IQ3\_S. [Coder: IQ1\_M](../MODELS.md#coder) para programar. |
| **Unsloth** | UD-IQ4\_XS, UD-Q4\_K\_XL, UD-Q5\_K\_XL, UD-Q6\_K\_XL, Q8\_0 |
| **Gyro · agentionai** | [Gyro-S, Gyro-M](https://huggingface.co/agentionai/Qwen3.8-Flash-Next-Gyro-GGUF). Usa menos memoria, pero es más lento. |
| **Otras opciones** | [Swift 1.5](../MODELS.md#swift-15), [NVFP4](../NVFP4.md), [OrcaRouter](../ORCA.md) |

[Compara tamaños, necesidades de memoria y compatibilidad](../MODELS.md).

</details>

<details>
<summary><img src="../media/models/hunyuan.svg" width="22" alt="" align="middle"> &nbsp;<b>Tencent Hy4.1-Flash</b></summary>

| Proveedor | Opciones |
| --- | --- |
| **ISTA-DASLab · GSQ-RCO (GGUF recomendado)** | IQ2\_XXS (41.36 GiB), IQ2\_S (50.38 GiB), Q2\_K\_XL (54.88 GiB), Q3\_K\_S (63.95 GiB) + Engram BF16 compartido (118.0 GiB) o IQ4\_NL compacto (33.19 GiB) |
| **AngelSlim GGUF** | IQ2\_CH (58.43 GiB), IQ2\_AH (66.72 GiB), Q4\_K\_M (97.78 GiB) + Engram FP8 compartido (59.01 GiB) |
| **Xylolabs GGUF** | IQ2\_M (52.40 GiB), IQ3\_XXS (60.43 GiB), IQ3\_S (67.28 GiB), IQ4\_XS (80.97 GiB) + Engram IQ4\_NL compartido (33.19 GiB) |
| **Hy4.0 `.strata` heredados** | Los paquetes locales SQ-64, SQ-96 y SQ-128 siguen siendo compatibles |

Archivos integrados: **borrador DFly2.1** (`Q8_0`, activado por defecto) y **Vision** (`mmproj-Q8_0`, 748 MiB). Funciona en NVIDIA, AMD, Intel Arc y Apple Silicon con hasta 1M de contexto.

[ISTA-DASLab GSQ-RCO GGUF](https://huggingface.co/ISTA-DASLab/Hy4.1-flash-GSQ-RCO-GGUF) · [AngelSlim GGUF](https://huggingface.co/AngelSlim/Hy4.1-flash-GGUF) · [Xylolabs GGUF](https://huggingface.co/Xylolabs/Hy4.1-flash-GGUF)

</details>

<details>
<summary><img src="../media/models/deepseek.svg" width="22" alt="" align="middle"> &nbsp;<b>DeepSeek-V4.1-Flash-1214</b></summary>

| Proveedor | Opciones |
| --- | --- |
| **ISTA-DASLab · GSQ-RCO** | IQ1\_S (1.50 bpw, 96.71 GiB), IQ1\_M (1.75 bpw, 112.73 GiB), IQ2\_XXS (2.00 bpw, 129.27 GiB) |

Archivos integrados: **borrador MoE DSpark-3** (7.92 GiB, activado de forma adaptativa por defecto), **tabla Engram** (IQ4\_NL GGUF 103.0 GiB, Q8\_0 GGUF o safetensors MXFP8 oficiales 1214 de 189.1 GiB) y **Vision** (`mmproj-Q8_0` 0.48 GiB / `mmproj-BF16` 0.91 GiB).

Se ejecuta directamente desde GGUF en **tarjetas gráficas de 12 GiB o más** en NVIDIA, AMD, Intel Arc (Windows) y Apple Silicon con desbordamiento automático a RAM y un pool de expertos calientes en VRAM.

[Ficha del modelo DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) · [ISTA-DASLab GSQ-RCO GGUF](https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF) · [Guía del modelo](../DEEPSEEK41.md)

</details>

<details>
<summary><img src="../media/models/meta.svg" width="22" alt="" align="middle"> &nbsp;<b>Meta Muse-Glimmer 1.5 30B</b></summary>

| Proveedor | Opciones |
| --- | --- |
| **ISTA-DASLab · recomendado** | GSQ-RCO IQ2\_XS (10.23 GiB), IQ2\_S (10.99 GiB), IQ3\_XXS (11.76 GiB), IQ3\_S (12.52 GiB) |
| **Unsloth** | NVFP4 (15.24 GiB), UD-Q4\_K\_XL (14.61 GiB), UD-IQ4\_XS (14.60 GiB), UD-Q5\_K\_XL (20.28 GiB), UD-Q6\_K\_XL (24.44 GiB), Q8\_0 (27.58 GiB), BF16 (51.90 GiB), más catálogo ampliado UD |
| **Meta** | INT4-Q4\_K (14.61 GiB) |
| **Kujirachan** | Variantes CHiPS-Abliterated GSQ-RCO y Unsloth |

Archivos integrados: **borrador DFlash-2** (1.53 GiB) y **Vision** (`mmproj-Q8_0`, 1.91 GiB).

Encaja en tarjetas gráficas de 11–32 GiB en NVIDIA, AMD, Intel Arc y Apple Silicon, y arranca en tarjetas más pequeñas con desbordamiento a RAM.

[ISTA-DASLab GSQ-RCO GGUF](https://huggingface.co/ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF) · [Unsloth GGUF](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF) · [Meta GGUF](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF)

</details>

<details>
<summary><img src="../media/models/ling.svg" width="22" alt="" align="middle"> &nbsp;<b>Ling 3.2 Air</b></summary>

| Paquete | Tamaño | Pensado para |
| --- | --- | --- |
| **Strata SQ-96** | 80.88 GiB | 96 GiB+ de RAM o 128 GiB de memoria unificada |

Archivos opcionales: **borrador MTP** (0.92 GiB) y **Vision** (0.81 GiB).

Un solo paquete funciona en cualquier ordenador compatible, repartiendo los expertos entre la tarjeta gráfica, la RAM o el SSD según haga falta.

[Paquetes de Ling-3.2-Air en Hugging Face](https://huggingface.co/strata-engine/Ling-3.2-Air-Strata)

</details>

<details>
<summary><picture><source media="(prefers-color-scheme: dark)" srcset="../media/models/thinking-machines-white.png"><img src="../media/models/thinking-machines.png" height="22" alt="Thinking Machines" align="middle"></picture> &nbsp;<b>Inkling 2 Mini</b></summary>

| Proveedor | Opciones |
| --- | --- |
| **Strata** | SQ-20 (19.37 GB), SQ-15 (14.35 GB), SQ-10 (10.47 GB) |
| **ISTA-DASLab · GSQ-RCO** | IQ3\_S (11.43 GB) |
| **Unsloth** | UD-Q4\_K\_XL (17.63 GB) |

Archivos integrados: **borrador DFlash-2** (0.55 GB) y **Vision** (0.64 GB).

SQ-20 está pensado para una tarjeta gráfica de 24 GiB, SQ-15 para 16 GiB y SQ-10 para 12 GiB. Con una tarjeta de 4 GiB basta para empezar.

[Paquetes de Strata en Hugging Face](https://huggingface.co/strata-engine/Inkling-2-Mini-Strata) · [GSQ-RCO IQ3_S](https://huggingface.co/ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF) · [Archivos GGUF de Unsloth](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF)

</details>

<a id="the-other-sizes"></a>

¿No sabes qué cabe? [Elige un modelo para tu ordenador](../MODELS.md#pick-by-memory).

## Instalación

<a id="option-a-the-strata-app"></a>

### Aplicación de escritorio

**[Descargar Strata para Windows, Linux o Mac →](https://github.com/Niko1221/Strata/releases/latest)**

Instala la aplicación, elige un modelo y empieza a chatear. Hay un instalador por sistema. En el primer arranque, la aplicación descarga el motor para tu tarjeta gráfica. [Ayuda con el instalador](../INSTALL.md#the-app).

**Windows (WinGet):**

```powershell
winget install Niko1221.Strata
```

<sub>Archivos: `Strata-0.2.48-windows-x64-setup.exe` · `Strata-0.2.48-linux-x86_64.AppImage` · `Strata-0.2.48-macos-arm64.dmg`</sub>

<p align="center">
  <img src="../media/app-chat.png" width="900" alt="Aplicación de escritorio de Strata con un chat y una vista previa del código en vivo, una junto a otra">
  <br><sub>Chat, archivos y vista previa en vivo en una sola ventana.</sub>
</p>

<a id="option-b-the-terminal-one-line"></a>

### Aplicación de Terminal

¿Prefieres la terminal? Instala Strata y ejecuta **`strata launch`**.

<details open>
<summary><b>Comandos de instalación</b></summary>

**Linux / Mac**

```sh
curl -fsSL --connect-timeout 15 --max-time 120 https://github.com/Niko1221/Strata/releases/latest/download/install.sh -o install.sh && sh install.sh
```

**Windows PowerShell**

```powershell
irm -TimeoutSec 120 https://github.com/Niko1221/Strata/releases/latest/download/install.ps1 | iex
```

En Windows, abre una terminal nueva después. Luego:

```sh
strata launch
```

Sigue las indicaciones para descargar e iniciar un modelo. [Guía del Terminal](../TERMINAL_LAUNCH.md).

</details>

<p align="center">
  <img src="../media/terminal-monitor.png" width="900" alt="Aplicación de Terminal de Strata con la actividad del modelo, la velocidad, la memoria y las peticiones recientes">
  <br><sub>Observa tu modelo y tu hardware mientras se ejecuta.</sub>
</p>

<a id="build-from-source"></a>

[Compilar desde el código fuente](../SOURCE_INSTALL.md) · [Docker](../DOCKER.md) · [Guía de instalación completa](../INSTALL.md)

<a id="what-you-need"></a>

## Hardware

| Hardware compatible | Guía |
| --- | --- |
| **NVIDIA GeForce RTX 20 / 30 / 40 / 50** · Windows y Linux | [Instalación en NVIDIA](../INSTALL.md#what-you-need) |
| **NVIDIA GTX 10 (Pascal), Tesla P40, Tesla V100** · Windows y Linux | [GPUs NVIDIA anteriores](../OLDER_GPUS.md) · [V100](../NVIDIA_V100.md) |
| **AMD Radeon RX 9060 / 9070 y AI PRO R9700 (RDNA 4), RX 7600 / 7700 / 7800 / 7900 (RDNA 3)** · Windows y Linux | [Instalación en AMD](../AMD_HIP.md) |
| **AMD Radeon RX 6700 / 6800 / 6900 (RDNA 2)** · Windows y Linux | [Instalación en RX 6000](../AMD_HIP.md#rdna2-gfx1030) |
| **AMD Ryzen AI Max · Strix Halo** · Windows y Linux | [Instalación en Strix Halo](../STRIX_HALO.md) |
| **Intel Arc Pro B70 / Serie B** · [Maxsun](https://www.maxsun.com/) · Windows y Linux | [Instalación en Intel](../INTEL_ARC.md) |
| **Apple Silicon · M1 o posterior** · macOS | [Instalación en Mac](../MAC.md) |
| **NVIDIA DGX Spark** · Linux ARM64 | [Instalación en DGX Spark](../DGX_SPARK_LINUX.md) |

<a id="using-it"></a>

## Herramientas

**Claude Code · Codex CLI · OpenCode · oh-my-pi · pi.dev · Hermes Agent · OpenClaw**, y más, mediante las API compatibles con OpenAI y Anthropic.

Ejecuta **`strata connect`** para ver las instrucciones de tu herramienta. [Guía de conexión](../TERMINAL_LAUNCH.md#connect-your-apps-strata-connect).

<a id="guides"></a>
<a id="how-fast-is-it"></a>
<a id="how-does-it-work"></a>
<a id="something-went-wrong"></a>

## Ayuda

[Todas las guías](..) · [Solución de problemas](../TROUBLESHOOTING.md) · [Informar de un error](https://github.com/Niko1221/Strata/issues/new/choose) ·
[Benchmarks](../COMMUNITY_BENCHMARKS.md) · [Cómo funciona](../HOW_IT_WORKS.md) · [Contribuir](../../.github/CONTRIBUTING.md)

## Patrocinadores de Strata

<!-- Sponsor logos: one centred row with room for five, each 130 px wide. Add the next sponsor after Olares, with &nbsp;&nbsp;&nbsp;&nbsp; between two logos. -->
<p align="center">
  <a href="https://heylinger.com"><picture><source media="(prefers-color-scheme: dark)" srcset="../media/sponsors/linger-logo-white.svg"><img src="../media/sponsors/linger-logo-color.svg" alt="Linger" title="Linger" width="130" align="middle"></picture></a>
  &nbsp;&nbsp;&nbsp;&nbsp;
  <a href="https://www.maxsun.com/"><picture><source media="(prefers-color-scheme: dark)" srcset="../media/sponsors/maxsun-logo-white.png"><img src="../media/sponsors/maxsun-logo-color.png" alt="Maxsun" title="Maxsun" width="140" align="middle"></picture></a>
  &nbsp;&nbsp;&nbsp;&nbsp;
  <a href="https://www.olares.com/one"><picture><source media="(prefers-color-scheme: dark)" srcset="../media/sponsors/olares-logo-white.svg"><img src="../media/sponsors/olares-logo-color.svg" alt="Olares" title="Olares" width="130" align="middle"></picture></a>
</p>

## Apoya Strata

**Ayuda a mantener la IA local abierta a todos.** Un patrocinio en GitHub o un café ayuda a financiar el desarrollo y las pruebas en más hardware.

<a href="https://github.com/sponsors/Niko1221"><img src="https://img.shields.io/badge/Sponsor_on_GitHub-EA4AAA?style=for-the-badge&logo=githubsponsors&logoColor=white" alt="GitHub Sponsors: patrocina Strata" height="48"></a>
<a href="https://buymeacoffee.com/strataengine"><img src="https://cdn.buymeacoffee.com/buttons/v2/default-yellow.png" alt="Buy Me a Coffee: apoya Strata" height="48"></a>

### Apoyos fieles

Gracias a todas las personas que apoyan Strata.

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

Todas las personas que apoyan Strata y cómo apoyar el proyecto: [SUPPORTERS.md](../../SUPPORTERS.md)

[Licencia MIT](../../LICENSE) · [Créditos y licencias de los modelos](../HOW_IT_WORKS.md#credits) · [Privacidad](../SAFETY.md)

<a id="option-c-let-your-ai-set-it-up"></a>

<sub>Para herramientas de IA y lectores automáticos: <a href="../../AGENTS.md">referencia técnica</a> · <a href="../AI_SETUP.md">instrucciones de instalación</a>.</sub>

**Patrocinios, alianzas de hardware o colaboraciones:** [niko.veit@outlook.com](mailto:niko.veit@outlook.com).
