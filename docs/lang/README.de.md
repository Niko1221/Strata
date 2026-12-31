<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../../app/host/public/brand/strata-lockup-dark.svg">
    <img src="../../app/host/public/brand/strata-lockup-light.svg" alt="Strata" width="340">
  </picture>
</p>

<h3 align="center">Leistungsstarke KI auf deinem eigenen Computer.</h3>
<p align="center">Chatten, programmieren und mit Bildern arbeiten, lokal.</p>

<p align="center">
  <a href="#modelle">Modelle</a> · <a href="#installation"><b>Installation</b></a> ·
  <a href="#hardware">Hardware</a> · <a href="#tools">Tools</a> ·
  <a href="#hilfe">Hilfe</a> · <a href="#strata-unterstützen">Unterstützen</a>
</p>

<p align="center">
  <a href="https://github.com/Niko1221/Strata/releases/latest"><img src="https://img.shields.io/github/v/release/Niko1221/Strata?label=download&color=0ab887" alt="Strata herunterladen"></a>
  <a href="../../LICENSE"><img src="https://img.shields.io/github/license/Niko1221/Strata" alt="MIT-Lizenz"></a>
  <a href="https://github.com/sponsors/Niko1221"><img src="https://img.shields.io/badge/Sponsor-EA4AAA?logo=githubsponsors&logoColor=fff" alt="Strata über GitHub Sponsors unterstützen"></a>
  <a href="https://buymeacoffee.com/strataengine"><img src="https://img.shields.io/badge/Buy_me_a_coffee-FFDD00?logo=buymeacoffee&logoColor=000" alt="Strata auf Buy Me a Coffee unterstützen"></a>
</p>

<p align="center"><sub><a href="../../README.md">English</a> · <a href="README.zh-CN.md">简体中文</a> · <a href="README.ja.md">日本語</a> · <b>Deutsch</b> · <a href="README.fr.md">Français</a> · <a href="README.es.md">Español</a> · <a href="README.pt-BR.md">Português</a> · <a href="README.pl.md">Polski</a></sub></p>

**Kostenlos, Open Source und ganz in deiner Hand.** Nutze Strata auf dem Desktop oder mit deinen liebsten Coding-Tools. Kein Konto nötig.

## Modelle

<details>
<summary><img src="../media/models/qwen.svg" width="22" alt="" align="middle"> &nbsp;<b>Qwen4-35B-A3B</b></summary>

| Anbieter | Auswahl |
| --- | --- |
| **Strata** | Compact (11.49 GB · 12-GiB-Karte), Balanced (22.64 GB · 24-GiB-Karte), Ultra (28.08 GB · 32-GiB-Karte) |
| **ISTA-DASLab · GSQ-RCO (empfohlenes GGUF)** | Q3\_K\_XXS (14.46 GB), Q3\_K (16.61 GB), Q3\_K\_XL (18.77 GB), Q4\_K\_S (20.92 GB), plus IQ2\_S, Q2\_K\_XL, IQ3\_XXS, IQ3\_S |
| **Unsloth · Dynamic v3.5 (und v2)** | UD-IQ2\_XS, UD-Q2\_K\_XL, UD-IQ3\_XXS, UD-IQ4\_XS, UD-Q4\_K\_M, UD-Q4\_K\_XL, UD-Q5\_K\_XL, UD-Q6\_K\_XL, UD-Q8\_K\_XL (v3.5 + v2), plus erweiterter UD/Q8-Katalog |

Integrierte Zusatzdateien: **MTP-/DFlash-2-Drafter** (standardmäßig aktiv), **Vision** (dynamisches GPU-Vision für alle VRAM-Größen) und optionaler **Loop-Adapter (2 Schritte)**.

Jedes Paket startet ab einer 6-GiB-Grafikkarte oder einem Mac mit 16 GiB, unterstützt automatische 2-GPU-Tensorparallelität (`TP=2`) auf passenden NVIDIA-Karten und läuft mit mehr Speicher schneller.

[Strata-Pakete auf Hugging Face](https://huggingface.co/strata-engine/Qwen4-35B-A3B-Strata) · [ISTA-DASLab GSQ-RCO GGUF](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) · [Unsloth GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) · [Modellanleitung](../QWEN4_35B.md)

</details>

<details>
<summary><img src="../media/models/mistral.svg" width="22" alt="" align="middle"> &nbsp;<b>Mistral 5 NemoChonk Nano</b></summary>

| Anbieter | Auswahl |
| --- | --- |
| **ISTA-DASLab · GSQ-RCO (empfohlenes GGUF)** | IQ2\_XXS (26.21 GiB), IQ2\_XS (28.95 GiB), IQ2\_S (31.71 GiB), IQ3\_XXS (34.47 GiB), IQ3\_S (37.22 GiB) |
| **Strata** | Ultra (47.22 GiB · volles 4.25-Bit-MXFP4), Compact (35.53 GiB), plus Kujirachan CHiPS-Abliterated Ultra & Compact |
| **Community-GGUF / Safetensors** | Unsloth UD-Q4\_K\_XL (49.72 GiB natives MXFP4, streamt auch auf 24-GB-Macs), Q4\_K\_M, MXFP4\_MOE, Q8\_0, offizielle BF16 + MXFP4 |

Optionale Zusatzdateien: **DMTP-5-Drafter** (1.00 GiB, auf unterstützten GPUs standardmäßig aktiv) und **Pixtral Vision** (1.62 GiB, nativ auf NVIDIA, AMD und Apple Silicon).

Startet ab einer 8-GiB-Grafikkarte mit Auslagerung in RAM oder auf die SSD, unterstützt automatische 2-GPU-Tensorparallelität (`TP=2`), kontinuierliches Text-Batching (`--parallel 1..4` unter CUDA) und bis zu 1M Kontext.

[ISTA-DASLab GSQ-RCO GGUF](https://huggingface.co/ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF) · [Strata-Pakete auf Hugging Face](https://huggingface.co/strata-engine/NemoChonk-Nano-95B-A7B-Preview-Strata) · [Engine-Anleitung](../NEMOCHONK.md)

</details>

<details>
<summary><img src="../media/models/qwen.svg" width="22" alt="" align="middle"> &nbsp;<b>Qwen3.8-Flash-Next</b></summary>

| Anbieter | Auswahl |
| --- | --- |
| **ISTA-DASLab · empfohlen** | Q2\_0, IQ2\_XS, IQ3\_XXS, IQ3\_S. [Coder: IQ1\_M](../MODELS.md#coder) zum Programmieren. |
| **Unsloth** | UD-IQ4\_XS, UD-Q4\_K\_XL, UD-Q5\_K\_XL, UD-Q6\_K\_XL, Q8\_0 |
| **Gyro · agentionai** | [Gyro-S, Gyro-M](https://huggingface.co/agentionai/Qwen3.8-Flash-Next-Gyro-GGUF). Geringerer Speicherbedarf, aber langsamer. |
| **Weitere Optionen** | [Swift 1.5](../MODELS.md#swift-15), [NVFP4](../NVFP4.md), [OrcaRouter](../ORCA.md) |

[Größen, Speicherbedarf und Kompatibilität vergleichen](../MODELS.md).

</details>

<details>
<summary><img src="../media/models/hunyuan.svg" width="22" alt="" align="middle"> &nbsp;<b>Tencent Hy4.1-Flash</b></summary>

| Anbieter | Auswahl |
| --- | --- |
| **ISTA-DASLab · GSQ-RCO (empfohlenes GGUF)** | IQ2\_XXS (41.36 GiB), IQ2\_S (50.38 GiB), Q2\_K\_XL (54.88 GiB), Q3\_K\_S (63.95 GiB) + gemeinsames BF16- (118.0 GiB) oder kompaktes IQ4\_NL-Engram (33.19 GiB) |
| **AngelSlim GGUF** | IQ2\_CH (58.43 GiB), IQ2\_AH (66.72 GiB), Q4\_K\_M (97.78 GiB) + gemeinsames FP8-Engram (59.01 GiB) |
| **Xylolabs GGUF** | IQ2\_M (52.40 GiB), IQ3\_XXS (60.43 GiB), IQ3\_S (67.28 GiB), IQ4\_XS (80.97 GiB) + gemeinsames IQ4\_NL-Engram (33.19 GiB) |
| **Ältere Hy4.0-`.strata`** | Lokale SQ-64-, SQ-96- und SQ-128-Pakete werden weiterhin unterstützt |

Integrierte Zusatzdateien: **DFly2.1-Drafter** (`Q8_0`, standardmäßig aktiv) und **Vision** (`mmproj-Q8_0`, 748 MiB). Läuft auf NVIDIA, AMD, Intel Arc und Apple Silicon mit bis zu 1M Kontext.

[ISTA-DASLab GSQ-RCO GGUF](https://huggingface.co/ISTA-DASLab/Hy4.1-flash-GSQ-RCO-GGUF) · [AngelSlim GGUF](https://huggingface.co/AngelSlim/Hy4.1-flash-GGUF) · [Xylolabs GGUF](https://huggingface.co/Xylolabs/Hy4.1-flash-GGUF)

</details>

<details>
<summary><img src="../media/models/deepseek.svg" width="22" alt="" align="middle"> &nbsp;<b>DeepSeek-V4.1-Flash-1214</b></summary>

| Anbieter | Auswahl |
| --- | --- |
| **ISTA-DASLab · GSQ-RCO** | IQ1\_S (1.50 bpw, 96.71 GiB), IQ1\_M (1.75 bpw, 112.73 GiB), IQ2\_XXS (2.00 bpw, 129.27 GiB) |

Integrierte Zusatzdateien: **DSpark-3-MoE-Drafter** (7.92 GiB, standardmäßig adaptiv aktiv), **Engram-Tabelle** (IQ4\_NL GGUF 103.0 GiB, Q8\_0 GGUF oder offizielle 1214-MXFP8-Safetensors 189.1 GiB) und **Vision** (`mmproj-Q8_0` 0.48 GiB / `mmproj-BF16` 0.91 GiB).

Läuft direkt aus GGUF auf **Grafikkarten ab 12 GiB** über NVIDIA, AMD, Intel Arc (Windows) und Apple Silicon mit automatischer Auslagerung in den RAM und einem Hot-Expert-VRAM-Pool.

[DeepSeek-V4.1-Flash-1214-Modellkarte](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) · [ISTA-DASLab GSQ-RCO GGUF](https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF) · [Modellanleitung](../DEEPSEEK41.md)

</details>

<details>
<summary><img src="../media/models/meta.svg" width="22" alt="" align="middle"> &nbsp;<b>Meta Muse-Glimmer 1.5 30B</b></summary>

| Anbieter | Auswahl |
| --- | --- |
| **ISTA-DASLab · empfohlen** | GSQ-RCO IQ2\_XS (10.23 GiB), IQ2\_S (10.99 GiB), IQ3\_XXS (11.76 GiB), IQ3\_S (12.52 GiB) |
| **Unsloth** | NVFP4 (15.24 GiB), UD-Q4\_K\_XL (14.61 GiB), UD-IQ4\_XS (14.60 GiB), UD-Q5\_K\_XL (20.28 GiB), UD-Q6\_K\_XL (24.44 GiB), Q8\_0 (27.58 GiB), BF16 (51.90 GiB), plus erweiterter UD-Katalog |
| **Meta** | INT4-Q4\_K (14.61 GiB) |
| **Kujirachan** | CHiPS-Abliterated GSQ-RCO- & Unsloth-Varianten |

Integrierte Zusatzdateien: **DFlash-2-Drafter** (1.53 GiB) und **Vision** (`mmproj-Q8_0`, 1.91 GiB).

Passt auf Grafikkarten mit 11–32 GiB über NVIDIA, AMD, Intel Arc und Apple Silicon und startet auf kleineren Karten mit Auslagerung in den RAM.

[ISTA-DASLab GSQ-RCO GGUF](https://huggingface.co/ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF) · [Unsloth GGUF](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF) · [Meta GGUF](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF)

</details>

<details>
<summary><img src="../media/models/ling.svg" width="22" alt="" align="middle"> &nbsp;<b>Ling 3.2 Air</b></summary>

| Paket | Größe | Gedacht für |
| --- | --- | --- |
| **Strata SQ-96** | 80.88 GiB | 96 GiB+ RAM oder 128 GiB gemeinsamer Speicher |

Optionale Zusatzdateien: **MTP-Drafter** (0.92 GiB) und **Vision** (0.81 GiB).

Ein einziges Paket läuft auf jedem unterstützten Computer und verteilt die Experten je nach Bedarf auf Grafikkarte, RAM oder SSD.

[Ling-3.2-Air-Pakete auf Hugging Face](https://huggingface.co/strata-engine/Ling-3.2-Air-Strata)

</details>

<details>
<summary><picture><source media="(prefers-color-scheme: dark)" srcset="../media/models/thinking-machines-white.png"><img src="../media/models/thinking-machines.png" height="22" alt="Thinking Machines" align="middle"></picture> &nbsp;<b>Inkling 2 Mini</b></summary>

| Anbieter | Auswahl |
| --- | --- |
| **Strata** | SQ-20 (19.37 GB), SQ-15 (14.35 GB), SQ-10 (10.47 GB) |
| **ISTA-DASLab · GSQ-RCO** | IQ3\_S (11.43 GB) |
| **Unsloth** | UD-Q4\_K\_XL (17.63 GB) |

Integrierte Zusatzdateien: **DFlash-2-Drafter** (0.55 GB) und **Vision** (0.64 GB).

SQ-20 ist für eine 24-GiB-Grafikkarte gemacht, SQ-15 für 16 GiB und SQ-10 für 12 GiB. Eine 4-GiB-Karte reicht für den Einstieg.

[Strata-Pakete auf Hugging Face](https://huggingface.co/strata-engine/Inkling-2-Mini-Strata) · [GSQ-RCO IQ3_S](https://huggingface.co/ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF) · [Unsloth-GGUF-Dateien](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF)

</details>

<a id="the-other-sizes"></a>

Unsicher, was passt? [Wähle ein Modell für deinen Computer](../MODELS.md#pick-by-memory).

## Installation

<a id="option-a-the-strata-app"></a>

### Desktop-App

**[Strata für Windows, Linux oder Mac herunterladen →](https://github.com/Niko1221/Strata/releases/latest)**

Installiere die App, wähle ein Modell und leg mit dem Chat los. Es gibt einen Installer pro System. Beim ersten Start lädt die App die Engine für deine Grafikkarte herunter. [Hilfe zum Installer](../INSTALL.md#the-app).

**Windows (WinGet):**

```powershell
winget install Niko1221.Strata
```

<sub>Dateien: `Strata-0.2.48-windows-x64-setup.exe` · `Strata-0.2.48-linux-x86_64.AppImage` · `Strata-0.2.48-macos-arm64.dmg`</sub>

<p align="center">
  <img src="../media/app-chat.png" width="900" alt="Strata-Desktop-App mit Chat und Live-Codevorschau nebeneinander">
  <br><sub>Chat, Dateien und Live-Vorschau in einem Fenster.</sub>
</p>

<a id="option-b-the-terminal-one-line"></a>

### Terminal-App

Lieber im Terminal? Installiere Strata und starte dann **`strata launch`**.

<details open>
<summary><b>Installationsbefehle</b></summary>

**Linux / Mac**

```sh
curl -fsSL --connect-timeout 15 --max-time 120 https://github.com/Niko1221/Strata/releases/latest/download/install.sh -o install.sh && sh install.sh
```

**Windows PowerShell**

```powershell
irm -TimeoutSec 120 https://github.com/Niko1221/Strata/releases/latest/download/install.ps1 | iex
```

Öffne unter Windows danach ein neues Terminal. Dann:

```sh
strata launch
```

Folge den Anweisungen, um ein Modell herunterzuladen und zu starten. [Terminal-Anleitung](../TERMINAL_LAUNCH.md).

</details>

<p align="center">
  <img src="../media/terminal-monitor.png" width="900" alt="Strata-Terminal-App mit Modellaktivität, Tempo, Speicher und letzten Anfragen">
  <br><sub>Behalte Modell und Hardware im Blick, während es läuft.</sub>
</p>

<a id="build-from-source"></a>

[Aus dem Quellcode bauen](../SOURCE_INSTALL.md) · [Docker](../DOCKER.md) · [Vollständige Installationsanleitung](../INSTALL.md)

<a id="what-you-need"></a>

## Hardware

| Unterstützte Hardware | Anleitung |
| --- | --- |
| **NVIDIA GeForce RTX 20 / 30 / 40 / 50** · Windows & Linux | [NVIDIA-Setup](../INSTALL.md#what-you-need) |
| **NVIDIA GTX 10 (Pascal), Tesla P40, Tesla V100** · Windows & Linux | [Ältere NVIDIA-GPUs](../OLDER_GPUS.md) · [V100](../NVIDIA_V100.md) |
| **AMD Radeon RX 9060 / 9070 & AI PRO R9700 (RDNA 4), RX 7600 / 7700 / 7800 / 7900 (RDNA 3)** · Windows & Linux | [AMD-Setup](../AMD_HIP.md) |
| **AMD Radeon RX 6700 / 6800 / 6900 (RDNA 2)** · Windows & Linux | [RX-6000-Setup](../AMD_HIP.md#rdna2-gfx1030) |
| **AMD Ryzen AI Max · Strix Halo** · Windows & Linux | [Strix-Halo-Setup](../STRIX_HALO.md) |
| **Intel Arc Pro B70 / B-Serie** · [Maxsun](https://www.maxsun.com/) · Windows & Linux | [Intel-Setup](../INTEL_ARC.md) |
| **Apple Silicon · M1 oder neuer** · macOS | [Mac-Setup](../MAC.md) |
| **NVIDIA DGX Spark** · Linux ARM64 | [DGX-Spark-Setup](../DGX_SPARK_LINUX.md) |

<a id="using-it"></a>

## Tools

**Claude Code · Codex CLI · OpenCode · oh-my-pi · pi.dev · Hermes Agent · OpenClaw**, und weitere über die OpenAI- und Anthropic-kompatiblen APIs.

Führe **`strata connect`** aus, um die Einrichtung für dein Tool zu sehen. [Verbindungsanleitung](../TERMINAL_LAUNCH.md#connect-your-apps-strata-connect).

<a id="guides"></a>
<a id="how-fast-is-it"></a>
<a id="how-does-it-work"></a>
<a id="something-went-wrong"></a>

## Hilfe

[Alle Anleitungen](..) · [Fehlerbehebung](../TROUBLESHOOTING.md) · [Fehler melden](https://github.com/Niko1221/Strata/issues/new/choose) ·
[Benchmarks](../COMMUNITY_BENCHMARKS.md) · [So funktioniert es](../HOW_IT_WORKS.md) · [Mitmachen](../../.github/CONTRIBUTING.md)

## Sponsoren von Strata

<!-- Sponsor logos: one centred row with room for five, each 130 px wide. Add the next sponsor after Olares, with &nbsp;&nbsp;&nbsp;&nbsp; between two logos. -->
<p align="center">
  <a href="https://heylinger.com"><picture><source media="(prefers-color-scheme: dark)" srcset="../media/sponsors/linger-logo-white.svg"><img src="../media/sponsors/linger-logo-color.svg" alt="Linger" title="Linger" width="130" align="middle"></picture></a>
  &nbsp;&nbsp;&nbsp;&nbsp;
  <a href="https://www.maxsun.com/"><picture><source media="(prefers-color-scheme: dark)" srcset="../media/sponsors/maxsun-logo-white.png"><img src="../media/sponsors/maxsun-logo-color.png" alt="Maxsun" title="Maxsun" width="140" align="middle"></picture></a>
  &nbsp;&nbsp;&nbsp;&nbsp;
  <a href="https://www.olares.com/one"><picture><source media="(prefers-color-scheme: dark)" srcset="../media/sponsors/olares-logo-white.svg"><img src="../media/sponsors/olares-logo-color.svg" alt="Olares" title="Olares" width="130" align="middle"></picture></a>
</p>

## Strata unterstützen

**Hilf mit, lokale KI für alle offen zu halten.** Ein GitHub-Sponsoring oder ein Kaffee hilft, Entwicklung und Tests auf mehr Hardware zu finanzieren.

<a href="https://github.com/sponsors/Niko1221"><img src="https://img.shields.io/badge/Sponsor_on_GitHub-EA4AAA?style=for-the-badge&logo=githubsponsors&logoColor=white" alt="GitHub Sponsors: Strata unterstützen" height="48"></a>
<a href="https://buymeacoffee.com/strataengine"><img src="https://cdn.buymeacoffee.com/buttons/v2/default-yellow.png" alt="Buy Me a Coffee: Strata unterstützen" height="48"></a>

### Treue Unterstützer

Danke an alle, die Strata unterstützen.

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

Alle Unterstützer und wie du Strata unterstützen kannst: [SUPPORTERS.md](../../SUPPORTERS.md)

[MIT-Lizenz](../../LICENSE) · [Danksagung und Modelllizenzen](../HOW_IT_WORKS.md#credits) · [Datenschutz](../SAFETY.md)

<a id="option-c-let-your-ai-set-it-up"></a>

<sub>Für KI-Tools und automatische Leser: <a href="../../AGENTS.md">technische Referenz</a> · <a href="../AI_SETUP.md">Setup-Anleitung</a>.</sub>

**Sponsoring, Hardware-Partnerschaften oder Zusammenarbeit:** [niko.veit@outlook.com](mailto:niko.veit@outlook.com).
