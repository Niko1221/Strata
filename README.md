<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="app/host/public/brand/strata-lockup-dark.svg">
    <img src="app/host/public/brand/strata-lockup-light.svg" alt="Strata" width="340">
  </picture>
</p>

<h3 align="center">Run powerful AI on your own computer.</h3>
<p align="center">Chat, code and work with images, locally.</p>

<p align="center">
  <a href="#models">Models</a> · <a href="#install"><b>Install</b></a> ·
  <a href="#hardware">Hardware</a> · <a href="#tools">Tools</a> ·
  <a href="#help">Help</a> · <a href="#support-strata">Support</a>
</p>

<p align="center">
  <a href="https://github.com/Niko1221/Strata/releases/latest"><img src="https://img.shields.io/github/v/release/Niko1221/Strata?label=download&color=0ab887" alt="Download Strata"></a>
  <a href="LICENSE"><img src="https://img.shields.io/github/license/Niko1221/Strata" alt="MIT license"></a>
  <a href="https://github.com/sponsors/Niko1221"><img src="https://img.shields.io/badge/Sponsor-EA4AAA?logo=githubsponsors&logoColor=fff" alt="Sponsor Strata on GitHub Sponsors"></a>
  <a href="https://buymeacoffee.com/strataengine"><img src="https://img.shields.io/badge/Buy_me_a_coffee-FFDD00?logo=buymeacoffee&logoColor=000" alt="Support Strata on Buy Me a Coffee"></a>
</p>

<p align="center"><sub><b>English</b> · <a href="docs/lang/README.zh-CN.md">简体中文</a> · <a href="docs/lang/README.ja.md">日本語</a> · <a href="docs/lang/README.de.md">Deutsch</a> · <a href="docs/lang/README.fr.md">Français</a> · <a href="docs/lang/README.es.md">Español</a> · <a href="docs/lang/README.pt-BR.md">Português</a> · <a href="docs/lang/README.pl.md">Polski</a></sub></p>

**Free, open source, and yours to run.** Use Strata on your desktop or with your favorite coding tools. No account needed.

## Jetson AGX Thor (`sm_110`) vs DGX Spark (`sm_121`)

Same model, same settings - **Qwen3.8-Flash-Next IQ3_S**, fresh 4K / 16K / 32K prompts, T=0, 256-token answers,
medians of 4 samples a cell. Spark is upstream's own Spark page numbers (0.2.7.1 engine); Thor is this machine
(0.2.27-integrated engine built here, 122 GiB unified memory, driver 580.00, CUDA 13.0, MAXN).

| | DGX Spark | Jetson AGX Thor | Thor / Spark |
| --- | ---: | ---: | ---: |
| prompt tok/s (4K / 16K / 32K) | 1,296 / 1,680 / 1,735 | 921 / 1,138 / 1,000 | 0.71 / 0.68 / 0.58 |
| decode tok/s (4K / 16K / 32K) | 45.5 / 46.5 / 46.5 | 37.6 / 37.5 / 38.0 | 0.83 / 0.81 / 0.82 |

![Jetson AGX Thor versus DGX Spark](docs/images/thor-vs-spark.png)

Time to first token on the Thor (context 32768, four slots) - upstream's Spark figures come from a tool that
records no TTFT, so the Spark side of this row was not measured, not guessed:

| model | TTFT short | TTFT 4K | TTFT 16K |
| --- | ---: | ---: | ---: |
| Qwen3.6-35B-A3B UD-Q4_K_XL (`0.1.75.2`) | 0.41 s | 2.52 s | 11.5 s |
| Qwen4-35B-A3B `Compact` (`.strata`, `0.1.75.2`) | 0.41 s | 4.43 s | 18.8 s |
| Qwen3.8-Flash-Next IQ3_S | 0.96 s | 5.37 s | 16.4 s |
| Inkling-2-Mini SQ-20 (`.strata`) | 0.40 s | 4.10 s | 16.4 s¹ |
| Hy4-Flash SQ-64 (`.strata`, serial) | 0.62 s | 10.5 s² | 41.8 s² |

¹ the suite's 16K cell is not trustworthy on Inkling-2-Mini (the completion returns `truncated` and no prompt-token
count comes back); the 16.4 s here is that same cell's own TTFT, which the tool does report.
² `strata-hy4` refuses `standard-v1`'s fixed `reasoning_effort=max` with HTTP 400; 4K (~3,349 tok, 10.43–10.54 s) and
16K (~13,609 tok, 41.75–41.83 s) TTFT were measured separately with `tools/thor/hy4_long_prompt_probe.py`
(`reasoning_effort=no_think`, serial, 3 repeats).

What this fork adds for the Thor: `sm_110` machine code next to `sm_121`, the `580.00` driver floor L4T R38
actually reports, the CPU-pool and unified-memory fixes the SoC needs, and arm64 builds of the shape engines
(`strata-hy4`, `strata-q4-lite`, `strata-inkling`). Upstream: issue
[#4559](https://github.com/Niko1221/Strata/issues/4559), PR [#5592](https://github.com/Niko1221/Strata/pull/5592);
raw data in [`2026-12-05`](docs/bench-results/2026-12-05-community-jetson-thor-sm110-0227/README.md),
[`2026-12-06` context sweep](docs/bench-results/2026-12-06-community-jetson-thor-sm110-ctx/README.md), and
[`2026-12-07` real long-prompt scaling (4K..248K)](docs/bench-results/2026-12-07-community-jetson-thor-sm110-longprompt/README.md)
([figure](docs/images/thor-long-prompt-256k.png): Qwen4 Compact holds `43.4 tok/s` decode at 216K prompt tokens
vs `19.5 tok/s` for Hy4-Flash and `2.2 tok/s` for Qwen3.6), and
[`2026-12-08` acceleration A/B](docs/bench-results/2026-12-08-community-jetson-thor-sm110-accel/README.md)
([decode](docs/images/thor-accel-decode.png), [long-prompt](docs/images/thor-accel-longprompt.png): Qwen4 `--spec 0`
beats MTP by +23% prefill at 216K and +7% decode in `standard-v1`; Inkling DFlash 2 costs −13% single-stream);
machine guide in [docs/JETSON_THOR.md](docs/JETSON_THOR.md). Packages on release
[`v0.2.28-sor`](https://github.com/DobricLilujun/Strata/releases/tag/v0.2.28-sor).

## Models

We recommend **ISTA-DASLab first**, then **Unsloth** and other providers, where a compatible model fits.

<details>
<summary><img src="docs/media/models/qwen.svg" width="22" alt="" align="middle"> &nbsp;<b>Qwen4-35B-A3B</b></summary>

| Pack | Size | Made for |
| --- | --- | --- |
| **Strata Compact** | 11.49 GB | 12 GiB graphics card |
| **Strata Balanced** | 22.64 GB | 24 GiB graphics card |
| **Strata Ultra** | 28.08 GB | 32 GiB graphics card |

**Unsloth:** UD-Q4_K_XL, UD-IQ4_XS, UD-IQ3_XXS.

Every pack starts on a 6 GiB graphics card or a Mac with 16 GiB, and runs faster with more memory.

[Strata packs on Hugging Face](https://huggingface.co/strata-engine/Qwen4-35B-A3B-Strata)

</details>

<details>
<summary><img src="docs/media/models/qwen.svg" width="22" alt="" align="middle"> &nbsp;<b>Qwen3.8-Flash-Next</b></summary>

| Provider | Choices |
| --- | --- |
| **ISTA-DASLab · recommended** | Q2\_0, IQ2\_XS, IQ3\_XXS, IQ3\_S. [Coder: IQ1\_M](docs/MODELS.md#coder) for coding. |
| **Unsloth** | UD-IQ4\_XS, UD-Q4\_K\_XL, UD-Q5\_K\_XL, UD-Q6\_K\_XL, Q8\_0 |
| **Gyro · agentionai** | [Gyro-S, Gyro-M](https://huggingface.co/agentionai/Qwen3.8-Flash-Next-Gyro-GGUF). Lower memory use but slower. |
| **Other options** | [Swift 1.5](docs/MODELS.md#swift-15), [NVFP4](docs/NVFP4.md), [OrcaRouter](docs/ORCA.md) |

[Compare sizes, memory needs and compatibility](docs/MODELS.md).

</details>

<details>
<summary><img src="docs/media/models/hunyuan.svg" width="22" alt="" align="middle"> &nbsp;<b>Tencent Hy4-Flash</b></summary>

| Pack | Your RAM | Graphics card |
| --- | --- | --- |
| **SQ-64** | 64 GiB | 8, 12 or 16 GiB |
| **SQ-96** | 96 GiB | 8 or 12 GiB |
| **SQ-128** | 128 GiB | 8 or 12 GiB |

The number in the name is the RAM the pack is made for.

[Hy4-Flash packs on Hugging Face](https://huggingface.co/strata-engine/Hy4-Flash-Strata)

</details>

<details>
<summary><img src="docs/media/models/qwen.svg" width="22" alt="" align="middle"> &nbsp;<b>Qwen3.6-35B-A3B · Ornith-1.5-35B-A3B</b></summary>

**Unsloth:** UD-Q4_K_XL, UD-Q6_K_XL, Q8_0. These are the currently documented packs for this model.

**Ornith AI (MIT):** Q4_K_M, Q5_K_M, Q6_K, Q8_0. The same architecture and engine path as Qwen3.6-35B-A3B. Catalog entry from eSPiYa's patch.

[Model guide and compatibility](docs/QWEN36.md) · [Ornith sizes and setup](docs/MODELS.md#ornith-15-35b-a3b)

</details>

<details>
<summary><picture><source media="(prefers-color-scheme: dark)" srcset="docs/media/models/thinking-machines-white.png"><img src="docs/media/models/thinking-machines.png" height="22" alt="Thinking Machines" align="middle"></picture> &nbsp;<b>Inkling 2 Mini</b></summary>

| Provider | Choices |
| --- | --- |
| **Strata** | SQ-20 (19.37 GB), SQ-15 (14.35 GB), SQ-10 (10.47 GB) |
| **GSQ-RCO** | IQ3\_S (11.43 GB) |
| **Unsloth** | UD-Q4\_K\_XL (17.63 GB) |

SQ-20 is made for a 24 GiB graphics card, SQ-15 for 16 GiB and SQ-10 for 12 GiB. A 4 GiB card is enough to start.

[Strata packs on Hugging Face](https://huggingface.co/strata-engine/Inkling-2-Mini-Strata) · [GSQ-RCO GGUF file](https://huggingface.co/ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF) · [Unsloth GGUF files](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF)

</details>

<a id="the-other-sizes"></a>

Not sure what fits? [Choose a model for your computer](docs/MODELS.md#pick-by-memory).

## Install

<a id="option-a-the-strata-app"></a>

### Desktop app

**[Download Strata for Windows, Linux or Mac →](https://github.com/Niko1221/Strata/releases/latest)**

Install the app, choose a model, and start chatting. There is one installer for each system. On first start the app
downloads the engine for your graphics card. [Help with the installer](docs/INSTALL.md#the-app).

<sub>Files: `Strata-0.2.29-windows-x64-setup.exe` · `Strata-0.2.29-linux-x86_64.AppImage` · `Strata-0.2.28-macos-arm64.dmg`</sub>

<p align="center">
  <img src="docs/media/app-chat.png" width="900" alt="Strata desktop app with a chat and live code preview side by side">
  <br><sub>Chat, files and a live preview in one window.</sub>
</p>

<a id="option-b-the-terminal-one-line"></a>

### Terminal app

Prefer the terminal? Install Strata, then run **`strata launch`**.

<details open>
<summary><b>Install commands</b></summary>

**Linux / Mac**

What runs on a Thor (one 122 GiB machine, no GPU sizing questions - it all lives in the one pool):

| model | how to run it | measured here |
| --- | --- | --- |
| Qwen3.8-Flash-Next (the ARM64-feed packs; `Q2_0` and the Gyro packs need x86 CPU kernels and are not offered to ARM64) | `strata launch --model iq3_s --context 32k` | IQ3_S yes; NVFP4 yes but slower - keep IQ3_S |
| Qwen4-35B-A3B (`.strata`, `q4_lite` shape engine) | `strata launch --family qwen4-35b-a3b --model compact\|balanced\|ultra --context 32k\|128k\|256k --parallel 4` | Compact / Balanced / Ultra + 128K & 256K yes |
| Hy4-Flash SQ-64 (`.strata`, `hy4` shape engine) | `strata-hy4 --native Hy4-Flash-SQ-64.strata --max-context 32768\|131072 --draft dfly2` | SQ-64 yes (17.2 serial / 16.5 four-up) |
| Qwen3.6-35B-A3B (Unsloth UD packs) | `strata launch --family qwen36 --model ud-q4_k_xl --mtp 3` | UD-Q4_K_XL yes (Q6_K_XL / Q8_0: same path) |
| DeepSeek-V4.1-Flash-1017 (ISTA-DAS sets) | `strata launch --family deepseek41 --model ista-das-coder` | Coder set yes (191 GB) |
| picture input | the fat package carries `strata-vision`; these Thor runs used `--vision off` | not measured on Thor yet |

From the command line, a Thor needs nothing extra:

```sh
curl -fsSL --connect-timeout 15 --max-time 120 https://github.com/Niko1221/Strata/releases/latest/download/install.sh -o install.sh && sh install.sh
```

**Windows PowerShell**

```powershell
irm -TimeoutSec 120 https://github.com/Niko1221/Strata/releases/latest/download/install.ps1 | iex
```

On Windows, open a new terminal afterwards. Then:

```sh
strata launch
```

Follow the prompts to download and start a model. [Terminal guide](docs/TERMINAL_LAUNCH.md).

</details>

<p align="center">
  <img src="docs/media/terminal-monitor.png" width="900" alt="Strata terminal app showing model activity, speed, memory and recent requests">
  <br><sub>Watch your model and hardware while it runs.</sub>
</p>

<a id="build-from-source"></a>

[Build from source](docs/SOURCE_INSTALL.md) · [Docker](docs/DOCKER.md) · [Full install guide](docs/INSTALL.md)

<a id="what-you-need"></a>

## Hardware

| Supported hardware | Guide |
| --- | --- |
| **NVIDIA GeForce RTX 20 / 30 / 40 / 50 series** | [NVIDIA setup](docs/INSTALL.md#what-you-need) |
| **AMD Radeon RX 7700 / 7800 / 7900, RX 9060 / 9070, AI PRO R9700** | [AMD setup](docs/AMD_HIP.md) |
| **AMD Radeon RX 6800 / 6900 · experimental** | [RX 6000 setup](docs/AMD_HIP.md#rdna2-gfx1030) |
| **Intel Arc · Linux** | [Intel setup](docs/INTEL_ARC.md) |
| **Apple Silicon · M1 or newer** | [Mac setup](docs/MAC.md) |
| **AMD Ryzen AI Max · Strix Halo** | [Strix Halo setup](docs/STRIX_HALO.md) |
| **NVIDIA DGX Spark · Linux** | [DGX Spark setup](docs/DGX_SPARK_LINUX.md) |
| **NVIDIA Jetson AGX Thor · Linux (sm_110)** | [Jetson AGX Thor setup](docs/JETSON_THOR.md) |

### Jetson AGX Thor: measured on the machine

The arm64 CUDA engine package carries machine code for both ARM64 machines: `sm_121` (DGX Spark) and `sm_110`
(Jetson AGX Thor), with `compute_110` PTX, and its driver floor is the 580.00 that L4T R38 reports. (Upstream `main`
builds the arm64 package with `sm_121` only and a 580.65 floor, which is what this change replaces.) Measured on one
Thor (122 GiB unified, driver 580.00, CUDA 13.0.48, engine built on the machine; standard protocol suite at context
32768, four slots, NV power mode MAXN):

| Pack | Decode tok/s (short / 4K / 16K) | Prompt tok/s (4K / 16K) | Four at once | Sanity |
| --- | ---: | ---: | ---: | :-: |
| Qwen4-35B-A3B Compact (`.strata`, `q4_lite` 0.1.75.0, 32K/4 slots) | 43.3 / 41.5 / 42.3 | 903 / 853 | 43.0 tok/s (`serving-smoke`) | 9/12 |
| Qwen4-35B-A3B Balanced (`.strata`, `q4_lite` 0.1.75.0, 32K/4 slots) | 44.0 / 44.3 / 40.1 | 890 / 850 | — | 10/12 |
| Qwen4-35B-A3B Ultra (`.strata`, `q4_lite` 0.1.75.0, 32K/4 slots) | 47.2 / 41.3 / 42.4 | 879 / 840 | — | 10/12 |
| Qwen4-35B-A3B Compact at 128K / 256K (4 slots, arena 6.7 / 12.8 GiB) | 43.8 / 42.0 / 42.9 | 922 / 873 | 43.7 / 43.6 (`serving-smoke`) | 9/12 |
| Qwen3.6-35B-A3B UD-Q4_K_XL (0.2.27-integrated engine, 2026-12-05) | 49.7 / 38.2 / 20.8 | 1508 / 1354 | not swept | 11/12 |
| Qwen3.6-35B-A3B UD-Q4_K_XL (engine 0.1.56, 2026-11-05) | 50.7 / 37.4 / 20.2 | 1375 / 1221 | ~100.5 tok/s total | 12/12 |
| Qwen3.8-Flash-Next IQ3_S | 38.3 / 34.0 / 35.6 | 769 / 1000 | 51-54 tok/s total | 12/12 |
| Qwen3.8-Flash-Next NVFP4 | 27.1 / 28.9 / 27.5 (64K cells, T=0) | ~704-767 | - | - |
| Hy4-Flash SQ-64 (`.strata`, 62 GB, `hy4` shape engine, warm cache) | 17.2 serial (context 32K/128K, `--draft dfly2`) | TTFT 0.62 s serial | 16.5 tok/s four-up | served |
| DeepSeek-V4.1-Flash-1017, Coder set³ | 8.8-17.2 (8K and 64K context cells: 512→4096→16K→32K prompts, T=0, locked clocks) | 87.6-356.4 | not swept | smoke⁴ |

³ served on its own `strata-dsv41` engine package (same fat archs); experts split across the one 122 GiB pool. ⁴ the twelve-check protocol is qwen-specific; arithmetic and long completions were checked by hand.

Against the DGX Spark, same engine family, same benchmark cells (IQ3_S, T=0, Thor at locked clocks):

| cell (tok/s) | Thor | DGX Spark | Thor / Spark |
| --- | ---: | ---: | ---: |
| prompt 4K / 16K / 32K | 921 / 1,138 / 950-1,051 | 1,296 / 1,680 / 1,735 | 0.71 / 0.68 / 0.55-0.61 |
| decode 4K / 16K / 32K | 37.6 / 37.5 / 38.0 | 45.5 / 46.5 / 46.5 | 0.83 / 0.81 / 0.82 |

And the same engine past the guide's sizes ([report longctx/](docs/bench-results/2026-11-05-community-jetson-thor-sm110/longctx/README.md),
MAXN, T=0): IQ3_S also serves **128K context (2 or 4 slots) and 256K (1 slot)** - decode stays 36-38 tok/s from
64K through 256K context, prefill ~1.1K tok/s up to a 131K-token prompt (TTFT 119 s), and at long context the
switches all sit inside noise: the defaults are the setting.

What each setting on the Thor is worth (standard suite, IQ3_S decode short/4K/16K and Qwen3.6 UD-Q4_K_XL). Every row
is one logged run, named with its session and the terminal commit it recorded; **no two rows share a session**, so
reading across rows is an observation, not a controlled A/B:

| run (session, recorded commit, clocks) | IQ3_S decode short/4K/16K | IQ3_S prompt 4K/16K | Qwen3.6 decode | Qwen3.6 prompt 4K/16K |
| --- | ---: | ---: | ---: | ---: |
| shipped engine (`iq3s-32k` 11-04 @`74b9305a`, `qwen36-32k` 11-05, 120 W DVFS) | 38.3 / 34.0 / 35.6 | 769 / 1,000 | 50.7 / 37.4 / 20.2 | 1,375 / 1,221 |
| table on (`iq3s-32k-tuned` 11-05 @`ce4350af`, 120 W) | 37.3 / 36.6 / 33.4 | 925 / 1,095 | - (q36 reads no table) | - |
| table on, 120 W¹ (`normal/iq3s-32k` + `normal/q36-32k` 11-07 @`5819cc0b`) | 41.3 / 35.9 / 36.5 | 973 / 1,128 | 53.7 / 39.3 / 22.5 | 1,420 / 1,272 |
| table on, clocks locked¹ (`maxn/iq3s-32k` + `maxn/q36-32k` 11-05 @`a1cda07f`) | 47.4 / 40.2 / 40.5 | 1,073 / 1,241 | 59.3 / 43.5 / 25.2 | 1,586 / 1,412 |

¹ sanity 12 of 12 in these runs, and both of them are **nonconforming** for one protocol point only: the running
model file could not be hashed. The 11-07 run's recorded terminal commit (`5819cc0b`) predates the speed-table
merge, so that record alone does not establish its table state; the engine binaries of those dates came from the
bench tree, which does carry the table.

The controlled, within-session comparisons are the paired A/B files (`ab-iq3s-stack/dropone/decide.jsonl` alternate
arms run by run; `ab-q36-depth*.jsonl` the drafting depths): there the table is a prompt/first-answer win with decode
mixed. The suite rows above agree in direction and scale, but each sits in its own session and build - the
percentages quoted from them (prompt +20.3% / +9.5%, TTFT -27%, decode -2.6/+7.6/-6.2; clocks +10-15%) are
cross-session observations with the strongest control available, not same-session A/B. A clock state cannot share a
session at all: `nvpmodel` changes the whole machine.

Five speed switches are on for sm_110 by default, each measured on this part (`STRATA_SM110_PERF=0` turns them off):
end to end that is prompt +20.3% / +9.5% and first answer -27% at 4K, decode mixed, as the table above
shows (a cross-session pair, labeled as one there). Locking the clocks (`sudo nvpmodel -m 0 && sudo
jetson_clocks`) buys +10-15% across the board in runs a day apart with the same scripts and the same engine
package - the cheapest Thor speed-up there is. Full data,
A/B files and the drafting sweeps (Qwen3.6 at `--mtp 3`, IQ3_S at `--spec 4` + cost rule) are in
[the benchmark report](docs/bench-results/2026-11-05-community-jetson-thor-sm110/README.md).

From the command line, a Thor needs nothing extra:

```sh
curl -fsSL https://github.com/Niko1221/Strata/releases/latest/download/install.sh -o install.sh && sh install.sh
export PATH="$HOME/.local/bin:$PATH"
strata update                                  # the same feed package, picked for this PC (sm_110)
strata launch --model iq3_s --context 32k      # or: --family qwen36 --model ud-q4_k_xl
strata status --url http://127.0.0.1:8080 --json
```

<a id="using-it"></a>

## Tools

**Claude Code · Codex CLI · OpenCode · oh-my-pi · pi.dev · Hermes Agent · OpenClaw**, and more through the OpenAI- and Anthropic-compatible APIs.

Run **`strata connect`** to see setup instructions for your tool. [Connection guide](docs/TERMINAL_LAUNCH.md#connect-your-apps-strata-connect).

<a id="guides"></a>
<a id="how-fast-is-it"></a>
<a id="how-does-it-work"></a>
<a id="something-went-wrong"></a>

## Help

[All guides](docs) · [Troubleshooting](docs/TROUBLESHOOTING.md) · [Report a bug](https://github.com/Niko1221/Strata/issues/new/choose) ·
[Benchmarks](docs/COMMUNITY_BENCHMARKS.md) · [How it works](docs/HOW_IT_WORKS.md) · [Contribute](.github/CONTRIBUTING.md)

## Sponsors of Strata

<!-- Sponsor logos: one centred row with room for five, each 130 px wide. Add the next sponsor after Olares, with &nbsp;&nbsp;&nbsp;&nbsp; between two logos. -->
<p align="center">
  <a href="https://heylinger.com"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/media/sponsors/linger-logo-white.svg"><img src="docs/media/sponsors/linger-logo-color.svg" alt="Linger" title="Linger" width="130" align="middle"></picture></a>
  &nbsp;&nbsp;&nbsp;&nbsp;
  <a href="https://www.olares.com/one"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/media/sponsors/olares-logo-white.svg"><img src="docs/media/sponsors/olares-logo-color.svg" alt="Olares" title="Olares" width="130" align="middle"></picture></a>
</p>

## Support Strata

**Help keep local AI open to everyone.** A GitHub sponsorship or a coffee helps fund development and testing on more hardware.

<a href="https://github.com/sponsors/Niko1221"><img src="https://img.shields.io/badge/Sponsor_on_GitHub-EA4AAA?style=for-the-badge&logo=githubsponsors&logoColor=white" alt="GitHub Sponsors: sponsor Strata" height="48"></a>
<a href="https://buymeacoffee.com/strataengine"><img src="https://cdn.buymeacoffee.com/buttons/v2/default-yellow.png" alt="Buy Me a Coffee: support Strata" height="48"></a>

### Loyal supporters

Thank you to everyone who supports Strata.

<!-- supporters:start (generated from the public GitHub sponsors: one row per level, the biggest supporters first and largest; private sponsors are not listed) -->
<a href="https://github.com/codeconduit-official"><img src="https://images.weserv.nl/?url=github.com/codeconduit-official.png&w=240&h=240&fit=cover&mask=circle&output=png" width="120" height="120" alt="codeconduit-official" title="codeconduit-official"></a>

<a href="https://github.com/kod88vn"><img src="https://images.weserv.nl/?url=github.com/kod88vn.png&w=160&h=160&fit=cover&mask=circle&output=png" width="80" height="80" alt="kod88vn" title="kod88vn"></a>
<a href="https://github.com/router0mail"><img src="https://images.weserv.nl/?url=github.com/router0mail.png&w=160&h=160&fit=cover&mask=circle&output=png" width="80" height="80" alt="router0mail" title="router0mail"></a>
<a href="https://github.com/kingdonb"><img src="https://images.weserv.nl/?url=github.com/kingdonb.png&w=160&h=160&fit=cover&mask=circle&output=png" width="80" height="80" alt="kingdonb" title="kingdonb"></a>
<a href="https://github.com/Daisame"><img src="https://images.weserv.nl/?url=github.com/Daisame.png&w=160&h=160&fit=cover&mask=circle&output=png" width="80" height="80" alt="Daisame" title="Daisame"></a>
<a href="https://github.com/monta42"><img src="https://images.weserv.nl/?url=github.com/monta42.png&w=160&h=160&fit=cover&mask=circle&output=png" width="80" height="80" alt="monta42" title="monta42"></a>
<a href="https://github.com/sudocarlos"><img src="https://images.weserv.nl/?url=github.com/sudocarlos.png&w=160&h=160&fit=cover&mask=circle&output=png" width="80" height="80" alt="sudocarlos" title="sudocarlos"></a>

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
<!-- supporters:end -->

All supporters and how to support Strata: [SUPPORTERS.md](SUPPORTERS.md)

[MIT license](LICENSE) · [Credits and model licenses](docs/HOW_IT_WORKS.md#credits) · [Privacy](docs/SAFETY.md)

<a id="option-c-let-your-ai-set-it-up"></a>

<sub>For AI tools and automated readers: <a href="AGENTS.md">technical reference</a> · <a href="docs/AI_SETUP.md">setup instructions</a>.</sub>

**Sponsorships, hardware partnerships or collaborations:** [niko.veit@outlook.com](mailto:niko.veit@outlook.com).

