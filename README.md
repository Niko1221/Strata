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

## Models

We recommend **ISTA-DASLab first**, then **Unsloth** and other providers, where a compatible model fits.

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
<summary><img src="docs/media/models/qwen.svg" width="22" alt="" align="middle"> &nbsp;<b>Qwen3.6-35B-A3B</b></summary>

**Unsloth:** UD-Q4_K_XL, UD-Q6_K_XL, Q8_0. These are the currently documented packs for this model.

[Model guide and compatibility](docs/QWEN36.md).

</details>

<details>
<summary><img src="docs/media/models/qwen.svg" width="22" alt="" align="middle"> &nbsp;<b>Ornith-1.5-35B-A3B</b></summary>

**Ornith AI (MIT):** Q4_K_M, Q5_K_M, Q6_K, Q8_0. The same architecture and engine path as Qwen3.6-35B-A3B. Catalog entry from eSPiYa's patch.

[Sizes and setup](docs/MODELS.md#ornith-15-35b-a3b).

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

<sub>Files: `Strata-0.2.23-windows-x64-setup.exe` · `Strata-0.2.23-linux-x86_64.AppImage` · `Strata-0.2.23-macos-arm64.dmg`</sub>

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

<a href="https://github.com/ryan4yin"><img src="https://images.weserv.nl/?url=github.com/ryan4yin.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="ryan4yin" title="ryan4yin"></a>
<a href="https://github.com/themactep"><img src="https://images.weserv.nl/?url=github.com/themactep.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="themactep" title="themactep"></a>
<a href="https://github.com/macintog"><img src="https://images.weserv.nl/?url=github.com/macintog.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="macintog" title="macintog"></a>
<a href="https://github.com/bisonbet"><img src="https://images.weserv.nl/?url=github.com/bisonbet.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="bisonbet" title="bisonbet"></a>
<a href="https://github.com/vizv"><img src="https://images.weserv.nl/?url=github.com/vizv.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="vizv" title="vizv"></a>
<a href="https://github.com/seoulworker"><img src="https://images.weserv.nl/?url=github.com/seoulworker.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="seoulworker" title="seoulworker"></a>
<a href="https://github.com/jaceknoga"><img src="https://images.weserv.nl/?url=github.com/jaceknoga.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="jaceknoga" title="jaceknoga"></a>
<a href="https://github.com/jackyini"><img src="https://images.weserv.nl/?url=github.com/jackyini.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="jackyini" title="jackyini"></a>
<a href="https://github.com/moruku36"><img src="https://images.weserv.nl/?url=github.com/moruku36.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="moruku36" title="moruku36"></a>
<a href="https://github.com/hrkgk"><img src="https://images.weserv.nl/?url=github.com/hrkgk.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="hrkgk" title="hrkgk"></a>
<!-- supporters:end -->

All supporters and how to support Strata: [SUPPORTERS.md](SUPPORTERS.md)

[MIT license](LICENSE) · [Credits and model licenses](docs/HOW_IT_WORKS.md#credits) · [Privacy](docs/SAFETY.md)

<a id="option-c-let-your-ai-set-it-up"></a>

<sub>For AI tools and automated readers: <a href="AGENTS.md">technical reference</a> · <a href="docs/AI_SETUP.md">setup instructions</a>.</sub>

**Sponsorships, hardware partnerships or collaborations:** [niko.veit@outlook.com](mailto:niko.veit@outlook.com).

## pancake-strata credits

This repository is the pancake-strata fork; see [README-PANCAKE.md](README-PANCAKE.md). The credits below are carried over from the fork's earlier front page.

Licence: MIT, like upstream (`LICENSE`: Copyright (c) 2026 Niko1221 and the Strata contributors).

- **Niko1221** and the Strata contributors: the engine, terminal and app this branch is built on.
- **nicejunjie** (Junjie Li) and the Strata-rdna3 contributors: the RDNA3 wave32 kernels (`RDNA_Q6K`, `GR_RDNA*`, `RDNA_MMVQ_WAVE`,
  `COMBINE_CPU`, `WAIT_FUSE`, `ROUTE_PUBLISH`); commits are listed in README-PANCAKE.md section 5.
- **jmnargi** (Strata-V100, MIT; upstream PR 3545): the verify-window expert cap that `STRATA_VERIFY_ECAP` adapts.
- **sangharshadhyeta** (Strata-HotRod, MIT; commits `8423fd685`, `5e13e762c`, `cb59a8130`): the idea of `STRATA_MTP_SLOTS` (a few of the drafter's experts in VRAM, the rest read exactly from pinned host memory); written fresh on v0.2.23, no code copied.
- **hcharbonnier** (radiance-rdna3, Apache-2.0; PR 496 and commit `4d68a01a0`): the ideas of `STRATA_QSA_SKIP_SHORT` (skip the QSA indexer launches below the exactness bound) and the FP16 GDN snapshot state behind `STRATA_SNAP_STATE_F16` / `STRATA_SNAP_STATE_F16_DISK`; written fresh, no code copied.
- **miskahm** (upstream commit `7984688e3`): the gfx1100 hipBLASLt 100401 table.
- **tka3220** (Strata-MI100, MIT, commit `5fe026bf88`): the prefill expert copy-ahead behind `STRATA_PF_PREFETCH`, the many-block
  argmax + top-probability pick behind `STRATA_DRAFT_PICK` / `STRATA_VERIFY_PICK`, the LDS GDN a/b projection behind
  `STRATA_GDN_AB_LDS` and the suffix-scan top-k digit behind `STRATA_TOPK_WIDE_SCAN` (code ported by hand onto v0.2.23; LEADS.md Part X X1, X4, X6, X7).
- **destroyor** (Strata, MIT, commit `2ddb4a58d3`): `STRATA_TOPK_SPLIT` on HIP (the split top-k compiled for gfx11; LEADS.md Part X X2).
- **unimatrix099** (Strata, MIT, commits `a96600d40f`, `cfcab9f32e`): the HIP kernels of `STRATA_SELECT_LONG` (decode scorer, split pick,
  fused select; LEADS.md Part X X3).
- **bsorensen110** (Strata, MIT, commits `f259e0a6f3`, `29a79c756f`, `5a215b678d`, `6b15173569`): `STRATA_PF_DEQSIDE` (the HIP gate),
  `STRATA_ATTN_MERGE_U` and `STRATA_ATTN_LANECELL_BATCH` (code), and the 128-cell decode chunk behind `STRATA_ATTN_CHUNK_WIDTH` (the idea,
  rewritten onto v0.2.23's attention kernels; LEADS.md Part X X9, X15).
- **havok2-htwo** (Xananthium/Strata-Concurrent, MIT, commit `88f62d4cf5`): `STRATA_GR_DOWN_PF` (LEADS.md Part X X19).
- **Andgihat** (Strata-Extended, MIT, commit `2f7fc48aa4`): the Viterbi candidate selector behind `STRATA_DF2_VITERBI` (LEADS.md Part X X20; the
  tree-attention verification of the same fork is not ported).
- **bramvanoploo** (strata-performance-setup, MIT): the list of host settings behind `host_tune.sh` (no code copied).
- **jesdga95** (basalt, MIT), **merbanan** (upstream PRs 4040, 4039) and Niko1221's commits `9d3c8c366`, `03627326d`: the grammar path,
  the 16-row windows and `--lookup-max-t`, ported onto `updated-strata-rdna3`.
- **warpfront** (hipfire, Apache-2.0, `notices/HIPFIRE-APACHE-2.0.txt`): the n-gram copy lane behind `STRATA_LOOKUP_COPYLANE` (`engine/include/strata/spec/copy_lane.hpp` and its test, ported from the pancake work line; LEADS.md Part P L1) and the prompt-shape idea behind `STRATA_PROMPT_NL_NORMALIZE` (idea only).
- **Xananthium** (Strata-Concurrent, MIT): `STRATA_MSG_CKPT_TAIL` (message_cut, f86b18302c). **ElXreno** (MIT): the resident-copy huge-page idea behind `STRATA_RESIDENT_THP` (2ec8d23b87) and the window-graph / batch-MTP row fixes (20e3ea4b79, 88cfc12d67). **QuinnData** (MIT): `STRATA_DRAFT_AHEAD`, `STRATA_CACHE_DIVERGE`, `STRATA_PARK_BOUNCE` (80aa020223). **tka3220** (Strata-MI100, MIT): `STRATA_PARK_NOFILL` and the idea of `STRATA_NO_PCIE_PASS` (5fe026bf88). **TwoAnts** (MIT): the traffic-class table behind `STRATA_CLASS_POLICY` (ab6e6edfe8). **Altena-Works** (exstrata, MIT): `STRATA_DENSE_ARENA` (8e8c162d01). **Andgihat** (Strata-Extended, MIT): the blocking foresight take behind `STRATA_FS_TAKE_BLOCK` (e6fb5aa770). **KhaledElzarw** (strata-qwen3.8-flash, MIT): the code / tool-call draft vocabulary, `terminal/data/draft_vocab_en_code.bin` and `terminal/tools/vocab_corpus.py` (b81206d6b9). **Damir Lukina** (D.L. AI - Strata, MIT with attribution requirement): the q36 argmax and `--hybrid-rows` fixes (d5ba8b3333). **bsorensen110** (MIT): the `gr_write_norm_rs` sum-order and HIP FP-contraction fixes (c0d54e3aa3, ce16a1c5f2). **chynggi** (MIT): the idle-unload thread fix and the tokenizer merge keys (b72271d574, 44e9c53f97). LEADS.md Part X lists each commit.
- **pancake-strata** (rocktboy1982): the pool phase fusion, the per-row ECAP form and its window gate, the learned profile, the tuned
  flags, flag_diag, the status page, the host scripts, the build script and the measurements.
- **sangharshadhyeta** (Strata-HotRod, MIT, commit `fd41f7174`): the idea of `STRATA_PROMPT_TAIL`, written fresh on v0.2.23.
- **Xananthium** (Strata-Concurrent, MIT, commits `f86b18302c`, `88f62d4cf5` via havok2-htwo): `STRATA_MSG_CKPT_TAIL` (message_cut) and `STRATA_GR_DOWN_PF`.
- **QuinnData** (MIT, commit `33f58886e8`): `STRATA_CACHE_DIVERGE`.
- **KhaledElzarw** (strata-qwen3.8-flash, MIT, commit `b81206d6b9`): the code / tool-call draft vocabulary, `terminal/data/draft_vocab_en_code.bin` and `terminal/tools/vocab_corpus.py`.
- **bsorensen110** (MIT, commit `41a7a00ac0`): the idea of `STRATA_CPU_REDUCE_MISS`. **tka3220** (Strata-MI100, MIT, commit `5fe026bf88`): the idea behind `gemv_variant_bench`. **ILG2021** (MIT, commit `3f2818332f`): `STRATA_Q36_REQUANT_DOWN`.
- **liedwardtw** (MIT, commits `8d05f651cc`, `74fd8f4b00`, `30017d88e3`): the ideas of `STRATA_SNAPSHOT_PIN`, `STRATA_CACHE_STATS` and `STRATA_INK_DSPARK`; no code copied.

The work line credits every other project it studied or took from (Strata forks, upstream pull requests, papers) in section 9 of the
[`port/rdna3-decode` README](https://github.com/rocktboy1982/pancake-strata/blob/port/rdna3-decode/README.md) and in [LEADS.md](LEADS.md).
Ideas only, no code, were taken from AGPL projects (jdominick05/caminus); no AGPL code is in this branch.
