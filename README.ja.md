<p align="center">
  <img src="docs/media/hakua-v0101-release-cute.jpg" alt="Hakua / Strata v0.10.2 — Qwen3.8FN Looped CUDA、RH + ShinkaEvolve (1.23x-1.31x)、GUI ワンクリックアダプターダウンロード、メモリ文書 & RustXNG v0.40.1" width="900">
</p>

<h1 align="center">Hakua / Strata 0.10.2</h1>

<p align="center">
  <b>Windows向けローカルAIデスクトップアプリ — Looped Qwen3.8-Flash-Next CUDA + リーマン予想ベース ShinkaEvolve 高速化、GUI ワンクリック取得、メモリ文書、ローカル検索をひとつに。</b>
</p>

<p align="center">
  <a href="https://github.com/zapabob/Strata/releases/tag/v0.10.2"><img src="https://img.shields.io/badge/release-v0.10.2-a78bfa?style=flat-square" alt="Release v0.10.2"></a>
  <a href="https://github.com/zapabob/Strata/releases/download/v0.10.2/Strata-0.10.2-windows-x64-setup.exe"><img src="https://img.shields.io/badge/Windows_x64-setup.exe-0ab887?style=flat-square" alt="Windows x64 インストーラー"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-60a5fa?style=flat-square" alt="MIT ライセンス"></a>
  <a href="https://github.com/RustXNG/RustXNG"><img src="https://img.shields.io/badge/RustXNG-v0.40.1-f97316?style=flat-square" alt="RustXNG v0.40.1"></a>
</p>

<p align="center">
  <a href="README.md">English</a> ·
  <b>日本語</b> ·
  <a href="README.zh-CN.md">简体中文</a> ·
  <a href="README.de.md">Deutsch</a> ·
  <a href="README.fr.md">Français</a> ·
  <a href="README.es.md">Español</a> ·
  <a href="README.pt-BR.md">Português</a> ·
  <a href="README.pl.md">Polski</a>
</p>

---

## What's New in 0.10.2

| Area | Verified content / limit |
| --- | --- |
| **CUDA engine archive (`0.10.2`)** | Rebuilt `strata.exe` with `--loop-adapter`, `--loop-passes` and `--loop-cd-omega`, verified under an isolated `PATH=C:\Windows\System32`. The archive is named `0.10.2`; the app-side engine source version remains `0.9.0`. |
| **Q38 Dense (`qwen35`)** | Multi-architecture support for RTX 3080 (`SM 8.6`) and RTX 5060 Ti (`SM 12.0`); native PrismML `PTQ1_0` (`type=143`, e.g. `Offrail-27B-12G.gguf`); opt-in `STRATA_Q38_RH_OPT=1` (`__dp4a` / `BlockQ8_1`, fused `Add+RMSNorm+Q8_1`, FA4 `exp2f` GQA) with an RH-inspired evolution heuristic calibrated empirically on both GPUs. The default path stays byte-identical. |
| **Inkling MoE storage integrity** | `InkColdStore` rejects truncated reads and propagates I/O errors through `ink_hybrid.cuh`; the host passes `STRATA_INK_SCRATCH_DIRS` while preserving `user_args`. |
| **Measured vs pending** | Standalone CUDA 13.5 kernel microbenchmarks only (`_docs/q38_rh_evolve_receipt.json`, `ctx=2048`), not end-to-end generation: RTX 3080 `PQ2_0 __dp4a` 1.29x, `PTQ1_0` 1.04x, GQA Split-K 22.75x, layer proxy 4.00x; RTX 5060 Ti `Add+RMS+Q8_1` 2.08x, `PTQ1_0` 1.03x, GQA Split-K+`exp2f` 17.28x, layer proxy 3.25x. Host argument passing 2/2 and `InkColdStore` integrity 0 failures. Full generation on `Offrail-27B-12G.gguf` and final SHA-256 sums are recorded in [docs/HAKUA_RELEASE.md](docs/HAKUA_RELEASE.md). |
| **Carried forward** | `SOUL.md` / `MEMORY.md` documents, per-turn scoped Agent memory recall, Strata 0.2.24, Control `0.7.2`, and bundled **RustXNG v0.40.1** local search. |


**Hakua / Strata** は、[Niko1221/Strata](https://github.com/Niko1221/Strata) をベースにした Windows 向け派生版です。対応する言語モデルを自分の PC で動かし、チャット、ローカルファイルの読み取り、再帰コアアダプター推論、選んだフォルダーとツールだけを使うエージェント作業まで完結できます。ターミナルからの利用は [Terminal の使い方](docs/TERMINAL.md) をご覧ください。

## 0.10.2 の主な新機能

| 機能 | 内容 |
| --- | --- |
| **Looped `Qwen3.8-Flash-Next` CUDA (`--loop-adapter`)** | [`Tamanekokko/Strata-AMD-Maxxing`](https://github.com/Tamanekokko/Strata-AMD-Maxxing)（`6ae861e` / `alesha-pro/Strata`、MIT）の再帰コアアダプターを CUDA 実装。`HCWorkspaceEntry`、`HCCrossPassMixer`、パス別 LoRA、分離 GDN/QSA 状態、`LoopCD-Hidden`、`T = 2..8` パスに対応（未指定時はゼロオーバーヘッド）。 |
| **リーマン予想（RH）+ SakanaAI ShinkaEvolve 高速化** | リーマン予想（$\text{Re}(\rho_k)=1/2$）に基づく Liouville 符号相殺・Odlyzko 16 零点スペクトル位相・von Koch ヒステリシスによる実機進化的探索で SM 別最適 CUDA カーネルを自動発見。本物 268 MB アダプター実測で **RTX 5060 Ti (`SM 12.0`) 1.23×**、**RTX 3080 (`SM 8.6`) 1.31×** 高速化（FP32 パリティ完全一致）。[詳細](docs/QWEN38_FN_LOOPED_CUDA.md) |
| **GUI ワンクリックダウンロード＆推論** | **「Models → Native engine settings」**から [`alesha-pro/Looped-Qwen3.8-Flash-Next`](https://huggingface.co/alesha-pro/Looped-Qwen3.8-Flash-Next)（268 MB・SHA-256 自動検証）をワンクリック取得し、`2..8` パスと `RH-ShinkaEvolve` CUDA スケジュールを選んで即推論できます。 |
| **メモリ文書・ワークスペース限定リコール・RustXNG 0.40.1** | `SOUL.md` & `MEMORY.md` エディタ、Hakua チャットでのターン限定 Agent memory リコール、公式 Strata 0.2.24、Control `0.7.2`、CUDA `0.9.0`、同梱 **RustXNG v0.40.1** をすべて継承しています。 |

## インストールと上書き更新（Windows x64）

1. 実行中の生成を終え、**タスクトレイから Strata を終了**します。
2. 普段お使いの Windows アカウントでインストーラーを実行してください。モデルライブラリ、プロファイル、設定、チャット履歴はそのまま保持されます。
3. 署名なしリリースのため手動更新となります。ダウンロード後は `SHA256SUMS.txt` で整合性を確認してください（モデルの重みは別途用意します）。

- **[Windows x64 インストーラー (`Strata-0.10.2-windows-x64-setup.exe`)](https://github.com/zapabob/Strata/releases/download/v0.10.2/Strata-0.10.2-windows-x64-setup.exe)**
- **[オフライン版 (`Strata-0.10.2-windows-x64.tar.7z`) と SHA-256](https://github.com/zapabob/Strata/releases/tag/v0.10.2)** *(セットアップ EXE と CUDA 0.9.0 コンポーネントを収録)*
- **[Windows 導入手順](docs/HAKUA_INSTALL.md)** · **[Looped CUDA ガイド](docs/QWEN38_FN_LOOPED_CUDA.md)** · **[モデル一覧](docs/MODELS.md)** · **[バージョン別の検証記録](docs/HAKUA_RELEASE.md)**

## 敬意とクレジット

- **RustXNG v0.40.1**: **sahenjp** さんと開発者の方々によるオープンソースメタ検索エンジン（AGPL-3.0-or-later 対応ソース同梱）。[RustXNG](https://github.com/RustXNG/RustXNG) · [ソースミラー](https://gitlab.com/sahenjp/rustxng-mirror)
- **Looped Qwen3.8-Flash-Next**: **Tamanekokko** さん（[`Strata-AMD-Maxxing`](https://github.com/Tamanekokko/Strata-AMD-Maxxing)）、**alesha-pro** さん（[`Looped-Qwen3.8-Flash-Next`](https://huggingface.co/alesha-pro/Looped-Qwen3.8-Flash-Next)）、**Niko1221** さん（[`Strata`](https://github.com/Niko1221/Strata)）に深く感謝いたします。

---

<sub>構成バージョン: デスクトップ & Terminal `0.10.2` · Control `0.7.2` · CUDA エンジン `0.9.0` · RustXNG `0.40.1`。Strata 本体は MIT ライセンスで、モデルと同梱コンポーネントにはそれぞれの利用条件が適用されます。検証範囲と制約は [docs/HAKUA_RELEASE.md](docs/HAKUA_RELEASE.md) をご覧ください。</sub>
