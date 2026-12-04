<p align="center">
  <img src="docs/media/hakua-v0101-release-cute.jpg" alt="Hakua / Strata v0.10.4 — Qwen3.8FN Looped CUDA、RH + ShinkaEvolve (1.23x-1.31x)、GUI ワンクリックアダプターダウンロード、メモリ文書 & RustXNG v0.40.1" width="900">
</p>

<h1 align="center">Hakua / Strata 0.10.4</h1>

<p align="center">
  <b>Windows向けローカルAIデスクトップアプリ — Looped Qwen3.8-Flash-Next CUDA + リーマン予想ベース ShinkaEvolve 高速化、GUI ワンクリック取得、メモリ文書、ローカル検索をひとつに。</b>
</p>

<p align="center">
  <a href="https://github.com/zapabob/Strata/releases/tag/v0.10.4"><img src="https://img.shields.io/badge/release-v0.10.4-a78bfa?style=flat-square" alt="Release v0.10.4"></a>
  <a href="https://github.com/zapabob/Strata/releases/download/v0.10.4/Strata-0.10.4-windows-x64-setup.exe"><img src="https://img.shields.io/badge/Windows_x64-setup.exe-0ab887?style=flat-square" alt="Windows x64 インストーラー"></a>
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

## What's New in 0.10.4

| Area | Verified content / limit |
| --- | --- |
| **Verified overwrite install (re-cut)** | The installer and offline bundle are rebuilt from the same verified source as 0.10.3 (no product code change); the local overwrite install `0.10.2 → 0.10.4` completed with installer exit 0, `strata-desktop.exe` and the registry at `0.10.4`, the `0.10.4-windows-x86_64-cuda-cuda13` engine component staged and hash-verified, profile settings preserved and the self-test passed. Quit Strata from the tray before updating — the 0.10.3 attempt was blocked because the app was still running. |
| **PTQ1_0 native dense routing** | The app host routes `PTQ1_0` dense models (e.g. `Offrail-27B-12G.gguf`) through the native Q38 dense path instead of PrismML, and Control accepts `PTQ1_0` in dense CODECS. Verified by host typecheck, focused host tests and the release-integrity gate. |
| **CUDA engine archive (`0.10.4`)** | The engine source is unchanged since 0.10.2; the `0.10.4` archive re-packages the verified engine binary with a `0.10.4` component manifest. `--loop-adapter`, `--loop-passes`, `--loop-cd-omega`, `PTQ1_0` (`type=143`) decoding and the opt-in `STRATA_Q38_RH_OPT=1` kernel path remain; the app-side engine source version stays `0.9.0`. |
| **Measured vs pending** | This re-cut re-ran the host typecheck, the focused host tests and the release-integrity gate; the 0.10.2 kernel microbenchmarks (`_docs/q38_rh_evolve_receipt.json`, `ctx=2048`) were not re-run. End-to-end generation on `Offrail-27B-12G.gguf` remains unqualified. Final SHA-256 sums are recorded in [docs/HAKUA_RELEASE.md](docs/HAKUA_RELEASE.md). |
| **Carried forward** | Looped `Qwen3.8-Flash-Next` CUDA, multi-architecture Q38 Dense (`SM 8.6` / `SM 12.0`), `InkColdStore` storage integrity, `SOUL.md` / `MEMORY.md` documents, per-turn scoped Agent memory recall, Strata 0.2.24, Control `0.7.2`, and bundled **RustXNG v0.40.1** local search. |


**Hakua / Strata** は、[Niko1221/Strata](https://github.com/Niko1221/Strata) をベースにした Windows 向け派生版です。対応する言語モデルを自分の PC で動かし、チャット、ローカルファイルの読み取り、再帰コアアダプター推論、選んだフォルダーとツールだけを使うエージェント作業まで完結できます。ターミナルからの利用は [Terminal の使い方](docs/TERMINAL.md) をご覧ください。

## 0.10.4 の主な新機能

| 機能 | 内容 |
| --- | --- |
| **検証済み上書きインストール（0.10.4 再リリース）** | インストーラーとオフラインバンドルを、0.10.3 と同じ検証済みソースから再構築（プロダクトコードの変更なし）。ローカルの `0.10.2 → 0.10.4` 上書きインストールを完了：インストーラー終了コード 0、レジストリと `strata-desktop.exe` が `0.10.4`、エンジンコンポーネント `0.10.4-windows-x86_64-cuda-cuda13` をハッシュ検証、プロファイル保持、自己テスト合格。更新前にタスクトレイから Strata を終了してください（0.10.3 の試行はアプリが起動中のため中断されました）。 |
| **`PTQ1_0` ネイティブ dense ルーティング（0.10.3）** | アプリホストは `PTQ1_0` の dense モデル（例: `Offrail-27B-12G.gguf`）を PrismML ではなく Q38 native 経路へ直接ルーティングし、Control の dense CODECS も `PTQ1_0` を受け付けます。 |
| **Looped `Qwen3.8-Flash-Next` CUDA (`--loop-adapter`)** | [`Tamanekokko/Strata-AMD-Maxxing`](https://github.com/Tamanekokko/Strata-AMD-Maxxing)（`6ae861e` / `alesha-pro/Strata`、MIT）の再帰コアアダプターを CUDA 実装。`HCWorkspaceEntry`、`HCCrossPassMixer`、パス別 LoRA、分離 GDN/QSA 状態、`LoopCD-Hidden`、`T = 2..8` パスに対応（未指定時はゼロオーバーヘッド）。 |
| **リーマン予想（RH）+ SakanaAI ShinkaEvolve 高速化** | リーマン予想（$\text{Re}(\rho_k)=1/2$）に基づく Liouville 符号相殺・Odlyzko 16 零点スペクトル位相・von Koch ヒステリシスによる実機進化的探索で SM 別最適 CUDA カーネルを自動発見。本物 268 MB アダプター実測で **RTX 5060 Ti (`SM 12.0`) 1.23×**、**RTX 3080 (`SM 8.6`) 1.31×** 高速化（FP32 パリティ完全一致）。[詳細](docs/QWEN38_FN_LOOPED_CUDA.md) |
| **GUI ワンクリックダウンロード＆推論** | **「Models → Native engine settings」**から [`alesha-pro/Looped-Qwen3.8-Flash-Next`](https://huggingface.co/alesha-pro/Looped-Qwen3.8-Flash-Next)（268 MB・SHA-256 自動検証）をワンクリック取得し、`2..8` パスと `RH-ShinkaEvolve` CUDA スケジュールを選んで即推論できます。 |
| **メモリ文書・ワークスペース限定リコール・RustXNG 0.40.1** | `SOUL.md` & `MEMORY.md` エディタ、Hakua チャットでのターン限定 Agent memory リコール、公式 Strata 0.2.24、Control `0.7.2`、CUDA `0.9.0`、同梱 **RustXNG v0.40.1** をすべて継承しています。 |

## インストールと上書き更新（Windows x64）

1. 実行中の生成を終え、**タスクトレイから Strata を終了**します。
2. 普段お使いの Windows アカウントでインストーラーを実行してください。モデルライブラリ、プロファイル、設定、チャット履歴はそのまま保持されます。
3. 署名なしリリースのため手動更新となります。ダウンロード後は `SHA256SUMS.txt` で整合性を確認してください（モデルの重みは別途用意します）。

- **[Windows x64 インストーラー (`Strata-0.10.4-windows-x64-setup.exe`)](https://github.com/zapabob/Strata/releases/download/v0.10.4/Strata-0.10.4-windows-x64-setup.exe)**
- **[オフライン版 (`Strata-0.10.4-windows-x64.tar.7z`) と SHA-256](https://github.com/zapabob/Strata/releases/tag/v0.10.4)** *(セットアップ EXE と CUDA 0.9.0 コンポーネントを収録)*
- **[Windows 導入手順](docs/HAKUA_INSTALL.md)** · **[Looped CUDA ガイド](docs/QWEN38_FN_LOOPED_CUDA.md)** · **[モデル一覧](docs/MODELS.md)** · **[バージョン別の検証記録](docs/HAKUA_RELEASE.md)**

## 敬意とクレジット

- **RustXNG v0.40.1**: **sahenjp** さんと開発者の方々によるオープンソースメタ検索エンジン（AGPL-3.0-or-later 対応ソース同梱）。[RustXNG](https://github.com/RustXNG/RustXNG) · [ソースミラー](https://gitlab.com/sahenjp/rustxng-mirror)
- **Looped Qwen3.8-Flash-Next**: **Tamanekokko** さん（[`Strata-AMD-Maxxing`](https://github.com/Tamanekokko/Strata-AMD-Maxxing)）、**alesha-pro** さん（[`Looped-Qwen3.8-Flash-Next`](https://huggingface.co/alesha-pro/Looped-Qwen3.8-Flash-Next)）、**Niko1221** さん（[`Strata`](https://github.com/Niko1221/Strata)）に深く感謝いたします。

---

<sub>構成バージョン: デスクトップ & Terminal `0.10.4` · Control `0.7.2` · CUDA エンジン `0.9.0` · RustXNG `0.40.1`。Strata 本体は MIT ライセンスで、モデルと同梱コンポーネントにはそれぞれの利用条件が適用されます。検証範囲と制約は [docs/HAKUA_RELEASE.md](docs/HAKUA_RELEASE.md) をご覧ください。</sub>
