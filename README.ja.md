<p align="center">
  <img src="docs/media/hakua-v0100-release-cute.jpg" alt="Hakua / Strata v0.10.0 — SOUL.md & MEMORY.md メモリ文書エディタ、ワークスペース限定 Agent Recall、Strata 0.2.24 + CUDA、RustXNG v0.40.1" width="900">
</p>

<h1 align="center">Hakua / Strata 0.10.0</h1>

<p align="center">
  <b>Windows向けローカルAIデスクトップアプリ — メモリ文書管理、ワークスペース限定リコール、CUDAエンジン、ローカル検索をひとつに。</b>
</p>

<p align="center">
  <a href="https://github.com/zapabob/Strata/releases/tag/v0.10.0"><img src="https://img.shields.io/badge/release-v0.10.0-a78bfa?style=flat-square" alt="Release v0.10.0"></a>
  <a href="https://github.com/zapabob/Strata/releases/download/v0.10.0/Strata-0.10.0-windows-x64-setup.exe"><img src="https://img.shields.io/badge/Windows_x64-setup.exe-0ab887?style=flat-square" alt="Windows x64 インストーラー"></a>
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

**Hakua / Strata** は、[Niko1221/Strata](https://github.com/Niko1221/Strata) をベースにした Windows 向け派生版です。対応する言語モデルを自分の PC で動かし、チャット、ローカルファイルの読み取り、選んだフォルダーとツールだけを使うエージェント作業まで完結できます。ターミナルからの利用は [Terminal の使い方](docs/TERMINAL.md) をご覧ください。

## 0.10.0 の主な新機能

| 機能 | 内容 |
| --- | --- |
| **`SOUL.md` & `MEMORY.md` エディタ** | **「設定 → コンテキストとメモリ → メモリ文書」**で話し方（`SOUL.md`）と参照ノート（`MEMORY.md`）を管理できます。ドラッグ＆ドロップで下書きを確認してから Strata 専用プロファイルコピーへ保存でき、作成・閲覧・編集・削除に対応します（各 UTF-8 最大 64 KiB、ローカルチャットおよびローカルネイティブモデルを使うエージェントへ各先頭 4,000 文字まで反映）。 |
| **Hakua チャットでの Agent memory 参照** | **「設定 → ツール」**で Agent memory を有効にすると、Hakua メモリチャットで登録済みワークスペースを選び、**そのターン限定で**ノートを参照できます。Hakua への要約保存は独立して切り替えられ、2 つの保存先は個別に管理されます。 |
| **Strata 0.2.24 統合 + CUDA 0.9.0** | [公式 Strata 0.2.24](https://github.com/Niko1221/Strata/releases/tag/v0.2.24) のワークスペース検索、SQLite ローカルメモリ、画面を見て操作するブラウザー（個別切替可）、アーカイブチャット保持（7日後自動削除は任意設定）を継承。CUDA 0.9.0 エンジンでは Hy4-Flash GGUF 読み込みと Inkling2 の KV キャッシュ形式選択・拡張に対応します。 |
| **Control 0.7.1 & RustXNG 0.40.1** | プライベートメモリ要求経路の後方互換修正を含む Control 0.7.1 と、SHA-256 検証済みのローカル検索サービス **RustXNG v0.40.1** を同梱しています。 |

## インストールと上書き更新（Windows x64）

1. 実行中の生成を終え、**タスクトレイから Strata を終了**します。
2. 普段お使いの Windows アカウントでインストーラーを実行してください。モデルライブラリ、プロファイル、設定、チャット履歴はそのまま保持されます。
3. 署名なしリリースのため手動更新となります。ダウンロード後は `SHA256SUMS.txt` で整合性を確認してください（モデルの重みは別途用意します）。

- **[Windows x64 インストーラー (`Strata-0.10.0-windows-x64-setup.exe`)](https://github.com/zapabob/Strata/releases/download/v0.10.0/Strata-0.10.0-windows-x64-setup.exe)**
- **[オフライン版 (`Strata-0.10.0-windows-x64.tar.7z`) と SHA-256](https://github.com/zapabob/Strata/releases/tag/v0.10.0)** *(セットアップ EXE と CUDA 0.9.0 コンポーネントを収録)*
- **[Windows 導入手順](docs/HAKUA_INSTALL.md)** · **[モデル一覧](docs/MODELS.md)** · **[バージョン別の検証記録](docs/HAKUA_RELEASE.md)**

## Hakua 独自の機能

### メモリ文書（`SOUL.md` / `MEMORY.md`）

**「設定 → コンテキストとメモリ → メモリ文書」**へ `SOUL.md`（ペルソナ・話し方）や `MEMORY.md`（参照ノート）をドロップし、下書きを確認して保存します。ファイル名の大文字・小文字は問わず、操作は Strata 内の専用コピーにのみ反映されます。

### ワークスペース限定 Agent memory リコール

**「設定 → ツール」**で Agent memory を有効にしたあと、Hakua メモリチャットで対象ワークスペースとそのターンの参照許可を選ぶと、関連するワークスペースノートを回答に活用できます。Hakua 要約の保存可否とは独立しているため、記録と削除を明確に分離できます。

### モデル・エンジン・スキル

- **モデルとハードウェア**: モデルごとの設定、GPU の役割指定、Inkling 生成時のループ抑制（Loop Entropy Guard）、Inkling2-OS 接続を引き継いでいます。
- **スキルと手順学習**: **「スキル」**画面で `SKILL.md` 手順書を取り込んで編集でき、完了タスクからの手順学習や必要時の自動検索を選べます。[スキルの使い方](docs/WORKFLOW_SKILLS.md)

### RustXNG への敬意とクレジット

ローカルでのウェブ検索には、**sahenjp** さんと開発者の方々によるオープンソースメタ検索エンジン **RustXNG v0.40.1**（GitLab ソースからビルド・SHA-256 検証済み）を同梱しています。検索サービスはこの PC 上で動作し、有効にした検索先へクエリを送ります。配布物には AGPL-3.0-or-later に基づく対応ソースを収録しています。

- [RustXNG プロジェクト](https://github.com/RustXNG/RustXNG) · [ソースミラー](https://gitlab.com/sahenjp/rustxng-mirror) · [Strata MIT ライセンス](LICENSE)

---

<sub>構成バージョン: デスクトップ & Terminal `0.10.0` · Control `0.7.1` · CUDA エンジン `0.9.0` · RustXNG `0.40.1`。Strata 本体は MIT ライセンスで、モデルと同梱コンポーネントにはそれぞれの利用条件が適用されます。検証範囲と制約は [docs/HAKUA_RELEASE.md](docs/HAKUA_RELEASE.md) をご覧ください。</sub>
