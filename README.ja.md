# Hakua / Strata

[English](README.md) · [日本語](README.ja.md) · [简体中文](README.zh-CN.md) · [Deutsch](README.de.md) · [Français](README.fr.md) · [Español](README.es.md) · [Português](README.pt-BR.md) · [Polski](README.pl.md)

Hakua / Strata は、[Niko1221/Strata](https://github.com/Niko1221/Strata) を基にした Windows 向けフォークです。チャット、コーディング、エージェント作業をローカルモデルで実行できます。対応する MoE モデルでは、ネイティブエンジンが Expert の重みを VRAM、システム RAM、SSD に配置できます。

## Windows へのインストール

[Hakua の最新リリース](https://github.com/zapabob/Strata/releases/latest)から、ユーザー単位の Windows インストーラーを取得します。CUDA エンジンとモデルの重みは別配布です。Inkling 2 Mini の SC117 パックを使う場合は、「モデル」で対応する SQ-10、SQ-15、SQ-20 を選び、空きメモリーに合うコンテキスト長を設定してください。[Windows の導入ガイド](docs/HAKUA_INSTALL.md)

## Inkling 2 Mini CHiPS

Inkling2-OS 1.5.2を使う場合は、OpenAI Chat Completionsのカスタム接続「Inkling2 CUDA Engine (local)」に `http://127.0.0.1:18083/v1` を設定します。ログオン時に待機するブリッジが、Strataから最初の推論を依頼されたときに保存先のモデルを読み込みます。[接続の手順](docs/HAKUA_INSTALL.md#connect-to-inkling2-os)

Strataで直接読み込む場合は、[Inkling用CUDAエンジン](docs/HAKUA_INSTALL.md#inkling-2-mini-chips)を入れ、「モデル」→「ローカルのモデルファイルを使う」からCHiPSの `.strata` ファイルを指定します。0.8.10では完全なCHiPS SQv2パックをRTX 5060 Ti 16 GBで検証しました。[モデル配布ページ](https://huggingface.co/Kujira/Inkling-2-Mini-Strata-CHiPS-Abliterated) · [検証記録](_docs/2026-11-29_strata-v089-chips-gui_Codex.md)

## 作業手順をスキルとして再利用する

「設定」→「ツール」の「スキルを必要なときに検索」をオンにすると、エージェントは全件一覧を受け取らず、必要な手順だけ検索して読み込みます。「スキル」画面では、完了した作業からの学習と、保存した手順の自動適用を個別に切り替えられます。手順は編集可能な `SKILL.md` として保存されます。自動適用は名前、起動フレーズ、ワークスペースの条件を確認します。「スキル」「補助エージェント」「ファイル操作」「目標」はそれぞれ個別に設定できます。[ワークフローの使い方](docs/WORKFLOW_SKILLS.md)

Harness が応答しなくなったときは、デスクトップがそのターンを終了し、同じチャットから再送できます。DS4 の起動経路も利用できます。検証範囲とコンポーネントの互換性は[リリース記録](docs/HAKUA_RELEASE.md)を参照してください。Hakua 本体は [MIT ライセンス](LICENSE)で配布します。モデルと同梱コンポーネントには個別の利用条件があります。
