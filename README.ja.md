# Hakua / Strata

[English](README.md) · [日本語](README.ja.md) · [简体中文](README.zh-CN.md) · [Deutsch](README.de.md) · [Français](README.fr.md) · [Español](README.es.md) · [Português](README.pt-BR.md) · [Polski](README.pl.md)

Hakua / Strata は Windows でローカルモデルを使うためのデスクトップアプリです。チャットやコードの編集に使え、許可したツールをエージェントに渡せます。対応する MoE モデルでは、重みを GPU メモリ、システム RAM、SSD に分けて配置できます。[元の Strata プロジェクト](https://github.com/Niko1221/Strata)

## Windows にインストール・上書きする

Strata をタスクトレイから終了し、普段使っている Windows アカウントで x64 インストーラーを実行します。上書き後も、これまでのモデル保存先、チャット、設定を使えます。オフライン版には同じインストーラーと、標準・Inkling 用の CUDA エンジンが入っています。モデルの重みは別途入手してください。[Windows インストーラー](https://github.com/zapabob/Strata/releases/download/v0.8.12/Strata-0.8.12-windows-x64-setup.exe) · [チェックサムとオフライン版](https://github.com/zapabob/Strata/releases/tag/v0.8.12) · [導入ガイド](docs/HAKUA_INSTALL.md)

## モデルと会話コンテキストを選ぶ

**Qwen3.8-Flash-Next → Swift IQ2_XS** などのカタログモデルは、「モデル」で会話コンテキストを選び、ダウンロード容量を確認してから読み込みます。0.8.12 では、モデルをまだ取得していないときに共通の準備処理が `name 'ready_dir' is not defined` で止まる問題を修正しました。Inkling SC117 を使う場合は、手元の重みに合う SQ-10、SQ-15、SQ-20 を選んでください。

**Inkling 2 Mini CHiPS** を直接使うには、Inkling 用 CUDA エンジンを導入し、「モデル」→「ローカルのモデルファイルを使う」から完全な `.strata` ファイルを選んで、ファイルの確認と読み込みに進みます。後から会話コンテキストを変えるときは、同じカスタムモデルを選んで読み込み直すと、元のファイルやフォルダーを再利用できます。Inkling の設定上限は **1M（1,048,576 トークン）** です。実際に扱える入力長は、エンジンと空きメモリに左右されます。[CHiPS の導入手順](docs/HAKUA_INSTALL.md#inkling-2-mini-chips) · [モデル配布元](https://huggingface.co/Kujira/Inkling-2-Mini-Strata-CHiPS-Abliterated) · [実機での検証範囲](docs/HAKUA_RELEASE.md)

Inkling2-OS 1.5.2 でモデルを管理している場合は、OpenAI Chat Completions のカスタム接続「Inkling2 CUDA Engine (local)」に `http://127.0.0.1:18083/v1` を指定し、そこで表示されたモデルを選びます。ブリッジが待機中なら、最初のチャットでモデルが起動します。[接続手順](docs/HAKUA_INSTALL.md#connect-to-inkling2-os)

## 作業手順を再利用する

「設定」→「ツール」の「スキルを必要なときに検索」をオンにすると、エージェントが保存済みの手順を必要に応じて読み込めます。「スキル」では、完了した作業からの学習と、自動適用を個別に選べます。手順は `SKILL.md` として編集できます。補助エージェント、ファイル操作、`/goal` にもそれぞれ設定があります。Harness が応答待ちのターンを終了した後は、同じチャットで再送できます。[ワークフローの使い方](docs/WORKFLOW_SKILLS.md)

Hakua 本体は [MIT ライセンス](LICENSE)です。モデルと同梱コンポーネントには個別の利用条件があります。実機の測定値、DS4 の対応範囲、各コンポーネントの版は[リリース記録](docs/HAKUA_RELEASE.md)で確認できます。
