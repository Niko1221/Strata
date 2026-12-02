# Hakua / Strata

[English](README.md) · [日本語](README.ja.md) · [简体中文](README.zh-CN.md) · [Deutsch](README.de.md) · [Français](README.fr.md) · [Español](README.es.md) · [Português](README.pt-BR.md) · [Polski](README.pl.md)

Hakua / Strata は Windows でローカルモデルを使うためのデスクトップアプリです。チャットやコードの編集に使え、許可したツールをエージェントに渡せます。対応する MoE モデルでは、重みを GPU メモリ、システム RAM、SSD に分けて配置できます。[元の Strata プロジェクト](https://github.com/Niko1221/Strata)

## Windows にインストール・上書きする

Strata をタスクトレイから終了し、普段使っている Windows アカウントで x64 インストーラーを実行します。上書き後も、これまでのモデル保存先、チャット、設定を使えます。オフライン版には同じインストーラーと、標準・Inkling 用の CUDA エンジンが入っています。モデルの重みは別途入手してください。[Windows インストーラー](https://github.com/zapabob/Strata/releases/download/v0.8.15/Strata-0.8.15-windows-x64-setup.exe) · [チェックサムとオフライン版](https://github.com/zapabob/Strata/releases/tag/v0.8.15) · [導入ガイド](docs/HAKUA_INSTALL.md)

## Inkling の CUDA 高速化・ループ思考エントロピー安定化・RustXNG

0.8.15 では、[sergiogmn 版 Cyber GGUF](https://huggingface.co/sergiogmn/Inkling-2-Mini-Cyber-GGUF) 4種（`Cyber-AP-Q3_K_XL`, `Cyber-IQ4_NL`, `Cyber-Q6_K`, `Cyber-Q8_0`）を [Abiray 版 Unbound v3.1 GSQ-RCO GGUF](https://huggingface.co/Abiray/Inkling-2-Mini-Unbound-Uncensored-v3.1-GSQ-RCO-GGUF) 4種と並べて Inkling モデル一覧に追加しました。さらに、`zapabob/elastic-looped-transformer` 準拠のオプトイン **ループトランスフォーマー思考ループ・エントロピー発散抑制機構**（`STRATA_INK_LOOP_GUARD`、`K=128` で実測 `1.025 µs/token`・プレフィル負荷 `0.0%`・通常トークン `KL=0.0`）、**SakanaAI ShinkaEvolve 着想の多島パレート進化的最適化**（`tools/evolution/inkling_loop_evolve.py`）、および GitLab（`sahenjp/rustxng-mirror`）由来 **RustXNG** による AI エージェント検索対応を組み込みました。0.8.14 の `--gpu-roles` 分割起動および 0.8.13 の CUDA 13.5 一括転送最適化（RTX 5060 Ti + RTX 3080 で1行転送中央値 `521 → 128 µs`、Pagoda 8,171 トークンで両 GPU `321.79 / 31.01 tokens/s`、5060 Ti 単体 `506.90 / 47.13 tokens/s`）も維持しています。GPU 実測値は 0.8.13 での測定であり、0.8.15 では再測定していません。[測定条件](docs/HAKUA_RELEASE.md#0815-windows-candidate)

## モデルと会話コンテキストを選ぶ

**Qwen3.8-Flash-Next → Swift IQ2_XS** などのカタログモデルは、「モデル」で会話コンテキストを選び、ダウンロード容量を確認してから読み込みます。0.8.12 では、モデルをまだ取得していないときに共通の準備処理が `name 'ready_dir' is not defined` で止まる問題を修正しました。Inkling SC117 を使う場合は、手元の重みに合う SQ-10、SQ-15、SQ-20 を選んでください。

**Inkling 2 Mini CHiPS** を直接使うには、Inkling 用 CUDA エンジンを導入し、「モデル」→「ローカルのモデルファイルを使う」から完全な `.strata` ファイルを選んで、ファイルの確認と読み込みに進みます。後から会話コンテキストを変えるときは、同じカスタムモデルを選んで読み込み直すと、元のファイルやフォルダーを再利用できます。Inkling の設定上限は **1M（1,048,576 トークン）** です。実際に扱える入力長は、エンジンと空きメモリに左右されます。[CHiPS の導入手順](docs/HAKUA_INSTALL.md#inkling-2-mini-chips) · [モデル配布元](https://huggingface.co/Kujira/Inkling-2-Mini-Strata-CHiPS-Abliterated) · [実機での検証範囲](docs/HAKUA_RELEASE.md)

**fqoir 版 GSQ-RCO-IQ3_S OpenUncensored** は、11.43 GB の GGUF を `start-inkling-gguf.ps1` で起動します。「設定」→「モデル」で OpenAI Chat Completions のカスタム接続を追加し、`http://127.0.0.1:18512/v1` を指定すると、チャットのモデル選択に表示されます。推論にはこの PC の GPU と llama.cpp を使います。[GGUF と画像プロジェクター](https://huggingface.co/fqoir/Inkling-2-Mini-GSQ-RCO-IQ3_S-OpenUncensored-GGUF) · [起動コマンドと GPU の選び方](docs/HAKUA_INSTALL.md#inkling-gsq-rco-iq3_s-gguf)

**Abiray 版 Unbound v3.1 GSQ-RCO GGUF** と **sergiogmn 版 Cyber GGUF** は、Inkling のモデル一覧から `Unbound-v3.1-IQ3_S`、`IQ3_XXS`、`Q2_K_XL`、`IQ2_S`、`Cyber-AP-Q3_K_XL`、`Cyber-IQ4_NL`、`Cyber-Q6_K`、`Cyber-Q8_0` を選びます。いずれも発行元の1コミットへサイズ・SHA-256 固定でダウンロードされます。思考ループのエントロピー発散抑制や出力ベクトルの射影幾何ゼロ内積直交化（`<v', u> = 0`）をプレフィル・tok/s 劣化なしで有効にしたい場合は `STRATA_INK_LOOP_GUARD=auto`（または `_docs/2026-12-02_inkling-loop-evolve-receipt.json` の進化的最適化済みプリセット）や `STRATA_INK_OUTPUT_ORTHO=mean|prev|loop` を指定します。ネイティブ経路での生成品質は未測定なので、回答がおかしい場合はローカルの llama.cpp 接続を使ってください。[サイズと制限](docs/MODELS.md#inkling-2-mini) · [カード役割の指定](docs/MULTI_GPU.md)

32K 設定での生成速度は、RTX 5060 Ti 16 GB 単体で **44.06 トークン/秒**、RTX 3080 10 GB を加えた2枚で **8.92 トークン/秒**でした。どちらも計測した3回すべてで 1 から 50 まで正しく数え、青と緑の画像を識別できました。この構成で短いチャットを使うなら、5060 Ti 単体が速く動きます。[測定条件と長い入力の結果](docs/HAKUA_RELEASE.md)

同じ2枚で **1M** を選ぶと、fqoir 版は **690、2,612、10,291 トークン**の入力に埋め込んだ確認コードを、いずれも正確に返しました。最長の入力を読むのにかかった時間は28分4秒です。100万トークンを実際に入力した場合の動作は未検証です。[入力長ごとの実測](docs/HAKUA_RELEASE.md)

Inkling2-OS 1.5.2 でモデルを管理している場合は、OpenAI Chat Completions のカスタム接続「Inkling2 CUDA Engine (local)」に `http://127.0.0.1:18083/v1` を指定し、そこで表示されたモデルを選びます。ブリッジが待機中なら、最初のチャットでモデルが起動します。[接続手順](docs/HAKUA_INSTALL.md#connect-to-inkling2-os)

## 作業手順を再利用する

「設定」→「ツール」の「スキルを必要なときに検索」をオンにすると、エージェントが保存済みの手順を必要に応じて読み込めます。「スキル」では、完了した作業からの学習と、自動適用を個別に選べます。手順は `SKILL.md` として編集できます。補助エージェント、ファイル操作、`/goal` にもそれぞれ設定があります。Harness が応答待ちのターンを終了した後は、同じチャットで再送できます。[ワークフローの使い方](docs/WORKFLOW_SKILLS.md)

Hakua 本体は [MIT ライセンス](LICENSE)です。モデルと同梱コンポーネントには個別の利用条件があります。実機の測定値、DS4 の対応範囲、各コンポーネントの版は[リリース記録](docs/HAKUA_RELEASE.md)で確認できます。
