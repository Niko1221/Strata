# Hakua / Strata

[English](README.md) · [日本語](README.ja.md) · [简体中文](README.zh-CN.md) · [Deutsch](README.de.md) · [Français](README.fr.md) · [Español](README.es.md) · [Português](README.pt-BR.md) · [Polski](README.pl.md)

![Hakua / Strata v0.8.15](_docs/2026-12-02_hakua-v0815-release-cute.jpg)

Hakua / Strata は Windows でローカルモデルを使うためのデスクトップアプリです。チャットやコードの編集に使え、許可したツールをエージェントに渡せます。対応する MoE モデルでは、重みを GPU メモリ、システム RAM、SSD に分けて配置できます。[元の Strata プロジェクト](https://github.com/Niko1221/Strata)

## RustXNG への敬意と感謝

高速でプライバシーを尊重する Rust 製メタ検索エンジン **[RustXNG](https://github.com/RustXNG/RustXNG)**（開発者 **sahenjp** 氏、および GitLab ミラー **[sahenjp/rustxng-mirror](https://gitlab.com/sahenjp/rustxng-mirror)**、AGPL-3.0-or-later）に深い敬意と感謝を表します。40 検索エンジン対応・エンジン別サーキットブレーカー・クロスエンジンランキング・ローカル Content/MCP API を備えた RustXNG のおかげで、外部 API キーやトラッキングなしに AI エージェントのローカル Web 検索が実現できています。Hakua 0.8.15 では GitLab ミラー（タグ `v0.40.1`、コミット `86d190c3`）からビルド・SHA-256 検証した **RustXNG v0.40.1**（AGPL 対応ソース同梱）を搭載し、AI エージェント検索へ直結しています。

## Windows にインストール・上書きする

Strata をタスクトレイから終了し、普段使っている Windows アカウントで x64 インストーラーを実行します。上書き後も、これまでのモデル保存先、チャット、設定を使えます。オフライン版には同じインストーラーと、標準・Inkling 用の CUDA エンジンが入っています。モデルの重みは別途入手してください。[Windows インストーラー](https://github.com/zapabob/Strata/releases/download/v0.8.15/Strata-0.8.15-windows-x64-setup.exe) · [チェックサムとオフライン版](https://github.com/zapabob/Strata/releases/tag/v0.8.15) · [導入ガイド](docs/HAKUA_INSTALL.md)

## Inkling-2-Mini v0.8.15：Cyber / Unbound v3.1・ループ思考エントロピー抑制・射影幾何ゼロ内積直交化・ShinkaEvolve

- **カタログ追加**: [sergiogmn 版 Cyber GGUF](https://huggingface.co/sergiogmn/Inkling-2-Mini-Cyber-GGUF) 4種（`Cyber-AP-Q3_K_XL`, `Cyber-IQ4_NL`, `Cyber-Q6_K`, `Cyber-Q8_0`）と [Abiray 版 Unbound v3.1 GSQ-RCO GGUF](https://huggingface.co/Abiray/Inkling-2-Mini-Unbound-Uncensored-v3.1-GSQ-RCO-GGUF) 4種をサイズ・SHA-256 固定で一覧に追加しました。
- **ループ思考エントロピー発散抑制（`STRATA_INK_LOOP_GUARD`）＆出力ベクトル射影幾何ゼロ内積直交化（`STRATA_INK_OUTPUT_ORTHO`）**: `zapabob/elastic-looped-transformer` 準拠の正規化エントロピー下限・Top-2 マージン・2階エントロピー曲率 $\Delta^2 H$・4-gram 周期検出と、厳密な射影直交化 $\langle v', u \rangle = 0$ を C++20 候補空間で実装。GUI の **「設定 → サービング」** から直接選択可能（`off / auto / elt / strict` および `off / mean / prev / loop`）。既定は `off`（完全ビット一致）、プレフィル負荷 `0.0%`、デコード処理 `1.3 µs/tok`、通常トークン `KL=0.0`。
- **SakanaAI ShinkaEvolve 着想の多島パレート進化的最適化**: `tools/evolution/inkling_loop_evolve.py` によりホールドアウト認証済みプリセットを生成（`_docs/2026-12-02_inkling-loop-evolve-receipt.json`）。
- **マルチ GPU・0.8.13 履歴実測**: 0.8.14 の `--gpu-roles` と 0.8.13 の CUDA 13.5 一括転送最適化（RTX 5060 Ti + RTX 3080 で1行転送中央値 `521 → 128 µs`、Pagoda 8,171 トークンで両 GPU `321.79 / 31.01 tokens/s`、5060 Ti 単体 `506.90 / 47.13 tokens/s`）を維持しています。GPU 実測値は 0.8.13 の記録であり 0.8.15 では再測定していません。[測定条件](docs/HAKUA_RELEASE.md#0815-windows-candidate)

## 作業手順を再利用する

「設定 → ツール」の「スキルを必要なときに検索」をオンにすると、エージェントが保存済みの手順を必要に応じて読み込めます。「スキル」では学習と自動適用を個別に設定できます。[ワークフローの使い方](docs/WORKFLOW_SKILLS.md)

Hakua 本体は [MIT ライセンス](LICENSE)です。RustXNG は AGPL-3.0-or-later（対応ソース同梱）です。モデルと同梱コンポーネントには個別の利用条件があります。[リリース記録](docs/HAKUA_RELEASE.md)
