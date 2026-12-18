# Hakua / Strata 0.13.0

> **Hakua 0.13.0 は、未署名の Windows x64 手動リリースとして公開されています。0.13.0 の All-Engines オールインワン ZIP は準備中です。**

[English](README.md) · [日本語](README.ja.md) · [Deutsch](README.de.md) · [Español](README.es.md) · [Français](README.fr.md) · [Polski](README.pl.md) · [Português (Brasil)](README.pt-BR.md) · [简体中文](README.zh-CN.md)

![Hakua / はくあ · 0.12.6](docs/assets/strata_hakua_v0_12_6_banner.jpg)

こんにちは、猫耳のはくあです。Windows を中心に開発している Strata 派生版で、ローカルチャットやコーディング支援を始めるお手伝いをします。まずは、お使いの PC に収まるモデルを選びましょう。

## Windows x64 · 手動インストール専用（未署名）

**Hakua 0.12.7 は公開されています。** [v0.12.7 リリース](https://github.com/zapabob/Strata/releases/tag/v0.12.7)には Windows x64 用セットアップ、ポータブル ZIP、`SHA256SUMS` があります。

**Hakua 0.12.7a は準備中です。** All-Engines オールインワン パッケージになる予定です。8 つのエンジン実行ファイル（`strata`、`strata-q36`、`strata-hy4`、`strata-ling32`、`strata-inkling`、`strata-dsv41`、`strata_q38`、`strata-ergo`）、デスクトップ インストーラー、インストール手順メモを 1 つの ZIP にまとめ、対応するエンジン コンポーネント フォルダーも含みます。まだ何もダウンロードできません。公開されるまでは 0.12.7 をお使いください。

このリリース系列に含まれるもの:

- Control 0.8.2 と hakua-memory 0.5.1（最新の PyPI リリース）。Memory45 のスコープと、ハーネスが読む Ebbinghaus スキーマは 0.4.0 から変わっていません。
- Windows 用 Irodori TTS v0.2.0。`208be31a` のソースを clang 22.1.8 でビルドしました（ワーカーは JSONL プロトコル 4 に応答します）。
- `strata::plan` のネイティブ certified-KV プランナー。整数プランは、`2 * joint bound` が再計算したテーブルで観測したマージンを下回る場合にだけ受け入れます（Lean の `KVReload` 証明の仮定）。本番の Qwen4 経路は今も選択したすべてのページを取得します。
- `research/moe-routing` のオプトイン 16 エキスパート ルーティング。モデル設定の `moe_topk_select` と `moe_topk_denom` で、より多くのエキスパートを選び、先頭 N で割ることができます。既定は 8 つ選択して 8 で割るままです。
- ggml を使わずにビルドした CUDA 13.5 Windows エンジン。llama.cpp はテストの外部オラクルとしてだけ使い、エンジンにリンクもコピーもしません。
- `sm_70` から `sm_121` までの CUDA 対応。検証は世代ごとに異なります。`sm_70`、`sm_86`、`sm_120`、`sm_121` にはそれぞれ実測済みの既定スイッチ テーブルがあり、他の世代は計測がはるかに少ない共通経路で動きます。ここの Windows エンジンは `sm_86` と `sm_120` 向けにビルドしています。
- PQ2 カーネル スイープ（`engine/tests/pq2_sweep.py`、9 レイアウト、各 8 回、Holm 補正付きの正確な Wilcoxon 符号付き順位検定）。RTX 5060 Ti では最良のレイアウト `2x8x1` が 98.9 us、既定の `4x4x1` は 214.7 us でした。RTX 3080 では調整済みレイアウトが 91.0 us、既定は 114.0 us でした（p = 0.0078）。無効な 4 レイアウトは除外しました。
- Volta（V100）: 公式エンジンは CUDA 12 です。CUDA 13.5 はコミュニティの `volta-forever` 回避策でのみ動きますが、サポート対象外です（ユーザー報告 1 件のみで、独立した再現はありません）。

0.12.7 は手動リリースです。更新は自動更新フィードではなく、リリースページから入手します。[Hakua 導入ガイド](docs/HAKUA_INSTALL.md)はまだ旧版向けの記述です。

インストールする前に:

1. Hakua 0.12.7 の Windows x64 用インストーラーまたはポータブル ZIP だけを使います。PowerShell で `Get-FileHash -Algorithm SHA256 -LiteralPath '.\installer.exe'` のファイル名を実物に置き換えて実行し、SHA-256 の全文を Hakua がそのファイル用に公表した値と照合します。公表値がない場合や一致しない場合は中止してください。
2. ハッシュが一致しても発行元は確認できません。インストーラーには Authenticode 署名がありません。Microsoft Defender SmartScreen が警告したら、作業を止めて入手元を確認してください。警告を回避しないでください。
3. 実行中のリクエストを完了し、トレイから Strata を終了して同梱サーバーを停止します。手動で更新する前に、設定とチャット履歴をインストール先の外へバックアップします。

モデルの重みは別途入手してください。上流ガイドの Windows・Linux・macOS 用インストーラーは Strata 0.2.32 用で、Hakua 用ではありません。

## アプリと端末、どちらから始める？

[Hakua · Windows x64](docs/HAKUA_INSTALL.md) · [上流 · Strata 0.2.32](docs/INSTALL.md)

Strata Terminal を導入済みなら、ダウンロード前に計画を表示して GPU・ディスク空き容量・コンテキスト長を確認できます。最後のコマンドは接続先の一覧を表示するだけで、サーバーは起動しません。

```sh
strata launch --plan --family qwen --model q2_0
strata connect
```

## モデルとメモリ

- [上流](docs/MODELS.md): Qwen3.8-Flash-Next · Qwen3.6-35B-A3B
- [GGUF](docs/AI_REFERENCE.md): ISTA-DASLab → Unsloth → Gyro

対応するパックを選びます。ローカルの GGUF ファイルは、形式だけでなくエンジンとの互換性も確認してください。Hakua ではターンごとに、ノートの参照許可と要約の保存許可を分けています。試すだけなら両方オフにしてください。

[BasinKV](docs/BASINKV.md) · [Multi-GPU](docs/MULTI_GPU.md)

## 過去の記録

イラストは 0.12.6 のものです。同版の記録には CUDA 13.5 と DeepSeek の Q8_0 Engram ストリーミングが登場します。下の 2 GPU 比較は Qwen4 専用です。いずれも今回のリリース系列の速度や対応機種を示すものではありません。

[Qwen4 · 2 GPU · **0.11.21**](docs/images/qwen4-v01121-2gpu-benchmark.jpg) · [Hakua](docs/HAKUA_RELEASE.md)

## ヘルプとソース

OpenAI・Anthropic 互換クライアントをローカルで使う場合、サーバーは 127.0.0.1 に限定してください。モデルには個別のライセンスが適用されます。

[Terminal](docs/TERMINAL_LAUNCH.md) · [FAQ](docs/TROUBLESHOOTING.md) · [Strata](docs/SOURCE_INSTALL.md) · [MIT](LICENSE)
