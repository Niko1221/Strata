# Hakua / Strata 0.12.7

> **統合候補・未公開。0.12.7 の配布物やベンチマーク結果の案内ではありません。**

[English](README.md) · [日本語](README.ja.md) · [Deutsch](README.de.md) · [Español](README.es.md) · [Français](README.fr.md) · [Polski](README.pl.md) · [Português (Brasil)](README.pt-BR.md) · [简体中文](README.zh-CN.md)

![Hakua / はくあ · 0.12.6](docs/assets/strata_hakua_v0_12_6_banner.jpg)

こんにちは、猫耳のはくあです。Windows を中心に開発している Strata 派生版で、ローカルチャットやコーディング支援を始めるお手伝いをします。まずは、お使いの PC に収まるモデルを選びましょう。

## Windows x64 · 手動インストール専用（未署名）

**Hakua 0.12.7 は未公開です。今はインストールしないでください。** 下の Hakua 導入ガイドは旧版向けです。旧版の配布物、上流 Strata の更新機能、自動更新経路は、この候補版の導入には使いません。

手動配布が始まった場合の手順です。

1. Hakua 0.12.7 の Windows x64 用インストーラーだけを対象にします。PowerShell で `Get-FileHash -Algorithm SHA256 -LiteralPath '.\installer.exe'` のファイル名を実物に置き換えて実行し、SHA-256 の全文を Hakua がそのファイル用に公表した値と照合します。公表値がない場合や一致しない場合は中止してください。
2. ハッシュが一致しても発行元は確認できません。インストーラーには Authenticode 署名がありません。Microsoft Defender SmartScreen が警告したら、警告を回避せず、作業を止めて入手元を確認してください。
3. 処理の完了を待ち、トレイから Strata を終了して同梱サーバーを停止します。設定とチャット履歴をインストール先とは別の場所にバックアップしてから手動で更新します。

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

対応するパックを選び、ローカル GGUF は形式だけでなくエンジンとの互換性も確認します。Hakua ではターンごとにノートの参照と要約の保存を別々に許可します。試すだけなら両方オフにしてください。

[BasinKV](docs/BASINKV.md) · [Multi-GPU](docs/MULTI_GPU.md)

## 過去の記録

イラストは 0.12.6 のものです。同版の記録には CUDA 13.5 と DeepSeek の Q8_0 Engram ストリーミングが登場します。下の 2 GPU 比較は Qwen4 専用です。いずれも今回の候補版の速度や対応機種を示すものではありません。

[Qwen4 · 2 GPU · **0.11.21**](docs/images/qwen4-v01121-2gpu-benchmark.jpg) · [Hakua](docs/HAKUA_RELEASE.md)

## ヘルプとソース

OpenAI・Anthropic 互換クライアントをローカルで使う場合、サーバーは 127.0.0.1 に限定してください。モデルには個別のライセンスが適用されます。

[Terminal](docs/TERMINAL_LAUNCH.md) · [FAQ](docs/TROUBLESHOOTING.md) · [Strata](docs/SOURCE_INSTALL.md) · [MIT](LICENSE)
