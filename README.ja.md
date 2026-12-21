# Hakua / Strata

> Windows 版の `Strata-0.13.1-windows-x64-setup.exe` は未公開のテスト候補です。

## Muse-Glimmer をローカルで試す

[12月22日の実装・検証記録](_docs/2026-12-22_muse-qsa-engram-integration_Codex.md) に、QSA、Q8_0、トークナイザーと2枚の GPU での検証結果をまとめました。QSA を有効にした開発版 MoE-4 は、反復入力でプリフィル366.87、生成163.42トークン/秒でした。Python の生成では約25.73トークン/秒です。65地点の全語彙スコアが Dense と一致しました。別の[日本語64トークンの試験](docs/muse-ppl-20261222.json)では、Q4_K の Dense と MoE-4 がともに PPL 6.5572、KL 0、コサイン類似度 1.0 でした。他エンジンとの同条件比較は未完了です。

開発版は上流 [v0.2.36.1](https://github.com/Niko1221/Strata/releases/tag/v0.2.36.1) を取り込んでいます。Hakua のアプリ、Terminal、Control、ネイティブエンジンのバージョンは共通です。公開版のインストーラーは下にあります。

[実行手順](docs/MUSE_MOE4.md) に沿って、モデル一覧で Muse-Glimmer を選び、メインと補助の GPU を指定します。Q4_K の通常版と MoE-4 版を比較できます。日本語の計算問題では、復旧後にハッシュを確認した両モデルが「2」と答えました。以前にハッシュが変わったファイルは使わないでください。

| 初期 Q4_K 開発版（QSA オフ） | 入力処理（トークン/秒） | 生成（トークン/秒） |
| --- | ---: | ---: |
| Dense | 173.14 | 26.59 |
| MoE-4 | 174.21 | 26.70 |

[RTX 3080 と RTX 5060 Ti での記録](docs/CUDA_MUSE_135.md#resident-30b-on-21-december) です。512 入力・32 出力をウォームアップ後に 3 回測った中央値です。5 入力の先頭予測は語彙全体のスコアが一致しました。目標の 2,000／150 には届いていません。[実用試験](docs/MUSE_MOE4.md#practical-generation-tasks) の Python は 22 件を通過しました。初回は Pagoda が途中で止まり、下記の再試験で完走しました。

[Q8_0 版の変換・学習・チャット](docs/MUSE_MOE4.md#q8_0-on-four-experts) では、Julietta が第 0 層の 4 個の専門家を GPU の処理単位に割り当てます。次トークンの候補は本体が逐次照合します。全専門家を使うため、この構成では RAM も必要です。Q4_K の [Top-3 実験](docs/MUSE_MOE4.md#julietta-top-3) は別設定です。

### MoE-4 の実用ベンチマーク

Ryzen 5 5500F、RTX 3080 と RTX 5060 Ti で QSA を有効にし、各課題を1回ずつ実行しました。Dense と全生成 ID が一致しました。リンク先の HTML はモデルが生成した JavaScript を含みます。

[同一条件での計測結果](docs/bench-results/muse-20261222/verification.json) · [Pagoda Bench](https://artificialanalysis.ai/microevals/pagoda-bench-1788018029907) · [π > 3.05](docs/bench-results/muse-20261222/pi-proof.txt)

[Muse-Glimmer 1.5 30B MoE-4 Q4_K の実験版](https://huggingface.co/zapabobouj/Muse-Glimmer-1.5-30B-MoE4-GGUF) は全4エキスパートを使います。下表の実用試験では、プリフィル 2,000、デコード 150 トークン/秒はともに未達です。ほかのエンジンに対する 2.2 倍の高速化も確認できていません。

入力と出力はトークン数、速度はトークン/秒です。入力処理に最初の予測を含め、生成速度は残りのトークン数を所要時間で割りました。モデル読み込みは除外しています。

| 課題 | 入力 | 出力 | Dense 入力処理 | Dense 生成 | MoE 入力処理 | MoE 生成 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| パゴダ | 1,691 | 8,984 | 263.89 | 19.69 | 268.12 | 19.71 |
| ペリカン自転車 | 162 | 2,293 | 284.16 | 23.53 | 282.57 | 23.44 |
| π > 3.05 の証明 | 219 | 796 | 237.50 | 23.97 | 237.79 | 23.90 |
| Python 駐車料金 | 235 | 106 | 287.43 | 19.63 | 284.78 | 19.51 |

起動確認を含む [12,181 個の出力 ID](docs\bench-results\muse-20261222/generated-ids.json) と5問の入力末尾の全語彙スコアが Dense と一致しました。[π の証明](docs\bench-results\muse-20261222/pi-proof.txt) は内接正十二角形と平方根の上下界を使い、π の小数展開を仮定していません。[Python の回答](docs\bench-results\muse-20261222/python-response.txt) は22件の境界値テストを通過しました。画像はこの環境での描画結果です。公式スコアはありません。

#### Pagoda Bench

![五重塔のベンチマーク](docs/bench-results/muse-20261222/pagoda.png)

8,984トークンを出力。生成 19.71 tok/s。 五重塔と庭園を表示できました。コンソールエラーはありません。庭園の配置は読み込みごとに変わります。夜景は9,711ボクセル、白飛びした昼の画面は9,732ボクセルでした。どちらも指定の15,000～30,000に届かず、指定外の RenderPass と OutputPass も使用しています。 [日中の画面](docs/bench-results/muse-20261222/pagoda-day.png)

[HTML](docs/bench-results/muse-20261222/pagoda.html) · [未加工の応答](docs/bench-results/muse-20261222/pagoda-raw.txt)

#### ペリカン自転車

![自転車に乗るペリカン](docs/bench-results/muse-20261222/pelican.png)

2,293トークンを出力。生成 23.44 tok/s。 白い鳥の長いくちばしと赤い自転車の前後輪を確認できます。前かごはハンドルから離れて見えます。SVGは76要素です。

[SVG](docs/bench-results/muse-20261222/pelican.svg) · [未加工の応答](docs/bench-results/muse-20261222/pelican-raw.txt)

### Muse MoE から DeepSeek V4.1 Flash 1214 を使う

統合 CUDA エンジンから、変換済みの DeepSeek 専用パックを読み込みます。DeepSeek の語彙と DSE1 Engram を使います。Muse 用の QSA と Julietta の設定は引き継ぎません。HF で公開した Muse の重みに DeepSeek の重みは含まれていません。

ソースを置いたフォルダーで次を実行します。例の `strata.exe` と `hakua-ds4-local-c25` は手元の実行ファイルとパックの場所に合わせてください。

```powershell
$env:STRATA_MUSE_ENGINE = (Resolve-Path .\strata.exe).Path
$env:STRATA_MUSE_DSV41_1214 = (Resolve-Path .\hakua-ds4-local-c25).Path
python terminal/strata.py muse info --preset dsv41-1214
python terminal/strata.py muse chat --preset dsv41-1214 --gpus 0,1
```

GUI は **モデル → Muse MoE / DeepSeek V4.1 → DeepSeek V4.1 Flash · 1214** の順に選択します。GPU の順序とファイル確認結果を見てから読み込んでください。[設定とパック確認の範囲](docs/MUSE_MOE4.md#deepseek-v41-flash-1214-packs)も参照できます。

### QSAインデクサー

[tamanekokoro の QSA Indexer（固定版 fc97aa68）](https://huggingface.co/tamanekokoro/Muse-Glimmer-1.5-30B-QSA-Indexer/tree/fc97aa68ff2d75d56dc8699d5e116ee38484d62c) を GGUF とは別に取得します。Q4_K Dense、Q4_K MoE-4、Q8_0 MoE-4 で共通です。Python と Hugging Face CLI がある環境で、Strata のソース直下から初回のみ実行してください。

```powershell
hf download tamanekokoro/Muse-Glimmer-1.5-30B-QSA-Indexer model-qsa-indexer.safetensors --revision fc97aa68ff2d75d56dc8699d5e116ee38484d62c --local-dir .\muse-index
python tools/evolution/pack_muse_qsa.py .\muse-index\model-qsa-indexer.safetensors .\muse-index\muse.qsa
$env:STRATA_MUSE_QSA_INDEX = (Resolve-Path .\muse-index\muse.qsa).Path
```

同じ PowerShell から Strata を起動します。通常の GUI 起動でも使う場合は、ユーザー環境変数に絶対パスを保存してアプリを再起動するか、GGUF と同じフォルダーに `muse.qsa` を置きます。QSA は既定でオンです。

ログの `Muse QSA loaded` を全 GPU で合計して13層になれば読み込み成功です。4トークンを1ページとし、位置2,051で初めて513ページから512ページを選びます。短い入力ではページの絞り込みは起きません。

変換時に配布ファイルのハッシュを検証します。変換後は110,762,504バイト、SHA-256 は `6a02b82f7358457c283e3f8273013644b3778cf10bc0aac7bcfe85774287abba` です。

## 公開済みの Windows 版

> **Hakua 0.13.0 は、未署名の Windows x64 手動リリースとして公開されています。0.13.0a の All-Engines オールインワン パッケージも公開されています。**

[English](README.md) · [日本語](README.ja.md) · [Deutsch](README.de.md) · [Español](README.es.md) · [Français](README.fr.md) · [Polski](README.pl.md) · [Português (Brasil)](README.pt-BR.md) · [简体中文](README.zh-CN.md)

![Hakua / はくあ · 0.12.6](docs/assets/strata_hakua_v0_12_6_banner.jpg)

こんにちは、猫耳のはくあです。Windows を中心に開発している Strata 派生版で、ローカルチャットやコーディング支援を始めるお手伝いをします。まずは、お使いの PC に収まるモデルを選びましょう。

## Windows x64 · 手動インストール専用（未署名）

**Hakua 0.13.0 は公開されています。** [v0.13.0 リリース](https://github.com/zapabob/Strata/releases/tag/v0.13.0)には Windows x64 用セットアップと `SHA256SUMS` があります。0.12.7 系列の All-Engines パッケージは [v0.12.7a](https://github.com/zapabob/Strata/releases/tag/v0.12.7a) と [v0.12.7b](https://github.com/zapabob/Strata/releases/tag/v0.12.7b)、0.13.0 のオールインワン パッケージは [v0.13.0a](https://github.com/zapabob/Strata/releases/tag/v0.13.0a) にあります。

**All-Engines オールインワン パッケージも公開されています。** v0.12.7a と v0.12.7b は CUDA 13.5 ランタイム付きのエンジン実行ファイルを収録し、v0.13.0a は 0.1.84 エンジン コンポーネント、デスクトップ インストーラー、ポータブル ZIP をまとめた 0.13.0 のオールインワンです。

今回のリリースで加わったもの:

- **すべてのファミリーが 1 つのエンジンに。** `strata.exe --families` は `qwen4exp qwen35moe nemochonk muse-glimmer` を出力します。NemoChonk と Muse-Glimmer は 1 つのエンジンの中で振り分けられ、別実行ファイルだった `strata-nemochonk` はなくなりました。
- **Muse-Glimmer 1.5 30B。** 新しいファミリーです。52 ブロック、hidden 6656、ヘッドサイズ 128 で 32 個のクエリ ヘッドと 2 個の KV ヘッド、RoPE 500000、スライディング ウィンドウ（幅 2048）の層 3 つに全アテンション層 1 つ、そしてロジットのソフト キャップ。小さなテスト モデルでは、CUDA フォワード（C++20、CUDA 13.5）が CPU 参照と一致し、ロジットの最大相対差は RTX 5060 Ti（sm_120）で 2.74e-09、RTX 3080（sm_86）で 2.79e-09 でした。量子化した行列は GGUF ブロックのまま `iq_mmvq` を通ります。Q8_0/Q5_K のフィクスチャで最大相対差 0.00303、両カードで同じです。実在の Q4_K モデル 15.69 GB が両カードで動きました。
- **大きなモデルを小さなカードで。** Muse-Glimmer と NemoChonk は重みを VRAM、ピン留め RAM、RAM、NVMe のスピル ファイルに振り分けます。`--print-placement` は段ごとの判断表（行列数、バイト数、1 GiB あたりのコスト、1 トークンあたりの推定ミリ秒）を表示します。NemoChonk のプランナーは CPU レーンも見積もります。価格は実測した段のコストに基づきます。PCIe で 25 GB/s、NVMe の逐次読み出しで 6 GB/s、CPU のエキスパート レーンはコピーと同時に動かすと 1 トークンあたり 19.1 秒待った実測です。
- **初回読み込みプランナー。** 共通のナップサック プランナーが配置を一度決めて、モデルのそばの `knapsack_profile.bin` に保存します。次の読み込みではそれを読み戻し、`STRATA_KNAPSACK_REFRESH=1` で再計算します。
- **MXFP4 の重み。** CUDA の量子化カーネルが ggml の型 39（MXFP4）を読めるようになり、RTX 30 向けのソフトウェア経路もあります。パリティ検査で不正な値は RTX 5060 Ti と RTX 3080 の両方で 0 件、逆量子化は 256 種類の E8M0 指数バイトすべてでビット完全一致でした。
- **モデル ファイルのツール。** ストリーミング GGUF スプリッターは、DSV41 のファイルを trunk、Engram、MTP に（途中から再開できます）、NemoChonk のファイルを dense、experts、shared、MTP、DFlash2 に分けます。`--delete-consumed` は、すべてのバイトを書き終えたシャードを削除します。正確な dense-to-MoE エキスパート化ツールは、dense GGUF の FFN ブロックを配置用のエキスパート スタックに変えます。
- **モデルを見つける。** `strata models remote` と Models 画面の「Browse HF Hub」ダイアログは、エンジンが動かせる Hugging Face の GGUF リポジトリを一覧します。何もダウンロードせず、一覧はキャッシュされます。

この系列に含まれるその他のもの:

- Control 0.8.2 と hakua-memory 0.5.1（最新の PyPI リリース）。Memory45 のスコープと、ハーネスが読む Ebbinghaus スキーマは 0.4.0 から変わっていません。
- Windows 用 Irodori TTS v0.2.0。`208be31a` のソースを clang 22.1.8 でビルドしました（ワーカーは JSONL プロトコル 4 に応答します）。
- `strata::plan` の certified-KV プランナー。プランは、`2 * joint bound` が再計算したテーブルで観測したマージンを下回る場合にだけ受け入れます（Lean の `KVReload` 証明の仮定）。本番の Qwen4 経路は今も選択したすべてのページを取得します。
- `research/moe-routing` のオプトイン 16 エキスパート ルーティング。モデル設定の `moe_topk_select` と `moe_topk_denom` で、より多くのエキスパートを選び、先頭 N で割ることができます。既定は 8 つ選択して 8 で割るままです。
- ggml を使わずにビルドした CUDA 13.5 Windows エンジン。llama.cpp はテストの外部オラクルとしてだけ使い、エンジンにリンクもコピーもしません。`sm_70` から `sm_121` までをカバーします。`sm_70`、`sm_86`、`sm_120`、`sm_121` にはそれぞれ実測済みの既定スイッチ テーブルがあり、この Windows エンジンは `sm_86` と `sm_120` 向けにビルドしています。PQ2 スイープ（9 レイアウト、各 8 回、Holm 補正付きの正確な Wilcoxon 符号付き順位検定）では、最良のレイアウト `2x8x1` が RTX 5060 Ti で 98.9 us、既定の `4x4x1` が 214.7 us、RTX 3080 では 91.0 us 対 114.0 us（p = 0.0078）でした。無効な 4 レイアウトは除外しました。
- Volta（V100）: 公式エンジンは CUDA 12 です。CUDA 13.5 はコミュニティの `volta-forever` 回避策でのみ動きますが、サポート対象外です（ユーザー報告 1 件のみで、独立した再現はありません）。

0.13.0 は手動リリースです。更新は自動更新フィードではなく、リリースページから入手します。[Hakua 導入ガイド](docs/HAKUA_INSTALL.md)はまだ旧版向けの記述です。

インストールする前に:

1. Hakua 0.13.0 の Windows x64 用インストーラーまたはポータブル ZIP だけを使います。PowerShell で `Get-FileHash -Algorithm SHA256 -LiteralPath '.\installer.exe'` のファイル名を実物に置き換えて実行し、SHA-256 の全文を Hakua がそのファイル用に公表した値と照合します。公表値がない場合や一致しない場合は中止してください。
2. ハッシュが一致しても発行元は確認できません。インストーラーには Authenticode 署名がありません。Microsoft Defender SmartScreen が警告したら、作業を止めて入手元を確認してください。警告を回避しないでください。
3. 実行中のリクエストを完了し、トレイから Strata を終了して同梱サーバーを停止します。手動で更新する前に、設定とチャット履歴をインストール先の外へバックアップします。

モデルの重みは別途入手してください。上流の Windows・Linux・macOS 用インストーラーは Strata 0.2.34 用で、Hakua 用ではありません。

## アプリと端末、どちらから始める？

[Hakua · Windows x64](docs/HAKUA_INSTALL.md) · [上流 · Strata 0.2.34](docs/INSTALL.md)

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
