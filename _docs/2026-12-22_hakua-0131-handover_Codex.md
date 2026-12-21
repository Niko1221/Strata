# Hakua 0.13.1 実装ログと引き継ぎ

2026年12月22日、日本時間。対象は Windows x64 と Ubuntu x86_64 の CUDA 版。

## 到達点

[本体の統合コミット](https://github.com/zapabob/Strata/commit/ad5c5aa21800c5e5d2452ab1694043e0c4fa2d82) を main に反映した。上流 v0.2.37 を両親の履歴が残る形で取り込み、アプリ、Terminal、Control、エンジンを 0.13.1 に統一した。各言語の README は同じ版のバナーを使用する。

[MoE-4 Q4_K の重みと実用試験](https://huggingface.co/zapabobouj/Muse-Glimmer-1.5-30B-MoE4-GGUF) は公開済み。次に確認する項目は配布版の C ドライブへの導入、CUDA 2 形状の実物照合、リリースの取得試験。下記の速度目標は未達。

## 今日の変更

| 時刻 | コミット | 変更 |
| --- | --- | --- |
| 01時台 | `75626913d`, `2e9ac7701` | QSA、投機的デコードの検証、Q4_K の品質比較と Indexer の説明を統合 |
| 02時台 | `ced626145` | セマンティックバージョンを統一。タグ公開前の配布物照合を追加 |
| 03時台 | `519b4a2e3`, `76d365c89`, `c404380f2` | CUDA 13.5、Windows 本体、Control、モデル別の振り分け、DeepSeek 1214 を結線 |
| 04時台 | `2dbdca25a`, `67fa63edb`, `8fc9f91e4` | エンジンの実際の対応範囲を確認して起動。Dense / MoE の比較と画像を README に追加 |
| 04時33分 | `b3e586780` | 共通祖先 `5e99cab09`、Hakua `8fc9f91e4`、上流 `7c98495a3` で 3-way マージ |
| 04時50分 | `dfb882239`, `832a64787` | SM86 の QSA 属性照会でテンプレート引数を修正。8言語のバナーを更新 |
| 05時15分 | `681f02313` | キャッシュ条件の閉じ忘れを修正。既定値とリクエストを合成した logit bias を直接処理・バッチ処理に適用 |
| 05時32分 | `ad5c5aa21` | ネイティブ GUI、音声、検索、Windows 版と Ubuntu 版の梱包・照合を main に反映 |

## 実機で確認した範囲

Windows、Ryzen 5 5500F、64 GiB、RTX 3080 10 GiB と RTX 5060 Ti 16 GiB。QSA を有効にした同一条件で各1回実行した。単位は tok/s、各欄は入力処理 / 生成の順。

| 課題 | 入力 / 出力数 | Dense | MoE-4 | 評価 |
| --- | ---: | ---: | ---: | --- |
| パゴダ | 1,691 / 8,984 | 263.89 / 19.69 | 268.12 / 19.71 | 生成完走。要求された要素数などに未達 |
| 自転車のペリカン | 162 / 2,293 | 284.16 / 23.53 | 282.57 / 23.44 | SVG として描画。前かごの位置に難あり |
| π > 3.05 | 219 / 796 | 237.50 / 23.97 | 237.79 / 23.90 | 正十二角形による証明。π の小数値に依存しない |
| Python | 235 / 106 | 287.43 / 19.63 | 284.78 / 19.51 | 駐車料金の22条件に合格 |

- Q4_K は FFN を 20・20・19・19 ブロックに分けて端をゼロ埋めし、4つとも計算する。Dense への逆変換を確認した。未選択エキスパートの計算を省く学習済みルーターと同じ速度効果は示していない。
- 4課題と起動確認で計12,181出力 ID と復号結果が一致。入力末尾5地点の全語彙スコアで KL=0。別の64地点では PPL はともに約6.55722、KL=0、コサイン類似度1。256地点の比較と Golden-36 全件の合格は未確認。
- [QSA Indexer](https://huggingface.co/tamanekokoro/Muse-Glimmer-1.5-30B-QSA-Indexer) は注意機構のページ選択に使う。DSV4.1-Flash-1214 の DSE1 n-gram 検索を Qwen4 の C ブリッジ経由で使用し、Muse 本体がトークン候補を検証する。[課題別の記録](https://huggingface.co/zapabobouj/Muse-Glimmer-1.5-30B-MoE4-GGUF/blob/main/benchmarks/ngram.json) だけから、n-gram 単独の速度効果や採用率は算出できない。
- 既設エンジンと新 GUI / CLI を使い、30B MoE-4 が「1+1」に両方で「2」と応答。DeepSeek 1214 は専用パック4ファイルの検出まで確認し、実生成は未確認。Q8_0 の全量評価は Q4_K の結果から推定しない。
- 目標は実用入力でプリフィル 2,000、デコード 150 tok/s 以上、比較エンジン比 2.2 倍以上。Basalt、Maya、Yasakani と同一入力・機材・量子化・出力条件で基準を確定し、複数回の ABBA を取る。反復文字列や短い起動確認を速度達成に数えない。

## 保守時の注意点

- ネイティブ版では Control が選んだ CUDA バイナリと同梱 Python を使う。対応する PQ2_0 / PTQ1_0、Spin8、F16-K/Turbo-V のための外部 llama-server は不要。古いアダプターの設定は保持する。
- Hakua Memory 0.5.1、RustXNG 1.2.0、speech.cpp 0.20.0、Irodori CPU Windows 0.2.0 を対象にした。Irodori PDD は v5 用。旧 866M MF v4.1 の設定を保持し、使用できないときは設定画面で知らせる。
- [Windows ビルド](../.github/workflows/hakua-windows.yml)、[CUDA ビルド](../.github/workflows/backends.yml)、[All-in-One 梱包](../.github/workflows/hakua-bundle.yml)、[タグからの公開](../.github/workflows/hakua-tag.yml) の順序と依存関係を確認する。Windows 配布物の生成には成功した CUDA ビルドの ID と確認済みマニフェストの SHA-256 が必要。
- 配布予定は Windows セットアップ、ポータブル、All-in-One、Ubuntu Flash-Next、Ubuntu Q4 Lite の5点と SHA256SUMS。未検証の成果物を公開済みとして扱わない。配布物に個人の設定・履歴・鍵・モデルを含めない。

## 詳細記録

[QSA と Engram](2026-12-22_muse-qsa-engram-integration_Codex.md) · [HF と実用ベンチ](2026-12-22_muse-bench-hf_Codex.md) · [バージョン統一と配布](2026-12-22_hakua-0131-release_Codex.md) · [日本語 README と生成画像](../README.ja.md)
