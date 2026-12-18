# DS41214 (DeepSeek-V4.1-Flash-1214 IQ2_XXS) and NemoChonk in the CLI and the GUI - 2026-12-19 - SubQ

## 概要
- DS41214 (AtomicChat 1214 Uncensored GSQ-RCO IQ2_XXS) を setup の DeepSeek ファミリ表・fit 表・import preview に登録し、
  `strata launch --family deepseek41 --model IQ2_XXS-1214 --plan` と `--model-path` の両方で計画が出るようにした。
- NemoChonk はローカルの `strata-nemochonk` バイナリがある時だけ catalog/launch/install で利用可能にした。
  `data/nemochonk-sources.json` の `released` は false のまま。

## 背景・要求
- 親セッションの依頼: 両ファミリを CLI と GUI で end to end に配線する。NemoChonk は配布エンジンコンポーネントが
  出来るまで released:false を維持し、ローカルバイナリがある場合は動くこと。
- 前提: `strata-dsv41.exe` は存在する。`strata-nemochonk.exe` は H:\Strata\nemochonk-build にローカルビルドがある。

## 前提・判断
- DS41214 は SHA-256 が未ピン留め。サイズは H: の実ファイルから 2026-12-19 に実測し、JSON 記述子に記録した。
  よって「人が既に持っているファイル」専用（local_only）とし、Strata 自身はダウンロードしない。
- NemoChonk の可用性は `nemochonk_family.available()` が実行時に判定する（STRATA_NEMOCHONK_EXE / engine-nemochonk /
  engine フォルダ / PATH）。テーブル自体は available:false のまま。
- `C:\Users\downl\_docs\prompts\CLAUDE-FABLE-5.md` は存在しないため、PC 全体の MILSPEC 指示を最厳格に解釈して続行した。

## 変更対象ファイル
- terminal/data/dsv41/atomicchat-1214-iq2_xxs.json (サイズ実測値、meta_shard、dspark、mmproj、sha256_pinned:false)
- terminal/strata_control/nemochonk_family.py (ローカルエンジン/モデル探索、availability、CONTEXTS)
- terminal/strata_control/dsv41_fit.py (1214 セットの実数、engram_bytes / engram_in_set)
- terminal/strata_control/dsv41_sets.py (1214 を import preview で認識)
- terminal/strata_control/models.py (nemochonk_files: ヘッダの arch で認識)
- terminal/setup.py (DSV41_1214 表、MULTI_FILE_FAMILIES 登録、install_nemochonk、サイズのみ検証の経路)
- terminal/tools/strata_mcp.py (1214 行、NemoChonk の live availability、nemochonk_size、local_only)
- terminal/strata_cli/launch/catalog.py (local_only 行)
- terminal/strata_cli/launch/modelstate.py (local_only はダウンロードしない)
- terminal/strata_cli/launch/runner.py (NemoChonk の engine/run config/model-path、local_only の plan)
- terminal/strata_cli/launch/cmd.py (NemoChonk の parallel 表示)
- app/host/src/lib/native-catalog.ts (NemoChonk の available と KV 選択なし)
- app/host/src/components/EngineWarning.tsx (NemoChonk はメインエンジン不要)
- app/host/tests/languages-and-catalog.test.mjs (1214 ラベル、NemoChonk 利用可能時)
- terminal/tests/terminal/test_launch.py (CatalogRules: 1214 行、NemoChonk の honest availability)
- terminal/tools/test_strata_mcp.py (NemoChonk ローカルエンジン時、1214 行)

## 実装詳細
- setup は JSON から shard 名・サイズ・engram/meta shard を読み、1214 を recipe "atomicchat" のモデルとして登録。
  `install_dsv41` は SHA の無いピンをサイズのみで検証し、DSpark は既存ファイルを使う（無ければパックに含めない）。
- dsv41_fit は engram がセット内にある 1214 用に engram_bytes / engram_in_set を持ち、plan の 209 GB 表記と
  download 計算を正しくする。
- NemoChonk は setup の install_nemochonk が tokenizer を GGUF から抽出し、`--model <gguf> --ctx N` の run config を書く。
  launch は nemochonk 用に Flash-Next の設定変換を通さない。

## 実行コマンド
- py -m pytest terminal/tests/terminal -k "dsv41 or nemochonk or catalog" -q --ignore=... (結果は下記)
- py -m pytest terminal/tests/terminal/test_launch.py -k CatalogRules -q
- py terminal\strata.py launch --family deepseek41 --model IQ2_XXS-1214 --plan
- py terminal\strata.py launch --family deepseek41 --model-path H:\Strata\models\deepseek-v4.1-flash-1214-iq2_xxs --plan
- py terminal\strata.py models import H:\Strata\models\deepseek-v4.1-flash-1214-iq2_xxs --plan
- STRATA_NEMOCHONK_EXE=... py terminal\strata.py launch --family nemochonk --model local --model-path H:\Strata\nemochonk-build --plan
- npx tsc --noEmit (app/host): exit 0
- node scripts/test.mjs (app/host, 対象テスト)

## テスト・検証結果
- CatalogRules: 11 passed。
- tsc: exit 0。
- 1214 の --plan: 356 GB 行、DSpark、placement が出る。--model-path では "Nothing to download: your model files are used where they are."
- models import preview: "These files are Strata's deepseek41 IQ2_XXS-1214."
- NemoChonk --plan (ローカルエンジン): 計画が出る。
- 既存の無関係な失敗: test_feed_carry_dsv41 の hasattr(Feed, "dsv41") テストと test_inkling_unsloth_4gb の
  カタログ期待値は、このブランチの既存状態（feed.Feed に dsv41 メンバーがある）によるもので今回の変更とは無関係。

## 残留リスク
- DS41214 は SHA-256 未ピン留め: サイズ一致のみ。壊れたファイルを検出できない場合がある。
- NemoChonk のモデルファイル (H:) は不完全なダウンロードで、数値的な品質確認はできない。パック作成は実カードで未実行。
- arm/hip など他のバックエンドでの実行は未検証。

## 次の推奨アクション
- DS41214 の公式 SHA-256 を入手して JSON に追記する。
- strata-nemochonk を配布コンポーネント化した時点で released / available / UNAVAILABLE_REASON を同時に更新する。
