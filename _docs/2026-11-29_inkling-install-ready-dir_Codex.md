# Inkling のモデル読み込み計画で発生した NameError

2026-11-29、Windows の Strata で Inkling-2-Mini を選ぶと、モデルの取得や推論を始める前に `strata_install` が `ready_dir` の NameError で停止した。空の保存先でも読み込み計画を返し、既存の NVFP4 パックがある場合はそのファイルも認識することを受入条件とした。

## 原因と修正

`terminal/tools/strata_mcp.py` のインストール計画には既存パックを探す条件が残っていたが、保存先を求める関数と変数の初期化が欠けていた。既存 GGUF や指定されたローカルファイルがある場合は論理和が短絡し、例外が表に出ない。履歴 `dbd372efd` と `terminal/setup.py` の配置規約を照合し、モデル定義にリポジトリ名がある場合にだけ `models/<owner>--<repo>` を調べる処理を復元した。

`terminal/tests/desktop/test_control_install.py` に、空の一時フォルダー、2枚の NVIDIA GPU、画像読み取りあり、確認前の SQ-20 という条件の回帰試験を追加した。保存先の検出、空き容量表示、セットアップ引数、インストールジョブを開始しないことを確認する。

## 検証

- 修正前の新しい回帰試験と、インストール済み Control の JSON-RPC 呼び出しが同じ NameError になった。既存の NVFP4 用3試験も修正前に失敗した。
- `uv run --no-project python terminal/tests/terminal/test_fixapp_0217_ready_pack_disk.py -q` は3件成功。`uv run --no-project python -m unittest discover -s terminal/tests/desktop -p test_control_install.py -k InstallerServerTests -v` は8件成功、ディスク容量を必要とする1件はスキップ。MCP の Install グループは6件成功、1件スキップ。
- より広いデスクトップ試験では、別の macOS 用準備スクリプトの許可テストで2つのサブケースが失敗。Inkling GGUF 取込試験の UTF-8 実行では、既存の独自 GGUF の分類、DSpark ヘルパーの有無を検査する2件が失敗した。今回追加した試験では扱わない範囲。
- このPCの同梱 Control スクリプトは変更前の作業ツリーと同一だった。元ファイルを `%LOCALAPPDATA%/Strata/CacheRelocation/ready-dir-repair-20261129/strata_mcp.py.original` に保存して対象ファイルだけを置換した。元の SHA-256 は `B21A18F08C2DACF267DC33122468A83AEB24598C260EDF5F6694F437D9D34292`、適用後は作業ツリーと同じ `F4DA310FB87456E8329DD26FD9E759408984943616566769F613AECA4CC323D8`。インストール中のジョブがないことを確認して、古いコードを保持していた Control 子プロセスだけを停止した。
- 起動中のデスクトップ Host の `POST /api/native/plan` が、SQ-20、画像あり、GPU 順序 `1,0` で正常に計画を返した。取得量20.6 GB、必要空き約29 GB、画面の C: 保存先の空き約6 GB。別途、同梱 Python で `strata_install` の確認前呼び出しを行い、Control の H: 保存先では空き約182 GBで計画が成立した。GUI のモデル一覧取得で一度180秒のタイムアウトも観測した。その後、起動中の Host の計画応答を確認した。

## 適用範囲

検証は読み込み計画まで。重みを取得する操作・推論・配布用インストーラーの再作成は実施していない。画面の保存先にモデルを新規取得する場合は、その保存先に計画が要求する空き容量が必要になる。自己レビューでは、ローカルファイル指定だけを試すと欠落を見逃すため、カタログから空の保存先を使う回帰試験を残した。

## 同日の追加確認　スキルとワークフロー

稼働中の Host が配信する日本語 UI を 960 × 1032 の別ブラウザーで開き、「新しいスキル」から編集画面が開くことを確認した。本人のプロファイルでは学習と自動適用がともに有効で、同梱スキル4件、学習済み0件、直近の学習結果なし。

隔離した Host とインストール済み Harness で、手動スキルの保存と再読込、3回のファイル読み取りからの学習、次の依頼への適用を確認した。ワークフローもチャットのツール呼び出しから実行し、入力7と11に対して結果18を得た。モデル応答はスクリプトを使用した。学習ユニット試験14件と `skill-learning-routes.test.mjs` の結合試験1件が成功。従来の `skill-import-routes.test.mjs` はテストクライアントが画面用トークンを送らず、プレビューの期待値200に対して403。隔離 Host へ画面と同じトークンを送ったプレビューは200、手動作成は201で、保存されたファイルの本文を照合した。
