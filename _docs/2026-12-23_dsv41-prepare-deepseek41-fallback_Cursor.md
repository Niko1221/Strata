# DeepSeek41 splitter prepare (MCP fallback)

## 概要
デスクトップの「準備して読み込む」で `Family must be one of: … (got 'deepseek41')` および `has no IQ2_XXS-1214` を解消。Control が `setup.py` を読めないプロセスでも splitter セットを計画できるようにした。

## 背景・要求
- IQ2_XXS-1214 / hakua-ds4 の splitter セットはスキャン成功するが、準備時に MCP のフォールバック表だけが使われ `deepseek41` が enum に無い、または sizes が空で失敗していた。

## 変更対象
- `terminal/tools/strata_mcp.py`（`tools/strata_mcp.py` 同内容）
- `terminal/tests/test_dsv41_split_wiring.py`
- ステージ app: `C:\Strata\Apps\Strata-app-0.13.1-stage97\control\tools\strata_mcp.py`（コピー）

## 実装詳細
- `install_catalog_extras`: `IQ2_XXS-1214` に `families: deepseek41`, `multi_file`
- `install_plan`: `preview` を常に保持し、`plan_import` の `candidate_selection` で family/model を補完、ローカル GGUF 時は sizes チェックを緩和、`dsv41` メタデータを付与
- `prepared_beside=True` 時は `--prepared-beside-files` を付与（ready pack 横）

## 検証
```text
cd C:\Strata\Dev\Strata\terminal
python -m unittest tests.test_dsv41_split_wiring.TestDsv41SplitWiring.test_strata_mcp_accepts_deepseek41_split_without_setup_tables -v
# OK
```

## 残留リスク
- 実機の完全な setup 実行（GPU 上のパック準備）は本セッションでは未実施。アプリ再起動後の再試行が必要。

## 次の推奨アクション
1. Strata デスクトップを再起動
2. フォルダ（split 親または trunk）で再度「準備して読み込む」（ready pack 検出時は prepared_beside が付く想定）
3. 問題が続く場合は Control ログと `/api/native/plan` の応答を共有