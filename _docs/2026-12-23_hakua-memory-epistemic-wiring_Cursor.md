# Hakua-memory 矛盾・誤信念・不明応答の harness 配線

## 概要

Strata ローカルメモリ harness（`terminal/serve/memory_harness.py`）に、hakua-memory 0.5.1 の信念状態に沿ったエピステミックガードを追加した。

## 背景・要求

- 矛盾検出: 新しい要約保存前に類似記憶と突き合わせ、衝突時は `record_prediction_error` で記録し保存しない。
- 誤信念検出: 読み出し時に `contested` / `superseded` 等をプロンプトへ渡さない。
- 不明応答: ローカル記憶で裏付けられないユーザー固有の事実は「わかりません」/ “I don't know” と答えるようシステム文脈で指示。

## 変更ファイル

- `terminal/serve/hakua_epistemic.py`（新規）
- `terminal/serve/memory_harness.py`
- `terminal/serve/test_memory_harness.py`
- `terminal/serve/MEMORY_HARNESS.md`

## 検証

- 本環境では `jinja2` 未導入のため `serve.test_memory_harness` 一式は未実行。
- `python -c "from serve.hakua_epistemic import ..."` スモーク OK。

## 残留リスク

- 矛盾判定はトークン重なりヒューリスティック（LLM ジャッジ未接続）。RAG `detect_contradictions` は未配線。
- Engram 橋（`tools/ds4_to_qwen4_engram/hakua_engram_judge_bridge.py`）は別経路。

## 次の推奨

- Control 同梱 Python で `python -m unittest serve.test_memory_harness -v` を実行。
- 必要なら `strata_memory_mcp.py` の recall に同フィルタを共有化。