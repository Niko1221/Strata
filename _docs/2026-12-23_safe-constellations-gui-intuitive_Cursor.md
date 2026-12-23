# SafeConstellations GUI — intuitive flow (no NPZ/NPY paths)

- 日付: 2026-12-23
- 実装AI: Cursor (Grok)

## 概要

Models 画面の SafeConstellations を、[zapabob/safe-constellations](https://github.com/zapabob/safe-constellations) 連携＋**パス入力なし**の操作に寄せた。

## 変更

- **キャリブレーション**: `Import…` で `.npz` を一度取り込み、`DATA_DIR/safe-constellations/banks/<id>/` に保存。UI は銀行名・タスクのプルダウンのみ。
- **テストメッセージ**: テキストエリアのプロンプトから `capture_trajectory.py` が `--dump-layers` で hidden states を取得（内部で `.npy` を生成。ユーザーは見ない）。
- **実行**: `bankId` + `task` + `prompt` → 既存 `strata_sc.py`。
- **GGUF パイプライン**: 別タブ。directions は保存済み control vector を選択。リポジトリはフォルダをリンク。
- API: `POST .../banks/import`, `.../home`, `.../pipeline`（既存 run/apply と併存）。

## 検証

- `node --test tests/safe-constellations.test.mjs` — 3/3 PASS
- `npm run typecheck` — PASS

## 残留リスク

- キャプチャは CUDA `strata.exe` + Qwen4 trunk が必要。初回は数分かかる可能性。
- キャリブレーション NPZ は依然ユーザーが用意（ラベル付き hidden states）。Strata はチャットからの自動収集は未実装。