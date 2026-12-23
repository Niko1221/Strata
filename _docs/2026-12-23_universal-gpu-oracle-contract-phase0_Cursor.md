# Universal GPU oracle contract — Phase 0 (post-attn residual)

- 日付: 2026-12-23
- 実装AI: Cursor

## 概要

`universal_gpu.cu` の層スタックを C11 ゴールデン（`universal_cpu.hpp`）と同じ residual / norm 契約に揃えた。設計メモ `engine/src/universal_gguf/ORACLE_LAYERS.md` を追加。

## 変更

| ファイル | 内容 |
|---------|------|
| `engine/src/universal_gguf/universal_gpu.cu` | mixer 後に residual を先に加算；`post_attention_norm` は `x`（残差和）に適用；FFN 前 norm を CPU と同分岐；gptneox `parallel_residual` 用 `x_pre_block`；GDN は CUDA 未実装で明示エラー |
| `engine/src/universal_gguf/ORACLE_LAYERS.md` | 4 層直交オラクル設計とフェーズ |

## 検証

- 未実行: `strata-universal` の CPU vs CUDA ログit / `--dump-hidden` 差分（ローカルビルド待ち）
- 進行中: `muse-opt-build` の `strata` / `strata-dsv41` 0.13.6 CUDA ビルド

## 残留リスク

- GDN 含有モデルは CUDA 経路で例外（`--cpu` 必須）
- QSA indexer は依然ホスト補助

## 次

- scalar vs CUDA パリティ 1 コマンド化
- GDN CUDA 鏡像
- 0.13.6 エンジンビルド完走 → package → tag / release