# Strata 既存コードベースへの統合設計 (`STRATA_INTEGRATION.md`)

## 1. フックポイント一覧（`Niko1221/Strata` 実コード準拠）

| 既存ファイル | 役割 | 最適化ランタイム接続点 |
|---|---|---|
| `engine/CMakeLists.txt` | エンジンビルド定義 | `add_subdirectory(opt_runtime)` + `target_link_libraries(strata PRIVATE strata_opt_runtime)` |
| `engine/src/program/generate.cpp` | CLI引数・デコード実行ループ | `--opt-policy`, `--opt-trace-out`, `--opt-oracle-trace` 追加、`StrataRuntimeBridge` 生成 |
| `engine/include/strata/core/expert_cache.hpp` / `src/core/expert_cache.cpp` | VRAM Expert Cache (R4) | `ExecutionPlan::cache_swaps` / `prefetch_queue` の適用、常駐テーブル同期 |
| `engine/src/core/verify.cpp` | ミスExpertのPCIe/CPU分配 (`pcie_frac`) | `ExecutionPlan::assignments` に基づく `GPU_PCIE_STREAM` / `CPU_POOL` 割当 |
| `engine/include/strata/spec/window_rule.hpp` | 投機的デコード検証ウィンドウ (`choose_window`) | `plan.recommended_spec_min_p` / `recommended_spec_draft_len` を `WindowRuleIn` へ反映 |
| `engine/src/kernels/cpu/pool.cpp` | CPU SIMD Expert Pool | `plan.recommended_pool_workers` 反映、`drain`/`repark` 実測時間を `TelemetryRecord` へ記録 |

## 2. 新規CLIフラグ（既存フラグ完全互換）

- `--opt-policy <strata_original|greedy|milp|mpc|hybrid|oracle>`（既定: `strata_original`）
- `--opt-trace-out <path.jsonl>`（Phase 1: 詳細テレメトリ＆Routerトレース記録）
- `--opt-oracle-trace <path.jsonl>`（Phase 2: オフラインOracle再生用トレース読込）
