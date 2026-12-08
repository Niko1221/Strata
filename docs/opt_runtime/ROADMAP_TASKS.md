# Phase 0〜8 開発ロードマップ & 実装完了マトリクス

| Phase | 計画内容 | 実装済みモジュール / ツール | 状態 |
|---|---|---|---|
| **Phase 0** | Strataフォーク・ベースライン固定・共通インターフェース構築 | `types.hpp`, `execution_policy.hpp`, `StrataOriginalPolicy`, `strata_engine_hooks.{hpp,cpp}` | 実装・検証済 |
| **Phase 1** | GPU・CPU・PCIe・RAM詳細実行トレース取得 | `TelemetryTracer` (JSONL入出力・サマリ), `HardwareCostCalibrator` (EMAオンライン同定) | 実装・検証済 |
| **Phase 2** | 未来Expert選択既知のオフラインOracle最適化 | `OraclePolicy` (コスト考慮型Belady置換＋最適分配＋完全先読み), `tools/oracle_replay.cpp` | 実装・検証済 |
| **Phase 3** | Oracle Gap分析・Amdahlの法則パラメータ推定 | `tools/analyze_trace.py` (Oracle Gap要因分解・$f, s, S_{\max}$ 算出) | 実装・検証済 |
| **Phase 4** | CPU・GPU演算分配の組合せ最適化 | `GreedyPolicy`, `MILPPolicy` (分枝限定法＋RAM/PCIe競合モデル) | 実装・検証済 |
| **Phase 5** | Expert Cache・Prefetchの確率的最適化 | `ExpertCacheManager`, `PrefetchController` (1次マルコフ遷移＋減衰頻度ハイブリッド予測) | 実装・検証済 |
| **Phase 6** | 階層型MPCによる統一目的関数統合 | `MPCPolicy` (短期割当＋中期スワップ/余剰帯域Prefetch＋長期資源配分), `HybridPolicy`, `SpeculativeController` | 実装・検証済 |
| **Phase 7** | ボトルネックとして残った既存同期ランタイムの置換 | `RuntimeBackend`, `StrataLegacyBackend`, `AsyncOverlapBackend` (非同期DMAスワップ隠蔽・永続スピンワーカーモデル) | 実装・検証済 |
| **Phase 8** | 独立推論エンジンへの段階的移行準備 | `RuntimeBackend` 抽象層による演算/転送バックエンド完全分離、`scripts/apply_to_strata_fork.sh` | 実装・検証済 |
