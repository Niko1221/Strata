# DSV41 ツリー統合（`engine/dsv41` + `engine/src/dsv41`）

## 方針

- **正本**: `engine/src/dsv41`（上流 v0.2.40 の cleanroom 1214、HIP/Metal/SYCL、`ds4_direct_gguf`、Q10 CPU など）。
- **Hakua 独自**: mHC + Light-Cone v2.3（オプトイン環境変数、無効時ビット同一）。
- **廃止（ビルド）**: `engine/dsv41` の `add_subdirectory(dsv41)` — CMake の二重 binary ディレクトリ衝突の原因。README のみ残す。

## 実装

| 変更 | 内容 |
|------|------|
| `include/strata/dsv41/ds4_hp_lightcone_mhc.cuh` | Hakua ガード（旧 `engine/dsv41/include/...` から移設） |
| `src/dsv41/ds4_kernels.cu` | indexer / hc_post / hc_post_inplace に Light-Cone・mHC フック |
| `src/dsv41/ds4_main.cpp` | Windows で `STRATA_HP_*` デフォルト（`STRATA_HAKUA_EVOLVE=0` で無効化可） |
| `engine/CMakeLists.txt` | `src/dsv41` のみ `add_subdirectory` |
| `src/dsv41/CMakeLists.txt` | 統合 `strata.exe` 用 `strata_dsv41` INTERFACE（host + kernels） |

## Hakua 拡張（2 回目）

- `ds4_batch_relay.cuh` + `ds4_model.cu` シリアル層ハンドオフ（`cudaMemcpyBatchAsync`）
- `ds4_memory_budget.hpp` / `ds4_bounded_io.hpp` + `load()` 監査（`STRATA_MEMORY_BUDGET_STRICT` で拒否）
- `ds4_main.cpp`: PSEUDO_P2P/SI、Engram スレッド/キャッシュ既定、`--p2p-si-info`、WDDM プロファイル、Pseudo-SI 自動 GPU 選択

## Hakua 環境変数（規定オン）

| 変数 | 規定 | `=0` で |
|------|------|---------|
| `STRATA_HAKUA_EVOLVE` | オン（未設定含む） | Hakua 既定一式オフ |
| `STRATA_PSEUDO_P2P` | オン | Pseudo-P2P / Muse relay オフ |
| `STRATA_PSEUDO_SI` | オン | 自動 GPU 選択・層割当オフ |
| `STRATA_DSV41_BATCH_RELAY` | オン（sm86/120） | `cudaMemcpyBatchAsync` ハンドオフオフ |
| `STRATA_NATIVE_QSA_INDEXER` | オン | native QSA indexer / native QSA / native RoPE オフ（`q4_lite` 除く） |

`strata.exe`（`generate.cpp`）と `strata-dsv41` の Windows 起動時に `1` を注入（既に設定されていれば尊重）。QSA indexer の詳細は `2026-12-23_native-qsa-indexer-all-engines_Cursor.md`。

## 検証

- `cmake -S engine -B muse-opt-build` が `dsv41` 衝突なく完了すること。
- ビルド後 `strata-dsv41.exe` / 統合 `strata.exe --families` に `deepseek41` が含まれること。