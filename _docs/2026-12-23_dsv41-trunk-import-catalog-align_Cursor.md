# dsv41-trunk インポート + catalog / dsv41_fit 整合

## 概要
- `dsv41-trunk.gguf` が `unsupported_architecture` 三連発になる原因（`tables()` 欠落時に分割プレビュー未実行）を修正。
- `dsv41_fit_catalog.py` で旧 catalog API を復元し、GSQ `_vram_plan` と共存。
- `catalog.resolve` を upstream 同様 `all_families`（`DSV41_FAMILIES` 含む）にしつつ Mac/Spark `not_here` は維持。

## 検証
- `pytest terminal/tests/test_dsv41_split_wiring.py` — 6 passed（`tables()` None 含む）
- `pytest terminal/tests/test_dsv41_mac_unsloth.py` — 29 passed、2 skipped（`setup.py` パスが repo 直下を指す既知テスト欠陥）

## 変更ファイル
- `terminal/strata_control/models.py`
- `terminal/strata_control/dsv41_fit.py`
- `terminal/strata_control/dsv41_fit_catalog.py`（新規）
- `terminal/strata_cli/launch/catalog.py`
- `terminal/tests/test_dsv41_split_wiring.py`