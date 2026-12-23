# Stage Control sync @ 85f5c810e

- 日付: 2026-12-24
- コミット: `85f5c810e`（manifest / README / `PRODUCT_VERSION` 0.13.6a; DSV41 prepare 本体は `be185ec` 以降と同じ）
- 先: `C:\Strata\Apps\Strata-app-0.13.1-stage97\control`

## 同期ファイル（7 + CLI バージョン）

- `tools/strata_mcp.py`, `setup.py`, `tools/dsv41/pack_gguf.py`
- `serve/hakua_epistemic.py`, `serve/memory_harness.py`, `serve/MEMORY_HARNESS.md`, `serve/test_memory_harness.py`
- `strata_cli/__init__.py`（`PRODUCT_VERSION` = 0.13.6a）

## 検証

- `control/python -m unittest serve.test_memory_harness.HarnessTests.test_begin_injects_hakua_epistemic_policy` → OK
- `python tools/check --only docs` → passed（リポ root）

## ユーザー操作

デスクトップ Strata を再起動。`strata --version` はビルド 0.13.6 を表示し、製品ラベルは 0.13.6a。