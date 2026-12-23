# Stage Control sync @ be185ec9e

- 日付: 2026-12-23
- コミット: `be185ec9e` ([TUI] Wire Hakua split Engram packs and local memory epistemic guards)
- 先: `C:\Strata\Apps\Strata-app-0.13.1-stage97\control`

## 同期したファイル

- `tools/strata_mcp.py`（`terminal/tools` 版で上書き）
- `serve/hakua_epistemic.py`（新規）
- `serve/memory_harness.py`, `serve/MEMORY_HARNESS.md`, `serve/test_memory_harness.py`
- `tools/dsv41/pack_gguf.py`（`tools/dsv41/` を新設）
- `setup.py`

## 検証

- `control/python -m unittest serve.test_memory_harness.HarnessTests.test_begin_injects_hakua_epistemic_policy` → OK

## ユーザー操作

Strata デスクトップを再起動すると、DSV41 分割 Engram pack と Hakua memory エピステミック配線が反映される。