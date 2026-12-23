# Hakua Strata v0.13.6b

Control-focused update on top of **v0.13.6a**. Stage **host/dist** can be refreshed to **0.13.6a** without rebuilding the Tauri `strata-desktop.exe`. Sync **control** then restart the app.

## Changes (`be185ec9e` … `0b5e937d7` on `main`)

### Control / prepare (`be185ec9e`)

- **DSV41 splitter Engram pack**: `pack_gguf.py` accepts Hakua `strata.split_role=engram`, `--engram-extra`, and `install_dsv41` passes `--split-count` for trunk+meta+external Engram layouts.
- **Desktop prepare / MCP**: `strata_install` fallback families include `deepseek41`, `glimmer`, `universal`, and related Hakua catalog rows; split-folder `install_plan` works without a loaded `setup.py`.
- **Hakua local memory**: epistemic guard on read (withhold contested beliefs, abstention policy) and on write (contradictory summaries are not stored).

### Docs / versions (`d978794` … `0b5e937d7`)

- README EN/JA: v0.13.6b section, fork vs upstream table, DSV41 split quick start; locale README installer + release links.
- `PRODUCT_VERSION` **0.13.6a**; `release_manifest.py --check` green; version test handles preview suffix.
- Stage sync logs: `_docs/2026-12-24_stage-control-sync-85f5c8_Cursor.md`, `_docs/2026-12-24_stage-host-overwrite-0136a_Cursor.md`.

## Verify on this PC

```powershell
# Control @ 85f5c8+ (see _docs/2026-12-24_stage-control-sync-85f5c8_Cursor.md)
& "C:\Strata\Apps\Strata-app-0.13.1-stage97\control\python\python.exe" -m unittest serve.test_memory_harness.HarnessTests.test_begin_injects_hakua_epistemic_policy -v
```

Restart Strata from the desktop shortcut, then retry **準備して読み込む** for IQ2_XXS-1214 split folders.

## Not in this release

- Engine binary rebuild (stay on installed `0.13.6-windows-x86_64-cuda-cuda13`).
- Full README rewrite or upstream re-merge (see `_docs/2026-12-23_hakua-merge-goal-audit_Cursor.md`).