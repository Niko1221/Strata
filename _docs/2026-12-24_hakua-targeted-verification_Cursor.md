# Hakua merge goal — targeted verification (2026-12-24)

Repo: `zapabob/Strata` @ `a73460e3e`. Not a full `tools/check` sign-off.

## Passed (this session)

| Area | Command | Result |
|------|---------|--------|
| DSV41 split + Engram pack | `pytest tests/test_dsv41_split_wiring.py tests/test_pack_gguf_engram.py` (terminal/, after `pip install -r requirements.txt`) | **22 passed** |
| Host engine UI catalogs | `npm test tests/engine-tab.test.mjs tests/dsv41-catalog.test.mjs` | **16 passed** |
| RustXNG + read-aloud | `npm test tests/web-search-rustxng.test.mjs tests/read-aloud.test.mjs` | **8 passed** (earlier turn) |
| Release manifest | `python tools/release_manifest.py --check` | **ok** |
| Docs gate | `python tools/check --only docs` | **passed** |
| Host build gate | `python tools/check --only host-build` | **passed** |

## Stage overwrite

- Control @ `85f5c8+` (see `_docs/2026-12-24_stage-control-sync-85f5c8_Cursor.md`)
- Host `dist`/`server` @ 0.13.6a (see `_docs/2026-12-24_stage-host-overwrite-0136a_Cursor.md`)
- **Tauri exe**: not rebuilt (`rustc`/`cargo` not on PATH)

## Not green / not run

- Full `py-serve`, full `py-tools` on system Python (env / catalog fixture drift)
- NSIS installer `Strata-0.13.6a-windows-x64-setup.exe`
- `engine/src/universal_gguf/universal_gpu.cu` — local uncommitted

## Advanced panel

`catalog.mjs` defines `adv.rope`, `adv.tensorSplit`, `adv.grammar`, etc.; `engine-tab.test.mjs` verifies multilingual engine catalog parity (upstream-shaped keys).