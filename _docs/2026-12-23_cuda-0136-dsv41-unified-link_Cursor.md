# CUDA 0.13.6 統合ビルド（DSV41 unified link）

- 日付: 2026-12-23
- 実装AI: Cursor (Grok)
- コミット: `29582706a` @ `C:\Strata\Dev\Strata`

## 概要

`muse-opt-build` の CUDA `-j 4` ビルドが DSV41 で止まっていた問題を修正し、`strata.exe` / `strata-dsv41.exe` / muse・glimmer 系を **0.13.6** でリンク。エンジンコンポーネントを差し替え。

## 変更

1. `engine/src/dsv41/ds4_gguf_cpu.{hpp,cpp}` — `mx_cpu_isa_name()` 宣言・実装（バナー用）。
2. `engine/src/dsv41/ds4_main.cpp` — `strata_dsv41_run` エントリ（Metal 以外）。
3. `engine/src/dsv41/CMakeLists.txt` — ランタイムを `strata_dsv41` STATIC 化、`ds4_cli.cpp` で `strata-dsv41.exe` の `main`。

## ビルド

```bat
call C:\Strata\Dev\env.cmd
cmake -S C:\Strata\Dev\Strata\engine -B C:\Strata\Dev\output\muse-opt-build -DCMAKE_BUILD_TYPE=Release
ninja -C C:\Strata\Dev\output\muse-opt-build -j 4 strata strata-dsv41 strata-muse-glimmer strata-glimmer
```

- `strata.exe` リンク時の LNK1318（nemochonk PDB）は `strata_nemochonk.lib` 再生成で解消。

## 検証

| 項目 | 結果 |
|------|------|
| `strata.exe --version`（ビルド木） | strata 0.13.6 |
| `strata-dsv41.exe --version` | strata-dsv41 0.13.6 build a34346dc3 |
| `strata-muse-glimmer.exe --version` | 0.13.6 |
| `npm run typecheck` (app/host) | PASS |
| `package_engine.py --verify` | ok（manifest `cfbf531d…`） |
| コンポーネント内 `strata.exe --version` | strata 0.13.6 |

パッケージ: `%LOCALAPPDATA%\Strata\components\engine\0.13.6-windows-x86_64-cuda-cuda13`

## 残留

- `gh` 未インストールのため GitHub Release / `v0.13.6` タグは未実施（`git push origin main` は済）。
- `python tools/check` 全体、ステージング先 `C:\Strata\Apps\…` へのエンジン同期、universal GPU oracle コミットは別タスク。
- 画像リーダー未同梱（package_engine の既知注意）。