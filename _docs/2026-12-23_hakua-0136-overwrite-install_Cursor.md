# Hakua 0.13.6 このPCへの上書きインストール

- 日付: 2026-12-23
- 実装AI: Cursor (Grok)
- ソース: `C:\Strata\Dev\Strata` @ `66d1d7df9`（`origin/main` へ fast-forward）
- インストール先: `C:\Strata\Apps\Strata-app-0.13.1-stage97`（デスクトップ `Strata.lnk` と同じ）

## 概要

マージ済み **0.13.6** の Host UI・Tauri シェル・Control をビルド／同期し、既存のステージング先へ上書き配置した。CUDA エンジンコンポーネントは `0.13.6-windows-x86_64-cuda-cuda13` として登録（実体は直前のローカルビルド `engine-stage-0.13.4` のバイナリ）。

## ビルド修正

- `app/host/src/lib/native-catalog.ts`: マージ残骸の二重 `DSV41_FAMILY` を削除（`deepseek41` のみ）。

## 実行・検証

| 項目 | 結果 |
|------|------|
| `node scripts/build.mjs` (Host) | PASS（622 modules） |
| `cargo build --release --features native-only` | PASS（`reqwest` 0.13.5 へロック調整、`resources/harness` 等を既存インストールからミラー） |
| `strata-desktop.exe` ProductVersion | **0.13.6** |
| `control\strata.py --version` | **strata 0.13.6** |
| `node --check host\server\index.mjs` | exit 0 |
| `package_engine.py --verify` `0.13.6-...-cuda-cuda13` | ok（manifest `1152b0c6...`） |
| `strata.exe --version`（コンポーネント内） | **0.13.6**（`29582706a` 統合ビルド + `package_engine.py` 差し替え後） |

## 残留リスク

- **エンジン**: 2026-12-23 夜に統合 CUDA 0.13.6 を `%LOCALAPPDATA%\\Strata\\components\\engine\\0.13.6-windows-x86_64-cuda-cuda13` へ差し替え済み（manifest `cfbf531d…`）。`terminal/engine/` に開発用コピーあり。
- **GitHub Release**: `v0.13.6` インストーラーは未公開（`releases/download/...` は 404）。NSIS ではなくステージング先への上書き同期。
- **Cargo.lock**: ローカルのみ `reqwest` 0.13.5 降格。main にコミットする場合は CI と揃えること。
- **`native-catalog.ts` 修正**: ローカル作業ツリーと `Strata-hakua-merge` に反映済み。`origin/main` へのプッシュは未実施。

## 次の推奨

1. ショートカットから起動し、設定 → About で **0.13.6** を確認。
2. `cmake --build` で 0.13.6 エンジン再ビルド → `package_engine.py` で `0.13.6-windows-x86_64-cuda-cuda13` を置換。
3. `python tools/check`、Windows インストーラー生成、タグ `v0.13.6` と Release 公開。