# Hakua / Strata v0.13.3 ビルド・上書きインストール実装ログ

- 日付: 2026-12-22
- 実装AI: Gemini (Antigravity)
- 対象ワークスペース: `C:\Strata\Dev\Strata` (HEAD: `01b345599e2d`)
- 上書きインストール先: `C:\Strata\Apps\Strata-app-0.13.1-stage97` (`C:\Users\downl\Desktop\Strata.lnk` の参照先)
- エンジンコンポーネント配置先: `C:\Users\downl\AppData\Local\Strata\components\engine\0.13.3-windows-x86_64-cuda-cuda13`

## 1. 概要

`C:\Strata\Dev\Strata` の最新 `v0.13.3` ソースツリーから Host Web UI と Tauri デスクトップシェル (`strata-desktop.exe`) をリリースビルドし、既存の `0.13.2` インストール先 (`C:\Strata\Apps\Strata-app-0.13.1-stage97`) へ Desktop・Host・Control の一式を上書きインストールした。あわせて、ローカルビルド済みの `0.13.3` CUDA 13.5 ネイティブエンジン一式を正式なエンジンコンポーネント形式 (`engine-component.json` 付き) でパッケージング・ハッシュ検証して配置した。

## 2. 背景・要求

- ユーザー要求: 「ビルド上書きインストール」
- 事前確認の結果、デスクトップショートカット `C:\Users\downl\Desktop\Strata.lnk` が指す `C:\Strata\Apps\Strata-app-0.13.1-stage97` は旧版 `0.13.2` のままであり、`%LOCALAPPDATA%\Strata\components\engine` にも未完了の `.0.13.3-windows-x86_64-cuda.partial` が残留していた。
- 一方で、リポジトリ `C:\Strata\Dev\Strata` (`01b345599`) およびネイティブエンジン 3 本 (`strata.exe`, `strata-glimmer.exe`, `strata-muse-glimmer.exe`) は `0.13.3` へ更新済みであった。

## 3. 前提・判断

- `C:\Users\downl\_docs\prompts\CLAUDE-FABLE-5.md` は本環境に存在しないことを確認（既存ログ `2026-12-17_hakua-0127-release-install_OpenCode.md` と同様）。上位の PC 全体基準・検証証跡優先ルールに従い作業を実施した。
- `tools/packaging/locks/runtime-windows-x86_64-cp312.txt` の全 26 パッケージとバージョンが既存 `control/BUNDLE.json` (`Python 3.12.15`, `hakua-memory 0.5.1` 等) と完全一致しているため、同梱 `control/python` ランタイムを保持したまま `control` ソースツリー一式を `0.13.3` で上書き同期した。
- ユーザーデータ (`%LOCALAPPDATA%\Strata`) は保持したままアプリ本体とエンジンコンポーネントのみを更新した。
- エンジンコンポーネントは `C:\Strata\Dev\output\engine-stage-0.13.3` の 3 バイナリ + CUDA 13.5 DLL 3 本を `tools/packaging/package_engine.py` で正式コンポーネント化し、未完了の `.partial` ディレクトリを除去した。

## 4. 変更対象・配置成果物

- **Desktop シェル**: `C:\Strata\Apps\Strata-app-0.13.1-stage97\strata-desktop.exe`
  - ビルド元: `C:\Strata\Dev\output\rust\release\strata-desktop.exe`
  - サイズ: `7,747,584` bytes
  - ProductVersion / FileVersion: `0.13.3`
  - SHA-256: `4DA965667E8E5E42524469FB9FE5916F8302490210BDBF1687B2BB7D50062C21`
- **Host UI / Server**: `C:\Strata\Apps\Strata-app-0.13.1-stage97\host\` (`dist/`, `server/`, `package.json`, `hakua-chatbot.enabled`)
  - Vite 6.4.6 ビルド（621 modules, `0.13.3`）
- **Control**: `C:\Strata\Apps\Strata-app-0.13.1-stage97\control\` (`serve/`, `strata_cli/`, `strata_control/`, `tools/`, `data/`, `strata.py`, `setup.py`, `VERSION`, `COMMIT`, `BUNDLE.json`)
  - 同梱 Python 3.12.15 + `hakua-memory 0.5.1` 維持
- **CUDA 13.5 エンジンコンポーネント**: `C:\Users\downl\AppData\Local\Strata\components\engine\0.13.3-windows-x86_64-cuda-cuda13`
  - 内容: `strata.exe`, `strata-glimmer.exe`, `strata-muse-glimmer.exe`, `cublas64_13.dll`, `cublasLt64_13.dll`, `cudart64_13.dll` 等（計 756.5 MiB）
  - Manifest SHA-256: `9f51b216ce0c87b8a03431e64c1269ad3642c9d6355b076dac9ce564b5ec4580`

## 5. 実行コマンド

1. Host UI ビルド:
   `cmd.exe /d /c "call C:\Strata\Dev\env.cmd && cd /d C:\Strata\Dev\Strata\app\host && node scripts/build.mjs"`
2. Desktop (Tauri / Rust) リリースビルド:
   `cmd.exe /d /c "call C:\Strata\Dev\env.cmd && cd /d C:\Strata\Dev\Strata\app\desktop\src-tauri && cargo build --release --features native-only"`
3. CUDA エンジンコンポーネント作成・検証:
   `package_engine.py --src C:\Strata\Dev\output\engine-stage-0.13.3 --backend cuda --version 0.13.3 --variant cuda13 --out %LOCALAPPDATA%\Strata\components\engine --arch sm_86 --arch sm_120 --include strata-glimmer.exe --include strata-muse-glimmer.exe`
   `package_engine.py --verify %LOCALAPPDATA%\Strata\components\engine\0.13.3-windows-x86_64-cuda-cuda13`
4. Host / Control 同期および `strata-desktop.exe` 上書き配置 + SHA-256 照合。
5. インストール済み Host サーバー実起動 + `/api/health`, `/api/app/build` 検証。

## 6. テスト・検証結果

- Host UI ビルド (`node scripts/build.mjs`): **PASS** (exit 0, 621 modules, 8.34s)
- Desktop Rust リリースビルド (`cargo build --release --features native-only`): **PASS** (exit 0, 5m 43s)
- `strata-desktop.exe` ハッシュ・バージョン検証: **PASS** (`HASH_MATCH=True`, `ProductVersion=0.13.3`, `FileVersion=0.13.3`)
- Control バージョン確認 (`control\python\python.exe control\strata.py --version`): **PASS** (`strata 0.13.3 (build 0.13.3; python 3.12.15)`)
- Control インポート確認 (`strata_control`, `hakua_memory`): **PASS**
- 同梱 Node 構文確認 (`node\node.exe --check host\server\index.mjs`): **PASS** (`NODE_CHECK_EXIT=0`)
- エンジンコンポーネント検証 (`package_engine.py --verify`): **PASS** (`ok (8 files, manifest sha256 9f51b216...)`)
- インストール済み Host 実起動スモーク (`http://127.0.0.1:8791`):
  - `/api/health`: `{"ok": true}`
  - `/api/app/build`: `{"host": "0.13.3", "shell": null}`
  - Control コマンド (`drafting plan`, `models list`, `components engine`): すべて exit 0

## 7. 残留リスク

- 本 CUDA エンジンコンポーネント (`0.13.3-windows-x86_64-cuda-cuda13`) には `strata-vision.exe`（画像リーダー）を含めていないため、画像入力を使う場合は対応する `0.13.3` 版 `strata-vision.exe` をビルドして同梱する必要がある。
- `strata-desktop.exe` のビルド時に既存の非 Windows 向けデッドコード警告（`src/shell.rs` の macOS / Linux ヘルパー 2 件）および MSVC PDB 参照警告 (`LNK4099`) が出力された（ビルド自体は正常完了）。
- GUI ウィンドウの対話起動確認（WebView2 描画）はヘッドレス CLI 実行のため未実施。

## 8. 次の推奨アクション

- デスクトップの `Strata` ショートカットからアプリを起動し、UI 上のバージョン表記 (`0.13.3`) とモデル読み込み動作を確認する。
- 必要に応じて `strata-vision.exe` を `0.13.3` で再ビルドし、エンジンコンポーネントへ追加パッケージングする。
