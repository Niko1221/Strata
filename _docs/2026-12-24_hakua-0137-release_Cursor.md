# Hakua 0.13.7 build / overwrite / release record

- 日付: 2026-12-24
- ソース: `C:\Strata\Dev\Strata`（`main`）
- 上流ベース: `Niko1221/Strata` **v0.2.40**（`715c2c3b1d19d4b87b1a930e20a3286d25765d11`）
- インストール先: `C:\Strata\Apps\Strata-app-0.13.1-stage97`

## マージ内容

- 上流 v0.2.40 のカタログリスト（DeepSeek-V4.1-Flash-1214 GSQ-RCO 5 シャード、Muse-Glimmer 1.5 30B、NemoChonk Nano 95B、Qwen4-35B-A3B、Qwen3.8-Flash-Next、Hy4-Flash、Ling-3.2-Air、Qwen3.6-35B-A3B / Ornith-1.5、Inkling 2 Mini）を取り込み。
- 共通チャットモデルピッカー（ローカル + API、ファミリ別、選択行の Models ページを開く）と、Muse MoE / DeepSeek V4.1 の GPU 配置・パック確認を統合。
- 上級モード設定 `adv.rope` / `adv.ropeBase` / `adv.tensorSplit` / `adv.numa` / `adv.grammar` / `adv.logLevel` と、モデル別サービング設定（Effort、MTP / DSpark、Loop 2 steps、N-gram / Vision、並列数、KV キャッシュ形式、レイヤー分割、GPU 順序、メモリ予約）を取り込み。
- Hakua 独自機能・設定を保持: `native-control.mjs` の fork 拡張（vectorIdentity / lifecycle-observation / refusal-projection / auto-steering / activation-steering / native-serving-settings / q36-run-contract / native-q36-launch / native-serving-policy / deepseek-runtime / native-ds-args / serve-lifecycle / hakua-desktop / open-loopback-url、`saveValidated`、storedServingValues、`shapeComp` / `engineVersion`）、マルチ GPU 役割、ネイティブ QSA インデクサー、DSV4.1 Engram、ローカルメモリ権限。

## 変更ファイル（主なもの）

- `app/host/server/native-control.mjs` — 上流 dsv41 統合・`shapeComp` / `engineVersion` 追加、fork 拡張すべて保持
- `VERSION` / `CONTROL_VERSION` / 各 package / CMake / installer — 0.13.7 へ bump
- `README.md` / `README.ja.md` 全面リライト、`README.de.md` / `es` / `fr` / `pl` / `pt-BR` / `zh-CN` 更新
- `docs/HAKUA_INSTALL.md` / `docs/HAKUA_RELEASE.md` / `docs/data/release.json`（`v0.13.6a` を historical に追加）
- `_docs/RELEASE_NOTES_v0.13.7.md`

## ビルド

| 項目 | 結果 |
|------|------|
| Host `npm run typecheck` + `npm run build` | PASS（`_docs/host-build-0137.log`） |
| `python tools/check --only host-build` | passed |
| `cargo build --release --features native-only` | PASS（4m00s、`_docs/tauri-build-0137.log`） |
| 統合 CUDA 13.5 engine ビルド（`C:\Strata\Dev\output\muse-opt-build`） | **FAILED**（258/529 objects。`nemochonk/CMakeFiles/ncx_vision.dir/ncx/ncx_kernels.cu.obj` で `fatal error C1189: MSVC/cl.exe with traditional preprocessor is used... pass /Zc:preprocessor`。`_docs/engine-build-0137.log`） |

- エンジンバイナリは未再ビルド。カーネルソースは 0.13.6 マージ時から変更なし（CMake project version のみ 0.13.7）。インストール済みエンジンコンポーネント `%LOCALAPPDATA%\Strata\components\engine\0.13.6-windows-x86_64-cuda-cuda13` と `terminal/engine/strata.exe` はそのまま維持し、`strata.exe --version` は 0.13.6 のまま。

- 生成 `strata-desktop.exe`: 7,747,072 bytes、ProductVersion / FileVersion **0.13.7**、SHA-256 `16351AAB6C92B6F8AC310B902AD9D3ECB68E7585E40099A1CFA1FFE298B2B5B4`、`stage97\strata-desktop.exe` へ上書き済み

## 上書き（stage97）

- Host: `app\host\dist` と `app\host\server` を `stage97\host` へ robocopy、`package.json` 更新 → stage `package.json` **0.13.7**
- Control: `control\strata_cli\__init__.py`（`PRODUCT_VERSION = "0.13.7"`）、`control\VERSION` **0.13.7**、`tools/strata_mcp.py`、`setup.py`、`tools/test_setup_feed_models.py`、`data/settings-register.json` を repo HEAD に同期。`control\python.exe strata.py --version` → **strata 0.13.7 (build 0.13.7; python 3.12.15)**
- Tauri `strata-desktop.exe`: ビルド後に `stage97\strata-desktop.exe` へコピー、ProductVersion **0.13.7** 確認済み

## リリース

- コミット: `41d4d2a8b02dad7bb2a11e5e29c089e614aeb258`（`origin/main` へ push 済み）
- タグ: `v0.13.7`（`origin` へ push 済み）
- GitHub Release: https://github.com/zapabob/Strata/releases/tag/v0.13.7 （公開済み、assets なし。NSIS は `makensis` 不在のため未生成）

## 検証

- Host 対象テスト 13 ファイル: 80 tests / 80 pass / 0 fail（`_docs/host-targeted-tests-last.log`）
- `node --check host\server\native-control.mjs` / `index.mjs`: exit 0
- `python tools/bump_hakua_product_version.py --check`: OK product sources match 0.13.7, Control and native release 0.13.7 Metal runtime 0.13.7-metal
- `python tools/release_manifest.py --check`: ok (0.13.7, engine 0.13.7)
- `python tools/check --only docs`: passed（7 passed / 0 failed、`_docs/docs-check-0137.log`）
- Stage 上書き後の `control\python.exe strata.py --version`: `strata 0.13.7 (build 0.13.7; python 3.12.15 at C:\Strata\Apps\Strata-app-0.13.1-stage97\control\python\python.exe)`
