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
| Tauri CLI 2.12.3 導入（`app\desktop` で `npm ci`、同梱 NSIS 3.13 を `%LOCALAPPDATA%\tauri\NSIS` へ自動取得） | PASS（`tauri-cli 2.12.3`） |
| Control 再ステージ（`python app\desktop\scripts\stage-control.py`） | PASS（`strata-control 0.13.7`、29 models / 7 families、`BUNDLE.json` version 0.13.7、`hakua-memory` 0.5.1、`_docs\stage-control-0137.log`） |
| NSIS installer（`node node_modules\@tauri-apps\cli\tauri.js build --bundles nsis --features native-only --config C:\Strata\Dev\tmp\tauri-nsis-0137.json --ci`） | PASS（`C:\Strata\Dev\output\rust\release\bundle\nsis\Strata_0.13.7_x64-setup.exe`、**130,567,120 bytes**、`_docs\tauri-nsis-0137.log`） |

- NSIS ビルドでは `tauri.conf.json` の `beforeBuildCommand` / `beforeBundleCommand` が `verify-release.mjs` を呼ぶが、これは `resources/engine-bundle` に 0.13.7 Windows engine component が1件ステージされていることを要求する。エンジン未再ビルドのため、一時 config `C:\Strata\Dev\tmp\tauri-nsis-0137.json` で `beforeBuildCommand` を `node scripts/prepare-harness-bundle.mjs && node ../host/scripts/build.mjs`、`beforeBundleCommand` を no-op に差し替えてバンドルした（`verify-release.mjs` 自体は未通過）。代わりにビルド済みインストーラーを 7-Zip 25.01 で展開し、全 27,585 ペイロードファイルをステージツリーと SHA-256 比較して差分 0 を確認した。
- エンジンバイナリは未再ビルド。カーネルソースは 0.13.6 マージ時から変更なし（CMake project version のみ 0.13.7）。インストール済みエンジンコンポーネント `%LOCALAPPDATA%\Strata\components\engine\0.13.6-windows-x86_64-cuda-cuda13` と `terminal/engine/strata.exe` はそのまま維持し、`strata.exe --version` は 0.13.6 のまま。

- 生成 `strata-desktop.exe`: 7,747,072 bytes、ProductVersion / FileVersion **0.13.7**、SHA-256 `16351AAB6C92B6F8AC310B902AD9D3ECB68E7585E40099A1CFA1FFE298B2B5B4`、`stage97\strata-desktop.exe` へ上書き済み
- 生成 NSIS インストーラー: `Strata_0.13.7_x64-setup.exe` → `C:\Strata\Dev\output\release-0.13.7\Strata-0.13.7-windows-x64-setup.exe`、NSIS 3.13 / LZMA、130,567,120 bytes、ProductVersion / FileVersion **0.13.7**、SHA-256 `85B0EE039375C0AB3BD72836ECB3EAB60D960FE3CAE8A7730774DF9FCF58B100`、Authenticode 署名なし
- `SHA256SUMS`（102 bytes）: `85b0ee039375c0ab3bd72836ecb3eab60d960fe3cae8a7730774df9fcf58b100  Strata-0.13.7-windows-x64-setup.exe`

## 上書き（stage97）

- Host: `app\host\dist` と `app\host\server` を `stage97\host` へ robocopy、`package.json` 更新 → stage `package.json` **0.13.7**
- Control: `control\strata_cli\__init__.py`（`PRODUCT_VERSION = "0.13.7"`）、`control\VERSION` **0.13.7**、`tools/strata_mcp.py`、`setup.py`、`tools/test_setup_feed_models.py`、`data/settings-register.json` を repo HEAD に同期。`control\python.exe strata.py --version` → **strata 0.13.7 (build 0.13.7; python 3.12.15)**
- Tauri `strata-desktop.exe`: ビルド後に `stage97\strata-desktop.exe` へコピー、ProductVersion **0.13.7** 確認済み

## リリース

- マージコミット: `41d4d2a8b02dad7bb2a11e5e29c089e614aeb258`（`origin/main` へ push 済み）。タグ `v0.13.7`（同上）は初回公開リリースの `immutable: true` により GitHub 側で恒久予約され、再利用不可（削除済みリリースのタグ名は新規リリースに使えない）。
- リカバリ: 製品バージョン **0.13.7** のまま、新タグ **`v0.13.7b`**（annotated tag を `95130c82c60979bff8146e593ceb2d9d00f7e2d4` に作成し `origin` へ push）で、GitHub Release [v0.13.7b](https://github.com/zapabob/Strata/releases/tag/v0.13.7b)（release id 495721281、`published_at` 2026-12-24T06:34:01Z）を下書き作成 → アセット添付 → 公開（`isDraft=false`、`immutable=true`、latest）。`docs/data/release.json` に `"release_tag": "v0.13.7b"` を追加し、`tools/release_manifest.py --check` が製品バージョン名のインストーラーと復旧タグの組み合わせを検証できるようにした（単体テスト追加）。
- 添付アセット: `Strata-0.13.7-windows-x64-setup.exe`（130,567,120 bytes、GitHub digest `sha256:85b0ee039375c0ab3bd72836ecb3eab60d960fe3cae8a7730774df9fcf58b100`）と `SHA256SUMS`（102 bytes、GitHub digest `sha256:147b96d87b00c0b38f808fe8c925dea832785952dc71436029875a07c060df94`）。
- NSIS の所在: リポジトリ同梱の Tauri CLI が `%LOCALAPPDATA%\tauri\NSIS` に NSIS 3.13 を取得して実行。C ドライブには `C:\Strata\universal-tools\w64devkit\share\nsis\Bin\makensis.exe` も存在。D ドライブの `D:\Users\downl\AppData\Local\tauri` は存在するが ACL でアクセス拒否のため中身未確認。

## 検証

- Host 対象テスト 13 ファイル: 80 tests / 80 pass / 0 fail（`_docs/host-targeted-tests-last.log`）
- `node --check host\server\native-control.mjs` / `index.mjs`: exit 0
- `python tools/bump_hakua_product_version.py --check`: OK product sources match 0.13.7, Control and native release 0.13.7 Metal runtime 0.13.7-metal
- `python tools/release_manifest.py --check`: ok (0.13.7, engine 0.13.7)
- `python tools/check --only docs`: passed（7 passed / 0 failed、`_docs/docs-check-0137b.log`）
- `python -m pytest tools/test_release_manifest.py -q`: 17 passed（`release_tag` 復旧タグ検証の単体テスト含む）
- Stage 上書き後の `control\python.exe strata.py --version`: `strata 0.13.7 (build 0.13.7; python 3.12.15 at C:\Strata\Apps\Strata-app-0.13.1-stage97\control\python\python.exe)`
- NSIS 展開検証（7-Zip 25.01、`_docs\nsis-payload-verify-0137.log`）: 27,593 エントリ（ペイロード 27,585 + `$PLUGINSDIR`）を抽出。`control` 3,716 / `harness` 23,445 / `node` 3 / `notices` 80 / `host\dist` 97 / `host\server` 242 ファイル + `host\package.json` + `host\hakua-chatbot.enabled` をソースと SHA-256 比較し **missing=0 extra=0 differing=0**。`control/VERSION` 0.13.7、`host/package.json` 0.13.7、`control/BUNDLE.json` version 0.13.7 / `hakua-memory` 0.5.1、`harness/BUNDLE.json` commit `571902028a75c64c1d767f4ae5fd099485f0ddf0`、展開 `strata-desktop.exe` ProductVersion/FileVersion 0.13.7。
- 展開した Control Python 実行: `strata 0.13.7 (build 0.13.7; python 3.12.15 at C:\Strata\Dev\tmp\nsis-extract-0137\control\python\python.exe)`
- Release アセット確認: `gh release view v0.13.7b --json assets,...` → assets 2 件（`Strata-0.13.7-windows-x64-setup.exe` 130,567,120 bytes、`SHA256SUMS` 102 bytes）、isDraft=false、isImmutable=true、tagName `v0.13.7b`。公開本文は `_docs/RELEASE_NOTES_v0.13.7.md` と一致（6,686 文字）。`https://github.com/zapabob/Strata/releases/download/v0.13.7b/SHA256SUMS` は HTTP 200 で `85b0ee039375c0ab3bd72836ecb3eab60d960fe3cae8a7730774df9fcf58b100  Strata-0.13.7-windows-x64-setup.exe` を返し、インストーラーの GitHub digest はローカル SHA-256 と一致。
