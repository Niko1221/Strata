# 2026-12-06 Tauri シェル再ビルドと Control バンドル再配布（0.11.5 リリース時の残課題②-①）

## 概要

0.11.5/0.11.6 で残課題として記録した2点に着手した。

1. **Control バンドルの再ステージ（再配布の前提）**: `py -3 app/desktop/scripts/stage-control.py` を exit 0 で完走。`app/desktop/src-tauri/resources/control` に Qwen4 対応の `strata-control 0.8.0` をステージ。`--check` exit 0、`installer ok: 28 models, 7 families`（6 → 7 は Qwen4 追加）。staged Control の `model_table(hw)` は **13 families** で `qwen4exp_q4_lite :: Qwen4-35B-A3B (Uncensored)` を提供。
2. **Tauri シェル再ビルド**: リリース入力のステージとガード通過を準備中（詳細は後半）。

## 背景・要求

0.11.5 残課題: ① Tauri シェルが未リビルド（exe は 0.11.0 のまま）② Control バンドルの再配布が未実施。

## 実装内容

### Control の再ステージ

```
py -3 app/desktop/scripts/stage-control.py        # exit 0
py -3 app/desktop/scripts/stage-control.py --check  # exit 0
```
- バンドル: Python 3.12.15 + ロック済み wheel（ハッシュ検証） + strata_control + strata_cli/serve/tools
- 成果: `strata-terminal-0.8.0-windows-x86_64.zip` 63,823,847 B / sha256 `d2508a294393c97b38cc7e85adc607ea7e2efb33b0001c34b3e376c4b420024f`
- Qwen4 ファイル確認: `qwen4_family.py`・`qwen4_fit.py`・`qwen4_35b.py`・`data/qwen4-sources.json` が staged Control に存在、`setup.py` に `qwen4_35b` 参照 7 箇所

**注意**: 最初 `--wheelhouse` 付きで実行したところロックと不整合で失敗（exit 1）。wheelhouse は 2026-11-16 時点のもので現在のロックと不一致。ネットワーク経由（`--require-hashes` でハッシュ検証）の既定経路で成功。

### シェル再ビルドの入力ステージ

`verify-release.mjs`（Tauri beforeBundleCommand のガード）が要求する入力を、このワークツリーにステージした。原本はユーザーの親チェックアウト（`C:\Users\downl\Documents\ChatGPT\Strata`、**ブランチ `feat/ergo-12gb-vram` の作業中ツリー。ブランチ切替・上書きは一切していない**）。複製のみ。

| 入力 | 原本 | 検証 |
|---|---|---|
| `engine-bundle`（628.5 MB, 7 files） | 親チェックアウト | `0.8.5-windows-x86_64-cuda-cuda13/engine-component.json` あり |
| `node`（89.7 MB, 3 files） | 親チェックアウト | `node.exe` sha256 = `86fc4785327db5f5c7558dc6156c543b433c313e813a222e088086222ab4afa6`（ピン一致）、LICENSE = `ed34dd8e…`（一致） |
| `notices`（0.8 MB, 102 files） | 親チェックアウト | `NOTICES.json` あり |
| `harness`（261.4 MB, 23,419 files） | 親チェックアウト | `BUNDLE.json` commit = `571902028a75c64c1d767f4ae5fd099485f0ddf0`（ピン一致） |
| `local-backends`（1,395.8 MB） | 親チェックアウト（prism / turboquant） | 両 `runtime.json` あり |
| `local-backends/basinkv`（601.5 MB, 25 files） | **インストール済みコンポーネント** `%LOCALAPPDATA%\Strata\components\local-backends\basinkv` | `runtime.json`: schema=1 / backend=basinkv / version=0.1.1 / target=windows-x86_64-cuda-sm120a / releaseQualified=false / source.dirty=true / basinCommit=267036b8…（24 files を宣言） |

BasinKV のみ親チェックアウトに無く、インストール済みコンポーネント（更新フィードから入った同一のレビュー済み成果物）を使用した。

### 公開 UI（public package）の再ビルド

```
node --version → v24.22.3（resources/node を PATH 先頭に）
STRATA_PUBLIC_PACKAGE=1
STRATA_PUBLIC_ASSETS=H:\Strata\releases\hakua0111-public-assets
STRATA_PUBLIC_ASSETS_RECEIPT=H:\Strata\releases\hakua0111-public-assets.receipt.json
npm run build    # app/host
```
- 公開アセットは `py -3 tools/packaging/full_assets.py --output … --sources …` で再生成。`lucide_commit=03f11e2d…`（ピン一致）、20 files / 56 icons。
- 結果: `nodeVersion=24.22.3 publicPackage=true publicAssetCommit=03f11e2d…`、82 assets / 796 sources、未許可フォント（gtwalsheim）0。

### 通ったガード / 修正した不整合

- `verify-release.mjs`: Control ツリー成員不一致 → `terminal/strata_control/__pycache__`（自分の py_compile/probe が作った .pyc 残渣 28 個、git 未追跡）と、staged Control 内の probe 残渣 38 個を除去して解消。
- Harness: `prepare-harness-bundle.mjs`（beforeBuildCommand の一部）を実行し、未適用パッチ `strata-fs-search-partial-v1`・`strata-mcp-session-reconnect-v1` を適用・記録。
- 残る確認: BasinKV ステージ後の `verify-release.mjs` 再実行（実行中）。

## インシデント: アプリが一時起動不能になった（復旧済み）

`.gguf`/dist の入れ替え中、インストール済みアプリの identity が不一致になり GUI が起動しなくなった。

```
The desktop (0.11.0) and screen (0.11.5) are from different releases.
```

**原因（コードで確認）**: `app/host/src/main.tsx` は起動時に `/api/app/build` を照会し、`app/host/src/lib/build-identity.ts` の `buildMismatch(rendererVersion, identity)` で比較する。**screen（renderer）バージョンはビルド時に `app/host/package.json` から焼き込まれる**（`import { version as rendererVersion } from '../package.json'`）。インストール済み dist は 0.11.5 時にビルドしたもの（screen=0.11.5 焼き込み）、shell（exe）は 0.11.0 → `desktop と screen の不一致` で拒否。

**復旧**: `host-dist-backup-20261206-100505`（= 0.11.0 時代の公開パッケージビルド、node 24.22.3 / 82 assets）を installed `host/dist` に戻し、installed `host/package.json` を 0.11.0 に一致させた。機密性のため 0.11.5 時代の dist は `host-dist-0115-installed-20261206-110656` に保管。

**復旧の検証（GUI 実画面）**: health 200（12s）、`/api/app/build` → `{"host":"0.11.0","shell":"0.11.0"}`、実ブラウザで `recovery screen: none` / `app rendered: true` / `pageerrors=[]`。

**教訓**: `/api/health` 200 と API 直接呼び出し（`/api/native`）は **GUI の起動可否を保証しない**。GUI 検証は実ブラウザで recovery 画面が出ないことを確認する必要がある。`docs/HAKUA_RELEASE.md` の 0.11.6 記録にも、API カタログ確認が GUI 確認ではない点を明記する。

## 実行コマンド

```powershell
py -3 app/desktop/scripts/stage-control.py --check
py -3 tools/packaging/full_assets.py --output H:\Strata\releases\hakua0111-public-assets --sources H:\Strata\releases\hakua0111-lucide-sources
$env:PATH="…\resources\node;$env:PATH"; $env:STRATA_PUBLIC_PACKAGE='1'; … ; npm run build   # app/host
node app/desktop/scripts/verify-release.mjs
robocopy "<primary checkout>\resources\<dir>" "<worktree>\…\resources\<dir>" /E      # engine-bundle, node, notices, harness, local-backends
robocopy "%LOCALAPPDATA%\Strata\components\local-backends\basinkv" "…\resources\local-backends\basinkv" /E
```

## Control バンドルの再配布（② 完了）

`feed_tool.py pack-control` でフィード用コンポーネントアーカイブを作成した。

```
py -3 tools/packaging/feed_tool.py pack-control "app/desktop/src-tauri/resources/control" \
    --out "H:\Strata\releases\hakua0116-control" --version 0.8.0 --platform windows-x86_64 \
    --format tar.gz --url-prefix "control/"
```

| 成果物 | 値 |
|---|---|
| `strata-control-0.8.0-windows-x86_64.tar.gz` | **64,393,387 B（61.40 MB）** |
| sha256 | **`3f3c8089220ab4595a4bf81e981108f54209b7e270969036fb3b8c4caa220e8b`** |
| `installed_bytes` | 215,256,433 |
| entry / platform / version | `strata.py` / `windows-x86_64` / `0.8.0` |
| 併生成 | `<name>.tar.gz.entry.json`（フィードエントリ） |

保存先: `H:\Strata\releases\hakua0116-control\`。このアーカイブは Qwen4 対応 Control（13 families）を含む。

### Control アーカイブの GitHub 公開

**最初の2回が拒否された**:
1. `gh release upload v0.11.6 …` → `HTTP 422: Cannot upload assets to an immutable release.`
2. `gh release create control-0.8.0-windows-x86_64 …` は成功したが、その後の `gh release upload …` → 同じく 422。

**判明した仕組み**: このリポジトリでは、**リリースは作成と同時に asset を添付でき、後からの追加・編集は不可**（イミュータブル）。プローブ（asset 1個を添付して作成 → 削除 → 作り直し）で確認した。なお、**一度使ったタグ名は再利用できない**（`tag_name was used by an immutable release`）。

**対応**: 新しいタグ `control-0.8.0-windows-x86_64-20261206` を作成し、asset 2個を**作成時に同時に添付**して公開した。

```
gh release create control-0.8.0-windows-x86_64-20261206 \
  --title "Strata Control 0.8.0 (windows-x86_64) - with Qwen4-35B-A3B" \
  --notes-file …notes-control-080.md \
  strata-control-0.8.0-windows-x86_64.tar.gz  …tar.gz.entry.json
```

| 検証 | 結果 |
|---|---|
| 公開先 | https://github.com/zapabob/Strata/releases/tag/control-0.8.0-windows-x86_64-20261206 |
| assets | `strata-control-0.8.0-windows-x86_64.tar.gz`（64,393,387 B）+ `.entry.json`（300 B） |
| 匿名ダウンロード照合 | **sha256 `3f3c8089220ab4595a4bf81e981108f54209b7e270969036fb3b8c4caa220e8b` = ローカルと一致** |

プローブ用に作った tag/release（`control-0.8.0-windows-x86_64`、`…-c1`）は削除済み。

## エンジンビルド（① の前提）

`verify-release.mjs` のガードは「ステージされたエンジンコンポーネントの `native-build.json` が、リポジトリ現行 `engine/` のソース一覧と一致すること」を要求する。ステージ済み 0.8.5 は 1287 エントリ、現行は **1758 エントリ**で不一致。**フルビルドが必要**。

**実際のレシピ（インストール済みコンポーネントの `native-build.json` から逆引き）**:
- `cmake -S engine -B <build> -G Ninja -DCMAKE_BUILD_TYPE=Release`
- `-DSTRATA_PORTABLE=ON -DSTRATA_ENABLE_CUDA=ON -DSTRATA_BUILD_TESTS=OFF`
- `-DCMAKE_CUDA_ARCHITECTURES=86-real;120-real;120-virtual`
- jobs 5（AGENTS の5ジョブ規約）、CUDA 13.5.37、MSVC 19.44（VS 2022 Community、**vcvars64.bat 必須**）
- `py -3 tools/packaging/package_engine.py --src <build> --backend cuda --variant cuda13 --version <engine version> --arch sm_86 --arch sm_120 --out resources/engine-bundle --include native-build.json`

**版数の落とし穴（重要）**: `verify-release.mjs` は
`run.stdout.includes(engine)` を要求する（`engine` = コンポーネントのマニフェスト版数）。つまり **exe の `--version` 出力にコンポーネント版数が含まれていなければならない**。エンジンが印字するのは `engine/CMakeLists.txt` の `project(strata VERSION …)` で、上流 0.2.26 取り込み後は **`0.1.75.0`**（製品番号 0.11.6 ではない）。証拠: staged 0.8.5 の exe → `strata 0.8.5`（取り込み前）、インストール済み 0.10.4 の exe → `strata 0.1.75.0`。**最初のビルドは製品版数 0.11.6 をコンポーネント版数にしており、数時間の Compile 後に落ちる設計だった**ため、コンパイル前に中止して修正した。

**ビルドスクリプト**: `C:\Users\downl\AppData\Local\Temp\opencode\build-hakua-0116-engine.mjs` + `run-engine-build.cmd`（vcvars + CUDA 13.5 を PATH 先頭に）。ログ: `H:\Strata\builds\hakua-0116-engine-build-r3.log`。

**注意**: `tools/build_hakua_engine.mjs`（repo の helper）はレイアウト移動後も `../apps/host/...` を import しており**現状は壊れている**。今回はその helper を使わず、同等の identity レコード（schema/version/entrypoint/sha256/sources/recipe）を直接生成した。

## シェル再ビルド（① はガードで停止）

`verify-release.mjs` を BasilKV ステージ後に再実行。BasinKV は通過したが、次のガードで停止:

```
Error: Native engine sources changed: rebuild the engine
  at verifyNativeBuild (release-integrity.mjs:121)
```

**意味**: ステージされたエンジンコンポーネント（0.8.5）の `native-build.json` に記録されたソース一覧と、リポジトリ現行 `engine/` のソース一覧が一致しない。実測:

```
engine sources then (0.8.5 build): 1287
engine sources now  (repo):        1758
```

（上流 0.2.26 の取り込みとエンジン再ビルドでソースが増えている。）この PC に構成済みの CMake ビルドツリーは無く（`H:\Strata` 配下を深さ5で探索、`CMakeCache.txt` / `build.ninja` 0 件）、**エンジンはフルスクラッチの CUDA ビルド**になる（3エンジン × sm_86/sm_120）。

## テスト・検証結果（現時点）

| 検証 | 結果 |
|---|---|
| `stage-control.py` | **exit 0** |
| `stage-control.py --check` | **exit 0**（28 models / 7 families） |
| staged Control の `model_table` | **13 families**、Qwen4 あり |
| staged Control の Qwen4 ファイル | 4 ファイル確認（family・fit・35b・sources.json） |
| 公開 UI ビルド | node 24.22.3 / publicPackage true / ピン一致 / gtwalsheim 0 |
| node・LICENSE・harness・notices・engine-component のピン | **すべて一致** |
| BasinKV ステージ | 25 files / 601.5 MB、manifest のピン（schema/backend/version/target/dirty/basinCommit）適合 |
| Control フィードアーカイブ | **64,393,387 B / sha256 3f3c8089… / installed_bytes 215,256,433** |
| `verify-release.mjs` | Control・notices・harness・node・local-backends は通過、**エンジンソース不一致で停止** |
| インストール済みアプリ GUI | **復旧確認（app rendered true / page error 0）** |

## シェル再ビルドと Qwen4 GUI 修正（追記）

- **エンジン**: フル CUDA ビルド（Ninja、5 jobs、`86-real;120-real;120-virtual`、CUDA 13.5.37、MSVC 19.44）成功。`strata 0.1.75.0`、コンポーネント `0.1.75.0-windows-x86_64-cuda-cuda13`（622.9 MiB / 7 files / sha256 `57389aee…`）。ビルド中に2件のソース側不具合を修正:
  - `engine/cmake/strata_gpu_engine.cmake`: `pinned_shared_win_test` が `strata_kernels_cpu` をリンクしておらず LNK2019（Linux の sibling にはあった）。
  - `engine/src/core/expert_source.cpp`: `clamp_budget_to_shared_segment` の定義が上流取り込み（6b10cba43）で失われていた。オリジナル d4ed2dfef から復元。
- **release guard**: `verify-release.mjs` → `Release payload verified: Hakua 0.11.6, engine 0.1.75.0, Control 0.8.0`（exit 0）。
- **シェル**: `npm run build:app` 相当（UI 公開パッケージ + `tauri build --no-bundle`）成功。`strata-desktop.exe` 7,538,176 B、ProductVersion/FileVersion **0.11.6**、sha256 `6559737c0404fc70f44f4019fb295c8d64127e29e65497c0799c37a563aeed39`。上書きインストール実施（バックアップ 582.8 MB）。
- **実機**: `/api/app/build` → `{"host":"0.11.6","shell":"0.11.6"}`（identity gate を本来の形で通過）、health 200、GUI レンダリング（recovery なし / pageerror 0）、タイトルバー `Strata v0.11.6`。
- **Qwen4 が GUI のファミリーメニューに出ない**: API カタログは13 families（Qwen4 あり）なのに、UI の `nativeCatalogModels` がタイトル中の "35B-A3B" で Qwen4 を Qwen3.6 グループに吸い込んでいた。上流の同ファイルには `QWEN4_FAMILY` と `orderQwen4Sizes` による独立グループ処理が既に存在（つまりフォーク側の古い UI コードが原因、上流 Issue なし）。`app/host/src/lib/native-catalog.ts` に明示ブランチを追加し、回帰テスト `app/host/tests/qwen4-family-picker.test.mjs`（2/2 GREEN）を追加。UI とシェルを再ビルドして反映。
- **ループトランスフォーマー**: このフォークにも Qwen4 用が既に存在（Control `qwen4_family.py`・`server/qwen4.mjs` の `QWEN4_LOOP_*`・`src/lib/qwen4.ts` の `QWEN4_LOOP_READY`/`q4_loop`）。今回の変更では無変更。古いのは Models 画面の Qwen4 固有表示（既存 `qwen4-family.test.mjs` が期待する `isQ4Selected`/`qwen4Contexts` など）で、別案件として残る。

## 残留リスク

- Models 画面の Qwen4 固有パネル（コンテキスト選択・Effort・Loop 行）は上流の最新版とまだ不一致（既存 `qwen4-family.test.mjs` は失敗のまま）。ファミリー選択自体は修正済み。
- **親チェックアウトはユーザーの作業中ブランチ**（`feat/ergo-12gb-vram`）。触っていない。ステージ入力は複製のみ。
- BasinKV をインストール済みコンポーネントから持ってきた。ガードはピン（manifest のソース宣言・パッチダイジェスト・ファイル一覧）で検証するため、バイトが同一でもピン不一致なら失敗する（ガードの誠実な動作）。
- 一般モデル品質・GPU 並列は非保持（`releaseQualified=false`）。Qwen4 重みは本 PC に無く推論未実施。

## 次の推奨アクション

1. `verify-release.mjs` 通過後、同梱 Node 24.22.3 を PATH 先頭に置き `CARGO_BUILD_JOBS=5 npm run build:app` でシェルをビルド。
2. 新 exe をインストール済みアプリへ導入（旧 exe バックアップ、host/dist を 0.11.6 公開ビルドに更新、control を staged 版へ更新）→ shell=screen=host=0.11.6 で Gate 一致を実ブラウザで確認。
3. Control バンドルを `feed_tool.py pack-control` でフィード用アーカイブ化し、更新フィード/release asset として配布する（実行中）。
</content>
</invoke>