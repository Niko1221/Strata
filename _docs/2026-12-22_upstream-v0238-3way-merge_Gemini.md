# 公式 `upstream/main` (`v0.2.38` / engine `0.1.90`) 3-Way マージ実装ログ

- 日付: 2026-12-22
- 実装AI: Gemini (Antigravity)
- 対象ワークスペース: `C:\Strata\Dev\Strata`
- マージ対象: `upstream/main` (`dcdffb052`, `v0.2.38`, merge-base `7c98495a3`) → `main` (`380aa3e81`, Hakua `0.13.2`)

## 1. 概要・方針

- 公式 `upstream/main`（`v0.2.38` / engine `0.1.90`、30 コミット）の最新機能・バグ修正・ハードニング（公式 `strata-glimmer` エンジン、Ampere/Ada/Blackwell/HIP/Metal/SYCL バックエンド、DP4A/softmax/SWA ハードニング、zero-cuBLAS GPU vision、ATEM dialect 修正、single-pass `strata update`、App Host / Control / CLI / MCP の Glimmer 統合）を取り込み。
- Hakua 独自機能は 1 つも落とさず完全に維持し、公式 API に追従させて 3-way マージを実施。
- 未コミット変更は事前に `git stash push -m "pre-upstream-v0.2.38-merge"` で安全退避。
- 競合 40 ファイルすべてを再現可能な Python 3-way マージ解消スクリプトで体系的に解消（`engine/src/muse_glimmer/*` は競合 0 件）。

## 2. 主な競合解消と独自優位点の維持（40 ファイル）

- **Engine Core (2 ファイル)**
  - [engine/CMakeLists.txt](file:///C:/Strata/Dev/Strata/engine/CMakeLists.txt): Hakua 統一バージョン `0.13.2` を維持。
  - [engine/include/strata/artifact/model_family.hpp](file:///C:/Strata/Dev/Strata/engine/include/strata/artifact/model_family.hpp): 独自 `Qwen38Dense`, `NemoChonk`, `MuseGlimmer`, `Inkling2 = Inkling2Loop` を維持しつつ、公式の `arch == "muse-glimmer" || arch == "muse_glimmer"` と `-DSTRATA_BUILD_GLIMMER=ON` メッセージを統合。
  - `engine/src/muse_glimmer/*`（Top-2 Zero-Sync CUDA Graph、DB-TC32、Fused GU/Down/QG/KV/PostFFN、DSV4.1 DSE1 N-gram + mHC-Q8 単一 GGUF、厳密 O(1) 4-Way キャッシュ + Win32 OVERLAPPED）は競合 0 件で完全維持。
- **App Host / GUI (12 ファイル)**
  - [index.mjs](file:///C:/Strata/Dev/Strata/app/host/server/index.mjs), [native-control.mjs](file:///C:/Strata/Dev/Strata/app/host/server/native-control.mjs), [native-settings.mjs](file:///C:/Strata/Dev/Strata/app/host/server/native-settings.mjs), [run-config-check.mjs](file:///C:/Strata/Dev/Strata/app/host/server/run-config-check.mjs): 独自の `servingPolicy`, `strata_cache_session`, `getEffectiveSystemPrompt`, `activation_steering`, `denseConfig`, `autoSteering`, `refusalProjection`, `followQ36`, `deepseek_speedups`, `ling32_mtp_mode` を完全維持しつつ、公式の `isGlimmer`, `GLIMMER_ARCH`, `glimmerEffortWord`, `glimmerEffortPatch`, `glimmerMtpPatch`, `glimmer_mmproj`, `glimmer_draft`, `glimmer_vision_device` を統合。
  - [NativeModels.tsx](file:///C:/Strata/Dev/Strata/app/host/src/components/NativeModels.tsx), [NativeSettings.tsx](file:///C:/Strata/Dev/Strata/app/host/src/components/NativeSettings.tsx), [SettingsUpdates.tsx](file:///C:/Strata/Dev/Strata/app/host/src/components/SettingsUpdates.tsx), [native-catalog.ts](file:///C:/Strata/Dev/Strata/app/host/src/lib/native-catalog.ts), [native.ts](file:///C:/Strata/Dev/Strata/app/host/src/lib/native.ts), [store.ts](file:///C:/Strata/Dev/Strata/app/host/src/lib/store.ts): 独自の `ExpertCatalog`, `ActivationSteering`, `actualMemoryReceipt`, `isDense`, `ordinaryKv`, `deepseekContexts`, `MUSE_GLIMMER_FAMILY`, `isDsv41Family` を維持しつつ、公式の `GLIMMER_FAMILY`, `GLIMMER_CONTEXTS`, `KV_GLIMMER_CHOICES`, `GLIMMER_EFFORT_CHOICES`, `GLIMMER_PARALLEL_CHOICES`, `GLIMMER_HIDDEN_FIELDS` を統合（TypeScript strict 準拠で冗長比較を整理）。
  - [draft-layer.test.mjs](file:///C:/Strata/Dev/Strata/app/host/tests/draft-layer.test.mjs), [qa1-storage.test.mjs](file:///C:/Strata/Dev/Strata/app/host/tests/qa1-storage.test.mjs): 公式 `glimmer_effort` 追従＋Hakua `VERSION` 整合維持。
- **Terminal / Serve / Control / CLI / MCP (16 ファイル)**
  - [server.py](file:///C:/Strata/Dev/Strata/terminal/serve/server.py), [frontend.py](file:///C:/Strata/Dev/Strata/terminal/serve/frontend.py), [engines.py](file:///C:/Strata/Dev/Strata/terminal/serve/server_parts/engines.py), [test_family_name.py](file:///C:/Strata/Dev/Strata/terminal/serve/test_family_name.py): 独自の `deepseek41` (`deepseek_shared_start`, `_NUMERIC_EFFORT`), `qwen38_dense`, `control_vector`, `q36_private_cache`, `gpu_roles_active`, `native_family` を維持しつつ、公式の `MuseVision`, `MuseOutputParser`, `muse_engine`, `muse_dialect`, `_penalty_keys`, `FAMILY_MODEL_NAMES` (`qwen4exp_q4_lite`, `nemochonk`, `muse-glimmer`) を統合。
  - [setup.py](file:///C:/Strata/Dev/Strata/terminal/setup.py), [updater.py](file:///C:/Strata/Dev/Strata/terminal/strata_control/updater.py), [strata_mcp.py](file:///C:/Strata/Dev/Strata/terminal/tools/strata_mcp.py), [strata_tokenizer.py](file:///C:/Strata/Dev/Strata/terminal/tools/strata_tokenizer.py), `launch/{catalog,cmd,modelstate,runner,settings}.py`: 独自の `MULTI_FILE_FAMILIES`, `MUSE_GLIMMER_FAMILIES`, `update_dsv41`, `nemochonk_gguf_path`, `HP_LIGHTCONE_MODES`, `tekken`/`tekken-num3` を維持しつつ、公式の `GLIMMER_FAMILIES`, `install_glimmer`, `control_first_handoff`, `LLAMA4_PRES`, `glimmer_fit_row`, 拡張 `KV_MODES` (`nvfp4` 等) を統合。
- **メタデータ・ドキュメント (10 ファイル)**
  - `VERSION` (`0.13.2`) と整合するパッケージ定義を維持しつつ、[AGENTS.md](file:///C:/Strata/Dev/Strata/AGENTS.md), [README.md](file:///C:/Strata/Dev/Strata/README.md), [tools/packaging/README.md](file:///C:/Strata/Dev/Strata/tools/packaging/README.md), [docs/data/release.json](file:///C:/Strata/Dev/Strata/docs/data/release.json) の upstream 参照を `0.2.38 / 0.1.90` に更新。

## 3. 検証結果

- 独自＋公式 18 ファイル / 65 シンボル自動監査: **`missing = 0`**
- 全 16 Python マージファイル `py_compile`: **全パス**
- `app/host/server/*.mjs` 構文チェック (`node --check`): **`NODE_CHECK_EXIT=0`**
- `app/host` TypeScript 厳密型チェック (`tsc --noEmit`): **`TSC_EXIT=0`**
- `app/host` 本番 Web ビルド (`pnpm.cmd run build`, Vite 6.4.6): **`GUI_BUILD_EXIT=0`**（621 modules）
- Node 自動回帰（Muse/DeepSeek/Q8/Sidebar/Draft/Storage 39/39 + UI 回帰 58/58）: **97 / 97 パス**
- **Playwright 実ブラウザ E2E 回帰**（`playwright-core` + Edge/Chromium, `http://127.0.0.1:8791`）: **`PW_REAL_E2E_EXIT=0`**
  - `/#/chat` (`bodyLen=2939`, 91 buttons), `/#/models` (`bodyLen=2691`, 87 buttons), `/#/settings` (`bodyLen=4307`, 137 buttons), `/#/monitor` (`bodyLen=2053`, 69 buttons), `/#/serving` (`bodyLen=2067`, 77 buttons) — 全 5 画面 `Strata v0.13.2` 正常描画・**`PAGE_ERRORS: 0`**
- Python 単体テスト (`test_family_name.py`, `test_tui2_023_versions.py`): **9 / 9 パス (`PY_CORE_EXIT=0`)**
- エンジンビルド (`strata`, `strata-muse-glimmer`): `task-387` にてビルド実行中（完了後に結果追記）。

## 4. 残留リスク・推奨次アクション

- `git stash` に退避したマージ前の作業ツリー変更（`pre-upstream-v0.2.38-merge`）は必要に応じて内容を確認のうえ選択的に適用する。
- エンジンビルド完了後、3-way マージを `main` へコミット＆プッシュし、先にベイク完了した `D:\Strata-Baked\Muse-Glimmer-1.5-30B-CMoE-Top2-Q4_K.gguf` で 3 アーム A/B/C ベンチマークを再実行する。


## v0.13.3 リリース・公式 `strata-glimmer` Engram/QSA 結線・ビルド・検証ログ

### 1. 公式版 Muse (`strata-glimmer`) への DSV4.1-1214 Engram & QSA インデクサー結線
- 新規作成: `engine/src/glimmer/glimmer_qsa_engram.cuh`
  - DSV4.1-1214 DSE1 N-gram + 4-stream Sinkhorn-Knopp mHC-Q8 単体 GGUF (`--engram-corr`, `--dsv41-shard3`, `STRATA_MUSE_ENGRAM_CORR_FILE`, `STRATA_MUSE_DSV41_SHARD3`) を公式 `strata-glimmer` (`glimmer_engine.cu`) へ統合。
  - QSA スパース注意インデクサー (`--qsa-index FILE|auto|off`, `STRATA_MUSE_QSA_INDEX`, `MGQSA001` サイドカー + 光円錐 `MuseCone` 時間境界 + FP16/Q8_0 マスク付き GQA デコード) を公式 `strata-glimmer` へ統合。
- CLI / GUI 結線: `terminal/serve/muse_kind.py`, `terminal/serve/frontend.py` (`kind`→`fmt` 修正), `app/host/server/glimmer.mjs`, `app/host/server/native-control.mjs`。
- 重複関数修正: `engine/include/strata/artifact/gguf_reader.hpp` の重複 `check_architecture_muse_glimmer` を整理。

### 2. セマンティックバージョン `0.13.3` & 8言語 README リライト（猫耳はくあ + MoE化手順）
- `VERSION`, `CONTROL_VERSION`, `engine/CMakeLists.txt`, `engine/metal/CMakeLists.txt` (`0.13.3-metal`), `terminal/strata_cli/__init__.py`, `AGENTS.md`, `app/desktop/*`, `app/host/*`, `docs/data/release.json` をすべて `0.13.3` へ統一。
- `docs/media/hakua-v0133-nekomimi-release.jpg` を新規生成し、全 8 言語 `README*.md` へ猫耳はくあ紹介・公式 `strata-glimmer` Engram/QSA 結線・Dense→MoE-4 / CMoE Top-2 ベイク手順を反映。

### 3. ビルド・上書きインストール・検証結果
- **ネイティブエンジン 3 ターゲットビルド (`sm_86;sm_120`, CUDA 13.5)**:
  - `strata.exe` (`strata 0.13.3`, families: `qwen4exp qwen35moe nemochonk muse-glimmer`)
  - `strata-muse-glimmer.exe` (`strata-muse-glimmer 0.13.3`)
  - `strata-glimmer.exe` (`strata-glimmer 0.13.3 (muse-glimmer)`, `--engram-corr`, `--dsv41-shard3`, `--qsa-index` 確認済)
  - `BUILD_ALL_0133_EXIT=0`
- **上書きインストール先**: `C:\Strata\Dev\engine-local\` および `C:\Strata\Dev\Strata\terminal\engine\`
- **Python テスト**:
  - `tests/terminal/test_tui2_023_versions.py` + `serve/test_family_name.py`: **9/9 パス** (`PY_0133_EXIT=0`)
  - `serve/test_muse_kind.py`: **18/18 パス** (`MUSE_KIND_TEST_EXIT=0`)
- **Cleanroom 検証**: `tools/check_no_ggml.py --sources`: **0 problem(s)** (`NOGGML_EXIT=0`)
- **GUI ビルド & 回帰テスト**:
  - `tsc --noEmit`: `TSC_EXIT=0`
  - `pnpm.cmd run build` (Vite 6.4.6, 621 modules): `GUI_BUILD_EXIT=0`
  - Node E2E テスト全 11 スイート: **97/97 パス** (`GUI_NODE_E2E_EXIT=0`)
  - 実 Chromium Playwright E2E (`http://127.0.0.1:8791`, `/#/chat`, `/#/models`, `/#/settings`, `/#/monitor`, `/#/serving`): **`PAGE_ERRORS 0`** (`PW_0133_E2E_EXIT=0`)
- **リリースアーカイブ**: `C:\Strata\Dev\output\release-0.13.3\` に Engine ZIP・All-in-One ZIP・`SHA256SUMS.txt` を生成。
