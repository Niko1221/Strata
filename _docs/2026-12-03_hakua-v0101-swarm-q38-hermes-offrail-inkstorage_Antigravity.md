# 実装ログ & 再起動再開チェックポイント: Strata Hakua v0.10.2 並行最適化・Hermes連携・Offrail-27B・Inklingストレージ改修

- **最終更新**: 2026-12-03 12:25 JST（ボード `#69` 時点）
- **実装 AI**: Antigravity (Coordinator + Swarm Workers)
- **アクティブ Goal (`/goal`)**: セマンティクスバージョンを `0.10.1` -> **`0.10.2`** へアップ → ビルド → 上書きインストール → README リライト → コミット・プッシュ・タグリリース `v0.10.2`
- **対象リポジトリ / Worktree**: `zapabob/Strata` (`main` worktree `H:\Strata\worktrees\hakua-memory-main-release`, base HEAD `4110fa01cda3dda52ca55a517f1bae9681f7ddc8`)
- **対象ハードウェア**:
  - GPU 0: NVIDIA GeForce RTX 5060 Ti 16 GB (`SM 12.0`, Blackwell, 448 GB/s GDDR7, 36 SMs, PCIe Gen3 x8)
  - GPU 1: NVIDIA GeForce RTX 3080 10 GB (`SM 8.6`, Ampere, 760 GB/s GDDR6X, 68 SMs, PCIe Gen3 x4)
  - Driver `621.40`, CUDA Toolkit `13.5.37`, MSVC `14.44.35207`, WinSDK `10.0.26100.0`

---

## 0. 全体進捗サマリー（2026-12-03 12:25 JST）

```text
Hermes Strata Config : 100%|████████████████████| VERIFIED (config.yaml + .env 更新・custom:strata 除外解除)
cuda-rebuild 0.10.1  : 100%|████████████████████| VERIFIED (#68 PASS: strata.exe --loop-adapter ビルド・tar.gz・ローカル配置済)
offrail-model (#49)  : 100%|████████████████████| VERIFIED (#68 PASS: Offrail-27B-12G.gguf DL・Strata/Hermes登録・PrismML確認済)
PTQ1_0 仕様解析 (#65): 100%|████████████████████| DONE (Offrail-27B = Q38 is27 完全一致 / PTQ1_0=143 仕様確定)
ink-storage (#50)    : 100%|████████████████████| DONE (単位3 #68 PASS 2/2, 単位1 0 failures & プローブ改善)
release-docs 0.10.2  :  50%|██████████░░░░░░░░░░| WORKING (SemVer 0.10.1->0.10.2 アップ & 全 README リライト中)
Q38-RH-Opt + PTQ1_0  :  80%|████████████████░░░░| WORKING (Phase 1 実機ベンチ + Phase 2 PTQ1_0 & dp4a/Stream-K)
qwen4-neon-ablit(#69):  20%|████░░░░░░░░░░░░░░░░| RUNNING (Lord-H4D3ZS/qwen4-neon-abliterated HF 構成・容量調査中)
v0.10.2 最終ビルド   :   0%|░░░░░░░░░░░░░░░░░░░░| PENDING (Q38 + release-docs 完了後にビルド・上書き導入・タグリリース)
```

---

## 1. ディスク保存済み & 独立検証済み成果（再起動しても消えない状態）

### 1.1 Hermes Agent の Strata 連携設定（`#68` VERIFIED）
- `C:\Users\downl\.hermes\config.yaml`:
  - `providers.strata` を `Strata Local (Hakua)`（`http://127.0.0.1:47831/v1`, `discover_models: true`, `key_env: HERMES_CUSTOM_STRATA_API_KEY`）へ刷新。
  - `model_catalog.excluded_providers` から `- custom:strata` を削除。
  - 登録済みモデル ID: `local-dcef9656eb2acadbe0c0cd3e` (Inkling-2-Mini), `local-2a5968465373a3ffd8d4f453` (Ternary-Bonsai-2.5-27B), `local-c21bc94c1ffa5cfe8c606a1e` (Offrail-27B-12G)。
- `C:\Users\downl\.hermes\.env`:
  - `HERMES_CUSTOM_STRATA_API_KEY` / `STRATA_API_KEY` を現在の `C:\Users\downl\.strata\data\state.json` へ同期、`STRATA_BASE_URL=http://127.0.0.1:47831/v1` に修正（シークレット非記載）。

### 1.2 Hakua `0.10.1` CUDA エンジン（`strata.exe`）ビルド・アーカイブ・ローカル配置（`#48` -> `#68` VERIFIED PASS）
- ビルド済みバイナリ: `C:\Users\downl\AppData\Local\Temp\Strata-hakua0101-native\strata.exe`（`[96/96]`, MSVC 14.44.35207 + CUDA 13.5, `86-real;120-real;120-virtual`）。
- 配布アーカイブ: `C:\Users\downl\AppData\Local\Strata-Releases\v0.10.1\strata-engine-0.10.1-windows-x86_64-cuda-cuda13.tar.gz`
  - サイズ: `486,355,365` bytes
  - SHA-256: `281abc646f7edd15dce1cf8e545ddda113c3eeb695c70b225ccce494c76a16d7`
- ローカル上書き配置済み: `C:\Users\downl\AppData\Local\Strata\components\engine\0.10.1-windows-x86_64-cuda-cuda13`
  - `package_engine.py --verify`: `ok`（manifest sha256 `b17b513fc2e1115d5d99a48ca96f06e9f744235d3cc2a2a3ce910355a1303ef4`）。
  - 隔離 `PATH=C:\Windows\System32` で `strata.exe --help` に `--loop-adapter`, `--loop-passes`, `--loop-cd-omega` 出力確認済み。

### 1.3 `Offrail-27B-12G.gguf`（`#49` -> `#68` VERIFIED PASS & `#65` `PTQ1_0` 仕様確定）
- 保存先: `H:\Strata\models\sudoingx\Offrail-27B-Uncensored\Offrail-27B-12G.gguf`（`7,012,820,544` bytes = `6.531 GiB`, `GGUF` マジック検証済み）。
- Strata 登録 (`C:\Users\downl\.strata\data\local-models.json`): ID `local-c21bc94c1ffa5cfe8c606a1e` (`Offrail-27B-12G · PTQ1_0`, `qwen35`, 64 trunk + 1 MTP)。
- Q38 互換性調査（`#65`）:
  - ジオメトリ & Hadamard（`prism.hadamard.version=1`, `block_size=1024`, `gdn_v_grouped=true`）は Q38 `is27` と **100% 完全一致**。
  - 唯一の未対応点は `ggml_type == 143`（`PTQ1_0`, `QK=128`, `28 bytes/block`, FP16 スケール `d` は byte offset `26`、`engine/q38/src/tqcodec/src/dialects.cpp` に厳密仕様あり）。

### 1.4 Inkling MoE ストレージ改修（`#50` DONE / Unit 3 `#68` VERIFIED PASS）
- **単位 3**（`app/host/server/native-control.mjs`, `app/host/server/inkling.mjs`, `app/host/tests/helpers/native-fixture.mjs`, `app/host/tests/inkling-scratch-env.test.mjs`）: 独立 `node --test` **2/2 PASS**。
- **単位 1**（`engine/src/inkling2/ink_cold_store.hpp`, `engine/src/inkling2/cuda/ink_hybrid.cuh`, `engine/tests/core/ink_cold_store_integrity_test.cpp`）: MSVC + `FILE_FLAG_NO_BUFFERING` テスト **0 failures**、元プローブで `baseline_ok=1 truncated_payload_accepted=0 missing_payload_zero_filled=0` 確認済み。

### 1.5 Q38 RH 着想進化的最適化コード（ディスク保存済み・不要名称 0 件確認済み）
- 追加: `engine/include/strata/math/q38_rh_opt.hpp`, `engine/tests/q38_rh_cuda_bench.cu`, `tools/evolution/q38_rh_evolve.py`
- 変更（opt-in `STRATA_Q38_RH_OPT=1`、デフォルト経路バイト同一）: `engine/q38/CMakeLists.txt` (`86;120`), `engine/q38/src/ops.cuh`, `ops.cu`, `kv.cu`, `engine.cu` (`prop.major >= 8`, `STRATA_Q38_DEVICE`)。

---

## 2. 進行中タスク（再起動した場合に再開する対象）

1. **`release-docs`**: `H:\Strata\worktrees\hakua-memory-main-release` での SemVer `0.10.1 -> 0.10.2` アップ & 全 README リライト。
2. **`Q38-RH-Opt` ワーカー**:
   - Phase 1: `q38_rh_cuda_bench.cu` + `q38_rh_evolve.py`（RTX 5060 Ti + RTX 3080 両実機）→ `_docs/q38_rh_evolve_receipt.json` 生成 → `schedule_for_sm` 更新 → `strata_q38` コンパイル確認。
   - Phase 2: `#65` の `PTQ1_0` (`type=143`) を `admission.hpp` / `types.hpp` / `types.cpp` / `ops.cu` / `prefill_gemm.cu` へ移植 ＋ 最新 `ggml-cuda` 流 `__dp4a` + `BlockQ8_1` 3 値 GEMV & Stream-K SM Wave 整合を進化的最適化。
3. **`Lord-H4D3ZS/qwen4-neon-abliterated`（`#69`）**: HF リポジトリ確認 → 適合 GGUF ダウンロード・Strata / Hermes 登録。
4. **`v0.10.2` 最終リリース（`/goal` 完了条件）**:
   - `strata.exe` (`0.10.2`, Inkling 単位 1 + Q38 `PTQ1_0`/RH-Opt + `--loop-adapter` 入り) 再ビルド → `strata-engine-0.10.2-windows-x86_64-cuda-cuda13.tar.gz` 検証済みパッケージ化。
   - `app/host` + `app/desktop` (`0.10.2`) ビルド → `%LOCALAPPDATA%\Programs\Strata` & `%LOCALAPPDATA%\Strata\components\engine\0.10.2-windows-x86_64-cuda-cuda13` 上書きインストール（`app-settings.json` / `shell-prefs.json` バイト同一保持）。
   - `verifier` による最終検証（`ink_cold_store_integrity_test.cpp` `/Iengine/include` 付き再検証含む）。
   - `main` へコミット・プッシュ、タグ **`v0.10.2`** 作成・プッシュ、GitHub Release `v0.10.2` 公開。

---

## 3. 再起動後の即時再開チェックポイント（Reboot-Safe Recovery Guide）

PC 再起動後に作業を再開する場合は、以下の順番で確認・続行すれば作業ロス 0 で戻せます：

1. **Git 変更状態確認**:
   ```powershell
   git -C H:\Strata\worktrees\hakua-memory-main-release status -s
   ```
   - すでにディスク上にある変更: `engine/q38/*`, `engine/include/strata/math/q38_rh_opt.hpp`, `engine/tests/q38_rh_cuda_bench.cu`, `tools/evolution/q38_rh_evolve.py`, `engine/src/inkling2/ink_cold_store.hpp`, `engine/src/inkling2/cuda/ink_hybrid.cuh`, `engine/tests/core/ink_cold_store_integrity_test.cpp`, `app/host/server/native-control.mjs`, `app/host/server/inkling.mjs`, `app/host/tests/inkling-scratch-env.test.mjs`, および `release-docs` の `0.10.2` バージョン・README 変更。
2. **注意（Windows CUDA ビルドの知見）**:
   - `vcvars64.bat` は本環境でハングするため、直接 MSVC `14.44.35207` + WinSDK `10.0.26100.0` + CUDA `13.5` の環境変数を設定してビルドする。
   - `nvcc` に `--threads 2` を渡すと Windows CUDA 13.5 でデッドロックするため、単一スレッド `nvcc -ccbin cl.exe` を使用する。
   - ビルド前に `strata-inkling.exe` が 25 GB 以上コミットを保持している場合は一時停止して仮想メモリを空ける。
   - Node 実行時は `$env:NODE_OPTIONS = ''` を指定する。
3. **残タスクの再開順**:
   - ① `Q38-RH-Opt` Phase 1 + Phase 2 (`PTQ1_0` + `__dp4a`/Stream-K) 完了 → `_docs/q38_rh_evolve_receipt.json` 確定
   - ② `Lord-H4D3ZS/qwen4-neon-abliterated` 確認・登録
   - ③ `v0.10.2` 全ビルド・上書きインストール・`verifier` 最終検証・`git commit/push`・`v0.10.2` タグリリース
   - ④ `strata-desktop.exe` を起動して新 `0.10.2` エンジンと登録済みモデル（`Offrail-27B-12G.gguf` 等）を反映
