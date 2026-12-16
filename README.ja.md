# Hakua / Strata 0.12.6

## Windows x64 · 手動インストール専用（未署名）

**Hakua 0.12.7 は未公開です。今はインストールしないでください。** 下の Hakua 導入ガイドは旧版向けです。旧版の配布物、上流 Strata の更新機能、自動更新経路は、この候補版の導入には使いません。

手動配布が始まった場合の手順です。

1. Hakua 0.12.7 の Windows x64 用インストーラーだけを対象にします。PowerShell で `Get-FileHash -Algorithm SHA256 -LiteralPath '.\installer.exe'` のファイル名を実物に置き換えて実行し、SHA-256 の全文を Hakua がそのファイル用に公表した値と照合します。公表値がない場合や一致しない場合は中止してください。
2. ハッシュが一致しても発行元は確認できません。インストーラーには Authenticode 署名がありません。Microsoft Defender SmartScreen が警告したら、警告を回避せず、作業を止めて入手元を確認してください。
3. 処理の完了を待ち、トレイから Strata を終了して同梱サーバーを停止します。設定とチャット履歴をインストール先とは別の場所にバックアップしてから手動で更新します。

![Hakua / Strata v0.12.6 紹介バナー — 猫耳はくあ (Hakua) CUDA 13.5 全エンジン & ハードウェア変換カーネル](docs/assets/strata_hakua_v0_12_6_banner.jpg)

![Hakua / Strata v0.11.21 Qwen4-35B-A3B 2-GPU Pseudo-P2P/SI Benchmark](docs/images/qwen4-v01121-2gpu-benchmark.jpg)

![Hakua / Strata v0.11.22 4本残差ピジン化と3つの発散防止ガード図解](docs/images/qwen4-hc-pidgin-guard.jpg)

> この訳は概要です。変更点の全容は [英語版 README](README.md) を参照してください。

Hakua は Windows 向け [Strata](https://github.com/Niko1221/Strata) フォークです。対応するローカルモデルでチャット、ファイル分析、エージェント作業ができます。デスクトップアプリと Terminal はモデル ライブラリを共有します。

[配布ファイル](https://github.com/zapabob/Strata/releases/tag/v0.12.6) ・ [English](README.md) ・ [简体中文](README.zh-CN.md) ・ [Deutsch](README.de.md) ・ [Français](README.fr.md) ・ [Español](README.es.md) ・ [Português](README.pt-BR.md) ・ [Polski](README.pl.md)

## 0.12.6 の変更点

- **全エンジン CUDA 13.5.37 + C++20 + ポータブル AVX-512 + メモリ安全ハードニング再ビルド (`engine/CMakeLists.txt`, `engine/dsv41/CMakeLists.txt`)**
  - 全 Strata エンジン（`strata.exe`・`strata-dsv41.exe`・`strata-q36.exe`・`strata-q36ref.exe`・`strata-inkling.exe`・`strata-hy4.exe` 等）を **8 アーキテクチャ SASS + PTX (`75-real..120-real;120-virtual`)**、**MSVC バイナリ防御 (`/GS /guard:cf /DYNAMICBASE /HIGHENTROPYVA /NXCOMPAT /GUARD:CF /CETCOMPAT`)**、**機械語最適化 (`--extra-device-vectorization -Xptxas=-O3 /O2 /Ob3 /Oi /Ot /Gw /Gy /OPT:REF /OPT:ICF`)** で一括ビルド。
  - `/arch:AVX512` を専用翻訳単位 (`ds4_gguf_cpu_avx512.cpp`) へ完全分離し、実行時 `CPUID` + `OSXSAVE` + `XCR0` 判定による **AVX-512 ⇔ AVX2 ⇔ Scalar 自動ディスパッチ**を実装（非 AVX-512 環境での `SIGILL` ゼロ）。
  - CUDA 13.5 機能（`cudaMemPool_t`・CC 8.0+ / MIG / MPS 安全な L2 永続キャッシュ・Green Context API 検出・cuBLASLt-MXFP8・Tensor Core 世代自動判別・疑似 PCIe 4.0 ワイヤ圧縮 BF16 2.0× / Q8 3.76×）を全結線。
- **ネイティブ `Q8_0` Engram (`fmt=4`) ＆ 実機 2-GPU `DeepSeek-V4.1-Flash-1214` (332.28 GiB・1M FP4 KV) ベンチマーク (`docs/benchmarks/dsv41_1214_bench_report.json`)**
  - `ds4_engram_io.hpp` / `ds4_kernels.cu` / `ds4_model.cu` にネイティブビット完全一致 `Q8_0` Engram リーダー (`fmt=4`) を実装し、CLI 表記を `strata-dsv41 --pack <model>/hakua-ds4` / `hakua ds4 serve:` へ統一。
  - **RTX 5060 Ti 16GB (`sm_120`) + RTX 3080 10GB (`sm_86`)** 実機（SHA-256 検証済み全 9 ファイル `332.28 GiB`・SATA 上 `194.56 GiB` `Q8_0` Engram・**1M ネイティブ FP4 KV 常駐 `kv_resident=1048576`**）で実測:
    - **ロード時間**: **`169.95 s`**・**NaN ゼロ / OOM ゼロ / 読み込み失敗 0 件**・SATA からの **`Q8_0` Engram 待ちわずか `20.38 ms/tok`**。
    - **SciPy 反復統計検定 (`N=5/5`)**: Decode 平均 **`0.3769 tok/s`**・中央値 **`0.3870 tok/s`**・最高 **`0.443 tok/s`**・95% t-CI **`[0.3130, 0.4409]`**・Shapiro-Wilk **`p = 0.9031`**・CV **`13.67%`**（LFU-LRU 昇温で CPU エキスパート率 `79.2% → 69.1%` へ改善）。
    - **Pagoda コンテキストスケーリング**: `4,583` tok Prefill **`10.31 tok/s`**（CPU 率 `2.6%`, Decode `0.278 tok/s`）→ `18,243` tok Prefill **`15.30 tok/s`**（CPU 率 `0.6%`, Decode **`0.281 tok/s` で劣化ゼロ**）。
- **データセンター〜Vera Rubin (`sm_107`) 向け CUDA 13.5 実行ファブリック (`engine/include/strata/comm/hakua_datacenter_rubin.hpp`)**
  - `engine/dsv41/CMakeLists.txt` へ `103-real`（Blackwell Ultra）および **`107-real;107-virtual`（Vera Rubin `sm_107` SASS+PTX）**を追加。CUDA 13.5 Green Contexts Decode/Prefill SM 分割スケジューラと NVLink 6 / NVLink-C2C 自動ファブリック選択を実装し、実機テスト **`HAKUA_DATACENTER_RUBIN_SM107_TEST: ALL PASS`** を確認。
- **PC 全体ハードウェア変換カーネル SDK ([`zapabob/hakua-hw-bridge`](https://github.com/zapabob/hakua-hw-bridge)) 公開＆同梱**
  - `/W4 /sdl /GS /guard:cf /CETCOMPAT` 警告 0・`std::unique_ptr` リーク 0・敵対的境界テスト全 PASS の `AVX-512 ⇔ AVX2` + `PCIe 3.0 ⇔ 疑似 PCIe 4.0`（実機 BF16 `3.02 GB/s` 1.87× / Q8_0 `5.39 GB/s` 3.34×・2-GPU Ring `err=0.0020 PASS`）カーネルを `engine/include/strata/compat/` へ統合。
- **Qwen4 論文実装・Lean 4.37.0 形式検証（15/15 定理）・1M NIAH / Pagoda / Pelican ベンチマーク一式**
  - `dsv41` ネイティブ mHC 4 ストリームガード＋光円錐 v2.3 (`ds4_hp_lightcone_mhc.cuh`) を維持し、**Lean 4.37.0 全 15 定理 (`sorry` 0, `RC=0`)**＋SciPy 統計検定＋`tools/hakua/hakua_1m_pagoda_bench.py`（1M 藁の中の針・5 段パゴダ・ペリカン自転車 SVG）を同梱。
- **公式準拠オールインワンパッケージ (`Strata-Hakua-AllInOne-v0.12.6-windows-x64-cuda135.zip`) & `RustXNG` (`c5df6e6a6`)**
  - 公式 `Programs\Strata` 構成に準拠したオールインワン ZIP・全エンジン ZIP・`dsv41` 専用 ZIP と `SHA256SUMS` を一括配布。（※ビルド機に `cargo`/`rustc` 未導入のため、`strata-desktop.exe` および `rustxng.exe` は検証済み既存バイナリを同梱し、`zapabob/RustXNG` 最新 `c5df6e6a6` メタデータを収録しています。）

## 0.12.5 の変更点

- **全エンジン同梱リリース（`Strata-All-Engines-v0.12.5-windows-x64-cuda135.zip`）**
  - ゼロ ggml CUDA 13.5 `strata-dsv41.exe`・`strata.exe`（Qwen4 / Q4-Lite）・デンスエンジン（`strata_dense` / `strata-q38.exe`）・`strata-hy4.exe`・`strata-inkling.exe`・`strata-inkling2.exe`・`strata-q36.exe` の全エンジンと Host/UI・SafeConstellations を一括配布。
- **`strata-dsv41.exe` 物理レベル高速化（`27bdea234`）**
  - **L2 永続キャッシュ＋最高優先度ストリーム (`ds4_model.cu`)**: `cudaLimitPersistingL2CacheSize`（RTX 5060 Ti 32 MiB L2 で最大 16 MiB 予約）と `cudaStreamCreateWithPriority` により WDDM 遅延を低減。
  - **Roofline 帯域重み付け 2-GPU 層分割 (`win_pseudo_p2p_si.hpp`, `--p2p-si-info`)**: 実効 VRAM 帯域と L2 容量を自動検出し、高速帯域 GPU へより多くの MoE 層を配分（実機検証：**RTX 5060 Ti 448 GB/s 19層 + RTX 3080 760 GB/s 21層 = 40層**）。
  - **初回読み込み限定ナップサック配置キャッシュ＋Engram Direct I/O (`ds4_main.cpp`)**: 初回起動時に `hakua_knapsack_profile.bin` を自動生成・保存し、2 回目以降は読み取り専用で即時再利用（再計算は `STRATA_KNAPSACK_REFRESH=1`）。併せて `DS4_EG_DIRECT=1`・`DS4_ENGRAM_CACHE_MB=1024`・`DS4_ENGRAM_THREADS=6`・Win32 `ABOVE_NORMAL_PRIORITY_CLASS` を自動適用。
- **隠しローカル Multimodal Camera & Mic ドロワー実装（`371b96a28`, `HakuaAvDrawer.tsx`）**
  - 通常 UI には表示せず **`Ctrl+Shift+M`**（または `?hakua_av=1`）で解放。明示的 Start/Stop・OS 標準許可・`LIVE CAM`/`LIVE MIC` 表示、`Capture -> Chat`（Vision `mmproj` 添付）、リアルタイム音量メーター、`Voice -> Draft`、ローカル録音に対応。
- **検証結果**: 実機 `strata-dsv41.exe --version` / `--p2p-si-info` PASS、`ruff check` PASS、`pnpm run typecheck` エラー 0、`pnpm run build` (608 modules) PASS、`tools/test_hakua_assets.py` 11/11 OK。

## 0.12.4 の変更点

- **ゼロ ggml オリジナルエンジン化＋CUDA 13.5 (`V13.5.37`) `strata-dsv41.exe`（`6692d925c`）**
  - `engine/dsv41/CMakeLists.txt` を新設し、`ggml-base` / `ggml-cpu` 依存を完全撤廃（`Strata: no ggml in this build (own CPU pool)`）。Strata 独自 CPU 量子化層（`strata_quant`）＋独自 AVX2/FMA/F16C 行カーネル（`strata_kernels_cpu`）へ直結。
  - CUDA 13.5 + `sm_86;120a`（RTX 3080 + RTX 5060 Ti Blackwell FP4/FP8 有効）でビルド・配布。
- **Windows Pseudo-P2P / Pseudo-SI (SLI) 2-GPU 統合ファブリック結線（`ds4_main.cpp`）**
  - `win_pseudo_p2p_si.hpp` を直結し、`--gpus` 未指定時に異種 GPU を SLI 統合（実機確認：**RTX 5060 Ti 16GB `sm_120` 24層 + RTX 3080 10GB `sm_86` 16層 = 40層・実効 VRAM 21.29 GiB**、`SingleShotPinned` / `PipelinedHostRing`、`--p2p-si-info` 診断対応）。
- **Hakua 独自実装 & 実機進化的最適化（`ds4_pcie.cuh`, `ds4_main.cpp`）**
  - `sm_86`/`sm_120a` 向け L1 キャッシュ汚染回避 PCIe ストリーミング（`__ldcg` + `__stcs`）＋適応型指数バックオフポーリング（`64ns → 500ns`）。
  - Hakua mHC 4-stream guard（`STRATA_HP_RESIDUAL=1`）＋ Light-Cone v2.3（`STRATA_HP_LIGHTCONE=1`）、WDDM リザーブ `1536 MiB`、Ryzen 5 4500 物理 6 コア最適化、`lfulru` キャッシュ、`--mmap-experts on` を自動適用（`STRATA_HAKUA_EVOLVE=0` で無効化可）。
- **検証結果**: 実機 `strata-dsv41.exe --version` / `--p2p-si-info` PASS、`ruff check` PASS、`pnpm run typecheck` エラー 0、`pnpm run build` PASS、`tools/test_hakua_assets.py` 11/11 OK。

## 0.12.3 の変更点

- **DeepSeek-V4.1-Flash (`dsv41` / GSQ-RCO `IQ2_XXS`) へ Hakua mHC & 光円錐 v2.3 を移植（`b66a8acd1`）**
  - `engine/dsv41/include/strata/dsv41/ds4_hp_lightcone_mhc.cuh` を新設し、`ds4_kernels.cu` の `hc_post_kernel` / `hc_post_inplace_kernel`（4 ストリーム mHC ガード）と `index_score_kernel`（光円錐 v2.3 因果コーン＋2 連続 fail-open 自動リセット）へ結線。
  - 既存 `ds4_iq.cu` のネイティブ GSQ-RCO `kIQ2_XXS` カーネルと併用し、CUDA（`sm_86` + `sm_120a`）で `ds4_hp_lightcone_mhc_test.cu` 実 GPU テスト `ALL PASS` を確認済み。
  - `DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS` の 10 月版 `dsv41` 互換性を実ヘッダ検証し、Engram (n-gram) / MTP ストリーミング分離ツール（`dsv41_split_gguf.py`）を追加。
- **周辺コンポーネント最新化・結線**
  - **Hakua-memory**: `0.4.0 → 0.5.1`（SHA256 検証済み）
  - **speech.cpp**: `0.17.0 → 0.18.1`（動的 ggml バックエンド対応、`app/host/server/speech.mjs` の `SPEECH_SHA256` 更新・実機確認済み）
  - **RustXNG**: `v0.40.1` 実機起動確認済み（`http://127.0.0.1:29483/`）
- **Lean 4.36.0 形式検証（全 15 定理・`sorry` 0）＋ SciPy 統計検証パイプライン**
  - 異種 GPU・非対称 DDR4 チャネル・最小リセット証明書結合の 10 定理（`HeteroRoofline.lean`）および統計境界 5 定理（`StatsBounds.lean`）を Lean 4.36.0 で完全検証。
- **検証結果**: `ruff check` PASS、`tools/test_hakua_assets.py` 11/11 OK、`tsc --noEmit` エラー 0、`vite build` (607 modules) PASS、Playwright E2E (`E2E_PASS`)、実 GPU `ds4_hp_lightcone_mhc_test` `ALL PASS`。

## 0.12.2 の変更点

- **Strata-SafeConstellations を Control / Host API / GUI へ完全結線（`9d5ff8dec`）**
  - Control (`control/tools/safe_constellations/`) へ `strata_sc.py` + `safe_constellations/` を配備し、Host API (`GET /api/native/safe-constellations`, `POST .../run`, `POST .../apply`) を `app/host/server/safe-constellations.mjs` に実装。
  - Models 画面 (`NativeModels.tsx`) に `SafeConstellationsCard.tsx` を追加し、GUI から Dry run・`.gguf` コントロールベクタ生成・Scale 指定での Qwen4 モデル適用 (`--control-vector-scaled <path>:<scale> --cvec-mode add`) および解除を行えるようにしました。
- **上流の上級モード整合 & `dataDir` 参照エラー修正（`9d5ff8dec`, `f664a5018`）**
  - 上流 `load-decision.ts` (`loadsAsIs`) を `NativeModels.tsx` へ取り込みつつ、Hakua 独自機能（`ServedModels`, `SafeConstellationsCard`, `q38-dense`, `Spin8 K8V4`, `qwen4exp_q4_lite`、全 CUDA カーネル・光円錐/HC/GDN/疑似 P2P-SI）を 100% 維持。
  - `/api/native/safe-constellations*` および `/api/native/loop-adapter*` の `ReferenceError: dataDir is not defined` を `store.DATA_DIR` へ修正し、実機 HTTP 200 を確認済み。
- **2-GPU 131K コンテキスト実機計測（RTX 5060 Ti 16GB + RTX 3080 10GB / Qwen4-35B-A3B `Q4_K_M` / `--max-context 131072 --layer-split auto --ple-io direct`）**
  - **Prefill: 約 `3,200 tok/s`** ・ **Decode: 約 `150 tok/s`**（131K コンテキスト設定・Strata Desktop 実機・NaN ゼロ確認済み）。
- **検証結果**: `ruff check` PASS、`tsc --noEmit` エラー 0、`vite build` (607 modules) PASS、Playwright E2E (`E2E_PASS`)、`tools/test_hakua_assets.py` 11/11 OK。

## 0.12.1a の変更点

- **モデルピッカー・カタログのみ公式 `0.2.31` へ限定追従（`942ad06b4`）**
  - `ChatModelPicker.tsx` / `model-picker.ts` / `native-catalog.ts` / `qwen4-sources.json` の 4 ファイルのみ上流 `0.2.31`（SC117 abliterated GSQ-RCO・Unsloth UD-Q4_K_M・ModelScope + Hugging Face ソース）へ整合。
  - CUDA カーネル・光円錐/QSA/HC/GDN ガード・疑似 P2P/SI・`sm_86` 互換層・`Sidebar.tsx`・`store.ts`・`native-control.mjs`・`terminal/serve/server.py` など、その他の Hakua 独自機能は一切変更せず 100% 維持。
- **Huihui Qwen4-35B-A3B Abliterated JP (`UD-IQ4_NL`) + BF16 n-gram (PLE) 2-GPU 実機サーブ検証済み**
  - RTX 5060 Ti 16GB (layers `0–25`) + RTX 3080 10GB (layers `26–39`) にて Dantzig 分数ナップサック層分割（`9,603` エキスパート常駐・94% VRAM）、`160,003,584` 行 BF16 n-gram PLE (`--ple-io direct`)、コンテキスト `131,072`、NaN なしの日本語生成を確認。
- **モデル名と API 名の整合 & VRAM 解放パネル明示（`native-control.mjs`, `ServedModels.tsx`）**
  - ロード時に表示名 (`resolvedLabel`) も API エイリアスとして自動登録し、表示名・スラッグ (`apiModelId`) のどちらでも API 呼び出し可能にすると同時に、RAM/VRAM 解放トグル横に `API: <id>` を明示しました。
- **検証結果**: `ruff check` PASS、`tsc --noEmit` 警告 0、`vite build` (605 modules) PASS、Playwright E2E (`E2E_PASS`)、`verify_hakua_assets.py` PASS、`tools/test_hakua_assets.py` 11/11 PASS。

## 0.12.0 の変更点

- **公式 `Niko1221/Strata` 最新 `0.2.31`（Control `0.1.80`）の全機能・脆弱性/バグ修正を取り込み（Python 決定論的マージ）**
  - Engine / Control パッケージの並列レンジダウンローダ、SC117 abliterated GSQ-RCO / Unsloth UD-Q4_K_M ビルド対応、ModelScope + Hugging Face マルチホスト DL、MTP / 画像予算 / ローカル GGUF 再準備などの公式修正をすべて反映。
- **Hakua 独自機能をすべて維持し公式 API へ追従**
  - Windows ネイティブ C++20/CUDA 13.5 疑似 P2P/SI（2-GPU 267.45 tok/s）、Ampere `sm_86` Blackwell 互換層、HC/光円錐/GDN 3 発散防止ガード、Btw / ServedModels / WebSearch / ImageSelection / RefusalProjection、サーブモデル API 誤ルーティング＆表示名不一致修正（上流 PR [Niko1221/Strata#9765](https://github.com/Niko1221/Strata/pull/9765)）、`0.x` デスクトップシェル互換（`build-identity.ts`）をすべて維持。
- **検証結果**: `ruff check` PASS、`tsc --noEmit` 警告 0、`vite build` PASS、Playwright E2E (`E2E_PASS`)、`verify_hakua_assets.py` PASS、`tools/test_hakua_assets.py` 11/11 PASS。

## 0.11.23 の変更点

- **サーブモデルが API 経由へ誤ルーティングされるバグを修正（`app/host/src/lib/store.ts`, `app/host/server/native-control.mjs`）**
  - ローカルのネイティブサーブモデルが新しく `ready` になった際に、チャットに残っていた古い外部 API 選択（`remoteModel`）を自動でクリアし、未起動ポートへの `502 ECONNREFUSED` 誤送信を防止します。
  - `pollProviders()` が稼働中のネイティブインスタンスと同一ポート/モデル ID のプロバイダを `external: true` として重複登録しないよう修正しました。
- **モデル名とモデル表示の不一致を修正（`app/host/server/native-control.mjs`）**
  - ロード済みインスタンスの `label` 生成で `entry.display_name` を優先し、モデル一覧とチャット画面の表示名を一致させました。
- **Playwright E2E 回帰テスト追加・検証（`app/host/tests/e2e-serve-model-routing.mjs`）**
  - ホスト正常起動・ルート/モデル画面描画・`pageerror=0`・`502`/`ECONNREFUSED`/`probe_transport_failed` ゼロを実ブラウザで検証（`E2E_PASS`）。
  - Qwen4-35B-A3B **BF16 n-gram (PLE)**（40.96 GB, SHA256 一致確認済み）および別リポジトリ化した [win-dual-gpu-orchestrator v0.2.0](https://github.com/zapabob/win-dual-gpu-orchestrator/releases/tag/v0.2.0) との連携を確認済み。

## 0.11.22 の変更点

- **① HC 4 本残差のソフトクランプ＋非有限ガード（`hp_control.hpp`, `kv_stream.cu`, `q4_engine.cu`）**
  - `STRATA_HP_RESIDUAL=1` の 4 レーン二重確率ミキシングを拡張し、通常域（`|x| <= 32768`）は完全ビット同一を保ったまま、FP16 飽和手前（`|x| > 32768`）で C¹ 滑らかソフトクランプ（`< 60000`）・4 レーン L2 ノルム上限・`NaN/±Inf` 即時遮断を適用します。
  - `STRATA_HP_RESIDUAL_MIX_NUM`（1..256、既定 `1`）でレーン間同期の強さを調整でき、4 本残差のドリフトによるピジン化を推論エンジン側で抑止します。
- **② 光円錐 v2.3 の fail-open 連続検知＋自動リセット（`hp_lightcone_qsa_decode_v23.hpp`, `hp_lightcone_bridge.cu`）**
  - `hp23_fp32_ftz_error` の `INFINITY` 振り切れ等による全件 fail-open をデバイス側カウンタ（ゼロ D2H 同期・CUDA Graph 対応）で監視し、非有限クエリ時は即時、2 ステップ連続の全件 fail-open 検知時に `d_has_prev_q` / `d_prev_q` を自動リセットして光円錐をクリーンに再収束させます。
- **③ GDN 再帰状態の厳密 FP32 保持（`fused_gdn.cu`, `q4_gdn.cu`, `q4_batch_bw.cu`）**
  - メインエンジンおよび Q4 エンジン双方の GDN 状態更新で、近似 `__expf` を IEEE 754 厳密 `expf(min(gate, 0))` へ置き換え、非有限ゲート・状態汚染を遮断（`STRATA_GDN_STRICT_FP32=1` 既定 ON）。長文の蓄積誤差を根元から抑えます。
- **検証結果**: `hp_divergence_guard_test.cu`（CPU＋実 GPU）で全項目 `ALL PASS`、`q4_batch_bw.cu` / `q4_gdn.cu` も CUDA 13.5（`sm_86` / `sm_120a`）で警告 0 ビルド確認済み。BF16 n-gram（PLE）および BF16 mmproj にも対応。

## 0.11.21–0.11.21a の変更点（2-GPU 疑似 P2P/SI & sm_86 Blackwell 互換層）

- Windows ネイティブ C++20 疑似 P2P / 疑似 SI（`win_pseudo_p2p_si.hpp`）および Ampere `sm_86` 向け NVFP4/Blackwell 互換層（`sm86_blackwell_compat.hpp`）を搭載。
- RTX 5060 Ti 16GB (`sm_120`) + RTX 3080 10GB (`sm_86`) による `--layer-split auto` + `--ple-io direct`（`STRATA_PHOTON_KV=1`, `STRATA_HP_LIGHTCONE=1`）実測（64/64 exact IDs 完全一致）：
  - `dual_layer_base`: **133.44 tok/s**（13.42×）
  - `dual_layer_suffix`: **267.45 tok/s**（26.91×）
  - `dual_layer_dflash2`: **167.06 tok/s**（16.81×）
  - `dual_layer_mtp`: **148.42 tok/s**（14.93×）

## 0.11.14–0.11.19 の履歴

**エンジンに light-cone の bias[b] 整合を搭載**。light-cone の exact 選択が dense
`qsa_index_kernel` と同一の式 (`sum_h ReLU(dot_h) + bias[b]`) でブロックを評価するように
なり、bias で dense top-K に入るブロックが light-cone に剪定されないことを単体検証で
保証しました。デバイス状態は WeightTable の QSA index bias を借用し (null 可)、
L1 クラスタごとの `max_bias[c]` を metadata 構築時に計算。seed の検証/ブロック
スコア、L1 中心推定、exact pass を biased スケールに統一し、空間ボール境界は
tau 比較前に max_bias[c] を折り込みます。現行モデルは indexer bias テンソルを
持たないため serving は null を渡し、wired 挙動は不変です。

**単体確認**。qsa_parity の新セクション: 合成 bias +500 を「クラスタのドット
スコアがほぼゼロで seed から遠いブロック」に配置 — 整合後 light-cone は
biased dense top-K をゼロ偽陰性でカバーし、bias 持ちブロックは剪定を生き残り
(513/2,048 kept)、null-bias 経路は no-op。全体 0 failures。

**新鮮 prefill の深度ラダー (1M まで)**。モデル: **Qwen4-35B-A3B-Uncensored-v2-AD
Q4_K_M** (trunk40 split + PLE ~20.5B、2 GPU レイヤー分割、`--prefill auto` =
32,768 トークン チャンク)。同一機での実測:

| 深度 | 実入力トークン | prefill wall | prefill tok/s | decode tok/s |
|---|---|---|---|---|
| 131K | 123,954 | 45.3-60.4 s | 2,053-2,844 | 86-104 (drafting) |
| 262K | 256,962 | 262.4 s | 979.1 | (短答実行) |
| 524K | 514,208 | 358.2 s | 1,435.6 | (短答実行) |
| 1M | 1,007,475 | 918.5 s | 1,096.8 | (短答実行) |

decode 列は 131K で実測した draft 支援生成レート (複数回で 86-104 tok/s)。
深い行の回答は単一短文字列のため decode レートは比較不能 — その旨を明記。

**サーブ コンテキスト依存 (第 2 ラダー、1M コンテキスト サーブ 1 台)**。
同一の `--context 1048576` サーブで全 4 深度、各 1 回の新鮮 prefill、
decode は厳密なキャッシュ済み prefix 法、PPL プロキシは serve 自身の
トークン logprobs から:

| 深度 | prompt tokens | prefill tok/s | decode tok/s | PPL プロキシ |
|---|---|---|---|---|
| 125K | 125,436 | 869.9 (コールド) / ~1,324 (ウォーム) | 10.9 | 1.290 |
| 262K | 256,962 | 1,352.0 | 11.5 | 1.233 |
| 524K | 514,208 | 1,287.1 | 9.2 | 1.325 |
| 1M | 1,007,475 | 1,091.6 | 20.4 | 1.234 |

prefill 速度は深度だけでなく**サーブのコンテキスト設定に依存**する: 同一
~125K プロンプトが 128K コンテキスト サーブでは 2,738-2,844 tok/s、1M サーブ
では 869.9 (コールド) / ~1,324 (ウォーム)。256K サーブで見えた 262K の dip
(979.1) は 1M サーブで再現せず (1,352.0)。1M 点は 1M サーブ間で 0.4% で再現
(1,091.6 vs 1,096.8)。ラダー比較は同一サーブ構成内でのみ有効。

厳密 decode 法: 220 語 essay の wall から max_tokens=1 のキャッシュ読み戻し
wall を差し引く (トークン数は serve の usage)。ストリーム チャンク計時は
クライアント バッファリングがチャンクを融合するため棄却 (クロス チェック
3/4 が負値)。数値は RAM 天井 (利用可能 1.1-3.0 GiB、conversation cache 無効)
の 1M サーブ レジーム。PPL プロキシ (貪欲継続の logprobs、96 トークン) は
深度不変の 1.23-1.32 — 深度による品質ドリフトは測定されず。prompt NLL は
エンジン拡張が必要なため未測定。

**リリース ビルドでの品質ベンチ (α=0)**。~125K トークンの植え直し針は
5/5 hit、multihop 合計 (4,711 + 8,292 = 13,003) は完全一致。ペリカン自転車
は 5 点形式を満たし、パゴダは 6 セクション構造を満たしたが語数宣言は不成立
(宣言 104 vs 実際 129 — モデルのカウント限界として記録)。生成 logprobs は
`logprobs: true` 要求で返却される。

曲線は非単調 (262K の dip) で 264K 以降は ~1,000-1,400 tok/s のプラトー。
記録数の回答は全深度で正確。**1M が本機の実用上限** (int8 KV ~11.7 GiB + モデル
11.5 GB + アリーナ 19.0 GB で 48 GB がほぼ満杯)。

**27 フェーズのプロファイルが真のボトルネックを特定**。124K prefill
(GPU timeline 94,708 ms) の内訳: PLE 行読み 56,070 ms (**59.2%**)、コピー待ち
15,080 ms (**15.9%**)、MoE gemm gate/up 8,359 ms (8.8%)、QSA インデクサ
**39 ms (0.04%)**。PLE の direct 読みは 5-7 MB/s のランダム 4 KiB 読み —
機構はエンジン自身の警告が明示しています。

**I/O モードとパイプラインの A/B: 既定が最速**。`--ple-io mmap` は 2,053 tok/s
(26% 遅い — 文書の 40-100× は本機ストレージで非再現)、`--prefill-pipe 1` は
1,940 tok/s (1.4× 遅い)、`--ple-io ram` は 3 回の起動失敗。**direct モードを維持**。

**prefix 再利用が実測のレバー**。同一プロンプトの反復は 0.3-0.5 秒
(123,950 トークン再利用 — **89-100×**)、`strata_prefix` pin で質問 2 以降は
再利用 (**34×**)。ゲート: conversation cache は空き RAM がフロアを下回ると
自己無効化 (`conversation cache off: not enough free RAM` をログで確認) —
長文脈運用ではフロア以上の空き RAM が必要です。

**gr_mix の発散防止は既に搭載済み**。ハイパー接続混合は
`sum_c xn·sigmoid(g) / 4` — 要素ごとの重み和が ≤ 1 で、l-infinity で非拡大。
二重確率行列の発散防止設計ノートはこの検証結果で修正されました
(学習済み混合行列が追加するのは情報フロー改善であって発散防止ではない)。

**mHC 縮小混合 (opt-in、既定は変更なし)**。`STRATA_HC_SHRINK` はゲート混合を
無重加权平均へブレンドします (s' = (1-α)s + αm) — 要素ごとの合計重み和は全 α
で ≤ 1 を維持し、非拡大性を厳密に保存。α=0 はバイト同一。**配線ミスにより当初の
ブレンドは `STRATA_GR_UNFUSED=1` A/B アームにのみ存在し、最初の 3 変数実測は
α=0 の 3 反復となったため撤回**。ブレンドは生産パスの fused カーネル (`gr_upmix`)
に実装済み (gr_parity 0 failures)。修正版ビルドでの真のペア A/B (同一 200 問
GSM8K / 240 問 MMLU): GSM8K 96.5% → 99.0% (α=0.25) / 98.0% (α=0.5) — baseline の
損失 0、McNemar p=0.0625/0.25 (非有意、片側非負)。**MMLU 51.25% → 47.92% /
47.08% — 有意な低下 (McNemar p=0.0386/0.0063)**。隠れ状態コサイン (生産パス、
各 α で 10,034,480 トークン): α=0 で厳密 1.0 (セルフテスト)、0.25 で 0.9818、
0.5 で 0.9556。**α=0 を推奨既定のまま** — 縮小混合は opt-in で、MMLU トレード
オフは実測記録済み。隠れ状態コサイン デバッグ (`STRATA_HC_COS_DEBUG=1`) が
呼び出しごとに元混合 vs 縮小混合のコサインを記録。

**PhotonMHC 形式検証の Windows 再現**。バンドルと同一コミットの Lean 4.36.0 で
元ファイルを再コンパイル (exit 0、出力ゼロ) し、公理監査も再現
(112 定理: 106 が標準公理のみ、6 が公理ゼロ、unexpected なし、sorry なし)。

`releaseQualified` は false のまま、Windows Authenticode 署名もなし — 本フォークの
全リリースと同じ誠実な土壌です。

---

## 0.11.13 の変更点

**bias[b] 整合 (BIAS_ALIGNMENT_NEXT.md) を実装**。light-cone v2.3 の選択が dense
`qsa_index_kernel` と同一の式 `sum_h ReLU(dot_h) + bias[b]` でブロックを評価するように
なり、bias で dense top-K に入るブロックが light-cone に剪定されなくなりません。
デバイス状態は WeightTable の QSA index bias を借用し (null 可)、metadata 構築時に
L1 クラスタごとの `max_bias[c]` を計算して所有します。seed の検証/ブロック スコア、
L1 中心推定、exact pass はすべて biased スケールに統一し、空間ボール境界は tau 比較の
前に max_bias[c] を折り込むため、発行される境界 (と次ステップの Tier 0/1 prev_ub) は
一貫して biased になります。Lean-v30 の健全性構造は不変 (境界はメンバ最大 bias だけ
増え、比較される exact スコアは dense と同じ bias[b] を持つ)。現行モデルは indexer
bias テンソルを持たないため layer.cpp は null を渡し、wired サービングの挙動は
バイト単位で従来どおりです。

**単体確認**。qsa_parity に新セクション: クラスタのドット スコアがほぼゼロで seed から
遠いブロックに合成 bias +500 を配置 — 整合後の light-cone は biased dense top-K を
ゼロ偽陰性でカバーし、bias 持ちブロックは剪定を生き残り (513/2048 kept — 剪定自体は
機能し続ける)、null-bias 経路は従来どおりの no-op。`qsa_parity` 全体は 0 failures。

**wired リビルドとコンポーネント導入**。エンジンを wired ビルド ツリー
(sm_86 + sm_120a, Ninja, Release) で再ビルドし、コンポーネントの
`strata.exe`/`strata-q4-lite.exe` に上書き導入。manifest を更新せずに差し替えた際は、
バリデータがハッシュ不一致を検出してエンジン再ダウンロードを試み、起動が拒否される
という教訓を記録 — 以後はビルドとともに manifest の `bytes`/`sha256` を更新。修正後は
両 GPU がモデルを搭載 (GPU 0: 15.2/16.3 GB、GPU 1: 8.5/10.2 GB)。

**非ゼロ回答条件での RULER 形式ペア評価**。最初のペア実行の 0/15 は二重の原因 —
thinking テンプレートが完了予算を食って回答が空、さらに針の質問にそもそも haystack が
含まれていなかった。両方修正: 全リクエストが
`chat_template_kwargs: {"enable_thinking": false}` を持ち (serve が jinja コンテキストへ
渡す唯一の経路)、針の質問は haystack を運び、haystack 末端は `strata_prefix` で pin
して質問 2 以降は再利用 (1 文書多質問の文書化されたサービング パターン、両側同一条件)。
bias 整合済みビルドで実測 (RTX 5060 Ti + RTX 3080 layer split、~122K haystack、
片側 3 ラウンド):

- **針の検索は両側 15/15** — 実回答での測定 (36 リクエスト中 0 空) でゲート起因の
  検索差はなし。
- **multihop レイテンシ: OFF 3.58 秒 → ON 2.90 秒、t = 5.48、p = 0.032、dz = 3.16、
  95% CI [0.15, 1.21]** — n = 3 で完了した唯一のタスク別検定で、ゲート側が有利。
- 全タスクの平均短縮が正方向。プール針 (OFF 6.69 秒 → ON 5.54 秒、p = 0.194) は
  初回ラウンドの冷えた prefill の分散 (sd 7.33 秒) に薄められ、pin 再利用の読みは
  0.7-1.2 秒に着地。
- multihop の重量和は 320 トークンの回答窓に両側とも届かず — モデル レベルの挙動で
  ゲート効果ではない。


**Pagoda Bench とペリカン自転車**。公開 Pagoda Bench プロンプト (digest が記録値と一致)
を本フォークの serve で生成: prompt 1,651 トークン、completion 10,404 トークンを 168.3 秒、
finish 理由は stop、candidate パーサーが strict-fenced の完全 HTML 文書として受理
(29,354 バイト)。ペリカン自転車プロンプトは 36.65 秒で解析可能な SVG を返しました
(3,114 トークン、全チェック合格)。両アーティファクトは測定記録とともに保存。

`releaseQualified` は false のまま、Windows Authenticode 署名もなし — 本フォークの
全リリースと同じ誠実な土台です。

---

## 0.11.12 の変更点

**保存済みベンチマーク測定がデスクトップ アプリの一次機能に**。host が結果レジストリを配信し
(`/api/benchmarks`、1 ファイル取得、2 ファイル間の対応のある統計)、新しい Benchmarks
スクリーン (サイドバーの gauge アイコン) が測定一覧・対応のある統計 (対応のある t 検定、
Cohen's dz、95% CI)・ラウンド行を表示し、表示中のデータを JSON/CSV でエクスポートします。
測定ファイルはモデル フォルダの `bench-results` ディレクトリ (`STRATA_BENCH_DIR` で上書き)。
統計はプロセス内計算 (小 n の t 表、外部プロセスなし)。

**host のセキュリティ ヘッダ強化**。トークンを載せるページを `x-frame-options: DENY`、
CSP `frame-ancestors 'none'; object-src 'none'; base-uri 'none'`、`nosniff`、
`referrer-policy: no-referrer`、`cross-origin-opener-policy: same-origin` で配信
(シェルはトップレベル ナビゲーションのため frame なしで破綻しない)。no-dist
フォールバック ページにも同一セット、静的アセットに nosniff、/v1 preflight に
`access-control-max-age`。CORS 分離自体 (他オリジンに答えるのは /v1 のみ) は既存どおり。
ガード テストは HTTP レベルの強化ヘッダ テストを追加し **6/6 合格**。

**RULER 形式対応評価の数値が着地** (PR #8925、査読指摘後にコメントを修正済み)。
~122K トークンの同一 haystack、OFF × 3 vs ON × 3、OFF − ON の対応のある t 検定。
針プール: OFF 4.25 秒 → ON 2.15 秒、短縮 2.10 秒、t = 3.10、**p = 0.0078**、dz = 0.80、
95% CI [0.65, 3.55] — プール平均でおよそ **1.98 倍**。タスク別は n = 3 で検出力不足
(CI はすべて 0 を跨ぐ。完了した検定はプールのみ)。検索はこのプロンプト形式のフロアに
両側到達 (0/15 vs 0/15) — ゲート効果なし。非ゼロ正答の出る kvrot 形式 (単独 5/5、
41.8 tok/s) のペア再計測を次イテレーションで実施、ランナーと統計スクリプトは準備済み。
非決定性の記録どおり、同一 OFF 構成の 2 連行で 2/6 が pairwise に不一致 (4/6 一致)、
3 連行全体では同一の 3/6 プロンプトが不一致 — 合格基準はレイテンシ・検索・クラッシュなし
であってバイト同一性ではない。

**CLI の light-cone フラグを実機検証**。`strata launch --hp-lightcone on|off|auto` は
設定に着地し、ランナーが起動設定の env ブロックへ `STRATA_HP_LIGHTCONE=1/0` を注入
(auto は変数なしで環境変数に乗る従来どおり) — 実パーサから書き込み済み設定まで確認。
以前の「env が null のまま」はフラグなし auto 経路の設計どおりの挙動でバグではなかった。

**インストール済みアプリへ導入済み**。実機インストールにターゲット オーバーライド
(server 3 本 + フレッシュ dist) を適用し、分離プロファイルで検証 (レジストリ 200、
強化ヘッダ確認)。下記のインストーラー資産は 0.11.11 のまま — 本リリースはソースと
タグであり、次回のインストーラー ビルドで新 host を取り込みます。

`releaseQualified` は false のまま、Windows Authenticode 署名もなし — 本フォークの
全リリースと同じ誠実な土台です。

---

## 0.11.11 の変更点

**light-cone v2.3 の厳密スパース選択を QSA サービング経路に配線**しました。選択点 (qsa_index_step + 	opk_512_step) に第 3 分岐を置き、KV 収集以降は無変更。ゲート STRATA_HP_LIGHTCONE=1 はプロセス単位で既定 OFF — ゲート無しのサービング経路はリリースとバイト同一です。ブリッジはエンジンの pooled キーを変換なしで通し (fp32 [n_bid, 128] は light-cone とレイアウト完全一致)、step ベクトルをデバイス上で変換 (ブロック幅 = ceil(トークン幅 / 4)、D2H 同期ゼロ)、選択ブロック ID を v2.3 カーネル同梱の展開アダプタで topk_512 のトークン ID 契約へ展開します。L1 クラスタ メタデータはブロック プールの成長時に構築し、ステップ毎には再計算しません。

**HyperPhotonTheory v31 形式証明を同梱** (	ests/hyper_photon/lean/HyperPhotonTheory_v31.lean、4,043 行、Pure Lean 4 Core、Lean 4.36.0 で 11.8 秒・exit 0 検証済み)。Layer 1-9 契約マトリクスと Phase 1-5 ロードマップは 	ests/hyper_photon/IMPLEMENTATION_PLAN_v31.md。

**サービング ローダーの寛容性を復元**しました。0.2.29 intake が致命的にした 2 条件 — trunk40 native GGUF とフル PLE の両方がエクスポートするテンソル (lk.*.ffn_down_shexp.weight)、および正準表にない GGUF テンソル (40 ブロック モデルでの lk.40.attn_k.weight) — は正規 v2-AD 構成が合法的に通る条件です。0.11.10 component は両方を警告して継続し、朝のサービング (針検索完全一致) がその健全性を記録しています。ローダーは最初の 1 つを採用し、未知テンソルを警告付きでスキップします。

**正直な限界**: ids 同等性 A/B と KV_ROT needle 実測は執筆時点で実行中です。数値は PR #8925 に追記され、逸脱があれば本セクションの主張を修正または撤回します。

---

上流 0.2.29 をフォーク独自の片方向マージドライバーで取り込みました（10,132 ファイル書き込み、バイナリ競合 3 件はフォーク側を保持）。エンジン ソースは 0.1.77 です。取り込みで欠落したフォーク機能（`check_qwen4` の起動フィールド、Loop 制御、`qwen4_family` エンジン ゲート、startGuard、provider metrics、ストリーミング分割器、q38/ergo サブディレクトリの CMake ブロック）は、マージ後に生存確認の上で復元しました。ドラフターの `df2_gemm` はフォークの TC ゲート内で上流の prefer_tc 契約に追従しています。

全エンジンに v10.1 zero-CE カーネル セットと hyper-photon sidecar v5.4 を同梱しました（QSA select 進化版、q4lite カーネル族、Higham FP32 FWHT 前進誤差証明書付きの厳密双基底上界、HP5-CE-4 カウンター例ガード）。**接線状態の正直な記録**: sidecar の検索スタック（双基底上界、FWHT 証明書、128 次元 in-register FWHT カーネル）はスタンドアロン harness でのみ検証されており、サービング経路には未接線です（photon ヘッダー 5 種のいずれも engine ソースから include されていません）。1M-token temporal ベンチをリリース機（RTX 5060 Ti、intake 統合ツリー）で再実行した結果、**全ステップで Exact=OK を再確認**した一方、r2v5 apply ログ記録のドラフト段階高速化値（K=64 で 1.63x、K=512 で 1.34x）は**非再現**（修正済み zero-CE 経路は brute 比較の 0.11-0.12x、temporal 剪定と L0 圧縮は不作動）でした。sidecar は研究コンポーネントであり、双基底の利点が発現する int8 量子化回転キーのサービング統合は今後の作業です。一方、**健全性は機械検証済み**です: top-K 剪定の偽陰性ゼロ保証は Lean 4 で形式証明されており（[`tests/hyper_photon/lean/HyperPhotonTheory.lean`](tests/hyper_photon/lean/HyperPhotonTheory.lean)、v16・2,564 行・純粋 Lean 4 `Init` のみ・Mathlib/sorry/公理ゼロ）、本機の Lean 4.36.0 で 15.3 秒・exit 0・出力ゼロを確認しました。master 定理は FP32 ULP グリッド丸め則、厳密 top-K 健全性、FTZ/非正規化数フロア η と具体的な非空虚性証人、そして端末の `temporal_cache_pruning_sound` を網羅します。さらに**リニア + スパース + 光円錐を統合した light-cone QSA decode**（`tests/hyper_photon/lightcone/`、CUDA-Graph 対応の L2 光円錐 + 厳密 sparse top-K エンジン）を研究スタックに追加し、その拡張理論 [`HyperPhotonTheory_v26.lean`](tests/hyper_photon/lean/HyperPhotonTheory_v26.lean)（3,410 行・19.2 秒で検証合格）が L2 光円錐多頭剪定、isotropic capsule プリフィルター、tropical ReLU 符号付き残差、厳密 top-K 不変性、GDN 75% + QSA 25% ハイブリッド層厳密性を証明しています。131K ベンチは v1 の実装バグ 3 点（緩すぎる L2 下界由来の閾値で剪定不発 / dense 側の top-K が計測外 CPU だった不公平比較 / PTX JIT 起動失敗の黙認）を v2 で修正 — 上位 16 L1 グループ（131K の 0.78%）の厳密 FP32 評価による Cauchy 緩みゼロの種閾値、warp-shuffle binary-lifting top-K、両側同一 GPU top-K の CUDA Graph 計測、両カード ネイティブ fatbin + デバイス CLI。v2.1 の apples-to-apples 実測（末尾 7 キー FLT_MAX オーバーフローの Inf 根本原因を修正: FP32 の 1/cnt 丸め → FP64 除算 + クランプ + 非有限 fail-open ガード + クエリ ノルムの __double2float_ru 化）— **形式保証の点と経験的点を明示分離**: **alpha = 1.0（Lean v26 形式証明済みの厳密設定）では Recall@64 = 100.00%・Exact = 16/16・L0 = 43.3%、実測倍率は RTX 3080 で 1.53x（1.875 vs 2.878 ms/step）、RTX 5060 Ti で 1.46x（0.933 vs 1.362 ms/step）**。**alpha = 0.3（本ワークロードで Exact = 16/16 を実測した経験的 Pareto 点、形式保証はこの点にまでは及ばない）では RTX 3080 で 2.62x（1.097 vs 2.878 ms/step）、RTX 5060 Ti で 2.10x（0.649 vs 1.362 ms/step）**。光円錐剪定は設計どおり作動（L0 保持は alpha 低下とともに 43.3% → 3.4% へ — L2 キャッシュ 5 MB の 3080 は L0 ゼロリード剪定の恩恵が大きく、32 MB の 5060 Ti より伸びる）。
**v2.2 の強い Dense 基準線による検証で速度の主張は覆りました**: 同一マルチブロック 2 段階 top-K を持つ warp-coalesced float4 Dense（公正な基準線）に対し、5 回 A/B/A+B テストで A（強い Dense）は RTX 3080 で 0.139 ± 0.005 ms/step、RTX 5060 Ti で 0.097 ± 0.012、B（light-cone の最良 alpha=0.3）は 0.223 ± 0.002 と 0.145 ± 0.014 — **両カード全 alpha で強い Dense が有意に高速**（対応あり t: すべて p < 0.001、n=5 の Wilcoxon 両側最小値は 0.0625）。正確性の証拠（全 alpha で Recall@64 = 100.00%、Exact = 16/16）は維持されており、light-cone の速度上の根拠は実 131K+ サービングの DRAM/NVMe ゼロリード領域にあり、この L2 常駐マイクロ ベンチはその領域を測定していません。
**v2.3 のオフロード領域で light-cone の速度上の根拠が実証されました**（2026-12-09、
両カード、全条件で Exact = 16/16）：同一の強い Dense に対し、キーが PCIe 経由で
ストリーミングされる場合（pcie=1、実 131K+ サービングの DRAM/NVMe ゼロリード領域）は
強い Dense が ~6.0 ms/step に崩壊する一方、light-cone は 0.53-0.87 ms を維持 —
**alpha = 1.0 で RTX 3080 の 10.35 倍・RTX 5060 Ti の 11.35 倍、alpha = 0.3 の
Pareto 点でも 6.92 倍 / 7.03 倍**。VRAM 常駐領域（pcie=0）では強い Dense が優位
（0.28-0.41 倍）— 2 つの領域の境界を実測で確定しました。SAW INT4 K/V 回転バリアントと
1M コンテキスト変換アーキテクチャも同梱。`HyperPhotonTheory_v30.lean`（3,684 行）が
形式証明を拡張（Lean 4.36.0 で 11.5 秒・exit 0 を検証）。

実測値について: 以下の性能数値はすべて intake マージ前のツリー（engine 0.1.75.0、Q4_K_M モデル）での実測です。クリーン状態の prefill 1,003.9 tok/s、decode 117.21 / 57.04 tok/s、エキスパート常駐 98.4% は単発リクエストの直接計測で、標準スイートではありません。ツリーにコミットされた標準スイートの実行はモック エンジン相手のため、その TTFT 数値はハーネス レイテンシのみを表します。パゴダの inkling エンジン試行は 4 回とも init 失敗（出力 0）、ペリカンの正式ベンチはコードベースに存在しません。

## 実測サービング（2026-12-09、エンジン 0.1.77、q4_lite 形状コンポーネント、
層分割 K=18、KV q4_0 ストリーミング + 32,768 セル常駐、n-gram PLE シャード）

v2-AD Q4_K_M trunk40 モデルを 131,072 トークンと 262,144 トークンの両方でサービングしました
（262K はこのハードで初、mixed-arch 25.9 GiB VRAM 内）：

- **131,072 トークン**: decode 70.7-75.1 tok/s（5 ラウンド、暖機後）、最初のトークン 59 ms。
  22 サンプルの標準スイートが完走（4K プロンプト prefill 997.5 tok/s、16K プロンプト
  **1,933.6 tok/s** — 旧 0.1.75.0 エンジンのクリーン状態記録 1,003.9 を上回る、
  decode 61.6-78.4 tok/s）。status は nonconforming — 理由 2 点（プロンプト キャッシュの
  再利用、思考モデルの JSON 形式不一致、sanity 7/12）を正直に明記。
- **262,144 トークン**: decode 16.8-31.9 tok/s（5 ラウンド、暖機後）— **2.8 倍減速**、
  ストリーミング KV 容量 2 倍の物理的代償（対応あり t: 平均差 +46.6 tok/s、
  95% CI [38.7, 54.5]、p = 8.3 × 10⁻⁵、Cohen's d_z = 7.3）。プロンプト スループットは維持：
  新鮮な ~240K トークン プロンプトで 2,678-2,739 tok/s（差 -30.3 tok/s、CI [-451, 391] — 有意差なし）。
  262K の標準スイートは **complete (適合)**：4K 846.5 tok/s / 48.9 decode、
  16K 1,509.7 tok/s / 16.3 decode、最深部 prefill 1,870.4 tok/s。
- **藁の中の針**: 131K・262K とも **5/5 検索成功**（5 種コード × 5 位置回転、
  25/40/50/60/75%）。262K の prefill は 2,678-2,739 tok/s を維持。
- **STRATA_KV_ROT=1**（FWHT256 K/V 回転、INT8 KV）を 5 ラウンドで実測：2 層構造 —
  冷間過渡期（decode 2.5 → 5.1 tok/s、適応キャッシュが回転 K/V を再学習）と
  定常 ~30% オーバーヘッド（4-5 ラウンド目 48.3/52.3 tok/s、ベースライン 73.4 対比）。
  5 ラウンド平均 22.7 tok/s と定常値の両方を報告（最初の 3 ラウンドは非定常で分散が大）。
  回転下の 131K 針ランは未完（回転 prefill ~70 tok/s で新鮮プロンプト 1 本 29 分）。
  針 1 ラウンドは機器不安定前に観測：回転 KV は針を正確に回収（25% 位置のコード
  XK-4291-Q、暖機キャッシュで prefill 210.7 tok/s）— ラウンドは再起動で失われ、
  完了ラウンドではなく観測として報告。

**Windows のコミット制限は長コンテキスト配備の実務上の落とし穴です。** 最初の 5 回の 131K 起動は、
モデル + prefill リングで RAM + ページファイル（設定 71.9 GiB）が枯渇して死亡しました
（エンジンは「2.0 GiB のヘッドルームを計画中に 0.6 GiB 残り」と報告）。ページファイルを ~56 GB に
拡張（コミット上限 ~104 GiB）したところ、すべての起動が一発で通るようになりました。
VRAM 計算の前にコミット ヘッドルームを確認してください。

## 0.11.2 の変更点

公式 Strata 0.2.25 に追従し、Ling-3.2-Air のモデル選択とサービング API を取り込みました。画像入力、思考のオン・オフ、任意の MTP ドラフトを選べます。Ling には専用エンジンとモデルが必要で、画像入力には対応するビジョンファイルも必要です。GUI には稼働中のエンジンが報告する実効コンテキスト上限が表示されます。

Hakua では、対応するローカル GGUF の直接読み込み、チャット単位のモデル選択、GPU の役割指定、ターンごとの Agent メモリ参照許可を引き続き使えます。Qwen3.6 の層別メタデータを含む GGUF の読み込みに対応し、Inkling では適応配置と SSD 上のエキスパート保存を維持しています。[Ergo](docs/ERGO_12GB_VRAM.md) は明示的に有効化するソースビルドです。

デスクトップと Terminal に Hakua Memory 0.4.0 を同梱しました。既存のプロファイルは同じメモリストアを使います。対応バックエンドでノートを参照するか、生成した要約を保存するかは、ターンごとに個別に選べます。

BasinKV を Windows CUDA SM120a 向けの実験機能として選べます。対象は対応する Qwen3.6 系のローカル GGUF です。全注意層の KV キャッシュの一部を GPU に置き、長い履歴はシステム RAM に保存します。[BasinKV の導入方法](docs/BASINKV.md)

## Windows での導入・上書き更新

1. 実行中のリクエストが終わったら、タスクトレイから Strata を終了します。
2. x64 インストーラーをダウンロードし、配布ページの `SHA256SUMS.txt` と照合します。
3. 普段の Windows アカウントでセットアップを実行します。既存のユーザー単位のアプリが更新され、同じプロファイルとモデルの保存先を使います。再起動後は「設定」→「このアプリについて」でバージョンを確認できます。
4. 必要に応じて、モデルと GPU に合うエンジンコンポーネントを追加します。[導入ガイド](docs/HAKUA_INSTALL.md) にオフライン導入とエンジンの選び方があります。モデルの重みは各配布元から取得してください。

アプリと Terminal 0.11.10 · Control 0.8.0 · CUDA エンジン 0.1.77。配布内容と検証範囲は [リリース記録](docs/HAKUA_RELEASE.md)、コマンド操作は [Terminal ガイド](docs/TERMINAL.md) をご覧ください。

Strata、DeepSeek Harness、[RustXNG](https://github.com/RustXNG/RustXNG) の開発者に感謝します。ソースは [MIT ライセンス](LICENSE) です。各モデルと付属コンポーネントにはそれぞれの条件が適用されます。
