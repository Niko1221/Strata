# 2026-12-06 Qwen4-35B-A3B 進化的最適化高速化・エンジンレベル言語制御・GUI統合 実装ログ

- 作成日: 2026-12-06
- 実装AI: Antigravity (Gemini 4 Neon)
- 対象マシン: Windows 11, 6C/12T CPU (AVX2/AVX-VNNI), 48 GiB RAM, GPU 0: NVIDIA GeForce RTX 5060 Ti 16 GB (`sm_120`), GPU 1: NVIDIA GeForce RTX 3080 10 GB (`sm_86`)
- ツールチェーン: CUDA 13.5 (`V13.5.37`), MSVC 19.44, Ninja, CMake 4.4

## 1. 概要 (Overview)

以下の 2 つの Qwen4-35B-A3B 融合テンソル版 GGUF モデルを Strata `q4_lite` エンジン上で動作させ、CUDA 13.5 (`sm_86-real;120-real`) ビルド＆上書きインストール、2GPU 全 VRAM 常駐＋進化的最適化による高速化、エンジンレベル（GPU サンプリングカーネル内）の繁体字・簡体字・英語混入制御、および Strata GUI 統合を完了しました。

1. `H:\Strata\models\models\qwen4-35b-Q4_K_M\Qwen4-35B-A3B-Uncensored-Q4_K_M.gguf` (36.08 GB)
2. `H:\Strata\models\Qwen4-35B-A3B-Uncensored-v2-AD-Q4_K_M.gguf` (35.93 GB)

## 2. 背景・要件 (Background / Requirements)

- 両 GGUF は `general.architecture = "qwen4exp"`、`block_count = 41` (`40 trunk + 1 MTP`)、`q4_lite` ジオメトリ一致だが、llama.cpp / Lamplight 形式の融合テンソル（`attn_qkv_gate`, `ssm_beta_alpha`, `hc_*_down_inject`）を含むため、そのままでは Strata `q4_lite` でロードできなかった。
- 目標性能: プリフィル `700 tok/s`・デコード `100 tok/s` を目指した数理科学的・進化的最適化高速化。
- 言語制御要件: 繁体字・簡体字・英語の意図しない混入をエンジンレベルで制御。
- 配備要件: CUDA 13.5 ビルドの上書きインストールおよび GUI からの両モデル起動対応。

## 3. 設計判断・数理最適化方針 (Assumptions / Decisions)

- **無再量子化・バイト厳密分割**: 融合テンソルを出力次元（`ne1`）で行スライスし、`blk.40` と 14.1 GB の `per_layer_token_embd.weight` を分離した `trunk40` GGUF を生成（`PLE` は元 GGUF から `--ple-gguf` で直接参照）。H ドライブの NTFS 圧縮による低速化（12 MB/s）を解消するため、`FSCTL_SET_COMPRESSION (COMPRESSION_FORMAT_NONE)` + 32 MiB ストリーミングコピーを実装。
- **Roofline / 2GPU Layer Split による 100% VRAM 常駐化**: 1 トークンあたりアクティブ転送量 ~1.85 GB に対し、2GPU（RTX 3080 + RTX 5060 Ti = 26 GB VRAM）の分割境界を `K=15`（CUDA0: 0–14層 = 3,840 experts、CUDA1: 15–39層 = 6,400 experts）に設定することで、全 `10,240 / 10,240` エキスパート（100.0%）を VRAM 常駐化（zero-doorbell graph）。
- **Korobov 原始根低食い違い列（QMC）＋進化的最適化**: 高次元構成空間（GPU配置・分割境界・KV形式・PLE I/O・チャンクサイズ・HC Q8・CPUコアアフィニティ）を効率探索するハーネスを構築。
- **エンジンレベル言語制御**: `Verifier::set_logit_bias()` が既に GPU サンプリングカーネルへ `float[n_vocab]` を常駐適用する構造を活用し、`--logit-bias-file` / `STRATA_LOGIT_BIAS_FILE` を C++ エンジンと Control Serve 双方へ追加（未指定時は既定経路 byte-identical）。248,320 語彙から JIS 規格外漢字 24,610 トークンを `-inf` 遮断、中国語固有熟語・英語散文機能語をプロファイル別に抑制。

## 4. 変更・生成ファイル (Changed Files)

### リポジトリ・ツール
- `engine/include/strata/core/logit_bias.hpp`: `load_logit_bias_file()`（`.f32` / テキスト対応）および `merge_logit_bias()` を追加。
- `engine/src/program/generate.cpp`: `--logit-bias-file` / `STRATA_LOGIT_BIAS_FILE` の起動時ロードと、`--serve`・バッチ・CLI 各経路への GPU ロジットバイアス合成を追加（`neon-orchid` ビルドツリーにも同期反映）。
- `terminal/serve/logit_bias.py`: `STRATA_LOGIT_BIAS_FILE` による常時バイアス自動合成を追加。
- `tools/evolution/qwen4_split_fast.py`: NTFS 非圧縮化 + 32 MiB ストリーミング `trunk40` GGUF 分割ツール。
- `tools/evolution/qwen4_lang_guard.py`: 248,320 語彙分類・言語制御テーブル生成ツール（`ja_code_friendly`, `ja_balanced`, `ja_strict`）。
- `tools/evolution/qwen4_evolve_opt.py`: 単発 CLI 向け進化的最適化ハーネス。
- `tools/evolution/qwen4_serve_evolve.py`: 2GPU Layer Split + Korobov QMC + 進化的最適化ハーネス。

### ビルド・上書きインストール・GUI 配備
- `H:\Strata\build\q4lite-cuda135\strata.exe` → `C:\Users\downl\AppData\Local\Strata\components\shapes\q4_lite\engine\0.9.0-windows-x86_64-cuda-cuda13\strata.exe` へ上書きインストール（`.pre-cuda135.bak` 保存、CUDA 13.5 `cublas64_13.dll` / `cublasLt64_13.dll` 同期）。
- `C:\Users\downl\AppData\Local\Programs\Strata\control\serve\logit_bias.py` 上書き更新（`.bak` 保存）。
- 生成パック・言語ガードテーブル:
  - `H:\Strata\packs\qwen4-35b-q4km-trunk40` (`index.txt`, `native_experts.txt`, `profile.bin`, `tokenizer/`)
  - `H:\Strata\packs\qwen4-35b-v2-ad-trunk40` (`index.txt`, `native_experts.txt`, `profile.bin`, `tokenizer/`)
  - `H:\Strata\packs\lang-guard\qwen4_lang_guard_{ja_code_friendly,ja_balanced,ja_strict}.{f32,bias.txt,stats.json}`
- GUI 設定・ランチャー:
  - `C:\Users\downl\AppData\Local\Strata\install\strata-qwen4-35b-a3b-uncensored-q4_k_m.json` + `.bat`
  - `C:\Users\downl\AppData\Local\Strata\install\strata-qwen4-35b-a3b-uncensored-v2-ad-q4_k_m.json` + `.bat`

## 5. 実測検証結果 (Verification & Benchmark Results)

すべて CUDA 13.5 (`sm_86-real;120-real`) ビルド済み `strata.exe`（`0.1.75.0`）、2GPU（RTX 5060 Ti 16 GB + RTX 3080 10 GB）、`--logit-bias-file qwen4_lang_guard_ja_code_friendly.f32` 有効での実測値です。

| モデル | 構成 | VRAM 常駐エキスパート | プリフィル (1,271 tok) | デコード (128 tok) | 言語ガード出力品質 |
|---|---|---:|---:|---:|---|
| 初期ベースライン (`Q4_K_M`, 1GPU 3080, mmap) | `--gpu 1 --mmap-experts` | 1,080 / 10,240 (10.5%) | 1.54 tok/s | 1.10 tok/s | 正常日本語 |
| `Q4_K_M` (`K=16`, auto) | `--gpu 0,1 --layer-split auto --prefill 1024` | 10,036 / 10,240 (98.0%) | — | 88.54 tok/s | 正常日本語 |
| **`Q4_K_M` (`K=15`, 8K + `--prefill 4096`, 最速構成)** | **`--gpu 0,1 --layer-split 15 --prefill 4096 --kv q4_0`** | **10,240 / 10,240 (100.0%)** | **1,162.4 tok/s** (3,937 tok) | **173.91 tok/s** | **繁体字・英語混入ゼロ** |
| **`Q4_K_M` (`131K` + `--kv-resident 20480`)** | **`--max-context 131072 --kv q4_0 --kv-resident 20480 --prefill 4096`** | **9,951 / 10,240 (97.2%)** | **821.1 tok/s** (3,937 tok) | **39.39 tok/s** | **繁体字・英語混入ゼロ** |
| **`Q4_K_M` (`K=15`, 8K + `--prefill 2048`)** | `--gpu 0,1 --layer-split 15 --prefill 2048 --kv q4_0` | 10,240 / 10,240 (100.0%) | 703.7 tok/s (1,271 tok) | 121.79 tok/s | 繁体字・英語混入ゼロ |
| **`v2-AD-Q4_K_M` (`auto`, 最適構成)** | **`--gpu 0,1 --layer-split auto --prefill 2048 --kv q4_0`** | **9,441 / 10,240 (92.2%)** | **382.1 tok/s** | **61.11 tok/s** | **繁体字・英語混入ゼロ** |

## 6. 残余リスク・推奨次アクション (Residual Risks & Next Actions)

- **残余リスク**:
  - `v2-AD-Q4_K_M` は Q8_0 射影を多く含み総サイズが 21.95 GiB とやや大きいため、8K コンテキストでは 9,441/10,240 (92.2%) 常駐（デコード 61.11 tok/s）。コンテキスト 4K 制限または `profile.bin` の実運用学習（`--expert-profile-save`）でさらに高速化可能。
  - `qwen4_lang_guard_ja_code_friendly` は英語コード識別子を保護するため、純日本語のみの厳格制御が必要な場合は JSON の `STRATA_LOGIT_BIAS_FILE` / `--logit-bias-file` を `qwen4_lang_guard_ja_strict.f32` に切替可能。
  - Thinking/Answer 二段階 Temperature 切替（`0.9` → `</think>` 後 `0.6`）は現在 GUI 設定の既定 `temperature: 0.6` として適用済み。動的切替のエンジン内蔵は次期差分ビルドで追加可能。
- **推奨次アクション**:
  - Strata GUI を起動（または `run-qwen4-35b-a3b-uncensored-q4_k_m.bat` / `run-qwen4-35b-a3b-uncensored-v2-ad-q4_k_m.bat` を実行）して対話動作を確認。
  - 長時間運用で `--expert-profile-save` を有効化すると、`v2-AD-Q4_K_M` のヒット率もさらに向上する。
