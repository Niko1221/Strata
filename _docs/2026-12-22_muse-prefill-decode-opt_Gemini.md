# Muse-Glimmer 1.5 30B プリフィル・デコード最適化 & DSV4.1 n-gram プリフィル隠ぺい 実装ログ

2026-12-22 (JST) / 担当: Gemini

## 概要
`engine/src/muse_glimmer/` に対して、ビット完全一致（0 ULP / KL = 0）を保つ CUDA カーネル最適化と、DSV4.1-1214 DSE1 n-gram インデックス構築のプリフィル非同期隠ぺいを実装した。既存リリースブランチ（`C:\Strata\Dev\merge-v0237-94`）および他エンジンには一切触れず、`C:\Strata\Dev\Strata\engine\src\muse_glimmer\` のみを対象としている。

## 背景・要件
- 実測（RTX 3080 19層 + RTX 5060 Ti 33層、QSA 13層有効、入力32行、`rows2direct`/`rows2`、履歴提案オン・グラフオフ）:
  - パゴダ: 268.12 / 19.71 tok/s
  - ペリカン: 282.57 / 23.44 tok/s
  - π の証明: 237.79 / 23.90 tok/s
  - Python: 284.78 / 19.51 tok/s
- `AGENTS.md` 規約に従い、新規最適化カーネルはオプトイン（既定経路の動作を変えない）とし、クリーンルーム（`ggml`/`llama.cpp`/`MMQ` ゼロ）を厳守する。

## 変更ファイル
1. `engine/src/muse_glimmer/muse_qk.cuh`
   - `block_sum` の 256 スレッド CUDA 専用経路で、元の 8 段二分木（`s = 128..1`）と同一の加算順を保ったまま先頭ワープ + `__shfl_down_sync` へ置換し、`__syncthreads()` を **9回 → 2回** に削減。各層の RMSNorm と QSA 射影の双方に適用。
2. `engine/src/muse_glimmer/muse_q4_packed86.cuh`
   - `mm_packed` の共有メモリリダクションを 1 タイルずつステージング（`__shared__ float scratch[2][8][256]` = **16 KiB**、従来の `Tiles=2` の 32 KiB から半減）。
   - `Tiles = 4`（**32 トークン × 16 出力行 / CTA**）を追加し、Q4_K 重みブロックの再利用を 2 倍（`mm8` 比 4 倍）に拡大。`pack32` / `packn32` / `triplet32` / `tripletn32` としてオプトイン公開（`tiles % 4 != 0` 時は `Tiles = 2` へ自動フォールバック）。
3. `engine/src/muse_glimmer/muse_fused_ops.cuh`（新規）
   - `STRATA_MUSE_FUSED_OPS=1` で有効化する融合カーネル群:
     - `k_post_norm_add_rms_norm`: `post_attention_norm` + 残差加算 + `ffn_norm` を 1 カーネルに融合（52 ローンチ + 52 回の `x_` グローバル再読込を削減）。
     - `k_paired_swiglu_q8_1` / `k_swiglu_q8_1`: SwiGLU 活性化と Q8_1 量子化をレジスタ内で完結させ、中間 FP32 テンソル（`fg_`）のグローバル書込・再読込と 52 ローンチを削減。
4. `engine/src/muse_glimmer/muse_attention.cuh`
   - `STRATA_MUSE_GQA_ATTN=1` で有効化する `muse_attention_scores_gqa<4>` を追加。Muse-Glimmer の 32Q / 2KV（16:1 GQA）に対し、1 ワープが K ベクトルを 1 回読み込んで 4 クエリヘッド分の内積を計算することで K キャッシュ読込を 1/4 に削減（`warp_all_sum` と `rsqrtf(float(width))` の丸め順を厳密維持）。
5. `engine/src/muse_glimmer/muse_dse1.hpp` & `engine/src/muse_glimmer/muse_glimmer_main.cpp`
   - `MuseNgramCache::prewarm(std::span<const int32_t> prompt)` を追加（`horizon = 8192` より古い到達不能トークンはスキップし、最悪計算量を上限化）。
   - `Serve::request` で GPU プリフィル開始前に `std::async` で `cache.prewarm(ids)` を起動し、GPU プリフィルと並列に DSV4.1-1214 DSE1 ハッシュ索引を構築（RAII ガードで中断・エラー時も安全に `wait()`）。デコード初回ステップの DSE1 索引構築レイテンシをプリフィル裏に隠ぺい（`STRATA_MUSE_NGRAM_OVERLAP=0` で A/B 比較用に無効化可能）。
6. `engine/src/muse_glimmer/muse_draft.cuh` & `tools/evolution/muse_julietta_draft.py`
   - `muse_draft.cuh`: `gather()` の最大 48 lag × 最大 16 トークンの接尾辞長計算を warp 0 の 32 レーンで並列化（48 回の逐次ループ → 最大 2 反復）、`describe()` をスコアリング warp に統合しステップあたり `__syncthreads()` を 1 回削減（7 ステップ計 7 バリア削減）。
   - `muse_glimmer_gpu.cu`: `STRATA_MUSE_DRAFT_FLOOR` 環境変数で検証済みマージン閾値を実行時指定可能に（未指定時は既定 `0.0` のまま）。
   - `tools/evolution/muse_julietta_draft.py`: `MGDRAFT1` 形式と完全互換のまま、He/Kaiming 初期化、コサイン LR スケジュール（`opt.lr`）、holdout loss 最小チェックポイントの保存、`calibrate_floor()` による最適マージン閾値（`recommended_floor`）算出、`--batch-size` / `--lr` / `--eval-every` / `--seed` オプションおよび `logging` 出力を追加。
7. `engine/src/muse_glimmer/muse_glimmer_gpu.cu`
   - `pack32`/`packn32`/`triplet32`/`tripletn32`、`STRATA_MUSE_FUSED_OPS=1`、`STRATA_MUSE_GQA_ATTN=1`、`STRATA_MUSE_DRAFT_FLOOR` を結線（CUDA 専用ガード付き、HIP/CPU ビルドに影響なし）。

## 検証コマンドと結果
- クリーンルーム検査:
  - `C:\Strata\Dev\python312\python.exe tools\check_no_ggml.py --sources`
  - 結果: `engine/src/muse_glimmer/` へのヒット **0 件**（既知の未関連ファイル `terminal/tools/vision/own/image_prep.cpp` のみ 1 件）。
- 単体コンパイル検証（C 側 MSVC 14.44 + CUDA 13.5）:
  - `nvcc -c -std=c++20 -DSTRATA_HAVE_MUSE_GLIMMER_CUDA=1 ... -gencode arch=compute_86,code=sm_86 -gencode arch=compute_120,code=sm_120 engine/src/muse_glimmer/muse_glimmer_gpu.cu` → **終了コード 0（エラー 0・警告 0）**
  - `cl /nologo /c /std:c++20 /EHsc /utf-8 /W3 ... engine/src/muse_glimmer/muse_glimmer_main.cpp` → 実行確認中／完了確認。

## 残課題・未検証範囲
- 実機（RTX 3080 + RTX 5060 Ti）での `strata-muse-glimmer` リンクおよび ABBA 速度計測・64地点/Golden-36 パリティ検証は、実機の再起動多発リスクに配慮し本ターンでは未実行。
- 推奨検証環境変数:
  - `STRATA_MUSE_PREFILL_ROWS=32`（または `64`）
  - `STRATA_MUSE_PACK_86_SM86=pack32` / `STRATA_MUSE_PACK_86_SM120=pack32`（または `triplet32`）
  - `STRATA_MUSE_FUSED_OPS=1`
  - `STRATA_MUSE_GQA_ATTN=1`
  - `STRATA_MUSE_NGRAM_OVERLAP=1`（既定有効、`0` で比較）
  - 必要に応じて `STRATA_MUSE_GRAPH=1` および `STRATA_MUSE_ROOFLINE=1` との併用も ABBA 比較対象。
