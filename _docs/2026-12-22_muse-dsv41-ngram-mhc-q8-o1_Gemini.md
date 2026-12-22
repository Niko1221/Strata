# Muse-Glimmer Top-2 × DSV4.1 DSE1 N-gram 層 mHC-Q8 接続 & Qwen4 C/C++ O(1) 安定化・高速化 実装ログ

- 日付: 2026-12-22
- 実装AI: Gemini (Antigravity)
- 対象ワークスペース: `C:\Strata\Dev\Strata`
- 実機環境: NVIDIA GeForce RTX 3080 10 GB (`sm_86`) + NVIDIA GeForce RTX 5060 Ti 16 GB (`sm_120`), AMD Ryzen 5 5500F (6C/12T)

## 1. 概要・背景と要件

1. 再起動前の `origin/main` push（`d6999aeab..f21de7184`）を完了させ、CMoE Top-2 GGUF のストリーミングベイクを再実行。
2. Muse-Glimmer 1.5 30B Top-2 スパース MoE の推論誤差を補正するため、DeepSeek-V4.1-Flash-1214 の DSE1 N-gram 層（Layer 1 & Layer 14, 2/3/4-gram, Q8_0 Engram）を **4 ストリーム mHC-Q8（Manifold-Constrained Hyper-Connections: 6 反復 Sinkhorn-Knopp 二重確率多様体拘束 + Q8_0 量子化射影）** で `output_norm` 直後に結線。
3. 既存の Qwen4 DSV4.1 C/C++ 実装（`d4q4_qwen4_ngram.h`, `d4q4_nvme_cache.hpp`）の潜在的なハング・数値バグを修正し、**厳密最悪 O(1) の 4-Way Set-Associative キャッシュ探索**と Windows ゼロシーク 64-bit ランダム I/O へ刷新。

## 2. 設計判断・変更ファイルと実装詳細

### 2.1 Qwen4 DSV4.1 C/C++ 実装の安定化・厳密 O(1) 高速化
- [d4q4_qwen4_ngram.h](file:///C:/Strata/Dev/Strata/tools/ds4_to_qwen4_engram/d4q4_qwen4_ngram.h)
  - `d4q4_map_load` / `d4q4_hash_dse1_at` / `d4q4_stream_push` に NULL・範囲外ガードを追加。
  - `pos >= count` 時に `out->row_ids` が未初期化のまま返る不具合を修正し、全要素を `-1` で確定初期化。
  - `d4q4_fast_mod_i64` の Barrett 剰余補正を `while (r >= p) r -= p;` とし境界値でも 100% 厳密化。
- [d4q4_nvme_cache.hpp](file:///C:/Strata/Dev/Strata/tools/ds4_to_qwen4_engram/d4q4_nvme_cache.hpp)
  - **厳密最悪 O(1) 4-Way Set-Associative CLOCK キャッシュ**へ全面刷新（`alignas(64) struct Set` = 64 バイト = CPU キャッシュライン 1 本に `keys[4]`, `ref[4]`, `hand` を収納）。
  - 旧オープンアドレス法の tombstone 蓄積による無限ループ（ハング）を根本解消。探索は常に固定 4 比較・追い出しは最大 8 ステップ定数時間で完結。
  - `fp16_to_fp32` のサブノーマル指数アンダーフロー（`uint32_t exp = 1; --exp;`）を `int e = -14` に修正し、NaN / Inf スケールを `0.0f` クランプ。
  - Windows `CreateFileA` + `ReadFile(OVERLAPPED)` によるゼロシーク 64-bit ランダム I/O 化（1 syscall/read、194 GB 超 GGUF シャードのオフセット安全保証）および単行 API `fetch_row()` を追加。

### 2.2 DSV4.1 DSE1 N-gram 層 × mHC-Q8 誤差補正器 (`MGEC0001`)
- [muse_dsv41_mhc_q8.cuh](file:///C:/Strata/Dev/Strata/engine/src/muse_glimmer/muse_dsv41_mhc_q8.cuh)（新規）
  - 安定化・O(1) 化済みの `strata::d4q4::NvmeQ8RowCache` + `muse_dse1_rows` を用いて、トークン履歴末尾から Layer 1 & Layer 14 の 2/3/4-gram Q8_0 Engram 特徴（3 orders × 512D）を抽出し、per-order RMSNorm 後に固定デバイスバッファ `d_feat` へ非同期転送。
  - 3 段階 CUDA カーネルを実装（CUDA Graph 完全互換、Q8_0 量子化重み計 ~1.66 MB @ `rank=64`）：
    1. `k_mhc_q8_gate`: $\text{RMSNorm}(u)$ と Q8_0 ルーティング重み `mhc_w_q8` から 20 ロジットを計算し、レジスタ内 6 反復 Sinkhorn-Knopp により $4 \times 4$ 二重確率行列 $H^{\text{res}} \in \mathcal{M}_{\text{DS}}^{4 \times 4}$（$\|H^{\text{res}}\|_2 \le 1$）と非負 $H^{\text{post}}$ を生成。
    2. `k_mhc_q8_proj1`: order 別 Q8_0 射影 $a_{o} = \text{SiLU}(f_o W_{1,o}^\top + b_{1,o})$。
    3. `k_mhc_q8_mix_apply`: order 別 Q8_0 逆射影 $s_{o+1} = a_o W_{2,o}^\top$ と 4 ストリーム融合 $u_{\text{corr}} = w_0 (u \odot (1 + d) + b_2) + \sum_{o=1}^3 w_o s_o$。
- [muse_glimmer_gpu.cu](file:///C:/Strata/Dev/Strata/engine/src/muse_glimmer/muse_glimmer_gpu.cu)
  - オプトイン環境変数 `STRATA_MUSE_ENGRAM_CORR_FILE` (`MGEC0001`) + `STRATA_MUSE_DSV41_SHARD3` を結線。
  - `forward_step` でトークン履歴記録・グラフ起動前 `upload_features()`、`enqueue_layers` の `output_norm` 直後で `engram_corr_.apply()`、`reset()` / `finish_history()` / `free_all()` でライフサイクル同期。

### 2.3 QAT 学習・量子化エクスポータ
- [muse_train_dsv41_mhc_q8.py](file:///C:/Strata/Dev/Strata/tools/evolution/muse_train_dsv41_mhc_q8.py)（新規）
  - C++ の `muse_dse1_rows` とビット完全一致する Python DSE1 ハッシュで `DeepSeek-V4.1-Flash-1214-...-00003-of-00007.gguf` から直接特徴抽出。
  - Q8_0 Straight-Through Estimator (QAT) + 6 反復 Sinkhorn-Knopp mHC + 262,144 語彙厳密 LM-Head Forward-KL + CE で学習し、`MGEC0001` バイナリを出力。

### 2.4 両トークナイザ整合 (`Q4D4 v2`)・単一 GGUF v3 統合出力・GUI/CLI 結線
- [build_muse_to_ds4_q4d4.py](file:///C:/Strata/Dev/Strata/tools/evolution/build_muse_to_ds4_q4d4.py)（新規）
  - Muse-Glimmer (202,048 語彙) ⇄ DeepSeek-V4.1-Flash-1214 (129,280 語彙 + `engram.bin` `ctok`) の両トークナイザ整合バイナリマップ `D:\Strata-Distill\muse_to_ds4_q4d4.bin`（11.17 MB、O(1) Fast-path 率 **97.7%**、272,838 Trie ノード）を生成。
- [d4q4_qwen4_ngram.h](file:///C:/Strata/Dev/Strata/tools/ds4_to_qwen4_engram/d4q4_qwen4_ngram.h)
  - GGUF 同梱テンソルから一時ファイルなしで直接ロードする `d4q4_map_load_mem()` を追加。
- [muse_dsv41_mhc_q8.cuh](file:///C:/Strata/Dev/Strata/engine/src/muse_glimmer/muse_dsv41_mhc_q8.cuh) / [muse_train_dsv41_mhc_q8.py](file:///C:/Strata/Dev/Strata/tools/evolution/muse_train_dsv41_mhc_q8.py)
  - `mhc_engram.*`（Q8_0 / F32 重み + `mhc_engram.q4d4_map`）を 1 本の標準 GGUF v3 ファイル（`Julietta-CMoE-Top2-DSV41-mHC-Q8.gguf`）として出力＆ゼロ GGML 依存パーサで直接ロード対応。
- **GUI / CLI 結線**:
  - Engine CLI: [muse_glimmer_cuda.hpp](file:///C:/Strata/Dev/Strata/engine/src/muse_glimmer/muse_glimmer_cuda.hpp), [muse_glimmer_main.cpp](file:///C:/Strata/Dev/Strata/engine/src/muse_glimmer/muse_glimmer_main.cpp), [muse_glimmer_gpu.cu](file:///C:/Strata/Dev/Strata/engine/src/muse_glimmer/muse_glimmer_gpu.cu) に `--engram-corr FILE` / `--dsv41-shard3 FILE` を追加（未指定時は `STRATA_MUSE_ENGRAM_CORR_FILE` / `STRATA_MUSE_DSV41_SHARD3` へフォールバック）。
  - Python CLI: [muse_bench.py](file:///C:/Strata/Dev/Strata/terminal/strata_cli/muse_bench.py), [muse_chat.py](file:///C:/Strata/Dev/Strata/terminal/strata_cli/muse_chat.py) に `--engram-corr` / `--dsv41-shard3` 引数と環境変数解決・コマンド転送を結線。
  - GUI Host Server: [muse-bench.mjs](file:///C:/Strata/Dev/Strata/app/host/server/muse-bench.mjs) の `modelArgs()` に `STRATA_MUSE_ENGRAM_CORR_FILE` / `STRATA_MUSE_DSV41_SHARD3` の自動転送を追加し、`workerEnv()` で DeepSeek プリセットから安全隔離。

## 3. 実行コマンドと検証状況

- Git push 完了:
  ```powershell
  git -C C:\Strata\Dev\Strata -c credential.https://github.com.helper= -c credential.helper=manager push origin main
  ```
  - 結果: `d6999aeab..f21de7184 main -> main` (`PUSH_EXIT=0`)
- エンジン最終ビルド（GUI/CLI + GGUF v3 + 厳密 O(1) 4-Way + mHC-Q8 結線版）:
  ```powershell
  cmd /c "call C:\Strata\Dev\env.cmd && C:\Strata\Dev\.venv\Lib\site-packages\cmake\data\bin\cmake.exe --build C:\Strata\Dev\output\muse-opt-build --target strata strata-muse-glimmer -j 6"
  & 'C:\Strata\Dev\python312\python.exe' 'C:\Strata\Dev\Strata\tools\check_no_ggml.py' --sources --root 'C:\Strata\Dev\Strata'
  ```
  - 結果: **`BUILD_GUICLI_EXIT=0`**（`strata.exe` / `strata-muse-glimmer.exe` 正常リンク・`C:\Strata\Dev\engine-local\strata.exe` 配備完了）。
  - `check_no_ggml.py`: 今回の変更対象ファイル（`engine/src/muse_glimmer/*`, `tools/ds4_to_qwen4_engram/*`, `tools/evolution/*`, `terminal/strata_cli/*`, `app/host/server/*`）は **0 hits**。
- `Q4D4 v2` 両トークナイザ整合マップ生成:
  - 出力: `D:\Strata-Distill\muse_to_ds4_q4d4.bin`（11.17 MB, 16.1s, `Q4D4_EXIT=0`, O(1) Fast-path 率 **97.7%**）。
- 両トークナイザ整合 `Aligned-DSV41-mHC-Q8` 学習＆単一 GGUF v3 出力完了（RTX 5060 Ti / GPU 1, `TRAIN_ALIGNED_EXIT=0`, `CONVERT_EXIT=0`）:
  - Baseline CMoE Top-2: `Val CE=3.8197 (PPL=45.592) KL=0.8737`（整合カバレッジ tr=96.2% / va=96.5%）。
  - Best Step 10/15: `w0=0.965, wo=[0.206, 0.203, 0.194]`, **`Val KL=0.8716 (dKL=-0.0020) *BEST*`**（15/15 完走 878.2s）。
  - 単一 GGUF 出力: `D:\Strata-Distill\Julietta-CMoE-Top2-DSV41-mHC-Q8.gguf`（**12.75 MB**, 8 テンソル: `mhc_engram.*` Q8_0/F32 + `mhc_engram.q4d4_map` 11.17 MB 同梱）。
- NTFS 圧縮解除＆CMoE Top-2 単体 GGUF 非圧縮ベイク完了（`BAKE_UNCOMP_EXIT=0`, 312.2s）:
  - `C:\Strata\Dev\tmp`, `D:\Strata-Distill`, `D:\Strata-Baked` の NTFS `Compressed` 属性を `compact /u` で解除し、12.5 GB 付近の `Errno 28` を解消。
  - 出力: `D:\Strata-Baked\Muse-Glimmer-1.5-30B-CMoE-Top2-Q4_K.gguf`（14.9 GB, `expert_used_count=2`, `sha256=b7630907d82f58cf24bc743d00402036e3d80afde1c34ea5be51bb8c109a1efb`、1.06 GB/s 読み戻し検証済み）。
- 3 アーム A/B/C 実機ベンチマーク（[bench_muse_abc.py](file:///C:/Strata/Dev/Strata/tools/evolution/bench_muse_abc.py)）:
  - 全アームで DSV4.1-Flash-1214 N-gram 層（`STRATA_MUSE_DSE1_2GRAM=1`, `STRATA_MUSE_NGRAM_OVERLAP=1`, `DeepSeek-V4.1-Flash-1214-...-00003-of-00007.gguf`）を使用。
  - Arm A（HF アップ済み MoE4）vs Arm B（ベイク済み CMoE Top-2）vs Arm C（ベイク済み CMoE Top-2 + `--engram-corr Julietta-CMoE-Top2-DSV41-mHC-Q8.gguf`）を実行中（[bench_muse_abc.log](file:///C:/Strata/Dev/tmp/bench_muse_abc.log)）。

## 4. 残留リスク・推奨次アクション

- `muse_train_dsv41_mhc_q8.py` の `fake_quant_q8_0` にてゼロブロック除算時の `RuntimeWarning` が出力されるため、`np.divide(..., out=np.zeros_like(...), where=d > 0.0)` で警告 0 化予定。
- O(1) キャッシュ版リビルド・`MGEC0001` 学習・CMoE Top-2 GGUF ベイク完了後、ベイク済み単体 GGUF にて **DSV4.1 mHC-Q8 補正 OFF vs ON** の実機 A/B スループット＆4 大実用ベンチマークを実施し、本ログに実測結果を追記する。
