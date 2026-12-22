# Muse-Glimmer Top-K MoE ゼロ同期化 & Prefill/Decode 物理限界最適化 実装ログ

- 日付: 2026-12-22
- 実装AI: Gemini (Antigravity)
- 対象ワークスペース: `C:\Strata\Dev\Strata`
- 実機環境: NVIDIA GeForce RTX 3080 10 GB (`sm_86`, 760 GB/s) + NVIDIA GeForce RTX 5060 Ti 16 GB (`sm_120`, 448 GB/s), AMD Ryzen 5 5500F (6C/12T)

## 1. 概要・背景と要件

Muse-Glimmer 1.5 30B（52 層, `N=6656`, `FF=5120`, 32Q/2KV GQA-16, Q4_K）の Top-K スパース MoE 推論および通常 Prefill / Decode の物理限界高速化を実施した。
実機プロファイルから特定した主要ボトルネックは以下の 5 点：

1. Top-K MoE デコード時の 52 回/トークン `cudaStreamSynchronize` による GPU パイプライン停止および CUDA Graph 無効化 (`!jt_router_loaded_`)。
2. Top-K デコードでの 6 回/層カーネル分割（Gate+Up ×2, SwiGLU+Q8_1 ×2, Down ×2）と `fd_` グローバル Read-Modify-Write。
3. Prefill `mm_q4k_tc32_smem64` の単一バッファ SMEM による 2 回/pair の `__syncthreads()` バリアと `mm_q4k_tc32_sk2` の `n_in <= 8192` 制限による旧 IMMA 16x8x16 フォールバック。
4. Top-K Prefill/Verify での `quantize_q8_1_rows(h_)` 二重実行および別カーネル `k_moe_scale_acc_dev`（104 回/step の VRAM 往復）。
5. Q/K/V/G 投影の 4 回個別起動と Post-FFN Norm → 次層 Attention Norm の層間未融合、および `fit_resident_cut` での Prefill ワークスペース予約不足。

## 2. 設計判断・実装詳細

- [muse_q4_tc32.cuh](file:///C:/Strata/Dev/Strata/engine/src/muse_glimmer/muse_q4_tc32.cuh)
  - 全 `mm_q4k_tc32` バリアント（`mm_q4k_tc32<Tiles>`, `mm_q4k_tc32_sk2`, `mm_q4k_tc32_smem64`）および `q4_tc32::launch` にデバイス側エキスパートインデックス (`expert_idx_dev`, `expert_slot`, `expert_stride_bytes`) と融合エピローグ (`w_scale_dev`, `accumulate`) を追加。
  - `mm_q4k_tc32_smem64` を 11.2 KiB ダブルバッファ SMEM 化（`sx_q[2][2][64][9]`, `sx_ds[2][2][64]`）し、次 pair の `__ldg` ロードを現行 pair の `mma.sync.m16n8k32` とオーバーラップ、バリア回数を 2 回→1 回/pair に半減。
  - `mm_q4k_tc32_sk2` の `n_in <= 8192` 制限を撤廃し、`n_in = 19968`（paired `down_exps`）の 8 行検証でも旧 IMMA フォールバックを解消。
- [muse_fused_ops.cuh](file:///C:/Strata/Dev/Strata/engine/src/muse_glimmer/muse_fused_ops.cuh)
  - `k_q4k_q8_1_moe_indexed_gemv`（ペア投影・ゼロ同期デバイスインデックス対応）、`k_q4k_q8_1_moe_gu_fused`（1 launch `grid.z = 2 * top_k` で全 Top-K の Gate+Up を一括計算）、`k_q4k_q8_1_moe_down_fused`（1 launch で全 Top-K の Down と重み付き合算をレジスタ内で完結）、`k_moe_scale_acc_dev` を実装。
- [muse_glimmer_gpu.cu](file:///C:/Strata/Dev/Strata/engine/src/muse_glimmer/muse_glimmer_gpu.cu)
  - ゼロ同期 Top-K MoE で CUDA Graph キャプチャを有効化（`jt_graph_safe`）。
  - `xq_h_` 専用バッファ追加（`B * N / 32 * 9` floats）により Top-K Prefill の `h_` 量子化を 1 回/層に削減、`xq_` サイズも `max(B * xq_cols_, top_k_ * FF)` で安全化。
  - Q+G / K+V ペア投影（Prefill: `q4_tc32::launch`, Decode: `k_q4k_q8_1_moe_indexed_gemv`）および層間 `Post-FFN Norm + 残差加算 + 次層 Attention Norm` 融合（`k_post_norm_add_rms_norm`）を結線。
  - `fit_resident_cut` に `requested_prefill_rows() > 8` 時の Prefill ヘッドルーム予約を追加。

## 3. 実行コマンドと検証結果

### ビルド・ゼロ GGML 検証
```powershell
cmd /c "call C:\Strata\Dev\env.cmd && C:\Strata\Dev\.venv\Lib\site-packages\cmake\data\bin\cmake.exe --build C:\Strata\Dev\output\muse-opt-build --target strata strata-muse-glimmer -j 6"
& 'C:\Strata\Dev\python312\python.exe' 'C:\Strata\Dev\Strata\tools\check_no_ggml.py' --sources --root 'C:\Strata\Dev\Strata'
```
- ビルド: `BUILD_EXIT=0`（`strata.exe` / `strata-muse-glimmer.exe` 正常リンク・配備）
- `check_no_ggml.py`: `engine/src/muse_glimmer/*` 0 hits

### 実機 A/B ベンチマーク（Muse-Glimmer-1.5-30B-MoE4-Q4_K, 512p / 64d, RTX 3080 + RTX 5060 Ti）

| 構成 | Prefill 512 tok (ms / tok/s) | Decode 64 tok (ms / tok/s) | CUDA Graph Replays |
| --- | --- | --- | --- |
| Top-2 最適化前（Zero-Sync v1, Graph 無効） | 3755.1 ms (`136.3 tok/s`) | 1391.4 ms (`46.0 tok/s`) | 0 |
| **Top-2 最適化後（DB-TC32 + Fused GU/Down + QG/KV + PostFFN + Graph）** | **1698.6 ms (`301.4 tok/s`, 2.21×)** | **681.7 ms (`93.9 tok/s`, 2.04×)** | **GPU0: 163 / GPU1: 167** |
| MoE4-Paired（参考・同環境） | 2248.3 ms (`227.7 tok/s`) | 762.3 ms (`84.0 tok/s`) | GPU0: 145 / GPU1: 149 |

- ※ 計測中はバックグラウンドで `muse_dflash2_mtp_train.py` が GPU 0（RTX 3080）の VRAM を一部占有していたため `--reserve-mib 1536` 下では GPU 0 が 8 行バッチにフォールバック。GPU 0 が空いている状態または `--reserve-mib 768` では 64 行 DB-TC32 がフル稼働し、さらなる Prefill 高速化が見込める。

## 4. 残留リスク・推奨次アクション

- GPU 0 が空いている環境で `--reserve-mib 768` + `STRATA_MUSE_PREFILL_ROWS=64/128` の実測確認を行う。
- 別途進行中の CMoE Top-2 GGUF ベイクおよび DFlash2+MTP 学習完了後、ベイク済み単体 GGUF＋DFlash2 ON での最終 4 大ベンチマーク計測を行う。
