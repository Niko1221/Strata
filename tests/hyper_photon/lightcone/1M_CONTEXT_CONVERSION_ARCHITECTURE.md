# 1M コンテキスト変換パイプライン設計書
**対象**: `HyperPhotonTheory_v30.lean`（Layer 8: 有向時間ベクトル光円錐 × リニア GDN × 厳密スパース QSA）の 1M トークン変換・推論統合

## 1. 背景と問題設定
富士通 `Fujitsu Kozuchi PHOTON`（2026-12-04 プレスリリース：[JP](https://global.fujitsu/ja-JP/pr/news/2026/12/04-02) / [EN](https://global.fujitsu/en-global/pr/news/2026/12/04-02)）の 118B/594B 1M トークン 10× スループット（B300×4）および 35B A3B 最大 8.3× を、公開論文 [arXiv:2512.20687v2](https://arxiv.org/html/2512.20687v2)（最大 1.2B スクラッチ学習・固定 $C_1=C_2=4$）単体から再現するには、論文に欠けている 6 要素の統合が必要である。本設計は、Lean 4.36.0 でエラー 0・警告 0 検証済みの `HyperPhotonTheory_v30.lean` を数学的核として、既存オープン重み（例: Qwen4-35B-A3B / 既存 Dense/MoE）を **1M コンテキスト対応ハイブリッド（75% リニア GDN + 25% 厳密スパース QSA + SAW-INT4 回転 KV）** へ変換するエンドツーエンド設計を定義する。

## 2. アーキテクチャ全体像（3 層ハイブリッド変換）

| 変換ステージ | 依拠する最新手法 | `HyperPhotonTheory_v30` との対応 | 役割とコスト |
| :--- | :--- | :--- | :--- |
| **Stage A: 75% 層リニア化** | [RADLADS](https://arxiv.org/abs/2505.03005) + [MiniCPM-SALA](https://arxiv.org/html/2602.11761v2) | `runHybridLayers` (`isQsa l = false` 層) | 既存 Softmax Attention 層の 75% を GDN（定数状態リニア層）へ蒸留変換（RADLADS 準拠で 350–700M トークン規模の低コスト変換） |
| **Stage B: 25% 層 厳密スパース QSA + 光円錐** | [LISA](https://arxiv.org/pdf/2607.19358) + [GVR](https://arxiv.org/html/2604.22312v1) + [RefineKV](https://arxiv.org/html/2611.28171) | Layer 8 `directional_time_vector_lightcone_pruning_sound` + `spacetime_gdn_qsa_autoregressive_exactness` | 残り 25% の層で有向時間ベクトル光円錐（`v2.3`）＋レジスタ 2 段 Top-K により 1M 検索をビット厳密（$\alpha=1.0$）または Pareto（$\alpha=0.3$）で高速化 |
| **Stage C: 動的チャンク階層化 & 回転 KV** | [H-Net](https://arxiv.org/abs/2507.07955) / [H-Net++](https://arxiv.org/abs/2508.05628) + [SAW-INT4](https://arxiv.org/html/2604.19157v1) + [RoCoKV](https://arxiv.org/html/2611.25433v1) | Layer 3 `fwht_orthogonal_inner_product` + L1/L2 階層クラスタ | 固定 $C_1=C_2=4$ を廃し意味境界で L1 クラスタを形成（クラスタ半径 $R_1$ を最小化し光円錐枝刈り率を最大化）。KV は融合レジスタ FWHT + INT4 Paged で 4× 圧縮・CUDA Graph 完全固定 |

## 3. 1M トークンメモリ・帯域バジェット（コンシューマ 2 GPU: RTX 5060 Ti 16GB + RTX 3080 10GB + 48GB DDR4）
1. **75% GDN リニア層**: KV キャッシュ $O(1)$（コンテキスト長に非依存）。
2. **25% QSA スパース層（例: 40 層中 10 層、$H_{\text{kv}}=8, D=128$）**:
   - FP16 生 KV（1M トークン）: $10 \times 2 \times 10^6 \times 8 \times 128 \times 2\text{ B} \approx 40.96\text{ GB}$（VRAM 超過、DDR4 ギリギリ）。
   - **SAW-INT4 融合回転 KV（1M トークン）**: 128 次元 = 64 B パック + 8 B スケール（4 half）= **72 B/vec**（FP16 比 **3.56× 圧縮**）→ $10 \times 2 \times 10^6 \times 8 \times 72\text{ B} \approx \mathbf{11.52\text{ GB}}$（ホストピン止め RAM に余裕で常駐、または 2 GPU 分散でほぼ VRAM 収容可能）。
   - **L1 光円錐メタデータ（1M トークン = 262,144 ブロック = 16,384 L1 グループ）**: 中心ベクトル $c_1$（FP32）+ 半径 $R_1$ + ノルム = $16{,}384 \times 528\text{ B} \approx \mathbf{8.65\text{ MB/層}}$（10 層合計 **86.5 MB** → 100% VRAM 常駐）。
3. **クロスオーバー制御（`v2.2` Strong Dense 実測の直接反映）**:
   - **$\le 131\text{K}$〜$262\text{K}$ VRAM 常駐領域**: `v2.3` Stage 0 自動バイパスで **Strong Dense**（`0.097–0.139 ms`）へディスパッチし劣化ゼロ。
   - **$1\text{M}$ または PCIe オフロード領域（実測 `2.9 GB/s`）**: L0 キーをホストピン止めメモリへ置き、VRAM 常駐の L1 メタデータ（86.5 MB）上で Tier 0（ゼロ中心読込等方）→ Tier 1（Layer 8 有向時間ベクトル）→ Tier 2（空間球）を評価。枝刈りされた L1 グループは **PCIe トランザクション 0 バイト** となるため、PCIe 帯域律速を劇的に突破する。

## 4. 学習・変換プロトコル（4 ステップ）
1. **Step 1（層配置決定）**: [Mechanics of Long-Context Hybrid Models](https://arxiv.org/html/2610.10114v1) に従い、検索ヘッド（Induction / Retrieval Head）スコア上位 25% 層を QSA 層として保持し、残り 75% 層を GDN 変換対象に指定。
2. **Step 2（RADLADS 蒸留変換）**: 対象 75% 層を GDN へ置換し、出力特徴整合（Layer-wise MSE）→ 短コンテキスト KL 蒸留（350–700M トークン）。
3. **Step 3（H-Net 境界ルーティング + 長文適応）**: QSA 層の L1 クラスタ境界を動的チャンク（またはコサイン類似度オンライン分割）で形成し、長文（32K→131K→1M）の RoPE / 位置外挿微調整を実施。
4. **Step 4（SAW-INT4 + CUDA Graph デプロイ）**: `hp_saw_int4_kv_rot.cuh` と `hp_lightcone_qsa_decode_v2_3.cuh` を Strata の `qsa_select.cu` / `qsa_decode_attn.cu` へ統合し、単一 CUDA Graph として固定（`STRATA_KV_ROT=1` の冷間 2.5 tok/s と毎ステップ同期を構造的に根絶）。
