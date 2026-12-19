# HyperPhoton v2.3 & Strata v0.11.10b: 形式検証・実機ベンチマーク統合レポート
*(論文ドラフト / PR #8925 追記・富士通向け続報 兼用版 — 2026-12-09)*

## 1. 要旨（Abstract）
長コンテキスト推論におけるスパースアテンション選択（QSA）と回転量子化 KV キャッシュ（`STRATA_KV_ROT=1`）について、**(1) Lean 4 による第一原理からの機械検証（`HyperPhotonTheory_v30.lean`、エラー 0・警告 0）**、**(2) Apples-to-Apples の Strong Dense ベースラインに対する実機 GPU 検証（RTX 5060 Ti 16GB / RTX 3080 10GB）**、および **(3) `v2-AD trunk40` 131K/262K における回転 KV の 2 層減速構造の定量化と融合カーネル設計（`v2.3` + `SAW-INT4`）** を報告する。

特に、従来の未最適化ベースラインに対する見かけの 2.1×–2.6× 高速化が、ベースライン側の `float4` 結合読込＋2 段マルチブロック Top-K 最適化（Strong Dense）により **131K VRAM 常駐領域では逆転する（Strong Dense 0.097–0.139 ms vs 光円錐 0.145–0.223 ms、対応あり $t$ 検定 $p < 0.001$）** という重要な反証実測を正直に報告し、光円錐 Zero-Read 枝刈りの物理的クロスオーバー領域（1M+ VRAM・PCIe オフロード `2.9 GB/s`・CPU）と、Layer 8 有向時間ベクトル光円錐（`v2.3`）および融合回転 KV（`SAW-INT4`）による次段階の実装解を提示する。

---

## 2. Lean 4 機械検証結果（`HyperPhotonTheory_v30.lean`）
- **検証環境**: Lean 4.36.0（`@Taile4f666` ローカル実機）、純粋 Core `Init` のみ（Mathlib 依存ゼロ、`sorry` ゼロ、グローバル `axiom` ゼロ）。
- **検証結果**: **0 errors / 0 warnings**（3,851 行 / 206,073 bytes / SHA-256: `cf974eb8bea469ceb68970d283947bd93c5483d2de21e2962c33881b523b7a00`）。
- **Layer 8（有向時間ベクトル光円錐 × リニア GDN × 厳密スパース QSA）の主要定理**:
  1. `time_vector_dot_decomp`: 時間ベクトル $v_h = q_{\text{curr},h} - q_{\text{prev},h}$ に対する恒等分解 $\langle q_{\text{curr},h}, k \rangle = \langle q_{\text{prev},h}, k \rangle + \langle v_h, c \rangle + \langle v_h, k - c \rangle$。
  2. `reluInt_subadd_signed` および **反例 1** `reluInt_signed_drop_counterexample`: $\operatorname{ReLU}(a+b) - \operatorname{ReLU}(a) \le \operatorname{ReLU}(b)$ を証明し、右辺の $\operatorname{ReLU}$ 外殻を落とした不等式が $(a, b)=(0, -1)$ で偽となる論理飛躍を形式的に防止。
  3. `directional_time_vector_multihead_bound` & `directional_time_vector_lightcone_pruning_sound`: FP32 丸め誤差＋FTZ 床 $\eta$＋非有限値 fail-open（`canPrune(.nonFinite) = false`）を含む Zero-Read 枝刈り健全性。
  4. **反例 2** `isotropic_vs_directional_time_vector_counterexample`: 等方光円錐（`v26`）が枝刈り不能（`canPrune = false`）な逆向き時間ベクトルに対し、有向時間ベクトル光円錐（`v27`–`v30`）が厳密に枝刈り可能（`canPrune = true`）であることを構成的に証明。
  5. `spacetime_gdn_qsa_autoregressive_exactness`: $T$ ステップ自己回帰 × $L$ 層ハイブリッド（GDN リニア + QSA スパース）軌道のビット単位厳密一致。
  6. `directional_time_vector_lightcone_witness`: 非ゼロ半径 $R^2 = 1$・FP32 誤差・FTZ 床を含む非空統合証人。

## 3. 実機ベンチマーク結果の厳正な総括（`v2.1` → `v2.2` Strong Dense & `STRATA_KV_ROT=1`）

### 3.1 光円錐 QSA（131K トークン = 32,768 ブロック、VRAM 常駐、$n=5$ A/B/A+B）
| GPU（アーキテクチャ / L2） | 旧 Dense（単一ブロック Top-K） | **Strong Dense**（`float4` + 2 段 Top-K） | Light-Cone `v2.2`（$\alpha=0.3$） | 厳密一致（$\alpha=1.0$） |
| :--- | :---: | :---: | :---: | :---: |
| RTX 3080 10GB (`sm_86`, 5 MB L2) | ~0.55–0.90 ms (`v2.1` 比 1.55–2.62×) | **0.139 ± 0.005 ms** | 0.223 ± 0.002 ms ($p < 0.001$) | `Recall@64 = 100.00%`, `Exact = 16/16` |
| RTX 5060 Ti 16GB (`sm_120`, 32 MB L2) | ~0.30–0.45 ms (`v2.1` 比 1.39–2.10×) | **0.097 ± 0.012 ms** | 0.145 ± 0.014 ms ($p < 0.001$) | `Recall@64 = 100.00%`, `Exact = 16/16` |

**結論**: 131K キー（16 MiB）が L2 / HBM に完全常駐する領域では、Strong Dense が圧倒的に高速であり、光円錐の優位性は **1M+ トークン、PCIe ホストオフロード（実測 `2.9 GB/s`）、NVMe、または CPU（`v11.1` 実測 1.54×–3.12×）** に存在する。`v2.3` では Stage 0 にレジーム別自動バイパス（VRAM クロスオーバー未満は Strong Dense へ直送、PCIe/1M+ で有向時間ベクトル光円錐を起動）を実装した。

### 3.2 `v2-AD trunk40` 131K/262K & `STRATA_KV_ROT=1` 2 層減速構造（PR #8925 記録済）
- **262K 標準スイート**: 本ハードウェア初の `Status: COMPLETE`（適合）を達成（`main = 14056fcbf`, `v0.11.10b`）。
- **`STRATA_KV_ROT=1`（FWHT256 + INT8 KV）**:
  - 過渡期（冷間 R1）: **2.5 tok/s**（TTFT 44.6s、ベースライン 73.4 tok/s の 1/29）→ R2–R3 **5.1 tok/s**。
  - 定常期（R4–R5）: **48.3 / 52.3 tok/s**（ベースライン比 **約 30% オーバーヘッド**）。
  - 検索精度（needle R1 観測）: 回転 KV 下で針を正確に回収（prefill `210.7 tok/s`）。
- **解消策（`hp_saw_int4_kv_rot.cuh`）**: レジスタ内インワープ FWHT-128/256 + INT4 パック融合と、デコード時 $Q$ のみの $O(1)$ 回転・回転空間での $V$ 累積＋最終 1 回逆回転により、中間 HBM 往復・適応冷間状態・ホスト同期を完全排除し、CUDA Graph 100% 捕捉可能とした。

## 4. PR #8925 追記・富士通向け続報用サマリ（コピー＆ペースト用）
> **Update (2026-12-09)**:
> 1. **Formal Verification (`HyperPhotonTheory_v30.lean`)**: Achieved **0 errors / 0 warnings** on Lean 4.36.0 (pure `Init`, zero `sorry`, zero `axiom`) including Layer 8 Directional Time-Vector Light-Cone soundness, 2 explicit anti-counterexamples, and $T \times L$ hybrid GDN+QSA autoregressive exactness.
> 2. **Apples-to-Apples Strong Dense Audit (`v2.2`)**: Upgrading the dense baseline to warp-coalesced `float4` + 2-stage register Top-K dropped 131K VRAM-resident dense latency to **0.139 ms** (RTX 3080) / **0.097 ms** (RTX 5060 Ti), outperforming L2/VRAM-resident Light-Cone (`0.223 ms` / `0.145 ms`, $p<0.001$) while preserving `Recall@64 = 100.00%` (`Exact = 16/16`). Accordingly, `v2.3` introduces regime-aware Stage 0 bypass so VRAM-resident $\le 262\text{K}$ dispatches to Strong Dense with zero regression, while PCIe-offload (`2.9 GB/s`) and 1M+ contexts engage Layer 8 Directional Time-Vector Zero-Read pruning.
> 3. **Fused Rotated KV (`SAW-INT4`)**: To eliminate the measured two-layer `STRATA_KV_ROT=1` overhead (cold R1 `2.5 tok/s` $\to$ steady R4–R5 `48.3–52.3 tok/s` vs `73.4 tok/s`), we provide `hp_saw_int4_kv_rot.cuh` performing register-level in-warp FWHT + INT4 quantization with $O(1)$ decode query rotation and full CUDA-Graph capture.
