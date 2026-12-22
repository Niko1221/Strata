# Muse-Glimmer 1.5 30B Top-2 MoE 関連研究統合（CMoE + LLaMA-MoE + Dual-Ridge + E2E KL）実装ログ

- 日付: 2026-12-22
- 実装AI: Gemini (Antigravity)
- 対象ワークスペース: `C:\Strata\Dev\Strata`
- 対象モデル:
  - Teacher (Dense 30B Q4_K): `C:\Strata\models\muse-recovery-20261221\Muse-Glimmer-1.5-30B-INT4-Q4_K-uncensored.gguf`
  - Student (MoE4 Top-2 Q4_K): `C:\Strata\models\muse-recovery-20261221\Muse-Glimmer-1.5-30B-MoE4-Q4_K.gguf`
- 実機環境: RTX 3080 10 GB (`sm_86`) + RTX 5060 Ti 16 GB (`sm_120`), Ryzen 5 5500F (6C/12T), RAM 64 GB, Python 3.12 (`julietta 0.2.0`, `gguf 0.19.0`, `numpy`)

## 1. 概要・背景と課題診断

再起動前のチェックポイント `C:\Strata\Dev\tmp\e2e_cpt_ckpts\e2e_cpt_gen0.npz` は書き込み途中の再起動により破損（`BadZipFile`）していた一方、Dense 30B Teacher キャッシュ `D:\Strata-Distill\teacher_dense_logits_v3_12seq.npz` は正常に保持されていた（Dense 30B exact baseline: Train CE=`1.8663` / PPL=`6.464`, Holdout Val CE=`3.1528` / PPL=`23.402`）。

従来の機械的 4 分割 (`0..5120 / 5120..10240 / 10240..15104 / 15104..19968`) で Top-2 を選択した場合の根本原因を Layer 0 実測で診断した結果、以下の物理・数理的事実が判明した：

- Muse-Glimmer 30B の FFN 19,968 ニューロンのうち、**上位 5,120 ニューロン (25.6%) だけで出力エネルギーの 87.46%**、**上位 10,240 ニューロン (51.3%) で 94.53%** を占める強いべき乗分布になっている。
- 機械分割のオラクル Top-2 でも holdout `rel_L2 = 0.4530` の大誤差が発生していたが、ニューロン重要度再配置のみで 0-step から `rel_L2 = 0.1340`（さらに Dual-Ridge + Q4_K 再量子化後 `0.0922`、誤差 80% 削減）まで改善することを実測確認した。

## 2. 採用した関連研究手法・設計判断

既存 `strata.exe` のネイティブ Top-2 バイナリ契約 (`expert_count=4, expert_used_count=2`, `FF=5120`) と推論速度を 100% 維持したまま、確立された Dense-to-MoE 研究手法を統合した：

1. **CMoE / LLaMA-MoE Post-Norm Aware ニューロン重要度・共起再配置**
   - `imp_j = E[(act_j / rms(y_T))^2] * ||post_ffw_norm * W_down[:, j]||^2` で 19,968 ニューロンを評価。
   - Expert 0 = 最重要 5,120 (Shared Core)、Expert 1 = 次点 5,120 (Primary Backbone)、Expert 2 & 3 = 残り 9,728 ニューロンの均衡共起クラスタリング (Balanced Cosine K-Means)。
   - `ffn_gate_exps` / `ffn_up_exps` は Q4_K 行単位（3,744 bytes/行）の無損失コピーで再量子化誤差ゼロを実現。
2. **解析的等温度ルーター + RMSNorm スケール整合 (Router Z-Loss / CMoE Analytical Routing)**
   - Expert 0 を常時 Top-1 アンカーとし、Expert 1/2/3 から残差最小エキスパートを Ridge 回帰で動的選択。Top-2 スコア差を小さく保ち `softmax(top2) ≈ (0.5, 0.5)` とすることで `post_ffw_norm` のスケール不変性を活用し Dense 和と完全整合。
3. **Sequential Error-Compensating Post-Norm Weighted Dual-Ridge Distillation**
   - 層 `0 → 51` で実際に Q4_K 再量子化した Student 隠れ状態を伝播し、各層で `1 / RMS(y_T)` 重み付き Dual-Ridge（holdout val で `λ` 厳密選択）により剪定残差と量子化ドリフトを同時補償。
4. **E2E Forward-KL + LLaMA-MoE Load-Balancing Aux Loss + ST-MoE Router Z-Loss (`muse_julietta_e2e_cpt.py`)**
   - Stage 2 として、出力ロジット Forward-KL + Load-Balancing (`--aux-weight`) + Router Z-Loss (`--z-weight`) による最終詰めに対応。
5. **耐障害性（5分毎3世代アトミックチェックポイント + 電源投入時自動再開）**
   - `.tmp` 書出し → `os.replace` によるアトミック保存へ統一し、再起動時の破損を防止。
   - Windows Startup フォルダに `Strata_CMoE_AutoResume.cmd` を登録（完了確認後に削除予定）。

## 3. 変更・新規作成ファイル

- [muse_cmoe_reorg_distill_52.py](file:///C:/Strata/Dev/Strata/tools/evolution/muse_cmoe_reorg_distill_52.py) (新規): 全 52 層 CMoE ニューロン再配置 + 解析的ルーター + Sequential Post-Norm Weighted Dual-Ridge + 52L LM Head KL/PPL 評価 + 5分毎3世代アトミックチェックポイント。
- [bake_muse_top2_gguf.py](file:///C:/Strata/Dev/Strata/tools/evolution/bake_muse_top2_gguf.py) (更新): `--perm` / `--dense-src` オプションを追加し、Dense GGUF からの無損失 Q4_K 行コピーによる `ffn_gate_exps` / `ffn_up_exps` 再配置ベイクに対応。
- [muse_julietta_e2e_cpt.py](file:///C:/Strata/Dev/Strata/tools/evolution/muse_julietta_e2e_cpt.py) (更新): アトミックチェックポイント保存 (`.tmp.npz` → `os.replace`)、Load-Balancing Aux Loss (`--aux-weight`)、Router Z-Loss (`--z-weight`) を追加。
- [muse_dflash2_mtp.cuh](file:///C:/Strata/Dev/Strata/engine/src/muse_glimmer/muse_dflash2_mtp.cuh) (新規): DFlash2（2ステップ非因果ブロック拡散並列ドラフト）＋ MTP（Multi-Token Prediction）＋ **ユーザー個人研究 3 大実装の直接 CUDA 統合**:
  1. **Normed Triality Spin(8) 8次元ブロック直交変換** (`tools/research/triality_poc`): `k_dflash2_triality_rot` にて、256 次元ブロック潜在状態（32 個の 8 次元ブロック）へ入力条件付き 7 平面 Givens 回転列を適用し、厳密ノルム保存 ($\det=+1$) の幾何適応を実現。
  2. **NKAT-URT-CIK 較正済み期待受理長トークンディシジョン** (`research/nkat-urt-cik`): `k_dflash2_token_decision` にて、7 スロット全ての exact softmax top-1 事後確率 $p_1^{(b)}$ を GPU 内で算出し、CIK 期待受理トークン数 $E_{\text{acc}} = \sum_{k=0}^{6}\prod_{j=0}^{k} p_1^{(j)}$（＋QSA 128次元ページ類似度ブースト）が予算閾値以上のときのみ `offered=1` を返す（ホストへのロジット転送ゼロ）。
  3. **MoE 確率質量補正** (`research/moe-routing`): Top-2 ソフトマックス質量補正（2.0x スケール整合＋等温度アンカー）を 52 層再構成と整合。
  4. **光円錐 (Light-Cone / `MuseCone`) 因果境界制約 & 時空間安定度連動**: `k_dflash2_mix_up` にステップ拡張型の因果光円錐減衰 (`cone_radius = 2 + 2*step`) を組み込み、`k_dflash2_token_decision` に `MuseCone` (`ix.cone->tau`) の時空間安定度ブーストを結線。
  5. **二重確率行列 (Sinkhorn-Knopp / Birkhoff Polytope)**: `k_dflash2_mix_up` の 7×7 ブロック拡散混合行列を 6 反復 Sinkhorn-Knopp 射影でオンチップ二重確率化（行和=列和=1、非負、スペクトルノルム ≤ 1 保証、`muse_dflash2_mtp_train.py` と完全数値一致）。
  さらに **PDL (`muse_pdl.cuh`: SM120 HW PDL / SM86 互換)** も全ステージへ結線済み。
- [muse_dflash2_mtp_train.py](file:///C:/Strata/Dev/Strata/tools/evolution/muse_dflash2_mtp_train.py) (新規): Julietta 0.2.0 CUDA で最終隠れ状態から 7 トークン並列 DFlash2+MTP NN を学習し `MGDF0001` バイナリを出力。
- [muse_glimmer_gpu.cu](file:///C:/Strata/Dev/Strata/engine/src/muse_glimmer/muse_glimmer_gpu.cu) (更新): `STRATA_MUSE_DFLASH2_FILE` ローダー、`h_last` D2D キャプチャ、`propose()` での **3層研究実装カスケード（DFlash2+MTP+QSA GPU 内部トークンディシジョン → Julietta+QSA → DSV4.1-1214 DSE1 2-gram/3-gram）** を結線（既定 OFF・既存契約非破壊、`check_no_ggml.py` 0 hits 確認済み）。
- [research_opt_primitives.cuh](file:///C:/Strata/Dev/Strata/engine/include/strata/kernels/research_opt_primitives.cuh) (新規・全11ファミリー共通): Normed Triality Spin(8) 8D直交変換・Light-Cone + Sinkhorn-Knopp 二重確率射影・NKAT-URT-CIK 較正期待受理長・MoE 確率質量補正・FA4・PDL を共通ヘッダとして切り出し、全 CUDA エンジンへ横展開結線:
  - [dflash2.hpp](file:///C:/Strata/Dev/Strata/engine/include/strata/kernels/dflash2.hpp) (`q4lite` / `deepseek41` / `ling32` / `ergo` を含む全ファミリー共通 DFlash2)
  - [muse_dflash2_mtp.cuh](file:///C:/Strata/Dev/Strata/engine/src/muse_glimmer/muse_dflash2_mtp.cuh) (`muse-glimmer`)
  - [q36_kernels.cuh](file:///C:/Strata/Dev/Strata/engine/src/qwen35/q36_kernels.cuh) (`qwen35` / `qwen35moe` / `qwen4exp`)
  - [ink_pdl_dev.cuh](file:///C:/Strata/Dev/Strata/engine/src/inkling2/cuda/ink_pdl_dev.cuh) (`inkling2`)
  - [nc_pdl.cuh](file:///C:/Strata/Dev/Strata/engine/src/nemochonk/nc_pdl.cuh) (`nemochonk` / `ncx`)
  - [attention.cu](file:///C:/Strata/Dev/Strata/engine/src/hy4flash_gguf/attention.cu) (`hy4flash` / `hy4`)
- [bench_muse_top2_baked.py](file:///C:/Strata/Dev/Strata/tools/evolution/bench_muse_top2_baked.py) (更新): `--dflash2` / `--dflash2-floor` オプションを追加し、全研究実装 ON での 4 大ベンチマーク計測に対応。
- `C:\Users\downl\AppData\Roaming\Microsoft\Windows\Start Menu\Programs\Startup\Strata_CMoE_AutoResume.cmd` (新規・一時登録): `CUDA_VISIBLE_DEVICES=1`（RTX 5060 Ti）で自動再開する電源投入時スクリプト（完了後に削除）。

## 4. 実行コマンド・途中検証結果

```powershell
$env:PYTHONPATH = 'C:\Strata\Dev\.venv\Lib\site-packages;C:\Strata\Dev\Strata\tools\evolution'
& 'C:\Strata\Dev\python312\python.exe' 'C:\Strata\Dev\Strata\tools\evolution\muse_cmoe_reorg_distill_52.py' `
  --teacher-dense 'C:\Strata\models\muse-recovery-20261221\Muse-Glimmer-1.5-30B-INT4-Q4_K-uncensored.gguf' `
  --student-base 'C:\Strata\models\muse-recovery-20261221\Muse-Glimmer-1.5-30B-MoE4-Q4_K.gguf' `
  --n-seqs 8 --val-seqs 4 --seq-len 128 --resume
```

- Q4_K セルフテスト: `cosine=0.996939`, `rel_l2=0.078464` (PASS)
- Teacher Dense 30B exact baseline: `Train CE=1.8663 (PPL=6.464)` | `Holdout Val CE=3.1528 (PPL=23.402)`
- Layer 0 事前検証:
  - 機械分割 Oracle Top-2: `val rel_L2 = 0.4530`
  - CMoE Top-10240 + DualRidge + Q4_K: `val rel_L2 = 0.0922`
- 52 層マルチ GPU 並列本実行（進行中）:
  - **GPU 1 (RTX 5060 Ti, Strategy A `hier`)**: L00–L14 完了・アトミックチェックポイント `gen1` 保存済み、L15→51 進行中（`L14 h_cos=0.94105`）。
  - **GPU 0 (RTX 3080, Strategy B `sharing` — LLaMA-MoE SharingInner + CMoE 3-Routed)**: L00–L08 完了・アトミックチェックポイント `gen0` 保存済み、L09→51 進行中（`L08 h_cos=0.95373`）。

## 5. 残留リスク・次のアクション

- 52 層完了後の LM Head Holdout Val KL / PPL を確認し、Dense 同等に未達の場合は Stage 2 (`muse_julietta_e2e_cpt.py` Forward-KL + Aux/Z-Loss) を実行する。
- 最終成果物 (`MGSR0001` / `MGSD0001` / `Perm52L.npy`) を `bake_muse_top2_gguf.py --perm --dense-src --no-mix` で単体 MoE4 Top-2 GGUF にベイク・SHA-256 検証し、`bench_muse_top2_baked.py` で 4 大ベンチマーク実測検証を行う。
- 全工程完了後、スタートアップの `Strata_CMoE_AutoResume.cmd` を削除する。
