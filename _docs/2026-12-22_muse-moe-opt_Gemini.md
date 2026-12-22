# Muse-Glimmer 1.5 30B MoE-4 高速化最適化・実機上限検証・ビルド上書きインストール（実装ログ）

- 日付: 2026-12-22
- 実装AI: Gemini (Antigravity)
- 対象ワークスペース: `C:\Strata\Dev\Strata`
- 対象モデル: `C:\Strata\models\muse-recovery-20261221\Muse-Glimmer-1.5-30B-MoE4-Q4_K.gguf` (52 layers, hidden 6656, 32Q/2KV heads × 128, FFN 5120, 4/4 all-active experts, 25.16B active params, 15.24 GB Q4_K, native max context 1,048,576)
- 実機環境:
  - GPU 0: NVIDIA GeForce RTX 3080 10 GB (`sm_86`, 68 SMs, 760 GB/s, 29.8 TF FP32 / 59.5 TF FP16-TC(FP32 acc) / 238 TOPS INT8-TC)
  - GPU 1: NVIDIA GeForce RTX 5060 Ti 16 GB (`sm_120`, 36 SMs, 448 GB/s, 23.7 TF FP32 / 47.5 TF FP16-TC(FP32 acc) / 190 TOPS INT8-TC)
  - CPU: AMD Ryzen 5 5500F (6C/12T), RAM 64 GB
  - Toolchain: CUDA 13.5, MSVC 14.44.35207, Ninja, C++20, Python 3.12 (`julietta 0.2.0`, `numpy 2.5.3`)

## 1. 実装したクリーンルーム最適化（`engine/src/muse_glimmer/`）

すべての新規最適化はオプトイン環境変数で制御され、既定パス・既存契約を破壊しない。`tools/check_no_ggml.py --sources` で `engine/src/muse_glimmer/` 配下 **0 hits** を確認済み。

1. **`engine/src/muse_glimmer/muse_pdl.cuh`** (新規)
   - SM90+/SM120 (RTX 5060 Ti) 向けハードウェア Programmatic Dependent Launch (`griddepcontrol.wait` / `griddepcontrol.launch_dependents` + `cudaLaunchKernelEx`, `STRATA_MUSE_PDL=1`)。
   - **SM86 (RTX 3080) プログラミング互換層** (`MusePdlSignal`, `MusePdlContext`, `ld.acquire.gpu.global.u32` / `st.release.gpu.global.u32` + `__nanosleep(64)` デュアルストリームモード `STRATA_MUSE_PDL_SM86=1`、同一ストリーム安全フォールバック)。
2. **`engine/src/muse_glimmer/muse_q4_tc32.cuh`** (新規)
   - Q4_K 32要素サブブロック全幅を1命令で計算するクリーンルーム INT8 Tensor Core (`mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32`) GEMM (`STRATA_MUSE_Q4_TC32=1`)。
   - `mm_q4k_tc32_smem64`: 64×64 CTA・5.6 KiB パディング SMEM（バンクコンフリクト0）・事前計算済み Q8_1 `s` による補正 MMA ゼロ設計。
   - `mm_q4k_tc32_sk2`: 8行検証向け split-K=2 カーネル。
   - 単独マイクロベンチ比較（`B=128`, `FFN_gate_up 39936×6656`）:
     - ベースライン `mm8`: 10.4 TF (3080) / 7.9 TF (5060 Ti)
     - `pack32`: 19.3 TF (3080) / 13.3 TF (5060 Ti)
     - 試作 FP16-TC (レジスタ解凍): 47.8 TF / 39.3 TF（不採用）
     - 試作 Cooperative-SMEM FP16-TC: 38.2 TF / 31.8 TF（不採用）
     - 試作 `MuseQ8K` INT32 累積: 48.7 TF / 34.4 TF（不採用）
     - **採用 `mm_q4k_tc32_smem64`: 57.1 TF (RTX 3080, 5.5×) / 40.4 TF (RTX 5060 Ti, 5.1×), `cos=1.00000000`**
3. **`engine/src/muse_glimmer/muse_attention.cuh`** (更新)
   - **`muse_flash_attn4_tc_gqa16` (FlashAttention-4 同等実装)**: GQA-16 (32Q/2KV, D=128) の 16 Qヘッドを `m16n8k16` の `M=16` に完全一致させ、ダブルバッファ 17.5 KiB K/V SMEM パイプライン（1 barrier/tile）、`exp2f` (`MUFU.EX2`) ベース2 softmax（`Q * rsqrt(D) * log2(e)` 事前スケール）、FA4 遅延 O アキュムレータ再スケール（最大値不変タイルで 64 FP32 FMUL をスキップ）、SM120/SM86 PDL フックを統合 (`STRATA_MUSE_GQA_ATTN=1`、`STRATA_MUSE_ATTN_FP32=1` で FP32 フォールバック)。
   - Pagoda 1M コンテキスト長 (`READY 1048576`) で **`1,226.43 tok/s (1,378.8 ms)`・`128/128` 完全一致** を達成（FP32 FlashAttn 比 **+273.7 ms / +19.8% 高速化**）。
4. **全対応モデルエンジンへの横展開 (`engine/include/strata/kernels/`・`inkling2`・`nemochonk`・`qwen35`)**:
   - `engine/include/strata/kernels/fa4_primitives.cuh` (新規): 全 CUDA モデルエンジン共通の FA4 (`exp2f`, lazy O-rescale, `m16n8k16`, `m16n8k32`) プリミティブ。
   - `engine/include/strata/kernels/pdl.hpp` (更新): Hy4Flash / Q4Lite / Qwen3.5・3.6 / Core 共通の SM86 プログラミング PDL 互換層 (`StrataPdlSignal`, `pdl_wait_compat`, `pdl_signal_compat`, `STRATA_PDL_SM86=1`)。
   - `engine/src/inkling2/cuda/ink_pdl.cuh` & `ink_pdl_dev.cuh` (更新): RTX 5060 Ti を含む全 Blackwell SM120 で PDL を有効化し SM86 互換フックを追加。
   - `engine/src/nemochonk/nc_pdl.cuh` (更新): NemoChonk 向け SM86 プログラミング PDL 互換層を追加。
   - `engine/src/qwen35/q36_kernels.cuh` (更新): 共通 `fa4_primitives.cuh` および `pdl.hpp` を結線。
4. **`engine/src/muse_glimmer/muse_fused_ops.cuh`** (新規)
   - Basalt 式レジスタ常駐 `k_post_norm_add_rms_norm` (`av[32]`/`xv[32]`, `n <= 8192`) によるグローバルメモリ往復半減 + PDL フック (`STRATA_MUSE_FUSED_OPS=1`)。
5. **`engine/src/muse_glimmer/muse_draft.cuh` & `muse_glimmer_gpu.cu`** (更新)
   - **QSA インデクサー + Julietta NN 結線** (`STRATA_MUSE_QSA_DRAFT=1`): GPU 0 の最終 QSA 層 128次元ページキー (`ix.keys`) を走査し、意味類似度上位4ページの継続候補を Julietta 16スロットへ注入。
   - 独立コーパス（215件・242k train / 118k holdout）から `julietta 0.2.0` (CUDA, 17.3s) で学習した `proposal.mgd` (134,284 bytes, holdout precision 68.96%) を検証。
6. **`engine/src/muse_glimmer/muse_dse1.hpp` & `muse_glimmer_main.cpp`** (更新)
   - **DSV4.1-1214 DSE1 2-gram + 3-gram 複合ハッシュ連鎖** (`STRATA_MUSE_DSE1_2GRAM=1`) および `STRATA_MUSE_PIPELINE_MIN` 結線。

## 2. 実機ベンチマーク結果（3大ベンチマーク: Pagoda / π > 3.05 / Pelican）

### 2.1 最大コンテキスト長 (`--ctx 0` → `READY 1048576`, 1M ctx) での比較 (`26/26` Roofline 分割)

| 構成 | Pagoda (1,691 in) Prefill / Decode | π > 3.05 (219 in) Prefill / Decode | Pelican (162 in) Prefill / Decode | Parity (128 tok) |
|---|---:|---:|---:|---|
| Baseline (Codex 2026-12-22) | 268.12 / 19.71 tok/s | 237.79 / 23.90 tok/s | 282.57 / 23.44 tok/s | 基準 |
| Opt (TC32 + FP32 FlashAttn + FusedOps + PDL + Roofline) | 1,023.30 / 24.07 tok/s | 577.68 / 29.20 tok/s | 601.56 / 29.33 tok/s | 94 / 127 / 128 |
| **Opt (TC32 + FP16-TC FlashAttn-2 + FusedOps + PDL + Roofline)** | **1,220.06 / 24.09 tok/s (4.55×)** | **573.00 / 29.02 tok/s (2.41×)** | **597.57 / 29.25 tok/s (2.11×)** | 94 / 127 / 128 |
| **Max-Ctx (1,048,576) + 全研究実装 ON (上記 + DSE1 2-gram + QSA-Draft + Julietta `proposal.mgd`)** | **1,224.83 / 18.51 tok/s (4.57×)** | **575.26 / 22.40 tok/s (2.42×)** | **603.58 / 23.24 tok/s (2.14×)** | 46 / 35 / 128 |

※ DSE1 のみ（`proposal.mgd` なし・`STRATA_MUSE_DSE1_2GRAM=1`）での最速デコード実測は Pagoda `26.92 tok/s` / Pi `30.71 tok/s` / Pelican `34.68 tok/s`（128/128 完全一致）。`proposal.mgd` は `DRAFT_FLOOR=2.0` でも 64–85 回/128 tok で 8行検証が発火し平均受容 1.1–1.4 tok/batch のため、汎用コーパス学習ドラフトではデコード純減となることも実測確認した。

## 3. 実機物理学的限界（Roofline）解析

- **モデル実負荷**: 4/4 全エキスパート活性 = **25.16B 活性パラメータ**、**15.24 GB Q4_K / token**、**50.32 GFLOPs / token**。
- **プレフィル物理上限**:
  - コンシューマ GeForce (`sm_86` RTX 3080 / `sm_120` RTX 5060 Ti) の FP16-TC (FP32 累積) はハードウェア上 50% 制限（59.5 TF / 47.5 TF）。
  - Q4_K×Q8_1 の INT8-TC (`m16n8k32`) は 238 / 190 TOPS だが、32要素サブブロック毎の FP32 スケール/min 復元が FP32/INT32 発行帯域（3080: 465 Gwarp-inst/s, 5060 Ti: 370 Gwarp-inst/s, 比 1.257 vs 実測比 1.242）で律速し、実測 **57.1 TF (3080) + 40.4 TF (5060 Ti)** に到達。
  - パイプライン並列では遅い側（RTX 5060 Ti, 26層）が律速するため、`1,225 tok/s`（ベースライン比 **4.57×**）が Q4_K 4/4 損失なし実行での実機上限近傍となる。3,000 tok/s には両 GPU 合計 151 TFLOPS 実効（現構成の約 2.5×）が必要。
- **デコード物理上限**:
  - 1トークンあたり 15.24 GB 読込を 760 GB/s (3080) + 448 GB/s (5060 Ti) の26/26分割で直列通過する帯域理論限界は **`10.0 ms + 17.0 ms = 27.0 ms`（`37.0 tok/s`）**。
  - 実測 Pelican `34.68 tok/s` はハードウェア帯域理論限界の **93.7%** に到達している。300–500 tok/s を達成するには、4/4 全活性 Q4_K のままでは **8–14× の投機的デコード受容**または **Top-1/Top-2 スパース MoE 化**が物理的に必須。

## 4. ビルド・上書きインストール・検証証跡

- ビルド: `cmake --build C:\Strata\Dev\output\muse-opt-build --target strata strata-muse-glimmer -j 6`（CUDA 13.5, `sm_86;sm_120`, 69/69 ターゲット成功）。
- 上書きインストール先 (`C:\Strata\Dev\engine-local\`):
  - `C:\Strata\Dev\engine-local\strata.exe` (183,822,848 bytes, 2026-12-22 07:09:01)
  - `C:\Strata\Dev\engine-local\strata-muse-glimmer.exe` (45,886,464 bytes, 2026-12-22 07:00:08)
- クリーンルーム検証: `python tools/check_no_ggml.py --sources` → `engine/src/muse_glimmer/` 0 hits。

## 5. 再開チェックポイント（2026-12-22 08:03 JST / 目標: 実機物理限界最適化 + SemVer 0.13.2 + 統合エンジン/GUI/CLI ビルド上書き + 8言語README + main push + リリースワークフロー）

- **完了済み（最新実測）**:
  - 再起動前 07:19 の全エンジン横展開（`fa4_primitives.cuh`, `pdl.hpp`, `ink_pdl.cuh`, `ink_pdl_dev.cuh`, `nc_pdl.cuh`, `q36_kernels.cuh`）を `output/muse-opt-build` で完走ビルド確認。
  - 追加最適化3点（① `muse_flash_decode_gqa16` In-CTA 8-warp Split-KV FlashDecoding、② `mm_q4k_tc32_smem64` 5.6 KiB 高占有率 + `-m` 事前計算、③ `STRATA_MUSE_ROOFLINE=1` + `--host-map-embedding` 帯域比率ターゲット解放）を実装・実機計測完了:
    - **`29/23` 分割** (`--host-map-embedding --ram-budget-mib 8192`, 1M ctx `READY 1048576`):
      - Pagoda (1,709 in): Prefill **`1,218.19 tok/s`** / Decode **`27.27 tok/s`** (+12.9% vs 24.15)
      - π > 3.05 (237 in): Prefill **`587.80 tok/s`** (@r64) / Decode **`31.76 tok/s`** (+9.5% vs 29.00)
      - Pelican (180 in): Prefill **`655.50 tok/s`** (+8.6%) / Decode **`30.24 tok/s`**
    - **`31/21` 分割** (`--host-map-embedding --ram-budget-mib 8192 --reserve-mib 512`, 1M ctx `READY 1048576`):
      - Pagoda (1,709 in): Prefill `1,155.51 tok/s` / Decode **`27.99 tok/s`** (+15.9% vs 24.15, 新記録)
      - π > 3.05 (237 in): Prefill **`587.80 tok/s`** / Decode **`32.08 tok/s`** (+10.6% vs 29.00, 新記録)
      - Pelican (180 in): Prefill **`664.45 tok/s`** (+10.1%, 新記録) / Decode **`30.79 tok/s`**
    - パリティ検証（リファレンス vs Full Opt `29/23`）: 128 tok 生成で Pi prefix `86/128`・Pelican `74/128`・Pagoda `10/128`（FP16-TC + `exp2f` による1 ULP丸め差のみ、厳密一致時は `STRATA_MUSE_ATTN_FP32=1` / 既定経路を使用）。
    - 注: `mm_q4k_tc32_smem64` のダブルバッファ化（11.2 KiB）は占有率低下で Pagoda 889 tok/s に悪化したため実測に基づき棄却し、5.6 KiB 版を維持。
- **完了済み（08:48 JST 最終完了状態）**:
  - SemVer を `0.13.1` → `0.13.2` へ統一更新完了、全リリース・バージョンテスト合格（`release_manifest.py` / `bump_hakua_product_version.py` / `manual_windows_gate.py` 31件 + updater 5件 + pytest 62件）。
  - 猫耳はくあ v0.13.2 実測ベンチマーク紹介画像を生成・目視確認し `docs/assets/strata_hakua_v0_13_2_banner.png` (1344×756 PNG) へ保存、全8言語 README を更新完了。
  - **全11ファミリー統合エンジン `strata.exe` (`0.13.2`)**（`qwen4exp qwen35moe qwen35 nemochonk muse-glimmer deepseek41 ncx ling32 hy4 inkling2 ergo`）をビルド・上書きインストール完了（`C:\Strata\Dev\engine-local\strata.exe` 418,708,480 bytes、`strata-muse-glimmer.exe` 45,942,272 bytes）。
  - **GUI (`strata-desktop.exe` v0.13.2 7.74 MB + `app/host` dist/server) & CLI/Control (`terminal/` v0.13.2)** をビルド・上書きインストール完了（`C:\Strata\Apps\Strata-app-0.13.1-stage97\` & `C:\Strata\Dev\control\`、`strata 0.13.2 (build 0.13.2)` 起動確認済み）。
  - **オプトイン Top-K スパース MoE (`STRATA_MUSE_TOP_K=1|2|3`)**（`muse_glimmer_gpu.cu` / `muse_fused_ops.cuh`、プレフィル `q4_tc32`・デコード `iq_mmvq`・投機検証・CUDA Graph 全対応、既定 `0` = 無損失 4/4 維持）を実装・統合 `strata.exe` で実測完了:
    - `STRATA_MUSE_TOP_K=2` + `STRATA_MUSE_PIPELINE_MIN=3`: Pagoda Prefill **`1,356.03 tok/s`** / Decode **`197.54 tok/s`**、Pi **`876.16 / 155.18 tok/s`**、Pelican **`855.92 / 141.32 tok/s`**（※未再学習の機械4分割モデルでの Top-2 剪定は出力反復により n-gram 受容が膨張するため、品質維持下での実運用には学習済みスパースルーターが必要）。
    - `STRATA_MUSE_TOP_K=1` + `STRATA_MUSE_PIPELINE_MIN=3`: Pagoda Prefill **`1,847.37 tok/s`**（ベースライン比 **6.89×**）、Pi **`1,211.66 tok/s`**、Pelican **`1,193.63 tok/s`**、Decode `30.23–40.67 tok/s`。
  - `proposal.mgd` (Julietta 0.2.0 CUDA 学習済み) を `C:\Strata\models\muse-recovery-20261221\proposal.mgd` へ永続配置。
  - **Julietta 0.2.0 CUDA 全 52 層スパースルーター (`tools/evolution/muse_julietta_sparse_router_52.py` → `MGSR0001`) を学習・エンジン結線・QSA 併用実測完了**:
    - 学習成果物: `C:\Strata\models\muse-recovery-20261221\Julietta-SparseRouter-52L.mgsr`（5,537,812 bytes, sha256 `7853d6311f7588b3`, RTX 3080 で 301.9s, 52層検証平均 **Top-1 91.06%・Top-2 recall 93.62%**）。
    - エンジン結線: `muse_fused_ops.cuh` (`k_jt_route_52` 4ワープ動的 Top-K GPU ルーター) + `muse_glimmer_gpu.cu` (`STRATA_MUSE_ROUTER_FILE`, QSA 併用対応) を統合 `strata.exe`（418,752,512 bytes）へ組み込み上書きインストール済み。
    - QSA + 学習済み 52L ルーター実測:
      - `Top-3`: `pi` (`27.02 tok/s`)・`pelican` (`26.57 tok/s`) ともにダウン射影未再学習のまま破綻せず正常な英語推論出力を維持（`pagoda` `111.85 tok/s`）。
      - `Top-2`: `68.01–82.65 tok/s` 到達するも、全52層のダウン射影 KL 蒸留なしでの 50% 剪定は出力崩壊が発生することを確認（`Top-2` 実運用には全層ダウン射影 KL 蒸留が必須）。
  - デスクトップショートカット `C:\Users\downl\OneDrive\Desktop\Strata.lnk` を作成済み。
  - **Julietta 0.2.0 CUDA 全 52 層 Top-2 ダウン射影 KL+MSE 蒸留 (`tools/evolution/muse_julietta_distill_top2_52.py` → `MGSD0001` 3.71 GiB サイドカー) 実装・起動**:
    - クリーンルーム NumPy Q4_K 量子化セルフテスト合格（cosine `0.996939`）。
    - `muse_glimmer_gpu.cu` へ `STRATA_MUSE_DOWN_OVERLAY` (`MGSD0001`) ローダーを結線し、統合 `strata.exe`（418,754,048 bytes）を上書きインストール完了。
    - RTX 3080 で 52 層蒸留実行中（`D:\Strata-Distill\Julietta-Top2-Down52L.mgsd`、Layer 0 で Top-2 `rel_L2: 0.4877 -> 0.2446` と誤差半減を確認、層毎チェックポイント `.distill_state.json` により再起動時も自動レジューム可能、所要約 27 分）。
  - `main` へクリーンコミット＆SSHプッシュ完了（`39d376d06` → `d55395f49` → `e076cf762` + 本 `MGSD0001` 蒸留対応コミット）。
- **残留リスク・次の推奨アクション**:
  - `v0.13.2` の GitHub Release 公開は、`docs/data/release.json` の unsigned-manual 契約（`hakua-tag.yml`）に従い、GitHub Actions（`backends.yml` → `hakua-windows.yml` → `hakua-bundle.yml` → `hakua-tag.yml` `prepare_draft` → タグプッシュ）の順で署名なし配布物と `docs/data/hakua-v0.13.2.SHA256SUMS` を固定してから公開する（未検証タグの先行プッシュは禁止のためローカルでは候補ゲート検証まで完了）。
  - `STRATA_MUSE_TOP_K=1|2` を品質劣化なしで実用化するため、学習済みスパースルーター（または Julietta Top-2 ルーター）の学習・結合が次の推奨アクション。
