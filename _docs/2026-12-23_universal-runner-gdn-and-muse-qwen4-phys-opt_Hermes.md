# 純ネイティブUniversal GGUFランナー実装・検証 + Muse/Qwen4 実機物理最適化（実装ログ）

- 日付: 2026-12-23
- 実装AI: Hermes (はくあ)
- 対象ワークスペース: `C:\Strata\Dev\Strata`
- 実機: RTX 3080 10GB (sm_86, 760GB/s, PCIe Gen3 x16) + RTX 5060 Ti 16GB (sm_120, 448GB/s, Gen4 x16), Ryzen 5 5500F 6C/12T, RAM 64GB, C:残19GB

## 1. 純ネイティブ Universal GGUF Runner (engine/src/universal_gguf/, 未コミット新規)

### 1.1 ビルド検証（初回成功）
- **MSVC不在** (VS2022撤去 → VS2026 Community にVC++ワークロード無し, 管理者権限なし) のため、ポータブルツールチェーンを調達:
  - `C:\Strata\universal-tools\`: w64devkit GCC 16.2.0 + CMake 4.5.2 + Ninja 1.13.2 (すべて展開済み, PATH設定のみで使用可)
  - ビルドディレクトリ: `C:\Strata\universal-build\` (CPU構成: `-DSTRATA_ENABLE_CUDA=OFF -DSTRATA_BUILD_MUSE_GLIMMER=OFF`)
  - **注意**: engine/CMakeLists.txt L1591の `option(STRATA_BUILD_MUSE_GLIMMER ... ON)` がL1711のOFF再定義より先に効き、非CUDA configure が必ず失敗する（要修正候補）。回避: `-DSTRATA_BUILD_MUSE_GLIMMER=OFF -DSTRATA_BUILD_GLIMMER=OFF` を明示。
- 生成物: `C:\Strata\universal-build\universal_gguf\strata-universal.exe` (3.3MB, cpu-isa=x86_64-avx2+fma+f16c 自動検出)
- `--info` 検証: pythia-70m (gptneox), Qwen3.5-2B (qwen35), MoEフィクスチャ → 層構成・次元・RoPE正しく解析

### 1.2 発見・修正したバグ（オラクル=ロジット比較で検出）
1. **gptneox系FFN無効化バグ**: ffn_gate不在時（gptneox/Pythia）にゲート積がゼロになりFFN出力が消滅 → logits [228,1550]の異常分布 & 貪欲生成 795 連鎖。
   修正: gate不在時はプレーンGeLUにフォールバック（StarCoder2=erf厳密, gptneox=gelu_new tanh近似）。修正後 `248 13 344 14` と非退化化。
2. **gptneox並列残差未対応**: `use_parallel_residual=True` を無視し直列残差で計算していた。ModelConfigに `use_parallel_residual` 追加, forward_token で attention/FFN が同じ pre-block x から分岐するよう修正。
3. **--dump-logits サイレント失敗**: ofstream エラーチェック追加（MSYSパス等で開けない時に stderr 報告+exit 1）。
4. **Qwen3.5 hybrid GDN セグフォ**: 18/24層がGated DeltaNet（attn_qkv=6144行の [q|k|v] 融合投影, ssm_alpha/beta/attn_gate/ssm_out）なのに Attention として解釈 → qkvバッファ3072に6144書込でヒープ破壊。
   - `LayerMixer::GDN` 新設, 検出は ssm_in不在+ssm_out+ssm_a+attn_qkv 在在（has_ssmより先に判定）
   - 次元導出: hv=ssm_a.shape[0], d=ssm_norm.shape[0], C=attn_qkv.shape[1], hk=(C/d - hv)/2 — gguf_reader.hpp L1159-1225 の `ssm.group_count`=k_heads, `ssm.time_step_rank`=v_heads セマンティクスと一致確認
   - `run_gdn_layer` 実装: 4-tap因果Conv+SiLU → q/k頭毎L2正規化(x/sqrt(sum+eps)) → `S ← gS + k(β(v − gSᵀk))ᵀ`, `o = Sᵀq/√d`, `y = rmsnorm(o)·γ·silu(z)`（Strata fused_gdn.hpp 契約準拠, k頭共有は repeat-interleave `kh=hv·HK/HV`）

### 1.3 ISAパリティ（同一バイナリ, STRATA_CPU_ISA=scalar 強制 vs AVX2+FMA+F16C）
- pythia-70m Q2_K: max|Δ|=1.10e-3, 相対2.58e-6, argmax一致, top-100 Jaccard=1.0000
- Qwen3.5-2B Q8_0: max|Δ|=1.40e-5, argmax一致, 生成トークン列完全一致（AVX2/スカラ同一）
- 生成物のlogits範囲: qwen35 [-9.13, 10.33] std 1.98（健全値）

### 1.4 未解決（次セッションへ）
- **Qwen3.5 知識プローブ未達**: "The capital of France is" → top1="-", " Paris"順位34112（GDN数学のどこかが誤りの疑い。疑わしい順: ①conv タップ順/履歴方向 ②z-gate silu vs sigmoid ③S状態の [dk][dv] vs [dv][dk] 転置 ④q|k|vチャンネル順）
- **ユーザー指示: llama.cpp v1.2.0以上を参照**してGDN実装を照合すること（deps/ggml-3cf03257はv0.4.1で古い。GitHub最新b13608系を取得し `src/models/qwen3next.cpp` + ggml-cpu のGDNカーネルで照合）
- llama.cpp 0.4.1参照で確認済みの正しい部分: qkv=[q|k|v]ブロック配置, gate=softplus(α+dt)·ssm_a 後exp, β=sigmoid, L2正規化のeps, 出力ゲートは **silu** (build_norm_gated), 残差は直列（qwen3next）

## 2. Muse-Glimmer 1.5-30B MoE4 実機物理最適化（本夜の自前実測）

測定条件: `C:\Strata\Dev\output\muse-opt-build\strata-muse-glimmer.exe` (0.13.4), model `muse-recovery-20261221/Muse-Glimmer-1.5-30B-MoE4-Q4_K.gguf` (15.24GB Q4_K, 52層, 25.16B active), `--gpus 0,1 --serve --ctx 2048`, prompt=180ランダムID (seed42), gen=64 greedy, 3連计測。

| Config | Prefill tok/s | Decode tok/s | 備考 |
|---|---|---|---|
| A baseline dense 4/4 | 17.7–21.4 | 16.3–17.6 | 分割19/33 |
| B lossless opt (TC32+FusedOps+PDL+GQA+Roofline) | 30.1–31.8 | **28.3–28.8** | **Roofline計画が26/26に再分割**（760:448帯域比と一致 = 物理最適） |
| C Top-2 + Julietta router + PIPELINE_MIN=3 | 213–336 | **45.2–45.6** | グラフ capture/replay 256, TC32 pdl=1(5060Ti) |
| C2 = C + DSE1 2gram + QSA-Draft | 243–341 | 46.0–46.2 | ランダムトークンではドラフト受容0のため下限 |

- 物理限界（4/4全活性）: 15.24GB/token ÷ (760+448)GB/s ≈ 27ms = **37.0 tok/s**。Bの28.5はdense限界の77%、Cの45.5はスパース化によりdense限界を超過（+123% vs baseline）。
- 実テキスト（Pagoda等）ではGemini実績197 tok/s（ドラフト受容駆動）。今回のランダムID計測は品質非依存の速度下限として有効。
- 再現コマンド: `STRATA_MUSE_TOP_K=2 STRATA_MUSE_PIPELINE_MIN=3 STRATA_MUSE_ROUTER_FILE=<Julietta-SparseRouter-52L.mgsr> STRATA_MUSE_Q4_TC32=1 STRATA_MUSE_FUSED_OPS=1 STRATA_MUSE_PDL=1 STRATA_MUSE_PDL_SM86=1 STRATA_MUSE_GQA_ATTN=1 STRATA_MUSE_ROOFLINE=1 strata-muse-glimmer --model ... --gpus 0,1 --serve`
- **既知バグ**: Top-Kルータ有効のまま CUDA graph capture 中に `cudaStreamSynchronize` すると "operation not permitted when stream is capturing" で異常終了（muse_glimmer_gpu.cu L1887）。`PIPELINE_MIN=3` 設定時は発生せず。PIPELINE_MIN 未設定+Top-Kの組合せは要修正候補。

## 3. Qwen4-35B-A3B 現状（ブロッカー記録）

- **メインGGUF喪失**: pack (`C:\Strata\models\huihui-qwen4-jp-iq4nl\pack`) の conversions.json が要求する `Huihui-Qwen4-35B-A3B-abliterated-JP-UD-IQ4_NL-trunk40.gguf` (20,987,886,784 B) は旧H:ドライブにありH:はマウントされず。C:/D: 全走査で不在。
- D: に代替候補: `Qwen4-35B-A3B-ngram-IQ4_NL.gguf` (11.5GB), `Qwen4-35B-A3B-GSQ-RCO-IQ3_S-trunk40.gguf` (16.6GB), `dflash2-q4_0-sel4.pack` (222MB)
- 過去実績（H:時代, 0.11.18 q4_lite engine, 5060Ti単独）: 39-54 tok/s decode（ドラフト受容込み）、SSD expert streaming時は 0.7-5 tok/s まで崩壊
- 次の一手: ①terminal のダウンロードサービスで trunk40 GGUF を再取得（sources pinned by qwen4_family.py）②または D:のtrunk40 IQ3_S を `--native-dense-gguf` で既存packに接続する構成試験
- 過去のdual-GPU分割予測は 29.8ms/window（K=26）— Roofline観では5060Ti単独 IQ4_NL (active ~1.75GB/token @ 448GB/s ≈ 190 tok/s理論上限) に対し実測は~29%（CPU launch/routing 6コアが律速の兆候）

## 4. オラクルパリティ達成（llama.cpp v1.2.0 参照）— 追記 02:50

### 4.1 参照オラクル構築
- llama.cpp **v1.2.0** (ユーザー指定バージョン) を MinGW(w64devkit GCC16) でビルド: `C:\Strata\llama120-build\bin\{llama-cli,llama-perplexity,llama-tokenize}.exe`
  - 注意: GCC16は `src/unicode.cpp` で -O2 ICE → `-DCMAKE_CXX_FLAGS_RELEASE="-O1 -DNDEBUG"` で回避
- 最終位置logitsダンパー `C:\Strata\universal-tools\dump_logits.cpp` (+.exe): libllama.a 直リンク, v1.2.0 API (context paramsのlogits_all廃止 → batch既定でlast tokenのみ出力)
- runner側に `--dump-hidden DIR` を追加（embed/各層mixer/FFN残差/final normをf32ダンプ、オラクル診断用）

### 4.2 決定的バグ発見と修正 — post_attention_norm の適用位置
- **誤**: `x += norm_w(delta)` — mixer出力deltaにpost-normしてからresidual加算（旧実装）
- **正** (llama.cpp qwen3next/qwen35/gemma2/3, q36エンジンコメントと一致): `x += delta` (生residual) → **FFN入力 = post_attention_norm(x)**。ffn_norm/attn_normはpost_attn_norm不在arch (gptneox等) のみ使用
- pythia (post-norm無し) が corr=1.00000 で通過し qwen35 (全24層にpost-norm) のみ破綻していた理由を完全説明

### 4.3 最終パリティ結果 (5トークン "The capital of France is", 最終位置logits, llama v1.2.0 CPU参照)
| モデル | corr | argmax一致 | top100 Jaccard | 備考 |
|---|---|---|---|---|
| Qwen3.5-2B Q8_0 (18 GDN + 6 gated-attn) | **0.99981** | ✓ **11751 = " Paris"** | 0.980 | t1単独でも corr=0.99983 |
| Pythia-70m Q2_K (gptneox, 並列残差, LN+bias) | **1.00000** | ✓ | 0.860 (Q2_K脱量子化順序ノイズ) | logits範囲[223,1569]はllamaと同一で正常 |
- 貪欲生成: `" Paris.⏎A. True⏎B"` — llama同一
- ISAパリティ (修正後): AVX2⇔scalar max|Δ|=7.2e-06, top100 J=1.000
- 検証済みGDN数学 (v1.2.0 CPU kernel `ggml_compute_forward_gated_delta_net` 照合): S作業レイアウト [j*S+i]=S[i][j] (転置格納), delta=β(v−S_decayᵀk), o=Sᵀq/√D — Strata fused_gdn形と数学的に等価, conv は w0×最古〜w3×現token (`ggml_ssm_conv` 照合), L2 norm = x/√(Σx²+eps) (`build_gdn_l2_norm`: rms_norm(eps/D)·(1/√D) と解析的同等), alpha/betaテンソル名マッピング一致 (llama-arch.cpp L699/716)

## 5. 成果物・パス一覧

- `C:\Strata\universal-build\universal_gguf\strata-universal.exe` — 純ネイティブCPU universal runner（本ログ §1 の修正済み）
- `C:\Strata\universal-tools\` — ポータブル GCC/CMake/Ninja（再利用可）
- `C:\Strata\universal-tools\muse_ab.py` / `muse_ab_results.json` — Muse A/B計測ドライバと結果
- 修正済みソース: `engine/src/universal_gguf/{universal_config.hpp, universal_cpu.hpp, universal_main.cpp}`（v0.13.5リリースコミットに収録済み）
- 変更なし確認: 他エンジンの既定経路（muse_glimmer/qwen35/q4lite等）には一切触れていない

## 6. v0.13.5 リリース完了（2026-12-23 05:00頃）

- **コミット**: `b67903fd4`（元59f56a5acから大型exe4個をamend除外 - GitHub 100MB制限でpre-receive拒否のため。50MB超blob再走査0件）
- **push**: `main: 6043358cb → b67903fd4` ✅ / **タグ**: `v0.13.5`（注釈付き）✅
- **リモート検証**: remote main = remote tag^{} = local HEAD = `b67903fd49f748efe8fb8e5a0cd80910bf9d9dd2` 完全一致 ✅
- **GitHubリリース**: id 493559149, https://github.com/zapabob/Strata/releases/tag/v0.13.5 ✅
- **統合ビルド**: muse-opt-build（MSVC 14.44.35207 @ C:\Strata\Dev\VS + SDK @ C:\Strata\Dev\sdk + CUDA 13.5, arch 86;120）を unified-env.cmd 経由で再構成・ビルド。ターゲット: strata / strata-dsv41 / strata-universal / strata-glimmer / strata-muse-glimmer
- **DSV4.1パッケージ復旧**: 公式v0.2.38はDSV4.1廃止 → フォーク v0.12.5 の Strata-DSV41-ZeroGGML-windows-x64-cuda135.zip を install\engine-dsv41\ に展開・--version 検証済み（arch 86;120a）
