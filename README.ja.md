# Hakua / Strata

![Strata Hakua / はくあ v0.13.6 · Muse-Glimmer 30B MoE-4 · CUDA 13.5 · Multi-GPU](docs/assets/strata_hakua_v0_13_2_banner.png)

> Windows 版の `Strata-0.13.6a-windows-x64-setup.exe` は未公開のテスト候補です。

**リリース:** [v0.13.6b](https://github.com/zapabob/Strata/releases/tag/v0.13.6b)（Control / 準備フロー）· [v0.13.6a](https://github.com/zapabob/Strata/releases/tag/v0.13.6a) · マージ状況: [`_docs/2026-12-23_hakua-merge-goal-audit_Cursor.md`](_docs/2026-12-23_hakua-merge-goal-audit_Cursor.md)

### v0.13.6b の主なアップデート（DSV41 分割 Engram pack・Hakua memory エピステミック配線）

- **DSV41 分割 → pack**: `dsv41_split_gguf.py` の `engram` / `trunk` 出力を `pack_gguf.py` が `--engram`・`--engram-extra`・`strata.split_role=engram` で読み込み。デスクトップの「準備して読み込む」は MCP 経由で `deepseek41` 等を認識（[リリースノート](_docs/RELEASE_NOTES_v0.13.6b.md)）。
- **Hakua ローカルメモリ（オプトイン）**: 誤信念（contested）を recall から除外。矛盾する要約は保存しない。根拠の弱いユーザー固有事実は「わかりません」と答える方針を注入（[`MEMORY_HARNESS.md`](terminal/serve/MEMORY_HARNESS.md)）。

### v0.13.6 の主なアップデート（上流 v0.2.40 取り込み＋統合エンジン 0.13.6 再リンク）
- **上流 Strata v0.2.40 マージ**: Control・GUI・Serve の最新修正とセキュリティ改善を Hakua 専用機能（RustXNG 1.2.0、CPU TTS/OGG 読み上げ、SafeConstellations、Qwen4/DSV41 分割ツール等）と統合。
- **統合 `strata.exe` の DSV41 リンク復旧**: `deepseek41` が単一バイナリ内の `strata_dsv41_run` として解決（`strata-dsv41.exe` は同梱の互換用）。CUDA 13.5 `sm_86` / `sm_120` ビルドで **0.13.6** を確認済み。

### v0.13.5 の主なアップデート（Universal Runner オラクル・パリティ達成＋統合エンジン再ビルド）
- **純ネイティブ Universal GGUF ランナー (C11 multi-ISA + C++20 + CUDA 13.5)**: Dense/MoE Transformer、QSA、Mamba-2、**GDN (Gated DeltaNet) ハイブリッド層**に対応し、GGUF 全27量子化形式（GSQ-RCO 混合 I/K-quant、MXFP4、NVFP4、TQ1_0/TQ2_0）を **llama.cpp 依存ゼロ**で実行。AVX-512 / AVX2+FMA+F16C / スカラの実行時 ISA ディスパッチに加え、`--dump-logits` / `--dump-hidden` オラクルツールを搭載。
- **llama.cpp v1.2.0 ロジット・オラクル・パリティ達成**: Qwen3.5-2B ハイブリッド（GDN 18層 + ゲート付き Attention 6層, Q8_0）で **corr 0.9998・argmax 完全一致**（"The capital of France is" → " Paris"）、Pythia-70m gptneox/Q2_K で **corr 1.00000**、同一バイナリの AVX2 ⇔ スカラ ISA パリティは top-100 Jaccard 1.000。
- **post_attention_norm レイヤーフロー修正**: Attention 後の正規化を mixer 出力ではなく**残差和（FFN 入力）**に適用するよう修正（llama.cpp / Strata-q36 セマンティクス準拠）。旧実装は post-norm を持つ全アーキテクチャ（qwen35 系）を破壊し、持たないもの（gptneox）のみ通過する状態だった。
- **11ファミリ統合エンジンをソースから再ビルド**: `strata --families` が `qwen4exp qwen35moe qwen35 nemochonk muse-glimmer deepseek41 ncx ling32 hy4 inkling2 ergo` を報告 — DeepSeek-V4.1 (dsv41) が Universal ランナー・Muse-Glimmer エンジンとともに CUDA 13.5 (`86;120a`) 統合ビルドに復帰。
- **Muse-Glimmer Top-2 実測物理**: Roofline プランナーがデュアル GPU の層分割を自動再均衡（19/33 → 26/26、760+448 GB/s 比）、品質ガード付き Top-2 ルータで **45.5 tok/s decode** — dense 4/4 の帯域天井 ~37 tok/s をスパース化で超越。


## この版で使えるローカル機能

- モデル画面で **Muse MoE / DeepSeek V4.1** を開き、**MoE-4** または **DeepSeek V4.1 Flash · 1214** を選びます。モデルを読み込む前に、GPU の役割と必要なファイルを確認できます。
- 対応する Qwen3.8 Dense モデルの PQ2_0 と PTQ1_0、Spin8 と F16-K/Turbo-V は独自 CUDA エンジンで扱います。Windows のネイティブ版で外部の llama-server を起動する必要はありません。
- [Hakua Memory 0.5.1](https://github.com/zapabob/hakua-memory/releases/tag/v0.5.1) と保存済みスキルを使用できます（v0.13.6b から harness に矛盾・不明応答の配線）。 [RustXNG 1.2.0](https://github.com/RustXNG/RustXNG/releases/tag/v1.2.0) は必要なときにこの PC で起動します。ウェブ検索の実行時には選択した検索先へ問い合わせます。
- **詳細設定**パネル（`adv.rope`・`adv.tensorSplit`・`adv.grammar` 等）は上流 Strata と同じカタログ。**Hakua** はモデル配置とマルチ GPU 役割 UIを追加。
- 読み上げは [speech.cpp 0.20.0](https://github.com/nyosegawa/speech.cpp/releases/tag/v0.20.0) と [Irodori CPU Windows 0.2.0](https://github.com/zapabob/irodori-CPU-windows/releases/tag/v0.2.0) に対応します。Irodori では音声設定で v5 PDD の GGUF を選びます。以前の 866M MF v4.1 では読み上げが休止します。アプリの読み上げは `ffmpeg` が PATH にあれば **Ogg Opus**（なければ WAVE）。`strata tts --engine irodori --status` で構成を確認できます。

## Windows と Ubuntu の CUDA 版

[Strata v0.2.40](https://github.com/Niko1221/Strata/releases/tag/v0.2.40) の Qwen4 更新をベースに、Hakua のモデル選択、GPU の割り当て、ローカルチャットを統合しています。アプリ、Terminal、Control、エンジンのリリース番号は共通です。

- 実行ファイルが扱えるモデルは `strata.exe --families` で確認します。Ubuntu では `./strata --families` です。
- `--family` の後ろに一覧の名前を指定します。NemoChonk では GGUF が `nemochonk`、専用の .strata パックは `ncx` です。Qwen4 Lite には `--geometry` が `q4_lite` と表示されるビルドが必要です。
- [Windows の導入方法](docs/HAKUA_INSTALL.md)、[対応モデル](docs/MODELS.md)、[複数 GPU の使い方](docs/MULTI_GPU.md)を参照してください。Windows 用の配布物にモデルの重みは含まれません。

## Muse-Glimmer をローカルで試す（v0.13.5 CUDA 13.5 統合エンジン最適化）

[12月22日の実装・検証記録](_docs/2026-12-22_muse-qsa-engram-integration_Codex.md) および [12月22日の最適化ログ](_docs/2026-12-22_muse-moe-opt_Gemini.md) に、統合 `strata.exe`（`sm_86` RTX 3080 + `sm_120` RTX 5060 Ti）へ組み込んだクリーンルーム CUDA 13.5 カーネル群と実測結果をまとめました：

- **Q4_K 全サブブロック INT8 Tensor Core GEMM (`STRATA_MUSE_Q4_TC32=1`)**: `mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32`・64×64 CTA・5.6 KiB バンクコンフリクトゼロ SMEM（RTX 3080 で `57.1 TF`、RTX 5060 Ti で `40.4 TF`、`mm8` 比 5.1–5.5×）。
- **FlashAttention-4 同等 GQA-16 プリフィル & In-CTA Split-KV FlashDecoding (`STRATA_MUSE_GQA_ATTN=1`)**: プリフィル用 `muse_flash_attn4_tc_gqa16`（16 Qヘッドを `m16n8k16` へ直接写像、`exp2f` ベース2 softmax、遅延 O 再スケール）および単一トークンデコード用 `muse_flash_decode_gqa16`（8ワープ並列KV分割・`float4` 128-bit 読込・外部スクラッチゼロ・1M ctx対応）。
- **SM120 ハードウェア PDL + SM86 プログラミング PDL 互換層 (`STRATA_MUSE_PDL=1`, `STRATA_PDL_SM86=1`)**: `engine/include/strata/kernels/pdl.hpp` および `fa4_primitives.cuh` を介して Muse-Glimmer / Inkling2 / NemoChonk / Qwen3.5・3.6 / Hy4Flash / Q4Lite の全エンジンへ横展開。
- **帯域比率 Roofline 分割 (`STRATA_MUSE_ROOFLINE=1` + `--host-map-embedding`)**: Q4_K `token_embd.weight` をピン留めホスト RAM に配置し、RTX 3080 (10 GB) + RTX 5060 Ti (16 GB) で `29/23`・`31/21` 層分割を解放。
- **融合残差/RMSNorm (`STRATA_MUSE_FUSED_OPS=1`)、DSV4.1 DSE1 2-gram+3-gram (`STRATA_MUSE_DSE1_2GRAM=1`)、QSA + Julietta NN ドラフト (`STRATA_MUSE_QSA_DRAFT=1`)**。

[実行手順](docs/MUSE_MOE4.md) に沿って、モデル一覧で Muse-Glimmer を選び、メインと補助の GPU を指定します。Q4_K の通常版と MoE-4 版を比較できます。日本語の計算問題では、復旧後にハッシュを確認した両モデルが「2」と答えました。以前にハッシュが変わったファイルは使わないでください。

### Muse-Glimmer の MoE 化・CMoE Top-2 ベイク・DSV4.1 Engram & QSA 結線手順

Dense 版の Muse-Glimmer 1.5 30B GGUF から、4-Expert MoE-4 / Top-2 CMoE 単体 GGUF、QSA インデクサー (`muse.qsa`)、および DSV4.1-1214 mHC-Q8 誤差補正 GGUF を構築する手順です（すべて `tools/` 配下のスクリプトで再現可能）：

1. **Dense → MoE-4 分割（構造等価 4 エキスパート化）**:
   ```powershell
   py -3 tools/hakua/muse_moe4_split.py --input Muse-Glimmer-1.5-30B-Q4_K.gguf --output Muse-Glimmer-1.5-30B-MoE4-Q4_K.gguf
   ```
2. **CMoE 52 層 Top-2 ルーター蒸留 & 単体 GGUF ベイク (`expert_used_count=2`)**:
   ```powershell
   # 52 層ルーター・エキスパート再構成蒸留
   py -3 tools/evolution/muse_cmoe_reorg_distill_52.py --model Muse-Glimmer-1.5-30B-MoE4-Q4_K.gguf --out-dir D:\Strata-Distill
   # Top-2 ルーター重みを単体 GGUF へベイク（外部サイドカー不要・NTFS 非圧縮フォルダ推奨）
   py -3 tools/evolution/bake_muse_top2_gguf.py --base Muse-Glimmer-1.5-30B-MoE4-Q4_K.gguf --router D:\Strata-Distill\cmoe_top2_52.pt --out D:\Strata-Baked\Muse-Glimmer-1.5-30B-CMoE-Top2-Q4_K.gguf
   ```
3. **QSA スパース注意インデクサー (`muse.qsa`, `MGQSA001`) パック生成**:
   ```powershell
   py -3 tools/evolution/pack_muse_qsa.py --model Muse-Glimmer-1.5-30B-Q4_K.gguf --out muse.qsa
   ```
4. **両トークナイザ整合 `Q4D4 v2` マップ生成 & DSV4.1-1214 mHC-Q8 単体 GGUF 学習**:
   ```powershell
   # Muse-Glimmer ⇄ DeepSeek-V4.1-Flash-1214 両トークナイザ整合マップ (Fast-path 97.7%)
   py -3 tools/evolution/build_muse_to_ds4_q4d4.py --muse-gguf Muse-Glimmer-1.5-30B-Q4_K.gguf --ds4-dir <DSV4.1_PACK_DIR> --out D:\Strata-Distill\muse_to_ds4_q4d4.bin
   # 4-stream Sinkhorn-Knopp mHC-Q8 学習 & 単体 GGUF v3 (q4d4_map 同梱) 出力
   py -3 tools/evolution/muse_train_dsv41_mhc_q8.py --q4d4-map D:\Strata-Distill\muse_to_ds4_q4d4.bin --dsv41-shard3 <DSV4.1_SHARD3_GGUF> --out-gguf D:\Strata-Distill\Julietta-CMoE-Top2-DSV41-mHC-Q8.gguf
   ```
5. **統一エンジン (`strata.exe`) または公式 `strata-glimmer.exe` で実行（GUI/CLI 共通）**:
   ```powershell
   strata.exe --family muse-glimmer --model D:\Strata-Baked\Muse-Glimmer-1.5-30B-CMoE-Top2-Q4_K.gguf --engram-corr D:\Strata-Distill\Julietta-CMoE-Top2-DSV41-mHC-Q8.gguf --dsv41-shard3 <DSV4.1_SHARD3_GGUF> --qsa-index muse.qsa --serve
   ```
   GUI / CLI 環境変数経由では `STRATA_MUSE_ENGRAM_CORR_FILE`・`STRATA_MUSE_DSV41_SHARD3`・`STRATA_MUSE_QSA_INDEX` を設定するだけで自動結線されます。

| 初期 Q4_K 開発版（QSA オフ） | 入力処理（トークン/秒） | 生成（トークン/秒） |
| --- | ---: | ---: |
| Dense | 173.14 | 26.59 |
| MoE-4 | 174.21 | 26.70 |

[RTX 3080 と RTX 5060 Ti での記録](docs/CUDA_MUSE_135.md#resident-30b-on-21-december) です。512 入力・32 出力をウォームアップ後に 3 回測った中央値です。5 入力の先頭予測は語彙全体のスコアが一致しました。目標の 2,000／150 には届いていません。[実用試験](docs/MUSE_MOE4.md#practical-generation-tasks) の Python は 22 件を通過しました。初回は Pagoda が途中で止まり、下記の再試験で完走しました。

[Q8_0 版の変換・学習・チャット](docs/MUSE_MOE4.md#q8_0-on-four-experts) では、Julietta が第 0 層の 4 個の専門家を GPU の処理単位に割り当てます。次トークンの候補は本体が逐次照合します。全専門家を使うため、この構成では RAM も必要です。Q4_K の [Top-3 実験](docs/MUSE_MOE4.md#julietta-top-3) は別設定です。

### MoE-4 の実用ベンチマーク

Ryzen 5 5500F、RTX 3080 と RTX 5060 Ti で QSA を有効にし、各課題を1回ずつ実行しました。Dense と全生成 ID が一致しました。リンク先の HTML はモデルが生成した JavaScript を含みます。

[同一条件での計測結果](docs/bench-results/muse-20261222/verification.json) · [Pagoda Bench](https://artificialanalysis.ai/microevals/pagoda-bench-1788018029907) · [π > 3.05](docs/bench-results/muse-20261222/pi-proof.txt)

[Muse-Glimmer 1.5 30B MoE-4 Q4_K の実験版](https://huggingface.co/zapabobouj/Muse-Glimmer-1.5-30B-MoE4-GGUF) は全4エキスパート（25.16B 活性パラメータ、15.24 GB Q4_K/トークン）を使います。RTX 3080 (760 GB/s) + RTX 5060 Ti (448 GB/s) のバッチ1 デコード理論帯域上限は `37.0–38.9 tok/s`（`25.7–27.0 ms`）であり、v0.13.5 の 1M コンテキスト（`READY 1048576`）実測では Pagoda プリフィル **`1,226.43 tok/s`（ベースライン比 4.57×）**・デコード **`27.99 tok/s`（+42%）**、π > 3.05 デコード **`32.08 tok/s`（+34%）**、ペリカン プリフィル **`664.45 tok/s`（2.35×）**・デコード最大 **`34.68 tok/s`（帯域上限の 93.7%）** に到達しています。

入力と出力はトークン数、速度はトークン/秒です。入力処理に最初の予測を含め、生成速度は残りのトークン数を所要時間で割りました。モデル読み込みは除外しています。

| 課題 | 入力 | 基準 MoE 入力処理 | 基準 MoE 生成 | 最適化 FA4+TC32 入力処理 (1M ctx) | 最適化 FlashDecode+Roofline 生成 (1M ctx) | 向上倍率 (入力 / 生成) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| パゴダ | 1,691–1,709 | 268.12 | 19.71 | **1,226.43** (`26/26`) / **1,218.19** (`29/23`) | **27.99** (`31/21`) / 27.27 (`29/23`) | **4.57× / 1.42×** |
| ペリカン自転車 | 162–180 | 282.57 | 23.44 | **664.45** (`31/21`) / 655.50 (`29/23`) | **30.79** (`31/21`, 最大 **34.68**) | **2.35× / 1.48×** |
| π > 3.05 の証明 | 219–237 | 237.79 | 23.90 | **587.80** (`31/21` r64) / 577.99 (`26/26`) | **32.08** (`31/21`) / 31.76 (`29/23`) | **2.47× / 1.34×** |

起動確認を含む [12,181 個の出力 ID](docs/bench-results/muse-20261222/generated-ids.json) と5問の入力末尾の全語彙スコアが Dense と一致しました。[π の証明](docs/bench-results/muse-20261222/pi-proof.txt) は内接正十二角形と平方根の上下界を使い、π の小数展開を仮定していません。[Python の回答](docs/bench-results/muse-20261222/python-response.txt) は22件の境界値テストを通過しました。画像はこの環境での描画結果です。公式スコアはありません。

#### Pagoda Bench

![五重塔のベンチマーク](docs/bench-results/muse-20261222/pagoda.png)

8,984トークンを出力。生成 19.71 tok/s。 五重塔と庭園を表示できました。コンソールエラーはありません。庭園の配置は読み込みごとに変わります。夜景は9,711ボクセル、白飛びした昼の画面は9,732ボクセルでした。どちらも指定の15,000～30,000に届かず、指定外の RenderPass と OutputPass も使用しています。 [日中の画面](docs/bench-results/muse-20261222/pagoda-day.png)

[HTML](docs/bench-results/muse-20261222/pagoda.html) · [未加工の応答](docs/bench-results/muse-20261222/pagoda-raw.txt)

#### ペリカン自転車

![自転車に乗るペリカン](docs/bench-results/muse-20261222/pelican.png)

2,293トークンを出力。生成 23.44 tok/s。 白い鳥の長いくちばしと赤い自転車の前後輪を確認できます。前かごはハンドルから離れて見えます。SVGは76要素です。

[SVG](docs/bench-results/muse-20261222/pelican.svg) · [未加工の応答](docs/bench-results/muse-20261222/pelican-raw.txt)

### DSV4.1-Flash-1214 の n-gram を使った候補生成

上の Dense と MoE-4 の両方で、[DSV4.1-Flash-1214 の DSE1 ハッシュ](engine/src/muse_glimmer/muse_dse1.hpp) を [Qwen4 の C 実装](tools/ds4_to_qwen4_engram/d4q4_qwen4_ngram.h) から呼び出しました。現在のリクエストの Muse トークン履歴だけを検索し、ID 列の一致を確かめてから、続きを Muse 本体で検証します。DeepSeek の重みや語彙を読み込む必要はありません。

| 課題 | 本体で検証したバッチ数 | 検証処理が返した予測数 |
| --- | ---: | ---: |
| パゴダ | 1,326 | 2,818 |
| ペリカン自転車 | 422 | 1,446 |

数値は各モデル1回分です。提案の採用率や高速化率を示す値ではありません。別の日本語64地点の PPL 測定では履歴探索をオフにしています。

### Muse MoE から DeepSeek V4.1 Flash 1214 を使う

統合 CUDA エンジンから、変換済みの DeepSeek 専用パックを読み込みます。DeepSeek の語彙と DSE1 Engram を使います。Muse 用の QSA と Julietta の設定は引き継ぎません。HF で公開した Muse の重みに DeepSeek の重みは含まれていません。

ソースを置いたフォルダーで次を実行します。例の `strata.exe` と `hakua-ds4-local-c25` は手元の実行ファイルとパックの場所に合わせてください。

```powershell
$env:STRATA_MUSE_ENGINE = (Resolve-Path .\strata.exe).Path
$env:STRATA_MUSE_DSV41_1214 = (Resolve-Path .\hakua-ds4-local-c25).Path
python terminal/strata.py muse info --preset dsv41-1214
python terminal/strata.py muse chat --preset dsv41-1214 --gpus 0,1
```

GUI は **モデル → Muse MoE / DeepSeek V4.1 → DeepSeek V4.1 Flash · 1214** の順に選択します。GPU の順序とファイル確認結果を見てから読み込んでください。[設定とパック確認の範囲](docs/MUSE_MOE4.md#deepseek-v41-flash-1214-packs)も参照できます。

### QSAインデクサー

[tamanekokoro の QSA Indexer（固定版 fc97aa68）](https://huggingface.co/tamanekokoro/Muse-Glimmer-1.5-30B-QSA-Indexer/tree/fc97aa68ff2d75d56dc8699d5e116ee38484d62c) を GGUF とは別に取得します。Q4_K Dense、Q4_K MoE-4、Q8_0 MoE-4 で共通です。Python と Hugging Face CLI がある環境で、Strata のソース直下から初回のみ実行してください。

```powershell
hf download tamanekokoro/Muse-Glimmer-1.5-30B-QSA-Indexer model-qsa-indexer.safetensors --revision fc97aa68ff2d75d56dc8699d5e116ee38484d62c --local-dir .\muse-index
python tools/evolution/pack_muse_qsa.py .\muse-index\model-qsa-indexer.safetensors .\muse-index\muse.qsa
$env:STRATA_MUSE_QSA_INDEX = (Resolve-Path .\muse-index\muse.qsa).Path
```

同じ PowerShell から Strata を起動します。通常の GUI 起動でも使う場合は、ユーザー環境変数に絶対パスを保存してアプリを再起動するか、GGUF と同じフォルダーに `muse.qsa` を置きます。QSA は既定でオンです。

ログの `Muse QSA loaded` を全 GPU で合計して13層になれば読み込み成功です。4トークンを1ページとし、位置2,051で初めて513ページから512ページを選びます。短い入力ではページの絞り込みは起きません。

変換時に配布ファイルのハッシュを検証します。変換後は110,762,504バイト、SHA-256 は `6a02b82f7358457c283e3f8273013644b3778cf10bc0aac7bcfe85774287abba` です。

### GGUF ロール分割（Qwen4 / DSV4.1 / NemoChonk）

複数シャードの GGUF を、配置先ごとにストリーミング分割できます。途中から再開でき、`--delete-consumed` で書き終えたソースシャードを削除できます。一覧は [tools/hakua/README.md](tools/hakua/README.md) です。

| ツール | 対象 | 出力 |
| --- | --- | --- |
| `tools/evolution/qwen4_split_fast.py` | Qwen4 融合 GGUF | `trunk40`（詳細は [QWEN4_35B.md](docs/QWEN4_35B.md)） |
| `tools/hakua/dsv41_split_gguf.py` | DeepSeek-V4.1-Flash-1214 | `dsv41-trunk.gguf` / `dsv41-engram.gguf` / `dsv41-mtp.gguf` |
| `tools/hakua/nemochonk_splitter.py` (**NemoChonkSplitter**) | NemoChonk GGUF | `nemochonk-dense.gguf` / `experts` / `shared` / `mtp` / `dflash2` |

**DSV4.1 分割 → デスクトップ準備（v0.13.6b 以降）:** シャードをロール別に書き出し、フォルダーを指定して準備します。`pack_gguf.py` が Engram（`--engram`・`--engram-extra`・`--split-count`）を組み立てます。

```powershell
python tools/hakua/dsv41_split_gguf.py --input-dir D:\dsv41-gguf-shards --out-dir D:\dsv41-split --roles trunk,engram,mtp
strata launch --gguf-dir D:\dsv41-split --family deepseek41 --model IQ2_XXS-1214 --yes --no-tui
```

```powershell
# 事前にサイズだけ確認
python tools/hakua/nemochonk_splitter.py --input-dir D:\nc-pack --inspect-only --json
# dense と experts を別ドライブへ
python tools/hakua/nemochonk_splitter.py --input-dir D:\nc-pack --out-dir D:\nc-split --roles dense,experts,mtp --json
```

### 異種 n-gram 変換（定式化）

n-gram / Engram テーブルは**トークン ID・ハッシュ・挿入層・量子化形式がセット**です。GGUF を別ファミリへそのまま流用することはできません。運用は次の 3 区分に分けます。

| 区分 | 条件 | 手順 |
| --- | --- | --- |
| **同種共有** | 同一ベースモデルの量子化違い・Abliterated・n-gram 凍結 FT など、テーブルテンソルが未改変 | 1 本の PLE / Engram ファイルを `--ple` やパック内 `engram/` で全派生が参照（Qwen4-35B 系は [QWEN4_35B.md](docs/QWEN4_35B.md)、DSV4.1 系は `dsv41_split_gguf.py` の `engram` ロール） |
| **異種（変換なし）** | 別アーキテクチャ・別語彙・継続事前学習で n-gram を更新した派生 | 流用不可。該当ファミリー用のテーブルを別途用意する |
| **異種（変換あり）** | チャットモデルは A、参照したい n-gram 仕様は B（現状: **Muse-Glimmer → DSV4.1-Flash-1214 DSE1**） | 下記パイプラインで **トークン列の写像** または **凍結テーブル出力のアダプタ** を用意する |

#### Muse ↔ DSV4.1（Q4D4 v2 双トークナイザ写像）

Muse（262,144 語彙）のデコード済みテキストを、DSV4.1 DSE1 が要求する `ctok` 列へ同期するバイナリ `Q4D4`（`muse_to_ds4_q4d4.bin`）を生成します。実行時は C 側 [`d4q4_qwen4_ngram.h`](tools/ds4_to_qwen4_engram/d4q4_qwen4_ngram.h) の `d4q4_map_load` / `d4q4_stream_push` が読みます（高速パス + 境界での厳密再分割）。

```powershell
# 入力: Muse GGUF（語彙メタ）と DSV4.1 パック（hakua-ds4 等）
py -3 tools/evolution/build_muse_to_ds4_q4d4.py `
  --muse-gguf Muse-Glimmer-1.5-30B-Q4_K.gguf `
  --ds4-pack D:\models\deepseek-v4.1-flash-1214\hakua-ds4 `
  --out D:\Strata-Distill\muse_to_ds4_q4d4.bin
```

| 出力 | 消費先 |
| --- | --- |
| `muse_to_ds4_q4d4.bin` | `STRATA_MUSE_Q4D4_MAP`、または mHC-Q8 GGUF 内 `mhc_engram.q4d4_map` |
| `Julietta-CMoE-Top2-DSV41-mHC-Q8.gguf` | `STRATA_MUSE_ENGRAM_CORR_FILE` / `--engram-corr`（`muse_train_dsv41_mhc_q8.py --q4d4-map`） |
| DSV4.1 `shard3` + 上記マップ | 履歴のみの DSE1 候補（DeepSeek 本体重みなし）: [`muse_dse1.hpp`](engine/src/muse_glimmer/muse_dse1.hpp) + Qwen4 C ハッシュ |

**DSE1 履歴ルックアップのみ**（mHC-Q8 学習なし）: Muse 側トークン履歴に対し DSE1 ハッシュで候補 ID を列挙し、Muse 本体が検証します（README の「DSV4.1-Flash-1214 の n-gram を使った候補生成」）。**完全な異種 Engram 埋め込み**には `muse_train_dsv41_mhc_q8.py` による corrector GGUF が必要です。

研究メモ: [_docs/2026-12-20_cross-model-ngram-adapter-research_source.md](_docs/2026-12-20_cross-model-ngram-adapter-research_source.md)（同種/異種の可否マトリクスとアダプタ設計）。

#### Qwen4 PLE とその他

Qwen4-35B-A3B の PLE（`ngram/*.gguf`）は Qwen4 派生間のみ共有です。Muse・DSV4.1・NemoChonk・Hy4 へは変換スクリプトを流用できません（ハッシュ・次元・挿入層が異なります）。Qwen4 内の仕様は [QWEN4_35B.md](docs/QWEN4_35B.md)、Engram 実験コードは [`tools/ds4_to_qwen4_engram/`](tools/ds4_to_qwen4_engram/)。

## Hakua フォークと上流 Strata の違い

正本は **[zapabob/Strata](https://github.com/zapabob/Strata)** の `main` です。**[Niko1221/Strata](https://github.com/Niko1221/Strata)** **v0.2.40** までを取り込み、Muse MoE ツール、DSV41 分割パック、Universal GGUF ランナー、RustXNG / Hakua Memory / CPU TTS など Hakua 専用機能を維持します。挙動が同等のときは、実測で有利な Hakua 側（マルチ GPU 配置、MoE カーネル、分割ストレージ）を優先します。

| 項目 | 上流 | Hakua |
| --- | --- | --- |
| デスクトップ / Terminal | [v0.2.40](https://github.com/Niko1221/Strata/releases/tag/v0.2.40) インストーラー | **[v0.13.6b](https://github.com/zapabob/Strata/releases/tag/v0.13.6b)**（Control）。Host インストーラーは **0.13.6a**（再ビルド待ち） |
| 追加モデル | [MODELS.md](docs/MODELS.md) カタログ | `muse-glimmer`・`deepseek41`・`universal`・MoE-4 分割・Engram pack |
| アプリ内検索 | — | RustXNG **1.2.0** |
| 読み上げ | — | speech.cpp + Irodori；`ffmpeg` があれば **Ogg Opus** |
| 詳細エンジン UI | `adv.*` | 同一カタログ + GPU 役割 / 配置 UI |

導入: [HAKUA_INSTALL.md](docs/HAKUA_INSTALL.md)。マージ状況: [`_docs/2026-12-23_hakua-merge-goal-audit_Cursor.md`](_docs/2026-12-23_hakua-merge-goal-audit_Cursor.md)。

## 以前の Windows 配布物

[0.13.0 インストーラー](https://github.com/zapabob/Strata/releases/tag/v0.13.0) と [0.13.0a CUDA セット](https://github.com/zapabob/Strata/releases/tag/v0.13.0a) は旧版です。インストーラーは[公表済みの SHA-256](docs/data/hakua-v0.13.0.SHA256SUMS) と照合してください。署名はありません。モデル、設定、会話履歴は旧版と別に管理します。

[English](README.md) · [過去の配布記録](docs/HAKUA_RELEASE.md) · [技術資料](docs/AI_REFERENCE.md)
