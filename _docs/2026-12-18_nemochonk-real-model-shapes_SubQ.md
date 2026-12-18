# NemoChonk real-model shape fixes (IQ1_S)

## 概要
`strata-nemochonk`（NemoChonk CPU reference forward）が実モデル
`NemoChonk-Nano-95B-A7B-Preview-Uncensored-IQ1_S`（21.90 GB）を実行できるよう、
forward が要求するテンソル長を推測定数から geometry/config 由来の値へ修正した。
最終的に `--tokens 1,2,3 --n 1` が `gen: 0` を出力（exit 0）。

## 背景・要求
- `engine/src/nemochonk/` の runner は存在するが、開発時の推測 shape が実 GGUF と一致せず実行できなかった。
- 直前の失敗: `blk.0.ssm_norm.weight is not a vector of 64`（実テンソルは 1536 要素）。
- 実モデル metadata（GGUF header）: 40 layers, hidden 3072, head_count 16,
  ssm.group_count 24, ssm.state_size 128, ssm.time_step_rank 24, ssm.inner_size 1536,
  conv_kernel 4, hyper_connection.count 3, 512 experts top-10, latent 768, shared 1。

## 前提・判断
- `ssm_norm.weight` は `[1536,1,1,1]` = `ssm.inner_size` = `gr_ * sv_`。
  `family_layout.hpp` のレイアウト表も `{V}` と宣言している。
  → 1 head 分（`sv_` = 64）ではなく全 value 幅（`gr_ * sv_`）を要求し、
  per-head RMS norm は head h のスライス `sn + h * sv_` を使う。
- 監査中に attention KV キャッシュのレイアウト不整合を発見:
  バッファは `cap * kvw` だが、書き込み/読み出しは位置 p の K を `p*kvw`、
  V を `p*kvw + kvw` に置く（= 1 位置 2 ブロック前提）。
  そのため p の V が p+1 の K で上書きされ、pos = cap-1 では V 書き込みが
  バッファ末尾の 1 ブロック外（heap overflow）になる。
  → 確保・reserve を `2 * ... * kvw` にし、インデックスを `2 * pos_ * kvw` 基準に統一。
- 他 family のコードは一切変更していない。

## 変更対象ファイル
- `engine/include/strata/nemochonk/forward.hpp`
  - `gdp()`: `ssm_norm.weight` を `gr_ * sv_` で要求、head ごとに `sn + h * sv_`。
  - attention KV: 確保/reserve/書き込み/読み出しを `2 * kvw` ストライドに修正。
- `engine/src/nemochonk/nemochonk_main.cpp`（作業ツリー既存の変更、そのまま使用）
  - `GgufWeights::vec()`: trailing 1 padding（`[n,1,1,1]`）を許容。

## 実装詳細
- `need_vec(tn(l, "ssm_norm.weight"), gr_ * sv_)`。
- `rms_norm(o.data() + h * sv_, sn + h * sv_, sv_, rms_eps)`。
- `kv_[l]` サイズ `2 * cap * kvw`、K: `2*pos_*kvw`、V: `2*pos_*kvw + kvw`、
  read も同じストライド。

## 実行コマンド
```
cmake --build H:\Strata\nemochonk-build --target strata-nemochonk nemochonk_forward_test -j 5
  (vcvars64 + CUDA_PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.5)
H:\Strata\nemochonk-build\nemochonk_forward_test.exe
H:\Strata\nemochonk-build\strata-nemochonk.exe --model <IQ1_S.gguf> --tokens 1,2,3 --n 1
```
テンソル調査: `py H:\Strata\ple_tensor_types.py <gguf>`、
metadata dump: `H:\Strata\nemochonk-build\dump_meta.py`。

## テスト・検証結果
- `nemochonk_forward_test.exe`: ALL PASSED（10 チェック、KV 修正後も再実行して通過）。
- 実モデル実行（KV 修正前 / 修正後とも）:
  `strata-nemochonk: NemoChonk-Nano-95B-A7B: 40 layers, hidden 3072, 8 attention / 32 GDP mixers, 512 experts top-10, latent 768`
  `gen: 0`
  exit 0。

## 残留リスク
- 生成トークンが正しいかは外部リファレンス実装との数値比較をしていない
  （shape が合い、有限の logits から greedy で 1 token 出るところまでを確認）。
- IQ1_S / Q2_K の dequant は既存 quant 層の実装依存。
- 1 token あたりの実行時間は遅い（scalar CPU path、output 262144 行の Q8_0 が支配的）。
- `ssm_norm` を per-head スライスで適用する解釈は、テンソル幅とレイアウト表からの導出であり、
  リファレンス実装のコードで裏づけてはいない。

## 次の推奨アクション
- llama.cpp 等の NemoChonk 対応実装と logits を比較して数値一致を確認する。
- serve モード（`--serve`）での複数ターン・長文での KV 動作を確認する。
