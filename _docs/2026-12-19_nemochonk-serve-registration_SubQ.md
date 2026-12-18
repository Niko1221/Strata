# NemoChonk serve registration and benchmark

## 概要
NemoChonk-Nano-95B-A7B を terminal/serve に登録し、`strata-nemochonk.exe --serve` を
OpenAI 互換 HTTP エンドポイントで提供できるようにした。HTTP 経路は実モデルで
エンドツーエンドに動作する（実際の T/DONE 応答、usage、timings を確認）。
ただし H: の IQ1_S モデルファイルは不完全で、実ベンチマーク値は参考値に留まる。

## 背景・要求
- `strata-nemochonk.exe` は READY/PP/T/DONE の行プロトコルを既に話す。
- serve には family ごとの "kind"（エンジンバイナリ判定・引数・拒否機能）がある
  （hy4_kind / inkling_kind / ling32_kind / qwen4_kind）。
- NemoChonk は serve/frontend.py にテンプレート判定（nemochonk_dialect）だけがあり、
  kind と family 配線が無かった。
- `data/nemochonk-sources.json` の `released` は false、setup のカタログは
  `available: false` + UNAVAILABLE_REASON。

## 前提・判断
- **モデルファイルの完全性**: H:\Strata\models\nemochonk-iq1s\...\...IQ1_S.gguf は
  HF キャッシュの期待 SHA-256 (`3ae22497...82aff`) と一致しない
  （実測 `49d93bf6...95b19`）。F32/F16 テンソルに数 MB 単位のゼロ領域があり、
  実モデルの logits は全要素 0.0 になる（argmax=0=<unk>）。
  これはダウンロード不完全の痕跡であり、モデルファイルは変更していない。
- **カタログはフリップしない**: `strata-nemochonk` は同梱のエンジンコンポーネントとして
  配布されておらず、`released: true` にすると、通常インストールでは実行できない
  21.9 GB のダウンロードを案内してしまう。インストーラ側の NemoChonK 導線も
  `fail()` のまま（setup.py:17552-17554）。エンジン配布が整った時点で
  `released` / `available` / UNAVAILABLE_REASON を同時に更新する。
- **トークナイザ**: GGUF の `tokenizer.ggml.pre` は `tekken-num3`。strata_tokenizer は
  tekken 系を拒否していたため、llama.cpp master の
  `LLAMA_VOCAB_PRE_TYPE_TEKKEN_NUM3` の正規表現を転記して追加した
  （語彙 261,144 通常トークンとの照合で tekken 系の分割と整合、qwen35 は不整合）。

## 変更対象ファイル
- `terminal/tools/strata_tokenizer.py`
  - `TEKKEN_NUM3_PATTERN` を追加、`pre_tokenizer_kind()` が `tekken` / `tekken-num3` を
    `"tekken"` に対応付け、`Tokenizer.__init__` で同パターンをコンパイル。
- `terminal/serve/nemochonk_kind.py`（新規）
  - `ARCH="nemochonk"`, `EXE_PREFIX="strata-nemochonk"`,
    `is_nemochonk(cfg)`, `is_nemochonk_exe(exe)`, `model_path(cfg)`,
    `engine_args()`（設定の引数をそのまま返す）, `refuse()`（logprobs / logit_bias は 400）。
- `terminal/serve/server.py`
  - kind の import、`StrataEngine.nemochonk_engine`、`--model` の model_path 認識、
    `_adapter_args` の早期分岐（Flash-Next の drafter / VRAM / tuning 引数を付けない）、
    drafter リトライ・control vector・保存 tuning のスキップ、
    `Service.nemochonk` と `set_family("nemochonk")`、`refuse()` の呼び出し。
- `terminal/serve/test_nemochonk_kind.py`（新規、4 テスト）

## 実装詳細
- serve は `[exe, "--serve", *args]` でエンジンを起動する。NemoChonk の設定は
  `args = ["--model", <gguf>, "--ctx", <N>]` のみで、runner の CLI と一致する。
- READY 行の `<ctx>` から serve の最大コンテキストが決まる（32768 で確認）。
- family を `nemochonk` に設定することで、出力パーサが「推論マーカー無し＝最初から本文」
  モードになり、`reasoning_content` ではなく `content` にトークンが入る。
- 生成は runner 側が `tokenizer.ggml.eos_token_id` で停止する。
- GEN キーは runner が temperature/top_p/top_k/min_p/penalty 系/seed を解釈し、
  未知キーは無視する。serve の汎用キー送出はそのまま使える。

## 実行コマンド
```
# tokenizer 抽出（モデルは読み取りのみ）
py -B tools\strata_tokenizer.py --gguf <IQ1_S.gguf> --out H:\Strata\bench-nemochonk --check

# サーバ（loopback、API キー無し）
python -B -m serve.server --engine strata --config H:\Strata\bench-nemochonk\nemochonk-run.json --port 18510 --no-api-key

# ベンチ（base-url は /v1 を付けない: スクリプトが /v1/chat/completions を付ける）
python -B tools\hakua\hakua_1m_pagoda_bench.py --base-url http://127.0.0.1:18510 --model nemochonk \
    --engine-label nemochonk --suite pelican --repeats 3 --out-dir H:\Strata\bench-nemochonk
```

## テスト・検証結果
- `serve/test_nemochonk_kind.py`: 4 passed。
- `serve/test_nemochonk_dialect.py`: 6 passed。
- 他 family の dialect テスト: 117 passed, 4 failed。失敗は hy4/inkling のテンプレート
  描画テストで、今回触れていないファイル（frontend/hy4_dialect）の既存失敗。
- 実モデル HTTP: `POST /v1/chat/completions` が 200。
  - 16-token プロンプト: prompt 133 s（約 8.3 s/token）、生成 1 token。
  - 2 token 生成時: decode 約 3.9 s/token（0.26 tok/s）。
  - 返答本文は `<unk>`（モデルファイルが不完全なため）。
- tiny フィクスチャ `tiny-nemochonk.gguf` でベンチスクリプト全体を検証:
  TTFT 306-795 ms、レポート生成まで成功（計測経路の健全性確認）。
- 実モデル pelican（--repeats 3）はバックグラウンド実行中（1 trial あたり数時間）。

## 残留リスク
- **モデルファイルが不完全**（SHA-256 不一致、ゼロ領域）。数値は速度計測としてのみ意味があり、
  NIAH/SVG の品質判定は無効。完全なファイルでの再実行が必要。
- CPU reference forward は非常に遅い（prefill 約 8-10 s/token、decode 約 3.9 s/token）。
  1M 級の pagoda は非現実的で、--max-context での制限が必要。
- `bench` スクリプトは `--base-url .../v1` を渡すと `/v1/v1/chat/completions` になる
  （hakua_1m_pagoda_bench.py:138）。base-url はホストのみ指定する。
- tekken-num3 の pre-tokenizer は llama.cpp の正規表現の転記であり、HF tokenizer.json との
  ビット単位比較はしていない（round-trip は通過）。
- `ssm_norm` を per-head スライスで適用する解釈は、テンソル幅とレイアウト表からの導出。

## 次の推奨アクション
- IQ1_S ファイルを（非破壊な別名コピーとして）完全なものに差し替え、SHA-256 を確認してから
  ベンチマークを再実行する。
- `strata-nemochonk` を配布エンジンコンポーネントに含める設計が決まったら、
  nemochonk-sources.json の released、setup の available、UNAVAILABLE_REASON、
  strata_mcp の表示、該当テストを一度に更新する。
- 実装ログ: 本ファイル。
