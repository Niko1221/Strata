# 統合版の7ファミリーと4比較先の速度集計

保存済みの小さなJSON記録だけを読む。エンジン、GPU、重みにはアクセスしない。
既存の Muse 集計に対する互換差分 muse_peer_vocab.patch を適用し、同じ
tools/evolution に all_peer_bench.py と test_all_peer_bench.py を置く。
既定の Muse 語彙数と品質判定は変わらない。

~~~powershell
python tools/evolution/all_peer_bench.py
python tools/evolution/all_peer_bench.py receipt.json
python -m pytest -q tools/evolution/test_all_peer_bench.py tools/evolution/test_muse_peer_bench.py
~~~

引数なしではビルド未確認、全28組が未測定と表示される。終了コード0は、この記録で
全28組の prefill と decode がそれぞれ2.2倍以上の場合に限る。未達や欠測は1、
入力ファイルの形式エラーは2。quality は常に not_evaluated。モデル固有の課題、
教師強制のロジット一致、絵の目視確認、Muse の 2000/150 tok/s は別途評価する。

## 対象範囲

engine/src/program/generate.cpp の --families 分岐で出力し得る7種類を固定した。
実際の搭載状況はそのビルドの保存済み出力で指定する。搭載を確認できても、
モデルや量子化の対応、動作、比較先の有無までは分からない。

|識別子|この集計で使う model|出力条件|
|---|---|---|
|qwen4exp|Qwen3.8-Flash-Next または Qwen4-35B-A3B|常時。--geometry が flash_next または q4_lite|
|qwen35moe|Qwen3.6-35B-A3B または Ornith-1.5-35B-A3B|STRATA_HAVE_QWEN35|
|hy_v4_flash|Tencent Hy4-Flash|STRATA_HY4_FLASH_RUNS。CUDA の GGUF 経路|
|qwen35|Qwen3.8-27B|STRATA_ENABLE_Q38。フォークの Dense 経路|
|nemochonk|NemoChonk-Nano-95B-A7B|STRATA_HAVE_NEMOCHONK|
|muse-glimmer|Muse-Glimmer-1.5-30B|STRATA_HAVE_MUSE_GLIMMER|
|deepseek41|DeepSeek-V4.1-Flash-1017|STRATA_HAVE_DSV41|

表示名の根拠は engine/include/strata/artifact/model_family.hpp の model_family_title、
engine/dsv41/CMakeLists.txt、terminal/setup.py の DSV41_REPO。Q4 Lite と Ornith は
docs/MODELS.md、engine/include/strata/core/geometries/q4_lite.hpp も参照。
Inkling や Ling の別経路、全派生モデル、別形状、全量子化までは網羅しない。
1記録で判定するのは各ファミリーで選んだ1モデルと1入力のみ。別の入力や条件は別記録にする。

## 記録方法

次は構造を示す未測定の例。山括弧の値は実測したビルドの記録で置き換える。
families は同じバイナリの --families の1行を、順序を変えずに入れる。

~~~json
{
  "build": {
    "version": "<version>",
    "engine_sha256": "<sha256>",
    "geometry": "flash_next",
    "families": "qwen4exp qwen35moe hy_v4_flash qwen35 nemochonk muse-glimmer deepseek41"
  },
  "results": {
    "muse-glimmer": {
      "candidate": {"scope":"unmeasured"},
      "basalt": {"scope":"incompatible","reason":"quantization differs"},
      "maya": {"scope":"unmeasured"},
      "yasakani": {"scope":"kernel","reason":"only one kernel"},
      "leansonic": {"scope":"unmeasured"}
    }
  }
}
~~~

測定済みの場合、各欄を次のデータに置き換える。完全な合成例はテストの arm と receipt にある。

- scope は model。arch は行の識別子。engine は候補が strata、比較先は各欄の小文字名。
  各版の version と engine_sha256 を記録する。候補は build と一致させる。
  同じ実行ファイルを複数の比較先にしない。
- model は表の値。weights_sha256 は実際に読み込んだ重み全体のハッシュ。
  複数ファイルなら全シャードと付属重みを順序固定で記載した、同一形式のハッシュ一覧の
  SHA-256 を使う。変換前の出典だけで変換後の重みの同一性を証明できない。
  tokenizer_sha256 と全ハッシュは記録済みの小文字16進64桁を使う。
- date は同じ日付。system に同じPC、CPU、RAM、OSを記す。driver と runtime は版を含める。
  gpus は実行順に GPU名@0000:01:00.0 形式で列挙する。placement に層割り当てと
  CPU・RAMへの退避条件を書く。quant、kv、qsa、draft は Muse 集計と同じ指定方法。
- context は容量、vocab は実際の語彙数。prompt_ids に特殊トークン込みの全入力IDを
  512個以上入れる。max_new は32以上。batch は1、temperature は0、prefix_cache は false、
  timing は resident、window は prefill_first_decode_rest とする。エンジンを1本ずつ
  常駐させ、各試行でKVを初期化する。ロードとクライアント遅延は別計測とする。
- rows の各試行に prompt_ids_sha256、tokens、pp_ms、tg_ms が必要。
  実際に渡した入力IDを10進表記し、半角カンマでつないだASCII列の SHA-256 を残す。
  空白、改行、括弧は付けない。tokens は最後までの出力ID列。全試行で長さと内容を照合する。
  pp_ms は先頭予測まで、tg_ms は残る出力分。最初の1回をウォームアップに使い、
  続く3回以上の全試行で、入力数と出力数から1を引いた値をそれぞれの秒数で割り、
  フェーズごとに tok/s の中央値を取る。比較先の試行数も同じにする。

availability は unverified、not_advertised、advertised を分ける。比較先は未測定、
カーネルのみ、条件違い、不正な記録、候補なしを分け、比率は comparable の組だけに出す。
comparison_gaps は比較不能な組を示す。比較できても速度未達の組は relative と
speed_passed で判別する。入力元の真偽や実機の状態は自己申告のJSONだけでは検証できない。
実行ログ、版の記録、重みの照合記録、各試行の生データを別途保存する。
