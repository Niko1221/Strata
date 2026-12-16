# Strata Dense で Qwen3 を使う

手元の Qwen3 デンスモデルを 1 件ずつ、CPU または NVIDIA GPU で実行します。
デスクトップアプリや常駐サービスのモデル設定は変更しません。PrismML と
llama.cpp は使用しません。指定したデバイスで実行できない場合はエラーで終了します。

## Windows での使い方

64 ビットの Python 3.10 以上を使います。テキスト入力には `regex` が必要です。
配布 ZIP を展開し、`tools` フォルダーと `strata_dense.dll` のある場所で
PowerShell を開きます。信頼できる DLL のパスを指定してください。

モデルは自分で用意します。例では公式の
[Qwen3-0.6B-Q8_0.gguf](https://huggingface.co/Qwen/Qwen3-0.6B-GGUF/tree/23749fefcc72300e3a2ad315e1317431b06b590a)
を使います。ファイルの場所は手元のものに置き換えてください。

```powershell
$model = 'D:\Models\Qwen3-0.6B-Q8_0.gguf'
py -3 -m tools.strata_dense $model --inspect
py -3 -m pip install regex
py -3 -m tools.strata_dense $model --library .\strata_dense.dll --device cpu --context 512 --chat "日本語で短く挨拶してください。" --max-tokens 24
```

`--inspect` は重みを読み込まずにテンソルの名前、形状、データ型とファイル内の範囲を検査します。
`tensor_bytes` と `kv_bytes_per_token` × コンテキスト長の合計に加え、計算用の空き容量が必要です。
Windows では開始時に空き RAM が 3 GiB、空きコミットが 4 GiB を超える見込みか確認します。
実行中に他のプログラムが使うメモリは予測できません。

- CUDA 版では `--device cuda:0` で 1 枚目の GPU を指定できます。番号は CUDA から見える順です。
- `--chat` は Qwen3 の 1 ターン用の書式で思考をオフにします。`--prompt` ではそのまま続きを生成します。
  テキスト入力には GGUF 内の GPT-2 形式の語彙と `qwen2` の分割規則が必要です。
  分割規則は [Qwen3 の tokenizer.json](https://huggingface.co/Qwen/Qwen3-0.6B/blob/c1899de289a04d12100db370d81485cdf75e47ca/tokenizer.json) に合わせています。
- `--prompt-ids 1,2,3` では入力 ID から指定数の ID を生成します。停止トークンの処理は行いません。
  このモードと `--inspect` は Python 標準ライブラリだけで使えます。
- 出力は UTF-8 の JSON です。毎回、最もスコアの高いトークンを選びます。
  `load_s` はライブラリとモデルを読み込む時間、`inference_s` は入力処理と生成にかかった時間です。

## 対象範囲

単一の GGUF v3、`general.architecture=qwen3` のデンスモデルが対象です。
重みは F32、F16、BF16、Q8_0 と、128 要素単位の PQ2_0（型 142）、
PTQ1_0（型 143）を扱います。後者 2 種は各ブロックが 34、28 バイトの形式に限ります。
名前が同じでも別の型番号や異なる配列のモデルには使えません。
Hadamard 変換、分割 GGUF、MoE、Qwen3.8、Qwen4 には対応していません。
ヘッダー検査だけでは実行可否や出力品質は確認できません。

## ソースからビルドする場合

Strata ソースのルートから CMake 3.24 以上と Ninja を使います。
Windows では Visual Studio の x64 開発者用シェルを開きます。
GPU も使う場合は CUDA Toolkit を導入し、最初の行で `-DSD_CUDA=ON` を指定します。
ビルド先はソースとは別のフォルダーを選んでください。

```powershell
cmake -S engine/dense -B H:/Strata/builds/dense -G Ninja -DCMAKE_BUILD_TYPE=Release -DSD_CUDA=OFF
cmake --build H:/Strata/builds/dense --parallel 5
ctest --test-dir H:/Strata/builds/dense --output-on-failure
$env:STRATA_DENSE_TEST_LIBRARY = 'H:\Strata\builds\dense\strata_dense.dll'
py -3 -m unittest tools.strata_dense.test_dense
```

Python からは `from tools.strata_dense import Engine, inspect` で読み込み、
`with Engine(inspect(path), library, context=512, device="cpu") as engine:`
の中で `engine.generate([1, 2, 3], 8)` を呼びます。1 つのハンドルは同じスレッドで使い、
入力ごとに KV キャッシュが初期化されます。
## Q38 CUDA（別プロセス）

```powershell
py -3.12 -m tools.strata_dense model.gguf --q38-engine .\strata-q38.exe --prompt-ids 1,2 --control-vector-scaled "C:\vectors\a.gguf:0.5" --control-vector-layer-range 1 32 --cvec-mode project
```

対応する信頼済み Q38 実行ファイルを指定します。出力と終了コードは Q38 のものです。
範囲は1始まり・両端含む本体層のみ（MTP除外）。省略時は全本体層、モードは既定の project または add。
毎回新規セッションで重みを書き換えません。DLL、inspect、テキスト入力には適用できません。
