# Native QSA indexer defaults on all engines (Hakua)

## 概要

QSA 対応エンジン（flash_next 系 `strata`、SYCL/Metal ホスト、ファミリ dispatch）で、従来 `--native` プリセット時のみ有効だった **native QSA indexer**（＋ **native QSA** ノルム/ゲート、**native RoPE**）を規定オンにした。`q4_lite` ジオメトリは対象外。

## 背景・要求

ユーザー指示「すべてのエンジンに QSA インデクサーつけて」。Hakua の他フラグ（`STRATA_HAKUA_EVOLVE` ブロック）と同様、明示 `=0` でのみオフ。

## 前提・判断

- ランタイムスイッチ: `STRATA_NATIVE_QSA_INDEXER`（未設定または `1` → オン、`0` → オフ）。
- CLI で `--native-qsa-indexer` / `--native-qsa` / `--native-rope` を付けた場合はユーザー指定を尊重（オフにするには将来専用フラグが必要だが、現状は未指定＝オン）。
- DSV41 は QSA レイヤを持たないが、Hakua evolve 時に env だけ `STRATA_NATIVE_QSA_INDEXER=1` をセット（統一ポリシー）。

## 変更対象ファイル

| ファイル | 内容 |
|---------|------|
| `engine/include/strata/kernels/native_qsa_indexer.hpp` | `hakua_apply_*` 宣言 |
| `engine/src/kernels/native_qsa_indexer_defaults.cpp` | 共有実装（CUDA/HIP/SYCL/Metal） |
| `engine/src/program/generate.cpp` | main / `--family` / CLI デフォルト |
| `engine/sycl/src/program/generate.cpp` | 同上（SYCL） |
| `engine/src/dsv41/ds4_main.cpp` | Hakua env |
| `engine/cmake/strata_gpu_engine.cmake` | `strata_engine` に cpp 追加 |
| `engine/metal/CMakeLists.txt` | `strata_metal_host` |
| `engine/sycl/CMakeLists.txt` | `strata_engine` |
| `engine/src/kernels/cuda/kv_stream.cu` | （前ターン）`probe_block_fast` に `skip` 引数 |

## 実装詳細

- `hakua_apply_native_qsa_indexer_defaults()`: プロセス開始直後にカーネル側フラグを true。
- `hakua_apply_native_qsa_indexer_generate_defaults()`: `Options` の `native_*` をセッション初期化前に true（CLI 未指定時）。

## 実行コマンド

```bat
call C:\Strata\Dev\env.cmd
cd /d C:\Strata\Dev\output\muse-opt-build
cmake --build . --target strata strata-dsv41 -j 5
```

## テスト・検証結果

- `kv_stream.cu` / `native_qsa_indexer.cu` はビルドキューでコンパイル開始を確認（2026-12-23、タスク 969691）。フルリンク完了はビルド進行中。

## 残留リスク

- `q4_lite` 以外の個別ファミリ exe が `generate.cpp` を経由しない場合は、同様の `hakua_apply_*` 呼び出しが必要か要監査。
- ビルド全体・`python tools/check` は未実行。

## 次の推奨アクション

1. muse-opt-build の `strata` / `strata-dsv41` リンク完了確認。
2. コミット・エンジン 0.13.6 パッケージ・上書きインストール。
3. `STRATA_NATIVE_QSA_INDEXER=0` でのオフ smoke。