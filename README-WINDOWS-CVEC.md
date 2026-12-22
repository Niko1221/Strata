# Mistral 5 Nano Compact uncensored化（公式Strata nemochonkへのcvec移植）

公式Strataのnemochonkエンジンに、alesha-proフォーク（`mistral5-nano-sm86`）の
NCV1コントロールベクタ（cvec）実装だけを移植したパッチです。
公式Compactパック（35.53GiB）＋1MBのベクタファイルで、重みを一切変えずに
拒否方向だけを射影で消します。`--cvec`を付けなければ従来と完全に同じ動作です。

対象環境: Windows / RTX 4060 Ti 16GB（sm_89）/ RAM 32GB

## 中身

- `nemochonk-cvec.patch` — 公式Strata（commit `7c98495`）へのパッチ（8ファイル、+296/-5行）
- `patched/` — パッチ適用済みの変更ファイル一式（パス保持）
- `mistral5-nano-cvec-uncensored.ncb` — NCV1ベクタ（1,032,704 bytes、sha256検証済み）
- `LICENSE-mistral5-nano-cvec.md` — ベクタのライセンス（Mistral 5 Ecosystem Open-Weight）
- `build-windows.bat` — Windowsビルド用スクリプト

移植元: alesha-pro/Strata branch `mistral5-nano-sm86` commit `5876228`（MIT）。
sm_86専用カーネルとTP=4関連は持ってきていません。

## 移植したもの

| ファイル | 内容 |
|---|---|
| `nc_kernels.cuh` | `nc_cvec_project`宣言＋NCV1ローダ（共有） |
| `nc_kernels.cu` | 射影カーネル本体（rank 3高速パス＋汎用） |
| `nc_engine.hpp/.cu` | safetensors/GGUF経路: opts、ブロック毎アップロード、各wide write直後に射影 |
| `nc_main.cpp` | `--cvec / --cvec-scale / --cvec-layers` |
| `ncx/ncx_main.cu` | **Compactパック（.strata）経路**: 同上＋prefill_super対応 |
| `nc_unit_test.cpp` | alesha側の射影テストを移植 |
| `CMakeLists.txt` | ncxターゲットにWindows用ws2_32＋MSVC共有ランタイム |

重要な注意: Compactパックを実行するのは`strata-nemochonk`（nc_main）ではなく
**ncxランタイム**です。そのためncx側にも移植してあります。
cvec有効時は、残差書き込みと次の読み出しを融合する最適化
（wide-step / fuse2）を自動で無効化します（射影後のストリームを読む必要があるため）。
速度への影響は小さいはずですが、実機未測定です。

## Windowsビルド手順

前提: Visual Studio 2022（C++ワークロード）、CUDA Toolkit 12.x、CMake 3.24+、Git

```bat
git clone https://github.com/Niko1221/Strata.git
cd Strata
git apply ..\nemochonk-cvec.patch
cmake -S engine\src\nemochonk -B build-nc -DCMAKE_CUDA_ARCHITECTURES=89
cmake --build build-nc --config Release --target ncx nc_unit_test
```

または同梱の`build-windows.bat`をStrataフォルダの隣に置いて実行。
生成物: `build-nc\Release\ncx.exe`（Compact用）、`nc_unit_test.exe`

まず単体テストで射影カーネルを確認:

```bat
build-nc\Release\nc_unit_test.exe
```

`[PASS] NCV1 orthogonal projection and scaling` が出ればカーネルは正常です
（他のテストも全部走ります。GPU必須）。

## 起動（Compact uncensored）

```bat
ncx.exe --serve --model NemoChonk-Nano-95B-A7B-Compact.strata --ctx 32768 --ram-gib 30 --cvec mistral5-nano-cvec-uncensored.ncb --cvec-scale 0.7
```

- `--cvec-scale 0.7` はalesha-proが校正した値です。ベクタ内の強度は1.15なので
  実効0.805。強くしたい場合は0.85〜1.0、弱めたい場合は0.5あたりで調整。
- 起動ログに `[nc] cvec: 28/40 active blocks, max rank 3, scale 0.700, layers 0..39`
  が出れば読み込み成功（対象はブロック8〜35）。
- Strataアプリ経由で起動している場合は、エンジン実行ファイルを自前ビルドの
  `ncx.exe`に差し替え、追加引数に `--cvec ... --cvec-scale 0.7` を足してください。
  アプリ側の追加引数欄の有無は未確認です。確実なのは上記の直接起動です。

safetensors/GGUF版を使う場合（59GiB級、16GB+32GBでは非推奨）:

```bat
strata-nemochonk.exe --model <dir> --chat "..." --cvec mistral5-nano-cvec-uncensored.ncb --cvec-scale 0.7
```
（こちらは`--target strata-nemochonk`もビルドしてください）

## 動作確認のしかた

1. `--cvec`なしで起動し、通常の応答を確認（従来動作）
2. `--cvec ... --cvec-scale 0.7`で起動し、ログのcvec行を確認
3. 同じプロンプトで拒否が減っているか比較。scaleを0にすると
   ベクタ読み込み自体は行われますが射影は無効（全ブロック非アクティブ）になります

## 検証済み / 未検証

検証済み（Linux VM、GPUなし）:
- ベクタファイルのsha256が配布元のSHA256SUMSと一致
- NCV1ヘッダ解析: 40ブロック / dim 3072 / max rank 3 / 有効28ブロック（8〜35）、
  強度1.15、ファイル末尾まで正確に消費
- ローダ単体テスト（ホストコンパイル＋実行）: 読み込み、scale適用、
  レイヤ範囲フィルタ、dim不一致の棄却
- `nc_main.cpp`と射影テスト関数の構文チェック（スタブCUDAヘッダ使用）

未検証（実機Windows / 4060 Tiが必要）:
- nvccでの実ビルド（このVMにCUDAツールキットなし）
- Compactパックでの実推論、速度、拒否率の変化
- DMTP-5ドラフタ側は射影していません（alesha版も同様）。
  受理率が下がる場合は`--spec 0`等でドラフトを切って比較してください
- Strataアプリからの追加引数渡し

## ライセンス

- Strata本体・移植コード: MIT（Copyright (c) 2026 Niko1221 and the Strata contributors）。
  移植箇所にはalesha-pro/Strata由来である旨をコメント明記済み
- ベクタファイル: Mistral 5 Ecosystem Open-Weight License（同梱LICENSE参照）。
  再配布する場合はそちらの条件に従ってください。
  入手元: https://huggingface.co/alesha-pro/Mistral-5-Nano-95B-A7B-Uncensored-Strata
  （`mistral5-nano-cvec-uncensored.ncb`のみで可、59GiBの重みは不要）
