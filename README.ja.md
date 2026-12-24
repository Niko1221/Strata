# Hakua / Strata

![Strata Hakua / はくあ v0.13.7 · DeepSeek-V4.1 · Muse-Glimmer 30B MoE-4 · CUDA 13.5 · Multi-GPU](docs/assets/strata_hakua_v0_13_2_banner.png)

**リリース:** [v0.13.7b](https://github.com/zapabob/Strata/releases/tag/v0.13.7bb) · 上流ベース: [Niko1221/Strata v0.2.40](https://github.com/Niko1221/Strata/releases/tag/v0.2.40)（`715c2c3b1`） · [リリースノート](_docs/RELEASE_NOTES_v0.13.7.md) · [English](README.md)

> Windows x64 版は**署名なしの手動ビルド**です。ダウンロードしたファイルは実行前に SHA-256 を確認してください。モデルの重みは含まれません。

## v0.13.7 の主な更新

v0.13.7 は、上流 **v0.2.40** のカタログリスト、モデルピッカー、上級モードの機能設定を、Hakua 独自の機能と設定を一切失わずにマージしました。

### 上流 v0.2.40 のカタログリスト

- **DeepSeek-V4.1-Flash-1214** は公式 Hugging Face の 5 シャード **GSQ-RCO** ビルドに対応しました: `IQ1_S`（1.50 bpw, 96.71 GiB, 既定）、`IQ1_M`（1.75 bpw, 112.73 GiB）、`IQ2_XXS`（2.00 bpw, 129.27 GiB）。DSpark-3 ドラフター、Engram、Vision のファイル名も上流に合わせています。
- 上流 v0.2.40 のカタログ行とファミリ情報を取り込みました: DeepSeek-V4.1、Muse-Glimmer 1.5 30B、NemoChonk Nano 95B、Qwen4-35B-A3B、Qwen3.8-Flash-Next、Hy4-Flash、Ling-3.2-Air、Qwen3.6-35B-A3B / Ornith-1.5、Inkling 2 Mini。
- Hakua 独自の追加も同じカタログに残しています: `muse-glimmer`、`deepseek41`、Qwen4 `trunk40` 分割、DSV4.1 `trunk` / `engram` / `mtp` 分割、Universal GGUF ファミリ。

### モデルピッカー

- チャットの共通**モデルピッカー**は、ローカルのネイティブモデルと API モデルをまとめて表示し、ファミリごとに並べます。選択した行の Models ページをそのまま開きます（上流 `#7014`）。
- **Muse MoE / DeepSeek V4.1** を他のネイティブファミリと同じように選択できます。ピッカーと Models ページで GPU 配置を表示し、読み込み前に DeepSeek パックを確認します。
- Qwen4、Ling、NemoChonk、Glimmer、DeepSeek の選択肢には、上流 v0.2.40 の Models ページと同じソース別のコンテキスト、Effort、ドラフト、Vision の設定が表示されます。

### 上級モードの機能設定

- 上流の **Advanced** エンジン設定をカタログに含みます: `adv.rope`、`adv.ropeBase`、`adv.tensorSplit`、`adv.numa`、`adv.grammar`、`adv.logLevel`。
- 上流のモデル別サービング設定も、そのモデルが使う場合に表示されます: Effort 既定値、MTP / DSpark ドラフト、Loop (2 steps)、N-gram / Vision、並列リクエスト、KV キャッシュ形式、レイヤー分割、GPU 順序、メモリ予約。
- Hakua 独自の設定はそのまま残しています: マルチ GPU の役割とモデル配置、サービングポリシー、ネイティブ QSA インデクサー、DSV4.1 Engram コレクター、拒否方向プロジェクション、自動 / 活性化ステアリング、ローカルメモリの読み書き権限。

## この PC の独自機能

- Models で **Muse MoE / DeepSeek V4.1** を開き、**MoE-4** または **DeepSeek V4.1 Flash · 1214** を選びます。読み込み前に GPU 配置と必要なファイルを確認できます。
- 対応する Qwen3.8 Dense モデルは、PQ2_0 / PTQ1_0 や Spin8 / F16-K / Turbo-V キャッシュをネイティブ CUDA エンジンで扱います。Windows 版では外部の llama-server は不要です。
- 保存済みスキルと [Hakua Memory 0.5.1](https://github.com/zapabob/hakua-memory/releases/tag/v0.5.1) を使えます（ローカル harness の矛盾ガード付き）。[RustXNG 1.2.0](https://github.com/RustXNG/RustXNG/releases/tag/v1.2.0) は必要なときだけローカル起動します。Web 検索は選択した検索先へ送ります。
- 読み上げは [speech.cpp 0.20.0](https://github.com/nyosegawa/speech.cpp/releases/tag/v0.20.0) と [Irodori CPU for Windows 0.2.0](https://github.com/zapabob/irodori-CPU-windows/releases/tag/v0.2.0) に対応します。音声設定で v5 PDD GGUF を選びます。`ffmpeg` が PATH にあればアプリ内読み上げは **Ogg Opus**、なければ WAVE です。`STRATA_TTS_WAV=1` で WAVE 固定。CLI: `strata tts --engine irodori --status`。
- 長いモデルや複数 GPU 向けの分割ツール: `tools/hakua/muse_moe4_split.py`、`tools/evolution/qwen4_split_fast.py`、`tools/hakua/dsv41_split_gguf.py`、`tools/hakua/nemochonk_splitter.py`。詳細は [tools/hakua/README.md](tools/hakua/README.md)。

## インストールと上書き

まず [Windows インストールガイド](docs/HAKUA_INSTALL.md) を参照してください。この PC の既存インストール先は `C:\Strata\Apps\Strata-app-0.13.1-stage97` で、このツリーからビルドした v0.13.7 の Host / Control / デスクトップシェルを上書き配置しています。更新後はデスクトップのショートカットから Strata を再起動してください。

- 上流のインストーラーは [Niko1221/Strata](https://github.com/Niko1221/Strata/releases) にあります。このフォークの署名なし Windows 版アセットは [zapabob/Strata releases](https://github.com/zapabob/Strata/releases) にあり、[Strata-0.13.7-windows-x64-setup.exe](https://github.com/zapabob/Strata/releases/download/v0.13.7b/Strata-0.13.7-windows-x64-setup.exe)（NSIS 3.13、130,567,120 バイト、SHA-256 `85b0ee039375c0ab3bd72836ecb3eab60d960fe3cae8a7730774df9fcf58b100`）と [SHA256SUMS](https://github.com/zapabob/Strata/releases/download/v0.13.7b/SHA256SUMS) を公開しています。インストーラーはアプリシェル、Host、Control、Harness、Node、notices を含みます。GPU エンジンは別コンポーネントです。
- ダウンロードしたアーカイブやインストーラーは PowerShell の `Get-FileHash -Algorithm SHA256` で確認し、リリースの `SHA256SUMS` と完全一致するか照合してください。署名なしのインストーラーには Authenticode の配布者確認がありません。SmartScreen の警告を無理に回避しないでください。
- 手動上書きの前に設定とチャット履歴をバックアップしてください。モデルファイルとチャットはプログラムフォルダー外にあります。
- このリリースでビルドしたものと、この PC で検証した結果は [リリースノート](_docs/RELEASE_NOTES_v0.13.7.md) にあります。

## モデル

Windows では `strata.exe --families`、Ubuntu では `./strata --families` で、その実行ファイルが扱えるファミリを確認できます。`--family` には一覧の名前を指定します。NemoChonk は GGUF が `nemochonk`、`.strata` パックが `ncx` です。Qwen4 Lite は `--geometry` が `q4_lite` と返すビルドが必要です。サイズ、必要なメモリ、対応ハードウェアは [docs/MODELS.md](docs/MODELS.md) と [docs/AI_REFERENCE.md](docs/AI_REFERENCE.md) を参照してください。

<details>
<summary><b>DeepSeek-V4.1-Flash-1214</b></summary>

| 配布元 | 選択肢 |
| --- | --- |
| **ISTA-DASLab · GSQ-RCO** | IQ1_S（1.50 bpw, 96.71 GiB）、IQ1_M（1.75 bpw, 112.73 GiB）、IQ2_XXS（2.00 bpw, 129.27 GiB） |

同梱の補助: **DSpark-3 MoE ドラフター**（7.92 GiB、適応的に既定オン）、**Engram テーブル**（IQ4_NL GGUF 103.0 GiB、Q8_0 GGUF、公式 1214 MXFP8 safetensors 189.1 GiB）、**Vision**（`mmproj-DeepSeek-V4.1-Flash-1214-Q8_0` 0.48 GiB / `-BF16` 0.91 GiB）。

**12 GiB 以上の GPU** で NVIDIA、AMD、Intel Arc、Apple Silicon に対応し、RAM オーバーフローとホットエキスパート VRAM プールを自動で使います。

[モデルカード](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) · [ISTA-DASLab GSQ-RCO GGUF](https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF)

</details>

<details>
<summary><b>Meta Muse-Glimmer 1.5 30B</b></summary>

| 配布元 | 選択肢 |
| --- | --- |
| **ISTA-DASLab · 推奨** | GSQ-RCO IQ2_XS（10.23 GiB）、IQ2_S（10.99 GiB）、IQ3_XXS（11.76 GiB）、IQ3_S（12.52 GiB） |
| **Unsloth** | NVFP4（15.24 GiB）、UD-Q4_K_XL（14.61 GiB）、UD-IQ4_XS、UD-Q5_K_XL、UD-Q6_K_XL、Q8_0、BF16 |
| **Meta** | INT4-Q4_K（14.61 GiB） |

同梱のサイドカー: **DFlash-2 ドラフター**（1.53 GiB）と **Vision**（1.91 GiB）。Hakua では MoE-4 / CMoE Top-2 変換、QSA スパース注意インデクサー、DSV4.1 Engram コレクターも使えます。詳細は [docs/MUSE_MOE4.md](docs/MUSE_MOE4.md)。

[ISTA-DASLab GSQ-RCO GGUF](https://huggingface.co/ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF) · [Unsloth GGUF](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF) · [Meta GGUF](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF)

</details>

<details>
<summary><b>Mistral 5 NemoChonk Nano 95B A7B</b></summary>

| パック | サイズ | 向いた構成 |
| --- | --- | --- |
| **Strata Ultra** | 47.22 GiB | 最高品質（47 GiB VRAM + RAM） |
| **Strata Compact** | 35.53 GiB | 小さめの環境（40 GiB VRAM + RAM） |

オプションのサイドカー: **DMTP-5 ドラフター**（1.00 GiB）と **Vision**（1.62 GiB）。Hakua の **NemoChonkSplitter** は `dense`、`experts`、`shared`、`mtp`、`dflash2` に分割できます。詳細は [docs/NEMOCHONK.md](docs/NEMOCHONK.md)。

[Hugging Face の Strata パック](https://huggingface.co/strata-engine/NemoChonk-Nano-95B-A7B-Preview-Strata)

</details>

<details>
<summary><b>Qwen4-35B-A3B</b></summary>

| パック | サイズ | 向いた構成 |
| --- | --- | --- |
| **Strata Compact** | 11.49 GB | 12 GiB GPU |
| **Strata Balanced** | 22.64 GB | 24 GiB GPU |
| **Strata Ultra** | 28.08 GB | 32 GiB GPU |

**Unsloth:** UD-Q4_K_XL、UD-IQ4_XS、UD-IQ3_XXS。どのパックも 6 GiB GPU または 16 GiB の Mac から起動でき、メモリが多いほど速くなります。Hakua の `qwen4_split_fast.py` は融合 Qwen4 GGUF を `trunk40` に分割します。詳細は [docs/QWEN4_35B.md](docs/QWEN4_35B.md)。

[Hugging Face の Strata パック](https://huggingface.co/strata-engine/Qwen4-35B-A3B-Strata)

</details>

<details>
<summary><b>Qwen3.8-Flash-Next、Hy4-Flash、Ling-3.2-Air、Qwen3.6-35B-A3B / Ornith-1.5、Inkling 2 Mini</b></summary>

残りの上流 v0.2.40 カタログ行とサイドカーは、サイズ・必要なメモリ・リンク付きで [docs/MODELS.md](docs/MODELS.md) にあります。対応バックエンドと上限は [docs/AI_REFERENCE.md](docs/AI_REFERENCE.md) を参照してください。

</details>

## ソースからビルド

このチェックアウトでは、`C:\Strata\Dev\env.cmd` を読み込んだシェルで実行します（Rust、Node、Python、Visual Studio、CUDA 13.5 のパスが設定されます）。

```powershell
# Host（Node Web UI + engine host）
cd app\host
npm run typecheck
npm run build

# デスクトップシェル（Tauri）
cd ..\desktop\src-tauri
cargo build --release --features native-only

# 統合 CUDA 13.5 エンジン（既存の Ninja ビルドツリー）
C:\Strata\Dev\.venv\Lib\site-packages\cmake\data\bin\cmake.exe --build C:\Strata\Dev\output\muse-opt-build --config Release --parallel 5
```

エンジンのビルドツリーは `sm_86` と `sm_120a` 向けに設定されています。ビルド結果は `tools/packaging/package_engine.py` でエンジンコンポーネントに梱包できます。`tools/bump_hakua_product_version.py --check` は VERSION、パッケージ、CMake、インストーラー、ドキュメントの整合を確認します。

Hakua のエンジンは上流 v0.2.40 のファミリと Hakua の Muse / DSV4.1 エンジンを 1 つの `strata.exe` にまとめています。`strata-dsv41.exe`、`strata-glimmer.exe`、`strata-muse-glimmer.exe` は互換用コンポーネントです。

## この PC での検証

```powershell
# Host 対象テスト（カタログ、モデルピッカー、NativeSettings、dsv41、エンジンタブ）
cd app\host
node scripts\test.mjs tests\model-picker.test.mjs tests\chat-model-picker.test.mjs tests\qwen4-family-picker.test.mjs tests\native-settings.test.mjs tests\native-settings-file.test.mjs tests\native-settings-response.test.mjs tests\engine-tab.test.mjs tests\dsv41-catalog.test.mjs tests\catalog-registered.test.mjs tests\french-catalog.test.mjs tests\languages-and-catalog.test.mjs tests/glimmer-catalog.test.mjs tests/nemochonk-catalog.test.mjs

# リポジトリ検証
python tools\bump_hakua_product_version.py --check
python tools\release_manifest.py --check
python tools\check --only docs
python tools\check --only host-build
```

このリリースビルドでの実行結果は [_docs/2026-12-24_hakua-0137-release_Cursor.md](_docs/2026-12-24_hakua-0137-release_Cursor.md) に記録しています。

## Hakua フォークと上流 Strata

正本は **[zapabob/Strata](https://github.com/zapabob/Strata)** の `main` です。**[Niko1221/Strata](https://github.com/Niko1221/Strata)** の **v0.2.40**（`715c2c3b1`）までを取り込み、Muse MoE ツール、DSV4.1 分割パック、Universal GGUF ランナー、RustXNG / Hakua Memory / CPU TTS、マルチ GPU 配置とサービング設定を残しています。

| 項目 | 上流 | Hakua |
| --- | --- | --- |
| リリース | [v0.2.40](https://github.com/Niko1221/Strata/releases/tag/v0.2.40) | **[v0.13.7b](https://github.com/zapabob/Strata/releases/tag/v0.13.7bb)**（署名なし手動 Windows ビルド） |
| カタログ | v0.2.40 のファミリと行 | 同じ行 + `muse-glimmer`、`deepseek41`、`universal`、MoE-4 / ロール分割 |
| モデルピッカー | 共通チャットピッカーと Models ページ | 同じピッカー + Muse MoE / DeepSeek V4.1 項目と GPU 配置パネル |
| 上級設定 | `adv.*` エンジン設定 + モデル別サービング設定 | 同じ設定 + GPU 役割、サービングポリシー、QSA / Engram、ステアリング、メモリ設定 |
| Web 検索 / 読み上げ | — | RustXNG 1.2.0、speech.cpp + Irodori、`ffmpeg` があれば Ogg Opus |

## ドキュメント

- [Windows インストールと上書き](docs/HAKUA_INSTALL.md)
- [モデル一覧](docs/MODELS.md) · [AI リファレンス](docs/AI_REFERENCE.md) · [マルチ GPU](docs/MULTI_GPU.md)
- [Terminal 起動](docs/TERMINAL_LAUNCH.md) · [トラブルシューティング](docs/TROUBLESHOOTING.md) · [ソースインストール](docs/SOURCE_INSTALL.md)
- [Hakua リリース履歴](docs/HAKUA_RELEASE.md) · [Hakua Memory harness](terminal/serve/MEMORY_HARNESS.md) · [MIT ライセンス](LICENSE)

ローカルの OpenAI / Anthropic サーバーは、ネットワーク公開が不要なら `127.0.0.1` のままにしてください。モデルのライセンスはこのリポジトリの MIT ライセンスとは別です。
