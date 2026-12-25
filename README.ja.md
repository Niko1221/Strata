# Hakua / Strata（はくあ）

[English](README.md) · [ダウンロード](https://github.com/zapabob/Strata/releases) · [v0.14.1 プレビューの変更点](_docs/RELEASE_NOTES_v0.14.1.md) · [トラブル対処](docs/TROUBLESHOOTING.md)

Hakua は、手元の PC で AI モデルを動かすデスクトップアプリです。**Chat** で質問しながら、**Monitor** でメモリ使用量や生成速度を確認できます。OpenAI・Anthropic 互換 API を通じて、同じ PC の別のアプリからも利用できます。

## Windows x64 版の選び方

v0.14.1 は未署名のデスクトッププレビューです。更新前にチャットと設定をバックアップしてください。オールインワン版には NVIDIA GPU 用の CUDA 13.5 エンジン（Flash Next・Q4 Lite）を同梱しています。GPU ドライバーとモデルの重みは別途用意してください。先に[対応ハードウェア](docs/AI_REFERENCE.md)と[モデルの容量](docs/MODELS.md)を確認してください。

| 配布ファイル | 起動方法 |
| --- | --- |
| `Strata-All-in-One-v0.14.1-windows-x64-cuda135.zip` | 短いパスにすべて展開し、起動中の Strata を閉じて `Start-Strata.cmd` を実行します。 |
| `Strata-0.14.1-windows-x64-setup.exe` | 現在の Windows ユーザー用にインストールし、Strata を起動します。 |
| `Strata-0.14.1-windows-x64-portable.zip` | 新しいフォルダーに展開し、`Strata\strata-desktop.exe` を開きます。 |

ファイルを開く前に、同じリリースから `SHA256SUMS` を入手します。保存先で PowerShell を開き、ダウンロードした形式に対応する行を実行してください。表示された **Hash** の全桁を `SHA256SUMS` の同じファイル名の行と照合します。

```powershell
Get-FileHash .\Strata-All-in-One-v0.14.1-windows-x64-cuda135.zip -Algorithm SHA256
Get-FileHash .\Strata-0.14.1-windows-x64-setup.exe -Algorithm SHA256
Get-FileHash .\Strata-0.14.1-windows-x64-portable.zip -Algorithm SHA256
```

## Ubuntu 24.04 x86_64 版

Ubuntu 版は v0.14.1 のリリースに含まれていません。Ubuntu 24.04 上で `tools/release/build_ubuntu.py` を使ってビルドします。Ubuntu 用オールインワン版にはブラウザー用 GUI、Node、Control、CUDA 13.5 の両エンジンが含まれます。対応する NVIDIA ドライバーをインストールし、同じリリースからアーカイブと `SHA256SUMS` を入手してください。ダウンロード先で次のコマンドを実行します。

```sh
archive=Strata-All-in-One-v0.14.1-ubuntu-x86_64-cuda135.tar.gz
grep -F "  $archive" SHA256SUMS | sha256sum --check --strict - &&
mkdir strata-0.14.1 &&
tar -xzf "$archive" -C strata-0.14.1 &&
./strata-0.14.1/start-strata.sh
```

同じ PC のブラウザーで `http://127.0.0.1:8791` を開きます。使用中は端末を開いたままにし、終了時は端末で Ctrl+C を押してください。モデルの重みは別途ダウンロードします。

## 最初のチャット

1. インストーラー版とポータブル版では **Settings → Update engine** で GPU に合うエンジンを入手します。続いて各版共通で、**Models** で対応モデルを選びます。モデルの設定は **Settings** で変更できます。[複数 GPU の設定](docs/MULTI_GPU.md)も参照してください。
2. **Chat** で短い質問を送ります。写真について質問するときは視覚対応モデルを選び、**＋ → Take a photo** を開きます。映像が出たら **Capture** で JPEG を添付します。カメラが起動しないときは **Flip camera** で再試行できます。
3. **Monitor** でメモリ使用量とリクエスト履歴を確認します。別のアプリから使うときは **Serving** で接続先をコピーします。この PC 内で使う場合は `127.0.0.1` のままにします。

## GUI 回帰テストを実行する

Node 24.22.3 と Edge または Chromium を用意し、`app/host` で PowerShell を開きます。

```powershell
npm ci
npm run typecheck
npm run build
node tests/browser/camera-capture.mjs
node tests/browser/hakua-nav-regression.mjs
npm run serve
```

ホストを起動したまま、別の端末で `app/host` を開き、`node scripts/pw-real-e2e.mjs` を実行します。接続先が既定の `http://127.0.0.1:8791` と異なる場合は `STRATA_URL` を指定します。

Playwright で Chat、Models、Settings、Monitor、Serving の表示と、Hakua チャット、仮想映像を使った撮影を確認します。GPU での実推論は別途検証します。[GLM-5.4 の実験用 CUDA テスト](engine/tests/glm54/README.md)も参照してください。DFlash2 のパック検査だけでは投機的デコードの動作は確認できません。

[CLI](docs/TERMINAL_LAUNCH.md) · [ソースからの導入](docs/SOURCE_INSTALL.md) · [上流 Strata](https://github.com/Niko1221/Strata) · [MIT ライセンス](LICENSE)

各モデルには個別のライセンスが適用されます。
