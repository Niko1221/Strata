# Hakua / Strata（はくあ）

[English](README.md) · [Windows x64 v0.14.1](https://github.com/zapabob/Strata/releases/tag/v0.14.1) · [リリースノート](_docs/RELEASE_NOTES_v0.14.1.md)

Hakua は、PC 上で AI モデルを動かすデスクトップアプリです。チャットしながらメモリ使用量や生成速度を確認できます。OpenAI・Anthropic 互換 API を使って、同じ PC の別のアプリからも接続できます。

## Windows へのインストール

1. 上のリリースから `Strata-0.14.1-windows-x64-setup.exe` と `SHA256SUMS` をダウンロードします。手動配布の未署名ビルドです。
2. 保存先で PowerShell を開き、`Get-FileHash .\Strata-0.14.1-windows-x64-setup.exe -Algorithm SHA256` を実行します。ハッシュ全体が `SHA256SUMS` と一致することを確認してからインストーラーを開きます。
3. **Strata → Models** で GPU に合うエンジンとモデルを選びます。エンジンとモデルの重みは別途入手します。[必要な容量](docs/MODELS.md)と[対応ハードウェア](docs/AI_REFERENCE.md)を先に確認してください。

## 使い方

- **Chat**：入力欄の **＋ → Take a photo** からカメラを開き、撮影した画像を JPEG として添付できます。画像について質問するには視覚対応モデルを選んでください。
- **Settings**：アプリやモデルの設定を変更できます。[複数 GPU の設定](docs/MULTI_GPU.md)も参照してください。
- **Monitor**：モデルの状態、メモリ使用量、リクエスト履歴を確認できます。
- **Serving**：この PC だけで API を使う場合は `127.0.0.1` のままにします。

## 開発と検証

[GLM-5.4 の実験用 CUDA テスト](engine/tests/glm54/README.md)と GUI の画面遷移テストは別々に実行します。DFlash2 のパック検査だけでは投機的デコードの動作は確認できません。

Node 24.22.3 と Edge または Chromium を用意し、`app/host` で次を実行します。

```powershell
npm ci
npm run typecheck
npm run build
node tests/browser/hakua-nav-regression.mjs
npm run serve
```

別の端末で同じフォルダーを開き、`node scripts/pw-real-e2e.mjs` を実行します。接続先は既定で `http://127.0.0.1:8791` です。変更するには `STRATA_URL` を指定します。

[CLI](docs/TERMINAL_LAUNCH.md) · [ソースからの導入](docs/SOURCE_INSTALL.md) · [トラブル対処](docs/TROUBLESHOOTING.md) · [上流 Strata](https://github.com/Niko1221/Strata) · [MIT ライセンス](LICENSE)

各モデルには個別のライセンスが適用されます。
