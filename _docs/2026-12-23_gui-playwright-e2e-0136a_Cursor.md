# GUI Playwright E2E + v0.13.6a タグ

## 概要

ステージ Host で 5 ルート Playwright 回帰を実行し、`hakua-nav-regression` を修正のうえ PASS。製品バージョンを **0.13.6a** に上げ、タグ **v0.13.6a** と GitHub Release を作成。

## 背景・要求

ユーザー依頼: GUI の Playwright E2E 回帰後、**0.13.6a** としてタグ付けリリース。

## 検証

| コマンド | 結果 |
|----------|------|
| Stage host `http://127.0.0.1:8791` + `node app/host/scripts/pw-real-e2e.mjs` | PAGE_ERRORS **0**（chat/models/settings/monitor/serving） |
| `node app/host/tests/browser/hakua-nav-regression.mjs` | **PASS** |

## 変更

- `app/host/scripts/pw-real-e2e.mjs` — 新規。SPA は `/` ロード後 hash 遷移。
- `app/host/tests/browser/hakua-nav-regression.mjs` — `/api/native/downloads` モック（空 `{}` で `downloads.items` が undefined になる不具合回避）。
- `VERSION`, `docs/data/release.json`, Host/Desktop/control VERSION → **0.13.6a**（engine コンポーネントは **0.13.6** のまま）。

## 残留リスク

- ステージ `dist` は旧 About 表記（v0.13.4）のまま。再ビルド Host で **0.13.6a** 表示。
- インストーラー未署名、`windows_qualified: false` — アセットなしドラフト想定。
- `engine/src/universal_gguf/universal_gpu.cu` 等は本コミットに含めず。

## 次の推奨アクション

- Host `npm run build` → stage 上書き。
- モデルピッカー / CHiPS Glimmer カタログ（別イシュー）。