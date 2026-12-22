# Hakua ブランドアイコンへの全面変更

- 日付: 2026-12-19
- 実装AI: OpenCode
- 対象: Strata / Hakua (v0.11.x ツリー)

## 概要

デスクトップアプリ・Windows インストーラー・Web UI・ターミナルサーバーページ・
ランディングページの全アイコンを、Hakua ブランドアート（魚眼超接写マスコット）へ
差し替えた。単一のマスター画像から再生成できるパイプラインを追加し、全出力の
SHA-256 を manifest に記録した。

## 背景・要求

- ユーザー要求: 「アイコンをHakuaのブランドイメージに全面変更」（添付アート提示）。
- 添付画像はチャット上にのみ存在しツールから読み出せないため、ユーザーが
  `C:\Users\downl\Downloads\はくあ魚眼超接写.webp` に保存したものを使用した
  （ユーザー確認済み: 「添付画像をリポジトリに保存」方式を選択）。
- AGENTS.md の必須前提: `C:\Users\downl\_docs\prompts\CLAUDE-FABLE-5.md` は
  **存在しない**（`C:\Users\downl\Downloads\CLAUDE-FABLE-5.md` も無し）。
  ブロッカーとして記録し、より厳格な適用ルール
  （PC-wide AGENTS.md / SOP Common MILSPECLLMOps / 実装開始ゲート）の元で作業した。

## 前提・判断

- マスターは正方形 1600x1600 (RGB, 不透明黒背景) なので、全サイズを
  Pillow LANCZOS の単純縮小で生成（正方形クロップ不要）。
- favicon.svg はラスター 32px を base64 埋め込みした SVG ラッパー
  （ベクター再現は不可能なため）。
- アプリ内 UI のロックアップ/マーク（`strata-mark-*.svg`, `strata-lockup-*.svg`）は
  「アイコン」ではなく UI ブランド要素なので今回は変更しない。
- `tools/packaging/full_assets.py` は「提供ブランドアートを使わない独立的な
  パッケージ用フィクスチャ」として設計されており、Hakua 本体の配布アイコン
  経路ではないため変更しない。

## 変更対象ファイル

- 追加: `app/host/public/brand/hakua-icon-master.png`（マスター）
- 追加: `app/host/scripts/prepare-hakua-icons.py`（再生成スクリプト）
- 追加: `app/host/public/brand/hakua-icon-manifest.json`（出所・ハッシュ記録）
- 変更: `app/desktop/src-tauri/icons/` 配下の全 PNG（60 ファイル）
  - `icon.png`, `icon.ico` (16/24/32/48/64/128/256), `icon.icns` (最大 1024)
  - `32x32.png`〜`128x128@2x.png`, `Square*Logo.png`, `StoreLogo.png`
  - `android/mipmap-*/ic_launcher{,_round,_foreground}.png`
  - `ios/AppIcon-*.png`
- 変更: `app/host/public/` の
  `favicon{,-dark}-{16,32,48}.png`, `favicon.svg`,
  `apple-touch-icon.png`, `icon-192.png`, `icon-512.png`
- 変更: `terminal/serve/web/favicon.svg`
- 追加: `docs/media/favicon.ico`（docs/index.html が参照していた欠落ファイル）
- 変更: `app/desktop/scripts/make-icons.mjs`
  （旧 Strata マークを描画して上書きする危険を除去し、Hakua マスターを
  ラスタライズする実装へ変更。CLI・出力名は同一）

## 実装詳細

`prepare-hakua-icons.py` は
- Tauri アイコン木の既存 PNG を「既存と同サイズ」で再生成（レイアウト不変）
- ICO / ICNS / Web favicon / SVG ラッパー / docs favicon を生成
- マスターと全出力の SHA-256 を `hakua-icon-manifest.json` に記録

を 1 コマンドで行う: `py app/host/scripts/prepare-hakua-icons.py`

マスター SHA-256:
`99a801204b422bccb5f11449e2e50c0ea4d41ea854ba9eb2d580b2d263dec10c`

## 実行コマンド

- `py app\host\scripts\prepare-hakua-icons.py` → 63 出力を再生成
- ICO/ICNS/PNG のサイズ検証（Pillow で各フレームを再オープン）
- `npm test --prefix app/host` → 初回は Node の CA フラグ競合
  (`--use-openssl-ca` と `--use-system-ca` の同時指定) で即失敗。
  `NODE_OPTIONS` を空にして再実行 → 無出力のまま長時間停止したため中断。
  `node scripts/test.mjs` を app/host で直接バックグラウンド再実行（結果待ち）。

## テスト・検証結果

- 画像検証: `icon.png` (256), `icon-512.png`, `32x32.png`, `favicon-48.png` を
  目視確認。Hakua アートが正しく縮小され、32px でも円形フレーム・顔・緑の瞳が判別可能。
- `icon.ico`: [(16,16),(24,24),(32,32),(48,48),(64,64),(128,128),(256,256)]
- `icon.icns`: 最大フレーム (1024,1024)
- `docs/media/favicon.ico`: [(16,16),(32,32),(48,48)]
- Web PNG 全サイズ一致（16/32/48/180/192/512）。
- ホストのテストスイートにアイコン/静的ブランド資産を検証するテストは存在しない
  （`favicon|icon|manifest|public` を tests/ で検索して確認）。
- `node scripts/test.mjs`（全ホストスイート）: 実行中にサーバー再起動が発生し
  キャンセルされた（環境要因、テスト失敗ではない）。代替として代表サブセット
  `node scripts/test.mjs build-identity` を実行中。結果は追記する。
- 未実施: `make-icons.mjs` の実行確認（Playwright/Chrome 環境依存）、
  NSIS インストーラーの実ビルド、実機インストール後のアイコン表示確認。

## 残留リスク

- NSIS インストーラーとインストール済みショートカットのアイコン表示は
  実ビルド/実インストールで未確認。
- 16px favicon では細部が潰れる（アートの性質上）。
- `strata-mark/lockup` とインストーラー画像は旧ブランドのまま（意図的）。
- 全ホストテストスイートの結果は未確定（実行中）。

## 次の推奨アクション

1. インストーラーをビルドして実機でタスクバー/ショートカット/アンインストーラーの
   アイコン表示を確認。
2. アプリ内 UI のロックアップも Hakua 化するか判断。
3. 必要なら Android/iOS の adaptive icon 背景色調整。
