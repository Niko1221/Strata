# 左側フォルダー操作メニュー復元および独自実装 Muse コンテキスト長 (CTX) 選択対応 実装ログ

- 日付: 2026-12-22
- 実装AI: Gemini (Antigravity)
- 対象ワークスペース: `C:\Strata\Dev\Strata`
- 上書きインストール先: `C:\Strata\Apps\Strata-app-0.13.1-stage97`

## 1. 概要

1. **独自実装の左側フォルダー関連 (`Sidebar.tsx` / `liquid.css`)**:
   - マージトリアージ (`f65c9240d`) で `ws__row` から欠落していた常時表示のワークスペースアクションメニューボタン (`workspace-menu-trigger` / `…`) を復元し、ワークスペースが 1 個 (`root`) のみの場合も含めて左クリック・キーボード操作で全フォルダー操作（ファイル表示、新規ファイル、新規フォルダ、ゴミ箱、名前変更、アプリで開く、ピン留め以外のチャット一括削除、サイドバーから削除）を開けるように修正した。
   - ホバー時のクイックボタン (`new-chat` / `pencil` / `x`) と `workspace-menu-trigger` が重ならないよう `liquid.css` の配置を調整（既存の `workspace-new-chat.test.mjs` 契約を維持）。
   - Windows パス区切り・大文字小文字差によるワークスペース内チャット振り分け漏れを防ぐ正規化比較を追加。
2. **独自実装 Muse のコンテキスト長 (CTX) 選択対応 (`MuseBench.tsx` → `muse-selection.mjs` / `muse-chat.mjs` / `muse-bench.mjs` → `muse_chat.py` / `muse_bench.py` / `muse_dsv41.py`)**:
   - UI (`MuseBench.tsx`) にコンテキスト長選択メニュー (`4K / 8K / 8K(8224 既定) / 16K / 32K / 64K / 128K / 256K`, `useKept('muse.ctx', 8224)`) を追加し、常駐ステータス (`MuseStatus`) にも現在の CTX を表示。
   - サーバー側 (`muse-selection.mjs`, `muse-bench.mjs`, `muse-chat.mjs`) で `ctx` (`1024..1048576`) を検証し、`STRATA_MUSE_CTX` / `--ctx` として引き渡し、`start` / `done` フレームの `contextMax` をハードコード `8224` から選択値へ変更。
   - Terminal ワーカー (`muse_chat.py`, `muse_bench.py`, `muse_dsv41.py`) の `--ctx 8224` / `--max-context 8224` / `8224` ハードコードをすべて `--ctx` 引数・`STRATA_MUSE_CTX` 連携へ置き換え、履歴文字数・プロンプト長上限も選択 CTX に追従させた。

## 2. 変更対象ファイル

- [Sidebar.tsx](file:///C:/Strata/Dev/Strata/app/host/src/app/Sidebar.tsx)
- [liquid.css](file:///C:/Strata/Dev/Strata/app/host/src/styles/liquid.css)
- [MuseBench.tsx](file:///C:/Strata/Dev/Strata/app/host/src/components/MuseBench.tsx)
- [muse-run.ts](file:///C:/Strata/Dev/Strata/app/host/src/lib/muse-run.ts)
- [muse-selection.mjs](file:///C:/Strata/Dev/Strata/app/host/server/muse-selection.mjs)
- [muse-bench.mjs](file:///C:/Strata/Dev/Strata/app/host/server/muse-bench.mjs)
- [muse-chat.mjs](file:///C:/Strata/Dev/Strata/app/host/server/muse-chat.mjs)
- [muse_chat.py](file:///C:/Strata/Dev/Strata/terminal/strata_cli/muse_chat.py)
- [muse_bench.py](file:///C:/Strata/Dev/Strata/terminal/strata_cli/muse_bench.py)
- [muse_dsv41.py](file:///C:/Strata/Dev/Strata/terminal/strata_cli/muse_dsv41.py)
- [muse-selection.test.mjs](file:///C:/Strata/Dev/Strata/app/host/tests/muse-selection.test.mjs)
- [muse-chat.test.mjs](file:///C:/Strata/Dev/Strata/app/host/tests/muse-chat.test.mjs)

## 3. 検証結果

- TypeScript 厳密型チェック (`tsc --noEmit`): **PASS** (exit 0)
- Node 回帰テスト (`muse-selection`, `muse-chat`, `muse-bench`, `muse-deepseek`, `muse-q8`, `muse-sidebar-chip`, `workspace-files`, `workspace-new-chat`, `workspace-chat-delete`): **48 / 48 PASS** (fail 0, skip 1)
- Python 構文・CLI 検証 (`py_compile` + `muse_chat.resolve_ctx` / `muse_dsv41.command` `--ctx 65536`): **PASS**
- Host UI 本番ビルド (`node scripts/build.mjs`, Vite 6.4.6): **PASS** (621 modules, 6.97s)
- インストール先 (`C:\Strata\Apps\Strata-app-0.13.1-stage97`) 上書き同期および同梱 Python / Node 検証: **PASS** (`INSTALLED_CONTROL_CTX_OK`, `INSTALLED_HOST_NODE_CHECK=0`)

## 4. 残留リスク・推奨次アクション

- 起動中の `Strata` デスクトップアプリがある場合、上書き済み Host サーバー (`server/*.mjs`) と最新 UI (`dist/`) を反映するため一度アプリを再起動してください。
- 大きなコンテキスト長 (`64K / 128K / 256K`) は GPU VRAM / システム RAM 消費が増えるため、必要に応じて上級設定の VRAM/RAM 上限と併用してください。
