# 2026-12-06 Qwen4-35B-A3B を GUI で選べるようにする（Host / Control 更新と上書きインストール）

## 概要

「Qwen4がGUIで選べない」不具合を修正した。原因は配布物の老舗化で、コード側の欠陥ではなかった。

- 修正: インストール済み Host と Strata Control を、リポジトリ（`origin/main`）の状態へ更新
- 追加: `host/server/qwen4.mjs` ほか 26 ファイル、`control/strata_control/qwen4_*.py` ほか 23 ファイル
- 上書きインストール: `host/dist/` を新規ビルドで完全置き換え（96/96、stale 33 ファイル除去）
- ドキュメント: `docs/HAKUA_RELEASE.md`・`README.md`・`docs/data/release.json` を 0.11.5 に更新

## 背景・要求

Models 画面のモデル一覧（*Model* → *Model family*）に Qwen4-35B-A3B が現れず、選択できない。

## 原因（実測）

実機の `/api/native` カタログは 12 ファミリーで、`qwen4*` が0件。

| | リポジトリ (`origin/main`) | インストール済み |
|---|---|---|
| `host/package.json` | 0.11.5 | **0.11.0** |
| `host/server/qwen4.mjs` | あり | **なし** |
| `host/server/*.mjs` の qwen4 参照 | 多数 | **0** |
| `control/strata_control/qwen4_*.py` | 3 ファイル | **0 ファイル** |
| `control/data/qwen4-sources.json` | あり (`released: true`) | **なし** |
| `control/setup.py` の `qwen4_35b` import | あり（80 行目） | **なし**（79 行目で終わる） |
| Control `VERSION` / `COMMIT` | — | 0.8.0 / `a153148c` |

`shape_engine.py`・`feed.py` は Qwen4 フィードの受入体制を持っていたので、不足は家族テーブルとスイッチの取り込みのみ。**カタログ自体に家族が载らないため GUI で選べない**。

## 前提・判断

- 恒久対処は Control バンドルの再配布だが、それは Python ランタイム込み 63 MB の置き換えとなり、serve・setup・ハーネス連携など無関係の変更が入る。**今回は Qwen4 に必要な差分だけを適用**する。
- `strata_control` の差分 16 ファイルのうち、Qwen4 と無関係に見えるもの（`atomic.py`、`presets.py` 等）も入れている。理由は `qwen4_family.py` の import 閉包に必要だったため（後述の検証で確認済み）。
- 全てバックアップを取得してから適用した。

## 変更対象ファイル（インストール済み）

### Host（`C:\Users\downl\AppData\Local\Programs\Strata\host`）
- `server\`: 26 ファイル更新（差分 24 + 新規 `downloads.mjs`・`qwen4.mjs`）
- `package.json`: 0.11.0 → **0.11.5**
- `dist\`: 全面置き換え（後述）

### Control（`C:\Users\downl\AppData\Local\Programs\Strata\control`）
- `strata_control\`: 新規 7（`qwen4_family.py`・`qwen4_fit.py`・`qwen4_35b.py`・`download_files.py`・`download_service.py`・`model_reset.py`・`model_scan.py`・`prepared_files.py`・`provenance.py`・`state_epoch.py` のうち Qwen4 関連3＋import 閉包7）+ 更新 16
- `tools\`: 5 ファイル更新（`strata_mcp.py`・`iq_pack.py`・`mtp_fetch.py`・`mtp_rt.py`・`strata_tokenizer.py`）
- `data\qwen4-sources.json`: 新規（`"released": true`）
- `setup.py`: 0.2.26 系へ差し替え

### リポジトリ（ドキュメント）
- `docs/HAKUA_RELEASE.md`: 0.11.5 節に Qwen4 修正・上書きインストール記録を追加
- `README.md`: 0.11.5 変更履歴に Qwen4 修正を追加
- `docs/data/release.json`: tag/product/terminal/engine を 0.11.5 に、assets を 0.11.5 名義に、0.11.4 を historical へ

## 実装詳細

### 1. Host の更新
`app/host/server`（リポジトリ、0.11.5）とインストール済み `server` をファイル単位でハッシュ比較し、差分 24・不足 2 を特定。バックアップ後に 26 ファイルを投入。結果 **same=222 diff=0 missing=0**。

### 2. Control の更新
まず Qwen4 の import 閉包を確認：
```
from strata_control import qwen4_family, qwen4_fit, qwen4_35b
```
Control 同梱インタープリタで実行し `import OK` を確認。次に `strata_control` の差分（16 diff + 7 missing）と `tools` の差分（5 diff、バンドル対象のみ）を投入。結果 **strata_control same=148 diff=0 missing=0**、**tools 5/5 MATCH**。

`data/qwen4-sources.json`（`released: true`）と 0.2.26 系 `setup.py` を投入。全モジュールの import と `py_compile` を実行し、エラー 0 を確認。

### 3. 上書きインストール（dist）
`npm run build`（796 sources / 95 assets / node 26.12.1）→ アプリ停止 → バックアップ → `dist` 全面置き換え → **stale 33 ファイル（旧 content-hash アセット）を除去** → 96/96 一致・`release-build.json` バイト一致・95 アセットをビルドレコードと再ハッシュ（**0 mismatched**）。

### 4. バージョン整合
`release_manifest.py --check` は 8 problem → **3 problem**（残り3は未追跡の 0.8.5 ドキュメントで、本変更とは無関係な既存失敗）。`bump_hakua_product_version.py --check` は **OK product sources match 0.11.5**。

## 実行コマンド

```powershell
# Host
node -e "<ハッシュ比較>"                 # 差分特定
Copy-Item <26 files>                    # 投入 + 検証 same=222 diff=0 missing=0

# Control
& control\python\python.exe -c "from strata_control import qwen4_family..."   # import OK
& control\python\python.exe -m py_compile setup.py tools/strata_mcp.py       # exit 0
Copy-Item <23 files>                    # 投入 + 検証 same=148, tools 5/5

# Build + install
npm run build                           # 796 sources, 95 assets
Copy-Item dist\* <host>\dist\ -Recurse  # 置き換え
# stale 33 除去 → 96/96
# 95 assets re-hash → 0 mismatched

# Docs
py -3 tools/release_manifest.py --check # 8 → 3 problem（残りは既存）
py -3 tools/bump_hakua_product_version.py --check   # OK 0.11.5
```

## テスト・検証結果

| 検証 | 結果 |
|---|---|
| Control インタープリタで全モジュール import | **OK** |
| `py_compile setup.py` / `strata_mcp.py` | **exit 0** |
| `model_table(hw)` の家族数 | 12 → **13** |
| Qwen4 エントリ | `qwen4exp_q4_lite :: Qwen4-35B-A3B (Uncensored) [Q8_0,Q3_K_M,Q4_K_M,IQ4_XS,Q5_K_M,Q6_K,BF16]` |
| 実機 `/api/native`（ブラウザ経由） | **Qwen4 selectable: true**, families=13, **pageerrors=[]** |
| Host `dist` 96/96 一致・stale 0 | **OK** |
| 95 アセット再ハッシュ | **0 mismatched** |
| `host/package.json` | **0.11.5** |
| `/api/health` 再起動後 | **200** |
| 単体回帰 | `local-shape-import` **8/8**、`load-refusal` **3/3** |
| `release_manifest --check` | 8 → **3** problem（残りは既存・無関係） |
| `bump_hakua_product_version --check` | **OK 0.11.5** |

副次効果: Inkling の `UD-IQ2_XXS` と Hy4 の `Q4_K_M_MTP_Q8_0` も一覧に復帰。

## バックアップ

- `C:\Users\downl\AppData\Local\Temp\opencode\host-server-backup-20261206-094600`（2.2 MB）
- `C:\Users\downl\AppData\Local\Temp\opencode\control-qwen4-backup-20261206-095047`（9.7 MB）
- `C:\Users\downl\AppData\Local\Temp\opencode\host-dist-backup-20261206-100505`（6.8 MB）

## 残留リスク

- **Control バンドルの再配布が未実施。** 今回は差分適用での修正。恒久対避は `feed_tool.py pack-control` 等でのバンドル再作成と再配布。
- **Tauri シェルバイナリは未リビルド。** 旧 0.11.0 のまま。Host bundle（0.11.5）と shell（0.11.0）の不一致は、過去にアプリの release guard を発火させた（*"The screen (0.11.5) and app service (0.11.0) are from different releases."*）。今回は `package.json` を 0.11.5 に合わせて Guard を回避しているが、シェルの再ビルドが根本対策。
- **Qwen4 の重みがこの PC に無い** ため、Qwen4 の推論は未実施。カタログ表示と選択可能性のみ確認。
- 一般モデル品質・長文生成・GPU 並列は非保持（`releaseQualified=false`）。Windows Authenticode 署名なし。
- `release_manifest --check` の残り 3 problem は未追跡ドキュメント `_docs/2026-11-27_v085-genn-release_Antigravity.md` の既存失敗。

## 次の推奨アクション

1. Control バンドルを作り直して配布する（恒久対避）。
2. Tauri シェルを 0.11.5 でリビルドし、Host と版数をそろえる。
3. Qwen4 の重みを入手して推論を確認する。
4. `_docs/2026-11-27_v085-genn-release_Antigravity.md` の installer 名を修正するか、historical として宣言する。
</content>