# Splitter 分割 GGUF (`dsv41-trunk.gguf`) 配線復元 実装ログ

- 日付: 2026-12-22
- 実装AI: Gemini (Antigravity)
- 対象ワークスペース: `C:\Strata\Dev\Strata`
- 同期先インストール: `C:\Strata\Apps\Strata-app-0.13.1-stage97\control\`

## 1. 概要

`dsv41_split_gguf.py` で分割済みの DeepSeek-V4.1-Flash-1214 GGUF（`C:\Strata\models\deepseek-v4.1-flash-1214-iq2_xxs\split\dsv41-trunk.gguf` 等）を Strata Desktop / CLI のスキャン・インポート・セットアップ・Muse DSV4.1 パック解決で認識・利用できるよう配線を復元した。

## 2. 背景・原因

1. 直前のデスクトップログ (`%LOCALAPPDATA%\Strata\logs\desktop-20261222-122734.log`) にて、`scan C:\Strata\models\deepseek-v4.1-flash-1214-iq2_xxs\split\dsv41-trunk.gguf` が `other / Strata does not know this model` となり、後続の `models import` が 5 回連続で `exit 5` (`unsupported_architecture`) で失敗していた。
2. 原因は以下の 4 点の配線切れ:
   - `dsv41_split_gguf.py` が `sorted(shards)[0]`（`DSpark.gguf` 等）から `general.architecture = 'dflash'` を書き込んでおり、`gguf_preflight.py` も `strata.split_role` を取得していなかった。
   - `terminal/strata_control/models.py` の `_dsv41_plan` が未分割 7 シャード名（`00001..00007`）のみ照合し、分割済みの `split/dsv41-trunk.gguf` + `rebuild-src/00001-of-00007.gguf` + `engram/dsv41-engram*.gguf` + 既存パック `hakua-ds4*` を認識していなかった。
   - `terminal/setup.py` の `install_dsv41` が未分割 7 シャードの揃いのみを要求しており、分割済みレイアウトや既存 `hakua-ds4*` パックを受け取れなかった。
   - `terminal/strata_cli/muse_dsv41.py` の `resolve_pack` が `dsv41-trunk.gguf` / `dsv41-engram*.gguf` および `split/` 配下からの親フォルダ探索・ハードリンク同一性判定に対応していなかった。

## 3. 変更対象ファイル

- [gguf_preflight.py](file:///C:/Strata/Dev/Strata/terminal/strata_control/gguf_preflight.py): `CAPTURE_STRINGS` に `strata.split_role` を追加し、`inspect_metadata()` の返却辞書に `split_role` を含めるよう拡張。
- [models.py](file:///C:/Strata/Dev/Strata/terminal/strata_control/models.py): `_dsv41_split_root()` / `_dsv41_split_plan()` を追加し、`_dsv41_plan()` から未分割セット不成立時に分割済み DSV4.1 セット（`split/dsv41-trunk.gguf`, `rebuild-src/`, `engram/`, ルートフォルダ）を `deepseek41 / IQ2_XXS-1214` として認識し、既存 `hakua-ds4*` パックを `already_set_up` に結線。
- [setup.py](file:///C:/Strata/Dev/Strata/terminal/setup.py): `dsv41_split_layout()` を追加し、`install_dsv41()` で分割済みレイアウトの検証・既存 `hakua-ds4*` パック再利用・分割ソースからのパック生成に対応。
- [muse_dsv41.py](file:///C:/Strata/Dev/Strata/terminal/strata_cli/muse_dsv41.py): `_SHARD` に `dsv41-trunk` / `dsv41-engram*` / `dsv41-mtp` を追加し、`resolve_pack()` で `split/` 親フォルダ探索と `os.path.samefile` によるハードリンク一致に対応。
- [dsv41_split_gguf.py](file:///C:/Strata/Dev/Strata/tools/hakua/dsv41_split_gguf.py): `src_kv` 取得時に `dflash` ではなく `deepseek41` / `deepseek2` メタデータシャードを優先選択するよう修正。
- [test_dsv41_split_wiring.py](file:///C:/Strata/Dev/Strata/terminal/tests/test_dsv41_split_wiring.py): 回帰テスト 5 件を新規追加。

## 4. 検証結果

- `py_compile` (全 6 ファイル): **PASS** (`PY_COMPILE_EXIT=0`)
- `test_dsv41_split_wiring.py`: **5 / 5 PASS** (`SPLIT_TEST_EXIT=0`)
- `test_dsv41_import_preview.py`: **11 / 11 PASS** (`PREVIEW_TEST_EXIT=0`)
- 実ファイル検証 (`C:\Strata\models\deepseek-v4.1-flash-1214-iq2_xxs\split\dsv41-trunk.gguf` およびルートフォルダ):
  - `strata scan`: `deepseek41 IQ2_XXS-1214 (your own build)` / `ready to start` (`SCAN_EXIT=0`)
  - `strata models import --plan`: `4 GGUF file(s): plausible`, `These files are Strata's deepseek41 IQ2_XXS-1214.`, `Prepared files found beside it` (`IMPORT_TRUNK_EXIT=0`, `IMPORT_ROOT_EXIT=0`)
- インストール済みアプリ (`C:\Strata\Apps\Strata-app-0.13.1-stage97\control\`) へ同期後の実機スモーク:
  - `INSTALLED_SCAN_EXIT=0` / `INSTALLED_IMPORT_EXIT=0`

## 5. 残留リスク・推奨次アクション

- `test_muse_dsv41.py` は `pytest` 依存のため同梱 Python（`unittest`）では未実行。開発用 venv で `pytest` を実行するとフル回帰も確認できる。
- `C:\Strata\Apps\Strata-app-0.13.1-stage97` を起動中の場合は再起動すると新しい Control 配線を即座に反映できる。
