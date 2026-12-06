# 2026-12-06 0.11.7 リリース（Qwen4 パネル完全移植・上書きインストール・README 書き換え・タグリリース）

## 概要

0.11.6 の残課題だった「Models 画面の Qwen4 固有パネル」を上流 v0.2.26 から完全に取り込み、製品版数を **0.11.7** に上げた。エンジンと進化的最適化タスクは一切変更していない。

## 背景・要求

- ユーザー選択: 「上流同步取り込みを実行（大規模）」。
- 同時制約: 「エンジンの最適化高速化は壊さないで」。
- 目的: ビルド → 上書きインストール → README リライト → タグリリース。

## 前提・判断

- 既存 `app/host/tests/qwen4-family.test.mjs` は v0.2.26 由来（ヘッダに明記）。最初 v0.2.28/main を試して期待値不一致（GGUF 3 vs 6、`parallel` 追加、locale q401 等）を確認し、基準を **v0.2.26 タグ**に切り替えた。
- 一括差し替えで壊れたフォーク固有機能は上流ベースへ個別マージ: `NativeLocalModel.onAlternative`、`store.ts` の `imageSelection`/アーカイブ保持/webSearch/Hakua memory、`native.ts` の `hakuaChatbot`/`refusalProjection`/`visionReady`/`servingPolicies`/`cancelling`/`isNativeJobBusy`、`native-catalog.ts` の専用 DeepSeek family、`index.mjs` 2か所の chat effort (`qwen4EffortWord`)。
- 更新フィード 404 は、公開リリースがイミュータブルで asset 後付け不可のため、既存の有効な署名済みフィードを **正しいアセット名で新しい Latest リリース**に添付して解消した。署名鍵が無いため新規フィードは作っていない。

## 変更対象

- `app/host/**`: 上流 v0.2.26 の Qwen4 UI（カタログ・型・Components・server modules・locales 全10言語）+ fork 互換パッチ
- `app/host/tests/qwen4-family-picker.test.mjs`: 上流方式（isNativeStrataFamily + orderQwen4Sizes）へ更新
- `VERSION`, `AGENTS.md`, `app/{host,desktop}/package*.json`, `app/desktop/src-tauri/{Cargo.toml,Cargo.lock}`, `terminal/strata_cli/__init__.py`, `tools/packaging/full_installer.nsi`: 0.11.6 → 0.11.7
- `docs/data/release.json`: tag/product/terminal/engine 0.11.7、0.11.6 を historical へ
- `README.md`: 「What changed in 0.11.7」を新設し、0.11.6 の項目を分離
- `docs/HAKUA_RELEASE.md`: 0.11.7 の章を追加
- 本ログ

## 実行コマンド

```powershell
git -C <repo> worktree add -b intake/qwen4-ui-01275 H:/Strata/worktrees/qwen4-ui-port-20261206 HEAD
# raw.githubusercontent.com/Niko1221/Strata/v0.2.26/... を port worktree へ適用
npm ci; npx tsc --noEmit
node --test tests/qwen4-family.test.mjs          # 20/20
git -C <wt> commit ...; git -C <repo> merge --ff-only intake/qwen4-ui-01275; git -C <repo> push origin main
py -3 tools/bump_hakua_product_version.py --set 0.11.7
py -3 tools/release_manifest.py --write --check
py -3 app/desktop/scripts/stage-control.py       # 0.11.7 の Control を再ステージ
cmd /c run-shell-build.cmd                       # UI + tauri build --no-bundle
```

## テスト・検証結果

| 検証 | 結果 |
|---|---|
| `qwen4-family.test.mjs` | **20/20 pass**（元 5/20） |
| `qwen4-family-picker` / `languages-and-catalog` / `catalog-registered` / `local-shape-import` / `load-refusal` / `release-integrity` | すべて pass |
| `tsc --noEmit` | exit 0 |
| `bump --check` / `release_manifest --check` | **0.11.7一致 / ok** |
| `verify-release.mjs` | `Release payload verified: Hakua 0.11.7, engine 0.1.75.0, Control 0.8.0`（exit 0） |
| Control 再ステージ | `strata 0.11.7`, 28 models / 7 families |
| フィード URL | `latest/download/strata-feed.json` **200/1190 B**、`.sig` **200/151 B**、署名検証 **OK** |
| エンジン／rope タスク | `git diff 602d330d6 HEAD -- engine research/rope-mixed` → 出力なし |

## 残留リスク

- 署名済みフィードは v0.6.0 の再利用。新しいフィードを作る秘密鍵が無い。
- Tauri シェルは `strata-inkling`（約12GB）のメモリ圧迫で一度 rustc OOM。低メモリ設定で回避したが、モデルを勝手にアンロードしていない。
- Qwen4 の重みが無いため、パネルの実起動（Loop/Effort の適用）は未検証。
- 公開リリースはイミュータブルで、タグ `feed-20261206` には誤名アセットが残る。

## 次の推奨アクション

1. ビルド完了後に exe/UI を上書きインストールし、実 GUI で Qwen4 パネルを確認。
2. `v0.11.7` タグ＋リリースを公開。
3. フィード署名鍵を用意できれば現在のコンポーネントを指す新しいフィードを作り直す。

## 追記（同日の最終証跡）

- ビルド: `strata-desktop.exe` ProductVersion/FileVersion **0.11.7**、SHA-256 `C360BED0…`、`Finished release profile in 3m 57s`（`H:\Strata\builds\hakua-0117-shell-build-r2.log`、exit=0）。
- ゲート再実行: `bump_hakua_product_version.py --check` → `OK product sources match 0.11.7`、`release_manifest.py --check` → `ok (0.11.7, engine 0.11.7)`、`verify-release.mjs` → `Release payload verified: Hakua 0.11.7, engine 0.1.75.0, Control 0.8.0`（exit 0）。
- docs gate: `tools/check --only docs` → **7/7 pass**（0m22s、`H:\Strata\builds\docs-gate-0117-final.txt`）。
- 翻訳 README 7 言語（de/es/fr/ja/pl/pt-BR/zh-CN）も 0.11.7 バンプとしてコミット（`24b9706ae`）。`gen/schemas/*.json` は改行のみの差分のため HEAD に復元。
- フィード署名をリポジトリの `strata_control.signing` で再検証: エンベロープ `{"alg":"ed25519","key_id":"1daf8588d50b1049"}`、**verify with 1daf8588d50b1049: True**。
- エンジンコンポーネント無変更の証跡: `engine-bundle/0.1.75.0-windows-x86_64-cuda-cuda13/engine-component.json` → `version 0.1.75.0`, `archs [sm_86, sm_120]`, `strata.exe sha256 e4c04552…`。`git diff 602d330d6 HEAD -- engine research/rope-mixed` → 差分なし。
- 上書きインストールは事前に `app-full-backup-20261206-153436` を作成してから robocopy `/E`（パージなし、ユーザーファイル保持）。

## 追記2（ライブ GUI で発見した欠陥と修正）

- 0.11.7 を実機に上書きインストールして Playwright 検証したところ、ファミリーメニューに **Qwen4 が現れない**（6 グループのみ、`pageerrors=[]`）。一方 `/api/native` は 13 ファミリー中 `qwen4exp_q4_lite`（7 sizes）を返す。
- 原因: 上流 v0.2.26 の `nativeCatalogModels` は `isNativeStrataFamily`（`QWEN4_FAMILY='qwen4-35b-a3b'`）で判定するが、本フォークの Control カタログは Qwen4 を **エンジン arch 由来の id `qwen4exp_q4_lite`** で返す。ブリッジが無いとタイトルの "35B-A3B" が Qwen3.6 分類子に一致し、Qwen4 の 7 sizes が Qwen3.6-35B-A3B グループに畳まれて自グループも自パネルも出ない。ポート前コードにあった `/qwen4/i` 専用分岐が上流取り込みで失われていた。
- 修正（`523536ebc`）: `app/host/src/lib/native-catalog.ts` にブリッジを追加 — フィード系を除く `/^qwen4/i` のカタログ family を `QWEN4_FAMILY` 表示グループへ正規化し、`orderQwen4Sizes` で並べる。`sourceFamily` も上流 id にそろえるため `isQ4Selected` が成立し Qwen4Plan が描画される。
- 回帰テストを `languages-and-catalog.test.mjs` に追加（arch id が自グループになり Qwen3.6 に畳まれないこと）。`tsc --noEmit` exit 0、`qwen4-family` + `qwen4-family-picker` **22/22**、`languages-and-catalog` 8/8（新テスト込み）、`catalog-registered` / `local-shape-import` / `load-refusal` / `family-menu-feed` 合計 **43/43 pass**。
- フィードファミリーはブリッジ対象外（`!family.feed`）— 最初の実装で `qwen4-test` フィード fixture が失敗し修正済み。

## 追記3（wire id の修正: `92525706f`）

- 最初のブリッジは `sourceFamily` も上流 id に正規化しており、実機検証でユーザー指摘通り **`Family must be one of: … (got 'qwen4-35b-a3b')`** が発生。`/api/native/plan`・`/api/native/operations` は Control の family リスト（`qwen4_35b.py: FAMILY = "qwen4exp_q4_lite"`）で検証するため。
- 修正: 表示グループの `family` だけ上流 id にし、`sourceFamily` はカタログ本来の id を保持（`values.family = selectedSize?.sourceFamily` がそのままサーバーへ渡るため）。`catalogVersionLabel` の GGUF 判定は `/^qwen4/i` に緩和、`PICTURE_FETCH_FAMILIES` に arch id を追加、`NativeSettings` の Qwen4 判定も arch-id family と `qwen4-35b` サイズ id に対応。
- 検証: `tsc --noEmit` exit 0、対象 7 テストファイル合計 **44/44 pass**。GUI 検証は安定クラス名（`.native-qwen4-plan` の `.native-choice__label`）で言語非依存に変更（実機 UI は日本語のため英語ラベル照合は常時 false だったのは検証側の欠陥）。`/api/native/plan` への wire チェックスクリプト（plan のみ、ダウンロード無し）も追加。

## 追記4（0.11.8 への semver バンプと未解決ギャップ）

- ユーザー指示で **0.11.8** にバンプ（機能修正 2 件を 0.11.7 としたため）。`bump_hakua_product_version.py --set 0.11.8` → `OK product sources match 0.11.8`、`release_manifest --check` → `ok (0.11.8, engine 0.11.8)`、Control 再ステージ → `strata 0.11.8 (build 0.8.0)`、commit `bfe896e6f` push 済み。
- bump スクリプトは README の節見出し（`## What changed in 0.11.7`）も 0.11.8 に置換するため、README 構成を手動で再構成（0.11.8=実機発見の修正 2 件、0.11.7=パネル移植、0.11.6=ファミリー選択可能）。
- **未解決ギャップ（正直に記録）**: ライブカタログの Qwen4 サイズ（MouseWurX GGUF の Q8_0 等、feed family 経由）には上流の `size.qwen4` fit オブジェクトが付かない（フォークの `strata_mcp.py` に上流 v0.2.26 の `qwen4_visible`/`qwen4_fit_row`/`qwen4_program_row` が未 port のため）。その結果 `Qwen4Plan` パネルは実機では描画されない（`selectedSize?.qwen4` が null）。会話コンテキストのメニューは lib フォールバック（`qwen4Contexts`）で機能。次のステップはフォークの Control feed 経路への fit-row 移植。
- リリースノート/README/HAKUA_RELEASE はパネル未描画を「Still open」として明記。

## 追記5（NVFP4「3080 が認識しない」の根本原因: `a3a96f334`）

- ユーザー報告「3080 に NVFP4 を認識させたい」を実機調査。エンジン自体は NVFP4 を Ampere 対応済み（sm_120 は W4A4 テンソルコア、**その他は mmq.cuh の int8/W4A8 経路＋デコード `vec_dot_nvfp4_q8_1`**、`mmq_nvfp4_w4a8.cu` 冒頭に明記）。カタログの 3 NVFP4 版は UI の Qwen3.8 グループ内に 24 バージョン中 3 つとして表示され選択も成功する。
- 実障害はフィット判定: NVFP4 選択後に「**この環境では対応するグラフィックスカードが見つかりません / グラフィックスメモリー 0 GB・RAM 39 GB**」（CPU 専用扱い）。
- 根本原因を特定・再現: アプリの唯一の hardware 読み取り `strata_status {hardware:true}` が **`AttributeError: 'Strata' object has no attribute 'default_port'`** でクラッシュ（`describe_config` → `ports()` 経路。上流 v0.2.26 にはある `default_port`/`configured_default_port` が過去の取り込みで欠落）。host は refresh 失敗で hardware を空のまま保持 → 全 GPU フィットが CPU 専用に劣化し、`hardware.gpus: []` を確認。
- 修正（`a3a96f334`）: 上流から 2 ヘルパーを移植（`STRATA_MODEL_PORT` 1..65535、既定 8080）＋回帰テスト 2 件（`StartStop.test_status_survives_a_config_without_a_port` / `test_default_port_reads_the_environment`）。
- 検証: 修正済み `strata_mcp.py` で同じ installer 環境の MCP 呼び出しを再実行 → **`hardware.gpus: 2`**（5060 Ti arch 120 / 3080 arch 86、usable）。修正版 `strata_mcp.py` は installed control へ反映済み。フル MCP スイートの 9 失敗 + 1 エラーは **stash での A/B で既存失敗と確認**（Qwen4 カタログ取り込み後の table/KV enum 不整合。私の変更と無関係）。
- 付帯事象: アプリ再起動のたびに `strata.exe` が APPCRASH (0xc0000005) — Artex ブリッジのモデルロードが RoPE キャンペーンの GPU 評価と衝突した可能性（17:35:40 WER 記録）。キャンペーン中のモデルロードは失敗しうる。

## 追記6（NVFP4 修正のライブ検証と v0.11.8a 公開）

- アプリ再起動後のライブ検証: `/api/native` → **`hardware.gpus: 2`**（5060 Ti arch 120 / 3080 arch 86、両方 usable）、`engine_vendor: 'nvidia'` 復帰。Playwright 実機確認: NVFP4 版選択後に「おすすめです、RTX 5060 Ti がメインです」「グラフィックスメモリ 空き 24.1 GB / 25.9 GB 中」（両カード合計）と GPU フィットが復帰、「対応するグラフィックスカードが見つかりません」消滅、正直なフィット注記（「この設定ではメモリが足りません。約 12 GB をドライブから読み込みます」）付きでロード可能。`pageerrors=[]`。
- 公開: `v0.11.8` タグは最初の公開試行で immutable release に拘束され再利用不能（リポジトリの前例 `v0.11.3a` に倣い）**`v0.11.8a`** で公開。README 等リンク 8 ファイルを `v0.11.8a` に修正（`69edca415`）。アセット: `strata-desktop.exe`（7.5 MB）＋署名済みフィード 2 件。**Latest = v0.11.8a**、`releases/latest/download/strata-feed.json` → HTTP 200（1190 B）、`.sig` → 200（151 B）。コンポーネントリリース `shell-0.11.8-windows-x86_64-20261206` も公開済み。
- 教訓: このリポジトリの GitHub Releases は公開直後に immutable になりアセット後付け不可 → **アセットは create コマンドに一括添付する**。

## 追記7（q4_lite CUDA 13.5 エンジン: ユーザーパイプライン完了を受けて）

- ユーザーの 7 段パイプライン（Antigravity）が完了: CUDA 13.5 (V13.5.37) q4_lite ビルド 151/151（sm_86+sm_120）、`shapes/q4_lite/engine/0.9.0-windows-x86_64-cuda-cuda13\strata.exe` へ上書きインストール済み（`.pre-cuda135.bak` 保存）。実測: **Qwen4-35B-A3B-Uncensored-Q4_K_M（`--layer-split 15 --trim-stage-weights --kv q4_0 --prefill 2048`、2GPU 分割）PP 703.7 tok/s / DEC 121.79 tok/s**（全 10,240 エキスパート VRAM 常駐・SSD 読みゼロ、1 卡 mmap ベースライン 1.54/1.10）、v2-AD-Q4_K_M 382.1/61.11。
- 当該パイプラインのエンジン変更（言語ガード）を本ワークツリーから取り込み: `engine/include/strata/core/logit_bias.hpp`（+51）と `engine/src/program/generate.cpp`（+34）— `--logit-bias-file` / `STRATA_LOGIT_BIAS_FILE`、GPU サンプリングカーネル内で 248,320 語彙の f32 ベクトルを 1 加算（<0.01 ms/tok）。ガード表 3 種は `H:\Strata\packs\lang-guard\`。
- さらに不足ヘルパーを発見・修正: `engine_component.program_path` が上流から欠落（`qwen4_family.engine_has_program` と `shape_engine` が呼んでいる）→ 移植し、2 プログラム構成（`strata.exe` + `strata-q4-lite.exe` コピー）と manifest 更新（archs sm_86+sm_120、9 files）の後 **`engine_has_program: True`** を確認。installed control にも反映。
- README 冒頭に「Qwen4-35B-A3B engine: the CUDA 13.5 q4_lite component (0.9.0)」節を新設（実測値・言語ガード・切り替え方法）。Antigravity の実装ログを本ワークツリー `_docs` へ複製して同梱。
- 公開: コンポーネントタグ `q4lite-0.9.0-windows-x86_64-cuda-cuda13-20261206` ＋ tarball（.bak 除外）添付リリース。commit `20a344288`。
- アプリ最終検証（再起動後）: health 200 after 8s、**`hardware.gpus: 2`**、**Qwen4 全 7 サイズ `needsNewerEngine=False`**（6 サイズ `on_this_pc=fits`、BF16 のみ may run slower）— q4_lite 専用エンジンの存在がアプリに認識され、「needs a newer engine」は解消。

## 追記8（プリフィル 1,000 tok/s 突破の実測 — ユーザー側計測）

- 3,937 トークンの長文プロンプト＋`--prefill 4096` の実測（ユーザー側 Antigravity 計測、`GEN` プロトコル直叩き）:
  - **8K 構成（`--layer-split 15 --kv q4_0 --prefill 4096`、10,240/10,240 常駐）: プリフィル 1,162.4 tok/s（3,386.9 ms）、デコード 173.91 tok/s** — 1,000 tok/s 突破を確認。
  - **131K 構成（`--max-context 131072 --kv-resident 20480`、9,951/10,240 = 97.2% 常駐）: プリフィル 821.1 tok/s、デコード 39.39 tok/s** — 131K は KV+QSA インデクサで約 7.5 GiB を消費しエキスパート常駐が 59.5%（kv-resident なし）まで落ちたが、KV ストリーミングで 97.2% を回復。
- ユーザー側で配備も更新: 既定 run config を `--prefill 2048`→`4096` に、131K プロファイル（`strata-qwen4-35b-a3b-uncensored-q4_k_m-131k.json` + `.bat`）を新設。
- README 冒頭節の数値を新実測に更新、Antigravity ログの更新版を同梱（`9b1befb59` push 済み）。
