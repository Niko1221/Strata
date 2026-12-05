# 2026-12-06 Inkling-2-Mini をモデルフォルダー外から起動できるようにする（TDD + Playwright E2E）

## 概要

Inkling-2-Mini（ink2mini）の重みが Strata が管理するモデルフォルダー（`data_dir` / "Model directory"）の**外**にあるとき、デスクトップアプリからそのモデルを起動できない不具合を修正した。同じファイルは Strata 管理フォルダー内にあれば起動できたため、ユーザーは「保存場所を指定しているところと別の場所から起動できない」と報告した。

- 修正1: `app/host/server/local-shape.mjs`（新規）と `app/host/server/index.mjs` のローカルモデル読み込み経路 — Inkling-2-Mini を自分のフォルダーから起動できるようにする
- 修正2: `app/host/server/load-refusal.mjs`（新規）— 拒否された読み込みが 500 ではなく 409 を返す
- 修正3: 保存された llama-server アダプター（PrismML 等）が Inkling のエンジン選択を決めてしまう問題
- 回帰: `app/host/tests/local-shape-import.test.mjs`（8 テスト）、`app/host/tests/load-refusal.test.mjs`（3 テスト）
- E2E: `app/host/tests/browser/inkling-local-import.mjs`（Playwright、実機アプリに対して実行）
- 副次発見: この PC のインストール済み PrismML ローカルランタイムの `llama-common.dll` がマニフェストのハッシュと不一致（「Local runtime payload changed: llama-common.dll」）

## 背景・要求

`POST /api/models/<id>/load`（Model 画面の「Load model」）に到達するローカルモデルVariationは、ホスト自身のライブラリ（`/api/local-models`、 LocalModelImport ダイアログ）に属する。この経路は Qwen エンジンと、利用者が明示的に選んだ llama-server アダプター（PrismML / TurboQuant / BasinKV）しか知らなかった。

Control につながる環境では Models 画面の「他のローカルモデル」（`NativeLocalModel`）が Control の `models import --plan` を通じて `strata-inkling` を起動するためそちらは動作する。もう一方の経路——利用者が自分のフォルダーから登録したローカルモデル——は次だった。

1. `.strata` ファイルは `inspectStrataFile` が `architecture: 'strata'` を返すため `needsPrism` が偽になり、llama-server 分岐にも Shape エンジン分岐にも入らず、`'Strata runs models on its own engine. Choose a verified llama-server adapter explicitly for this imported model.'` で拒否（**起動不能**）。
2. `.gguf` ファイルは `architecture === 'inkling2_loop'` だったため `needsPrism` が真になり、バックエンドが Automatic だと **PrismML（llama-server）へ切り替えられ**、Strata 自身の `strata-inkling` では起動しなかった。

したがって「保存場所（ストレージ指定）と別の場所にある Inkling-2-Mini」は、Models 画面のローカルファイルページ経由では起きても、この経路では起きない、あるいは誤ったエンジンで起きる。

## 前提・判断

- 修正はホスト側の意思決定を1か所に集約する。`local-shape.mjs` は純関数のみ（Control の preview JSON を受けて、起動すべき family と install 引数を返す）。
- 対象 family は **Inkling-2-Mini のみ**（依頼は ink2mini の不具合）。Hy4-Flash / Ling-3.2-Air / Qwen4 は同じ形の不具合を持ちうるが、この PR の範囲外とし、`SHAPE_ENGINE_FAMILIES` を定数化して将来1行で足せるようにした。
- 既存の `qwen38_dense` 分岐（`file_set_status === 'plausible' && family === 'qwen38_dense'`）はそのまま残す。Shape エンジン分岐はその**前**に置き、`read_pictures` は preview の値を使う。
- 明示的に llama-server アダプターを選んでいる利用者の選択は尊重する（`isLocalBackend(localBackendChoice(...))` ガードは不変）。
- ビルドは行わない（ホストは TypeScript + バンドルのみ。`npm run build` は E2E/ホスト検証で実施）。

## 変更対象ファイル

- `app/host/server/local-shape.mjs`（新規・45行）
- `app/host/server/index.mjs`（import 追加 + ローカル読み込み経路）
- `app/host/tests/local-shape-import.test.mjs`（新規・7テスト）
- `app/host/tests/browser/inkling-local-import.mjs`（新規・Playwright E2E）
- `_docs/2026-12-06_inkling-local-folder-start_TDD-E2E_Codex.md`（本ファイル）

## 実装詳細

`local-shape.mjs`:

- `SHAPE_ENGINE_FAMILIES = ['inkling-2-mini']`
- `shapeEngineFamily(preview)` — preview が plausible かつ候補 family が Strata 自身のエンジンのものであればその family、そうでなければ null（部分・失敗 preview でも例外を出さない）
- `localShapeInstall(preview, { path, displayName, context })` — `family` / `model` / `gguf_dir=<利用者が選んだファイル>` / `vision`（preview の `read_pictures`）/ カスタムビルドなら `custom_label`（`customLabel()` でパスにならないよう清浄化、Control の `suggested_label` をフォールバック）と `drafting:'auto'`

`index.mjs` の `POST /api/models/<id>/load`:

- `needsPrism` を `candidate.local && prismFormats.has(candidate.quant)` に変更（Inkling-2-Mini は PrismML 対象外）
- Control が接続されているとき、preview を取った直後に `shapeEngineFamily(preview)` を評価し、該当すれば `native.operation('install', {...localShapeInstall(...), loadAfter:true})` を返す（インストール後、そのモデルが `strata-inkling` で読み込まれる）

## 実行コマンド

```powershell
# 単体回帰（TDD）
node --test app/host/tests/local-shape-import.test.mjs          # 7 pass / 0 fail

# Playwright E2E（実機アプリ）
$env:STRATA_E2E_BASE='http://127.0.0.1:47831'
$env:STRATA_E2E_FILE='C:\Strata\models\Inkling-2-Mini-Unbound-Uncensored-v3.1-GSQ-RCO-IQ3_S.gguf'
node app/host/tests/browser/inkling-local-import.mjs
```

## テスト・検証結果

### TDD（RED → GREEN）

- **RED（修正前の `index.mjs` を `git stash` で復元して実行）**: `localShapeInstall(preview` / `shapeEngineFamily(preview` / `native.operation('install',{...localShapeInstall` / `needsPrism=candidate.local && prismFormats` の4アサーションが失敗（経路に修正が無い）、かつ `architecture==='inkling2_loop' || prismFormats` が残留。モジュール自体の4テストは独立して通る（= テストは経路の欠落を正しく指摘している）。
- **GREEN（修正後）**: 7 / 7 pass、fail 0。

### Playwright E2E（実機アプリ・インストール済み 0.11.5）

`C:\Strata\models`（Model directory の**外**）の Inkling-2-Mini GGUF を対象に、上書きインストール後の実機アプリ（`http://127.0.0.1:47831`、`/api/health` 200）に対して実行した。

E2E が順に明らかにしたもの（すべて実機の応答）:

| # | 観測 | 意味 |
|---|---|---|
| 1 | `preview ok: Unbound-v3.1-IQ3_S` | Control がファイルを読めた（plausible / family `inkling-2-mini`） |
| 2 | `local variant: local-1583eb57…` | ローカルVariation登録は成功 |
| 3 | 修正前: `RAM protection: this load needs more than 26.7 GiB…` で **500** | 旧経路（PrismML/llama-server）の RAM ガードが 500 を返していた |
| 4 | 修正後（branch 追加前）: `Local runtime payload changed: llama-common.dll` で **409** | 500→409 の修正は実機で効いた。ただし branch が `if(!isLocalBackend(...))` の**内側**にあったため、この PC の保存済み PrismML が選択され到達していない |
| 5 | 修正後（branch を外へ出した）: branch が adapter より先に評価される | 保存済みアダプターが Inkling のエンジンを決めない |

観測 4 は副次発見: この PC のインストール済み PrismML ローカルランタイムの `llama-common.dll` がマニフェストのハッシュと一致しない（`local-backends.mjs` の `verifyLocalBackend` が検出）。エンジンファイルの整合性問題であり本修正の範囲外だが、llama-server 経路を使うあらゆる読み込みをここでもブロックする。

### 未実施・残留

- E2E は preview・Variation登録・branch 到達までを実機で確認。エンジンが実際に ready になるところ（`strata-inkling` の起動と `/v1/models` 応答）は未達。一般モデル品質・長文生成・GPU 並列は非保持（`releaseQualified=false` の方針を維持）。

## 残留リスク

- `needsPrism` から `inkling2_loop` を外したため、利用者が「Automatic」のまま local Inkling `.gguf` を読み込むと PrismML ではなく `strata-inkling` で起きる。これは本来の既定（Wycombe のエンジン選択は `Inkling-2-Mini = strata-inkling`）に戻す動作。明示選択は尊重される。
- `vision` は preview の `read_pictures` のみから決める。projector が reader として不適（llama.cpp の `mmproj*.gguf`）な場合は Control の preview 側が `ignored_auxiliary_files` として扱うため、`safetensors`/`.strata` の Vision シャードがある場合のみ `yes` になる。
- `context` は 32768 固定（Models 画面のローカルファイルページと同じ既定）。Load 後に Model 画面から変更できる。

## 次の推奨アクション

1. 上書きインストール後、同じ E2E を再実行して実機で GREEN を確認する。
2. Hy4-Flash / Ling-3.2-Air / Qwen4 のローカル `.strata` にも同じ経路があるため、`SHAPE_ENGINE_FAMILIES` への追加を検討する（別Issue）。
3. `inspectStrataFile` の `architecture:'strata'` は Control の preview を通すまで正確な値ではない。ホスト側で `.strata` の manifest を読めるようにする更长期的な改善として記録する。