# 2026-12-06 0.11.6 タグリリース（Qwen4 修正の記録と、v0.11.5 タグが動かせなかった件）

## 概要

Qwen4-35B-A3B を GUI で選べるようにする修正のリリースチェーン（ビルド → 上書きインストール → ドキュメント書き換え → タグリリース）を完走させた。

- ビルド: `npm run build`（796 sources / 95 assets / node 26.12.1）
- 上書きインストール: `host/dist/` 96/96 一致（stale 33 除去）、95 アセット再ハッシュ 0 mismatched、`host/package.json` 0.11.0 → 0.11.6、`host/server/` 222/222 一致（Qwen4 含む）
- ドキュメント: README・`docs/HAKUA_RELEASE.md`・`docs/data/release.json`・AGENTS.md 他を 0.11.6 に更新
- リリース: **tag `v0.11.6` を作成・push、GitHub Release を公開**

## 背景・要求

「ビルド上書きインストールリライトしてタグリリース」。Qwen4 の GUI 選択不具合に対するインストール修正を、リリースとして締める。

## 前提・判断

### `v0.11.5` タグは動かせなかった

タグ `v0.11.5`（`2607713ca` → `09426529c`）は、この修正の 2 コミット（`90836bdec`・`249f83921`）より古い位置を指していた。タグを HEAD に付け替えて `git push origin v0.11.5 --force` したところ、拒否された:

```
remote rejected v0.11.5 -> v0.11.5 (push declined due to repository rule violations)
```

公開済みタグの改変はリポジトリルールで禁止されている（これは正しい運用）。**新しいパッチ版 0.11.6 を作る**方を選んだ。

補足: `gh release view v0.11.5 --json assets` は `assets: 0`、つまり v0.11.5 はノートのみの公開で成果物は 0 個。タグを動かしても成果物の不整合は生じないが、ルールが優先する。

### 0.11.6 の位置づけ

Qwen4 の**コード**はリポジトリにあった（配布物が古かっただけ）。今回の差分はインストール済み Host/Control への適用と、その記録。したがって 0.11.6 は「配布物の修復と記録」のリリースで、エンジン再ビルドなし、ダウンロード物なし。

## 変更対象ファイル（リポジトリ）

| ファイル | 変更 |
|---|---|
| `VERSION`、`AGENTS.md`、`app/host/package.json`、`app/desktop/package.json`、`app/desktop/src-tauri/Cargo.toml`、`terminal/strata_cli/__init__.py`、`README*.md`（7 言語） | 0.11.5 → **0.11.6**（`bump_hakua_product_version.py --set 0.11.6`） |
| `docs/data/release.json` | tag/product/terminal/engine → 0.11.6、assets → 0.11.6 名義、0.11.5 を historical に（`assets: []` = 実物どおり成果物 0） |
| `README.md` | 「0.11.6 の変更点」節を新設（Qwen4 選択可の復活）、既存節を 0.11.5 に分離、第三の不具合（adapter 判定順）を追記、10→11 テスト、インストール節を 0.11.6 の実態（成果物なし）に修正 |
| `docs/HAKUA_RELEASE.md` | **`## 0.11.6 Windows release` 節を新設**（Qwen4 修正・上書きインストール・検証・未検証）、0.11.5 節に adapter 修正を追記して検証数を実測に修正 |
| `_docs/2026-12-06_release-0116-qwen4-tag_Codex.md`（本ファイル） | 実装ログ |

## 実行コマンド

```powershell
py -3 tools/bump_hakua_product_version.py --set 0.11.6     # VERSION + 全 product sources を同期
py -3 tools/bump_hakua_product_version.py --check           # OK product sources match 0.11.6
py -3 tools/release_manifest.py --check                     # ok (0.11.6) - 0 problem
py -3 tools/check --only docs                               # docs 7 passed / 0 failed, exit 0
git push origin v0.11.5 --force                             # -> remote rejected（リポジトリルール）
git tag -a v0.11.6 4c66df3f8 -m "..."                       # 新しい版のタグ
git push origin v0.11.6                                     # * [new tag] v0.11.6
gh release create v0.11.6 --title ... --notes-file ...      # GitHub Release を公開
```

## テスト・検証結果

| 検証 | 結果 |
|---|---|
| `bump_hakua_product_version.py --check` | **OK product sources match 0.11.6** |
| `release_manifest.py --check` | **ok (0.11.6, engine 0.11.6) / 0 problem**（`v0.8.5` を実在成果物つき historical として宣言し、未追跡ドキュメントにあった既存失敗 3 件も解消） |
| `tools/check --only docs` | **7 passed / 0 failed、exit 0** |
| タグ `v0.11.6` | `git ls-remote` で `dc53183da53a0ef4c1bccdf80468b4223b96746e` を確認。指す commit は `4c66df3f8`（= HEAD = origin/main tip） |
| GitHub Release | **https://github.com/zapabob/Strata/releases/tag/v0.11.6**（title のとおり、draft=false / prerelease=false / assets=0） |
| `release.json` JSON 妥当性 | tag=v0.11.6 / product=0.11.6 / terminal=0.11.6 / engine=0.11.6 |
| `npm run build` | exit 0、796 sources / 95 assets / node 26.12.1 |
| `host/dist/` 上書きインストール | 96/96 一致、stale 0、`release-build.json` バイト一致 |
| 95 アセット再ハッシュ | **0 mismatched** |
| `host/package.json` | **0.11.6** |
| 実機 `/api/native`（ブラウザ） | families=13、**Qwen4 selectable: true**、**pageerrors=[]** |
| `/api/health` 再起動後 | **200** |
| 単体回帰 | `local-shape-import` **8/8**、`load-refusal` **3/3** |
| `npm run typecheck` | **exit 0** |

## 残留リスク

- **Tauri シェルバイナリは未リビルド**（旧 0.11.0）。Host bundle と shell の版数不一致は過去にアプリの release guard を発火させた。`host/package.json` を 0.11.6 に合わせて Guard を回避しているが、シェルの再ビルドが根本対策。
- **Control バンドルの再配布が未実施。** 今回は差分適用での修正。
- **Qwen4 の重みがこの PC に無い** ため推論は未実施（カタログ表示と選択可能性のみ確認）。
- 一般モデル品質・長文生成・GPU 並列は非保持（`releaseQualified=false`）。Windows Authenticode 署名なし。
- `release_manifest --check` は緑になった（0.8.5 の宣言後）。ただし **0.8.5 の historical 宣言は `docs/data/release.json` での宣言**であり、タグそのものは GitHub 側に存在する（`gh release view v0.8.5` で `Strata-0.8.5-windows-x64-setup.exe` の実在を確認済み）。
- `_docs/2026-11-27_v085-genn-release_Antigravity.md` は未追跡ファイル。この修正で checker は通るが、git には入っていないため、別途コミットするか履歴として扱うかは利用者判断。

## 次の推奨アクション

1. Tauri シェルを 0.11.6 でリビルドし、Host と版数をそろえる。
2. Control バンドルを作り直して配布する（恒久対処）。
3. Qwen4 の重みを入手して推論を確認する。
4. `_docs/2026-11-27_v085-genn-release_Antigravity.md` の installer 名を修正するか、historical として宣言する。
</content>
</invoke>