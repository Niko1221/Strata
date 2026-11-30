# Tailscale 経由のスマートフォンアクセス設定・検証記録

## 概要

iPhone と Android から Tailscale 経由で Strata を使えるようにするため、既存機能だけでの構成を検討し、到達確認を行った。コード変更は行っていない。デスクトップアプリのローカル共有は有効化して稼働中である。

## 背景・要求

- 要求: Tailscale のテールネット内から iPhone / Android で Strata を利用したい。
- 達成目標: 既存機能で動かす。対象は Terminal とデスクトップアプリの両方。
- HTTPS の可否はこちらで判断するよう依頼された。

## 前提・判断

HTTPS（Tailscale Serve）は使わない。根拠は Tailscale の一次資料である。

- データプレーンは WireGuard によるエンドツーエンド暗号化で、中継サーバーも復号できない（https://tailscale.com/blog/how-tailscale-works）。
- MagicDNS は各 node に DNS 名を登録し、ブラウザから名前でアクセスできる（https://tailscale.com/kb/1081/magicdns 、最終検証 2026-01-05）。

テールネット内の HTTP はすでに暗号化されており、今回の範囲では HTTPS 化の利点が限定的である。

確認できた環境:

- Tailscale CLI 1.104.5、接続済み、MagicDNS `downl.taile4f666.ts.net`、Tailnet IP `100.91.183.75`
- Terminal CLI 0.6.4、デスクトップアプリ 0.8.13
- 起動中だった別の Inkling エンジン（PID 30796）は変更していない

## 変更対象ファイル / 変更した状態

- リポジトリ内のソースコード、設定、テスト: 変更なし
- デスクトップアプリを起動し、ローカル共有を有効化した（メモリ上の状態で、再起動すると解除される）
- 本ログを `_docs` に追加

## 実装詳細

### Terminal 側

`strata launch` の `--access tailscale` は既存機能として実装されている。ホストは `0.0.0.0` にバインドされ、MagicDNS 名と Tailnet IP の URL を表示する。API キーは自動生成される。Host チェックは API キー設定時にスキップされるため、MagicDNS 名でも拒否されない。

```sh
strata launch --model-path "<既存の gguf>" --context 4k --vision off --tune skip \
              --access tailscale --port 8080 --no-tui --yes
strata launch --show-key
```

この PC では起動が失敗した。原因はモデルではなくエンジン構成の不整合である。

```
EngineIntegrityError: dedicated runner is missing, uncovered or escapes component
```

有効なエンジンは 0.8.5（署名済み）だが `strata-q38.exe` を持たない。0.6.9 は `strata-q38.exe` を持つがローカルビルドで未署名のため検証に通らない。`H:\Strata\releases` 配下にも利用可能な q38 runner は見つからなかった。Terminal 側を使うには、アプリ設定の Update engine または `strata update` で整合した署名済みエンジンを入れる必要がある。

### デスクトップアプリ側

既存のローカル共有機能を使う。GUI の Serving 画面で Local sharing をオンにするか、ホスト API を叩く。

```sh
curl -X POST http://127.0.0.1:47831/api/serving/share \
     -H "Content-Type: application/json" \
     -d '{"enabled":true}'
```

共有リスナーは `0.0.0.0:47832` にバインドされ、アプリが表示する URL は `http://100.91.183.75:47832/v1` だった。API キーは `C:\Users\downl\.strata\data\state.json` の `serving.apiKey` に保存済みで、GUI の Serving 画面で確認できる。共有リスナーは `/v1/models`、`/v1/chat/completions`、`/v1/messages`、`/v1/responses` のみを扱い、Web UI は配信しない。MCP ツールは共有経由では使えない。

スマホからは、この URL に `Authorization: Bearer <API キー>` ヘッダーを付けてリクエストする。

## 実行コマンド

```sh
tailscale version
tailscale status --json
tailscale ip -4
strata --version
strata launch --list-presets
strata launch --plan --model-path "H:\Strata\models\hikari-pq20\Hikari-LoRA-fixed-scale-PQ2_0.gguf" --access tailscale --port 8080 --no-tui --yes --context 4k --vision off
strata launch --model-path "H:\Strata\models\hikari-pq20\Hikari-LoRA-fixed-scale-PQ2_0.gguf" --context 4k --vision off --tune skip --access tailscale --port 8080 --no-tui --yes
strata components engine
```

## テスト・検証結果

- Tailscale 接続: `Online=True`、`DNSName=downl.taile4f666.ts.net.`、`tailscale ip -4` は `100.91.183.75`
- `strata launch --plan`: access Tailscale、port 8080、API key on を確認。ダウンロード 0
- Terminal 実起動: 失敗。上記の EngineIntegrityError
- アプリ共有: `POST /api/serving/share` の応答で `sharing.active=true`、`baseUrl=http://100.91.183.75:47832/v1`、`access.apiKeySet=true`
- リスナー: `0.0.0.0:47832` で待受
- テールネット経由: `http://100.91.183.75:47832/v1/models` と `http://downl.taile4f666.ts.net:47832/v1/models` の両方が API キー付きで HTTP 200、`models=0`
- `models=0` はアプリにモデルが読み込まれていないため（`current` と `loaded` は null）。認証と経路の確認としては成立している

実機の iPhone / Android からの接続は、このセッションからは確認していない。

## 残留リスク

- 共有リスナーは `0.0.0.0` にバインドされるため、同じ LAN 上の端末からも到達できる。API キーは必ず設定したままにする
- 共有状態は再起動で解除される。アプリ起動後に毎回有効化する必要がある
- HTTP のため、テールネット外や DNS 設定が壊れた端末では名前が解決しない
- QR コードや PWA は未実装。スマホでは URL とキーを手動で入力する
- Terminal 側はエンジン不整合が解消されるまで起動できない
- 別プロセスの Inkling エンジンが GPU メモリを使用しており、新しいモデルの同時起動はメモリ不足になり得る

## 次の推奨アクション

1. アプリの GUI でモデルを読み込み、iPhone / Android から `http://downl.taile4f666.ts.net:47832/v1` に API キー付きで接続して実機確認する
2. Terminal 側を使うなら、Update engine または `strata update` で署名済みエンジンを更新してから、上記の `strata launch` を再実行する
3. HTTPS やホーム画面追加が必要になった時点で、Tailscale Serve と PWA 対応を別タスクとして検討する
## 追記: エージェント起動失敗の修正（同日）

アプリのチャット送信時に「The coding assistant could not start」が出たため調査した。

### 原因

`C:\Users\downl\.strata\data\agent\home\profiles\web\cordis.patch.yml` が 402 バイトすべて NUL バイトで、YAML 解析に失敗していた。

```
Error: dsh: failed to parse overlay .../profiles/web/cordis.patch.yml: YAMLException: null byte is not allowed in input (1:1)
```

スタックの `profile-boot-C14i-8IN.js:218` は `loadProfile` の呼び出し地点で、ユーザー側のパッチ層を読む処理である。このエラーは今日の早い時刻のログにも出ており、今回の共有設定が原因ではない。

### 対応

- 破損ファイルを `cordis.patch.yml.corrupt-nul-20261130` として保存
- harness 標準の空パッチ（`[]` とコメント、216 バイト）を UTF-8 で書き込み
- アプリを再起動し、ローカル共有を再び有効化（`http://100.91.183.75:47832/v1` を確認）
- `loadProfile` を直接実行して `LOAD_OK` を確認

元ファイルがすべて NUL だったため、以前のカスタムパッチ内容は復元できない。バックアップは残してある。

### 残る注意

アプリはチャット開始時にエージェントを遅延起動するので、再起動直後の `/api/agent/status` は `idle` のままだった。実際のチャット送信で起動するかは、このセッションからは確認していない。