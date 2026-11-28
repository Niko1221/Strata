# Inkling2 CUDA 接続の Harness 無応答制限

Strata v0.8.10 の `Inkling2 CUDA Engine (local)` は、常駐 CUDA モデルを使うローカル接続でも、保存済み API 向けの 4 分制限を使っていた。長いプロンプトを読む間、Inkling2 OS は SSE コメントを送ることがある。コメントを Harness が応答本文として扱わないため、処理中の会話が無応答と判定された。

`agent-bridge.mjs` は既存の `inklingOs` フラグを使い、この接続の待ち時間にローカル推論と同じ既定の 30 分を選ぶ。`profile.mjs` はこの接続の Harness 側の予備タイマーを 60 分にする。Strata の 30 分制限が先に働くようにするため。一般の API 接続の 4 分と、処理中のツールに適用する 20 分は従来どおり。

`agent-watchdog.test.mjs` と `inkling-os.test.mjs` は、接続ごとの時間の選択と、同梱 Harness が通常の API 制限より長い無応答を経ても同じ会話を完了することを確認する。テストの待ち時間は短縮している。131,072 トークンに変更した常駐 CHiPS の OS プロセスとワーカーを維持し、実機では Strata GUI の手動モードから直接使う。

基点は `3d7ae9703`。進行中の作業と分けて `codex/inkling2-harness-30m` で実施した。実装前のルールと MILSPEC、コンピューター操作スキルを適用した。ローカル適用の復旧用ファイルは検証ディレクトリに退避する。

同梱 Node と Harness で `node --test` を実行し、`inkling-os.test.mjs`、`agent-watchdog.test.mjs`、`local-silence-limit.test.mjs` の 16 件が合格した。インストール済みの 2 ファイルは元のバイト列を退避し、更新後に SHA-256 を照合した。Strata だけを同じチャットデータで正常に起動し直した。更新後の Harness が実際に 60 分の予備タイマーを含む設定を生成し、同じ OS 接続が旧上限の 4 分を超えても動作を続けることを確認した。

検証ログは `H:/Strata/evidence/inkling2-resident-131k-20261129`。自己レビューでは、設定の単体テストと待ち時間を短縮した同梱 Harness の回帰テストに加え、実機の接続と常駐 PID を観察した。共通ルールの変更は不要と判断した。
