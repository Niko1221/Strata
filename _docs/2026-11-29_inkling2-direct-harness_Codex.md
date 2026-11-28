# Inkling2 CUDA の直接接続

Strata v0.8.10 で「Inkling2 CUDA Engine (local)」の常駐 CHiPS を Harness から使う。Inkling2 OS の本体と推論ワーカーを稼働させたまま、GUI の算数の質問に実モデルが返答することを受入条件とした。基点は `c9e320027348549b36cf3725b34733ae4820b369`。並行作業から隔離した `codex/inkling2-direct-harness` を使った。

Inkling2 OS v1.4.0 は `developer` ロールと一部の制御文字を拒否する。また、指定されたコンテキストが常駐ワーカーの容量を超えると、ワーカーを切り替える経路がある。接続境界でロールとテキストを正規化し、読み取り専用の状態確認で得た容量を要求に明示する。OS 側は実際のトークン数が収まるかを確かめてから推論に進む。対象は同名のループバック HTTP 接続に限定した。接続 URL は OS の `/v1` を指したまま、Strata 自身がリクエストを送り、SSE を既存の Harness 経路に返す。

常駐容量が 8,192 以下なら、その会話では標準ツール定義と自動スキルを載せない Harness プリセットを使う。GUI の手動モードと Harness のセッションは維持する。保存された接続と共通ツール設定は変えない。プリセットの切り替え時は既存チャットの履歴を使って Harness セッションを作り直す。

変更箇所は `app/host/server/inkling-os.mjs`、`model-providers.mjs`、`agent/llm-shape.mjs`、`agent/profile.mjs`、`agent/agent-bridge.mjs` と `app/host/tests/inkling-os.test.mjs`。検証には同梱の Node で `node --test` と `git diff --check`、実機では隔離データディレクトリの Strata GUI を使った。共通 MILSPEC、実装開始、安全、TypeScript の SOP と、Deep Research および Computer Use スキルを適用した。

同梱 Harness を有効にした `inkling-os.test.mjs` と `model-providers.test.mjs` は 12 件合格。隔離した Strata v0.8.10 のブラウザー GUI で、手動モードの Harness が実モデルの `4` を 70.372 秒で表示した。推論中の Windows TCP テーブルで Strata Host から Inkling2 OS の 18083 番ポートに直接接続していることを確認した。OS の PID は 25116、常駐 CHiPS の PID は 23768 のままで、試験後は `ready`。実機証跡は `H:/Strata/evidence/inkling2-direct-harness-20261129/verification.json`。

インストール済み Strata の Host 5 ファイルは、退避と SHA-256 照合を経て差し替えた。インストール済みデスクトップでは、バージョンとモデルの選択を確認した。算数の返答を観察したのは、差し替えたファイルと同じソースを使うブラウザー GUI。パゴダベンチの公式プロンプトは隔離ワークスペースに原本と同一の内容で用意し、計測は開始していない。

自己レビューで、モックだけでは Harness のプリセット登録や OS のトークン判定を確認できないと判断した。同梱 Harness との回帰テストと実モデルの GUI テストを追加し、共通ルールの変更は不要と判断した。

OS の現行 API では状態確認と推論開始を一つの原子的な操作にできないため、別のクライアントがその間に手動切り替えを行う競合は残る。Strata はモデルの読み込み・解放 API を呼ばず、受け入れ済みの容量を増やす再試行も行わない。

参照した一次資料は [OS の HTTP ブリッジ](https://github.com/zapabob/inkling2-os/blob/v1.4.0/crates/inkling2-shell/src/http_bridge.rs) と [推論の入力検証](https://github.com/zapabob/inkling2-os/blob/v1.4.0/crates/inkling2-shell/src/native_inference.rs)。
