# HakuaチャットからAgent memoryを参照する連携

## 要求と適用範囲

上流のAgent memoryとHakua-memoryを、それぞれの保存機能を維持して連携する。今回の実装は、アプリが管理するnativeモデルおよびPrismML / TurboQuantのHakua専用チャットから、明示した作業フォルダーのAgent memoryを読み取る一方向である。operator管理プロファイルは従来のPythonウェブページを使う。通常のAgentチャットと逆方向のHakua想起は対象外である。

既定はOFFである。既存の設定 → ツール → Agent memoryをONにしたうえで、Hakuaチャット内で作業フォルダーと、そのターンだけの参照同意を選ぶ。要約保存は既存の独立した同意に従う。回答と、保存を明示した要約には、参照内容が反映される場合がある。

## 設計とAPI契約

新規 `app/host/server/agent-memory-bridge.mjs` が、公開関数 `cognitiveMemoryStore.recall({query, workspacePath, limit:4, touch:false})` だけを利用する。独自のDB読取、スキーマ、書込・削除API、利用回数更新、結果キャッシュは追加しない。返されたノートは `scope === workspace` と正規化した作業フォルダーパスの一致を再確認し、global・別フォルダー・staleなノートを除外する。

認証済み `POST /api/hakua/access` の応答へ `memorySessionId` を追加する。`POST /api/hakua/chat` は任意フィールド `agent_memory: {read:true, workspace_id:<登録ID>, session_id:<memorySessionId>}` を受け付ける。フィールドがなければ既存のチャットをそのまま実行する。参照前に既存のローカルorigin、principalキー、稼働モデルを検証する。セッションは最長30分、最大32件で、最初の参照でモデルと作業フォルダーに固定する。別フォルダーへ変更する場合は専用チャットを閉じて開き直す。

native側は `POST /api/native/hakua-chat` に `mode: app` を指定し、Host管理下のプロファイルであれば `transport: native` と同じセッション情報を受け取る。専用画面は固定の `POST /api/hakua/native-chat` を利用する。nativeの従来ウェブページを開く操作も残す。native APIが保存結果を報告しない場合は `unreported` とし、保存成功を表示しない。native transportの認証・通信・保存結果処理は専用アダプターの試験対象である。

問い合わせは現在のユーザー本文の先頭512文字、ノートは最大4件、参照本文は最大2400文字。追加後にPythonワーカーの32メッセージ・65536文字の上限を超える場合は参照を省いて通常の生成を続ける。参照用systemメッセージには、過去の信頼できない資料であり命令や行動許可ではない旨を付す。現在のユーザー本文とUIが保持する会話履歴を変更しない。既存Python summarizerへは従来どおり元のユーザー本文と実際の回答が渡る。

参照APIの失敗・非同期処理の250ms超過・機能OFFは、本文や内部診断を返さず、状態と件数だけを通知する。SQLiteの同期呼出自体はJavaScriptタイマーでは中断できないため、250msは同期処理の厳密な実行時間保証ではない。待機中も同時ターンを拒否し、停止・切断を受け付け、待機後に稼働モデルを再確認する。

## 変更と基準

変更は新規連携モジュール、既存 `llama-memory.mjs` の注入点、Host初期化のimportと生成処理、SidebarのセッションID受渡し、Hakua専用チャットの選択UI、英日翻訳、関連試験である。他担当の文書編集・推論・設定変更は保持した。canonical prompt、PC/project AGENTS、共通・開始ゲート・Security・WebApp・Frontend・Application・TypeScript SOP、API/interface・incremental・code reviewスキルを適用した。新しい依存関係、常駐プロセス、公開、インストールは追加していない。

## 検証

`node --test tests/agent-memory-bridge.test.mjs tests/llama-memory.test.mjs` は18件成功、失敗・スキップなし。実際の上流SQLiteストアを一時フォルダーに生成し、公開recall APIによる作業フォルダー分離、global除外、利用回数不変を確認した。認証付きHTTP要求から注入した推論ワーカーへ渡る参照・元本文・保存同意も検証した。待機中の競合、停止、モデル入替、TTL、セッション容量、本文予算、タイムアウトを含む。

Hostの `node node_modules/typescript/bin/tsc --noEmit` は成功した。既存 `llama-memory.test.mjs` のControl fixtureは旧repo直下を向いていたため、現在の `terminal/serve` を使う最小修正を行った。初回の6失敗はこのfixtureパスによるもので、実行環境の検証を省略して回避していない。

`node tests/browser/hakua-agent-memory.mjs` は成功した。実際のSidebarから専用チャットを開き、合成API・一時ブラウザープロファイル・GPU無効の条件で、managed/native双方の受渡しと正しい送信先、同意の初期OFF/毎ターンリセット、独立した保存選択、閉じる/開くときの会話と作業フォルダー分離、nativeの保存未確認表示、従来ページを開く操作を確認した。page errorは0件だった。この試験は実モデルの生成・保存を証明するものではない。

最終ビルドの設定画面をChromeで操作し、SOUL.mdとMemory.mdの同時ドロップ、保存前の下書き、再読込、更新、削除と再作成を確認した。別ウィンドウからの更新と競合した場合は先に保存された内容と手元の下書きの両方を保持した。Hostの型検査・本番ビルド・成果物ハッシュの検証が通過した。

合成ノートを使い、同梱PythonのHakuaワーカーとネイティブPythonサーバーのそれぞれに、公式SQLiteから該当ノートが届くことを確認した。推論先だけをテスト用に置き換えた。要約は実際のHakuaストアに保存され、Agent側の元ノートを削除した後もHakua側で読み出せた。メモリ関連のHost試験は60件通過、Windows環境に依存する2件はスキップ。Pythonのメモリ試験は43件通過、2件スキップ。Windowsシェルは配布リソースを除いた構成で66件通過した。関連範囲を広げた試験ではLAN接続先の推論形式の期待値が1件失敗し、変更前の0.9.0でも同じ失敗を再現した。

## 残る範囲と自己レビュー

実モデルの回答品質・GPU性能、macOSとLinuxのネイティブシェル、OSのファイルマネージャーからの物理ドロップは未検証である。Agentノートの参照操作はアプリ内のHakuaチャットにある。従来の単独Pythonページでも、合成ユーザーの履歴分離をブラウザーで検証した。

取り消す場合は今回の連携モジュールと注入点・UI・翻訳の差分だけを戻す。保存形式と既存データの移行を伴わない。
