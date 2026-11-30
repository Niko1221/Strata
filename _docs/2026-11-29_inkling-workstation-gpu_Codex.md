# Inkling SQ-10 のゲーム併用と2枚のGPUでの推論

2026年11月29日、Windows上のStrataでRTX 3080単体とRTX 5060 Ti＋RTX 3080の両方からチャット応答を取得した。ローカルの署名なしビルドを使用した。

## 起動と切り替え

カーネルリポジトリの `Start-Strata.ps1 Game` でゲーム併用、`Start-Strata.ps1 Dual` で協調推論を起動する。切り替える前に起動時と同じモードで `-Stop` を実行する。両方とも `127.0.0.1:18086` を使用する。ゲーム用の既定値は3080単体。Dualの起動直前にVRChatが開いていれば、ランチャーは起動を見合わせる。他のゲームではGameを選ぶ。

このPCに登録したプロファイルは `workstation-vrchat` と `workstation-dual`。設定と実行ファイルは `H:\Strata\workstation\inkling-multigpu` に置いた。コマンド用ランチャーと同じ操作を、カーネルリポジトリの `Start-GpuWorkstation.cmd` から選べる。

## 実測

ローカルの `Inkling-2-Mini-SQ-10.strata`、コンテキスト4,096、同時要求1件、KVはk8v4、ドラフトなし。同じ質問を温度0で各モード1回、Strataの `/v1/chat/completions` に送った。実行開始前と応答後にVRChatが終了していたことを確認した。ゲームのFPSは測っていない。

| プロファイル | GPUの配置 | 起動完了まで | 読込後のHTTP応答 |
| --- | --- | ---: | ---: |
| workstation-vrchat | 推論プロセスからRTX 3080だけが見える。エキスパートの一部にRAMとSSDを使用 | 91.50秒 | 8.797秒 |
| workstation-dual | RTX 5060 Tiが層0–13と1,792エキスパート、RTX 3080が層14–23と1,280エキスパートを担当 | 99.69秒 | 2.782秒 |

両方とも入力29トークン、生成44トークンで、HTTP 200と回答 `7` を取得した。2枚の構成ではネイティブログの `cuda-ls 2 stages` と両GPUのUUIDに同じワーカーPID 37656を確認した。3080単体では、待機中の別サービスと区別して自分のワーカーPID 8292を3080だけに確認した。

初回の3080起動で、Strata標準のメモリ回収が517プロセスのワーキングセットを整理した。コールドエキスパートの処理はCPUで317.5 ms/token、3080へ転送する方式で116.5 ms/tokenだったので、ゲーム用プロファイルでは転送方式を選んだ。上表の計測時はWindowsの起動時メモリ回収を無効にしていた。計測後、利用者の指定に従い両モードの起動設定を `STRATA_RAM_SQUEEZE=auto` にした。起動時間とメモリ回収量は起動時の状況で変わる。

## 検証と記録

CUDA 13.5でビルドした `strata-inkling 0.1.70` に `sm_86`、`sm_120`、`sm_120a` のデバイスコードを確認した。ビルド元と配置先のSHA-256は `7aa4d1a27d97acebc943a3e0c4b4d3bf21ec270a04317e64ed5302b74de7dbfc`。JSON応答、ネイティブログ、GPUの観測値、停止結果は `H:\Strata\evidence\cooperative-inkling-20261129` の `summary.json`、`workstation-vrchat-tuned.json`、`workstation-dual-first.json` から確認できる。

Strataの対象テスト63件が合格。追加で実行した78件のうち、Intel SYCLのデバイス環境と順序を対象にした2件、Sparkのビルドオプションを検査する1件が失敗した。今回のNVIDIA実機試験は両構成とも完了した。PowerShellのワークフロー試験は5.1と7.6.9で各118アサーションが合格し、対話メニューからのDual起動プランも確認した。

添付ZIPで置き換えたカーネルリポジトリの元データは `C:\Users\downl\Desktop\rtx3080-cuda135-kernels-prezip-20261129` に保存した。GPU別のカーネル検証記録は同リポジトリの `reports` 以下にある。

10時51分（日本時間）にStrataのテストワーカー終了とポート18086の閉鎖を確認し、両GPUを次のInkling2試験チャットへ引き継いだ。その時点の空きVRAMは5060 Tiが7,547 MiB、3080が8,961 MiB。共有CHiPSワーカーは稼働を継続した。
