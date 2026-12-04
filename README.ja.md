# Hakua / Strata 0.11.0

Hakua は Windows 向けの [Strata](https://github.com/Niko1221/Strata) フォークです。対応するローカルモデルでチャット、ファイル分析、エージェント作業ができます。デスクトップアプリと Terminal はモデルライブラリを共有し、メモリ文書をエージェントが読むタイミングは利用者が選べます。

[Windows x64 インストーラー](https://github.com/zapabob/Strata/releases/download/v0.11.0/Strata-0.11.0-windows-x64-setup.exe) · [配布ファイル](https://github.com/zapabob/Strata/releases/tag/v0.11.0) · [English](README.md) · [简体中文](README.zh-CN.md) · [Deutsch](README.de.md) · [Français](README.fr.md) · [Español](README.es.md) · [Português](README.pt-BR.md) · [Polski](README.pl.md)

## 0.11.0 の変更点

公式 Strata 0.2.25 に追従し、Ling-3.2-Air のモデル選択とサービング API を取り込みました。画像入力、思考のオン・オフ、任意の MTP ドラフトを選べます。Ling には専用エンジンとモデルが必要で、画像入力には対応するビジョンファイルも必要です。GUI には稼働中のエンジンが報告する実効コンテキスト上限が表示されます。

Hakua では、対応するローカル GGUF の直接読み込み、チャット単位のモデル選択、GPU の役割指定、ターンごとの Agent メモリ参照許可を引き続き使えます。Qwen3.6 の層別メタデータを含む GGUF の読み込みに対応し、Inkling では適応配置と SSD 上のエキスパート保存を維持しています。[Ergo](docs/ERGO_12GB_VRAM.md) は明示的に有効化するソースビルドです。

デスクトップと Terminal に Hakua Memory 0.4.0 を同梱しました。既存のプロファイルは同じメモリストアを使います。対応バックエンドでノートを参照するか、生成した要約を保存するかは、ターンごとに個別に選べます。

BasinKV を Windows CUDA SM120a 向けの実験機能として選べます。対象は対応する Qwen3.6 系のローカル GGUF です。全注意層の KV キャッシュの一部を GPU に置き、長い履歴はシステム RAM に保存します。[BasinKV の導入方法](docs/BASINKV.md)

## Windows での導入・上書き更新

1. 実行中のリクエストが終わったら、タスクトレイから Strata を終了します。
2. x64 インストーラーをダウンロードし、配布ページの `SHA256SUMS.txt` と照合します。
3. 普段の Windows アカウントでセットアップを実行します。既存のユーザー単位のアプリが更新され、同じプロファイルとモデルの保存先を使います。再起動後は「設定」→「このアプリについて」でバージョンを確認できます。
4. 必要に応じて、モデルと GPU に合うエンジンコンポーネントを追加します。[導入ガイド](docs/HAKUA_INSTALL.md) にオフライン導入とエンジンの選び方があります。モデルの重みは各配布元から取得してください。

アプリと Terminal 0.11.0 · Control 0.8.0 · CUDA エンジン 0.10.0。配布内容と検証範囲は [リリース記録](docs/HAKUA_RELEASE.md)、コマンド操作は [Terminal ガイド](docs/TERMINAL.md) をご覧ください。

Strata、DeepSeek Harness、[RustXNG](https://github.com/RustXNG/RustXNG) の開発者に感謝します。ソースは [MIT ライセンス](LICENSE) です。各モデルと付属コンポーネントにはそれぞれの条件が適用されます。
