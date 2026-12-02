# Hakua / Strata 0.10.0

[English](README.md) · [日本語](README.ja.md) · [简体中文](README.zh-CN.md) · [Deutsch](README.de.md) · [Français](README.fr.md) · [Español](README.es.md) · [Português](README.pt-BR.md) · [Polski](README.pl.md)

Hakuaは、対応する言語モデルをWindows PCで動かすStrataの派生版です。デスクトップアプリからモデルを選び、チャットやファイルの読み取りを始められます。エージェントに使わせるフォルダーとツールは自分で選べます。[Terminalの使い方](docs/TERMINAL.md)

## インストールと更新

この版の更新には署名なしインストーラーを使います。生成を終え、トレイからStrataを終了してから、普段使うWindowsアカウントで実行してください。オフライン版にはCUDAコンポーネントが含まれます。モデルの重みは別途用意してください。[Windows x64 インストーラー](https://github.com/zapabob/Strata/releases/download/v0.10.0/Strata-0.10.0-windows-x64-setup.exe) · [オフライン版とSHA-256](https://github.com/zapabob/Strata/releases/tag/v0.10.0) · [導入手順](docs/HAKUA_INSTALL.md)

## 0.10.0で加わった機能

「設定 → コンテキストとメモリ → メモリ文書」で `SOUL.md` と `MEMORY.md` をドロップして、下書きを確認してから保存できます。作成・閲覧・編集・削除に対応します。文書はStrataのプロファイル内にそれぞれ保存されます。各ファイルはUTF-8で64 KiBまでです。ローカルチャットとローカルのネイティブモデルを使うエージェントには、それぞれの先頭4,000文字までが渡ります。

「設定 → ツール」でAgent memoryを有効にすると、Hakuaメモリチャットで選択したワークスペースのノートを、そのターンだけ参照できます。Hakuaへの要約保存は別に選べます。二つの保存先は独立しています。

[公式Strata 0.2.24](https://github.com/Niko1221/Strata/releases/tag/v0.2.24)から、ワークスペース検索、SQLiteを使うローカルメモリ、画面を見て操作するブラウザーを取り込みました。メモリとブラウザーは個別に有効にできます。アーカイブしたチャットは初期設定では保持し、7日後の自動削除は「設定 → ツール」で選べます。

CUDAエンジンにはHy4-FlashのGGUF読み込みと、InklingのKVキャッシュ形式選択・拡張処理が加わりました。使えるモデルとコンテキスト長は、ファイル形式、導入したコンポーネント、GPUにより異なります。[モデル一覧](docs/MODELS.md) · [バージョン別の検証記録](docs/HAKUA_RELEASE.md)

## Hakua独自の機能

### メモリ文書

「設定 → コンテキストとメモリ → メモリ文書」へ `SOUL.md`（話し方）と `MEMORY.md`（参照用のノート）をドロップし、内容を確認して保存します。ファイル名の大文字・小文字は問いません。作成・閲覧・編集・削除はStrataが保存したコピーに反映されます。各文書はUTF-8で64 KiBまで保存できます。ローカルチャットとローカルのネイティブモデルを使うエージェントには、それぞれの先頭4,000文字までが渡ります。

### HakuaチャットでのAgent memory

「設定 → ツール」でAgent memoryを有効にし、Hakuaメモリチャットでワークスペースとそのターンの参照を選びます。選択したフォルダーのノートが回答に使われることがあります。Hakuaへの要約保存は別に選べます。二つの保存先は独立しています。

### モデルとツール

モデルごとの設定、GPUの役割指定、Inkling生成時のループ抑制、Inkling2-OSとの接続を引き継いでいます。「スキル」では手順書を取り込んで編集できます。完了した作業から手順を学ぶ機能と、必要になったときに保存済みの手順を検索する機能を選べます。[スキルの使い方](docs/WORKFLOW_SKILLS.md)

ウェブ検索にはsahenjpさんと開発者の方々によるRustXNG 0.40.1を同梱しています。検索サービスはこのPCで動作し、検索語は有効にした検索先へ送られます。配布物にはAGPLに基づく対応ソースを収録しています。Strata本体はMITライセンスで、モデルと同梱コンポーネントにはそれぞれの利用条件が適用されます。[RustXNG](https://github.com/RustXNG/RustXNG) · [ソースミラー](https://gitlab.com/sahenjp/rustxng-mirror) · [Strataのライセンス](LICENSE)
