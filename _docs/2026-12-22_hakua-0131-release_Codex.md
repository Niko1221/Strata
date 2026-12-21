# Hakua 0.13.1 のバージョン統一とリリース検証

2026年12月22日（日本時間）　担当 Codex

## 目的と変更

- 対象は Hakua Windows 版。main の取り込み元は `2e9ac7701`。上流 v0.2.35 の `4df1f35a6` と v0.2.36.1 の `5e99cab09` を祖先として確認した。後者のマージは `fb3b5cb79`。上流の公開履歴は書き換えない。
- ルートの `VERSION` がアプリと Terminal のバージョンを決める。Control と CMake はその数値3項を使用する。今回の共通番号は 0.13.1。Metal の出力には既存の `-metal` を付ける。NSIS の数値欄は 0.13.1.0。既存の外部パッケージを新しい版に付け替えない。
- バージョンまたは配布物を変更したとき、以前の Windows 認定は引き継がない。未署名用の検査はアプリのセットアップ、ポータブル ZIP、SHA256SUMS の3点だけを受け付ける。署名付き更新の検証は別経路で維持する。
- GitHub で v0.12.7 配布物のファイル名と SHA-256 を確認し、履歴から欠けていたセットアップ名を追加した。旧リリースには変更を加えていない。
- 旧フローには v0.12.7 のハードコードがあった。今後はタグと配布定義を照合し、公開前の検証と公開権限を分離する。下書きの一覧は GitHub の仕様でプッシュ権限が必要なため、取得側はリポジトリのコードを実行しない。検査後に配布物の ID、サイズ、ダイジェスト、状態を再読し、同じ下書きに限って公開する。
- 全エンジン版の梱包処理から旧版と個人パスを取り除き、CUDA 13.5 の bin/x64 も照合する。番号の違うエンジンを含めない。全エンジン版は本体3点の公開処理とは別に扱う。

## 手元での確認

- `python tools/bump_hakua_product_version.py --show --check` と `python terminal/strata.py --version` を実行。CLI と build が両方 0.13.1。Python 3.12.16。
- `python tools/release_manifest.py --check`、`python tools/release/manual_windows_gate.py --manifest docs/data/release.json --candidate` に合格。未認定の実データでは `--tag v0.13.1` が終了コード1になることも確認した。
- `python tools/release/test_manual_windows_gate.py -v` が13件、`python -m unittest discover -s tools/release -p test_updater_gate.py` が5件通過。
- `python -m pytest -q terminal/tests/test_product_semver.py terminal/tests/terminal/test_tui2_023_versions.py terminal/tests/terminal/test_tuiqa_version.py terminal/tests/desktop/test_app_version.py terminal/tests/terminal/test_app_prerelease_version.py tools/test_release_manifest.py` は62件通過。変更対象の Python に Ruff を実行した。
- YAML を読み、4ジョブのシェル7箇所について `bash -n` に合格。全エンジン梱包の `-DryRun` は CUDA DLL 3本を検出。新規セットアップ、ポータブル ZIP、検証済みエンジン一式が未準備なので終了コード1。

## 公開前に必要な実物確認

Windows 用候補の配布物を確認してから `docs/data/hakua-v0.13.1.SHA256SUMS` を LF のまま固定する。公開対象は認定済みのコミットを完全な SHA で指定した下書き。ブランチからの通常の手動実行では候補を検査し、`audit_draft=true` では同じコミットの下書きまで検査する。いずれも公開操作は行わない。新しいタグの作成イベントだけが公開処理に進む。

## CI の再開と CUDA の対象

- GitHub の権限 API は有効と返したが、フォークの Actions 画面には停止通知があり、手動実行は HTTP 422 で拒否された。承認後に画面で再有効化した。コミット `ced626145103965c66dee6a1b963544a128f7800` で[公開前検査](https://github.com/zapabob/Strata/actions/runs/50863981917)が通過。タグと公開のジョブは未実行。[構成スナップショット](https://github.com/zapabob/Strata/actions/runs/50864111128)は5件成功。
- [Checks](https://github.com/zapabob/Strata/actions/runs/50864097096) で CPU プリセットが CUDA 専用ベンチを読み込む問題が見つかった。CUDA 言語の初期化後にだけ登録する。Host の HTTP 試験は、ビルド前のクリーンな作業ツリーにも実際の index.html を隔離配置し、サーバーが発行するトークンを検査する。検査内容は維持した。Python のツール試験の失敗は別途調査する。
- [Docs](https://github.com/zapabob/Strata/actions/runs/50864103885) が指摘した `STRATA_MUSE_QSA_INDEX` と `STRATA_MUSE_VERIFY_PIPELINE` の2項目を設定台帳に追加した。後者は Windows CUDA のオプション。グラフ再生無効時にはグラフ用の候補処理も無効になる。
- 今回の Hakua では Windows x64 と Ubuntu 24.04 の CUDA 13.5.1 に絞る。HIP、SYCL、Intel 専用ランナー、Metal、macOS の実行はこのフォークでは対象外。ソースと上流向けの定義は残す。両OSの CLI、Host、CPU、設定、ドキュメント検査は維持する。Windows の専用 Q38 エンジンには Windows API が必要。
- [NVIDIA 再配布一覧](https://developer.download.nvidia.com/compute/cuda/redist/redistrib_13.5.1.json) の SHA-256 と [Ubuntu イメージ](https://hub.docker.com/r/nvidia/cuda/tags?name=13.5.1-devel-ubuntu24.04) のダイジェストを固定。SM86 と SM120、5ジョブで統合版をビルドする。DSV4.1 本体だけに残っていた 0.12.6 の固定値は撤去し、CMake の共通定義を使う。ビルドとモデルなしの起動検査は実機速度の評価には含めない。

## Windows アプリのビルド

- 旧アプリは 0.13.0、旧 Control は 0.8.2。移行先は C ドライブ。既存プロファイルを配布物には含めず、利用者の設定と起動先の移行はローカルで行う。
- 公開済み v0.13.0a にある全体 ZIP と内部のポータブル ZIP の SHA-256 を個別に検査し、固定された Node、Harness、ライセンス通知だけを取り出す。Host、Control、Tauri の実行ファイルは現行ソースからビルドする。
- Python はハッシュ付きロックに一致するパッケージだけを受け入れる。Control が記録する実行パッケージとビルド時に除去した pip を分けた。起動検査には Muse の CLI、ベンチマーク、ファイル排他、PCI、トークナイザーの確認を含む。
- Windows シェルのコンパイル、GPU エンジンのリンク入力の検査、実際の配布パッケージ認定を区別する。シェルのコンパイルだけで配布を許可しない。

## 統合エンジンと Muse MoE

- GitHub の [Windows 版シェルの先行ビルド](https://github.com/zapabob/Strata/actions/runs/50871581870) は `76d365c89` で成功した。実際に同梱した Python で Control 0.13.1、28モデルと7ファミリーを確認した。後から追加した経路を含む配布用ビルドは別に検証する。
- [先行 CUDA ビルド](https://github.com/zapabob/Strata/actions/runs/50868571158) は両OSでリンクまで進み、バイナリ検査で失敗した。DSV4.1 のバージョン表示に含まれた文字列が検出され、シンボル検査は陰性だった。バージョン表示を製品とビルド ID に限定し、検査規則を維持した。
- `STRATA_UNIFIED_FAMILIES=ON` で Ling、Hy4 形式、Inkling、Ergo のエントリーを共通実行ファイルに追加する。実際に組み込まれたファミリーを `--families` で確認し、`--family <id>` で起動できる。専用形状の q4_lite は形状一致時だけ列挙する。対象は Windows と Ubuntu の CUDA 13.5。
- Muse MoE の DSV4.1-Flash-1214 はローカルの専用パックを選択する。モデルを配置する前に構成を調べ、Muse 用の語彙や QSA・Julietta を混ぜない。GUI からはホストで設定したプリセットだけを利用する。Host の Muse 関連26件と Terminal の模擬パック試験18件が通過した。実モデルの推論結果とは区別する。
- Windows のパッケージャーは MSVC の実リンク入力を Ninja のビルドグラフと照合し、統合版と依存ライブラリのダイジェストを記録する。実際にその処理を通過した成果物だけを配布候補にする。

## 統合版の初回構成確認

- `c404380f2` の両OSで、Q4 Lite 形状のときだけ作成される zstd デコーダーに、統合版の .strata リーダーが依存する問題を確認した。共有リーダーとデコーダーの条件を拡張し、形状固有のカーネルは Q4 Lite に限定したままにする。
- Control は通常の専用コンポーネントと利用者が明示した実行ファイルを尊重する。統合版を使うときは通常のファミリー列挙とセレクター経由の回答を照合する。旧版との違いを扱う模擬試験8件に合格。

## v0.2.37 の3-way統合

- [上流リリース](https://github.com/Niko1221/Strata/releases/tag/v0.2.37) のコミットは `7c98495a367b22cd968bb46f0a474058dbaf377b`。共通祖先は `5e99cab09deed62e2628d2b5a710dfe99cee9ab8`。Hakua 側は `8fc9f91e4d1954f407291efbcdb273e24bf3262a`。別の作業ツリーで Git の3-way統合結果から競合60ファイルを処理した。
- Qwen4 の更新、共有 KV、バッチ処理、Zen 3、ストリーミング、古い設定の更新を取り込み、専用パック、ネイティブキャッシュ、GPU ロール、独自の投機実行幅、停止時の状態管理を残した。構成の読み取り先と履歴情報を合わせた設定台帳は 2,670 項目。設定保存時は利用者の明示指定を優先する。
- 上流とローカルで同名だった Q8_0 をファミリー別に管理する。Unsloth の6シャードと Qwen4 Lite の2シャードを混同しない。OS 用の24 GiBの余裕を維持し、公称 RAM の補正は上流のロジックを使う。
- [HF モデルカード](https://huggingface.co/zapabobouj/Muse-Glimmer-1.5-30B-MoE4-GGUF/commit/9d19b2301ffdac5fcff928a1275d0b0c9941c921) と [課題別の履歴探索データ](https://huggingface.co/zapabobouj/Muse-Glimmer-1.5-30B-MoE4-GGUF/blob/main/benchmarks/ngram.json) に DSV4.1-Flash-1214 の DSE1 利用を明記した。重みの変更はない。
- Windows と Ubuntu の CUDA 統合エンジンを Flash-Next と Q4 Lite の形状別に構成する。NemoChonk の GGUF と NCX 専用パックは異なる読み込み先を用いる。先行ビルドで発生した Ubuntu の Inkling リンク順と CPU 版 NemoChonk 検査の量子化ライブラリ依存を修正した。

## Windows ローカル実装と配布準備

- 3-way 統合コミット `b3e586780` の後に SM86 での QSA の属性照会を修正した。実際の起動と同じテンプレート引数を使う。統合処理では既定値とリクエストの両方を含むバイアスを直接デコードとバッチ処理で使う。Flash-Next と Q4 Lite の両方で MSVC の構文検査を実行した。
- モデル画面から MoE-4 を選び、QSA をオン、RAM 配置を 512 MiB に設定して常駐を確認した。Windows の RTX 3080 と RTX 5060 Ti の両方に同じプロセスが載り、日本語の 1+1 に GUI と CLI が 2 を返した。GUI は入力 163、停止記号を含む出力 2、137.263 / 24.331 tok/s。既設エンジンを使った短い動作確認であり、最終配布版の速度や他社比を示す値ではない。DeepSeek 1214 は 4 ファイルの事前確認までを実施した。
- 外部のリンクからローカル画面を開く場合は、変更リクエストを送る前に同じオリジンからページを一度だけ取得する。変更リクエストの再送は行わない。ネイティブ版は Control の Python と検証した CUDA コンポーネントを使う。以前保存された外部アダプターの指定はネイティブ版で適用せず保持する。
- RustXNG 1.2.0 の Full プロファイルでループバック起動と 43 エンジンの構成を確認した。speech.cpp 0.20.0 の実行ファイル、ライブラリと帰属表示を照合し、旧版に紛れた 404 応答を正規のライセンスで置き換えた。Irodori CPU 0.2.0 の v5 PDD、Hakua Memory 0.5.1 とスキルを維持した。
- 8 言語で 0.13.1 のバナーを共通化した。Windows の通常版と All-in-One、Ubuntu の Flash-Next と Q4 Lite の配布物を個別に検証する。配布物と照合表の準備を終えてからタグを作る。
