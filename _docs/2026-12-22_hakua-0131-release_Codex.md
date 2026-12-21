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
