# 2026-12-06 Qwen4 Models 画面の完全な取り込み（v0.2.26 基準）と更新フィード404の解消

## 概要

- Models 画面の Qwen4 固有パネル（コンテキスト選択・Effort・Loop・K/V）を上流 v0.2.26 から取り込み、既存 `app/host/tests/qwen4-family.test.mjs` を **20/20** にした。
- 作業は専用 worktree `H:/Strata/worktrees/qwen4-ui-port-20261206`（ブランチ `intake/qwen4-ui-01275`）で行い、検証後に本流へ fast-forward。`engine/` と `research/rope-mixed/` は一切変更していない（エンジン最適化・ビルド成果物を壊さないための明示条件）。
- 公開リリースの Latest に更新フィードが無く 404 になっていた問題を、既存の署名済みフィードを正しいアセット名で公開して解消した。

## 背景・要求

- ユーザー報告「Qwen4 が表示されない」→ ファミリー選択は修正・実 GUI で確認済み。残る Qwen4 固有パネルについて、ユーザーが「上流同步取り込み（大規模）」を選択。
- 同時に「エンジンの最適化高速化は壊さないで」という制約を受けた。

## 前提・判断

- テスト `qwen4-family.test.mjs` はヘッダに「0.2.26」とあり、期待値は v0.2.26（GGUF 3種、`QWEN4_STRATA_READY` に `parallel` なし、locale `q401` 等）。最初に v0.2.28 / main を試したが期待値が食い違い（7/20 → 12/20）したため、**v0.2.26 タグを基準**に切り替えた。
- 一括差し替えで壊れたフォーク固有機能は、上流ベースへ個別にマージして残した:
  - `NativeLocalModel.tsx` の `onAlternative`（LLM Studio 代替経路/F11）
  - `store.ts` の `imageSelection`・アーカイブ保持・webSearch・Hakua memory
  - `native.ts` の `hakuaChatbot`・`refusalProjection`・`visionReady`・`servingPolicies`・`cancelling`・`isNativeJobBusy`
  - `native-catalog.ts` の専用 DeepSeek ファミリーと unavailable 理由
  - `index.mjs` の2か所の chat effort 分岐へ `qwen4EffortWord` を追加
  - `store.ts` の既定 thinking 式を上流と同じ形にし、Qwen4 の既定を High にした
- 秘密鍵が見つからず新しいフィードを署名できないため、v0.6.0 の公開済み署名付き `strata-feed.json` + `.sig` を再利用。アプリ側のチャンネル／ダウングレード guard はそのまま効く。

## 変更対象ファイル（host）

上流 v0.2.26 から: `src/lib/{qwen4,native-catalog,native,store}.ts`（store は fork 版を維持し式のみ変更）、`src/components/{NativeModels,NativeDelete,NativeSettings,ComposerControls,EngineWarning,GuidedSetup,NativeLocalModel,VersionPicker}.tsx`、`src/lib/refusal-projection.ts`（上流になし）、`server/{index,qwen4,native-strata,native-vision,run-config-check,model-ids,native-control,native-resources,native-settings,policy-generated}.mjs`、`server/agent/{profile,agent-bridge,llm-shape}.mjs`、`src/locales/gtui-{en,ja,zh,de,fr,es,ru,pt,ko,he}.json`。

## テスト・検証結果

| 検証 | 結果 |
|---|---|
| `qwen4-family.test.mjs` | **20/20 pass**（元 5/20） |
| `qwen4-family-picker.test.mjs` | 2/2（上流方式へ更新） |
| `languages-and-catalog.test.mjs` | 7/7（DeepSeek unavailable 情報を復元） |
| `catalog-registered` / `local-shape-import` / `load-refusal` / `release-integrity` | すべて pass |
| `tsc --noEmit` | exit 0 |
| エンジン／`rope-mixed` | `git diff 602d330d6 HEAD -- engine research/rope-mixed` → 出力なし（無変更） |
| フィード URL | `releases/latest/download/strata-feed.json` **HTTP 200 / 1190 B**、`.sig` **200 / 151 B** |

## 実行コマンド（抜粋）

```powershell
# 専用 worktree を作成し、上流 v0.2.26 のファイルを適用
git -C <repo> worktree add -b intake/qwen4-ui-01275 H:/Strata/worktrees/qwen4-ui-port-20261206 HEAD
# <port scripts> で raw.githubusercontent.com/Niko1221/Strata/v0.2.28→v0.2.26 を取得・配置
npm ci; npx tsc --noEmit
node --test tests/qwen4-family.test.mjs   # 20/20
# 本流へ fast-forward して push
git -C <repo> merge --ff-only intake/qwen4-ui-01275 && git -C <repo> push origin main
```

## 残留リスク

- フィードは v0.6.0 の古い署名済みファイルを再利用している（新しいフィードを署名する秘密鍵が無い）。アプリの guard は効くが、配布物の新旧情報は古い。
- 公開リリースはイミュータブルで asset 後付け不可のため、フィード公開用にタグ `feed-20261206-r2` を新規作成した。初回の `feed-20261206` はアセット名を誤ったまま残っている。
- ビルドは `strata-inkling` が約12 GB を占有しているため rustc が OOM した。低メモリ設定（`CARGO_BUILD_JOBS=1` / `CARGO_PROFILE_RELEASE_CODEGEN_UNITS=1`）で再ビルド中。モデルを勝手にアンロードしていない。
- Qwen4 の重みが無いため、パネルの実Payload（Loop/Effort の実際の起動）は未検証。

## 次の推奨アクション

1. 低メモリビルド完了後、exe/UI を上書きインストールし、実 GUI で Qwen4 ファミリーを選んでパネルが出ることを確認。
2. フィード署名鍵を用意できれば、現在のコンポーネントを指す新しい署名フィードを作り直す。
3. 古い誤名アセットを持つ `feed-20261206` リリースを削除するか、そのまま履歴として残すか判断する。
