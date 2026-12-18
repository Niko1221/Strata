# Hakua v0.12.7a release notes (All-Engines all-in-one)

Status: draft.

Hakua v0.12.7 is published. Hakua v0.12.7a is the All-Engines all-in-one
package, built on this PC. It is not published yet.

## v0.12.7: the app-only manual release (published)

The [v0.12.7 release](https://github.com/zapabob/Strata/releases/tag/v0.12.7)
carries the Windows x64 app assets:

| Asset | SHA-256 (leading digits) |
|---|---|
| Windows x64 setup | `f385e4db…` |
| Windows x64 portable ZIP | `60868d69…` |
| `SHA256SUMS` | published with the two files |

The full SHA-256 values are in the published `SHA256SUMS`; only the leading
digits are quoted here.

The release check `verify-release --native-only` exited 0.

This is a manual release. Updates come from its release page, not from an
automatic update feed.

## v0.12.7a: the All-Engines package

The All-Engines package is one ZIP with the engine executables and the
matching engine component folders. It was built on this PC for Windows x64
with CUDA 13.5.

| Engine | Version | Size |
|---|---|---|
| `strata` | 0.1.82 | 177 MB |
| `strata-q36` | 0.1.82 | 80 MB |
| `strata-dsv41` | — | 73 MB |
| `strata-hy4` | 0.9.0 | 25 MB |
| `strata-inkling` | — | 24 MB |
| `strata-ling32` | — | 1 MB |
| `strata-ergo` | — | 1 MB |

The Q38 executable is pending. It is not in this package yet.

Sizes are the executable sizes as reported by the package build. A dash means
no separate version string was recorded for that executable.

## Engine build

- Windows x64, CUDA 13.5, C++20.
- Compiled for `sm_86` and `sm_120`.
- Built without ggml. llama.cpp is used only as an external oracle in tests;
  it is never linked or copied into the engine.

## What this release line carries

### Memory

hakua-memory 0.5.1 ships with Control 0.8.2.

### Speech

Irodori TTS for Windows 0.2.0.

### Certified-KV planner

The native planner in `strata::plan` uses integer fixed-point arithmetic. A
plan is accepted only when `2 * joint bound` stays below the margin observed
on the recomputed table. These are the hypotheses of the Lean `KVReload`
proofs.

The native planner agreed with the research planner on 600 of 600 cases. In
production, the Qwen4 path still fetches every selected page.

### Opt-in 16-expert routing

Opt-in 16-expert routing comes from `research/moe-routing`. The model config
keys `moe_topk_select` and `moe_topk_denom` select more experts and can divide
by the first N. The default is unchanged: 8 experts selected, divided by 8.

### PQ2 kernel sweep

The sweep covers 9 layouts with 8 repetitions each. It uses the exact
Wilcoxon signed-rank test with Holm correction. Lower is better; times are
microseconds.

| GPU | Tuned layout | Default layout | p |
|---|---|---|---|
| RTX 5060 Ti | `2x8x1`: 98.9 us | `4x4x1`: 214.7 us | — |
| RTX 3080 | tuned: 91.0 us | default: 114.0 us | 0.0078 |

Four invalid layouts were excluded. The p value is reported where the sweep
reported one.

## Limits

- The installer is unsigned. There is no Authenticode signature. Verify the
  SHA-256 against the published value and stop on a SmartScreen warning; do
  not bypass it.
- Volta (V100): CUDA 12 is the official engine. CUDA 13.5 runs there only
  through the community `volta-forever` workaround, which is unsupported.
- The host test suite has known environment-dependent races. They pass when
  run in isolation.
- The All-Engines package does not include the Q38 executable yet.
- The certified-KV planner does not yet save page reads on the production
  Qwen4 path.
- v0.12.7 is a manual release with no automatic update feed.

## 日本語 (概要)

Hakua v0.12.7 はアプリのみの手動リリースとして公開済みです。Windows x64
セットアップ `f385e4db…`、ポータブル ZIP `60868d69…`、`SHA256SUMS` が公開
されています。リリース検査 `verify-release --native-only` は終了コード 0
でした。

v0.12.7a は All-Engines 統合パッケージです。この PC で CUDA 13.5 向けに
ビルドしました。収録するエンジンは `strata` 0.1.82 (177 MB)、
`strata-q36` 0.1.82 (80 MB)、`strata-dsv41` (73 MB)、`strata-hy4` 0.9.0
(25 MB)、`strata-inkling` (24 MB)、`strata-ling32` (1 MB)、
`strata-ergo` (1 MB) です。Q38 実行ファイルは保留中で、まだ含まれていません。

主な内容:

- hakua-memory 0.5.1 (Control 0.8.2)
- Irodori TTS 0.2.0
- certified-KV プランナ: 研究用プランナと 600/600 で一致
- 任意の 16 エキスパートルーティング (`moe_topk_select` /
  `moe_topk_denom`、既定は 8 選択・8 除算)
- PQ2 スイープ: RTX 5060 Ti は 98.9 us 対 214.7 us、RTX 3080 は 91.0 us
  対 114.0 us (p = 0.0078)。無効な 4 レイアウトは除外

制限: インストーラは未署名で Authenticode 署名がありません。V100 の公式は
CUDA 12 で、CUDA 13.5 は非サポートの `volta-forever` 回避策のみです。ホスト
テストには環境依存の既知の競合があり、単独実行では通ります。
