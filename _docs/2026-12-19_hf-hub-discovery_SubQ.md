# Hugging Face Hub discovery for the model catalog

Date: 2026-12-19 · Agent: SubQ (Savant 1.4) · Worktree: `.worktrees/hakua-0127-release` (branch `main-merge`)

## Summary (概要)

An opt-in, cached discovery of Hugging Face Hub GGUF repositories whose declared
architecture the Strata engine can run. It is reachable from the Models screen
("Browse HF Hub") and from the Terminal (`strata models remote`). Nothing runs at
startup, no weights are downloaded, and the existing catalog is untouched.

## Background and requirement (背景・要求)

The model catalog was static: a person could only see models Strata already knew.
LM Studio lists what exists on the Hub. This adds that view while keeping the
rules of this repository: opt-in, no startup network, no partial cache writes,
private/invalid repositories skipped, and the current catalog byte-identical when
discovery is off.

## Premises and decisions (前提・判断)

- The Hub's own metadata names the architecture (`gguf.architecture`, else
  `config.model_type` / `config.architectures`), so no weights are read.
- The architecture -> family table is static in each module and mirrors
  `strata_control/models.py` `SUPPORTED_ARCHITECTURES` (plus `ling32` and
  `nemochonk`, which the engines run). It is duplicated in the host (`.mjs`) and
  the Terminal (`.py`) because the Terminal cannot depend on Node; both carry a
  comment to keep the tables in step.
- The host and the Terminal share one cache: `STRATA_HOME/data/hf-discovery.json`
  (`~/.strata/data` by default - the host's `DATA_DIR`).
- `strata models remote` is the CLI form (a subcommand is cleaner than bending
  `models --remote`, which has no subcommand today).

## Files changed (変更対象ファイル)

New:
- `app/host/server/hf-discovery.mjs` - Hub query, architecture filter, catalog entries, atomic cache, HTTP handler factory.
- `app/host/src/components/HfHubBrowser.tsx` - the "Browse HF Hub" dialog.
- `app/host/tests/hf-discovery.test.mjs` - filter, cache, offline/timeout, skip, handler, abort (8 tests).
- `terminal/strata_control/hf_discovery.py` - the Terminal's own query and the shared cache.
- `terminal/strata_cli/hf_models_cmd.py` - `strata models remote` output.
- `terminal/tests/terminal/test_hf_discovery.py` - filter, cache, offline, skip, CLI (6 tests).

Modified:
- `app/host/server/index.mjs` - `GET /api/hf-discovery` (cache only) and `POST /api/hf-discovery/refresh` (Hub), wired to the module.
- `app/host/src/components/NativeModels.tsx` - the "Browse HF Hub" button and dialog.
- `terminal/strata_cli/cli.py` - the `models remote` parser and dispatch.

## Implementation details (実装詳細)

- `createHfDiscovery({directory, fetchImpl, timeoutMs})` never touches the
  network on construction. `cached()` reads the JSON cache; `refresh()` asks
  `GET /api/models?filter=gguf&sort=downloads&limit=N`, then one info request per
  repository (4 at a time, `?blobs=true` for file sizes), and writes the cache only
  after a complete answer, through a temp file + rename.
- Entries: `{id, family, architecture, name, repo, quants:[{quant, bytes, sized, files}], bytes, downloads, likes, gated, updatedAt}`.
  Shards of one quant are summed; `mmproj`/`imatrix` files are skipped.
- One overall deadline (`AbortSignal.timeout`, default 20 s) is combined with the
  request's abort signal (the route aborts when the response closes).
- 401/403/404/410 details and private/disabled repositories are skipped; if the
  search itself fails nothing is written; if every repository is unreadable the
  refresh fails and the old cache stays.
- The GUI reads the cache first and refreshes on request; the CLI uses a fresh
  cache (<24 h) unless `--refresh`, then saves the new one.

## Commands run (実行コマンド)

```powershell
cd app/host
npx tsc --noEmit
node --import ./scripts/test-fs-guard.mjs --test tests/hf-discovery.test.mjs

cd terminal
py -m pytest tests/terminal/test_hf_discovery.py -q
py strata.py models remote --search Qwen3.8 --limit 3 --refresh --timeout 30   # live Hub check
py strata.py models remote --help
py strata.py models list --install-dir <terminal folder>
```

`NODE_OPTIONS` was cleared and `NODE_COMPILE_CACHE` set to the session's compile
cache for Node commands (the machine's `--use-openssl-ca` conflicts with its
`NODE_USE_SYSTEM_CA=1`).

## Test and verification results (テスト・検証結果)

- `npx tsc --noEmit` (app/host): exit 0.
- `node --import ./scripts/test-fs-guard.mjs --test tests/hf-discovery.test.mjs`:
  8 tests, 8 passed, 0 failed.
- `py -m pytest tests/terminal/test_hf_discovery.py -q`: 6 passed.
- `node --check` and `py -m py_compile` on every changed file: clean.
- Live Hub query returned three Qwen3.8 GGUF repositories with families, quant
  names and sizes, and wrote the cache (no weights downloaded).
- Not run: the whole `python tools/check` suite and the app's full `npm test`
  suite (long-running); the task's specified checks were run.

## Residual risks (残留リスク)

- The architecture table can drift from the engine's family list; it is commented
  in both places but not generated.
- The family label is coarse where architectures are shared (`qwen4exp` is used by
  Qwen3.8-Flash-Next GGUFs and the Qwen4 program, so it is labelled
  `qwen4-35b-a3b`).
- The Hub's `gguf`/`config` metadata is not guaranteed for every repository; such
  repositories are simply skipped.
- The dialog has no dedicated CSS beyond existing classes, and was checked by
  typecheck, not by a browser run.

## Next actions (次の推奨アクション)

- Add a browser flow for the dialog when a UI test harness is available.
- Generate the architecture table from `strata_control/models.py` if the two
  copies ever diverge.
- Consider a "Use this repo" action that hands the repo to the existing setup
  download path (today discovery is read-only by design).
