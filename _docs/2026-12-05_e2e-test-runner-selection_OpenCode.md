# Implementation log: host test-runner file selection and bounded E2E (OpenCode)

- **Date**: 2026-12-05 JST
- **Worktree**: `H:\Strata\worktrees\hakua-0112-build`

## Blocker recorded before implementation

`C:\Users\downl\_docs\prompts\CLAUDE-FABLE-5.md` (canonical pre-implementation context) is **missing**;
the intake copy `C:\Users\downl\Downloads\CLAUDE-FABLE-5.md` is also missing. Per
`C:\Users\downl\AGENTS.md` and `SOP-Implementation-Start-Gate.md`, this is recorded here and work
continues only under the stricter applicable baseline: PC-wide `AGENTS.md`, the SOP set
(`SOP-Common-MILSPECLLMOps-Engineering-Standard.md`, `SOP-Implementation-Start-Gate.md`,
`SOP-TypeScript.md`), and the project `AGENTS.md`. No weaker rule is used.

## Overview / requirement

The Playwright E2E has no pass result. `app/host/scripts/test.mjs` appends `process.argv.slice(2)`
to the full 542-file list, so an attempt to run four files was actually another full-suite run and
hit its bound. Add an opt-in file-selection option that **replaces** the file list, keep the default
path byte-identical, add a focused test for the new behavior, then use it to isolate the hanging
test and obtain a real bounded E2E summary.

## Changed files

- `app/host/scripts/test-files.mjs` (new): `selectTestFiles(args, discovered)` — an opt-in
  replacement for the file list, with path normalisation, duplicate removal, and loud refusal of
  unknown or escaping paths.
- `app/host/scripts/test.mjs`: imports the helper; `discovered` replaces the old inline `files`
  constant; `passthrough` and the selected list are spread into `node --test` instead of all CLI
  args plus every file. With no file arguments the list is still the full sorted set.
- `app/host/tests/test-runner-files.test.mjs` (new): 5 focused tests covering the default path,
  replacement, bare/backslash paths, flag passthrough, and unknown-file refusal.

## Commands run and results

- `npm test -- tests/test-runner-files.test.mjs` with `STRATA_TEST_CONCURRENCY=2`: **EXIT=0 in 1.0 s**,
  `# tests 5 / # pass 5 / # fail 0` (`H:\Strata\builds\test-runner-selection.log`). This is the first
  real E2E-runner summary in this round and proves the new selection replaces, rather than appends.
- `npm run typecheck`: exit 0, announced as `strata@0.11.3`.
- A batch of the five test files following the last file that completed in the stalled full run
  (`bad-host-header`, `basinkv`, `blocked-folders`, `board`, `bootstrap-hang-0213`) is running under
  a 180-second bound to locate the stall; result to be added when it returns.

## The hanging test, isolated

Per-file runs with a 60-second bound: `bad-host-header` **TIMEOUT**; `basinkv` 2.9 s,
`blocked-folders` 1.5 s, `board` 1.8 s, `bootstrap-hang-0213` 8.2 s — all four exit 0. The
stalled full run's last failing test was `malformed JSON on inference routes returns 400…`
(`tests/bad-host-header.test.mjs:117`).

Root cause: the fork's `startHost(t)` helper called `t.after(done)` unconditionally
(`bad-host-header.test.mjs:35`), but the malformed-JSON test calls `startHost()` with no `t`
(`:118`) and registers `t.after(h.done)` itself (`:119`). The resulting `TypeError` happened after
the host process was spawned, leaving it alive with piped stdio, so Node never exited. Upstream's
`startHost()` has no `t` parameter and returns `done` in the result object; every call site
registers cleanup. The fork's diagnostics and extra environment isolations are kept; the helper now
registers cleanup only when a `t` is supplied and always returns `done`. Four orphan test hosts from
the killed runs were removed before retesting.

### Result after the fix

`npm test -- tests/bad-host-header.test.mjs` with `STRATA_TEST_CONCURRENCY=2`: **EXIT=0 in 24.7 s**,
`# tests 4 / # pass 4 / # fail 0` (`H:\Strata\builds\e2e-bad-host-fixed.log`). The malformed-JSON
test now takes 7.7 s instead of failing in 15 ms. The full bounded suite and py-tests shard 1/2
are running with the fix in place.

## Full E2E result after the fix

`npm test` with `STRATA_TEST_CONCURRENCY=2`, 1,200-second bound: **EXIT=1 in 1,090.4 s** — the suite
no longer hangs. `H:\Strata\builds\host-tests-full-fixed.log` (10,761 lines) reports
`# tests 3300 / # pass 2928 / # fail 171 / # cancelled 1 / # skipped 200 / # todo 0 /
# duration_ms 1088977`. Representative failures: 25 `ENOENT … data\experimental-speed-projection`
(the directory is not tracked anywhere in this repo), 6 `Refusing recursive test cleanup outside
scratch`, 6 `composer(...).props.setDraft is not a function`, and stale esbuild stubs
(`No matching export in "stub:store" for import "archivedChatRetentionEnabled"`). These track the
fork's retained app-host test fixtures, not the runner change. Two tracked non-ASCII `_docs` paths
were again absent from the fresh worktree and were restored from HEAD (`git checkout --`, re-audit
0 missing).

## Residual risks

- The full suite has not passed. Identifying one hanging file does not prove the other 537 are
  clean; a bounded full run is still needed once the hang is fixed.
- Changing the test runner is a developer-tool change, not a product feature; the release tag
  already published is unaffected by this source change, which lands on `main` after the tag.
- The canonical pre-implementation prompt remains missing (recorded above).
