# Harden the remaining load-dependent host tests

## Overview
Nine flaky `app/host` test files were hardened the way commit 30c6e67eb hardened
`reliability.test.mjs` and `runtime-api.test.mjs`: deadline-bounded waits with backoff,
per-probe timeouts, early stop when a spawned host exits, explicit readiness assertions
with the host's stderr tail, and a `stop()` that always kills and reaps. No assertion was
weakened and no test was skipped.

## Background
Full-suite runs kept failing on one rotating environment-dependent file while all real
failures were fixed. Under the suite's parallel load, blind probe counts and fixed sleeps
expire while the same files pass alone.

## Prerequisites and decisions
- Pre-implementation prompt `C:\Users\downl\_docs\prompts\CLAUDE-FABLE-5.md` and the
  milspec skill mirror are absent on this PC; this blocker was recorded and the work
  continued under the AGENTS.md baseline itself.
- `inference-adopted-model.test.mjs` was measured with and without a listener on
  127.0.0.1:11434: it passes either way because the tests fake `fetch`. An unconditional
  skip would have dropped coverage, so a guard skips (with the Ollama reason) only if the
  fake could not be installed and nothing listens there.
- `tests/helpers/native-fixture.mjs` `finishJob` is shared by many files including
  `lightweight-host.test.mjs`; its 4 s probe count became a 60 s deadline.

## Files changed (all under app/host)
- `tests/split-qa2-drop.test.mjs`, `tests/chat-heartbeat.test.mjs`,
  `tests/no-acquire.test.mjs`, `tests/tune-and-timeskip-routes.test.mjs`: host startup
  waits rewritten to the 30c6e67eb pattern (180 s deadline, 250 ms→1 s backoff, 2 s
  per-probe timeout, exit check, stderr tail in the failure, reaping `stop()`).
- `tests/lightweight-host.test.mjs`: the 110 ms and 40 ms fixed sleeps became
  deadline-bounded condition waits.
- `tests/hy4-family.test.mjs`, `tests/prompt-cache-spread.test.mjs`,
  `tests/helpers/native-fixture.mjs`: job waits became 60 s deadlines with the job state
  in the error.
- `tests/abort-sweep-0217.test.mjs`: event ceilings raised to 60 s for load, the poll loop
  became deadline-based, and `within` now clears its timer (it used to keep the runner
  alive for the whole ceiling after the event fired).
- `tests/inference-adopted-model.test.mjs`: the conditional Ollama guard above.

## Commands
- `node --import ./scripts/test-fs-guard.mjs --test tests/<file>.test.mjs` for each file,
  twice each, with `NODE_COMPILE_CACHE` set.
- All nine together once while four busy CPU processes ran.

## Verification
- Each file twice: all pass (counts: 4, 10, 5, 5, 11, 4, 7, 2, 3 tests).
- Loaded combined run: 51 tests, 51 pass, 0 fail, 0 skipped, 39.3 s.

## Residual risk
The 180 s startup deadline assumes a host boots eventually; a wedged host now fails with
its stderr instead of hanging. The inference file's Ollama guard is untested in the
"fake lost" state because that state cannot be produced on this Node.
