/**
 * Settings > About, the update lines:
 * - QAGUI-STRIX 11-09 finding 2: the first-run card's failed engine update ("A model is running ... then press Continue") stayed under About after
 *   Continue installed the engine and after restarts (jobs persist in native-jobs.json). A failure a later finished update of the same component
 *   made right is no longer shown there.
 * - Lane 3 finding 6 (11-09): after an in-app update the row kept "Update available" until the next manual check. An update that finished after
 *   the check shown makes About check again, once per update.
 */
import test from 'node:test';
import assert from 'node:assert/strict';
import { build } from 'esbuild';
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';

const out = await build({ entryPoints: [fileURLToPath(new URL('../src/lib/native-job-diagnostics.ts', import.meta.url))], bundle: true, format: 'esm', platform: 'node', write: false, logLevel: 'silent' });
const { currentUpdateFailure, pendingEngineNotice, currentEngineTabError, updateFinishedAfter } = await import(`data:text/javascript;base64,${Buffer.from(out.outputFiles[0].text).toString('base64')}`);

const job = (id, kind, state, startedAt, extra = {}) => ({ id, kind, state, startedAt, summary: state, error: state === 'error' ? 'A model is running, so nothing was changed. Unload the model in Models, then press Continue.' : null, result: null, ...extra });

test('the Strix case: a first-run engine failure, then Continue installed the engine: About shows no failure, also after a restart (same records)', () => {
  const jobs = [job('a', 'update-engine', 'error', '2026-11-09T14:10:00Z'), job('b', 'update-engine', 'done', '2026-11-09T14:10:30Z')];
  assert.equal(currentUpdateFailure(jobs), undefined);
  assert.equal(currentUpdateFailure(JSON.parse(JSON.stringify(jobs))), undefined);
});

test('a failure with no later finished update of the same component is still shown, the last one', () => {
  const a = job('a', 'update-engine', 'error', '2026-11-09T14:10:00Z');
  assert.equal(currentUpdateFailure([a])?.id, 'a');
  assert.equal(currentUpdateFailure([a, job('b', 'update-strata', 'done', '2026-11-09T14:20:00Z')])?.id, 'a', 'another component does not settle it');
  assert.equal(currentUpdateFailure([a, job('b', 'update-engine', 'running', '2026-11-09T14:20:00Z')])?.id, 'a', 'a running retry does not');
  assert.equal(currentUpdateFailure([a, job('b', 'update-engine', 'cancelled', '2026-11-09T14:20:00Z')])?.id, 'a', 'a cancelled retry does not');
  assert.equal(currentUpdateFailure([job('b', 'update-engine', 'done', '2026-11-09T14:00:00Z'), a])?.id, 'a', 'a success before it does not');
  assert.equal(currentUpdateFailure([a, job('c', 'update-strata', 'error', '2026-11-09T14:30:00Z')])?.id, 'c', 'the last failure');
  assert.equal(currentUpdateFailure([a, job('d', 'load', 'error', '2026-11-09T14:30:00Z')])?.id, 'a', 'not an update: not here');
});

test('an interrupted update with no later finished one is still shown in About, with its own words; once a later one finished it is not', async () => {
  const { INTERRUPTED, jobErrorText } = await import(`data:text/javascript;base64,${Buffer.from(out.outputFiles[0].text).toString('base64')}`);
  const cut = { ...job('i', 'update-strata', 'error', '2026-11-09T14:10:00Z'), error: INTERRUPTED };
  const shown = currentUpdateFailure([cut]);
  assert.equal(shown?.id, 'i');
  assert.equal(jobErrorText(shown, [cut]), INTERRUPTED);
  assert.equal(currentUpdateFailure([cut, job('r', 'update-strata', 'running', '2026-11-09T14:20:00Z')])?.id, 'i', 'a retry still running: shown');
  assert.equal(currentUpdateFailure([cut, job('d', 'update-strata', 'done', '2026-11-09T14:20:00Z')]), undefined, 'settled by a later finished update: not in About (Diagnostics keeps it)');
});

test('an update that finished after the check shown asks for one new check; none before it, none without a check', () => {
  const check = '2026-11-09T14:00:00Z';
  assert.equal(updateFinishedAfter([job('u', 'update-strata', 'done', '2026-11-09T14:05:00Z')], check), 'u');
  assert.equal(updateFinishedAfter([job('u', 'update-engine', 'done', '2026-11-09T13:55:00Z', { finishedAt: '2026-11-09T14:02:00Z' })], check), 'u', 'finished after the check');
  assert.equal(updateFinishedAfter([job('u', 'update-engine', 'done', '2026-11-09T13:50:00Z')], check), undefined, 'the check is newer');
  assert.equal(updateFinishedAfter([job('u', 'update-engine', 'error', '2026-11-09T14:05:00Z')], check), undefined, 'a failed update');
  assert.equal(updateFinishedAfter([job('u', 'load', 'done', '2026-11-09T14:05:00Z')], check), undefined, 'not an update');
  assert.equal(updateFinishedAfter([job('u', 'update-engine', 'done', '2026-11-09T14:05:00Z')], undefined), undefined, 'no check shown: nothing (no network on opening Settings)');
});

test('Settings > About uses both: the failure line and the check again, once per finished update', () => {
  const src = readFileSync(fileURLToPath(new URL('../src/components/SettingsUpdates.tsx', import.meta.url)), 'utf8');
  assert.match(src, /currentUpdateFailure\(native\?\.jobs \?\? \[\], result\)/);
  assert.match(src, /pendingEngineNotice\(native\?\.jobs \?\? \[\], result\)/);
  assert.doesNotMatch(src, /j\.state === 'error' && \['update-strata', 'update-engine'\]\.includes\(j\.kind\)\)\.slice\(-1\)/);
  assert.match(src, /updateFinishedAfter\(native\?\.jobs \?\? \[\], result\?\.checkedAt\)/);
  assert.match(src, /rechecked\.current !== finished\) \{ rechecked\.current = finished; void check\(\); \}/);
});

test('#12695 / #12748: confirmed-current update checks and reconciliation clear stale update-engine error and enginePending banners while keeping new failures visible', () => {
  const staleErr = job('e1', 'update-engine', 'error', '2026-12-31T05:14:06Z', { error: 'Couldn\'t reach the update server' });
  const stalePending = job('s1', 'update-strata', 'done', '2026-12-31T07:01:56Z', { result: { enginePending: true } });
  const jobs = [staleErr, stalePending];

  // Before a newer confirmed-current check, both banners remain visible.
  assert.equal(currentUpdateFailure(jobs, null)?.id, 'e1');
  assert.equal(pendingEngineNotice(jobs, null)?.id, 's1');
  assert.equal(currentEngineTabError(jobs)?.id, 'e1');

  // A skipped or not-in-feed check (confirmedCurrent absent/false) keeps both banners visible.
  const skippedCheck = { checkedAt: '2026-12-31T08:00:00Z', strata: { status: 'current' }, engine: { status: 'current' } };
  assert.equal(currentUpdateFailure(jobs, skippedCheck)?.id, 'e1');
  assert.equal(pendingEngineNotice(jobs, skippedCheck)?.id, 's1');

  // A newer confirmed-current check clears both banners without deleting job history.
  const cleanCheck = { checkedAt: '2026-12-31T08:00:00Z', strata: { status: 'current' }, engine: { status: 'current', confirmedCurrent: true } };
  assert.equal(currentUpdateFailure(jobs, cleanCheck), undefined);
  assert.equal(pendingEngineNotice(jobs, cleanCheck), undefined);

  // Reconciled jobs (resolvedAt stamped by host on startup or check) clear banners everywhere, including Models -> Engines.
  const reconciled = jobs.map(j => ({ ...j, resolvedAt: '2026-12-31T08:00:00Z' }));
  assert.equal(currentUpdateFailure(reconciled), undefined);
  assert.equal(pendingEngineNotice(reconciled), undefined);
  assert.equal(currentEngineTabError(reconciled), undefined);

  // A newer failure after the confirmed check still shows up.
  const newerErr = job('e2', 'update-engine', 'error', '2026-12-31T09:00:00Z', { error: 'Network error' });
  assert.equal(currentUpdateFailure([...reconciled, newerErr], cleanCheck)?.id, 'e2');
  assert.equal(currentEngineTabError([...reconciled, newerErr])?.id, 'e2');
});
