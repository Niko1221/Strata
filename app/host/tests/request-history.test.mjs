import { test } from 'node:test';
import assert from 'node:assert/strict';
import { build } from 'esbuild';
const built = await build({ entryPoints: ['src/lib/serving-requests.ts'], bundle: true, write: false, format: 'esm' });
const { requestView, requestStatus, recordedDuration } = await import(
  'data:text/javascript;base64,' + Buffer.from(built.outputFiles[0].contents).toString('base64')
);

const request = {
  id: 'r1',
  at: '2026-03-20T08:30:00Z',
  client: 'Editor',
  model: 'Local-Llama',
  endpoint: '/v1/messages',
  instanceId: 'a',
  state: 'done',
  durationMs: 85,
};
const history = [
  request,
  { ...request, id: 'r2', state: 'queued', durationMs: 0 },
  { ...request, id: 'r3', state: 'error', durationMs: 0, instanceId: 'b' },
  { ...request, id: 'r4', state: 'generating', durationMs: 0, at: '2026-03-20T08:32:00Z' },
  { ...request, id: 'r5', durationMs: null, at: '2026-03-20T08:31:00Z', instanceId: 'b' },
];
test('zero recorded duration is distinct from an in-progress or unavailable duration', () => {
  assert.deepEqual(history.map(recordedDuration), [85, null, 0, null, null]);
  const { matches } = requestView(history, 'all', 'all', '', 'durationMs');
  assert.deepEqual(
    matches.map(r => r.id),
    ['r1', 'r3', 'r4', 'r5', 'r2'],
  );
  assert.equal(history[1].id, 'r2', 'sorting does not mutate live history');
});
test('counts are scoped to model, independent of status and query', () => {
  const view = (model = 'all', filter = 'all', term = '') => requestView(history, model, filter, term, 'at');
  assert.deepEqual(view('b', 'error', 'missing').counts, { generating: 0, queued: 0, done: 1, error: 1 });
  assert.equal(view('b', 'error', 'missing').matches.length, 0);
  assert.deepEqual(
    view('a', 'active').matches.map(r => r.id),
    ['r4', 'r2'],
  );
  for (const term of ['r3', 'editor', 'llama', 'messages']) assert.equal(view('b', 'error', term).matches.length, 1);
});
test('cancellation is acknowledged only when a stopped request actually terminates', () => {
  const cancelled = { ...request, cancelRequested: true, cancellable: false };
  assert.equal(requestStatus({ ...cancelled, state: 'generating' }), 'Cancelling…');
  assert.equal(requestStatus({ ...cancelled, state: 'error', error: 'Request cancelled.' }), 'Cancelled');
  assert.equal(requestStatus({ ...cancelled, state: 'error', error: 'Client timed out.' }), 'Error');
  assert.equal(requestStatus(cancelled), 'Done');
});
