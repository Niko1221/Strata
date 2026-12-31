import test from 'node:test';
import assert from 'node:assert/strict';
import { blankTask, confirmedCreation, needsTaskAccessReview, newTaskRequestId, taskFields, taskPath, taskSuggestion } from '../src/lib/tasks.ts';
import { createTaskService, validateTask } from '../server/tasks.mjs';

const proposal = { title: 'Review', prompt: 'Summarize these notes.', frequency: 'weekly', at: '08:30', weekday: 5 };

test('a lost creation reply can be recovered or retried without scheduling the same draft twice', () => {
  let disk = [];
  const start = () => createTaskService({
    read: () => structuredClone(disk), write: tasks => { disk = structuredClone(tasks); },
  });
  const service = start();
  const fields = { ...taskFields({ ...blankTask(), ...proposal }), enabled: true };
  const request = { ...fields, createRequestId: newTaskRequestId() };
  const first = service.put(request);
  assert.equal(confirmedCreation(service.list(), request.createRequestId, fields), first);
  assert.equal(confirmedCreation(service.list(), newTaskRequestId(), fields), undefined);
  assert.equal(service.put(request), first);
  const restarted = start();
  const replay = restarted.put(request);
  assert.equal(replay.id, first.id);
  assert.equal(replay.version, first.version);
  assert.equal(restarted.list().length, 1);
  const changed = restarted.put({ enabled: false }, first.id);
  assert.equal(confirmedCreation(restarted.list(), request.createRequestId, fields), undefined);
  assert.throws(() => restarted.put(request), { code: 'task-changed' });
  assert.equal(restarted.list()[0], changed);
  assert.notEqual(restarted.put({ ...request, createRequestId: newTaskRequestId() }).id, first.id);
  assert.notEqual(restarted.put(fields).id, restarted.put(fields).id, 'older clients still create independent tasks');
  assert.throws(() => restarted.put({ ...request, createRequestId: '' }), /request ID/);
});

test('a failed store write cannot be mistaken for an already saved task', () => {
  let fail = true;
  const service = createTaskService({ read: () => [], write: () => { if (fail) throw new Error('disk full'); } });
  const request = { ...proposal, createRequestId: newTaskRequestId() };
  assert.throws(() => service.put(request), /disk full/);
  assert.deepEqual(service.list(), []);
  fail = false;
  const saved = service.put(request);
  assert.deepEqual(service.list(), [saved]);
});

test('new tasks and unsaved templates start paused and read only, including after a frequency change', () => {
  const blank = blankTask();
  assert.equal(blank.mode, 'plan');
  assert.equal(blank.enabled, false);
  const fields = taskFields({ ...blank, ...proposal, mode: 'bypass', enabled: true });
  for (const frequency of ['hourly', 'daily', 'weekdays', 'weekly']) {
    const saved = validateTask({ ...fields, frequency });
    assert.equal(saved.mode, 'plan');
    assert.equal(saved.enabled, false);
  }
});

test('editing preserves saved timing, activation and permissions without writing back results or dismissals', () => {
  for (const mode of [undefined, 'plan', 'manual', 'bypass']) {
    for (const enabled of [true, false]) {
      const current = { ...proposal, timeZone: 'Pacific/Auckland', mode, enabled };
      const fields = taskFields({ ...current, id: 'existing', ackedAt: 'previous attempt', output: 'old answer', status: 'done' });
      assert.deepEqual(fields, { ...current, mode: mode ?? 'plan' });
    }
  }
});

test('a run starting during an edit blocks the save but allows the same draft to be retried after it ends', async () => {
  const { promise, resolve } = Promise.withResolvers();
  const service = createTaskService({ read: () => [], write: () => {}, run: () => promise });
  const task = service.put({ ...blankTask(), ...proposal, mode: 'manual', ackedAt: 'previous attempt' });
  const fields = { ...taskFields(task), prompt: 'List the open questions.' };
  const run = service.execute(task.id);
  assert.throws(() => service.put(fields, task.id), /current run/);
  resolve({ text: 'Previous instructions completed.' });
  await run;
  const saved = service.put(fields, task.id);
  assert.equal(saved.prompt, fields.prompt);
  assert.equal(saved.mode, 'manual');
  assert.equal(saved.enabled, false);
  assert.equal(saved.output, 'Previous instructions completed.');
  assert.equal(saved.ackedAt, null);
});

test('suggestions may set text and timing only, even when the response contains a full task', () => {
  const manual = taskFields({ ...blankTask(), title: 'Original', prompt: 'Manual draft' });
  const ai = taskSuggestion({
    ...proposal, id: 'other-task', mode: 'bypass', enabled: true, timeZone: 'Pacific/Auckland', archived: true,
  });
  assert.deepEqual(ai, proposal);
  assert.equal(manual.prompt, 'Manual draft');
  for (const mode of ['plan', 'manual', 'bypass']) {
    for (const enabled of [true, false]) {
      const current = { ...manual, mode, enabled };
      assert.deepEqual(validateTask({ ...current, ...ai }), { ...current, ...proposal });
    }
  }
});

test('invalid suggestions cannot be applied, including invalid hidden hourly or daily fields', () => {
  for (const malformed of [null, [], {}, 'bad response']) assert.equal(taskSuggestion(malformed), null);
  for (const bad of [
    { title: 5 }, { title: '  ' }, { title: 'a'.repeat(121) },
    { prompt: false }, { prompt: '\n' }, { prompt: 'b'.repeat(12001) },
    { frequency: 'yearly' }, { at: '24:00', frequency: 'hourly' }, { at: '23:60' }, { at: '8:45' },
    { weekday: '0' }, { weekday: -1 }, { weekday: 7, frequency: 'daily' }, { weekday: 1.5 },
  ]) assert.equal(taskSuggestion({ ...proposal, ...bad }), null);
  const limits = { ...proposal, title: 'a'.repeat(120), prompt: 'b'.repeat(12000), weekday: 0, at: '00:00' };
  assert.deepEqual(taskSuggestion(limits), limits);
});

test('automatic changes require confirmation on escalation, new instructions or enabling repeats', () => {
  const paused = taskFields({ ...blankTask(), ...proposal });
  const automatic = { ...paused, mode: 'bypass' };
  const enabled = { ...automatic, enabled: true };
  for (const mode of ['plan', 'manual']) assert.ok(needsTaskAccessReview({ ...paused, mode }, automatic));
  assert.ok(needsTaskAccessReview(automatic, { ...automatic, prompt: 'Rename a file' }));
  assert.ok(needsTaskAccessReview(automatic, enabled));
  assert.ok(needsTaskAccessReview(enabled, { ...enabled, frequency: 'hourly' }));
  assert.equal(needsTaskAccessReview(enabled, automatic), false);
  assert.equal(needsTaskAccessReview(automatic, paused), false);
  assert.equal(needsTaskAccessReview(enabled, { ...enabled, title: 'Rename task' }), false);
});

test('edits carry the settings version and attempt actions also identify the run shown', async () => {
  const service = createTaskService({ read: () => [], write: () => {}, run: async () => ({text: 'Example'}) });
  const first = service.put({ ...blankTask(), ...proposal });
  const current = service.put({ enabled: true }, first.id);
  assert.notEqual(current.version, first.version);
  await service.execute(current.id);
  const link = op => new URL(taskPath(current, op), 'http://localhost').searchParams;
  assert.equal(link('edit').get('version'), String(current.version));
  assert.equal(link('edit').has('attempt'), false, 'a draft can still be saved after a run ends');
  for (const op of ['stop', 'run', 'update']) assert.equal(link(op).get('attempt'), current.lastRunAt);
  assert.equal(taskPath({id:'older'}, 'run'), '/api/tasks/older/run?version=0&attempt=');
});
