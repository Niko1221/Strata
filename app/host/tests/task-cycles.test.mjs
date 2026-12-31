import test from 'node:test';
import assert from 'node:assert/strict';
import { createRequire } from 'node:module';
import { build } from 'esbuild';
import { createTaskService, nextRun, validateTask } from '../server/tasks.mjs';
import {
  buildHandoffPrompt,
  shouldCatchUpMissed,
  validateChainEdge,
  validateTaskCycleFields,
} from '../server/task-cycles.mjs';
import { matchesTaskFields, taskFields, taskReviewCurrent } from '../src/lib/tasks.ts';

const bundle = await build({
  stdin: { contents: "export { scheduleText } from './src/lib/task-outcome';", resolveDir: process.cwd(), loader: 'ts' },
  bundle: true, write: false, platform: 'node', format: 'cjs', logLevel: 'silent',
  plugins: [{ name: 'store', setup(b) {
    b.onResolve({ filter: /\/store$/ }, () => ({ path: 'store', namespace: 'stub' }));
    b.onLoad({ filter: /.*/, namespace: 'stub' }, () => ({ contents: "module.exports = { useStore: fn => fn({language: 'en'}) };" }));
  } }],
});
const mod = { exports: {} };
new Function('module', 'exports', 'require', bundle.outputFiles[0].text)(mod, mod.exports, createRequire(import.meta.url));
const { scheduleText } = mod.exports;

const base = { title: 'T', prompt: 'Do work.', frequency: 'daily', at: '09:00', weekday: 1, timeZone: 'UTC' };

test('validateTaskCycleFields returns empty object for legacy inputs and rejects bad values', () => {
  assert.deepEqual(validateTaskCycleFields(base), {});
  assert.deepEqual(Object.keys(validateTask(base)), ['title', 'prompt', 'frequency', 'at', 'weekday', 'timeZone', 'mode', 'enabled']);

  assert.throws(() => validateTaskCycleFields({ modelProfileId: '../evil' }), /model profile/);
  assert.throws(() => validateTaskCycleFields({ maxHops: 0 }), /hops/);
  assert.throws(() => validateTaskCycleFields({ maxHops: 13 }), /hops/);
  assert.throws(() => validateTaskCycleFields({ handoffKeys: ['bogus'] }), /handoff/);
  assert.throws(() => validateTaskCycleFields({ alertMode: 'sms' }), /alert mode/);
  assert.throws(() => validateTaskCycleFields({ monthDay: 31 }), /month/);
});

test('nextRun supports once and monthly schedules alongside existing frequencies', () => {
  const after = Date.parse('2026-12-10T10:00:00Z');
  const oncePending = nextRun({ frequency: 'once', at: '09:00', timeZone: 'UTC' }, after);
  assert.equal(oncePending, '2026-12-11T09:00:00.000Z');

  const onceDone = nextRun({ frequency: 'once', at: '09:00', timeZone: 'UTC', lastRunAt: '2026-12-11T09:00:00.000Z' }, after);
  assert.equal(onceDone, null);

  const monthly = nextRun({ frequency: 'monthly', monthDay: 15, at: '08:30', timeZone: 'UTC' }, after);
  assert.equal(monthly, '2026-12-15T08:30:00.000Z');

  assert.match(scheduleText({ ...base, frequency: 'monthly', monthDay: 15 }), /15/);
  assert.match(scheduleText({ ...base, frequency: 'once' }), /Once/);
});

test('multi-bot chain A -> B -> C passes handoff context, switches model, and records memory', async () => {
  let disk = [];
  const seen = [];
  const modelsSelected = [];
  const memorized = [];
  const notified = [];

  const service = createTaskService({
    read: () => disk,
    write: next => { disk = next; },
    onSelectModel: async (profileId, task) => { modelsSelected.push([task.title, profileId]); },
    onRecordMemory: async task => { memorized.push(task.title); },
    notify: n => notified.push(n),
    run: async task => {
      seen.push({ title: task.title, prompt: task.prompt });
      return {
        text: `Output from ${task.title}`,
        files: task.title === 'A' ? [{ name: 'notes.md', path: '/w/notes.md' }] : [],
      };
    },
  });

  const c = service.put({ ...base, title: 'C', prompt: 'Publish.', modelProfileId: 'glimmer' });
  const b = service.put({
    ...base, title: 'B', prompt: 'Refine.', modelProfileId: 'nemochonk',
    nextTaskId: c.id, handoffKeys: ['lastLine', 'files'], alertMode: 'os',
  });
  const a = service.put({
    ...base, title: 'A', prompt: 'Triage.', modelProfileId: 'qwen4',
    nextTaskId: b.id, handoffKeys: ['lastLine', 'files', 'memory'], alertMode: 'banner',
  });

  await service.execute(a.id, { awaitChain: true });

  assert.deepEqual(seen.map(s => s.title), ['A', 'B', 'C']);
  assert.match(seen[1].prompt, /\[Previous task handoff: A\]/);
  assert.match(seen[1].prompt, /Output from A/);
  assert.match(seen[1].prompt, /notes\.md/);
  assert.match(seen[2].prompt, /\[Previous task handoff: B\]/);
  assert.deepEqual(modelsSelected, [['A', 'qwen4'], ['B', 'nemochonk'], ['C', 'glimmer']]);
  assert.deepEqual(memorized, ['A']);
  assert.equal(notified[0].alertMode, 'banner');
  assert.equal(notified[1].alertMode, 'os');
  assert.equal(notified[1].chainHop, 1);
  assert.equal(notified[2].chainHop, 2);
});

test('cycle guards reject direct self-loops and stop multi-step rings cleanly', async () => {
  let disk = [];
  const ran = [];
  const service = createTaskService({
    read: () => disk,
    write: next => { disk = next; },
    run: async task => {
      ran.push(task.title);
      return { text: `Done ${task.title}` };
    },
  });

  const a = service.put({ ...base, title: 'A', prompt: 'First.' });
  const b = service.put({ ...base, title: 'B', prompt: 'Second.', nextTaskId: a.id });
  assert.throws(() => service.put({ nextTaskId: a.id }, a.id), /itself/);
  assert.throws(() => service.put({ nextTaskId: 'missing-id' }, a.id), /not found/);

  const updatedA = service.put({ nextTaskId: b.id, maxHops: 4 }, a.id);
  const edge = validateChainEdge(service.list(), updatedA.id, b.id);
  assert.equal(edge.cycleDetected, true);

  await service.execute(a.id, { awaitChain: true });
  assert.deepEqual(ran, ['A', 'B']);
});

test('clearing modelProfileId and nextTaskId deletes them from saved task', () => {
  let disk = [];
  const service = createTaskService({
    read: () => disk,
    write: next => { disk = next; },
    run: async () => ({ text: 'ok' }),
  });
  const b = service.put({ ...base, title: 'B' });
  const a = service.put({ ...base, title: 'A', modelProfileId: 'qwen4', nextTaskId: b.id });
  assert.equal(a.modelProfileId, 'qwen4');
  assert.equal(a.nextTaskId, b.id);

  const cleared = service.put({ modelProfileId: null, nextTaskId: null }, a.id);
  assert.equal('modelProfileId' in cleared, false);
  assert.equal('nextTaskId' in cleared, false);
  assert.equal(matchesTaskFields(cleared, { ...taskFields(cleared), modelProfileId: null, nextTaskId: null }), true);
});

test('catchUpMissed schedules one startup catch-up run only when enabled', () => {
  const now = Date.parse('2026-12-31T10:00:00Z');
  const past = '2026-12-31T08:00:00.000Z';
  const stored = [
    { ...base, id: 'catch', title: 'Catch', enabled: true, catchUpMissed: true, nextRunAt: past, status: 'idle' },
    { ...base, id: 'skip', title: 'Skip', enabled: true, catchUpMissed: false, nextRunAt: past, status: 'idle' },
  ];
  assert.equal(shouldCatchUpMissed(stored[0], past, now), true);
  assert.equal(shouldCatchUpMissed(stored[1], past, now), false);

  const service = createTaskService({
    read: () => structuredClone(stored),
    write: () => {},
    now: () => now,
    run: async () => ({ text: 'ok' }),
  });
  const catchTask = service.list().find(t => t.id === 'catch');
  const skipTask = service.list().find(t => t.id === 'skip');
  assert.equal(catchTask.missedRunAt, past);
  assert.equal(Date.parse(catchTask.nextRunAt), now);
  assert.equal(skipTask.missedRunAt, undefined);
  assert.ok(Date.parse(skipTask.nextRunAt) > now);
});

test('taskReviewCurrent detects changes to modelProfileId, nextTaskId, catchUpMissed, and alertMode', () => {
  const a = { ...base, id: 'id-1', version: 1, enabled: true, mode: 'plan', modelProfileId: 'qwen4', alertMode: 'toast' };
  assert.equal(taskReviewCurrent(a, { ...a }), true);
  assert.equal(taskReviewCurrent(a, { ...a, modelProfileId: 'glimmer' }), false);
  assert.equal(taskReviewCurrent(a, { ...a, nextTaskId: 'id-2' }), false);
  assert.equal(taskReviewCurrent(a, { ...a, catchUpMissed: true }), false);
  assert.equal(taskReviewCurrent(a, { ...a, alertMode: 'os' }), false);
});

test('buildHandoffPrompt handles empty handoff and respects selected keys', () => {
  assert.equal(buildHandoffPrompt('base', null, ['lastLine']), 'base');
  const out = buildHandoffPrompt('Go', { fromTitle: 'Scan', lastLine: 'Found 3 bugs', files: [{ name: 'a.js', path: '/p/a.js' }] }, ['lastLine']);
  assert.match(out, /Found 3 bugs/);
  assert.doesNotMatch(out, /a\.js/);
});
