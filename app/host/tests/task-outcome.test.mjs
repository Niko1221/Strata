import test from 'node:test';
import assert from 'node:assert/strict';
import { createRequire } from 'node:module';
import { build } from 'esbuild';
import React from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import { createAgentTaskRunner } from '../server/agent/task-run.mjs';
import { createTaskService, nextRun } from '../server/tasks.mjs';

// Render the actual sheet body, including Markdown and disclosures, without a host.
const bundle = await build({
  stdin: { contents: "export * from './src/components/TaskDetail'; export * from './src/lib/task-outcome'; export * from './src/lib/task-handover';", resolveDir: process.cwd(), loader: 'ts' },
  bundle: true, write: false, platform: 'node', format: 'cjs', jsx: 'automatic', logLevel: 'silent',
  loader: { '.css': 'empty' }, external: ['react', 'react-dom', 'react/jsx-runtime'],
  plugins: [{ name: 'store', setup(b) {
    b.onResolve({ filter: /\/store$/ }, () => ({ path: 'store', namespace: 'stub' }));
    b.onLoad({ filter: /.*/, namespace: 'stub' }, () => ({ contents: "module.exports = { useStore: fn => fn({language: 'en'}) };" }));
  } }],
});
const mod = { exports: {} };
new Function('module', 'exports', 'require', bundle.outputFiles[0].text)(mod, mod.exports, createRequire(import.meta.url));
const { taskOutcome, outcomeLabel, taskHandoverMessage, taskAnswer, splitTaskOutput, when, scheduleText, TaskDetail } = mod.exports;
const render = task => renderToStaticMarkup(React.createElement(TaskDetail, { task }));
const base = { title: 'Review notes', prompt: 'Summarize the meeting.', frequency: 'daily', at: '08:00', timeZone: 'America/New_York' };
const file = { name: 'notes.md', path: '/work/notes.md' };
const start = '2026-05-04T02:00:00Z';

function scheduler(run, initial = []) {
  let records = initial;
  return createTaskService({ read: () => records, write: r => { records = structuredClone(r); }, run });
}

test('the outcome, detail and handoff agree, including older hosts with stale answers, files and errors', () => {
  for (const [status, error, outcome] of [
    ['idle', null, 'never'], ['running', 'old problem', 'running'], ['error', 'failure', 'error'],
    ['cancelled', 'Run stopped.', 'stopped'], ['interrupted', null, 'interrupted'],
    ['done', 'failure', 'error'],
  ]) {
    const task = { ...base, status, error, lastRunAt: start, output: 'old answer', files: [file], demo: true };
    assert.equal(taskOutcome(task), outcome);
    for (const text of [render(task), taskHandoverMessage(task)]) {
      assert.ok(text.includes(outcomeLabel(task)));
      assert.doesNotMatch(text, /old answer|old problem|notes\.md|Example/);
    }
  }
  const task = { ...base, status: 'done', lastRunAt: start, resultRunAt: '2026-04-04T02:00:00Z', output: 'old answer', files: [file] };
  assert.equal(taskAnswer(task), '');
  assert.doesNotMatch(taskHandoverMessage(task), /old answer|notes\.md/);
  assert.equal(taskOutcome({ ...base, lastRunAt: start }), 'interrupted');
});

test('a blocked operation keeps its partial result, real files and run permissions separate from current settings', () => {
  const attention = 'This task wanted to change something and needed a yes, which nobody could give while it ran by itself: Write to report.md. Nothing was changed. Edit the task and let it make changes if you want it to.';
  const output = 'The summary is ready.\n\n---\n\n**What it did**\n\n- Could not do this by itself: Write to report.md. Nothing was changed.\n\n> ' + attention;
  const task = { ...base, id: 'my-task', mode: 'plan', status: 'done', lastMode: 'manual', modelLabel: 'Model A', lastRunAt: start, output, attention, files: [file] };
  assert.equal(taskOutcome(task), 'blocked');
  const html = render(task);
  for (const text of [html, taskHandoverMessage(task)]) {
    assert.match(text, /Change blocked/);
    assert.match(text, /Partial result/);
    assert.match(text, /The summary is ready/);
    assert.match(text, /Write to report\.md/);
    assert.match(text, /\/work\/notes\.md/);
    assert.doesNotMatch(text, /Nothing was changed|let it make changes|Completed|, finished\)/);
    assert.ok(text.includes('America/New_York'));
  }
  assert.match(html, /Stop before changes/);
  assert.match(html, /Read only/);
  assert.match(html, /Model A/);
  assert.match(html, /my-task/);
  assert.equal(splitTaskOutput('Summary\n\n> Ordinary quote').found, 'Summary\n\n> Ordinary quote');
});

test('a paused rerun clears the previous result before executing, even on failure or a late answer after Stop', async () => {
  let settle;
  const svc = scheduler(() => new Promise((resolve, reject) => { settle = { resolve, reject }; }));
  const task = svc.put(base);
  const first = svc.execute(task.id);
  settle.resolve({ text: 'first', demo: true, modelLabel: 'Model A', attention: 'denied', files: [file] });
  await first;
  assert.equal(taskOutcome(task), 'blocked');
  const retry = svc.execute(task.id);
  assert.equal(taskOutcome(task), 'running');
  assert.equal(task.output, '');
  assert.equal(task.demo, false);
  assert.equal(task.modelLabel, null);
  assert.equal(task.attention, null);
  assert.equal(task.finishedAt, null);
  assert.deepEqual(task.files, []);
  settle.reject(new Error('No model.'));
  await retry;
  assert.equal(taskOutcome(task), 'error');
  assert.match(render(task), /Original error/);
  assert.doesNotMatch(taskHandoverMessage(task), /first|notes\.md/);
  const third = svc.execute(task.id);
  svc.stop(task.id);
  settle.resolve({ text: 'late answer' });
  await third;
  assert.equal(taskOutcome(task), 'stopped');
  assert.equal(task.output, '');
  assert.equal(task.enabled, false);
  assert.equal(task.nextRunAt, null);
});

test('an interrupted host does not invent an end time or emit an older answer on restart', () => {
  const svc = scheduler(null, [{ ...base, status: 'running', lastRunAt: start, output: 'stale', demo: true, files: [file] }]);
  const [task] = svc.list();
  assert.equal(taskOutcome(task), 'interrupted');
  assert.equal(task.finishedAt, null);
  assert.equal(task.lastRunAt, start);
  assert.equal(task.output, '');
  assert.doesNotMatch(render(task), /stale|notes\.md|Example/);
});

test('timeouts and shutdowns are distinct from a deliberate stop and preserve the schedule', async t => {
  t.mock.timers.enable({ apis: ['setInterval'] });   // awakeTimeout counts in steps
  const svc = scheduler((_task, signal) => new Promise((_resolve, reject) => {
    signal.addEventListener('abort', () => reject(signal.reason), { once: true });
  }));
  const task = svc.put({ ...base, enabled: true });
  const timeout = svc.execute(task.id);
  t.mock.timers.tick(15 * 60_000 - 1); assert.equal(task.status, 'running');
  t.mock.timers.tick(1);
  await timeout;
  assert.equal(taskOutcome(task), 'error');
  assert.match(task.error, /time limit/);
  const closing = svc.execute(task.id);
  svc.close();
  await closing;
  assert.equal(taskOutcome(task), 'interrupted');
  assert.match(task.error, /closed/);
  assert.ok(task.enabled && task.nextRunAt);
});

test('the agent records observed metadata and confirmed files, even when generation later fails', async () => {
  const frames = [
    { type: 'start', model: 'Model A', mode: 'plan' },
    { type: 'deliverable', abs: file.path, name: file.name },
    { type: 'deliverable', abs: '/work/old.md', name: 'old.md', status: 'deleted' },   // no result to open
    { type: 'delta', text: 'Partial.' },
    { type: 'error', code: 'BLOCKED', message: 'Unavailable in this mode.' },
  ];
  const agent = { runTurn: async ({ onFrame }) => frames.forEach(onFrame), forget() {} };
  const svc = scheduler(createAgentTaskRunner({ agent, choice: () => ({ instanceId: 'local' }), workspace: '/work' }));
  const task = svc.put({ ...base, mode: 'manual' });
  await svc.execute(task.id);
  assert.equal(taskOutcome(task), 'blocked');
  assert.equal(task.modelLabel, 'Model A');
  assert.equal(task.lastMode, 'plan');
  assert.match(taskHandoverMessage(task), /Partial\./);
  frames[0].model = 'C:\\Users\\me\\private.gguf';
  frames[frames.length - 1] = { type: 'error', message: 'Connection lost' };
  await svc.execute(task.id);
  assert.equal(taskOutcome(task), 'error');
  assert.equal(task.modelLabel, null);
  assert.equal(task.resultRunAt, task.lastRunAt);
  assert.deepEqual(task.files, [file]);
  assert.match(taskHandoverMessage(task), /\/work\/notes\.md/);
  assert.doesNotMatch(taskHandoverMessage(task), /Partial\.|private\.gguf/);
});

test('hourly labels, displayed dates, weekly spring gaps and half-hour transitions use the task zone', () => {
  assert.equal(scheduleText({ ...base, frequency: 'hourly' }), 'On the hour');
  assert.equal(when(start, base.timeZone), new Date(start).toLocaleString('en', { timeZone: base.timeZone, dateStyle: 'medium', timeStyle: 'short' }));
  assert.notEqual(when(start, base.timeZone), when(start, 'UTC'));
  assert.equal(when(start, 'unknown/zone'), '');
  assert.equal(when('invalid', 'UTC'), '');
  const sunday = { ...base, frequency: 'weekly', weekday: 0, at: '02:30', timeZone: 'Europe/Zagreb' };
  assert.equal(nextRun(sunday, Date.parse('2026-03-22T01:30:00Z')), '2026-04-05T00:30:00.000Z');
  const repeatedHour = { ...base, at: '01:30', lastRunAt: '2026-11-01T05:30:12Z' };
  assert.equal(nextRun(repeatedHour, Date.parse('2026-11-01T06:10:00Z')), '2026-11-02T06:30:00.000Z');
  const halfHour = { ...base, at: '02:45', timeZone: 'Australia/Lord_Howe' };
  assert.equal(nextRun(halfHour, Date.parse('2026-10-03T15:00:00Z')), '2026-10-03T15:45:00.000Z');
});

test('a command that was stopped with the run is named in the task and in the handoff, and a new run clears it', async () => {
  let commands = ['npm run build'], hold = null;
  const service = scheduler(async () => { await hold; return { text: 'The build runs.', stoppedCommands: commands }; });
  const { id } = service.put(base); await service.execute(id);
  const said = /Still running at the end of the task, so it was stopped: npm run build/, task = service.list()[0];
  assert.equal(taskOutcome(task), 'done'); assert.match(render(task), said); assert.match(taskHandoverMessage(task), said);
  let go; const held = new Promise(r => { go = r; }); commands = undefined; hold = held; const running = service.execute(id);
  assert.deepEqual([service.list()[0].status, service.list()[0].stoppedCommands], ['running', []]); go(); await running;
  assert.doesNotMatch(render(service.list()[0]), /so it was stopped/);
});
