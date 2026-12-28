import test from 'node:test';
import assert from 'node:assert/strict';
import { build } from 'esbuild';
import { setImmediate } from 'node:timers/promises';

const built = await build({
  stdin: { contents: "export * from './src/lib/board-source'; export * from './src/lib/board';", resolveDir: process.cwd() },
  bundle: true, write: false, format: 'esm', platform: 'node',
});
const moduleUrl = 'data:text/javascript;base64,' + Buffer.from(built.outputFiles[0].text).toString('base64');

async function host(t) {
  const { boardSource, refreshBoard, boardNeedCount, boardCards } = await import(moduleUrl + '#' + encodeURIComponent(t.name));
  t.mock.timers.enable({ apis: ['setTimeout'] });
  const calls = [];
  globalThis.window = new EventTarget();
  globalThis.document = Object.assign(new EventTarget(), { visibilityState: 'visible' });
  t.mock.method(globalThis, 'fetch', url => new Promise(resolve => {
    calls.push({ url, answer: (data, status) => resolve(Response.json(data, { status })) });
  }));
  function respond(tasks = [], chats = []) {
    const [list, approvals] = calls.slice(-2);
    assert.equal(list.url, '/api/tasks');
    assert.equal(approvals.url, '/api/agent/pending');
    if (tasks === null) list.answer({ error: 'Could not load tasks' }, 503);
    else list.answer({ tasks });
    if (chats === null) approvals.answer({ error: 'Could not check approvals' }, 503);
    else approvals.answer({ chats });
    return setImmediate();
  }
  t.after(() => { delete globalThis.window; delete globalThis.document; });
  return { ...boardSource, refreshBoard, boardNeedCount, boardCards, calls, respond };
}

test('sidebar, board and schedule share a single visible poll and stop after the last unsubscribe', async t => {
  const { subscribe, calls, respond, getSnapshot } = await host(t);
  const off = [subscribe(() => {}), subscribe(() => {}), subscribe(() => {})];
  assert.equal(getSnapshot().ready, false);
  assert.equal(calls.length, 2);
  await respond();
  const idle = getSnapshot();
  assert.ok(idle.ready);
  for (let i = 0; i < 5; i++) {
    t.mock.timers.tick(4000);
    await respond();
  }
  assert.equal(calls.length, 12, 'six task reads and six approvals reads before 24 seconds');
  assert.equal(getSnapshot(), idle, 'no notifications for repeated empty responses');
  off[0]();
  off[1]();
  document.visibilityState = 'hidden';
  document.dispatchEvent(new Event('visibilitychange'));
  window.dispatchEvent(new Event('strata:tasks'));
  t.mock.timers.tick(24000);
  assert.equal(calls.length, 12);
  document.visibilityState = 'visible';
  document.dispatchEvent(new Event('visibilitychange'));
  assert.equal(calls.length, 14);
  await respond();
  off[2]();
  window.dispatchEvent(new Event('strata:tasks'));
  t.mock.timers.tick(24000);
  assert.equal(calls.length, 14);
});

test('mutations during a slow poll queue one follow-up and do not publish stale data', async t => {
  const { subscribe, calls, respond, getSnapshot, refreshBoard } = await host(t);
  const snapshots = [];
  const off = subscribe(() => snapshots.push(getSnapshot()));
  t.mock.timers.tick(8000);
  window.dispatchEvent(new Event('strata:tasks'));
  const settled = refreshBoard();
  assert.equal(calls.length, 2);
  await respond([{ id: 'old' }]);
  assert.equal(calls.length, 4);
  assert.equal(snapshots.length, 0);
  await respond([{ id: 'saved' }]);
  await settled;
  assert.deepEqual(snapshots.map(s => s.tasks[0].id), ['saved', 'saved'], 'both independent updates retain the refreshed record');
  assert.equal(snapshots[0].pending, null);
  assert.deepEqual(snapshots[1].pending, []);
  assert.equal(calls.length, 4);
  off();
});

test('task and approval failures recover independently, preserving local questions and badge counts', async t => {
  const { subscribe, respond, getSnapshot, refreshBoard, boardCards, boardNeedCount } = await host(t);
  const off = subscribe(() => {});
  const sessions = [{ id: 'chat', messages: [{ role: 'assistant', tools: [{ id: 'call', live: true, state: 'proposed' }] }] }];
  const input = () => ({ ...getSnapshot(), now: Date.now(), sessions, activeSession: null, liveChats: [], loopChats: [] });
  await respond([{ id: 'task', status: 'error' }], null);
  assert.match(getSnapshot().approvalError, /approvals/);
  assert.equal(boardCards(input()).columns.waiting.length, 1);
  assert.equal(boardCards(input()).columns.waiting[0].approve, undefined);
  assert.equal(boardNeedCount(input()), 2);
  refreshBoard();
  await respond(null, []);
  assert.match(getSnapshot().error, /tasks/);
  assert.equal(getSnapshot().approvalError, '');
  assert.equal(boardCards(input()).columns.waiting.length, 0);
  assert.equal(boardNeedCount(input()), 1, 'last known task is retained');
  refreshBoard();
  await respond([], [{ chatId: 'chat', pending: [{ callId: 'call', at: 123 }] }]);
  assert.equal(getSnapshot().error, '');
  assert.equal(boardCards(input()).columns.waiting[0].at, 123);
  assert.equal(boardNeedCount(input()), 1);
  off();
});

test('a slow approval feed does not delay a task mutation or later task reads', async t => {
  const { subscribe, calls, getSnapshot, refreshBoard } = await host(t);
  const off = subscribe(() => {});
  const tasks = [{ id: 'running', status: 'running' }];
  calls[0].answer({ tasks });
  await setImmediate();
  assert.ok(getSnapshot().ready);
  assert.deepEqual(getSnapshot().tasks, tasks);
  assert.equal(getSnapshot().pending, null);
  t.mock.timers.tick(4000);
  assert.deepEqual(calls.map(c => c.url), ['/api/tasks', '/api/agent/pending', '/api/tasks']);
  calls[2].answer({ tasks });
  await setImmediate();
  const after = refreshBoard();
  calls[3].answer({ tasks: [{ id: 'running', status: 'cancelled' }] });
  await after;
  assert.equal(getSnapshot().tasks[0].status, 'cancelled');
  assert.equal(getSnapshot().pending, null);
  calls[1].answer({ chats: [] });
  await setImmediate();
  calls[4].answer({ chats: [] });
  await setImmediate();
  assert.deepEqual(getSnapshot().pending, []);
  off();
});

test('unchanged tasks and approvals do not repaint, stale approvals are discarded on hide', async t => {
  const { subscribe, respond, getSnapshot, refreshBoard } = await host(t);
  const off = subscribe(() => {});
  const tasks = [{ id: 'saved', status: 'idle' }];
  const chats = [{ chatId: 'c', folder: '/project', pending: [{ callId: 'a', tool: 'read', at: 123 }] }];
  await respond(tasks, chats);
  const before = getSnapshot();
  refreshBoard();
  await respond(tasks, chats);
  assert.equal(before, getSnapshot());
  document.visibilityState = 'hidden';
  document.dispatchEvent(new Event('visibilitychange'));
  assert.equal(getSnapshot().pending, null);
  document.visibilityState = 'visible';
  document.dispatchEvent(new Event('visibilitychange'));
  await respond(tasks, [chats[0], chats[0]]);
  assert.equal(getSnapshot().pending, null);
  assert.match(getSnapshot().approvalError, /verify/);
  off();
});

test('the goals that ask for the person come with the approvals', async t => {
  const { subscribe, calls, getSnapshot } = await host(t), off = subscribe(() => {}); assert.equal(getSnapshot().goals, null, 'not known yet'); const goals = [{ chatId: 'c', at: 5, said: [] }];
  calls[0].answer({ tasks: [] }); calls[1].answer({ chats: [], goals }); await setImmediate(); await setImmediate(); assert.deepEqual([getSnapshot().goals, getSnapshot().pending], [goals, []]);
  window.dispatchEvent(new Event('strata:goals')); assert.deepEqual(calls.slice(2).map(c => c.url), ['/api/agent/pending'], 'a goal changed: asked at once, only for this'); calls[2].answer({ chats: [], goals: [] }); await setImmediate(); await setImmediate(); assert.deepEqual(getSnapshot().goals, [], 'news of the goals alone');
  off(); window.dispatchEvent(new Event('strata:goals')); assert.equal(calls.length, 3);
});
