/**
 * QAGUI 0213 #1: one start-up GET that never answers must not leave the app on "Connecting to the local engine" for good.
 * Optional reads (hardware, monitor, skills, ...) fill in later; a hung essential read ends in the offline path within a bounded time.
 */
import test from 'node:test';
import assert from 'node:assert/strict';
import { build } from 'esbuild';
import { fileURLToPath } from 'node:url';
import { mkdtempSync, rmSync } from 'node:fs';
import { join } from 'node:path';
import { tmpdir } from 'node:os';
import { createChatStore } from '../server/chat-store.mjs';
import { openChatStore } from '../server/chat-library.mjs';
import { installFakeHostFetch } from './helpers/fake-host-chats.mjs';

const here = (p) => fileURLToPath(new URL(p, import.meta.url));

globalThis.window ??= globalThis;
globalThis.document ??= { addEventListener() {}, querySelector: () => null, hasFocus: () => true, visibilityState: 'visible', documentElement: { dataset: {}, style: { setProperty() {}, removeProperty() {} }, classList: { toggle() {}, add() {}, remove() {} } } };
const memory = new Map();
globalThis.localStorage = {
  get length() { return memory.size; }, key: (i) => [...memory.keys()][i] ?? null,
  getItem: (k) => memory.get(k) ?? null, setItem: (k, v) => { memory.set(k, v); }, removeItem: (k) => memory.delete(k),
};
globalThis.navigator ??= { language: 'en' };
globalThis.matchMedia ??= () => ({ matches: false, addEventListener() {}, removeEventListener() {}, addListener() {}, removeListener() {} });
globalThis.fetch = async () => { throw new Error('offline'); };   // the chat read falls to the browser copy

const answers = {
  '/api/setup': { complete: true, dismissed: false },
  '/api/models': { mode: 'real', variants: [] },
  '/api/engine': { beginner: { contextLength: 8192 }, expert: [] },
  '/api/serving': { running: true, stats: {}, requests: [], revision: 1 },
  '/api/workspaces': { workspaces: [] },
  '/api/hardware': { gpus: [] },
  '/api/monitor': { cpu: 1 },
  '/api/skills': [],
  '/api/model-providers': { providers: [] },
  '/api/image-models': { models: [] },
  '/api/runtime': { models: [] },
};
globalThis.__hang = new Set();
globalThis.__calls = {};
globalThis.__flaky = {};
const mockClient = {
  name: 'mock-client',
  setup(b) {
    b.onResolve({ filter: /\/client$/ }, () => ({ path: 'mock-client', namespace: 'mock' }));
    b.onLoad({ filter: /.*/, namespace: 'mock' }, () => ({
      loader: 'js',
      contents: `
        export class ApiError extends Error { constructor(m, status) { super(m); this.status = status; } }
        const none = async () => ({});
        export const api = {
          get: (path) => {
            globalThis.__calls[path] = (globalThis.__calls[path] ?? 0) + 1;
            if (globalThis.__hang.has(path)) return new Promise(() => {});
            if ((globalThis.__flaky[path] ?? 0) > 0) { globalThis.__flaky[path]--; return Promise.reject(new Error('socket hang up')); }
            return Promise.resolve(structuredClone(globalThis.__answers[path]));
          },
          post: none, put: none, patch: none, del: none, delete: none,
        };
        export function onEvent(handle) { globalThis.__emit = handle; return () => {}; }
        export async function streamPost(path, body, onFrame) { await globalThis.__reply?.(onFrame, body, path); }`,
    }));
  },
};
globalThis.__answers = answers;
const result = await build({
  entryPoints: [here('../src/lib/store.ts')], bundle: true, format: 'esm', platform: 'node', write: false, logLevel: 'silent',
  alias: { react: here('./helpers/react-stub.mjs') }, loader: { '.json': 'json' }, plugins: [mockClient],
});
const bundle = `data:text/javascript;base64,${Buffer.from(result.outputFiles[0].text).toString('base64')}`;
const store = await import(bundle);
Object.assign(store.bootstrapTiming, { timeoutMs: 150, tries: 2, backoffMs: 20 });

const reset = () => { globalThis.__hang.clear(); globalThis.__calls = {}; globalThis.__flaky = {}; };
const snapshot = () => store.getState();

test('Monitor retry replaces a frozen reading but cannot overwrite a newer stream event', async () => {
  reset();
  await store.bootstrap();
  const read = async () => ({ history: [], sampledAt: 200 });
  await store.refreshMonitor(read);
  assert.equal(snapshot().monitor.sampledAt, 200);
  const retry = store.refreshMonitor(read);
  globalThis.__emit({ event: 'monitor', data: { history: [], sampledAt: 300 } });
  await retry;
  assert.equal(snapshot().monitor.sampledAt, 300);
});

test('Serving failure is local to the page and a retry cannot roll back a newer event', async () => {
  reset();
  await store.bootstrap();
  const last = snapshot().serving;
  assert.equal(last.running, true);
  assert.ok(snapshot().servingAt > 0);
  globalThis.__flaky['/api/serving'] = 2;
  await assert.rejects(store.refreshServing(), /socket hang up/);
  assert.equal(snapshot().servingStale, true);
  assert.equal(snapshot().connection, 'live');
  assert.equal(snapshot().serving, last);
  await store.refreshServing();
  assert.equal(snapshot().servingStale, false);
  const retry = store.refreshServing();
  globalThis.__emit({ event: 'serving', data: { ...last, revision: 2, pauseServing: true } });
  await retry;
  assert.equal(snapshot().serving.pauseServing, true);
  assert.equal(snapshot().servingStale, false);
});

test('an optional GET that never answers does not hold back live; the others still fill in', async () => {
  reset();
  globalThis.__hang.add('/api/skills');
  globalThis.__hang.add('/api/serving');
  const t0 = Date.now();
  await store.bootstrap();
  assert.ok(Date.now() - t0 < 140, 'live before the time limit of the hung read');
  assert.equal(snapshot().connection, 'live');
  await new Promise(r => setTimeout(r, 50));
  assert.deepEqual(snapshot().hardware, answers['/api/hardware']);
  assert.equal(globalThis.__calls['/api/skills'], 1, 'the hung read is still waiting for its first answer');
  await new Promise(r => setTimeout(r, 400));
  assert.equal(snapshot().servingStale, true);
  assert.equal(globalThis.__calls['/api/skills'], 2, 'and is tried again, then given up');
});

test('an essential GET that never answers ends offline within a bounded time', async () => {
  reset();
  globalThis.__hang.add('/api/engine');
  const t0 = Date.now();
  await store.bootstrap();
  const took = Date.now() - t0;
  assert.equal(snapshot().connection, 'offline');
  assert.equal(snapshot().ready, true);
  assert.ok(took < 1500, `bounded (took ${took} ms)`);
  assert.equal(globalThis.__calls['/api/engine'], 2, 'tried the bounded number of times');
});

test('a read that fails once is tried again and the app still goes live', async () => {
  reset();
  globalThis.__flaky['/api/setup'] = 1;
  await store.bootstrap();
  assert.equal(snapshot().connection, 'live');
  assert.equal(globalThis.__calls['/api/setup'], 2);
});

// Hold the actual response so it cannot see any writes made after the GET.
function pauseGet(path) {
  const fetch = globalThis.fetch;
  const started = Promise.withResolvers(), resume = Promise.withResolvers();
  globalThis.fetch = async (url, init) => {
    const response = await fetch(url, init);
    if (url === path && init.method === 'GET') {
      globalThis.fetch = fetch;
      started.resolve();
      await resume.promise;
    }
    return response;
  };
  return { started: started.promise, release: resume.resolve };
}

const sample = (id, title = id) => ({
  id, title, createdAt: '2026-01-01', updatedAt: '2026-01-02', workspace: '', messages: [], tokensIn: 0, tokensOut: 0,
});
let windowNumber = 0;
const openWindow = () => import(`${bundle}#window-${++windowNumber}`);
function profile(t) {
  reset();
  memory.clear();
  globalThis.location = { hash: '#/chat' };
  const dir = mkdtempSync(join(tmpdir(), 'strata-bootstrap-'));
  const disk = createChatStore({ dir });
  const host = installFakeHostFetch(disk);
  t.after(() => {
    delete globalThis.__reply;
    host.restore();
    rmSync(dir, { recursive: true, force: true });
  });
  return { disk, calls: host.calls, reopen: () => createChatStore({ dir }) };
}

test('overlapping starts run setup beside history, and a new streaming chat survives a late GET and a restart', async t => {
  const { disk, calls, reopen } = profile(t);
  await disk.save('s_old', JSON.stringify(sample('s_old')));
  const held = pauseGet('/api/chats/s_old');
  const app = await openWindow();
  Object.assign(app.bootstrapTiming, { timeoutMs: 40 });
  globalThis.__answers['/api/models'].loaded = true;
  const boot = Promise.all([app.bootstrap(), app.bootstrap()]);
  await held.started;
  assert.equal(globalThis.__calls['/api/setup'], 1);
  assert.equal(globalThis.__calls['/api/hardware'], 1);
  await boot;
  assert.equal(app.getState().connection, 'live');
  const finish = Promise.withResolvers();
  globalThis.__reply = async frame => {
    frame({ type: 'start', model: 'test', contextMax: 8192, requestId: 'r' });
    frame({ type: 'delta', text: 'still here' });
    await finish.promise;
    frame({ type: 'done', tokensIn: 2, tokensOut: 2, durationMs: 100, usageSource: 'reported' });
  };
  const turn = app.sendMessage('after timeout');
  await t.waitFor(() => app.getState().streaming);
  const id = app.getState().activeSession;
  await app.flushSessions();
  assert.equal(JSON.parse(await disk.read(id)).session.messages[0].content, 'after timeout');
  held.release();
  await t.waitFor(() => app.getState().sessions.some(s => s.id === 's_old'));
  assert.equal(app.getState().activeSession, id);
  assert.equal(app.getState().sessions[0].id, id);
  assert.equal(app.getState().sessions[0].messages.at(-1).streaming, true);
  finish.resolve();
  await turn;
  app.selectSession(id);
  await app.flushSessions();
  assert.equal(calls.filter(c => c.method === 'DELETE').length, 0);
  assert.equal(calls.filter(c => c.path === '/api/chats/s_old').length, 1);
  const restartedHost = installFakeHostFetch(reopen());
  try {
    const reopened = await openWindow();
    await reopened.loadChatsFromHost();
    assert.equal(reopened.getState().activeSession, id);
    assert.deepEqual(reopened.getState().sessions.map(s => s.id), [id, 's_old']);
    assert.equal(reopened.getState().sessions[0].messages.at(-1).content, 'still here');
  } finally { restartedHost.restore(); }
});

test('edits and explicit deletes during a delayed legacy import win over the old host copy', async t => {
  const { calls, reopen } = profile(t);
  memory.set('strata.sessions.v1', JSON.stringify([sample('s_edit'), sample('s_delete')]));
  const app = await openWindow();
  const held = pauseGet('/api/chats/s_delete');
  const read = app.loadChatsFromHost();
  await held.started;
  app.renameSession('s_edit', 'While waiting');
  app.deleteSession('s_delete');
  held.release();
  await read;
  await app.flushSessions();
  assert.deepEqual(app.getState().sessions.map(s => s.title), ['While waiting']);
  assert.deepEqual(calls.filter(c => c.method === 'DELETE').map(c => c.path), ['/api/chats/s_delete']);
  assert.equal(memory.has('strata.sessions.v1'), false);
  assert.equal(JSON.parse(await reopen().read('s_edit')).session.title, 'While waiting');
  assert.equal(await reopen().read('s_delete'), null);
});

test('offline changes survive a failed start and a recovery copy is retained until its retry succeeds', async t => {
  const { disk, reopen } = profile(t);
  const pending = 'strata.chats.pending.v1';
  const recovery = { ...sample('s_pending', 'unsaved reply'), updatedAt: '2026-01-03' };
  memory.set(pending, JSON.stringify([{ ...recovery, __strataBaseRev: 1 }]));
  await disk.save('s_pending', JSON.stringify(sample('s_pending')));
  const fetch = globalThis.fetch;
  globalThis.fetch = async () => { throw new Error('offline'); };
  const app = await openWindow();
  await app.loadChatsFromHost();
  const id = app.newSession().id;
  app.renameSession(id, 'While offline');
  await app.flushSessions();
  await app.loadChatsFromHost();
  assert.equal(memory.has(pending), true);
  globalThis.fetch = async (url, init) => {
    if (init.method === 'PUT' && url.endsWith('/s_pending')) throw new Error('offline');
    return fetch(url, init);
  };
  await app.loadChatsFromHost();
  await app.flushSessions();
  assert.equal(memory.has(pending), true);
  assert.equal(app.getState().sessions.find(s => s.id === 's_pending').title, 'unsaved reply');
  globalThis.fetch = fetch;
  await app.flushSessions();
  assert.equal(memory.has(pending), false);
  assert.equal(JSON.parse(await reopen().read(id)).session.title, 'While offline');
  assert.equal(JSON.parse(await reopen().read('s_pending')).session.title, 'unsaved reply');
});

test('a late reconnect list and stale cross-window reads cannot erase new work, rewind a revision or revive a deleted chat', async t => {
  const { disk, calls } = profile(t);
  const save = title => disk.save('s_a', JSON.stringify(sample('s_a', title)));
  await save('first');
  const app = await openWindow();
  await app.loadChatsFromHost();
  const list = pauseGet('/api/chats');
  const reconnect = app.loadChatsFromHost();
  await list.started;
  const id = app.newSession().id;
  await app.flushSessions();
  list.release();
  await reconnect;
  assert.equal(app.getState().activeSession, id);
  assert.ok(app.getState().sessions.some(s => s.id === id));
  await save('second');
  const older = pauseGet('/api/chats/s_a');
  const late = app.applyChatChange('s_a', 2, false);
  await older.started;
  await save('third');
  await app.applyChatChange('s_a', 3, false);
  older.release();
  await late;
  assert.equal(app.getState().sessions.find(s => s.id === 's_a').title, 'third');
  await save('fourth');
  const stale = pauseGet('/api/chats/s_a');
  const reading = app.applyChatChange('s_a', 4, false);
  await stale.started;
  app.deleteSession('s_a');
  await app.flushSessions();
  assert.equal(JSON.parse(await disk.read('s_a')).session.title, 'fourth', 'a stale delete is refused');
  await app.applyChatChange('s_a', 4, false);
  assert.equal(app.getState().sessions.find(s => s.id === 's_a').title, 'fourth');
  app.deleteSession('s_a');
  await app.flushSessions();
  await assert.rejects(save('recreated'), { code: 'chat-deleted' });
  stale.release();
  await reading;
  assert.deepEqual(app.getState().sessions.map(s => s.id), [id]);
  assert.deepEqual(calls.filter(c => c.method === 'DELETE').map(c => c.headers['x-strata-base-rev']), ['3', '4']);
});

test('opening a chat during a newer read leaves both the stored and visible transcript intact', async t => {
  const { disk, calls } = profile(t);
  const first = { ...sample('s_read'), messages: [{ id: 'm1', role: 'user', content: 'Q1' }, { id: 'm2', role: 'assistant', content: 'A1' }] };
  await disk.save(first.id, JSON.stringify(first));
  const app = await openWindow();
  await app.loadChatsFromHost();
  const latest = { ...first, updatedAt: '2026-01-03', messages: [...first.messages, { id: 'm3', role: 'user', content: 'Q2' }, { id: 'm4', role: 'assistant', content: 'A2' }] };
  await disk.save(first.id, JSON.stringify(latest), { baseRev: 1 });
  const held = pauseGet('/api/chats/s_read');
  const change = app.applyChatChange(first.id, 2, false);
  await held.started;
  app.selectSession(first.id);
  await app.flushSessions();
  held.release();
  await change;
  assert.equal(app.getState().sessions[0].messages.length, 4);
  assert.equal(JSON.parse(await disk.read(first.id)).session.messages.length, 4);
  assert.equal(disk.rev(first.id), 2);
  assert.deepEqual(calls.filter(c => c.method === 'PUT'), []);
});

test('an unsaved legacy copy without a revision can be recovered separately and cannot replace a newer transcript', async t => {
  const { disk, reopen } = profile(t);
  const pending = 'strata.chats.pending.v1';
  const original = { ...sample('s_conflict', 'Other window'), messages: [{ id: 'new', role: 'user', content: 'Only on the host' }] };
  const local = { ...sample('s_conflict', 'Local copy'), updatedAt: '2026-01-04', messages: [{ id: 'old', role: 'assistant', requestId: 'original', content: 'Only in this window' }] };
  await disk.save(original.id, JSON.stringify(original));
  memory.set(pending, JSON.stringify([local]));
  const app = await openWindow();
  await app.loadChatsFromHost();
  await app.flushSessions();
  assert.equal(app.getState().sessionSave?.reason, 'conflict');
  assert.equal(memory.has(pending), true);
  assert.deepEqual(JSON.parse(await disk.read(original.id)).session, original);
  await app.recoverChatCopy(app.getState().sessions[0], true);
  await app.flushSessions();
  await app.applyChatChange(original.id, 1, false);
  const host = reopen();
  assert.equal(host.list().chats.length, 2);
  assert.deepEqual(JSON.parse(await host.read(original.id)).session, original);
  const recoveredId = app.getState().activeSession;
  assert.notEqual(recoveredId, original.id);
  const recovered = JSON.parse(await host.read(recoveredId)).session;
  assert.equal(recovered.messages[0].content, local.messages[0].content);
  assert.equal(recovered.messages[0].requestId, undefined);
  assert.equal(app.getState().sessionSave, null);
  assert.equal(memory.has(pending), false);
});

test('pagehide after remote edits and deletes only keeps actual outstanding local changes', async t => {
  const { disk, calls } = profile(t);
  const oldListener = globalThis.addEventListener;
  let pagehide;
  globalThis.addEventListener = (name, fn) => { if (name === 'pagehide') pagehide = fn; };
  t.after(() => { globalThis.addEventListener = oldListener; });
  for (const id of ['s_deleted', 's_changed', 's_local']) await disk.save(id, JSON.stringify(sample(id)));
  const app = await openWindow();
  await app.loadChatsFromHost();
  await app.flushSessions();
  await disk.remove('s_deleted');
  await app.applyChatChange('s_deleted', null, true);
  await disk.save('s_changed', JSON.stringify(sample('s_changed', 'Another window')));
  await app.applyChatChange('s_changed', 2, false);
  pagehide();
  assert.equal(memory.has('strata.chats.pending.v1'), false);
  const fetch = globalThis.fetch;
  globalThis.fetch = async () => { throw new Error('offline'); };
  app.renameSession('s_local', 'New local title');
  await app.flushSessions();
  pagehide();
  await app.flushSessions();
  const copy = JSON.parse(memory.get('strata.chats.pending.v1'));
  assert.deepEqual(copy.map(s => s.id), ['s_local']);
  assert.equal(copy[0].title, 'New local title');
  globalThis.fetch = fetch;
  await app.flushSessions();
  const reopened = await openWindow();
  await reopened.loadChatsFromHost();
  await reopened.flushSessions();
  assert.equal(await disk.read('s_deleted'), null);
  assert.equal(JSON.parse(await disk.read('s_changed')).session.title, 'Another window');
  assert.equal(JSON.parse(await disk.read('s_local')).session.title, 'New local title');
  assert.deepEqual(calls.filter(c => c.method === 'PUT').map(c => c.path), ['/api/chats/s_local']);
});

test('opening a chat during recovery does not acknowledge the skipped newer copy', async t => {
  profile(t);
  const old = sample('s_old');
  const pending = 'strata.chats.pending.v1';
  const recovered = { ...old, title: 'newer reply', updatedAt: '2026-01-03', __strataBaseRev: 1 };
  memory.set('strata.sessions.v1', JSON.stringify([old]));
  memory.set(pending, JSON.stringify([recovered]));
  const app = await openWindow();
  const held = pauseGet('/api/chats/s_old');
  const read = app.loadChatsFromHost();
  await held.started;
  app.selectSession('s_old');
  held.release();
  await read;
  await app.flushSessions();
  assert.equal(memory.get(pending), JSON.stringify([recovered]));
  const restarted = await openWindow();
  await restarted.loadChatsFromHost();
  await restarted.flushSessions();
  assert.equal(restarted.getState().sessions[0].title, 'newer reply');
  assert.equal(memory.has(pending), false);
});

test('a late read ends only the previous window’s loops and leaves a new local loop running', async t => {
  const { disk } = profile(t);
  await disk.save('s_old', JSON.stringify({ ...sample('s_old'), loop: { state: 'running', prompt: 'old', everyMs: 60000 } }));
  const app = await openWindow();
  const held = pauseGet('/api/chats/s_old');
  const read = app.loadChatsFromHost();
  await held.started;
  globalThis.__reply = async frame => {
    frame({ type: 'start', model: 'test', contextMax: 8192, requestId: 'r' });
    frame({ type: 'delta', text: 'still here' });
    frame({ type: 'done', tokensIn: 2, tokensOut: 2, durationMs: 100, usageSource: 'reported' });
  };
  await app.sendMessage('/loop 10m check the build');
  const id = app.getState().activeSession;
  try {
    held.release();
    await read;
    assert.equal(app.getState().sessions.find(s => s.id === 's_old').loop.state, 'ended');
    assert.equal(app.getState().sessions.find(s => s.id === id).loop.state, 'running');
  } finally { app.stopLoop(id); await app.flushSessions(); }
});

test('an offline legacy archive cannot expire a host chat that was restored in another window', async t => {
  const { disk, calls } = profile(t);
  await disk.save('s_old', JSON.stringify(sample('s_old')));
  memory.set('strata.sessions.v1', JSON.stringify([{ ...sample('s_old'), archived: true, archivedAt: '2000-01-01' }]));
  const fetch = globalThis.fetch;
  globalThis.fetch = async () => { throw new Error('offline'); };
  const app = await openWindow();
  await app.loadChatsFromHost();
  globalThis.fetch = fetch;
  await app.loadChatsFromHost();
  await app.flushSessions();
  assert.equal(app.getState().sessions[0].id, 's_old');
  assert.ok(!app.getState().sessions[0].archived);
  assert.equal(calls.some(c => c.method === 'DELETE'), false);
});

test('a missed chat event read recovers without another notification and a deletion cancels delayed retries', async t => {
  const { disk } = profile(t);
  const app = await openWindow();
  await app.loadChatsFromHost();
  const fetch = globalThis.fetch;
  let reads = 0;
  globalThis.fetch = async (url, init) => {
    if (init?.method === 'GET' && url.endsWith('/s_other') && ++reads !== 2) throw new Error('brief outage');
    return fetch(url, init);
  };
  await disk.save('s_other', JSON.stringify(sample('s_other','remote chat')));
  await app.applyChatChange('s_other',1,false);
  assert.equal(reads,1);
  for (let i=0;i<30 && !app.getState().sessions.some(s=>s.id==='s_other');i++) await new Promise(r=>setTimeout(r,40));
  assert.equal(app.getState().sessions.find(s=>s.id==='s_other')?.title,'remote chat');
  assert.equal(app.getState().historyFailures.includes('s_other'),false);
  await app.applyChatChange('s_other',2,false);
  await app.applyChatChange('s_other',null,true);
  await new Promise(r=>setTimeout(r,420));
  assert.equal(reads,3);
  assert.equal(app.getState().sessions.some(s=>s.id==='s_other'),false);
});

test('a late reconnect cannot dismiss an exhausted revision or let Retry accept an older row', async t => {
  const { disk } = profile(t);
  const app = await openWindow();
  await app.loadChatsFromHost();
  const list = pauseGet('/api/chats');
  const reconnect = app.loadChatsFromHost();
  await list.started;
  const fetch = globalThis.fetch;
  const id = 's_late';
  await disk.save(id, JSON.stringify(sample(id, 'old')));
  await disk.save(id, JSON.stringify(sample(id, 'latest')));
  let reads = 0;
  globalThis.fetch = async (url, init) => {
    if (url.endsWith('/' + id)) { reads++; throw new Error('brief outage'); }
    return fetch(url, init);
  };
  t.mock.timers.enable({ apis: ['setTimeout'] });
  await app.applyChatChange(id, 2, false);
  for (const delay of [300, 900, 2200, 5000]) {
    t.mock.timers.tick(delay);
    await new Promise(resolve => setImmediate(resolve));
  }
  assert.equal(reads, 5);
  assert.deepEqual(app.getState().historyFailures, [id]);
  list.release();
  await reconnect;
  assert.deepEqual(app.getState().historyFailures, [id]);
  globalThis.fetch = async (url, init) => url === '/api/chats'
    ? Response.json({ chats: [{ id, rev: 1 }] })
    : url.endsWith('/' + id) ? Response.json({ session: sample(id, 'old'), rev: 1 }) : fetch(url, init);
  await app.retryChatHistory();
  assert.deepEqual(app.getState().sessions, []);
  assert.deepEqual(app.getState().historyFailures, [id]);
  globalThis.fetch = async (url, init) => url === '/api/chats' ? Response.json({ chats: [] }) : fetch(url, init);
  await app.retryChatHistory();
  assert.deepEqual(app.getState().historyFailures, []);
  assert.equal(app.getState().sessions[0].title, 'latest');
  assert.equal(app.getState().activeSession, null);
});

test('a wake waits for the local outgoing edit, including when the handshake assigns a follower', async t => {
  reset();
  memory.clear();
  globalThis.location = { hash:'#/chat' };
  const dir = mkdtempSync(join(tmpdir(), 'strata-wake-edit-'));
  const disk = await openChatStore({dir});
  const host = installFakeHostFetch(disk);
  const release = Promise.withResolvers(), sending = Promise.withResolvers();
  t.after(async () => {
    release.resolve();
    delete globalThis.__reply;
    delete answers['/api/chat/active'];
    host.restore();
    await disk.close();
    rmSync(dir, {recursive:true,force:true});
  });
  const id = 's_editing';
  await disk.save(id, JSON.stringify(sample(id)), { baseRev:0 });
  answers['/api/chat/active'] = { turns:[], woken:[] };
  const app = await openWindow();
  await app.bootstrap();
  await app.ensureFullChat(id);
  const fetch = globalThis.fetch;
  let offline = false;
  globalThis.fetch = async (url, init) => {
    if (url === '/api/chats/' + id && init.method === 'PUT') {
      sending.resolve();
      await release.promise;
      if (offline) throw new Error('offline');
    }
    return fetch(url, init);
  };
  const subscriptions = [];
  globalThis.__reply = (frame, body, path) => {
    subscriptions.push({path, ...body, rev:disk.rev(id)});
    frame({type:'start', resumed:true, requestId:body.requestId, follower:true});
    frame({type:'delta',text:'From another window'});
    frame({type:'done',finishReason:'stop'});
  };
  app.renameSession(id, 'In-flight rename');
  await sending.promise;
  globalThis.__emit({event:'chat-wake', data:{chatId:id,requestId:'wake-1'}});
  await new Promise(resolve => setImmediate(resolve));
  assert.deepEqual(subscriptions, []);
  assert.equal(app.getState().liveChats, 0);
  release.resolve();
  await t.waitFor(() => assert.ok(subscriptions.length && !app.getState().liveChats));
  assert.deepEqual(subscriptions, [{path:'/api/chat/attach',sessionId:id,requestId:'wake-1',rev:2}]);
  assert.equal(JSON.parse(await disk.read(id)).session.title, 'In-flight rename');
  assert.equal(disk.rev(id), 2, 'the follower never writes its own transcript');

  offline = true;
  app.renameSession(id, 'Keep this second edit');
  await app.sendMessage('', {reattach:id,requestId:'wake-2',wake:true,liveRequest:true,follower:true});
  assert.equal(subscriptions.length, 1, 'a failed save prevents takeover');
  assert.equal(app.getState().sessions.find(s => s.id === id).title, 'Keep this second edit');
  assert.equal(disk.rev(id), 2);
  offline = false;
  assert.ok((await app.flushSessions()).ok);
  assert.equal(JSON.parse(await disk.read(id)).session.title, 'Keep this second edit');
});

test('completed background turns load only their summary owners on boot and on wake, with bounded reads and no resurrection', async t => {
  reset();
  memory.clear();
  globalThis.location = { hash: '#/chat' };
  const dir = mkdtempSync(join(tmpdir(), 'strata-summary-wake-'));
  const disk = await openChatStore({ dir });
  const host = installFakeHostFetch(disk);
  t.after(async () => {
    delete answers['/api/chat/active'];
    delete globalThis.__reply;
    host.restore();
    await disk.close();
    rmSync(dir, { recursive: true, force: true });
  });
  const ids = Array.from({ length: 19 }, (_, i) => 's_wake_' + i);
  for (const id of ids) {
    await disk.save(id, JSON.stringify({ ...sample(id), messages: [
      { id:'question', role:'user', content:'Question ' + id, at:'2026-01-02' },
      { id:'original', role:'assistant', content:'First answer', requestId:'first', completedAt:10, at:'2026-01-02' },
    ] }), { baseRev: 0 });
  }
  const initial = ids.slice(0, 7);
  const wake = id => ({ chatId:id, requestId:'wake-' + id });
  answers['/api/chat/active'] = { turns: [], woken: initial.map(wake) };
  const attached = [];
  globalThis.__reply = (frame, body, path) => {
    attached.push({ ...body, path });
    frame({ type:'start', resumed:true, requestId:body.requestId });
    frame({ type:'resync', content:'Follow-up ' + body.sessionId });
    frame({ type:'done', finishReason:'stop' });
  };
  let reading = 0, peak = 0;
  const fetch = globalThis.fetch;
  globalThis.fetch = async (url, init) => {
    if (init?.method !== 'GET' || !url.startsWith('/api/chats/s_wake_')) return fetch(url, init);
    peak = Math.max(peak, ++reading);
    try { return await fetch(url, init); } finally { reading--; }
  };
  const app = await openWindow();
  await app.bootstrap();
  await t.waitFor(() => assert.ok(attached.length >= initial.length && !app.getState().liveChats));
  await app.flushSessions();
  const reads = () => host.calls.filter(c => c.method === 'GET' && c.path.startsWith('/api/chats/')).map(c => c.path.split('/').pop());
  assert.deepEqual(reads().sort(), [...initial].sort());
  assert.ok(peak <= 4);
  const emit = id => globalThis.__emit({ event:'chat-wake', data:wake(id) });
  const next = ids.slice(7, 14);
  next.forEach(emit);
  emit(next[0]); // duplicate while its detail is still loading
  await t.waitFor(() => assert.ok(attached.length >= 14 && !app.getState().liveChats));
  await app.flushSessions();
  assert.ok(peak <= 4);
  assert.deepEqual(reads().sort(), [...initial, ...next].sort());
  assert.equal(attached.length, 14);
  for (const { sessionId, requestId, path } of attached) {
    assert.equal(path, '/api/chat/attach');
    assert.equal(requestId, wake(sessionId).requestId);
    const { session } = JSON.parse(await disk.read(sessionId));
    assert.deepEqual(session.messages.map(m => m.content), ['Question ' + sessionId, 'First answer', 'Follow-up ' + sessionId]);
  }
  const gone = ids[14];
  const held = pauseGet('/api/chats/' + gone);
  emit(gone);
  await held.started;
  await disk.remove(gone, { baseRev:1 });
  await app.applyChatChange(gone, null, true);
  held.release();
  await new Promise(resolve => setImmediate(resolve));
  assert.equal(attached.length, 14);
  assert.equal(app.getState().activeSession, null);
  assert.ok(!app.getState().sessions.some(s => s.id === gone));
  assert.equal(app.getState().sessions.filter(s => s.summary).length, 4);

  // A different request can be adopted while the initial detail is in flight.
  const busy = ids[15], delayed = pauseGet('/api/chats/' + busy);
  emit(busy);
  await delayed.started;
  const current = JSON.parse(await disk.read(busy)).session;
  await disk.save(busy, JSON.stringify({ ...current, title:'Updated' }), { baseRev:1 });
  await app.applyChatChange(busy, 2, false);
  const finish = Promise.withResolvers();
  globalThis.__reply = async (frame, body) => {
    attached.push(body);
    frame({ type:'start', resumed:true, requestId:body.requestId });
    await finish.promise;
    frame({ type:'delta', text:'Live result' });
    frame({ type:'done', finishReason:'stop' });
  };
  const live = app.sendMessage('', { reattach:busy, requestId:'live', wake:true });
  delayed.release();
  await new Promise(resolve => setImmediate(resolve));
  finish.resolve();
  await live;
  await app.flushSessions();
  assert.deepEqual(attached.slice(14), [{ sessionId:busy, requestId:'live' }]);
  assert.equal(JSON.parse(await disk.read(busy)).session.messages.at(-1).content, 'Live result');
});

for (const [source, title] of [
  ['events', 'two wake events for one chat drain in order and a duplicate cannot replay an answer'],
  ['startup', 'a live notification waits for the preceding startup attachment in the same chat'],
  ['missing', 'a refused startup attachment cannot authorize a queued wake on an older transcript'],
]) test(title, async t => {
  reset();
  memory.clear();
  globalThis.location = {hash:'#/chat'};
  const dir = mkdtempSync(join(tmpdir(), 'strata-wake-burst-'));
  const disk = await openChatStore({dir});
  const host = installFakeHostFetch(disk);
  const started = Promise.withResolvers(), release = Promise.withResolvers();
  t.after(async () => {
    release.resolve();
    delete globalThis.__reply;
    delete answers['/api/chat/active'];
    host.restore();
    await disk.close();
    rmSync(dir, {recursive:true,force:true});
  });
  const chatId = 's_burst';
  await disk.save(chatId, JSON.stringify(sample(chatId)), {baseRev:0});
  answers['/api/chat/active'] = {turns:source === 'events' ? [] : [{chatId,requestId:'first',wake:true}], woken:[]};
  const seen = [];
  globalThis.__reply = async (frame, body) => {
    seen.push(body.requestId);
    if (source !== 'missing') frame({type:'start', resumed:true, requestId:body.requestId});
    if (body.requestId === 'first') {
      started.resolve();
      await release.promise;
      if (source === 'missing') throw Object.assign(new Error('No matching turn'), {status:404});
    }
    frame({type:'delta',text:'Reply ' + body.requestId});
    frame({type:'done',finishReason:'stop'});
  };
  const app = await openWindow();
  await app.bootstrap();
  await app.ensureFullChat(chatId);
  const emit = requestId => globalThis.__emit({event:'chat-wake', data:{chatId,requestId}});
  if (source === 'events') emit('first');
  await started.promise;
  emit('first');
  emit('second');
  emit('second');
  await new Promise(resolve => setImmediate(resolve));
  assert.deepEqual(seen, ['first']);
  release.resolve();
  if (source === 'missing') {
    await t.waitFor(() => assert.equal(app.getState().liveChats, 0));
    await app.flushSessions();
    assert.deepEqual(seen, ['first']);
    assert.deepEqual(JSON.parse(await disk.read(chatId)).session.messages, []);
    return;
  }
  await t.waitFor(() => assert.ok(seen.length >= 2 && !app.getState().liveChats), {timeout:2000});
  await app.flushSessions();
  assert.deepEqual(seen, ['first','second']);
  const messages = JSON.parse(await disk.read(chatId)).session.messages;
  assert.deepEqual(messages.slice(-2).map(m => m.content), ['Reply first','Reply second']);
});
