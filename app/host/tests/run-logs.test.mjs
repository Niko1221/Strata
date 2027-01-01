// The logs of scheduled tasks and Time-skip versions: one that cannot be removed keeps no other one on the disk, and a run that the end of the app cut off is cleaned too.
import test from 'node:test';
import assert from 'node:assert/strict';
import { spawn } from 'node:child_process';
import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { DatabaseSync } from 'node:sqlite';
import { createAgentBridge } from '../server/agent/agent-bridge.mjs';
import { chatLifecycle } from '../server/agent/chat-lifecycle.mjs';
import { openSessionOwnership } from '../server/agent/session-ownership.mjs';
import { createAgentTaskRunner } from '../server/agent/task-run.mjs';

/** The real bridge and its session index, without a Harness. `disk`: the logs. `bad`: the ones that another program spoiled. */
async function box(t, fill, bad = []) {
  const dir = mkdtempSync(join(tmpdir(), 'strata-runlogs-')), disk = new Set(), lines = [], tried = [], b = { dir, disk, lines, tried };
  mkdirSync(join(dir, 'agent'));
  const store = openSessionOwnership(join(dir, 'agent'));
  fill((chat, id, { helpers = [], ended = true } = {}) => {
    store.activate(chat, store.reserve(chat, dir, false), id); store.children(chat, id, helpers);
    for (const log of [id, ...helpers]) disk.add(log);
    if (ended) store.retire(chat, id);
  });
  store.close();
  const gone = b.gone = new Set(), library = { deleted: id => gone.has(id), summary: () => null, has: () => false };
  let held = null;   // the next removal waits for go()
  b.hold = () => { const started = Promise.withResolvers(), go = Promise.withResolvers(); held = () => { held = null; started.resolve(); return go.promise; }; return { started: started.promise, go: go.resolve }; };
  b.open = () => {
    let life;
    b.agent = createAgentBridge({ dataDir: dir, env: {}, idleMs: 0, connections: () => [], localInstances: () => [], lifecycle: () => life });
    // As the Harness does it: the whole set is checked before one log goes.
    b.life = life = chatLifecycle({ dataDir: dir, library, agent: b.agent, over: chat => b.over?.(chat) ?? false, discard() {}, log: line => lines.push(line), maintain: async (_, __, ids) => { tried.push(ids.join()); await held?.(); if (ids.some(id => bad.includes(id))) throw new Error('Unverified agent session. Cleanup deferred.'); for (const id of ids) disk.delete(id); } });
  };
  b.shut = async () => { await b.life.close(); await b.agent.close(); };
  b.owned = () => b.agent.sessionInventory().map(s => s.sessionId).sort();
  b.open();
  t.after(async () => { await b.shut(); rmSync(dir, { recursive: true, force: true, maxRetries: 3 }); });
  return b;
}

test('one bad log of a daily task: every other log of that task goes, also after a new start', async t => {
  const b = await box(t, run => { for (const id of ['d1', 'd2', 'd3', 'd4']) run('task:daily', id); run('task:other', 'o1'); for (const id of ['v1', 'v2', 'v3']) run('ts:run:A', id); }, ['d1', 'v2']);
  await b.life.drain();
  assert.deepEqual([...b.disk].sort(), ['d1', 'v2']); assert.deepEqual(b.owned(), ['d1', 'v2']);
  assert.equal(b.lines.length, 2, 'one line for each run with a log that stays');
  b.tried.length = 0; await b.life.drain();
  assert.deepEqual(b.tried, [], 'it is left alone until the next start');
  await b.shut(); b.open(); await b.life.drain();
  assert.deepEqual(b.owned(), ['d1', 'v2'], 'the log that stays keeps its owner');
});

test('a run keeps its bad log together with the helpers of the same session', async t => {
  const b = await box(t, run => { run('task:x', 'one', { helpers: ['h1', 'h2'] }); run('task:x', 'two', { helpers: ['h3'] }); }, ['h2']);
  await b.life.drain();
  assert.deepEqual(b.owned(), ['h1', 'h2', 'one']); assert.deepEqual([...b.disk].sort(), ['h1', 'h2', 'one']);
});

test('the app ended during a run: its logs go at the next start, the session of a chat stays', async t => {
  const b = await box(t, run => { run('ts:run:A', 'a1'); run('ts:run:A', 'a2', { ended: false }); run('task:x', 't1', { ended: false }); run('chat', 'c1', { ended: false }); });
  await b.life.drain();
  assert.deepEqual(b.owned(), ['c1']); assert.deepEqual([...b.disk], ['c1']); assert.equal(b.agent.sessionOf('chat'), 'c1');
});

test('chats deleted while the clean-up of an earlier one still runs: their logs go right after it', { timeout: 20_000 }, async t => {
  const b = await box(t, run => { for (const id of ['one', 'two', 'three']) run(id, id + '-log'); });
  const remove = id => b.life.transition(id, false, () => { b.gone.add(id); }, true);
  const first = b.hold(); await remove('one'); await first.started;
  await remove('two'); await remove('three'); await new Promise(r => setTimeout(r, 50));   // their own timers find the clean-up busy
  first.go();
  for (let i = 0; b.life.pendingCount() && i < 200; i++) await new Promise(r => setTimeout(r, 20));
  assert.deepEqual([...b.disk], []); assert.deepEqual(b.owned(), []); assert.deepEqual(b.lines, []);
});

test('a part of a chat that is still used is never given up', t => {
  const dir = mkdtempSync(join(tmpdir(), 'strata-runlogs-')), store = openSessionOwnership(dir);
  t.after(() => { store.close(); rmSync(dir, { recursive: true, force: true, maxRetries: 3 }); });
  for (const id of ['one', 'two']) { store.activate('chat', store.reserve('chat', dir, false), id); if (id === 'one') store.retire('chat', id); }
  assert.equal(store.release('chat', ['one']), false); assert.equal(store.release('chat', []), false); assert.equal(store.release('chat', ['one', 'three']), false);
  assert.deepEqual(store.owned('chat'), ['one', 'two']);
  assert.equal(store.release('chat', ['one', 'two']), true); assert.deepEqual(store.owned('chat'), []);
});

test('sessions of goals that nothing knows any more go; those of an open goal, or of one whose files can still go back, stay', async t => {
  const b = await box(t, run => { run('goal:open:1.1', 'g1', { ended: false }); run('goal:gone:1.1', 'g2', { ended: false }); run('goal:gone:1.2', 'g3'); }); await b.life.drain(); assert.deepEqual(b.owned(), ['g1', 'g2', 'g3'], 'without the engine nobody knows');
  b.over = chat => !chat.startsWith('goal:open:'); await b.life.drain(); assert.deepEqual(b.owned(), ['g1']); assert.equal(b.agent.sessionOf('goal:open:1.1'), 'g1');
});

test('ended goals of a chat that goes on: their logs go, its own session and the goal in work stay, waiting words too; an idle Harness ends only for a rest', async t => {
  const b = await box(t, run => { run('goal:a:1.1', 'session-goal-1', { helpers: ['h1'] }); run('goal:b:1.1', 'session-goal-2'); run('goal:b:1.2', 'session-goal-3', { ended: false }); run('chat', 'own', { ended: false }); run('goal:c:1.1', 'session-goal-4'); }, ['session-goal-2']), asked = [], offline = b.agent.whenOffline;
  await b.agent.endGoal('goal:a:1.1', 'chat'); await b.agent.endGoal('goal:b:1.1', 'chat'); await b.agent.endGoal('goal:c:1.1', 'silent'); assert.deepEqual(b.agent.ownedSessions('chat').length, 4); b.agent.keepQueue('silent', [{ id: 'q', text: 'later' }]);
  b.agent.whenOffline = async (work, stop) => { asked.push(stop); return (stop || asked.length > 2) && offline(work, stop); }; b.over = () => false;
  await b.life.drain(); assert.equal(b.disk.size, 6, 'the Harness runs'); assert.equal(await b.life.rest(), true); assert.deepEqual(asked, [false, true]);
  assert.deepEqual(b.owned(), ['own', 'session-goal-2', 'session-goal-3'], 'one that cannot be removed keeps its owner'); assert.deepEqual([b.agent.sessionOf('chat'), b.agent.sessionOf('goal:b:1.2')], ['own', 'session-goal-3']); assert.equal(b.agent.takeQueue('silent').queue[0].text, 'later');
  await b.shut(); b.open(); assert.equal(b.agent.sessionOf('chat'), 'own', 'also in the map of the sessions');
});

/** Another program that writes into a database of the bridge. */
const hold = (b, name, how) => { const other = new DatabaseSync(join(b.dir, 'agent', name)); other.exec('BEGIN ' + how); return () => { other.exec('ROLLBACK'); other.close(); }; };

test('a restore that waits for the Harness is kept when another program holds the session index at the next start', async t => {
  const b = await box(t, run => run('chat', 'c1', { ended: false }));
  await b.life.transition('chat', false, () => {}); assert.equal(b.life.pendingCount(), 1, 'the Harness is off');
  await b.shut(); const free = hold(b, 'session-ownership.sqlite', 'EXCLUSIVE'); b.open(); await b.life.drain(); assert.equal(b.life.pendingCount(), 1); free();
  const asked = []; await b.life.connected(async (method, args) => { asked.push([method, args.request.sessionId]); return { archivedSessionIds: [] }; });
  assert.deepEqual(asked, [['workspace/unarchiveSession', 'c1']]); assert.equal(b.life.pendingCount(), 0);
});

test('a restore whose list another program holds while the Harness starts is applied some seconds after the list is free, also when it is held longer', async t => {
  const b = await box(t, run => run('chat', 'c1', { ended: false })); await b.life.transition('chat', false, () => {}); await b.shut(); b.open(); await b.life.drain();
  t.mock.timers.enable({ apis: ['setTimeout'] }); const asked = [], later = async () => { t.mock.timers.tick(5000); for (let i = 0; i < 5; i++) await new Promise(r => setImmediate(r)); }; b.agent.archiveSession = async (...x) => { asked.push(x.slice(0, 2)); return true; };
  const free = hold(b, 'lifecycle.sqlite', 'EXCLUSIVE'); await b.life.connected(async () => {}); for (let i = 0; i < 14; i++) await later(); free(); assert.deepEqual(asked, []);
  await later(); assert.deepEqual(asked, [['chat', false]]); assert.equal(b.life.pendingCount(), 0);
});

test('while a backup lets others only read that list, only the first look waits: the later ones do not stop the host', { skip: process.platform !== 'win32' }, async t => {
  const b = await box(t, run => run('chat', 'c1', { ended: false })); await b.life.transition('chat', false, () => {}); await b.shut(); t.mock.timers.enable({ apis: ['setTimeout'] });
  const holder = spawn('powershell.exe', ['-NoProfile', '-Command', "$f=[IO.File]::Open($env:HELD,'Open','Read','Read'); 'held'; Start-Sleep 50"], { env: { ...process.env, HELD: join(b.dir, 'agent', 'lifecycle.sqlite') }, windowsHide: true, stdio: ['ignore', 'pipe', 'ignore'] });
  const gone = new Promise(r => holder.once('exit', r)), free = () => { holder.kill(); return gone; }; await new Promise(r => holder.stdout.once('data', r));
  const took = async work => { const from = performance.now(); await work(); return performance.now() - from; }, settle = async () => { for (let i = 0; i < 5; i++) await new Promise(r => setImmediate(r)); };
  b.open(); const waits = [];
  try { waits.push(await took(() => b.life.drain())); for (let i = 0; i < 2; i++) waits.push(await took(async () => { t.mock.timers.tick(5000); await settle(); })); waits.push(await took(() => b.life.connected(async () => {}))); }
  catch (e) { await free(); throw e; }
  const asked = []; b.agent.archiveSession = async (...x) => { asked.push(x.slice(0, 2)); return true; }; await free();
  assert.ok(waits[0] > 1500 && waits.slice(1).every(ms => ms < 1000), 'ms: ' + waits.map(Math.round));
  t.mock.timers.tick(5000); await settle(); assert.deepEqual(asked, [['chat', false]], 'it is read as soon as it is free'); assert.equal(b.life.pendingCount(), 0);
});

test('a task that did its work brings its result also when the files of the clean-up cannot be written, and the next run is a fresh one', async t => {
  const b = await box(t, run => run('task:daily', 'd1', { ended: false }));
  b.agent.reserveRequest('task:daily', 'before').finishCommand('done'); const free = hold(b, 'requests.sqlite', 'IMMEDIATE');
  const run = createAgentTaskRunner({ agent: { ...b.agent, runTurn: async ({ onFrame }) => { onFrame({ type: 'delta', text: 'The report was sent.' }); onFrame({ type: 'done' }); } }, choice: () => ({ instanceId: 'x' }), workspace: b.dir });
  try { assert.equal((await run({ id: 'daily', prompt: 'p' })).text, 'The report was sent.'); } finally { free(); }
  assert.equal(b.agent.sessionOf('task:daily'), null); await b.life.drain(); assert.deepEqual([...b.disk], []);
  b.agent.forget('task:daily'); assert.equal(b.agent.requestReceipt('task:daily', 'before'), undefined, 'the end of the next run takes the receipts too');
});

test('the logs of a run go a minute after it, or as soon as the Harness is off; the clean-up never stops it', async t => {
  t.mock.timers.enable({ apis: ['setTimeout'] });
  const b = await box(t, run => run('task:x', 't1', { ended: false })), offline = b.agent.whenOffline, asked = [], minute = async () => { t.mock.timers.tick(60_000); for (let i = 0; i < 5; i++) await new Promise(r => setImmediate(r)); };
  b.agent.whenOffline = async (work, stop) => { asked.push(stop); return asked.length > 1 && offline(work, stop); };   // it still runs at the first look
  b.agent.forget('task:x'); await minute(); assert.deepEqual([...b.disk], ['t1']); assert.deepEqual(asked, [false]);
  await minute(); assert.deepEqual([...b.disk], []); assert.deepEqual(b.owned(), []);
  // A run that left nothing: one look, and then the clock stands still.
  const real = b.agent.sessionInventory; let looks = 0; b.agent.sessionInventory = () => { looks++; return real(); };
  b.agent.forget('task:never-began'); for (let i = 0; i < 4; i++) await minute(); assert.equal(looks, 1);
  // An index that no program holds and that cannot be read: another look each minute would change nothing.
  looks = 0; b.agent.sessionInventory = () => { looks++; throw new Error('Strata could not verify which chats own these agent sessions.'); };
  await b.life.drain(); for (let i = 0; i < 3; i++) await minute(); b.agent.sessionInventory = real; assert.equal(looks, 1);
});

test('a goal that hands its session over after its chat was deleted leaves no logs', async t => {
  const b = await box(t, run => { run('chat', 'c1', { ended: false }); run('goal:g:1.1', 'session-goal-1', { helpers: ['h1'], ended: false }); });
  await b.life.transition('chat', false, () => { b.gone.add('chat'); }, true); await b.agent.endGoal('goal:g:1.1', 'chat');
  await b.life.drain(); await b.life.drain(); assert.deepEqual([...b.disk], []); assert.deepEqual(b.owned(), []); assert.equal(b.life.pendingCount(), 0);
});

test('all logs of a deleted chat go although the index was damaged and knows only the newest session; one that another chat has stays', async t => {
  for (const taken of [false, true]) {
    const b = await box(t, run => { run('chat', 'old'); run('chat', 'new', { helpers: ['helper'], ended: false }); }), offline = b.agent.whenOffline;
    b.agent.whenOffline = async () => false; await b.life.transition('chat', false, () => { b.gone.add('chat'); }, true); await b.shut();
    const file = join(b.dir, 'agent', 'session-ownership.sqlite'); writeFileSync(file, Buffer.alloc(9000)); if (taken) { const s = openSessionOwnership(join(b.dir, 'agent')); s.activate('other', s.reserve('other', b.dir, false), 'old'); s.close(); }
    b.open(); assert.deepEqual(b.agent.ownedSessions('chat'), ['new']); assert.notEqual(b.agent.whenOffline, offline); await b.life.drain();
    assert.deepEqual([...b.disk], taken ? ['old', 'new', 'helper'] : []); assert.equal(b.life.pendingCount(), taken ? 1 : 0);
  }
});
