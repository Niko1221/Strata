import test from 'node:test';
import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { DatabaseSync } from 'node:sqlite';
import fs, { mkdtempSync, mkdirSync, readFileSync, readdirSync, rmSync, statSync, unlinkSync, writeFileSync } from 'node:fs';
import { syncBuiltinESMExports } from 'node:module';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { takeFileNotices } from '../server/atomic-file.mjs';
import { openSessionOwnership } from '../server/agent/session-ownership.mjs';
import { createAgentBridge } from '../server/agent/agent-bridge.mjs';
import { resolveHarness } from '../server/agent/harness-runtime.mjs';
import { startScriptedWorker } from './helpers/scripted-worker.mjs';

const original = { first: { sessionId: 'aa', cwd: '/old', vision: false }, second: { sessionId: 'bb' } };
const legacy = JSON.stringify(original);
const blocked = { code: 'AGENT_SESSION_RECOVERY' };
function profile(t, text) {
  const dataDir = mkdtempSync(join(tmpdir(), 'strata-session-owner-'));
  const root = join(dataDir, 'agent');
  const file = join(root, 'sessions.json');
  mkdirSync(root);
  if (text !== undefined) writeFileSync(file, text);
  const stores = [];
  t.after(async () => {
    for (const store of stores) await store.close();
    rmSync(dataDir, { recursive: true, force: true });
  });
  const register = store => (stores.push(store), store);
  return {
    dataDir, root, file, read: () => readFileSync(file, 'utf8'),
    store: () => register(openSessionOwnership(root)),
    bridge: () => register(createAgentBridge({ dataDir, env: {}, idleMs: 0, connections: () => [], localInstances: () => [] })),
  };
}

test('a malformed or ambiguous first map never becomes writable empty history', async t => {
  for (const data of [legacy.slice(0, -1), 'null', '[]', '{}{}', '', '{"first":{"sessionId":"a","sessionId":"b"}}',
    '{"a":{"sessionId":"x"},"a":{"sessionId":"y"}}', '{"a":{"sessionId":"x"},"b":{"sessionId":"x"}}',
    '{"a":{"sessionId":"session-aa"},"b":{"sessionId":"SESSION-AA"}}',
    '{"a":{"sessionId":"../../b"}}', '{"a":{"sessionId":3}}', '{"a":{"sessionId":"x","vision":1}}', '{"__proto__":{"sessionId":"x"}}']) {
    const p = profile(t, data);
    const bridge = p.bridge();
    assert.equal(bridge.status().sessionHealth.ok, false, data);
    assert.equal(bridge.forget('unrelated'), false);
    await assert.rejects(bridge.runTurn({ chatId: 'new' }), blocked);
    assert.throws(() => bridge.releaseSessions('first', []), blocked);
    assert.throws(() => bridge.ownedSessions('first'), blocked);
    assert.throws(() => bridge.resetSession('first'), blocked);
    assert.equal(p.read(), data);
    await bridge.close();
  }
});

test('legacy chat labels remain distinct without permitting paths as session IDs or chat keys', t => {
  const keys = ['Team (EU)', 'Team (US)', 'Équipe 1'];
  const p = profile(t, JSON.stringify(Object.fromEntries(keys.map((name, i) => [name, { sessionId: 'old-' + i }]))));
  const store = p.store();
  for (const [i, key] of keys.entries()) assert.equal(store.owner('old-' + i), key);
  for (const bad of ['a/other', 'bad\\key', 'a\0b', 'a\ud800b']) {
    assert.throws(() => store.reserve(bad, '/example', false), /Invalid session ownership/);
  }
  assert.throws(() => store.activate('Test', store.reserve('Test', '/example', false), 'a/other'));
});

test('a session stays blank until its first message, also over a restart, and the map for an older version does not name it', t => {
  const p = profile(t), first = p.store();
  first.activate('a', first.reserve('a', '/w', false), 'session-a'); assert.equal(first.active.a.blank, true);
  assert.doesNotMatch(p.read(), /blank/, 'an older version checks this file against its own fields');
  first.close(); const again = p.store(); assert.equal(again.health().ok, true); assert.equal(again.active.a.blank, true);
  again.update('a', { blank: undefined }); again.close(); assert.equal(p.store().active.a.blank, undefined);
});

test('an index that another program holds at the start is opened as soon as it is free', t => {
  const p = profile(t, legacy); p.store().close();
  const other = new DatabaseSync(join(p.root, 'session-ownership.sqlite')); other.exec('BEGIN EXCLUSIVE');
  const store = p.store();
  try {
    assert.throws(store.ready, { code: 'file-held', status: 503 }); assert.equal(store.health().code, 'file-held'); assert.equal(store.active.first, undefined);
  } finally { other.exec('ROLLBACK'); other.close(); }
  assert.equal(store.health().ok, true); assert.deepEqual(store.owned('second'), ['bb']); assert.equal(store.active.first.sessionId, 'aa');
  store.activate('third', store.reserve('third', '/x', false), 'cc'); assert.equal(JSON.parse(p.read()).third.sessionId, 'cc');
  store.close(); assert.throws(store.ready, blocked, 'closed stays closed');
});

test('no room for the session map alone disturbs no chat: the index has saved it, and the map is written when there is room', t => {
  const p = profile(t, legacy), store = p.store(), real = fs.writeFileSync, put = f => { fs.writeFileSync = f; syncBuiltinESMExports(); }; t.after(() => put(real));
  const third = store.reserve('third', '/x', false); put((file, text, ...more) => { real(file, String(text).slice(0, 5), ...more); throw Object.assign(new Error('no space left on device'), { code: 'ENOSPC' }); });
  store.activate('third', third, 'cc'); assert.deepEqual(store.owned('first'), ['aa']); assert.equal(store.health().ok, true); assert.equal(p.read(), legacy); assert.deepEqual(readdirSync(p.root).filter(f => f.endsWith('.tmp')), [], 'half files take no room');
  put(real); assert.deepEqual(store.owned('third'), ['cc']); assert.equal(JSON.parse(p.read()).third.sessionId, 'cc');
});

test('a disk that is full for a moment pauses the chats, says so, and they go on when there is room', t => {
  const p = profile(t, legacy), log = [], store = openSessionOwnership(p.root, line => log.push(line)), exec = DatabaseSync.prototype.exec; let code = 0;
  DatabaseSync.prototype.exec = function (sql) { if (code && /^(BEGIN IMMEDIATE|COMMIT)/.test(sql)) throw Object.assign(new Error('refused'), { errcode: code }); return exec.call(this, sql); };
  try {
    for (code of [13, 778]) {   // SQLITE_FULL, SQLITE_IOERR_WRITE (a used-up quota on Linux)
      const full = code; assert.throws(() => store.update('first', { commands: ['build ' + full] }), { code: 'file-held', message: /The disk may be full/ });
      code = 0; assert.equal(store.health().ok, true); assert.equal(store.active.first.sessionId, 'aa'); assert.equal(store.active.first.commands, undefined, 'what stands on the disk counts');
    }
    store.update('first', { commands: ['build'] }); assert.deepEqual(store.active.first.commands, ['build']); assert.equal(log.length, 2, 'once each: ' + log);
  } finally { DatabaseSync.prototype.exec = exec; store.close(); }
});

test('a damaged index is set aside and built again from the map; when the map is damaged too, both stay as they are', t => {
  const damages = { zero: b => Buffer.alloc(b.length), cut: b => b.subarray(0, b.length >> 1), tail: b => Buffer.concat([b.subarray(0, -4096), Buffer.alloc(4096)]), end: b => Buffer.concat([b.subarray(0, -40), Buffer.alloc(40)]) };
  for (const [name, damage] of Object.entries(damages)) for (const both of [false, true]) {
    const p = profile(t, legacy), file = join(p.root, 'session-ownership.sqlite'); p.store().close();
    const bad = damage(readFileSync(file)); writeFileSync(file, bad); if (both) writeFileSync(p.file, '{'); takeFileNotices();
    const store = p.store(), kept = readdirSync(p.root).filter(f => f.startsWith('session-ownership.sqlite.damaged-'));
    assert.equal(store.health().ok, !both, name);
    if (both) { assert.throws(store.ready, blocked); assert.deepEqual(kept, []); assert.deepEqual(readFileSync(file), bad); assert.equal(p.read(), '{'); continue; }
    assert.deepEqual([store.owned('first'), store.owned('second')], [['aa'], ['bb']]); assert.equal(p.read(), legacy);
    assert.deepEqual(readFileSync(join(p.root, kept[0])), bad); assert.deepEqual(takeFileNotices(), [{ kind: 'damaged', file: 'session-ownership.sqlite', kept: kept[0], rest: 'again' }]);
    store.close(); assert.equal(p.store().health().ok, true);
  }
});

test('an index that contradicts itself brings nothing of its own into the new one', t => {
  const p = profile(t, legacy); p.store().close();
  const db = new DatabaseSync(join(p.root, 'session-ownership.sqlite')); try { db.exec("UPDATE sessions SET chatId='unexpected' WHERE sessionId='aa'"); } finally { db.close(); }
  const store = p.store(); assert.equal(store.health().ok, true); assert.deepEqual(Object.keys(store.active).sort(), ['first', 'second']); assert.deepEqual(store.owned('unexpected'), []); assert.equal(p.read(), legacy);
  store.close(); assert.equal(p.store().health().ok, true);
});

test('missing map and unreadable map are distinct', t => {
  const empty = profile(t).store();
  assert.equal(empty.health().ok, true);
  assert.deepEqual(empty.inventory(), []);
  const p = profile(t);
  mkdirSync(p.file);
  const blockedStore = p.store();
  assert.throws(blockedStore.ready, blocked);
  assert.deepEqual(readdirSync(p.file), []);
});

test('first valid map is preserved for recovery before any later chat operation', async t => {
  const p = profile(t, legacy);
  const initial = p.bridge();
  assert.equal(initial.sessionOf('first'), 'aa');
  assert.equal(initial.sessionOwner('bb'), 'second');
  assert.equal(p.read(), legacy);
  await initial.close();
  const broken = Buffer.from([255, 254, 192, 123]);
  writeFileSync(p.file, broken);
  const next = p.bridge();
  assert.equal(next.status().sessionHealth.recovered, true);
  assert.equal(next.sessionOf('first'), 'aa');
  assert.equal(next.sessionOf('second'), 'bb');
  const damaged = readdirSync(p.root).find(name => name.startsWith('sessions.json.damaged-'));
  assert.deepEqual(readFileSync(join(p.root, damaged)), broken);
  assert.deepEqual(JSON.parse(p.read()), original);
  await next.close();
  unlinkSync(p.file);
  const restored = p.bridge();
  assert.equal(restored.sessionHealth().recovered, true);
  assert.deepEqual(JSON.parse(p.read()), original);
});

test('the map and the index from two moments, as in a copy made while Strata worked: every chat goes on in its newest session', t => {
  const p = profile(t, legacy), index = join(p.root, 'session-ownership.sqlite'), store = p.store(), take = (chat, id) => store.activate(chat, store.reserve(chat, '/x', false), id);
  const files = () => [readFileSync(p.file), readFileSync(index)], write = (map, db) => { writeFileSync(p.file, map); writeFileSync(index, db); };
  store.close(); const [oldMap, oldIndex] = files(), next = p.store(); Object.assign(store, next);
  store.retire('first'); take('first', 'a2'); take('third', 'cc'); store.reserve('fourth', '/x', false); store.close(); const [newMap, newIndex] = files();
  const now = { first: 'a2', second: 'bb', third: 'cc' };
  for (const [map, db, what] of [[oldMap, newIndex, 'the map is older'], [newMap, oldIndex, 'the index is older']]) {
    write(map, db); const again = p.store(); assert.equal(again.health().ok, true, what);
    assert.deepEqual(Object.fromEntries(Object.entries(again.active).map(([chat, info]) => [chat, info.sessionId])), now, what); assert.deepEqual(again.owned('first'), ['aa', 'a2'], what); assert.equal(again.owner('cc'), 'third');
    again.close(); assert.deepEqual(Object.keys(JSON.parse(p.read())).sort(), Object.keys(now)); const later = p.store(); assert.equal(later.health().ok, true, 'the next start'); later.close();
  }
  // A goal handed its session to its chat between the two moments: the chat keeps its own one, and nothing works for the goal any more.
  const q = profile(t, legacy), goals = q.store(), add = (chat, id) => goals.activate(chat, goals.reserve(chat, '/x', false), id); add('goal:g:1.1', 'session-goal-1'); const early = readFileSync(q.file);
  goals.give('goal:g:1.1', 'first'); add('other', 'o1'); add('other2', 'o2'); goals.close(); writeFileSync(q.file, early);
  const after = q.store(); assert.equal(after.health().ok, true); assert.deepEqual(Object.keys(after.active).sort(), ['first', 'other', 'other2', 'second']); assert.equal(after.active.first.sessionId, 'aa'); assert.equal(after.owner('session-goal-1'), 'first');
  // A session that is in use in another chat than the map says is no such pair, not even for a goal.
  after.close(); writeFileSync(q.file, JSON.stringify({ 'goal:g:1.1': { sessionId: 'aa' } })); assert.equal(q.store().health().ok, false);
  // A session that two chats claim is no such pair.
  write(JSON.stringify({ ...JSON.parse(newMap), other: { sessionId: 'bb' }, second: { sessionId: 'dd' } }), newIndex); assert.equal(p.store().health().ok, false);
});

test('external change or another active writer cannot silently replace a mapping', async t => {
  const p = profile(t, legacy);
  const first = p.bridge();
  const concurrent = p.bridge();
  assert.equal(concurrent.sessionHealth().ok, false);
  await concurrent.close();
  const swapped = JSON.stringify({ first: original.second, second: original.first });
  writeFileSync(p.file, swapped);
  assert.equal(first.forget('unrelated'), false);
  assert.equal(first.status().sessionHealth.ok, false);
  await first.close();
  const after = p.bridge();
  assert.equal(after.sessionHealth().ok, false);
  assert.equal(after.sessionOf('first'), null);
  assert.equal(p.read(), swapped);
});

test('parallel session creation may complete in reverse order without changing identity on restart', t => {
  const p = profile(t);
  const owner = p.store();
  const a = owner.reserve('a', '/same', true);
  const b = owner.reserve('b', '/same', true);
  owner.activate('b', b, b.sessionId);
  owner.activate('a', a, a.sessionId);
  owner.close();
  const restored = p.store();
  assert.equal(restored.currentOwner(a.sessionId), 'a');
  assert.equal(restored.currentOwner(b.sessionId), 'b');
  assert.equal(restored.health().ok, true);
});

test('a valid-looking but inconsistent ownership database is never used to repair a damaged map', t => {
  const p = profile(t, legacy);
  p.store().close();
  const db = new DatabaseSync(join(p.root, 'session-ownership.sqlite'));
  try { db.exec("UPDATE sessions SET chatId='unexpected' WHERE sessionId='aa'"); } finally { db.close(); }
  writeFileSync(p.file, '{');
  const after = p.store();
  assert.equal(after.health().ok, false);
  assert.throws(() => after.owned('unexpected'), blocked);
  assert.equal(p.read(), '{');
});

test('exclusive ownership survives rotation, helper creation, crash between SQLite and JSON, and deletion', t => {
  const p = profile(t, legacy);
  const records = p.store();
  records.children('first', 'aa', ['child', 'child']);
  assert.throws(() => records.children('second', 'bb', ['child']), blocked);
  assert.throws(() => records.children('second', 'bb', ['aa']), blocked);
  assert.equal(records.retire('first', 'bb'), false);
  assert.equal(records.retire('first', 'aa'), true);
  assert.equal(records.currentOwner('aa'), null);
  const pending = records.reserve('first', '/next', true);
  assert.throws(() => records.activate('first', pending, 'bb'), blocked);
  records.activate('first', pending, 'cc');
  records.update('first', { plainThrough: 'anchor' });
  assert.equal(records.release('first', ['aa', 'cc']), false);
  assert.equal(records.release('first', ['aa', 'cc', 'child', 'bb']), false);
  const previous = p.read();
  assert.equal(records.release('first', ['aa', 'child', 'cc']), true);
  records.close();
  // Simulate process loss after deletion commit but before the last rename.
  writeFileSync(p.file, previous);
  const restored = p.store();
  assert.equal(restored.health().recovered, true);
  assert.equal(restored.currentOwner('cc'), null);
  assert.deepEqual(restored.owned('first'), []);
  assert.deepEqual(restored.owned('second'), ['bb']);
  assert.deepEqual(JSON.parse(p.read()), { second: original.second });
});

test('N70: the commands that run are named in the index only, so 0.2.1 can still check the map; they survive an end without a goodbye', t => {
  const p = profile(t), store = p.store(), made = store.reserve('chat', '/example', true); store.activate('chat', made, made.sessionId);
  const map = p.read();
  store.update('chat', { commands: ['npm run build', 'dev server'], ended: ['npm test (job j: completed)'] }); store.update('chat', { plainThrough: 'm-1' });
  assert.doesNotMatch(p.read(), /commands|npm/); assert.notEqual(p.read(), map, 'the other fields are still written');
  store.close();   // the row was committed at once, close() writes nothing
  const again = p.store();
  assert.equal(again.health().ok, true); assert.deepEqual(again.active.chat.commands, ['npm run build', 'dev server']); assert.deepEqual(again.active.chat.ended, ['npm test (job j: completed)']); assert.equal(again.active.chat.plainThrough, 'm-1');
  again.update('chat', { commands: [] }); assert.deepEqual(again.active.chat.commands, []);
  // The map does not name them, so it is not written for them.
  const at = () => { const s = statSync(p.file, { bigint: true }); return s.ino + ' ' + s.mtimeNs; }, was = at();
  again.update('chat', { commands: ['a'] }); again.update('chat', { ended: ['b (job k: failed)'] }); assert.equal(at(), was); again.update('chat', { plainThrough: 'm-2' }); assert.notEqual(at(), was);
  for (const patch of [{ commands: [1] }, { ended: [1] }, { ended: 'b' }]) assert.throws(() => again.update('chat', patch)); assert.deepEqual(again.active.chat.ended, ['b (job k: failed)']);
});

test('the mode of a chat stands in the index only, for a chat without a session too; what is no mode is left out, and a full disk disturbs no chat', t => {
  const p = profile(t, legacy), store = p.store(), at = () => { const s = statSync(p.file, { bigint: true }); return s.ino + ' ' + s.mtimeNs; }, was = at(), why = 'The rules changed.';
  store.keep('first', { mode: 'plan', n: 5 }); store.keep('none', { mode: 'bypass', n: 6, why }); store.keep('second', { mode: 'manual', n: 7 }); store.keep('second', { mode: 'chat', n: 8 }); assert.throws(() => store.keep('a/b', { mode: 'plan', n: 1 }));
  assert.equal(store.retire('first', 'aa'), true); assert.equal(store.health().ok, true); const { picks } = store; store.close();
  const again = p.store(); assert.deepEqual([...again.picks].sort(), [['first', { mode: 'plan', n: 5 }], ['none', { mode: 'bypass', n: 6, why }], ['second', { mode: 'chat', n: 8 }]]); assert.deepEqual([...picks].sort(), [...again.picks].sort());
  const map = at(); again.keep('second', { mode: 'plan', n: 9 }); assert.equal(at(), map, 'the map is not written for a mode'); assert.notEqual(map, was);
  assert.equal(again.release('second', ['bb']), true); assert.equal(again.release('none', []), true); again.close();
  const db = new DatabaseSync(join(p.root, 'session-ownership.sqlite')); try { for (const [chat, data] of [['x1', '{"mode":"unattended","n":9}'], ['x2', '{"mode":"plan","n":"9"}'], ['x3', '{'], ['x4', 'null'], ['x5', '{"mode":"plan","n":9,"why":1}']]) db.prepare('INSERT INTO picks VALUES (?,?)').run(chat, data); } finally { db.close(); }
  const last = p.store(); assert.equal(last.health().ok, true); assert.deepEqual([...last.picks], [['first', { mode: 'plan', n: 5 }]]);
  const { prepare } = DatabaseSync.prototype; DatabaseSync.prototype.prepare = function (sql) { if (/^INSERT/.test(sql)) throw Object.assign(new Error('database or disk is full'), { errcode: 13 }); return prepare.call(this, sql); };
  try { last.keep('first', { mode: 'manual', n: 10 }); assert.equal(last.health().ok, true); assert.deepEqual(last.owned('first'), ['aa']); } finally { DatabaseSync.prototype.prepare = prepare; }
  last.ready(); last.close(); assert.deepEqual([...p.store().picks], [['first', { mode: 'manual', n: 10 }]], 'it is written with the next call');
});

for (const other of [false, true]) test(`the disk is full when a mode is picked${other ? ', and another write has found no room since' : ''}; there is room again, and the app ends before anything asks: the mode is there at the next start`, t => {
  const p = profile(t, legacy), store = p.store(), { exec } = DatabaseSync.prototype, no = () => { throw Object.assign(new Error('database or disk is full'), { errcode: 13 }); };
  DatabaseSync.prototype.exec = function (sql) { return /^(BEGIN IMMEDIATE|CREATE)/.test(sql) ? no() : exec.call(this, sql); };
  try { store.keep('first', { mode: 'plan', n: 5 }); if (other) assert.throws(() => store.update('first', { commands: ['a'] }), { code: 'file-held' }); } finally { DatabaseSync.prototype.exec = exec; }
  store.close(); assert.deepEqual([...p.store().picks], [['first', { mode: 'plan', n: 5 }]]);
});

test('the log of an ended goal is thrown away: the chat, which goes on, keeps its mode', t => {
  const p = profile(t, legacy), store = p.store(), take = chat => { const r = store.reserve(chat, '/w', false); store.activate(chat, r, r.sessionId); return r.sessionId; };
  store.keep('first', { mode: 'plan', n: 5 }); const goal = take('goal:g1:1.1'); store.give('goal:g1:1.1', 'first'); assert.equal(store.release('first', [goal], true), true); assert.deepEqual(store.owned('first'), ['aa']);
  store.close(); const again = p.store(); assert.deepEqual([...again.picks], [['first', { mode: 'plan', n: 5 }]]); assert.equal(again.release('first', ['aa']), true); assert.equal(again.picks.size, 0);
});

test('a goal session has its own kind of id, and goes to the chat of the person when the goal is over', t => {
  const p = profile(t), store = p.store(), take = chat => { const r = store.reserve(chat, '/w', false); store.activate(chat, r, r.sessionId); return r.sessionId; };
  const own = take('chat-1'), goal = take('goal:g1:1.1'); assert.match(goal, /^session-goal-/); assert.doesNotMatch(own, /^session-goal-/);
  store.children('goal:g1:1.1', goal, ['helper-1']); store.give('goal:g1:1.1', 'chat-1');
  assert.equal(store.active['goal:g1:1.1'], undefined); assert.equal(store.active['chat-1'].sessionId, own, 'the session of the chat stays the one it talks in'); assert.equal(store.owner(goal), 'chat-1');
  store.close(); const again = p.store(); assert.equal(again.health().ok, true); assert.deepEqual(again.owned('goal:g1:1.1'), []); assert.deepEqual(again.owned('chat-1').toSorted(), [own, goal, 'helper-1'].toSorted());
  assert.equal(again.release('chat-1', again.owned('chat-1')), true, 'deleting the chat deletes all of them'); assert.deepEqual(again.inventory(), []);
});

test('an unclean process exit leaves a reusable, exactly named creation intent', t => {
  const p = profile(t, legacy);
  const code = [
    "import {openSessionOwnership} from '" + new URL('../server/agent/session-ownership.mjs', import.meta.url).href + "'",
    "const owner = openSessionOwnership(process.argv[1])",
    "owner.reserve('third','/workspace',false)",
    "process.exit(19)",
  ].join(';');
  const result = spawnSync(process.execPath, ['--input-type=module', '-e', code, p.root], { encoding: 'utf8' });
  assert.equal(result.status, 19, result.stderr);
  const after = p.store();
  const [reservation] = after.owned('third');
  assert.ok(reservation);
  const retried = after.reserve('third', '/workspace', false);
  assert.equal(retried.sessionId, reservation);
  assert.equal(retried.resumed, true);
  const next = after.reserve('third', '/other', true);
  assert.notEqual(next.sessionId, reservation);
  assert.throws(() => after.activate('third', retried, retried.sessionId));
  after.activate('third', next, next.sessionId);
  assert.deepEqual(after.inventory().filter(r => r.chatId === 'third').map(r => [r.state, r.generation]), [['retired', 1], ['active', 2]]);
  assert.equal(after.active.third.cwd, '/other');
  assert.deepEqual(after.owned('third'), [reservation, next.sessionId]);
});

test('bridge release requires exact ownership and clears replay payload, forget only detaches a chat', async t => {
  const p = profile(t, JSON.stringify({ ...original, 'task:t1': { sessionId: 't1' } }));
  const bridge = p.bridge();
  bridge.resetSession('first');
  assert.deepEqual(bridge.ownedSessions('first'), ['aa']);
  assert.equal(bridge.sessionOf('first'), null);
  bridge.forget('second');
  assert.equal(bridge.sessionOf('second'), null);
  assert.equal(bridge.sessionOwner('bb'), 'second');
  bridge.reserveRequest('task:t1', 'ephemeral').finishCommand('done');
  assert.ok(bridge.requestReceipt('task:t1', 'ephemeral'));
  bridge.forget('task:t1');
  assert.equal(bridge.sessionOf('task:t1'), null);
  assert.deepEqual(bridge.ownedSessions('task:t1'), ['t1'], 'the logs keep their owner until the clean-up has removed them');
  assert.equal(bridge.requestReceipt('task:t1', 'ephemeral'), undefined);
  const last = { requestId: 'old', content: 'sensitive' };
  const chats = bridge._debug().chats;
  chats.set('first', { last, starting: true });
  assert.equal(bridge.releaseSessions('first', ['aa']), false);
  chats.get('first').starting = false;
  assert.equal(bridge.releaseSessions('first', ['bb']), false);
  assert.equal(bridge.releaseSessions('first', ['aa']), true);
  assert.equal(chats.has('first'), false);
  assert.equal(last.content, '');
  assert.equal(bridge.sessionOwner('aa'), null);
  await bridge.close();
  assert.deepEqual(p.bridge().sessionInventory().map(r => [r.chatId, r.state]).sort(), [['second', 'retired'], ['task:t1', 'retired']]);
});

const hasHarness = process.env.STRATA_HARNESS_DIR && resolveHarness({ env: process.env }).ok;
test('staged agent recovers two conversations after a broken map and retires only the moved chat', {
  timeout: 90000, skip: hasHarness ? false : 'Set STRATA_HARNESS_DIR to a built Harness',
}, async t => {
  const p = profile(t);
  const a = join(p.dataDir, 'projectA');
  const b = join(p.dataDir, 'projectB');
  mkdirSync(a); mkdirSync(b);
  const worker = await startScriptedWorker({});
  const make = () => createAgentBridge({
    dataDir: p.dataDir,
    env: process.env,
    localInstances: () => [{ id: 'local', baseUrl: worker.url, modelId: 'scripted-model', context: 32768 }],
    connections: () => [],
  });
  let bridge = make();
  const send = async (chatId, workspacePath, text) => {
    const frames = [];
    await bridge.runTurn({ chatId, workspacePath, message: 'SCRIPT:echo ' + text, mode: 'plan', onFrame: frame => frames.push(frame) });
    assert.equal(frames.at(-1)?.type, 'done', frames.at(-1)?.message);
    return bridge.sessionOf(chatId);
  };
  try {
    const first = await send('first', a, 'PROJECT_A_MARKER');
    const second = await send('second', a, 'PROJECT_B_MARKER');
    assert.notEqual(first, second);
    await bridge.close();
    writeFileSync(p.file, p.read().slice(0, -1));
    bridge = make();
    assert.equal(bridge.sessionHealth().recovered, true);
    assert.equal(await send('first', a, 'resume_one'), first);
    const latest = worker.requests.filter(r => r.toolNames.length).at(-1).raw;
    assert.ok(latest.includes('PROJECT_A_MARKER'));
    assert.ok(!latest.includes('PROJECT_B_MARKER'));
    assert.equal(await send('second', a, 'resume_two'), second);
    const moved = await send('first', b, 'fresh_session');
    assert.notEqual(moved, first);
    assert.deepEqual(bridge.ownedSessions('first'), [first, moved]);
    assert.deepEqual(bridge.ownedSessions('second'), [second]);
    assert.equal(bridge.sessionOf('second'), second);
  } finally { await bridge.close(); await worker.close(); }
});
