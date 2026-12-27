import test from 'node:test';
import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { DatabaseSync } from 'node:sqlite';
import { mkdtempSync, mkdirSync, readFileSync, readdirSync, rmSync, unlinkSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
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
  assert.deepEqual(bridge.ownedSessions('task:t1'), []);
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
  assert.deepEqual(p.bridge().sessionInventory().map(r => [r.chatId, r.state]), [['second', 'retired']]);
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
