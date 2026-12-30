// What Strata keeps on the disk survives a kill, a held file and a damaged one, and nothing of it stops a chat or a start:
// state.json, sessions.json, requests.sqlite, the waiting archives, workspace.json and the session logs of the Harness and the chat library of a host that still stops.
import test from 'node:test';
import assert from 'node:assert/strict';
import { spawn, spawnSync } from 'node:child_process';
import fs from 'node:fs';
import { createServer } from 'node:http';
import { syncBuiltinESMExports } from 'node:module';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import { pathToFileURL } from 'node:url';
import { chatLifecycle } from '../server/agent/chat-lifecycle.mjs';
import { requestReceipts } from '../server/agent/request-receipts.mjs';
import { openSessionOwnership } from '../server/agent/session-ownership.mjs';
import { openChatStore } from '../server/chat-library.mjs';
import { askedFor, openBridge, skip, startScriptedWorker, until, wait, words } from './helpers/goals-rig.mjs';
import { removeFolder } from './helpers/stop-host.mjs';

const HOST = resolve(import.meta.dirname, '..'), json = file => JSON.parse(fs.readFileSync(file, 'utf8'));
const stacks = new WeakMap();
/** Undone after the test, the last one first: a folder goes when nothing in it is open any more. */
function after(t, undo) { let all = stacks.get(t); if (!all) { stacks.set(t, all = []); t.after(async () => { while (all.length) await all.pop()(); }); } all.push(undo); }
const folder = t => { const dir = fs.mkdtempSync(join(tmpdir(), 'strata-saved-')); after(t, () => removeFolder(dir)); return dir; };
/** The settings of a home, and a line of code that works with them in a process of its own. */
function settings(t) {
  const home = folder(t), file = join(home, 'data', 'state.json'), url = pathToFileURL(join(HOST, 'server/store.mjs')).href; fs.mkdirSync(join(home, 'data'));
  const run = code => spawnSync(process.execPath, ['--input-type=module', '-e', `import fs from 'node:fs'; import { syncBuiltinESMExports } from 'node:module'; ${code.replace('STORE', `const store = await import(${JSON.stringify(url)});`)}`],
    { encoding: 'utf8', windowsHide: true, timeout: 30_000, env: { ...process.env, STRATA_HOME: home, STRATA_MODELS_DIR: join(home, 'models') } });
  return { file, run };
}

test('the app is killed in the middle of a save: the next start has every setting', t => {
  const { file, run } = settings(t); fs.writeFileSync(file, JSON.stringify({ tasks: [{ id: 'every morning' }], skillEdits: { a: 'x'.repeat(4000) } }));
  run(`const write = fs.writeFileSync; fs.writeFileSync = (path, text, ...more) => { if (!String(path).includes('state.json')) return write(path, text, ...more); write(path, String(text).slice(0, 2000)); process.kill(process.pid, 'SIGKILL'); };
    syncBuiltinESMExports(); STORE store.update({ mark: 1 });`);
  const next = run('STORE store.update({ mark: 2 }); console.log(store.get().tasks?.[0].id);');
  assert.equal(next.stdout.trim(), 'every morning', next.stderr); assert.deepEqual([json(file).tasks.length, json(file).mark], [1, 2]);
});

test('settings that were cut in half are kept aside, and the next save does not write over them', t => {
  const { file, run } = settings(t), cut = '{"tasks":[{"id":"every morning"},{"id'; fs.writeFileSync(file, cut);
  const next = run('STORE store.update({ mark: 1 });'); assert.equal(next.status, 0, next.stderr); assert.equal(json(file).mark, 1);
  const kept = fs.readdirSync(join(file, '..')).filter(f => f.startsWith('state.json.damaged-')); assert.equal(kept.length, 1);
  assert.equal(fs.readFileSync(join(file, '..', kept[0]), 'utf8'), cut); assert.match(next.stderr, /state\.json could not be read/);
});

test('sessions.json is in use for two changes in a row and a start, or only touched: every chat goes on, a map of somebody else is still refused', t => {
  const root = folder(t), file = join(root, 'sessions.json'), add = id => owners.activate(id, owners.reserve(id, root, false), 'session-' + id), real = fs.renameSync;
  let owners = openSessionOwnership(root); after(t, () => owners.close());
  const rename = fn => { fs.renameSync = fn; syncBuiltinESMExports(); }; after(t, () => rename(real));
  add('a');
  rename((from, to) => { if (to === file) throw Object.assign(new Error('in use'), { code: 'EBUSY' }); return real(from, to); });
  add('b'); add('c'); assert.deepEqual(Object.keys(json(file)), ['a'], 'the file was really held');
  owners.close(); owners = openSessionOwnership(root); assert.deepEqual(['a', 'b', 'c'].map(id => owners.currentOwner('session-' + id)), ['a', 'b', 'c']);
  rename(real); add('d'); assert.deepEqual(Object.keys(json(file)), ['a', 'b', 'c', 'd']);
  fs.utimesSync(file, new Date(0), new Date(0)); assert.equal(owners.health().ok, true, 'a new time stamp is no new map'); add('e');
  fs.writeFileSync(file, JSON.stringify({ a: { sessionId: 'session-b' } })); assert.equal(owners.health().ok, false); assert.throws(() => add('f'), { code: 'AGENT_SESSION_RECOVERY' });
});

test('an empty requests.sqlite, left by a kill at the very first message, takes messages', t => {
  const root = folder(t); fs.writeFileSync(join(root, 'requests.sqlite'), '');
  const receipts = requestReceipts(root); after(t, () => receipts.close());
  assert.ok(receipts.reserve('a', 'one')); assert.equal(receipts.reserve('a', 'one'), null, 'and remembers them');
});

test('one archive that cannot be applied stops neither the start of the Harness nor the others, and is applied later', async t => {
  let held = ['bad', 'good']; const done = [];
  const agent = { sessionInventory: () => [], sessionOf: id => 's-' + id, ownedSessions: id => ['s-' + id], isRunning: () => false, pendingFor: () => [], archiveSession: async id => { if (held.includes(id)) throw Object.assign(new Error('in use'), { code: 'EBUSY' }); done.push(id); return true; } };
  const life = chatLifecycle({ dataDir: folderWith(t, 'agent'), agent, library: { deleted: () => false, has: () => true, summary: () => ({ archived: true }) }, discard() {}, log() {} }); after(t, () => life.close());
  for (const id of ['bad', 'good']) await life.transition(id, false, () => {});
  assert.equal(life.pendingCount(), 2); held = ['bad'];
  await life.connected(() => {});   // the start of the Harness waits for this and stops when it throws
  assert.deepEqual([done, life.pendingCount()], [['good'], 1]);
  held = []; await life.drain(); assert.deepEqual([done, life.pendingCount()], [['good', 'bad'], 0]);
});
const folderWith = (t, name) => { const dir = folder(t); fs.mkdirSync(join(dir, name)); return dir; };

test('a damaged workspace.json of the Harness is kept aside before it starts, and chats answer', { skip, timeout: 120_000 }, async t => {
  const dir = folder(t), storages = join(dir, 'agent', 'home', 'storages'), cut = '{"unparented":[{"id":"sess'; fs.mkdirSync(storages, { recursive: true }); fs.writeFileSync(join(storages, 'workspace.json'), cut);
  const worker = await startScriptedWorker({}), r = openBridge(worker, dir); after(t, async () => { await r.bridge.close(); await worker.close(); });
  const run = r.say('a', 'SCRIPT:echo here I am'); await run.done; assert.match(words(run.out), /^here I am/);
  const kept = fs.readdirSync(storages).filter(f => /^workspace\.json\..*damaged|^workspace\.json\.damaged/.test(f)); assert.equal(kept.length, 1); assert.equal(fs.readFileSync(join(storages, kept[0]), 'utf8'), cut);
});

test('session logs that end in zero bytes, as after a power cut, lock no chat: it goes on with what was said, and a paused goal is resumed', { skip, timeout: 120_000 }, async t => {
  const dir = folder(t), root = join(dir, 'agent'), worker = await startScriptedWorker({ chunkDelayMs: 5 }); after(t, () => worker.close()); let r = openBridge(worker, dir); after(t, () => r.bridge.close());
  await r.say('a', 'SCRIPT:echo one').done; const goal = r.say('g', '/goal Long work SCRIPT:firstslow z'); await until(() => askedFor(worker, 'Long work'), 'the goal'); await wait(300); await r.stop('g'); await goal.done; await r.bridge.close();
  const logs = fs.globSync('**/session.v4.jsonl*', { cwd: root }); assert.ok(logs.length >= 2); for (const log of logs) fs.appendFileSync(join(root, log), Buffer.alloc(4096));
  r = openBridge(worker, dir); const history = [{ id: 'm1', role: 'user', content: 'My dog is called FACT-REX.' }, { id: 'm2', role: 'assistant', content: 'one' }];
  const send = async message => { const out = []; await r.bridge.runTurn({ chatId: 'a', workspacePath: r.ws, mode: 'bypass', history, message, onFrame: f => out.push(f) }).catch(e => out.push({ type: 'thrown', message: e.message })); return words(out); };
  const first = await send('SCRIPT:echo two'); if (!/^two/.test(first)) { assert.match(first, /damaged. Send your message again/); assert.match(await send('SCRIPT:echo two'), /^two/); }
  assert.match(worker.requests.findLast(q => q.toolNames.length).raw, /FACT-REX/);
  for (let i = 0; i < 2 && (await r.bridge.goalState('g'))?.phase !== 'complete'; i++) await r.say('g', '/goal resume').done;
  assert.equal((await r.bridge.goalState('g'))?.phase, 'complete');
});

test('a host that is opened while the old one still stops waits for the chat library and then answers', { timeout: 90_000 }, async t => {
  const home = folder(t), data = join(home, 'data'); fs.mkdirSync(data); fs.mkdirSync(join(home, 'ws'));
  const old = await openChatStore({ dir: data }); let open = true; after(t, () => open && old.close());
  // The port of the old host is closed already. What stands there now is no Strata host; it counts how often the new one looks for one.
  let looks = 0; const probe = createServer((req, res) => { looks++; res.writeHead(404).end(); }); await new Promise(r => probe.listen(0, '127.0.0.1', r)); const { port } = probe.address();
  const child = spawn(process.execPath, [join(HOST, 'server', 'index.mjs')], { cwd: HOST, windowsHide: true, stdio: ['ignore', 'ignore', 'pipe'],
    env: { ...process.env, STRATA_HOME: home, STRATA_MODELS_DIR: join(home, 'models'), STRATA_PORT: String(port), STRATA_WORKSPACE: join(home, 'ws'), STRATA_REAL_ENGINE: '0', STRATA_COMPONENTS_DIR: join(home, 'components') } });
  let log = ''; child.stderr.on('data', d => { log += d; }); const gone = new Promise(r => child.once('exit', r));
  after(t, async () => { if (child.exitCode === null) { if (process.platform === 'win32') spawnSync('taskkill', ['/PID', String(child.pid), '/T', '/F'], { windowsHide: true }); else child.kill('SIGKILL'); await gone; } });
  await until(() => looks > 1 || child.exitCode !== null, 'the new host looks a second time', 60_000); assert.equal(child.exitCode, null, 'the new host gave up: ' + log);
  probe.closeAllConnections(); await new Promise(r => probe.close(r)); open = false; await old.close();
  await until(async () => { assert.equal(child.exitCode, null, log); return (await fetch(`http://127.0.0.1:${port}/api/workspaces`).catch(() => null))?.ok; }, 'it answers', 30_000);
});
