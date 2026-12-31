// Small files of the host that are damaged, held by another program, or cannot be saved: nothing is lost, nothing is written over, the person is told.
// A folder in the place of a file (or of its temporary file) stands for a lock where the real one is not needed: reading and writing fail the same way.
import test from 'node:test';
import assert from 'node:assert/strict';
import { spawn, spawnSync } from 'node:child_process';
import { chmodSync, copyFileSync, existsSync, mkdirSync, mkdtempSync, readFileSync, readdirSync, rmSync, rmdirSync, statSync, utimesSync, writeFileSync } from 'node:fs';
import { createServer } from 'node:net';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import { DatabaseSync } from 'node:sqlite';
import { pathToFileURL } from 'node:url';
import { jsonFile, saveOrKeep, takeFileNotices } from '../server/atomic-file.mjs';
import { createChatFolders } from '../server/chat-files.mjs';
import { openChatStore } from '../server/chat-library.mjs';
import { createCognitiveMemoryStore } from '../server/cognitive-memory.mjs';
import { createModelProviders } from '../server/model-providers.mjs';
import { createUserRules, rulesBack, rulesFile } from '../server/user-rules.mjs';
import { createAgentBridge } from '../server/agent/agent-bridge.mjs';
import { chatLifecycle } from '../server/agent/chat-lifecycle.mjs';
import { requestReceipts } from '../server/agent/request-receipts.mjs';
import { openSessionOwnership } from '../server/agent/session-ownership.mjs';
import { createAgentTools } from '../server/agent/tools-settings.mjs';
import { openBridge, skip, startScriptedWorker, until as soon, words } from './helpers/goals-rig.mjs';
import { removeFolder } from './helpers/stop-host.mjs';

const HOST = resolve(import.meta.dirname, '..'), windows = process.platform === 'win32';
const wait = ms => new Promise(r => setTimeout(r, ms));
const until = async (fn, ms = 6000) => { for (const end = Date.now() + ms; Date.now() < end; await wait(50)) if (await fn()) return; assert.fail('it did not happen in time: ' + fn); };
const folder = t => { const dir = mkdtempSync(join(tmpdir(), 'strata-damaged-')); t.after(() => rmSync(dir, { recursive: true, force: true, maxRetries: 5 })); takeFileNotices(); return dir; };
const json = file => JSON.parse(readFileSync(file, 'utf8'));
const setAside = (dir, name) => readdirSync(dir).filter(f => f.startsWith(name + '.damaged-'));
/** Another program that opens the file without sharing it, or lets others only read it (a backup). The answer lets it go. */
async function hold(t, file, ms, share = 'None') {
  const p = spawn('powershell.exe', ['-NoProfile', '-Command', `$ErrorActionPreference='Stop'; $f=[IO.File]::Open('${file}','Open','Read','${share}'); 'held'; Start-Sleep -Milliseconds ${ms}; $f.Close()`], { windowsHide: true, stdio: ['ignore', 'pipe', 'ignore'] });
  const gone = new Promise(r => p.once('exit', r));
  t.after(() => p.kill()); await Promise.race([new Promise(r => p.stdout.once('data', r)), gone.then(() => assert.fail('it could not open ' + file))]);
  return async () => { p.kill(); await gone; };
}
/** Runs a line of code with the host's settings in a process of its own. */
const store = (home, code) => spawnSync(process.execPath, ['--input-type=module', '-e', `import * as store from ${JSON.stringify(pathToFileURL(join(HOST, 'server/store.mjs')).href)}; import * as fs from 'node:fs'; ${code}`],
  { encoding: 'utf8', windowsHide: true, timeout: 30_000, env: { ...process.env, STRATA_HOME: home, STRATA_MODELS_DIR: join(home, 'models') } });

test('a save that fails is told once, tried again with the newest content, and then written', async t => {
  const file = join(folder(t), 'state.json'); let value = 1;
  mkdirSync(file + '.new');
  assert.equal(saveOrKeep(file, () => String(value)), false);
  value = 2; assert.equal(saveOrKeep(file, () => String(value)), false);
  assert.deepEqual(takeFileNotices(), [{ kind: 'unsaved', file: 'state.json' }]);
  value = 3; rmdirSync(file + '.new');
  await until(() => existsSync(file));
  assert.equal(readFileSync(file, 'utf8'), '3');
});

test('a file that must be private is made and protected once, however long the lock lasts', async t => {
  const file = join(folder(t), 'keys.json'); let made = 0, value = 'one';
  mkdirSync(join(file, 'in the way'), { recursive: true });
  const save = () => saveOrKeep(file, () => value, { prepare() { made++; } });
  assert.equal(save(), false); await wait(4600); assert.equal(made, 1, 'the tries every 2 seconds only give it the name');
  value = 'two'; await until(() => made === 2);
  rmSync(file, { recursive: true }); await until(() => existsSync(file) && statSync(file).isFile());
  assert.equal(readFileSync(file, 'utf8'), 'two'); assert.equal(made, 2); assert.equal(existsSync(file + '.new'), false);
});

test('a temporary file that is taken away or half written is made again before it gets the name', async t => {
  const file = join(folder(t), 'state.json'), block = () => mkdirSync(join(file, 'in the way'), { recursive: true }), free = () => rmSync(file, { recursive: true });
  let value = 'one', broken = false;
  const save = () => saveOrKeep(file, () => value, { prepare(temp) { if (value === 'two') { broken = true; rmSync(temp); mkdirSync(temp); throw new Error('cut off here'); } } });
  block(); assert.equal(save(), false); rmSync(file + '.new'); free();
  await until(() => existsSync(file)); assert.equal(readFileSync(file, 'utf8'), 'one', 'a cleaner took it away');
  rmSync(file); block(); assert.equal(save(), false);
  value = 'two'; await until(() => broken);   // the next try fails, and what it leaves cannot be taken away
  value = 'one'; rmdirSync(file + '.new'); writeFileSync(file + '.new', 'tw'); free();
  await until(() => existsSync(file)); assert.equal(readFileSync(file, 'utf8'), 'one', 'never what a failed try left');
});

test('what waiting cannot mend is an error and not "saved"', t => {
  const directory = folder(t), file = join(directory, 'a.json'), rows = jsonFile(file, { empty: () => [], held: 'held', prepare() { throw new Error('no owner'); } });
  assert.throws(() => rows.set([1]), /no owner/);
  assert.deepEqual(rows.get(), []); assert.deepEqual(readdirSync(directory), []); assert.deepEqual(takeFileNotices(), []);
  if (!windows) return;
  const providers = createModelProviders({ directory }), root = process.env.SystemRoot, form = name => ({ kind: 'custom', name, baseUrl: 'http://127.0.0.1:9/v1', protocol: 'openai-chat', apiKey: 'sk-mine', models: [{ id: 'x' }] });
  providers.save(form('First'));
  process.env.SystemRoot = join(directory, 'no Windows here');
  try { assert.throws(() => providers.save(form('Second')), /Nothing was saved: Windows could not limit the file/); } finally { process.env.SystemRoot = root; }
  assert.deepEqual(providers.list().connections.map(c => c.name), ['First']); assert.equal(json(join(directory, 'model-providers.json')).length, 1);
  assert.deepEqual(takeFileNotices(), []);
});

test('a setting that could not be saved is written when the host ends', t => {
  const home = folder(t), block = JSON.stringify(join(home, 'data', 'state.json.new'));
  const r = store(home, `fs.mkdirSync(${block}); store.update({ mark: 'kept' }); fs.rmdirSync(${block}); process.exit(0);`);
  assert.equal(r.status, 0, r.stderr);
  assert.equal(json(join(home, 'data', 'state.json')).mark, 'kept');
});

test('the start waits for settings that another program holds', { skip: !windows && 'only Windows locks files' }, async t => {
  const home = folder(t), file = join(home, 'data', 'state.json'); mkdirSync(join(home, 'data')); writeFileSync(file, '{"mark":"mine"}');
  await hold(t, file, 4000);
  assert.equal(store(home, 'console.log(store.get().mark)').stdout.trim(), 'mine');
});

test('several held files are waited for 10 seconds together, not each', { skip: !windows && 'only Windows locks files' }, t => {
  const r = store(folder(t), `const { atStart } = await import(${JSON.stringify(pathToFileURL(join(HOST, 'server/atomic-file.mjs')).href)}); const spent = () => { const from = Date.now(); try { atStart(() => { throw Object.assign(Error(), { code: 'EBUSY' }); }); } catch {} return Date.now() - from; }; console.log(JSON.stringify([spent(), spent()]));`);
  const [first, second] = JSON.parse(r.stdout); assert.ok(first >= 9500, first); assert.ok(second < 5000, second);
});

test('settings that cannot be read stop the start with a sentence, and stay as they are', t => {
  const home = folder(t); mkdirSync(join(home, 'data', 'state.json'), { recursive: true });
  const r = store(home, 'console.log("started")');
  assert.equal(r.status, 1); assert.equal(r.stdout, '');
  assert.match(r.stderr, /Another program is using .*state\.json.*Nothing was changed\./); assert.doesNotMatch(r.stderr, /\n\s+at /);
});

const connection = { id: 'c1', kind: 'custom', name: 'Mine', baseUrl: 'http://127.0.0.1:9/v1', protocol: 'openai-chat', apiKey: 'sk-mine', models: [{ id: 'm', name: 'M' }] };
test('damaged model connections are set aside and do not stop the start', t => {
  for (const bad of ['[{"id":"c1","apiK', '{"a":1}', '[null]']) {
    const directory = folder(t), file = join(directory, 'model-providers.json'); writeFileSync(file, bad);
    const providers = createModelProviders({ directory });
    assert.deepEqual(providers.list().connections, []);
    const [kept] = setAside(directory, 'model-providers.json'); assert.equal(readFileSync(join(directory, kept), 'utf8'), bad);
    assert.deepEqual(takeFileNotices(), [{ kind: 'damaged', file: 'model-providers.json', kept }]);
  }
});

test('model connections that are held at the start are read later, and nothing is saved over them before', async t => {
  const directory = folder(t), file = join(directory, 'model-providers.json'), seen = []; mkdirSync(file);
  const providers = createModelProviders({ directory, changed: value => seen.push(value.connections.map(c => c.name)) });
  assert.deepEqual(providers.list().connections, []);
  assert.deepEqual(takeFileNotices(), [{ kind: 'held', file: 'model-providers.json' }]);
  for (const act of [() => providers.save({ kind: 'custom', name: 'New', baseUrl: 'http://127.0.0.1:9/v1', protocol: 'openai-chat', models: [{ id: 'x' }] }), () => providers.remove('c1'), () => providers.resolve({ connectionId: 'c1', modelId: 'm' })])
    assert.throws(act, e => e.code === 'file-held' && /Another program is using the file with your model connections/.test(e.message));
  rmdirSync(file); writeFileSync(file, JSON.stringify([connection]));
  await until(() => seen.length);
  assert.deepEqual(seen, [['Mine']]); assert.equal(providers.resolve({ connectionId: 'c1', modelId: 'm' }).connection.apiKey, 'sk-mine');
});

test('while the table of chat folders is held no chat gets the default folder, and no other folder is lost', t => {
  const dir = folder(t), file = join(dir, 'chat-folders.json'), mine = join(dir, 'mine'), other = join(dir, 'other'); mkdirSync(mine); mkdirSync(other); mkdirSync(file);
  const folders = createChatFolders({ file });
  for (const act of [() => folders.info('a'), () => folders.get('a'), () => folders.set('b', other), () => folders.clear('a')]) assert.throws(act, { code: 'file-held' });
  rmdirSync(file); writeFileSync(file, JSON.stringify({ a: mine }));
  assert.equal(folders.info('a').path, mine);
  folders.set('b', other);
  assert.deepEqual(json(file), { a: mine, b: other });
});

test('a damaged table of chat folders is set aside before the next choice is saved', t => {
  const dir = folder(t), file = join(dir, 'chat-folders.json'); writeFileSync(file, '{"a":"C:\\\\mi');
  createChatFolders({ file }).set('b', dir);
  assert.deepEqual(json(file), { b: dir }); assert.equal(setAside(dir, 'chat-folders.json').length, 1);
  writeFileSync(file, '\uFEFF' + JSON.stringify({ c: dir })); takeFileNotices();
  assert.equal(createChatFolders({ file }).info('c').path, dir, 'a byte order mark is no damage'); assert.deepEqual(takeFileNotices(), []); assert.equal(setAside(dir, 'chat-folders.json').length, 1);
});

test('rules that are held right now are not shown as empty, and nothing is saved over them', t => {
  const data = folder(t), file = rulesFile(data), rules = createUserRules({ file }), held = e => e.status === 503 && /Another program is using the file with your rules/.test(e.message);
  const saved = rules.write('RULE-ONE', rules.read().revision);
  rmSync(file); mkdirSync(file);
  assert.throws(() => rules.read(), held); assert.throws(() => rules.write('RULE-TWO', saved.revision), held);
  assert.match(rules.promptBlock(), /RULE-ONE/, 'a chat goes on with the rules as last read');
  assert.throws(() => createUserRules({ file }).promptBlock(), held, 'never read: the chat is not answered as if there were none');
  rmdirSync(file); writeFileSync(file, 'RULE-ONE\nRULE-TWO');
  assert.equal(rules.read().text, 'RULE-ONE\nRULE-TWO');
});

test('the assistant keeps the rules it read last while their file is held', async t => {
  const home = folder(t), file = join(home, 'person-rules.md'), before = process.env.DSH_HOME; t.after(() => { if (before === undefined) delete process.env.DSH_HOME; else process.env.DSH_HOME = before; });
  process.env.DSH_HOME = home; writeFileSync(file, 'RULE-ONE');
  let rules; (await import('../server/agent/plugins/strata-rules.mjs')).apply({ systemPrompt: { variable: (name, read) => { rules = read; } }, on() {} });
  assert.match(rules(), /RULE-ONE/);
  rmSync(file); mkdirSync(file); assert.match(rules(), /RULE-ONE/);
  rmdirSync(file); assert.equal(rules(), '', 'taken away is not held');
  mkdirSync(file); (await import('../server/agent/plugins/strata-rules.mjs')).apply({ systemPrompt: { variable: (name, read) => { rules = read; } }, on() {} });
  assert.throws(rules, /Another program is using the file with your rules/, 'never read: no answer as if there were none');
  // The first start after 0.2.1: the rules still have their old name. The Harness reads them itself, but leaves them out without a word while they are held.
  rmdirSync(file); const old = join(home, 'AGENTS.md'); mkdirSync(old); assert.throws(rules, /Another program is using the file with your rules/);
  rmdirSync(old); writeFileSync(old, 'RULE-OLD'); assert.equal(rules(), '', 'the Harness gives them');
  rmSync(old); mkdirSync(old); assert.throws(rules, /Another program is using the file with your rules/, 'held later: a new chat would not get them');
});

test('rules of 0.2.1 that cannot be moved at the start count under their old name, and the next start moves them', { skip: !windows && 'only Windows locks files' }, async t => {
  const data = folder(t), old = join(data, 'agent', 'home', 'AGENTS.md'), now = join(data, 'agent', 'home', 'person-rules.md'); mkdirSync(join(data, 'agent', 'home'), { recursive: true });
  writeFileSync(old, 'RULE-ONE'); const free = await hold(t, old, 60_000, 'Read'), rules = createUserRules({ file: rulesFile(data) });
  assert.equal(rules.file, old); assert.match(rules.promptBlock(), /RULE-ONE/);
  await free(); rules.write('RULE-TWO', rules.read().revision); assert.equal(existsSync(now), false, 'two files would hold different rules');
  assert.equal(createUserRules({ file: rulesFile(data) }).read().text, 'RULE-TWO'); assert.deepEqual(readdirSync(join(data, 'agent', 'home')), ['person-rules.md']);
});

test('the rules go back to 0.2.1 and come forward again; the newer ones count, the others are kept and the person is told', t => {
  const data = folder(t), home = join(data, 'agent', 'home'), now = join(home, 'person-rules.md'), old = join(home, 'AGENTS.md'); mkdirSync(home, { recursive: true });
  const at = (file, seconds) => { const d = new Date(Date.now() + seconds * 1000); utimesSync(file, d, d); }, shown = () => createUserRules({ file: rulesFile(data) }).read().text;
  writeFileSync(now, 'ONE'); at(now, -100);
  rulesBack(data); assert.equal(readFileSync(old, 'utf8'), 'ONE'); assert.equal(readFileSync(now, 'utf8'), 'ONE');
  assert.equal(shown(), 'ONE'); assert.deepEqual(readdirSync(home), ['person-rules.md'], 'nothing was changed there: nothing to keep'); assert.deepEqual(takeFileNotices(), []); rulesBack(data);
  writeFileSync(old, 'ONE, and written in 0.2.1');
  assert.equal(shown(), 'ONE, and written in 0.2.1');
  assert.equal(existsSync(old), false, 'the Harness would read them a second time'); assert.equal(readFileSync(now + '.before', 'utf8'), 'ONE');
  assert.deepEqual(takeFileNotices(), [{ kind: 'rules', file: 'person-rules.md', kept: now + '.before' }]);
  writeFileSync(old, 'older words'); at(old, -500);
  assert.equal(shown(), 'ONE, and written in 0.2.1'); assert.equal(existsSync(old), false); assert.equal(readFileSync(old + '.before', 'utf8'), 'older words');
  assert.deepEqual(takeFileNotices(), [{ kind: 'rules', file: 'person-rules.md', kept: old + '.before' }]);
  writeFileSync(old, ''); at(old, 500); assert.equal(shown(), '', 'the second visit: emptied there');
  const [{ kept }] = takeFileNotices(); assert.notEqual(kept, now + '.before'); assert.equal(readFileSync(kept, 'utf8'), 'ONE, and written in 0.2.1'); assert.equal(readFileSync(now + '.before', 'utf8'), 'ONE', 'the first ones are still there');
  writeFileSync(old, 'written again'); at(old, 900); assert.equal(shown(), 'written again'); assert.deepEqual(takeFileNotices(), [], 'empty rules are no version to tell about');
});

test('rules full of zeros are set aside and told, not given to the model; the copy for 0.2.1 takes their place when there is one', t => {
  const data = folder(t), home = join(data, 'agent', 'home'), now = join(home, 'person-rules.md'); mkdirSync(home, { recursive: true });
  const start = () => createUserRules({ file: rulesFile(data) }).promptBlock();
  writeFileSync(now, Buffer.alloc(40)); assert.equal(start(), '');
  const told = () => takeFileNotices().map(n => [n.kind, n.file, n.rest]); assert.deepEqual(told(), [['damaged', 'person-rules.md', undefined]]); assert.equal(setAside(home, 'person-rules.md').length, 1);
  writeFileSync(now, 'RULE-ONE'); rulesBack(data); writeFileSync(now, Buffer.concat([Buffer.from('RULE'), Buffer.alloc(4)]));
  assert.match(start(), /RULE-ONE/); assert.deepEqual(told(), [['damaged', 'person-rules.md', 'copy']], 'all rules count, so the page may not call them missing'); assert.equal(existsSync(join(home, 'AGENTS.md')), false);
  rulesBack(data); writeFileSync(join(home, 'AGENTS.md'), Buffer.alloc(9)); assert.match(start(), /RULE-ONE/); assert.deepEqual(told(), [['damaged', 'AGENTS.md', 'copy']]);
  for (const f of ['person-rules.md', 'AGENTS.md']) writeFileSync(join(home, f), Buffer.alloc(9)); assert.equal(start(), ''); assert.deepEqual(told(), [['damaged', 'person-rules.md', undefined], ['damaged', 'AGENTS.md', undefined]]);
});

test('damaged request receipts are set aside; those that can still be read still stop a second sending', t => {
  const root = folder(t), file = join(root, 'requests.sqlite'), first = requestReceipts(root);
  for (let i = 0; i < 600; i++) first.reserve('chat' + String(i).padStart(4, '0'), 'request-with-a-long-name-' + i);
  first.close();
  const whole = readFileSync(file); writeFileSync(file, whole.subarray(0, whole.length >> 1));
  const cut = requestReceipts(root, () => {});
  try {
    assert.ok(cut.reserve('new', 'one')); assert.equal(cut.reserve('new', 'one'), null);
    assert.equal(cut.reserve('chat0000', 'request-with-a-long-name-0'), null, 'this message was sent before the damage');
  } finally { cut.close(); }
  assert.deepEqual(takeFileNotices().map(n => [n.kind, n.file, n.rest]), [['damaged', 'requests.sqlite', 'part']]);
  writeFileSync(file, 'not a database at all, but long enough to have a header'.repeat(9));
  const none = requestReceipts(root, () => {}); try { assert.ok(none.reserve('new', 'one')); } finally { none.close(); }
  assert.equal(setAside(root, 'requests.sqlite').filter(f => !/-(wal|shm)$/.test(f)).length, 2);
  const db = new DatabaseSync(file); try { assert.equal(db.prepare('SELECT count(*) n FROM requests').get().n, 1); } finally { db.close(); }
});

test('receipts that stood only in the -wal of a killed host are still known after damage of the main file', t => {
  const root = folder(t), next = folder(t), file = join(root, 'requests.sqlite');
  let db = requestReceipts(root); for (let i = 0; i < 300; i++) db.reserve('old' + i, 'request-with-a-long-name'); db.close();
  db = requestReceipts(root); db.reserve('late', 'one');
  const main = readFileSync(file), wal = readFileSync(file + '-wal'); db.close();
  writeFileSync(join(next, 'requests.sqlite'), main.subarray(0, main.length >> 1)); writeFileSync(join(next, 'requests.sqlite-wal'), wal);
  const cut = requestReceipts(next, () => {});
  try { assert.ok(cut.reserve('zz', 'one'), 'its place is in the part that is gone'); assert.ok(setAside(next, 'requests.sqlite').length); assert.equal(cut.reserve('late', 'one'), null); } finally { cut.close(); }
});

test('request receipts that another program holds are named, and the message is taken when they are free', { skip: !windows && 'only Windows locks files' }, async t => {
  const dir = folder(t), root = join(dir, 'agent'), file = join(root, 'requests.sqlite'); mkdirSync(root);
  const first = requestReceipts(root); first.reserve('a', 'one'); first.close();
  const agent = createAgentBridge({ dataDir: dir, localInstances: () => [], connections: () => [] });
  try {
    await hold(t, file, 6000);
    assert.throws(() => agent.reserveRequest('a', 'two'), e => e.code === 'file-held' && /Another program is using the file that remembers which messages were sent/.test(e.message));
    await until(() => { try { return agent.reserveRequest('a', 'two'); } catch (e) { assert.equal(e.code, 'file-held'); return false; } }, 20_000);
    assert.throws(() => agent.reserveRequest('b', 'three') && agent.reserveRequest('b', 'three'), { code: 'turn-active' });
  } finally { await agent.close(); }
});

test('a copy program that lets others only read the request receipts is waited for, then named; damaged ones that are held are named too', { skip: !windows && 'only Windows locks files' }, async t => {
  const HELD = { code: 'file-held', message: /^Another program is using the file that remembers which messages were sent/ };
  for (const part of ['', '-wal', '-shm']) {
    const root = folder(t), next = folder(t), file = join(next, 'requests.sqlite'), first = requestReceipts(root); first.reserve('a', 'one');
    for (const p of ['', '-wal', '-shm']) copyFileSync(join(root, 'requests.sqlite' + p), file + p);   // as a killed host leaves them
    first.close();
    const free = await hold(t, file + part, 60_000, 'Read'), from = Date.now(), db = requestReceipts(next);
    try {
      assert.throws(() => db.reserve('a', 'two'), HELD, 'held: ' + part); assert.ok(Date.now() - from >= 1900, 'it is waited for');
      await free(); assert.ok(db.reserve('a', 'two')); assert.equal(db.reserve('a', 'one'), null);
      if (part) continue;
      db.close(); await hold(t, file, 700, 'Read'); assert.ok(db.reserve('a', 'three'), 'let go in time: nobody hears of it');
      db.close(); writeFileSync(file, readFileSync(file).fill(7, 0, 4096)); takeFileNotices();
      const again = await hold(t, file, 60_000, 'ReadWrite'); assert.throws(() => db.reserve('a', 'four'), HELD); assert.deepEqual(takeFileNotices(), []);
      await again(); assert.ok(db.reserve('a', 'four')); assert.equal(takeFileNotices()[0].kind, 'damaged');
    } finally { db.close(); }
  }
  const root = folder(t), file = join(root, 'requests.sqlite'), db = requestReceipts(root); db.reserve('a', 'one'); db.close(); chmodSync(file, 0o444);
  try { assert.throws(() => requestReceipts(root).reserve('a', 'two'), /Invalid request storage/, 'write protected: no other program is to blame'); } finally { chmodSync(file, 0o600); }
});

test('request receipts that were taken between the look and the opening are named, and the next message opens them anew', { skip: !windows && 'only Windows locks files' }, t => {
  for (const code of [8, 14]) {   // SQLite could open them for reading only, or not at all: that connection stays so for its whole life
    const db = requestReceipts(folder(t)), bad = new WeakSet(), prepare = DatabaseSync.prototype.prepare; let first = true; db.reserve('a', 'one'); db.close();
    DatabaseSync.prototype.prepare = function (sql) { if (first) { first = false; bad.add(this); } if (bad.has(this)) throw Object.assign(new Error('attempt to write a readonly database'), { errcode: code }); return prepare.call(this, sql); };
    try { assert.throws(() => db.reserve('a', 'two'), { code: 'file-held' }); assert.ok(db.reserve('a', 'two')); assert.equal(db.reserve('a', 'one'), null); } finally { DatabaseSync.prototype.prepare = prepare; db.close(); }
  }
  const db = requestReceipts(folder(t)), prepare = DatabaseSync.prototype.prepare; db.reserve('a', 'one'); let bad = null;
  DatabaseSync.prototype.prepare = function (sql) { bad ??= this; if (bad === this) throw Object.assign(new Error('attempt to write a readonly database'), { errcode: 8 }); return prepare.call(this, sql); };
  try { assert.throws(() => db.reserve('a', 'two'), { code: 'file-held' }); assert.ok(db.reserve('a', 'two'), 'the connection that was open is given up'); } finally { DatabaseSync.prototype.prepare = prepare; db.close(); }
});

test('a session map that stays in use is written into the log once', { skip: !windows && 'only Windows locks files' }, async t => {
  const root = folder(t), log = [], owners = openSessionOwnership(root, line => log.push(line));
  try {
  const chat = id => owners.activate(id, owners.reserve(id, root, false), 'session-' + id);
  chat('a'); await hold(t, join(root, 'sessions.json'), 5000);
  chat('b'); for (let i = 0; i < 4; i++) owners.health(); chat('c');
  assert.equal(log.filter(l => /in use by another program/.test(l)).length, 1, log.join('\n'));
  await until(() => { owners.health(); try { return Object.keys(json(join(root, 'sessions.json'))).length === 3; } catch { return false; /* still held */ } }, 12_000);
  } finally { owners.close(); }
});

test('a session map that another program holds at the start does not stop the chats for good', { skip: !windows && 'only Windows locks files' }, async t => {
  const root = folder(t), log = []; let owners = openSessionOwnership(root);
  owners.activate('a', owners.reserve('a', root, false), 'session-a'); owners.close();
  const free = await hold(t, join(root, 'sessions.json'), 60_000); owners = openSessionOwnership(root, line => log.push(line));
  try {
    for (let i = 0; i < 3; i++) assert.throws(owners.ready, /Another program is using the file that remembers which chat owns which session/); assert.equal(log.length, 1, 'said once: ' + log);
    await free(); assert.deepEqual(owners.owned('a'), ['session-a']);
  } finally { owners.close(); }
});

test('the file with the own tools stops neither the start nor the change of a tool, and is written later', async t => {
  const dir = folder(t), file = join(dir, 'agent', 'custom-tools.json'); let saved = {}; mkdirSync(join(file, 'in the way'), { recursive: true });
  const tools = createAgentTools({ read: () => saved, write: v => { saved = v; }, dataDir: dir }); tools.ensureFile();
  assert.deepEqual(takeFileNotices(), [{ kind: 'unsaved', file: 'custom-tools.json' }]);
  assert.equal(tools.addCustom({ kind: 'instructions', name: 'Notes', about: 'How notes are written', instructions: 'Short.' }).custom.length, 1);
  rmSync(file, { recursive: true }); await until(() => existsSync(file)); assert.equal(json(file).instructions.notes.text, 'Short.');
});

const WORDS = ['harbour', 'violin', 'glacier', 'pepper', 'lantern', 'compass', 'orchard', 'saddle', 'thunder', 'velvet', 'walnut', 'zeppelin'];
test('damaged notes of the memory: what can still be read goes on, a damaged search table costs no note, and a new note can be kept', t => {
  const dir = folder(t), file = join(dir, 'memory', 'cognitive.db'), note = w => ({ title: w, content: `About the ${w}: ${w.repeat(3)}`, scope: 'global', source: 'user' });
  let memory = createCognitiveMemoryStore({ dataDir: dir }); for (const w of WORDS) memory.remember(note(w)); memory.close();
  const whole = readFileSync(file), db = new DatabaseSync(file), pages = db.prepare("SELECT rootpage p FROM sqlite_schema WHERE name LIKE 'memories_fts_%' AND rootpage>0 ORDER BY name='memories_fts_config'").all().map(r => r.p); db.close();
  const kinds = { cut: whole.subarray(0, whole.length >> 1), zero: Buffer.alloc(whole.length), version: Buffer.from(whole).fill(0, pages.at(-1) * 4096 - 40, pages.at(-1) * 4096) };   // the last: "invalid fts5 file format"
  assert.equal(pages.length, 5); for (const p of pages) kinds['search ' + p] = Buffer.from(whole).fill(0, (p - 1) * 4096, p * 4096);
  for (const [name, bad] of Object.entries(kinds)) {
    writeFileSync(file, bad); memory = createCognitiveMemoryStore({ dataDir: dir });
    try {
      memory.remember(note('new')); const left = memory.list().map(m => m.title);
      if (name === 'zero') assert.deepEqual(left, ['new']);
      if (!['zero', 'cut'].includes(name)) { assert.deepEqual(left.sort(), ['new', ...WORDS].sort(), name); assert.equal(memory.recall({ query: 'glacier' })[0].title, 'glacier'); }
    } finally { memory.close(); }
    const told = takeFileNotices(); assert.equal(told[0]?.kind, 'damaged', name); assert.equal(readFileSync(join(dir, 'memory', told[0].kept)).length, bad.length);
  }
});

/** The clean-up list without a Harness. `stuck`: the log cannot be removed yet, so the deletion waits. */
function cleaner(dir, gone, { stuck = false } = {}) {
  const removed = [], owned = id => gone.get(id) ?? ['log-' + id];
  const agent = { isRunning: () => false, pendingFor: () => [], sessionOf: () => null, ownedSessions: owned, sessionOwner: id => id.slice(4), whenOffline: async work => { await work(); return true; }, harnessDir: () => dir, purgeReceipts() {}, releaseSessions: id => { gone.set(id, []); return true; } };
  const life = chatLifecycle({ dataDir: dir, agent, library: { deleted: id => gone.has(id), has: () => false, summary: () => null }, discard() {}, log() {}, maintain: async (_, __, ids) => { if (stuck) throw new Error('in use'); removed.push(...ids); } });
  return { life, removed, delete: id => life.transition(id, true, () => { gone.set(id, ['log-' + id]); return 'gone'; }, true) };
}
test('a damaged clean-up list stops neither the chats nor a deletion, and what can still be read of it is cleaned up', async t => {
  const dir = folder(t), file = join(dir, 'agent', 'lifecycle.sqlite'), gone = new Map(); mkdirSync(join(dir, 'agent'));
  const first = cleaner(dir, gone, { stuck: true }); await first.delete('early'); await first.life.close(); assert.deepEqual(gone.get('early'), ['log-early']);
  const whole = readFileSync(file), kinds = { zero: Buffer.alloc(whole.length), text: Buffer.from('[1,"x",null]'.repeat(20)), cut: whole.subarray(0, whole.length >> 1), index: Buffer.from(whole).fill(0, 8192) };
  for (const [name, bad] of Object.entries(kinds)) {
    writeFileSync(file, bad); gone.clear(); gone.set('early', ['log-early']); takeFileNotices();
    const next = cleaner(dir, gone);
    try {
      await next.life.connected(() => {}); assert.equal(await next.delete('later'), 'gone', name); await next.life.drain();
      assert.deepEqual(next.removed.sort(), name === 'index' ? ['log-early', 'log-later'] : ['log-later'], name); assert.equal(next.life.pendingCount(), 0);
    } finally { await next.life.close(); }
    assert.deepEqual(takeFileNotices().map(n => n.kind + ' ' + n.file), ['damaged lifecycle.sqlite'], name);
  }
});

test('a copy program lets others only read the chats, the notes or the clean-up list while Strata opens them: it is waited for, then named, and they are saved again without a new start', { skip: !windows && 'only Windows locks files' }, async t => {
  const dir = folder(t), gone = new Map(), HELD = /Another program is using a file that Strata must write\. /; mkdirSync(join(dir, 'agent'));
  const chat = id => ['save', [id, JSON.stringify({ id, title: id, createdAt: '2026-01-01T00:00:00.000Z', messages: [{ id: 'u', role: 'user', content: 'x' }] }), { baseRev: 0 }]], save = (store, id) => store[chat(id)[0]](...chat(id)[1]);
  let chats = await openChatStore({ dir, privateDir() {} }); await save(chats, 's_one'); await chats.close();
  let memory = createCognitiveMemoryStore({ dataDir: dir }); memory.remember({ title: 'one', content: 'the harbour', scope: 'global', source: 'user' }); memory.close();
  let list = cleaner(dir, gone); await list.delete('one'); await list.life.close();
  const files = ['history/library.sqlite', 'memory/cognitive.db', 'agent/lifecycle.sqlite'].map(f => join(dir, f));
  let free = await Promise.all(files.map(f => hold(t, f, 60_000, 'Read')));
  await assert.rejects(openChatStore({ dir, privateDir() {} }), { code: 'EBUSY', message: HELD }, 'the host asks again (openLibrary)');
  memory = createCognitiveMemoryStore({ dataDir: dir }); assert.throws(() => memory.remember({ title: 'two', content: 'the violin', scope: 'global', source: 'user' }), HELD);
  list = cleaner(dir, gone); await list.life.connected(() => {}); const from = Date.now(); assert.equal(list.life.pendingCount(), null); assert.ok(Date.now() - from < 500, 'the state of the agent is asked often: no waiting'); await assert.rejects(list.delete('two'), HELD);
  await Promise.all(free.map(f => f())); free = await hold(t, files[0], 500, 'Read');
  chats = await openChatStore({ dir, privateDir() {} });
  try { await save(chats, 's_two'); assert.equal(chats.list().chats.length, 2); assert.equal(memory.remember({ title: 'two', content: 'the violin', scope: 'global', source: 'user' }).action, 'created'); assert.equal(await list.delete('two'), 'gone'); }
  finally { await chats.close(); memory.close(); await list.life.close(); await free(); }
});

test('a program that has the lock file or the marker of the chats for itself in the moment of the start is waited for, then named', { skip: !windows && 'only Windows locks files' }, async t => {
  const dir = folder(t), open = () => openChatStore({ dir, privateDir() {} }); await (await open()).close();
  for (const name of ['owner.sqlite', 'active']) {
    const file = join(dir, 'history', name), was = readFileSync(file); let free = await hold(t, file, 60_000);
    await assert.rejects(open(), { code: 'EBUSY', message: /Another program is using a file that Strata must write\. / }, name); await free();
    free = await hold(t, file, 500); await (await open()).close(); await free(); assert.deepEqual(readFileSync(file), was, name);
  }
});

test('damaged files of the Harness are set aside before it starts, and the chat goes on with its memory', { skip, timeout: 170_000 }, async t => {
  const dir = mkdtempSync(join(tmpdir(), 'strata-damaged-harness-')), worker = await startScriptedWorker({}), files = ['.credentials.yaml', 'profiles/web/package.json'].map(f => join(dir, 'agent', 'home', f));
  let r = openBridge(worker, dir); t.after(async () => { await r.bridge.close(); await worker.close(); await removeFolder(dir); });
  const say = async line => { const x = r.say('a', line); await x.done; assert.deepEqual(x.out.filter(f => f.type === 'error').map(f => f.message), [], line); };
  await say('SCRIPT:echo FACT-ONE'); await r.bridge.close(); takeFileNotices(); const whole = files.map(f => readFileSync(f));
  r = openBridge(worker, dir); await say('SCRIPT:echo two'); await r.bridge.close(); assert.deepEqual(takeFileNotices(), [], 'good files stay'); assert.deepEqual(files.map(f => readFileSync(f)), whole);
  writeFileSync(files[0], 'OLD_LAYOUT: a-key\n'); r = openBridge(worker, dir); await say('SCRIPT:echo old'); await r.bridge.close(); assert.deepEqual(takeFileNotices(), [], 'the Harness itself reads an older layout'); assert.match(readFileSync(files[0], 'utf8'), /OLD_LAYOUT: a-key/);
  for (const damage of [b => Buffer.alloc(b.length), b => b.subarray(0, b.length >> 1), () => Buffer.from('{"a":[1,"x"],"version":99}')]) {
    files.forEach((f, i) => writeFileSync(f, damage(whole[i])));
    r = openBridge(worker, dir); await say('SCRIPT:echo again'); assert.match(worker.requests.at(-1).raw, /FACT-ONE/); await r.bridge.close();
    assert.deepEqual(takeFileNotices().map(n => n.kind + ' ' + n.file).sort(), ['damaged .credentials.yaml', 'damaged package.json']);
  }
});

test('a removed goal stays removed when its file cannot be written, and the page hears the saved goal', async t => {
  const dir = folder(t), root = join(dir, 'agent'), file = join(root, 'goals.json'), told = []; mkdirSync(root);
  writeFileSync(file, JSON.stringify([{ chatId: 'a', steps: [], request: { id: 'g', objective: 'Build it', phase: 'paused' } }, { chatId: 'b', steps: [], request: { id: 'h', objective: 'Other', phase: 'paused' } }]));
  const agent = createAgentBridge({ dataDir: dir, localInstances: () => [], connections: () => [], onGoal: (chat, goal) => told.push([chat, goal]) });
  try {
    mkdirSync(file + '.new');
    assert.deepEqual(await agent.goalControl({ chatId: 'a', action: 'clear' }), { goal: null });
    assert.equal(await agent.goalState('a'), null); assert.deepEqual(told, [['a', null]]);
    assert.deepEqual(takeFileNotices(), [{ kind: 'unsaved', file: 'goals.json' }]);
    rmdirSync(file + '.new');
    await until(() => json(file).length === 1); assert.equal(json(file)[0].chatId, 'b');
  } finally { await agent.close(); }
});

test('goals that are held at the start are not "no goal", and are there as soon as the file is free', async t => {
  const dir = folder(t), file = join(dir, 'agent', 'goals.json'); mkdirSync(file, { recursive: true });
  const agent = createAgentBridge({ dataDir: dir, localInstances: () => [], connections: () => [] });
  try {
    await assert.rejects(agent.goalControl({ chatId: 'a', action: 'clear' }), /Another program is using the file with your goals/);
    rmdirSync(file); writeFileSync(file, JSON.stringify([{ chatId: 'a', steps: [], request: { id: 'g', objective: 'Build it', phase: 'paused' } }]));
    await until(async () => (await agent.goalState('a'))?.id === 'g');
  } finally { await agent.close(); }
});

test('the assistant does not answer without rules it could not read, and no goal is called gone or missing while the file of the goals is held', { skip, timeout: 170_000 }, async t => {
  const dir = mkdtempSync(join(tmpdir(), 'strata-damaged-goals-')), goals = join(dir, 'agent', 'goals.json'), rules = join(dir, 'agent', 'home', 'person-rules.md'); mkdirSync(goals, { recursive: true }); mkdirSync(rules, { recursive: true });
  const worker = await startScriptedWorker({}), told = [], r = openBridge(worker, dir, { onGoal: (chat, goal) => told.push([chat, goal?.phase ?? null]) }), b = r.bridge;
  t.after(async () => { await b.close(); await worker.close(); await removeFolder(dir); });
  const say = async (chat, line) => { const x = r.say(chat, line); await x.done; return words(x.out); }, HELD = 'Another program is using the file with your goals. Wait a moment, then try again.';
  const paused = r.say('g', '/goal SCRIPT:goalstep gamma'), silent = r.say('r', 'SCRIPT:echo hello'); await silent.done;
  assert.match(silent.out.find(f => f.type === 'error')?.message ?? JSON.stringify(silent.out.slice(-2)), /^Another program is using the file with your rules\. Wait a moment, then try again\.$/); assert.equal(worker.requests.length, 0, 'no model saw the message');
  for (const line of ['/goal', '/goal clear', '/goal pause', '/goal resume']) assert.equal(await say('d', line), HELD, line);
  await paused.done; assert.equal(worker.requests.length, 0); const why = paused.out.at(-1), waits = paused.out.filter(f => f.code === 'retrying').map(f => f.text);
  assert.equal(why.message, 'Another program is using the file with your rules, so I paused the goal. Type /goal resume to go on.'); assert.equal(why.key, why.message); assert.ok(waits.length);
  assert.ok(waits.every(k => k === 'Another program is using the file with your rules. Trying again…'), String(waits)); assert.doesNotMatch(JSON.stringify(paused.out), /model server/);
  rmdirSync(rules); writeFileSync(rules, 'RULE-ONE');
  await say('r', 'SCRIPT:echo hello'); assert.ok(worker.requests.length && worker.requests.every(q => q.raw.includes('RULE-ONE')));

  const run = r.say('a', '/goal SCRIPT:firstslow alpha build it'); await soon(() => run.out.some(f => f.type === 'delta'), 'the goal runs');
  assert.equal((await b.goalControl({ chatId: 'a', action: 'pause' })).goal?.phase, 'paused', 'the bar stays'); await r.stop('a'); await run.done;
  for (const action of ['clear', 'complete']) await assert.rejects(b.goalControl({ chatId: 'a', action }), { message: HELD }, action);
  assert.equal((await b.goalState('a')).phase, 'paused'); await assert.rejects(b.goalControl({ chatId: 'a', action: 'pause', goalId: 'of another window' }), { code: 'goal-changed' }, 'what waits in memory is known');
  assert.equal(await say('a', '/goal clear'), HELD);

  told.length = 0; rmdirSync(goals); writeFileSync(goals, JSON.stringify([{ chatId: 'd', steps: [], request: { id: 'g', objective: 'Build it', phase: 'active' } }]));
  await soon(() => told.some(x => x[0] === 'd') && told.some(x => x[0] === 'a'), 'an open page hears of them');
  assert.deepEqual(told.map(x => x.join(' ')).sort(), ['a paused', 'd paused', 'g paused']); assert.deepEqual(json(goals).map(g => g.chatId).sort(), ['a', 'd', 'g'], 'what changed meanwhile is saved');
  assert.deepEqual(await b.goalControl({ chatId: 'a', action: 'clear' }), { goal: null }); assert.equal(await b.goalState('a'), null);
  assert.deepEqual(json(goals).map(g => g.chatId).sort(), ['d', 'g']);

  // Another program writes into the request receipts between the claim and the sending: the sentence names it, and no model saw the message.
  const seen = worker.requests.length, out = []; b.reserveRequest('q', 'first').finishCommand('cancelled');
  const other = new DatabaseSync(join(dir, 'agent', 'requests.sqlite')), admission = b.reserveRequest('q', 'one'); other.exec('BEGIN IMMEDIATE');
  try { await b.runTurn({ chatId: 'q', requestId: 'one', admission, message: 'SCRIPT:echo hello', workspacePath: r.ws, mode: 'bypass', onFrame: f => out.push(f) }); } finally { other.exec('COMMIT'); other.close(); }
  assert.match(out.at(-1).message, /^Another program is using the file that remembers which messages were sent/); assert.equal(worker.requests.length, seen);
});

test('a goal that an ordinary message finished while goals.json was held is over after the next start too', { skip, timeout: 120_000 }, async t => {
  const dir = mkdtempSync(join(tmpdir(), 'strata-damaged-over-')), goals = join(dir, 'agent', 'goals.json'), worker = await startScriptedWorker({}), told = [];
  let r = openBridge(worker, dir); t.after(async () => { await r.bridge.close(); await worker.close(); await removeFolder(dir); });
  for (const chat of ['over', 'gone']) { const run = r.say(chat, `/goal SCRIPT:firstslow ${chat}`); await soon(() => run.out.some(f => f.type === 'delta'), 'the goal runs'); await r.stop(chat); await run.done; }
  await r.bridge.close(); const saved = readFileSync(goals); assert.deepEqual(json(goals).map(g => g.request.phase), ['paused', 'paused']);
  rmSync(goals); mkdirSync(goals); r = openBridge(worker, dir, { onGoal: (chat, goal) => told.push(chat + ' ' + goal?.phase) });
  await r.say('over', 'hello').done; assert.equal((await r.view('over')).phase, 'complete', 'the model ended it');
  // The person removes the other one at the moment in which the file is read: the answer of the Harness from before does not bring it back.
  const gw = r.bridge._debug().rt.gw, rpc = gw.rpc, lost = r.bridge.sessionOf('gone'); let ask, answer; const asked = new Promise(ok => { ask = ok; });
  gw.rpc = async function (m, args, ...more) { const x = await rpc.call(this, m, args, ...more); if (m === 'goals/get' && args?.agentId === lost && ask) { ask(); ask = null; await new Promise(ok => { answer = ok; }); } return x; };
  rmdirSync(goals); writeFileSync(goals, saved);
  await soon(() => told.includes('over complete'), 'an open page hears of it'); assert.deepEqual(json(goals).map(g => g.chatId), ['gone']);
  await asked; assert.deepEqual(await r.bridge.goalControl({ chatId: 'gone', action: 'clear' }), { goal: null }); answer(); gw.rpc = rpc; await wait(200);
  assert.equal(told.at(-1), 'gone undefined'); assert.deepEqual(json(goals), []);
  await r.bridge.close(); r = openBridge(worker, dir); for (const chat of ['over', 'gone']) assert.equal(await r.bridge.goalState(chat), null, chat);
});

/** The real host on a folder of its own, filled by `fill(data folder)`. */
async function host(t, fill) {
  const dir = mkdtempSync(join(tmpdir(), 'strata-damaged-host-')), home = join(dir, 'home'), data = join(home, 'data'); mkdirSync(data, { recursive: true }); mkdirSync(join(dir, 'user')); mkdirSync(join(dir, 'ws')); fill(data);
  const port = await new Promise(r => { const s = createServer(); s.listen(0, '127.0.0.1', () => { const p = s.address().port; s.close(() => r(p)); }); });
  const child = spawn(process.execPath, [join(HOST, 'server', 'index.mjs')], { cwd: HOST, windowsHide: true, stdio: ['ignore', 'ignore', 'pipe'],
    env: { ...process.env, STRATA_HOME: home, STRATA_PORT: String(port), STRATA_WORKSPACE: join(dir, 'ws'), USERPROFILE: join(dir, 'user'), HOME: join(dir, 'user'), STRATA_REAL_ENGINE: '0', STRATA_COMPONENTS_DIR: join(home, 'components') } });
  let log = ''; child.stderr.on('data', d => { log += d; });
  t.after(async () => { if (child.exitCode === null) { const gone = new Promise(r => child.once('exit', r)); if (windows) spawnSync('taskkill', ['/PID', String(child.pid), '/T', '/F'], { windowsHide: true }); else child.kill('SIGKILL'); await gone; } await removeFolder(dir); });
  const base = `http://127.0.0.1:${port}`, notices = async () => (await (await fetch(base + '/api/file-notices', { method: 'POST', headers: { 'content-type': 'application/json' }, body: '{}' })).json()).notices;
  await until(async () => { assert.equal(child.exitCode, null, log); return (await fetch(base + '/api/workspaces').catch(() => null))?.ok; }, 60_000);
  const ask = async (method, path, body) => { const r = await fetch(base + path, { method, headers: { 'content-type': 'application/json' }, ...(body ? { body: JSON.stringify(body) } : {}) }); return { status: r.status, text: await r.text() }; };
  /** An open page: the names and contents of the events it hears. */
  async function listen() {
    const heard = [], page = new AbortController(), r = await fetch(base + '/api/events', { signal: page.signal }); t.after(() => page.abort());
    void (async () => { let text = ''; const read = new TextDecoder(); for await (const part of r.body) { text += read.decode(part, { stream: true }); const all = text.split('\n\n'); text = all.pop(); for (const e of all) { const m = /^event: (.*)\ndata: (.*)$/m.exec(e); if (m) heard.push([m[1], JSON.parse(m[2])]); } } })().catch(() => {});
    return heard;
  }
  return { data, notices, ask, listen };
}

test('the host starts with damaged files and tells the page once', { timeout: 90_000 }, async t => {
  const { data, notices, ask, listen } = await host(t, data => { for (const f of ['model-providers.json', 'chat-folders.json', 'workspaces.json']) writeFileSync(join(data, f), '[{"cut'); });
  assert.deepEqual((await notices()).map(n => n.kind + ' ' + n.file).sort(), ['damaged chat-folders.json', 'damaged model-providers.json', 'damaged workspaces.json']);
  assert.deepEqual(await notices(), []);
  const heard = await listen(); mkdirSync(join(data, 'state.json.new'));
  assert.equal((await ask('POST', '/api/agent/compaction', { thresholdRatio: 0.61 })).status, 200);
  await until(() => heard.some(([name, n]) => name === 'file-notice' && n.kind === 'unsaved' && n.file === 'state.json'));
  assert.deepEqual(await notices(), [], 'the open page has shown it; the next one does not say it again');
});

test('while files are held at the start every answer says so, and an open page gets what was read later', { timeout: 120_000 }, async t => {
  const files = ['model-providers.json', 'workspaces.json', 'agent/home/person-rules.md', 'agent/plans.json'];
  const { data, notices, ask, listen } = await host(t, data => {
    for (const f of files) mkdirSync(join(data, f), { recursive: true });
    mkdirSync(join(data, 'skills', 'notes'), { recursive: true }); writeFileSync(join(data, 'skills', 'notes', 'SKILL.md'), '---\nname: notes\ndescription: How notes are written\n---\n\nWrite short notes.');
    writeFileSync(join(data, 'state.json'), JSON.stringify({ skillPreferences: { 'my-notes': { enabled: true, onlyIn: 'ws_1' } } }));
    const receipts = requestReceipts(join(data, 'agent')); receipts.reserve('c', 'before'); receipts.close();
  });
  const everywhere = () => existsSync(join(data, 'agent', 'skills-live', 'notes')); assert.equal(everywhere(), false, 'its project is not known yet: no other project gets it');
  assert.deepEqual((await notices()).map(n => n.kind + ' ' + n.file).sort(), ['held model-providers.json', 'held plans.json', 'held workspaces.json']);
  const rules = await ask('GET', '/api/rules'); assert.equal(rules.status, 503); assert.match(rules.text, /using the file with your rules/);
  const gone = await ask('DELETE', '/api/model-providers/c1'); assert.equal(gone.status, 503); assert.match(gone.text, /using the file with your model connections/);
  // The page still shows the card of a plan. Its revision cannot be compared now: that is no change by somebody else.
  assert.match((await ask('POST', '/api/plan/approve', { sessionId: 'c', planId: 'p', expectedUpdatedAt: '2026-01-01T00:00:00.000Z' })).text, /using the file with your plans/);
  const png = 'data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg==';
  const send = more => ask('POST', '/api/chat/stream', { sessionId: 'c', message: 'hello', history: [], mode: 'bypass', remoteModel: { connectionId: 'c1', modelId: 'm' }, ...more });
  if (!skip && windows) {   // without the Harness no message is remembered; only Windows locks files
    const free = await hold(t, join(data, 'agent', 'requests.sqlite'), 60_000, 'Read');
    assert.match((await send()).text, /"code":"file-held","message":"Another program is using the file that remembers which messages were sent/); await free();
  }
  for (const more of [{}, { images: [{ url: png }] }, { agent: false }]) {
    const answer = await send(more);
    assert.match(answer.text, /using the file with your model connections/, JSON.stringify(Object.keys(more))); assert.doesNotMatch(answer.text, /no longer available/);
  }
  const heard = await listen(), mine = join(data, 'mine'); mkdirSync(mine);
  for (const f of files) rmdirSync(join(data, f));
  writeFileSync(join(data, 'model-providers.json'), JSON.stringify([connection])); writeFileSync(join(data, 'workspaces.json'), JSON.stringify([{ id: 'root', name: 'Strata', path: data }, { id: 'ws_1', name: 'mine', path: mine }]));
  await until(() => heard.some(([name, x]) => name === 'workspaces' && x.workspaces.some(w => w.id === 'ws_1')) && heard.some(([name, x]) => name === 'providers' && x.connections.length === 1), 15_000);
  // The page may still show the card of a plan that the file does not hold: Start says that it is gone, not that somebody changed it.
  const start = await send({ message: '/plan start', planId: 'p', planRevision: '2026-01-01T00:00:00.000Z' }); assert.match(start.text, /There is no plan waiting in this chat/); assert.doesNotMatch(start.text, /This plan changed/);
  assert.match(readFileSync(join(data, 'agent', 'skills-workspaces', 'ws_1', 'notes', 'SKILL.md'), 'utf8'), /Write short notes\./, 'the skill of that project'); assert.equal(everywhere(), false);
});
