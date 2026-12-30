// The Strata layer 0.4.0 (app/desktop/strata-harness): each fault is shown on the released 0.2.1 file (fixtures) and gone on the new one. No Harness is needed here;
// harness-overlay-live.test.mjs shows the same in the real gateway. The purge runs with a stand-in for the session lease.
import test from 'node:test';
import assert from 'node:assert/strict';
import { fork } from 'node:child_process';
import { existsSync, linkSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { pathToFileURL } from 'node:url';

const files = ['package.json', 'maintenance.mjs', 'efficiency.mjs', 'workspace.mjs'], read = path => readFileSync(new URL(path, import.meta.url), 'utf8').replaceAll('\r\n', '\n');
const released = file => read(`./fixtures/strata-harness-0.2.1/${file}.fixture`), now = file => read('../../desktop/strata-harness/' + file);
const LEASE = "import { writeFileSync } from 'node:fs'; import { join } from 'node:path';\nexport const SessionWriteLease = { async acquire(dir) { writeFileSync(join(dir, 'session.lock'), ''); return { async release() {} }; } };\n";
const dir = mkdtempSync(join(tmpdir(), 'strata-layer-'));
test.after(() => rmSync(dir, { recursive: true, force: true, maxRetries: 4 }));
for (const [name, text] of [['old', released], ['new', now]]) {
  mkdirSync(join(dir, name));
  for (const f of files) writeFileSync(join(dir, name, f), text(f));
  writeFileSync(join(dir, name, 'lease.mjs'), LEASE);
}
const load = (version, file) => import(pathToFileURL(join(dir, version, file)).href);

test('protocol, session format and capabilities stay', () => {
  const [a, b] = [released, now].map(x => JSON.parse(x('package.json')));
  assert.deepEqual({ ...b, version: a.version }, a);
});

// --- maintenance.mjs -------------------------------------------------------------------------------------------------------
const head = (id, version = 4) => JSON.stringify({ type: 'session', id, version }) + '\n';
const log = 'session.v4.jsonl', tmp = log + '.zstd.0123456789ab.tmp', migration = 'session.migration.0123456789abcdef.v4.jsonl.zstd.tmp';
/** [what makes the folder, gone with 0.2.1, gone now] */
const FOLDERS = {
  'a log': [d => writeFileSync(join(d, log), head('s1')), true, true],
  'a log and an unpublished log': [d => { writeFileSync(join(d, log), head('s1')); writeFileSync(join(d, tmp), 'x'); }, false, true],
  'a log and an unfinished migration': [d => { writeFileSync(join(d, log), head('s1')); writeFileSync(join(d, 'session.v3.jsonl'), 'older'); writeFileSync(join(d, migration), 'x'); }, false, true],
  'a log that still shares its file with the unpublished name (POSIX, killed between link and unlink)': [d => { writeFileSync(join(d, log), head('s1')); linkSync(join(d, log), join(d, log + '.0123456789ab.tmp')); }, false, true],
  'only an unpublished log': [d => writeFileSync(join(d, tmp), 'x'), false, true],
  'nothing': [() => {}, false, true],
  'only a lock': [d => writeFileSync(join(d, 'session.lock'), ''), false, true],
  'a file of somebody else': [d => { writeFileSync(join(d, log), head('s1')); writeFileSync(join(d, 'notes.txt'), 'x'); }, false, false],
  'an unknown temporary file and no log': [d => writeFileSync(join(d, 'notes.tmp'), 'x'), false, false],
  'a name that only looks like an unpublished log': [d => { writeFileSync(join(d, log), head('s1')); writeFileSync(join(d, log + '.0123456789abc.tmp'), 'x'); }, false, false],
  'a folder with the name of an unpublished log': [d => { writeFileSync(join(d, log), head('s1')); mkdirSync(join(d, tmp)); }, false, false],
  'the log of another session': [d => { writeFileSync(join(d, log), head('other')); writeFileSync(join(d, tmp), 'x'); }, false, false],
  'an older log and a migration that was killed': [d => { writeFileSync(join(d, 'session.v3.jsonl'), head('s1', 3)); writeFileSync(join(d, 'session.v2.jsonl'), 'older'); writeFileSync(join(d, migration), 'x'); }, false, true],
  'the older log of another session and a migration': [d => { writeFileSync(join(d, 'session.v3.jsonl'), head('other', 3)); writeFileSync(join(d, migration), 'x'); }, false, false],
  'an older log with a wrong version and a migration': [d => { writeFileSync(join(d, 'session.v3.jsonl'), head('s1', 2)); writeFileSync(join(d, migration), 'x'); }, false, false],
  'only an older log': [d => writeFileSync(join(d, 'session.v3.jsonl'), 'older'), false, false],
  'a log that is linked elsewhere': [(d, home) => { writeFileSync(join(d, log), head('s1')); linkSync(join(d, log), join(home, 'elsewhere')); }, false, false],
  'an unpublished name and a link elsewhere': [(d, home) => { writeFileSync(join(d, log), head('s1')); linkSync(join(d, log), join(d, log + '.0123456789ab.tmp')); linkSync(join(d, log), join(home, 'elsewhere')); }, false, false],
};
for (const [name, [make, old, now]] of Object.entries(FOLDERS)) test(`a deleted chat whose session folder holds ${name}: ${now ? 'gone' : 'refused, nothing deleted'}`, async () => {
  for (const [version, gone] of [['old', old], ['new', now]]) {
    const { purgeSessions } = await load(version, 'maintenance.mjs');
    const home = mkdtempSync(join(dir, 'home-')), at = id => join(home, 'sessions', 'project', id);
    for (const id of ['s0', 's1']) mkdirSync(at(id), { recursive: true });
    writeFileSync(join(at('s0'), log), head('s0')); make(at('s1'), home);
    if (gone) {
      await purgeSessions(home, ['s0', 's1']);
      assert.ok(!existsSync(at('s0')) && !existsSync(at('s1')) && !existsSync(join(home, 'strata-pending-removal', 's1')), version);
    } else {
      await assert.rejects(purgeSessions(home, ['s0', 's1']), /Unverified agent session/, version);
      assert.ok(existsSync(join(at('s0'), log)) && existsSync(at('s1')), version + ': the whole chat is still there');
    }
  }
});

test('a clean-up that stopped after the last log goes on, also with an unpublished file beside it', async () => {
  const { purgeSessions } = await load('new', 'maintenance.mjs'), home = mkdtempSync(join(dir, 'home-')), staged = join(home, 'strata-pending-removal', 's1');
  mkdirSync(staged, { recursive: true }); writeFileSync(join(staged, tmp), 'x');
  await purgeSessions(home, ['s1']); await purgeSessions(home, ['s1']);
  assert.ok(!existsSync(staged));
});

test('a deleted chat leaves no unpublished cache record behind; other files of the cache stay', async () => {
  const left = '.01234567-89ab-cdef-0123-456789abcdef.tmp', others = ['s0.json', '.01234567-89ab-cdef-0123-456789abcdef.tmp.txt', 'x.tmp'];
  for (const version of ['old', 'new']) {
    const { purgeSessions } = await load(version, 'maintenance.mjs'), home = mkdtempSync(join(dir, 'home-')), cache = join(home, 'storages', 'session_projcache', 'sessions'), at = join(home, 'sessions', 'project', 's1');
    mkdirSync(cache, { recursive: true }); mkdirSync(at, { recursive: true }); writeFileSync(join(at, log), head('s1'));
    for (const f of ['s1.json', left, ...others]) writeFileSync(join(cache, f), 'words of the chat');
    await purgeSessions(home, ['s1']);
    assert.ok(!existsSync(join(cache, 's1.json')));
    assert.equal(existsSync(join(cache, left)), version === 'old', version);
    for (const f of others) assert.ok(existsSync(join(cache, f)), f);
  }
});

// --- workspace.mjs ---------------------------------------------------------------------------------------------------------
test('a turn that waits for a background command takes a file baseline; reading tools still take none', async () => {
  const child = join(dir, 'child.mjs');
  writeFileSync(child, `const { apply } = await import(process.argv[2]);
let run; apply({ effect() {}, on(name, f) { if (name === 'tools/execute') run = f; } });
for (const [name, args] of [['read'], ['grep'], ['job_list'], ['job_output'], ['job_output', { wait: false }], ['job_output', { wait: true }], ['pwsh']]) { process.send({ now: name + (args ? ' ' + args.wait : '') }); await run({ name, arguments: args, agent: { session: { id: 's' } } }, () => 1); }
process.send({ end: true });\n`);
  const tracked = async version => {
    const p = fork(child, [pathToFileURL(join(dir, version, 'workspace.mjs')).href], { stdio: 'ignore' }), seen = []; let now;
    await new Promise((ok, bad) => { p.on('error', bad); p.on('exit', c => bad(Error('exit ' + c))); p.on('message', m => {
      if (m.now) now = m.now; else if (m.end) ok(); else if (m.type === 'strata/before-tool') { seen.push(now); p.send({ type: 'strata/tracking-ready', id: m.id }); }
    }); });
    p.kill();
    return seen;
  };
  assert.deepEqual(await tracked('old'), ['pwsh']);
  assert.deepEqual(await tracked('new'), ['job_output true', 'pwsh']);
});

// --- efficiency.mjs --------------------------------------------------------------------------------------------------------
test('read_batch ignores an extra key beside right ranges; without a usable range it is refused before anything is read', async () => {
  const ranges = [{ file_path: 'a' }, { file_path: 'b' }], exec = { agent: {}, signal: new AbortController().signal, callId: 'c' };
  for (const version of ['old', 'new']) {
    const seen = [], { batchReader } = await load(version, 'efficiency.mjs');
    const def = batchReader({ tools: { get: () => true, execute: async e => { seen.push(e.arguments); return { content: [{ type: 'text', text: '1: x' }] }; } } });
    const call = def.execute({ ranges, description: 'Read two files' }, exec);
    if (version === 'old') { await assert.rejects(call, /at most 100 lines/); assert.equal(seen.length, 0); }
    else { assert.equal(JSON.parse(await call).length, 2); assert.deepEqual(seen, ranges.map(r => ({ ...r, offset: 1, limit: 40 })), 'the extra key goes nowhere'); }
    const reads = seen.length;
    for (const bad of [{}, null, { ranges: 'a' }, { ranges: [] }, { ranges: [{ offset: 3 }] }]) await assert.rejects(def.execute(bad, exec));
    if (version === 'new') await assert.rejects(def.execute({ ranges, offset: 5, limit: 3 }, exec), /Put offset and limit inside each range\./);
    assert.equal(seen.length, reads, version);
    assert.equal(def.parameters.additionalProperties, false, 'the model is still offered only ranges');
  }
});

test('read_batch by itself reads what fits of a bigger request and says what is missing, as a text behind the rows', async () => {
  const exec = { agent: {}, signal: new AbortController().signal, callId: 'c' }, ranges = [{ file_path: 'a', limit: 250 }, { file_path: 'b', offset: '5', limit: null }, { file_path: 'c', lines: 3 }, { file_path: 'd' }, { file_path: 'e', offset: 7 }];
  for (const version of ['old', 'new']) {
    const seen = [], { batchReader } = await load(version, 'efficiency.mjs'), def = batchReader({ tools: { get: () => true, execute: async e => { seen.push(e.arguments); return { content: [{ type: 'text', text: '1: x' }] }; } } });
    if (version === 'old') { await assert.rejects(def.execute({ ranges }, exec), /at most 100 lines/); continue; }
    const [rows, missing, ...more] = def.output.render({}, await def.execute({ ranges }, exec)).map(b => b.text);
    assert.deepEqual(seen.map(r => [r.file_path, r.offset, r.limit]), [['a', 1, 100], ['b', 5, 40], ['c', 1, 40], ['d', 1, 40]]);
    assert.equal(JSON.parse(rows).length, 4); assert.deepEqual(more, []);
    assert.match(missing, /^\nNot in this result .*: a from line 101; what lines of c asked for \(a range has only offset and limit\); e from line 7\. Use read with offset and limit for the rest\.$/);
    const one = def.output.render({}, await def.execute({ ranges: [{ file_path: 'a' }] }, exec)); assert.equal(one.length, 1); assert.equal(JSON.parse(one[0].text).length, 1);
  }
});

test('grep says what a search leaves out, and no tool text got longer at any window', async () => {
  const names = ['find_tools', 'read', 'read_batch', 'grep', 'glob', 'pwsh', 'edit', 'write', 'job_output', 'subagent', 'todo_write', 'update_goal'];
  const tools = names.map(name => ({ name, description: name + ' help '.repeat(60), parameters: { type: 'object', properties: {} } }));
  const [a, b] = await Promise.all(['old', 'new'].map(v => load(v, 'efficiency.mjs')));
  for (const window of [4096, 8192, 16384, 32768, 131072]) {
    // 0.2.1 chose the tools here too, and named those it left out in find_tools. The host does that now (small-window.mjs).
    const y = b.projectRequest({ tools, messages: [] }, window).tools, old = new Map(a.projectRequest({ tools, messages: [] }, 131072).tools.map(t => [t.name, t])), x = y.map(t => old.get(t.name));
    assert.deepEqual(y.map(t => t.name), names);
    y.forEach((t, i) => { assert.ok(Buffer.byteLength(JSON.stringify(t)) <= Buffer.byteLength(JSON.stringify(x[i])), t.name); if (t.name !== 'grep') assert.deepEqual(t, x[i]); });
    assert.doesNotMatch(x.find(t => t.name === 'grep').description, /\.env/);
    assert.match(y.find(t => t.name === 'grep').description, /Skips \.env, key and locked files\./);
  }
});

/** The order in which one local slot serves requests that arrive together; the first one runs already. */
async function order(version, ids, header = {}) {
  const on = {}, seen = [], ctx = { tools: { register() {} }, llm: {}, agents: { get: id => ({ session: { header: header[id] ?? {} } }) }, on: (k, f) => { on[k] = f; } };
  (await load(version, 'efficiency.mjs')).apply(ctx, { routes: [{ route: 'strata-local', slots: 1, window: 32768 }] });
  const ask = async id => { for await (const x of on['llm/stream']({ provider: 'strata-local~m', sessionId: id }, async function* () { seen.push(id); await new Promise(r => setTimeout(r, 5)); yield 1; })) void x; };
  await Promise.all(ids.map(ask));
  return { seen, view: ctx.llm[Symbol.for('strata.requestView')] };
}
test('one local slot: the chat of the person goes before a waiting goal, and the goal still gets its turn', async () => {
  const ids = ['session-goal-1', 'session-goal-2', 'session-chat'];
  assert.deepEqual((await order('old', ids)).seen, ids);
  assert.deepEqual((await order('new', ids)).seen, ['session-goal-1', 'session-chat', 'session-goal-2']);
  const busy = ['session-0', 'session-goal-1', 'session-a', 'session-b', 'session-c', 'session-d'];
  assert.deepEqual((await order('new', busy)).seen, ['session-0', 'session-a', 'session-b', 'session-c', 'session-goal-1', 'session-d']);
  const chats = ['session-a', 'session-b', 'session-task-1', 'session-x'], helper = { 'session-a': { origin: 'subagent' }, 'session-b': { origin: 'subagent' } };
  for (const v of ['old', 'new']) { assert.deepEqual((await order(v, chats)).seen, chats); assert.deepEqual((await order(v, chats, helper)).seen, ['session-a', 'session-task-1', 'session-x', 'session-b'], 'helpers as before'); }
});
test('the request of a goal session is worded like any other', async () => {
  const tools = ['find_tools', 'read', 'send_message'].map(name => ({ name, description: name, parameters: { type: 'object', properties: {} } }));
  const { view } = await order('new', []), of = sessionId => view({ provider: 'strata-local~m', sessionId, tools, messages: [] }).tools;
  assert.deepEqual(of('session-goal-1'), of('session-chat')); assert.deepEqual(of('session-goal-1').map(t => t.name), tools.map(t => t.name), 'which tools travel is chosen by the host');
});
