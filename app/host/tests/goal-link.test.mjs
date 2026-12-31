// The wire between host and Harness: refused calls, a late answer, a Harness that dies in a command, a chat of the person, and the cost with many files (MANY=10000).
import test from 'node:test';
import assert from 'node:assert/strict';
import { fork } from 'node:child_process';
import fs from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { openSaves } from '../server/agent/project-saves.mjs';
import { linkFor as filesFor, serveGoals as serveFiles } from '../server/agent/goal-link.mjs';
if (process.argv[2] === 'child') {                                // stands for the Harness
  const say = x => process.send({ type: 'out', x });
  process.on('message', async m => { if (m.type !== 'do') return; const f = filesFor(m.session, { limit: m.limit ?? 60_000 }); const t = performance.now(); try { let v = await f[m.call](...m.args); if (m.size) v = { items: v.length, bytes: JSON.stringify(v).length }; say({ v: v ?? null, ms: Math.round(performance.now() - t) }); } catch (e) { say({ error: e.code, text: e.message }); } });
  say('up');
} else {
  function wipe(p) { const s = fs.lstatSync(p, { throwIfNoEntry: false }); if (!s) return; if (s.isDirectory()) { for (const n of fs.readdirSync(p)) wipe(join(p, n)); fs.rmdirSync(p); } else fs.unlinkSync(p); }
  async function rig(t, prepare = () => {}) {
    const base = fs.mkdtempSync(join(tmpdir(), 'l-')), root = join(base, 'Projekt ü'); fs.mkdirSync(root); const put = (f, x) => fs.writeFileSync(join(root, f), x); put('a.txt', 'v0'); prepare(root);
    const saves = openSaves(join(base, 'x.db'), root, { reserve: 0 }); await saves.ready; await saves.save(0); let link = null, child = null; const out = [], next = []; const slow = { ms: 0 };
    const held = { ...saves, before: async (...a) => { if (slow.ms) await new Promise(r => setTimeout(r, slow.ms)); return saves.before(...a); }, touch: async (...a) => { if (slow.ms) await new Promise(r => setTimeout(r, slow.ms)); return saves.touch(...a); } };
    const start = async () => { link = serveFiles({ find: s => s === 'goal' ? { saves: held } : s === 'mine' ? { saves: held, person: true, dir: root } : s === 'below' ? { saves: held, person: true, dir: join(root, 'web') } : null }); child = fork(import.meta.filename, ['child'], { execArgv: ['--no-warnings'] }); const l = link, c = child; c.on('message', m => { if (m.type === 'out') (next.shift() ?? (x => out.push(x)))(m.x); else l.onMessage(m, a => { if (c.connected) c.send(a, () => {}); }); }); await wait(); };
    const wait = () => out.length ? Promise.resolve(out.shift()) : new Promise(r => next.push(r)), ask = (session, call, args = [], o = {}) => { child.send({ type: 'do', session, call, args, ...o }); return wait(); };
    const die = async () => { const gone = new Promise(r => child.once('exit', r)); child.kill('SIGKILL'); await gone; await link.onExit(); }; t.after(async () => { if (child.exitCode === null && child.signalCode === null) await die(); await saves.close(); wipe(base); }); await start();
    return { root, put, saves, ask, die, start, slow, get: f => fs.readFileSync(join(root, f), 'utf8') };
  }
  test('the Harness cannot go back, make versions or name another folder', async t => {
    const x = await rig(t); assert.match((await x.ask('goal', 'tell', ['reach', {}])).text, /no run/);
    assert.match((await x.ask('goal', 'save', [1])).text, /only the claimed state/); assert.equal((await x.ask('other', 'list')).v, null); assert.equal((await x.ask('goal', 'versions')).v.length, 1);
  });
  test('a command of a chat of the person stays the person\'s', async t => {
    const x = await rig(t); await x.ask('mine', 'before', ['c1']); x.put('a.txt', 'by the chat'); await x.ask('mine', 'after', ['c1']); await x.ask('goal', 'before', ['c2']); x.put('b.txt', 'by the goal'); await x.ask('goal', 'after', ['c2']);
    const r = await x.saves.restore(0); assert.equal(r.ok, true); assert.equal(x.get('a.txt'), 'by the chat'); assert.equal(fs.existsSync(join(x.root, 'b.txt')), false);
  });
  test('a command of the chat that still runs when the goal looks, the same id in both sessions, a chat in a folder below: each keeps its own work', async t => {
    const x = await rig(t), id = 'functions.bash:0', gone = f => !fs.existsSync(join(x.root, f)); fs.mkdirSync(join(x.root, 'web')); await x.ask('mine', 'before', [id]); x.put('chat.txt', 'by the chat'); await x.ask('goal', 'before', [id]); x.put('a.txt', 'by the goal'); await x.ask('mine', 'after', [id]); x.put('junk.txt', 'by the goal');
    await x.ask('below', 'touch', ['b.txt', false]); x.put('web/b.txt', 'by the chat below'); await x.ask('below', 'touch', ['b.txt', true]); await x.ask('goal', 'after', [id]); assert.equal((await x.saves.restore(0)).ok, true); assert.deepEqual([x.get('a.txt'), x.get('chat.txt'), x.get('web/b.txt'), gone('junk.txt')], ['v0', 'by the chat', 'by the chat below', true]);
  });
  test('a "before" that is late is closed again', async t => {
    const x = await rig(t); x.slow.ms = 400; const r = await x.ask('goal', 'before', ['c1'], { limit: 100 }); assert.equal(r.error, 'TIME'); x.slow.ms = 0; await new Promise(r => setTimeout(r, 700)); x.put('a.txt', 'typed'); await x.saves.look();
    assert.equal((await x.saves.restore(0)).ok, true, 'not BUSY'); assert.equal(x.get('a.txt'), 'typed');
  });
  test('a file tool whose announcement is late does not run: what the person saves next is his', async t => {
    const x = await rig(t); x.slow.ms = 400; const r = await x.ask('goal', 'touch', ['a.txt', false], { limit: 100 }); assert.equal(r.error, 'TIME'); x.slow.ms = 0; await new Promise(r => setTimeout(r, 700)); x.put('a.txt', 'typed'); assert.equal((await x.saves.look())[0].who, 'person'); assert.deepEqual((await x.saves.restore(0)).keep, [{ path: 'a.txt', why: 'yours' }]); assert.equal(x.get('a.txt'), 'typed');
  });
  test('a Harness that dies in a command does not block the going back', async t => {
    const x = await rig(t); await x.ask('goal', 'before', ['c1']); x.put('a.txt', 'half done'); await x.die(); const r = await x.saves.restore(0); assert.equal(r.ok, true); assert.equal(x.get('a.txt'), 'v0'); await x.start(); assert.equal((await x.ask('goal', 'versions')).v.length, 2);
  });
  test('facts: a refusal keeps its words, a fact is never answered before it is written, a call that nobody knows', async t => {
    const got = [], link = serveFiles({ find: s => (s === 'goal' ? { saves: {} } : null), tell: async (s, what, data) => { if (s !== 'goal') throw new Error('This session is no goal.'); await new Promise(r => setTimeout(r, 20)); got.push([what, data]); return what === 'grant' ? 'yes' : undefined; } });
    const ask = async (sessionId, call, args) => { let out; await link.onMessage({ type: 'strata/goal', id: '1', sessionId, call, args }, x => { out = { ...x, had: got.length }; }); return out; };
    assert.match((await ask('chat', 'end', [{}])).error.message, /no goal/); assert.deepEqual(got, []); assert.equal((await ask('goal', 'end', [{ a: 1 }])).had, 1); assert.equal((await ask('goal', 'grant')).value, 'yes'); assert.equal((await ask('chat', 'before', ['x'])).value, null);
    for (const call of ['restore', 'constructor', '__proto__', undefined]) assert.match((await ask('goal', call, [])).error.message, /unknown call/); assert.equal(await ask(7, 'end'), undefined); assert.equal(await ask('goal', 'end', 'text').then(x => x.value), null);
  });
  test('who changed a file and what a save is called says the host, not the Harness', async () => {
    const got = [], saves = Object.fromEntries(['touch', 'after', 'save'].map(k => [k, async (...a) => { got.push([k, ...a]); }])), link = serveFiles({ find: s => ({ saves, person: s === 'mine' }) }), ask = (sessionId, call, args) => link.onMessage({ type: 'strata/goal', id: '1', sessionId, call, args }, () => {});
    await ask('mine', 'touch', ['a', true, 'agent']); await ask('goal', 'touch', ['a', true]); await ask('mine', 'after', ['c', 'check']); for (const [id, who] of [['d', 'check'], ['e', 'person'], ['f', 'restore']]) await ask('goal', 'after', [id, who]); await ask('goal', 'save', [-2, { note: 'version 1', n: 7, pinned: [0] }]); assert.deepEqual(got, [['touch', 'a', true, 'person'], ['touch', 'a', true, 'agent'], ['after', 'mine c', 'person'], ['after', 'goal d', 'check'], ['after', 'goal e', 'person'], ['after', 'goal f', 'command'], ['save', -2, { pinned: [0] }]]);
  });
  test('a command ends where it began, also when its goal rests or another folder is in work by now, and its end stops nothing there', async () => {
    const got = [], bad = [], store = k => ({ before: async (...a) => { got.push([k, 'before', ...a]); }, after: async (...a) => { got.push([k, 'after', ...a]); throw Object.assign(new Error('closed'), { code: 'CLOSED' }); } }), one = store(1), two = store(2); let f = { saves: one, fail: () => bad.push(1) };
    const link = serveFiles({ find: () => f }), ask = (call, id) => link.onMessage({ type: 'strata/goal', id: '1', sessionId: 's', call, args: [id] }, () => {}); for (const id of ['a', 'b', 'c']) await ask('before', id); f = null; await ask('after', 'a'); f = { saves: two, person: true, fail: () => bad.push(2) }; await ask('after', 'b'); assert.deepEqual(bad, []);
    f = { saves: one, fail: () => bad.push(3) }; await ask('after', 'c'); assert.deepEqual(bad, [3], 'the goal in work hears it'); assert.deepEqual(got.slice(3), ['a', 'b', 'c'].map(id => [1, 'after', 's ' + id, 'command']));
  });
  test('a Harness that is gone when the answer comes stops nothing; after its end nothing is written', async () => {
    const got = [], logs = [], link = serveFiles({ tell: (s, w) => { got.push(w); if (w === 'claim') throw new Error('disk'); }, log: x => logs.push(x) }), dead = () => { throw Object.assign(new Error('Channel closed'), { code: 'ERR_IPC_CHANNEL_CLOSED' }); };
    for (const call of ['end', 'claim']) await link.onMessage({ type: 'strata/goal', id: '1', sessionId: 's', call, args: [] }, dead); assert.equal(logs.filter(x => /was not heard/.test(x)).length, 2); await link.onExit(); await link.onMessage({ type: 'strata/goal', id: '2', sessionId: 's', call: 'end', args: [] }, dead); assert.deepEqual(got, ['end', 'claim']);
  });
  test('the other side: a late answer is nobody\'s, an end of the app is told at once', async () => {
    const on = {}, sent = [], port = { on: (n, f) => { on[n] = f; }, send: (m, cb) => { sent.push(m); cb(null); } }, link = filesFor('s', { port, limit: 30 }); await assert.rejects(link.tell('end', 1), { code: 'TIME' }); on.message({ type: 'strata/goal-ready', id: sent[0].id, value: 'late' });
    const slow = filesFor('s', { port, limit: 60_000 }), a = slow.tell('end', 2), b = filesFor('t', { port }).tell('claim'); on.message({ type: 'strata/goal-ready', id: sent[2].id, value: 'b' }); assert.equal(await b, 'b'); on.disconnect(); await assert.rejects(a, { code: 'HOST' });
    port.send = (m, cb) => cb(new Error('closed')); await assert.rejects(slow.tell('end'), { code: 'HOST' }); assert.equal(port.strataGoals.size, 0, 'nothing is kept');
  });
  test('many files', { skip: !process.env.MANY }, async t => {
    const n = Number(process.env.MANY), x = await rig(t, root => { for (let i = 0; i < n; i++) { const d = join(root, `d${i % 200}`); if (i < 200) fs.mkdirSync(d); fs.writeFileSync(join(d, `f${i}.${i % 5 ? 'js' : 'test.js'}`), `export const x${i} = ${i};\n`.repeat(20)); } });
    let block = 0, last = performance.now(); const beat = setInterval(() => { const now = performance.now(); block = Math.max(block, now - last - 5); last = now; }, 5), show = {};
    show.before = (await x.ask('goal', 'before', ['c'])).ms; x.put('a.txt', 'v1'); show.after = (await x.ask('goal', 'after', ['c'])).ms; show.save = (await x.ask('goal', 'save', [-2])).ms; const l = await x.ask('goal', 'list', [0], { size: true }); show.list = [l.ms, l.v];
    const h = (await x.saves.list(0)).filter(f => f[0].includes('.test.')).map(f => f[1]), s = await x.ask('goal', 'texts', [h], { size: true }); show.texts = [s.ms, s.v]; clearInterval(beat); console.log(JSON.stringify(show), 'host blocked at most', Math.round(block), 'ms'); assert.ok(block < 500);
  });
}
