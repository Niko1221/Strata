// A second part of goal-ends.test.mjs: servers that are silent, a switch in the middle of a goal, saved keys, a Harness and a file of the goals that do not answer.
import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdirSync, readdirSync, readFileSync } from 'node:fs';
import { join } from 'node:path';
import { DatabaseSync } from 'node:sqlite';
import { CHECK, HANG, READ, bench, finish, lab, skip, until, write } from './helpers/goal-rig.mjs';
const opt = { skip, timeout: 400_000 }, files = { 'a.txt': '0', 't.mjs': CHECK }, one = write('a.txt', 1), LEAK = "import { readFileSync } from 'node:fs'; if (readFileSync('a.txt', 'utf8').trim() !== '1') { console.log('Error: 401 for key sk-test-0123456789'); process.exit(1); }", words = x => x.end?.message ?? x.text, KEY = 'sk-test-0123456789';
let host = null; const up = () => (host ??= lab().then(L => L.start()));
test.after(async () => { if (host) await (await host).close(); });
const send = async (L, method, path, body, headers = {}) => { const r = await fetch(L.base + path, { method, headers: { 'content-type': 'application/json', 'x-strata-library': '2', 'x-strata-client': 'rig', ...headers }, body: JSON.stringify(body) }); return { status: r.status, body: await r.json().catch(() => null) }; };
const groups = (L, x) => send(L, 'PUT', '/api/agent/tools', { groups: x });

test('silent: a server that answers small questions but sends empty replies to the goals for a while costs no goal either', opt, async () => {
  const L = await up(), P = await L.open('silent', { files }), one_ = [READ, one, finish()], two = [write('b.txt', 'b'), finish()]; let empty = 20; L.play(/^silent:/, (k, api) => (empty-- > 0 ? void api.say('', 0) : (/Goal: silent: one/.test(api.rec.raw) ? one_ : two).shift()));
  await P.send('/goal 1. silent: one\n   check: node t.mjs 1\n2. silent: two'); const run = await L.rests('silent', 180_000); assert.deepEqual([run.state, ...run.rows.map(r => r.state)], ['done', 'reached', 'reached'], JSON.stringify(run)); assert.ok(empty < 0);
});

test('midway: "Run commands" switched off in Settings while a goal works: from this moment on its check does not run any more', opt, async () => {
  const L = await up(), P = await L.open('midway', { files: { 'a.txt': '0', 'c.mjs': "import { appendFileSync } from 'node:fs'; appendFileSync('RAN.txt', 'x');" } }); let free, asked = false; const wait = new Promise(r => { free = r; });
  L.play(/^midway:/, async k => { if (k === 2) { asked = true; await wait; } return [READ, one, write('b.txt', 'b'), finish()][Math.min(k, 3)]; }); await P.send('/goal midway: a.txt holds 1\ncheck: node c.mjs'); await until(() => asked, 'the third step'); const ran = P.file('RAN.txt'); assert.ok(ran, 'it ran before');
  await groups(L, { shell: false, jobs: false }); try { free(); const { rows: [row] } = await L.rests('midway'); assert.equal(P.file('RAN.txt'), ran); assert.deepEqual([row.state, row.label, P.file('b.txt')], ['reached', 'look', 'b']); assert.match(row.why, /"Run commands" is turned off/); } finally { await groups(L, { shell: true, jobs: true }); }
});

test('key: a saved key that a refusal repeats or a red check prints stands in no row, not in the bar and in no request', opt, async () => {
  const L = await up(), n = L.model.requests.length; let bad = 0; const holds = () => readdirSync(join(L.root, 'data/continuous-goals')).filter(f => { try { return readFileSync(join(L.root, 'data/continuous-goals', f)).includes(KEY); } catch { return false; } });
  L.play(/^key:/, (k, api) => { if (k === 1 && bad++ < 3) return void api.fail(400, `Invalid request for key ${KEY}`); return [READ, one, finish('done', `It works with ${KEY}.`)][Math.min(k, 2)]; }); const P = await L.open('key', { files: { 'a.txt': '0', 't.mjs': LEAK } }); await P.send('/goal key: a.txt holds 1\ncheck: node t.mjs');
  const why = await until(async () => { const g = await L.goal('key'); return g?.run.state === 'waiting' && g.run.why; }, 'it waits', 60_000); assert.match(why, /Invalid request for key redacted/); assert.deepEqual(holds(), []); assert.match(L.asked.find(a => a.goal.startsWith('key:')).rec.raw, /401 for key/, 'the check was red');
  assert.equal((await L.rests('key')).rows[0].state, 'reached'); assert.deepEqual(holds(), []); assert.equal(L.model.requests.slice(n).filter(r => r.raw.includes(KEY)).length, 0); assert.ok(!JSON.stringify(await L.goal('key')).includes(KEY));
});

test('settings: the keys of the model and of a tool server leave no goal session, also one in the path of an address; a plain setting of the server (NODE_ENV=production, AWS_REGION=eu-central-1) takes no word away, a file keeps its name; the check of the first goal still guards the second', opt, async t => {
  let url; const TOOL = 'shop-7f3a9', RPC = 'AbC123dEf456GhI789jKl012MnO345pQ', NAMED = 'release-7f3a9', L = await bench(t, { files: { 'a.txt': '0', 't.mjs': LEAK.replace('Error: ', `Error: config/eu-central-1.json is missing at https://rpc.example.com/v2/${RPC}, `) }, localInstances: () => [{ id: 'inst-1', label: 'Scripted', baseUrl: url, key: KEY, modelId: 'scripted-model', context: 32768, slots: 2, mcpServers: { shop: { command: process.execPath, args: ['-e', 'setInterval(() => {}, 1e6)'], env: { NODE_ENV: 'production', SHOP_KEY: TOOL, AWS_REGION: 'eu-central-1', RPC_URL: 'https://rpc.example.com/v2/' + RPC, BUILD_KEY: NAMED } } } }] }); url = L.model.url;
  const T = "import test from 'node:test'; import assert from 'node:assert'; import { readFileSync } from 'node:fs'; test('x', () => assert.equal(readFileSync('src/production.txt', 'utf8').trim(), 'on'));", told = [], run = L.agent.runTurn; L.agent.runTurn = o => run({ ...o, goal: { ...o.goal, onCall: (what, data) => { told.push([what, JSON.stringify(data)]); return o.goal.onCall(what, data); } } });
  L.play(/^one/, [READ, write('src/production.txt', 'on'), write('tests/production.test.mjs', T), write(`docs/${NAMED}.md`, 'x'), finish('done', `The production settings are on, with ${KEY} and "${TOOL}".`)]); L.play(/^two/, [READ, ['read', { file_path: 'src/production.txt' }], one, write('src/production.txt', 'off'), finish(), write('src/production.txt', 'on'), finish()]);
  L.goals.command('c', '1. one: production settings\n2. two: write a.txt\n   check: node t.mjs', { dir: L.dir, opts: { mode: 'bypass' } }); await L.rests('c', 200_000); const goals = L.goals.rows.goals(L.goals.rows.runs()[0].id), end = goals[0];
  assert.deepEqual(goals.map(g => g.state), ['reached', 'reached'], JSON.stringify(goals)); assert.equal(L.file('src/production.txt'), 'on', 'the first goal still holds'); assert.ok(L.asked.some(a => /^two/.test(a.goal) && /An earlier goal broke\. Its check `node --test tests\/production\.test\.mjs` fails now/.test(a.rec.raw)), 'it was refused once: ' + L.said().join('\n')); assert.deepEqual([end.check, end.files.toSorted()], ['node --test tests/production.test.mjs', [`docs/${NAMED}.md`, 'src/production.txt', 'tests/production.test.mjs']]);
  assert.match(end.note, /^The production settings are on, with \[redacted\] and "\[redacted\]"\.$/); for (const w of ['start', 'claim', 'end']) assert.ok(told.some(x => x[0] === w)); const read = /Error: config\/eu-central-1\.json is missing at https:\/\/rpc\.example\.com\/v2\/\[redacted\], 401 for key \[redacted\]/; assert.match(told.findLast(x => x[0] === 'start')[1], read); assert.ok(L.asked.some(a => read.test(a.rec.raw)), 'the model reads the name of the missing file'); assert.deepEqual(L.model.requests.filter(r => r.raw.includes(RPC)), []); for (const key of [KEY, TOOL, RPC]) { assert.deepEqual(told.filter(x => x[1]?.includes(key)), []); assert.ok(!JSON.stringify(goals).includes(key)); }
});

test('before: words that waited when the app died and are given back late stand before a new one, in the queue and in the row; the page hears of both', opt, async t => {
  let L; const heard = [], texts = q => q.map(m => m.text); L = await bench(t, { files, onQueue: (chat, queue) => { heard.push(texts(queue)); L.goals.queued(chat, queue); } }); L.play(/./, [READ, HANG]); L.goals.command('c', 'a.txt holds 1', { dir: L.dir, opts: { mode: 'bypass' } }); await until(() => L.hung, 'it works');
  L.agent.queueMessage({ chatId: 'c', text: 'the new one' }); L.agent.keepQueue('c', [{ id: 'old', text: 'the old one', at: '2026-01-01T00:00:00.000Z', deliverAt: 'end' }]); const both = ['the old one', 'the new one']; assert.deepEqual([texts(L.agent.takeQueue('c').queue), heard.at(-1), L.goals.waiting().map(x => texts(x.queue))], [both, both, [both]]); await L.agent.stop('c');
  L.agent.keepQueue('c', [{ id: 'old', text: 'the old one', at: '2026-01-01T00:00:00.000Z', deliverAt: 'end' }]); assert.deepEqual(texts(L.agent.takeQueue('c').queue), both, 'given back a second time, by the start of the host: it stands there once');
});

test('unread: the state of a goal that the Harness does not tell for a while is no pause by the person; the page reads that it goes on by itself', opt, async t => {
  const L = await bench(t, { files }), frames = [], told = () => frames.some(f => /could not be read/.test(f.message)); let deaf = 0; L.play(/./, [READ, one, finish()]); L.goals.command('c', 'a.txt holds 1\ncheck: node t.mjs 1', { dir: L.dir, opts: { mode: 'bypass' } });
  const wake = await until(() => L.wakes[0], 'the page is woken'); void L.agent.attach({ chatId: 'c', requestId: wake.requestId, onFrame: f => frames.push(f), signal: new AbortController().signal });
  const gw = L.agent._debug().rt.gw, rpc = gw.rpc; gw.rpc = function (m, ...a) { if (m === 'goals/get' && L.asked.length && !told()) { deaf++; return Promise.reject(new Error('no answer')); } return rpc.call(this, m, ...a); };
  const run = await L.rests('c'); assert.ok(deaf > 5); assert.deepEqual([run.state, run.rows[0].state], ['done', 'reached']); assert.match(frames.map(f => f.message ?? '').join(' '), /The goal could not be read\. It goes on by itself\./);
});

test('held: a goal of the old kind goes on with /goal resume while another program holds the file of the new ones; a chat without one reads why nothing is known', opt, async () => {
  const L = await lab({ env: { STRATA_GOAL_ENGINE: '0' } }); let db = null; L.talk = api => { L.hung++; api.hang(); };
  try {
    await L.start(); const P = await L.open('held', { files }); void P.send('/goal held: a.txt holds 1'); await until(() => L.hung, 'the old goal works'); await L.post('/api/goal/pause', { chatId: 'held' }); await until(async () => !(await L.get('/api/chat/active')).turns.length, 'it rests'); await L.stop();
    const dir = join(L.root, 'data/continuous-goals'); mkdirSync(dir, { recursive: true }); db = new DatabaseSync(join(dir, 'runs.sqlite')); db.exec('CREATE TABLE x(a); PRAGMA locking_mode=EXCLUSIVE; BEGIN EXCLUSIVE'); L.env.STRATA_GOAL_ENGINE = '1'; await L.start();
    const Q = await L.open('held', { again: true }), R = await L.open('other', { folder: P.folder }); assert.match(words(await R.send('/goal')), /Another Strata window works with the goals/); const n = L.hung; void Q.send('/goal resume'); await until(() => L.hung > n, () => 'the old goal goes on: ' + JSON.stringify(Q.messages.at(-1)), 60_000);
  } finally { db?.close(); await L.close(); }
});
