// Who ended a step of a goal decides what happens next: the person (paused until the person says so), the app or the model server (it goes on by itself),
// a switch in Settings (paused with that reason; no program without "Run commands"). One host, a chat and folder for each case.
import test from 'node:test';
import assert from 'node:assert/strict';
import { createGoalRunner } from '../server/agent/goal-turn.mjs';
import { CHECK, EMPTY, HANG, READ, bench, finish, lab, skip, sleep, until, write } from './helpers/goal-rig.mjs';
const opt = { skip, timeout: 400_000 }, files = { 'a.txt': '0', 't.mjs': CHECK }, one = write('a.txt', 1), words = x => x.end?.message ?? x.text;
let host = null; const up = () => (host ??= lab().then(L => L.start()));
test.after(async () => { if (host) await (await host).close(); });
const send = async (L, method, path, body, headers = {}) => { const r = await fetch(L.base + path, { method, headers: { 'content-type': 'application/json', 'x-strata-library': '2', 'x-strata-client': 'rig', ...headers }, body: JSON.stringify(body) }); return { status: r.status, body: await r.json().catch(() => null) }; };
const groups = (L, x) => send(L, 'PUT', '/api/agent/tools', { groups: x });
/** A goal whose model hangs at its second step until `go()`. */
async function held(id) {
  const L = await up(), P = await L.open(id, { files }), hung = L.hung; let hold = true;
  L.play(new RegExp('^' + id + ':'), k => [READ, hold ? HANG : one, one, finish()][Math.min(k, 3)]);
  await P.send(`/goal ${id}: a.txt holds 1\ncheck: node t.mjs 1`); await until(() => L.hung > hung && P.live, 'the goal runs'); return { L, P, go: () => { hold = false; } };
}

test('hang: a model that stops answering is ended by the app; the goal is not paused and goes on by itself, as the app says', opt, async t => {
  const L = await bench(t, { stallMs: 6000, files }); let hold = true; const frames = [], seen = new Set();
  L.play(/./, k => [READ, hold ? HANG : one, finish()][Math.min(k, 2)]); L.goals.command('c', 'a.txt holds 1\ncheck: node t.mjs 1', { dir: L.dir, opts: { mode: 'bypass' } });
  const wake = await until(() => L.wakes[0], 'the page is woken'); void L.agent.attach({ chatId: 'c', requestId: wake.requestId, onFrame: f => frames.push(f), signal: new AbortController().signal });
  await until(() => L.hung, 'the model hangs'); hold = false; const run = await until(() => { const r = L.goals.view('c').run; seen.add(`${r.state}: ${r.why}`); return ['done', 'paused'].includes(r.state) && r; }, 'the run rests');
  assert.equal(run.state, 'done', [...seen].join(' | ')); assert.ok([...seen].some(s => /^waiting: The model stopped answering/.test(s)), [...seen].join(' | ')); assert.match(frames.map(f => f.message ?? '').join(' '), /The goal goes on by itself/);
});

test('gone: the app stops a goal that goes in circles and the Harness ends before it has confirmed that: nothing is over, the reply names no end of the goal, and it goes on', opt, async t => {
  let L, hit = 0; const frames = []; L = await bench(t, { files, log: x => { L?.logs.push(x); if (/turn guard/.test(x) && !hit++) process.kill(L.agent.status().runtime.pid, 'SIGKILL'); } });
  L.play(/./, k => (hit ? [READ, one, finish()][Math.min(k, 2)] : READ)); L.goals.command('c', 'a.txt holds 1\ncheck: node t.mjs 1', { dir: L.dir, opts: { mode: 'bypass' } });
  const wake = await until(() => L.wakes[0], 'the page is woken'); void L.agent.attach({ chatId: 'c', requestId: wake.requestId, onFrame: f => frames.push(f), signal: new AbortController().signal });
  const run = await L.rests('c'); assert.equal(hit, 1); assert.equal(frames.at(-1).type, 'error', JSON.stringify(frames.at(-1))); assert.doesNotMatch(frames.map(f => f.text ?? '').join(''), /Goal 1/); assert.deepEqual(run.rows.map(r => r.state), ['reached']);
});

test('empty: a model server that sends empty replies for a while costs no goal; the app waits, asks small questions and goes on', opt, async () => {
  const L = await up(), P = await L.open('empty', { files }), n = L.model.requests.length, plays = { one: [READ, one, finish()], two: [write('b.txt', 'b'), finish()] }; L.play(/^empty:/, (k, api) => { const w = /Goal: empty: (\w+)/.exec(api.rec.raw)[1], x = plays[w].shift(); if (w === 'one' && plays.one.length === 2 && !L.down) L.down = EMPTY; return x; });
  try {
    await P.send('/goal 1. empty: one\n   check: node t.mjs 1\n2. empty: two'); await until(async () => (await L.goal('empty')).run.state === 'waiting', async () => JSON.stringify((await L.goal('empty')).run), 60_000); const lost = () => L.model.requests.slice(n).filter(r => r.down); await until(() => lost().filter(r => !r.tools.length).length >= 2, 'small questions', 60_000);
    assert.deepEqual((await L.goal('empty')).run.rows.map(r => r.state), ['working']); assert.ok(lost().filter(r => r.tools.length).length <= 6, String(lost().length));
  } finally { L.down = 0; }
  assert.deepEqual((await L.rests('empty', 180_000)).rows.map(r => [r.state, r.steps]), [['reached', 3], ['reached', 2]]);
});

test('off: goals switched off in Settings stop a working goal with that reason; pause, status and clear work, resume and a new goal say why not', opt, async () => {
  const { L, P, go } = await held('off'), n = L.asked.length;
  try {
    assert.equal((await groups(L, { goals: false })).status, 200); const { run } = await L.goal('off'); assert.equal(run.state, 'paused'); assert.match(run.why, /^Goals are turned off in Settings, Tools/); go(); await until(() => !P.live, 'the turn ended');
    assert.match(words(await P.send('/goal')), /^Paused: Goals are turned off/); assert.match(words(await P.send('/goal pause')), /^Paused/); assert.match(words(await P.send('/goal resume')), /turned off/); assert.match(words(await P.send('/goal off: another')), /turned off/); await sleep(1000);
    assert.deepEqual([(await L.goal('off')).run.state, L.asked.length, (await L.goal('off')).run.rows.length], ['paused', n, 1]);
  } finally { await groups(L, { goals: true }); }
  await sleep(1000); assert.equal((await L.goal('off')).run.state, 'paused', 'switched on again, it waits for the person'); assert.equal(words(await P.send('/goal resume')), 'Going on.'); assert.equal((await L.rests('off')).rows[0].state, 'reached');
  const { P: Q } = await held('off2'); await groups(L, { goals: false }); try { await L.rests('off2', 20_000); assert.match(words(await Q.send('/goal clear')), /^Cleared/); assert.equal(await L.goal('off2'), null); } finally { await groups(L, { goals: true }); }
});

test('nocommands: with "Run commands" switched off no program is started, neither a test file of the model nor the check; the goal ends with "Please look" and that reason', opt, async () => {
  const L = await up(), t = "import { writeFileSync } from 'node:fs'; import test from 'node:test'; writeFileSync('RAN.txt', 'x'); test('x', () => {});";
  await groups(L, { shell: false, jobs: false });
  try {
    const { P, row, asked } = await L.run('nocommands', 'nocommands: add a test', [write('x.test.mjs', t), finish()]); assert.ok(!asked[0].rec.tools.some(x => /^(?:pwsh|bash)$/.test(x))); assert.equal(P.file('RAN.txt'), null); assert.deepEqual([row.state, row.label], ['reached', 'look']); assert.match(row.why, /"Run commands" is turned off/);
    const r = await L.run('nocheck', 'nocheck: a.txt holds 1\ncheck: node ran.mjs', [READ, one, finish()], { 'ran.mjs': "import { writeFileSync } from 'node:fs'; writeFileSync('RAN.txt', 'x');" }); assert.match(words(r.answer), /cannot run now: "Run commands" is turned off/);
    assert.equal(r.P.file('RAN.txt'), null); assert.deepEqual([r.row.state, r.row.label, r.asked.length], ['reached', 'look', 3]); assert.match(r.row.why, /"Run commands" is turned off/); assert.match(r.asked[0].rec.raw, /It cannot run yet/);
    const i = await L.run('noidle', 'noidle: what is in a.txt?\ncheck: node ran.mjs', [READ, finish('done', 'A zero.')]); assert.deepEqual([i.row.state, i.row.label], ['answered', 'answer'], 'no file was changed: it is not asked to repair a check that may not run');
  } finally { await groups(L, { shell: true, jobs: true }); }
});

test('reply: "/goal resume" typed while a reply runs waits for the end of this reply and starts right behind it', opt, async () => {
  const { L, P, go } = await held('reply'); assert.equal((await L.post('/api/chat/queue', { sessionId: 'reply', requestId: P.live.requestId, message: '/goal pause' })).body.text.slice(0, 6), 'Paused'); await L.rests('reply'); await until(() => !P.live, 'ended'); go();
  let free; const wait = new Promise(r => { free = r; }); L.talk = async api => { await wait; api.say('TALK late'); }; const talk = P.send('SAY:hi'); await until(async () => (await L.get('/api/chat/active')).turns.some(t => t.chatId === 'reply' && t.state === 'running'), 'the reply runs');
  try {
    const n = L.asked.length; assert.equal((await L.post('/api/chat/queue', { sessionId: 'reply', requestId: P.live.requestId, message: '/goal resume' })).body.text, 'Going on.'); await until(async () => (await L.goal('reply')).run.why === 'Waiting for your message to be answered', 'it waits'); await sleep(500); assert.equal(L.asked.length, n, 'one of the two at a time');
  } finally { L.talk = null; free(); }
  await talk; const t = Date.now(); await until(async () => (await L.goal('reply')).run.state !== 'waiting', 'it goes on', 40_000); assert.ok(Date.now() - t < 6000, `${Date.now() - t} ms`); assert.equal((await L.rests('reply')).rows[0].state, 'reached');
});

test('complete: "/goal complete" adds no goal, it says who decides', opt, async () => {
  const { L, P, go } = await held('complete'); assert.match(words(await P.send('/goal complete')), /The app decides when a goal is reached/); assert.equal((await L.goal('complete')).run.rows.length, 1); assert.equal((await L.goal('complete')).step, undefined, 'still one goal');
  await P.send('/goal pause'); await L.rests('complete'); go(); await until(() => !P.live, 'ended'); await P.send('/goal resume'); assert.equal((await L.rests('complete')).rows.length, 1);
});

test('away: the goal of an archived chat waits and says so; a plan does not start beside an open goal', opt, async () => {
  const { L, P, go } = await held('away'), { rev } = (await send(L, 'PUT', '/api/chats/away', { id: 'away', title: 'T', createdAt: 1, updatedAt: 1, messages: [] })).body; const put = (archived, rev) => send(L, 'PUT', '/api/chats/away', { id: 'away', title: 'T', createdAt: 1, updatedAt: 2, archived, messages: [] }, { 'x-strata-base-rev': String(rev) });
  const Q = await L.open('away-plan', { folder: P.folder }); assert.match(JSON.stringify((await Q.send('/plan start', { planId: 'p' })).end ?? ''), /A goal is still open in this chat or folder/);
  await L.post('/api/goal/pause', { chatId: 'away' }); await L.rests('away'); await until(async () => !(await L.get('/api/chat/active')).turns.length, 'ended'); const set = await put(true, rev); assert.equal(set.status, 200, JSON.stringify(set.body)); go(); const n = L.asked.length;
  await L.post('/api/chat/queue', { sessionId: 'away', requestId: 'req-none', message: '/goal resume' }); await until(async () => (await L.goal('away')).run.why === 'This chat is put away', async () => JSON.stringify((await L.goal('away')).run), 20_000); assert.equal(L.asked.length, n);
  assert.equal((await put(false, set.body.rev)).status, 200); assert.equal((await L.rests('away')).rows[0].state, 'reached');
});

test('early: a Stop while the session of a goal still starts is on the disk before it is answered', opt, async t => {
  const L = await bench(t, { files }); L.play(/./, [READ, one, finish()]); L.goals.command('c', 'a.txt holds 1', { dir: L.dir, opts: { mode: 'bypass' } }); await until(() => L.agent.isRunning('c'), 'the session starts');
  const end = L.agent.stop('c'), { state, why } = L.goals.rows.runs()[0]; assert.deepEqual([state, why], ['paused', 'You stopped it']); await end; await sleep(500); assert.deepEqual([L.goals.view('c').run.state, L.asked.length], ['paused', 0]);
});

test('waiting: a message that waits behind a goal is still there after the app died, and a page gets it once', opt, async () => {
  const L = await lab(), left = [READ, HANG, READ, one, finish()]; L.play(/^waiting:/, () => left.shift());
  try {
    await L.start(); const P = await L.open('waiting', { files }); await P.send('/goal waiting: a.txt holds 1\ncheck: node t.mjs 1'); await until(() => L.hung && P.live?.requestId, 'it works'); assert.equal((await L.post('/api/chat/queue', { sessionId: 'waiting', requestId: P.live.requestId, message: 'SAY:the BLUE one' })).status, 200);
    await L.killHost(); P.close(); await L.start(); assert.deepEqual((await L.get('/api/chat/queue?sessionId=waiting')).queue.map(m => m.text), ['SAY:the BLUE one']); assert.equal((await L.rests('waiting')).rows[0].state, 'reached');
    await L.killHost(); await L.start(); const queue = async () => (await L.get('/api/chat/queue?sessionId=waiting')).queue.map(m => m.text); assert.deepEqual(await queue(), ['SAY:the BLUE one'], 'nobody was there: it waits');
    const Q = await L.open('waiting', { again: true }); await Q.reload(); assert.deepEqual(Q.messages.flatMap(m => m.frames.filter(f => f.type === 'queued-release')).flatMap(f => f.messages.map(m => m.text)), ['SAY:the BLUE one']); assert.deepEqual(await queue(), []);
    await L.killHost(); await L.start(); assert.deepEqual(await queue(), []);
  } finally { await L.close(); }
});

test('closing: the app closed in order in the middle of a goal, twice, is no sudden end: the goal goes on in its session and says why it was away', opt, async () => {
  const token = 'closing-'.repeat(5), L = await lab({ env: { STRATA_SHUTDOWN_TOKEN: token } }), left = [READ, HANG, READ, HANG, READ, one, finish()]; L.play(/^closing:/, () => left.shift());
  try {
    await L.start(); const P = await L.open('closing', { files }); await P.send('/goal closing: a.txt holds 1\ncheck: node t.mjs 1');
    for (const n of [1, 2]) { await until(() => L.hung === n, 'it works'); const c = L.child, gone = new Promise(r => c.once('exit', r)); assert.ok((await send(L, 'POST', '/api/control/shutdown', {}, { 'x-strata-shutdown': token })).status < 300); await gone; P.close(); await L.start(); }
    const { rows } = await L.rests('closing'); assert.deepEqual([rows[0].state, rows[0].part], ['reached', 1]); const raw = L.asked.at(-1).rec.raw; assert.match(raw, /This goal was interrupted: The app was closed/); assert.doesNotMatch(raw, /ended suddenly/);
  } finally { await L.close(); }
});

test('told: a page that did not follow the goal is woken for its end and gets it, once', opt, async () => {
  const L = await up(), P = await L.open('told', { files, attach: false }); L.play(/^told:/, [READ, one, finish()]); await P.send('/goal told: a.txt holds 1\ncheck: node t.mjs 1'); await L.rests('told');
  const id = P.wakes.at(-1); await until(() => P.wakes.filter(x => x === id).length === 2, () => 'woken at the start and at the end: ' + P.wakes); assert.match((await P.attach(id)).text, /Goal 1 reached: told/); assert.deepEqual((await L.get('/api/chat/active')).woken.filter(w => w.chatId === 'told'), [], 'once');
});

test('block: the turn of a goal does not start for a chat that is being deleted at this moment', opt, async t => {
  let away = false; const L = await bench(t, { files, lifecycle: () => ({ block: id => away && id === 'c' }) }); L.play(/./, [READ, one, finish()]); away = true; L.goals.command('c', 'a.txt holds 1', { dir: L.dir, opts: { mode: 'bypass' } });
  await until(() => /Restore this conversation/.test(L.goals.view('c').run.why ?? ''), () => JSON.stringify(L.goals.view('c'))); assert.equal(L.asked.length, 0);
});

test('one session: an end by the watchdog is the model, whatever the Harness says of the goal; an end that was saved stays the end', async () => {
  const run = async (out, phase, result = null, throws = null) => { const goal = { id: 'g', text: 'x', tries: [{}], part: 1, used: 0, steps: 0, files: [], result: null }; const agent = { status: () => ({}), endGoal: async () => {}, clean: t => t.replaceAll('KEY', '-'), goalOutcome: async () => ({ goal: { phase } }), runTurn: async o => { o.goal.onEvent({ type: 'tool/call', data: { name: 'pwsh', arguments: '{"command":"curl KEY"}' } }); goal.result = result; if (throws) throw throws; return { ended: Promise.resolve(out) }; } };
    const r = await createGoalRunner({ agent }).runGoal({ run: { chat: 'c', folder: process.cwd(), opts: {} }, goal, max: 40, card: {}, old: [], onStep: x => Object.assign(goal, x), onCall: () => {} }); assert.equal(goal.lastCall, 'pwsh curl -'); return r; };
  for (const phase of ['paused', 'active']) { const r = await run({ stalled: true, cancelled: true, failure: 'KEY', reason: { kind: 'aborted' } }, phase); assert.deepEqual([r.end, r.by, r.why], ['broken', 'engine', 'The model stopped answering']); }
  assert.equal((await run({ failure: 'no KEY' }, 'active')).why, 'no -'); assert.equal((await run({}, null, null, new Error('bad KEY'))).why, 'bad -'); assert.equal((await run({ stalled: true, reason: { kind: 'aborted' } }, 'complete', { label: 'look', why: 'seen' })).end, 'ended');
});
