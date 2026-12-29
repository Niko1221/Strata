// A goal of the engine beside others: a second chat in the folder, a second goal, a server that is down, words typed while it works. One host, a chat and folder for each case.
import test from 'node:test';
import assert from 'node:assert/strict';
import { CHECK, HANG, READ, bench, fail, finish, lab, skip, sleep, until, write } from './helpers/goal-rig.mjs';
const opt = { skip, timeout: 400_000 }, one = write('a.txt', 1);
let host = null; const up = () => (host ??= lab().then(L => L.start()));
test.after(async () => { if (host) await (await host).close(); });
const words = x => x.end?.message ?? x.text;
/** A goal whose model hangs at its second step until `go()`. */
async function held(id) {
  const L = await up(), P = await L.open(id, { files: { 'a.txt': '0', 't.mjs': CHECK } }), hung = L.hung; let hold = true;
  L.play(new RegExp('^' + id + ':'), k => [READ, hold ? HANG : one, one, finish()][Math.min(k, 3)]);
  await P.send(`/goal ${id}: a.txt holds 1\ncheck: node t.mjs 1`); await until(() => L.hung > hung && P.live, 'the goal runs'); return { L, P, go: () => { hold = false; } };
}

test('second: another chat in the folder is refused a goal and both chats can talk while the goal works', opt, async () => {
  const { L, P, go } = await held('second'), Q = await L.open('second-b', { folder: P.folder });
  assert.match(words(await Q.send('/goal second: b.txt exists')), /Another chat already works in this folder/);
  assert.match((await Q.send('SAY:hi')).text, /TALK ok/); assert.match((await P.send('SAY:still there')).text, /TALK ok/);
  assert.equal((await L.goal('second')).run.state, 'working'); assert.ok((await L.get('/api/chat/active')).turns.every(t => !/^goal:/.test(t.chatId)), 'the inner chat is never shown');
  // resumed at once, while the stopped turn still ends: it goes on all the same
  go(); await L.post('/api/goal/pause', { chatId: 'second' }); assert.equal((await L.goal('second')).run.why, 'You paused it');
  assert.equal((await P.send('/goal resume')).text, 'Going on.'); assert.equal((await L.rests('second', 60_000)).rows[0].state, 'reached');
});

test('typed: "/goal pause", "/goal" and "/goal clear" typed while the goal works are meant for the run, not for the model', opt, async () => {
  const { L, P, go } = await held('typed'), said = (path, message) => L.post('/api/chat/' + path, { sessionId: 'typed', requestId: P.live?.requestId, message });
  const now = await said('steer', '/goal'); assert.equal(now.status, 200, JSON.stringify(now)); assert.match(now.body.text, /^Working\. Goal 1/);
  const r = await said('steer', '/goal pause'); assert.equal(r.status, 200, JSON.stringify(r)); assert.match(r.body.text, /^Paused/);
  const run = await L.rests('typed'); assert.deepEqual([run.state, run.why], ['paused', 'You paused it']); await sleep(1000); assert.equal((await L.goal('typed')).run.state, 'paused', 'it stays paused');
  go(); assert.match((await P.send('/goal resume')).text, /Going on/); assert.equal((await L.rests('typed', 60_000)).rows[0].state, 'reached');
  assert.ok(L.asked.every(x => !/\/goal pause/.test(x.rec.raw)));
});

test('stop: the stop button pauses the run and nothing goes on by itself', opt, async () => {
  const { L, P } = await held('stop'), n = L.asked.length;
  const r = await L.post('/api/chat/stop', { sessionId: 'stop', requestId: P.live.requestId }); assert.equal(r.status, 200, JSON.stringify(r));
  const run = await L.rests('stop'); assert.deepEqual([run.state, run.why], ['paused', 'You stopped it']); await sleep(1500); assert.equal(L.asked.length, n);
});

test('stopfirst: "paused" is on the disk before the Harness is asked, so it holds also when no answer comes', opt, async t => {
  const L = await bench(t, { files: { 'a.txt': '0', 't.mjs': CHECK } }); L.play(/./, k => [READ, HANG][Math.min(k, 1)]);
  L.goals.command('c', 'a.txt holds 1\ncheck: node t.mjs 1', { dir: L.dir, opts: { mode: 'bypass' } }); await until(() => L.hung, 'the model hangs');
  const end = L.agent.stop('c'), { state, why } = L.goals.rows.runs()[0]; assert.deepEqual([state, why], ['paused', 'You stopped it']); await end;      // read before anything could answer
  await sleep(500); assert.equal(L.goals.view('c').run.state, 'paused');
});

test('mode: a goal whose chat goes to Read only stops', opt, async () => {
  const { L, P } = await held('mode'), r = await L.post('/api/chat/mode', { sessionId: 'mode', mode: 'plan', requestId: P.live.requestId }); assert.equal(r.status, 200, JSON.stringify(r));
  const run = await L.rests('mode'), n = L.asked.length; assert.equal(run.state, 'paused'); assert.match(run.why, /nothing starts in Read only/);
  await L.post('/api/chat/mode', { sessionId: 'mode', mode: 'bypass' }); await sleep(1500); assert.deepEqual([(await L.goal('mode')).run.state, L.asked.length], ['paused', n], 'a wider mode starts nothing');
});

test('gate: a second goal that breaks the first one is not reached', opt, async () => {
  const L = await up(), eq = "import { readFileSync } from 'node:fs'; const v = readFileSync('a.txt','utf8').trim(); if (v !== process.argv[2]) { console.log('Error: expected ' + process.argv[2] + ' got ' + v); process.exit(1); }";
  L.play(/^gate: two/, [READ, write('a.txt', 2), finish()]);
  const { P, run } = await L.run('gate', '1. gate: one\n   check: node eq.mjs 1\n2. gate: two\n   check: node eq.mjs 2', (k, api) => (/Goal: gate: two/.test(api.rec.raw) ? [READ, write('a.txt', 2), finish()] : [READ, one, finish()])[Math.min(k, 2)], { 'eq.mjs': eq });
  assert.deepEqual(run.rows.map(r => r.state), ['reached', 'parked']); assert.equal(run.state, 'done'); assert.match(run.rows[1].why, /eq\.mjs 1|expected 1/); assert.equal(P.file('a.txt'), '1', 'the first goal stands');
});

test('outage: a server that answers 503 for a while costs the goal nothing', opt, async () => {
  const L = await up(); let bad = 0; const { row } = await L.run('outage', 'outage: a.txt holds 1\ncheck: node t.mjs 1', k => (k === 1 && bad < 3 ? (bad++, fail(503)) : [READ, one, finish()][Math.min(k, 2)]));
  assert.equal(bad, 3); assert.deepEqual([row.state, row.steps, row.part], ['reached', 3, 1]);
});
