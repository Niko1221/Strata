// One goal of the engine in its own session: the real host, the real Harness, a scripted model. Each case has its own chat and folder in one host.
import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdirSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { READ, fail, finish, lab, skip, textOf, until, write } from './helpers/goal-rig.mjs';
const opt = { skip, timeout: 400_000 };
let host = null; const up = () => (host ??= lab().then(L => { mkdirSync(join(L.root, 'data/agent/home'), { recursive: true }); writeFileSync(join(L.root, 'data/agent/home/person-rules.md'), Array.from({ length: 12 }, (_, i) => `Rule ${i + 1}: answer in German`).join('\n')); return L.start(); }));
test.after(async () => { if (host) await (await host).close(); });
const goal = async (...a) => (await up()).run(...a), stuck = finish('stuck', 'I need the key.');

test('yes: a goal with a check is reached, in a session of its own; the answer of /goal names the check', opt, async () => {
  const { L, P, run, row, asked, answer } = await goal('yes', 'yes: a.txt holds 1\ncheck: node t.mjs 1', [READ, write('a.txt', 1), finish()]);
  assert.equal(answer.text, 'The goal is set. It starts now. Check: `node t.mjs 1`.');
  assert.equal(run.state, 'done'); assert.equal(run.rows.length, 1); assert.deepEqual([row.state, row.label, row.steps, row.n], ['reached', 'proved', 3, 1]);
  assert.match(row.why, /failed and passes now/); assert.equal(P.file('a.txt'), '1'); assert.equal(asked.length, 3);
  // the page followed the goal's turn, and hears of the run, never of the goal of one session
  await until(() => P.messages.some(m => m.wake && m.end), 'the page saw the end'); assert.equal(P.goals.at(-1).phase, 'complete');
  assert.ok(P.messages.flatMap(m => m.frames).every(f => f.type !== 'goal' && !f.goalPhase)); assert.ok(P.goals.every(g => g.run && !('rows' in g.run)), 'the ended goals do not go to every page with every step');
  assert.match((await P.send('SAY:hi')).text, /TALK ok/); assert.match(L.model.requests.at(-1).raw, /app_note[\s\S]*Goal 1 reached: yes: a.txt holds 1/, 'the chat hears once what the goals did');
  await P.send('SAY:hi'); assert.equal(L.model.requests.at(-1).raw.match(/<app_note>/g).length, 1);
});

test('the first request of a goal: 12 tools and finish, a short system text, all rules of the person', opt, async () => {
  const { asked } = await goal('rules', 'rules: a.txt holds 1\ncheck: node t.mjs 1', [READ, write('a.txt', 1), finish()]), { body, raw, tools } = asked[0].rec, system = textOf(body.messages[0]);
  assert.deepEqual(tools.toSorted(), ['edit', 'finish', 'glob', 'grep', 'job_kill', 'job_output', process.platform === 'win32' ? 'pwsh' : 'bash', 'read', 'result_range', 'web_fetch', 'web_search', 'write'].toSorted());
  assert.deepEqual(system.match(/Rule \d+/g), Array.from({ length: 12 }, (_, i) => `Rule ${i + 1}`)); assert.ok(system.length < 1600, `system ${system.length}`); assert.ok(raw.length < 11_500, `request ${raw.length}`);
  assert.match(raw, /Goal: rules: a.txt holds 1/); assert.match(raw, /It fails now/);
});

test('no: a check that never passes ends two tries after three equal failures each, what they wrote goes back, and the next goal begins from there', opt, async () => {
  const { run, asked, answer } = await goal('no', '1. no: never reached\n   check: node t.mjs 9\n2. no: later\n   check: node t.mjs 1', [READ, write('a.txt', 2), finish()]);
  assert.match(answer.text, /2 goals/); assert.match(answer.text, /node t\.mjs 9/);
  assert.equal(run.state, 'done', run.why); assert.deepEqual(run.rows.map(r => [r.state, r.end, r.n]), [['parked', 'same-failure', null], ['reached', null, 1]]); assert.equal(asked.length, 13); assert.match(asked[10].rec.raw, /It fails now/, 'the work of the first goal is gone');
});

test('none: without a check the best word is "please look"', opt, async () => {
  const { answer, run, row } = await goal('none', 'none: write b.txt', [write('b.txt', 'b'), finish()]);
  assert.match(answer.text, /No check\./); assert.equal(run.state, 'done'); assert.deepEqual([row.state, row.label, row.why], ['reached', 'look', 'Nothing checked it.']);
});

test('own: a test that the goal wrote is found and run by the app', opt, async () => {
  const { row } = await goal('own', 'own: add sum.mjs with a test', [write('sum.test.mjs', "import test from 'node:test'; import assert from 'node:assert'; import { sum } from './sum.mjs'; test('sum', () => assert.equal(sum(1, 2), 3));"), write('sum.mjs', 'export const sum = (a, b) => a + b;'), finish()]);
  assert.deepEqual([row.state, row.label], ['reached', 'broke']); assert.match(row.why, /Its test passes\. It failed before only because the name was new/);
});

test('green: a claim without work is refused once, then it is an answer and not a reached goal', opt, async () => {
  const { run, row, asked } = await goal('green', 'green: add d.txt\ncheck: node ok.mjs', [finish('done', 'Nothing to do.')], { 'ok.mjs': 'process.exit(0)' });
  assert.equal(run.state, 'done'); assert.equal(row.state, 'answered'); assert.equal(asked.length, 2);
});

test('error: one HTTP 400 does not end a goal and costs it no step', opt, async () => {
  let refused = false; const list = [READ, write('a.txt', '0.5'), write('a.txt', 1), finish()];
  const { row } = await goal('error', 'error: a.txt holds 1\ncheck: node t.mjs 1', k => (k === 2 && !refused ? (refused = true, fail(400)) : list[Math.min(k, 3)]));
  assert.ok(refused); assert.deepEqual([row.state, row.steps], ['reached', 4]);
});

test('env: a check sees no key and no name of the app', opt, async () => {
  const { asked, row } = await goal('env', 'env: a.txt holds 1\ncheck: node env.mjs', [write('b.txt', 1), finish(), stuck], { 'env.mjs': "const e = Object.entries(process.env).filter(([k, v]) => v && /KEY|TOKEN|SECRET|PASSW|STRATA|DSH/i.test(k) || /sk-test/.test(v)); console.log('Error: seen ' + e.length + ' ' + e.map(x => x[0]).join()); process.exit(1)" });
  assert.match(asked[2].last, /seen 0/); assert.deepEqual([row.state, row.end, row.n], ['kept', 'stuck', 1], 'it did no harm, so its work stays');
});
