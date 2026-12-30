// A goal or a list is paused and something else begins: a new plan, a second goal. What the bar does not show holds nobody up, and what it shows loses nothing.
import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import { join } from 'node:path';
import { rig, worker, finish, words, until, skip, files, json, LINE } from './helpers/plans-rig.mjs';

const said = f => words(f) + f.filter(x => x.type === 'error').map(x => x.message).join('');
const goalOf = r => r.bridge._debug().rt.gw.rpc('goals/get', { agentId: r.bridge.sessionOf('a') });
/** The first goal hangs at its first request (a list: at step 2) and is stopped there. Then the model works. */
async function paused(t, line, act = worker, before = () => {}) {
  let hold = true, asked = 0; const texts = [];
  const r = await rig(t, Object.assign(a => { texts.push(a.text); if (hold && a.step !== 1) { asked++; return null; } return act(a); }, { plan: act.plan }));
  r.type = async line => said(await r.say('goalCommand', { line })); r.texts = texts;
  const run = r.say('goalCommand', { line }); await until(() => asked); before(r); await r.bridge.stop('a'); await run; hold = false; texts.length = 0;
  return r;
}

test('a paused list, then /plan for something else: it is refused, the list stays and goes on', { skip }, async t => {
  const r = await paused(t, LINE); assert.match(words(await r.say('planCommand', { line: 'make the notes' })), /already has a goal that is not finished/);
  assert.equal(r.bridge.planState('a').title, 'Night work'); assert.equal(r.states(), 'paused done pending pending');
  await r.type('resume'); assert.equal(r.states(), 'done done done done'); assert.deepEqual(files(r), ['s1.txt', 's2.txt', 's3.txt']);
  assert.ok((await r.say('planCommand', { line: 'make the notes' })).some(x => x.type === 'plan' && x.event === 'proposed'), 'behind a finished list a plan is made');
});

/** A step whose last call fails twice: it is not accepted, and the list rests while the Harness holds a finished goal, which refuses no other one. */
for (const again of [false, true]) test(`a list rests between two steps${again ? ' and the app was started again' : ''}: another goal, another list and a new plan are refused, and it goes on where it was`, { skip }, async t => {
  let bad = true; const r = await rig(t, a => a.step === 2 && bad ? a.results.length ? finish(a.results.slice(1)) : ['read', { file_path: 'missing.txt' }] : worker(a));
  r.type = async line => said(await r.say('goalCommand', { line })); await r.type(LINE); bad = false;
  assert.equal(r.states(), 'paused done pending pending'); assert.equal((await goalOf(r)).phase, 'complete'); if (again) { await r.bridge.close(); r.bridge = r.make(); }
  for (const line of ['write the letter', 'Letters: 1. write the letter 2. write the envelope']) assert.match(await r.type(line), /already has a goal that is not finished/);
  assert.match(words(await r.say('planCommand', { line: 'make the notes' })), /already has a goal that is not finished/);
  assert.equal(r.states(), 'paused done pending pending'); assert.deepEqual(files(r), ['s1.txt']);
  await r.type('resume'); assert.equal(r.states(), 'done done done done');
});

test('Edit and Remove of a dialog that was opened a step ago: they mean the list that still runs', { skip }, async t => {
  let asked = false; const ids = []; const r = await rig(t, a => a.step === 2 ? (asked = true, null) : worker(a));
  const run = r.say('goalCommand', { line: LINE, onFrame: x => { if (x.type === 'goal' && x.goal?.id) ids.push(x.goal.id); } }); await until(() => asked && ids.some(id => id !== ids[0]));
  const act = (action, goalId, text) => r.bridge.goalControl({ chatId: 'a', action, goalId, text }).then(() => 'done', e => e.code);
  assert.equal(await act('edit', 'another goal', 'Day work'), 'goal-changed');
  assert.equal(await act('edit', ids[0], 'Day work'), 'done'); assert.equal(r.bridge.planState('a').title, 'Day work');
  assert.equal(await act('clear', ids[0]), 'done'); await run; assert.equal(await r.bridge.goalState('a'), null); assert.match(r.states(), /^stopped /);
});

test('empty replies far apart, each with a finished reply behind it, do not pause a goal; three in a row do', { skip }, async t => {
  let n = 0; const r = await rig(t, ({ results }) => { n++; return results.length ? finish(results.slice(1)) : n > 9 ? ['write', { file_path: 'letter.txt', content: 'x' }] : n % 3 === 1 ? `I look at part ${n} first.` : ''; });
  assert.match(said(await r.say('goalCommand', { line: 'write the letter' })), /says the goal is done/); assert.deepEqual(files(r), ['letter.txt']);
  const q = await rig(t, () => ''); assert.match(said(await q.say('goalCommand', { line: 'write the letter' })), /The model sent empty replies/);
});

/** What versions before 0.4.0 left behind: a new plan stands where a paused list was, and the Harness still holds the goal of its step. */
for (const how of ['rejected', 'left alone']) test(`a plan that replaced a paused list before, ${how}: Resume does not carry out the old step, and a new goal begins`, { skip }, async t => {
  const r = await paused(t, LINE), { id } = await goalOf(r); await r.bridge.close(); const [was] = json(r.plans);
  fs.writeFileSync(r.plans, JSON.stringify([{ ...was, title: 'Notes', source: 'plan', state: 'proposed', goalStarted: false, steps: [{ text: 'First thing', state: 'pending' }, { text: 'Second thing', state: 'pending' }], replaced: id }])); fs.writeFileSync(r.goals, '[]'); r.bridge = r.make();
  const plan = r.bridge.planState('a'); assert.equal(plan.title, 'Notes'); if (how === 'rejected') r.bridge.planControl({ chatId: 'a', planId: plan.id, action: 'reject' });
  assert.equal(await r.bridge.goalState('a'), null, 'the bar is empty');
  assert.match(await r.type('resume'), /There is no goal to continue/); assert.deepEqual([files(r), r.texts], [['s1.txt'], []], 'nothing of the old list ran');
  fs.rmSync(join(r.ws, 's1.txt'));   // the new list writes one of the same name, and a new Harness has not read the old one
  assert.match(await r.type(how === 'rejected' ? 'write the letter' : 'Letters: 1. write the letter 2. write the envelope'), how === 'rejected' ? /says the goal is done/ : /write the envelope — done/);
  assert.ok(r.texts.some(x => x.includes('write the letter')) && !r.texts.some(x => x.includes('Night work')));
});

for (const again of [false, true]) test(`a second goal is refused${again ? ' after a restart of the app' : ''}: the first one still knows of its red check`, { skip }, async t => {
  const r = await paused(t, 'mend the tests', worker, ({ bridge }) => {
    const see = (type, data) => bridge._debug().chats.get('a').proof.observe({ type, data });
    see('tool/call', { callId: 'x', name: 'bash', arguments: JSON.stringify({ command: 'node --test' }) });
    see('tool/result', { message: { toolCallId: 'x', content: [{ type: 'text', text: '# tests 1\n# fail 1\n[exit code: 1]' }] } });
  });
  if (again) { await r.bridge.close(); r.bridge = r.make(); }
  for (const line of ['something else', 'Other work: 1. write one 2. write two']) assert.match(await r.type(line), /already has a goal/);
  assert.match(await r.type('resume'), /“node --test” failed and was not run again\./);
});

test('during /plan the model cannot end the paused goal of the person, nor make one', { skip }, async t => {
  const calls = [];
  const plan = ({ results }) => { calls.push(results.at(-1)); const end = results.length < 2 ? finish(results) : null; return Array.isArray(end) ? end : results.length < 3 ? ['create_goal', { objective: 'a goal of the model' }] : null; };
  const r = await paused(t, 'write the letter', Object.assign(a => worker(a), { plan }));
  await r.say('planCommand', { line: 'make the notes' });
  assert.deepEqual(calls.slice(2).map(x => /only makes a plan/.test(x)), [true, true]); assert.equal(r.states(), 'proposed pending pending pending');
  assert.equal((await goalOf(r)).phase, 'paused'); assert.match(await r.type('resume'), /says the goal is done/);
});

test('the note of a Time-skip version reaches its steps whole', { skip }, async t => {
  const texts = [], r = await rig(t, a => { texts.push(a.text); return worker(a); }); await r.say('planCommand', { line: 'make the notes' });
  r.bridge.setPlanBriefing('a', 'It lies outside the folder: ' + 'data/raw, '.repeat(80) + 'read the notes first.');
  await r.say('planGoal', { planId: r.bridge.planState('a').id, once: true }); assert.match(texts[0], /It lies outside the folder: .*read the notes first\./);
});

test('the answer to the creation of a goal is lost: the goal does not work on unseen', { skip }, async t => {
  let goals = 0; const r = await rig(t, () => { goals++; return null; }); await r.say('planCommand', { line: 'make the notes' });
  const { gw } = r.bridge._debug().rt, rpc = gw.rpc;
  gw.rpc = async function (method, ...rest) { const made = await rpc.call(this, method, ...rest); if (method !== 'goals/create') return made; await until(() => goals); throw Object.assign(new Error('gone'), { code: 'ECONNRESET' }); };
  await r.say('goalCommand', { line: 'write the letter' }); gw.rpc = rpc;
  assert.notEqual((await goalOf(r)).phase, 'active');
});

test('a key that the model server refuses is not tried again', { skip }, async t => {
  let asked = 0; const r = await rig(t, () => { asked++; return { status: 401 }; });
  await r.say('goalCommand', { line: 'write the letter' }); const once = asked;
  assert.ok(once > 0 && once < 3, `asked ${once} times`); assert.notEqual((await goalOf(r)).phase, 'active');
});
