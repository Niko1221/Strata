// The list of a goal is lost, or its file is held: no single step is ever run as the whole goal, and no unfinished list is called complete.
import fs from 'node:fs';
import test from 'node:test';
import assert from 'node:assert/strict';
import { rig, worker, finish, words, until, skip, unreadable, unwritable, inWait, damage, json, files, LINE, WAITS } from './helpers/plans-rig.mjs';

const GONE = /The list of this goal is no longer there/;

/** Step 1 of a list is done, step 2 was stopped, and the app is closed. `change` works on its files, then the app starts again. */
async function reopened(t, change) {
  let hold = true, talk = false;
  const r = await rig(t, a => talk ? 'Hello.' : a.step === 2 && hold ? null : worker(a));
  const run = r.say('goalCommand', { line: LINE });
  await until(() => r.bridge.planState('a')?.steps[1].state === 'running'); await r.bridge.stop('a'); await run; hold = false;
  await r.bridge.close(); r.free = change(r); r.bridge = r.make();
  r.type = async line => words(await r.say('goalCommand', { line }));
  r.hello = async () => { talk = true; await r.say('runTurn', { message: 'hello' }); talk = false; };
  return r;
}
/** As a kill at work leaves goals.json: the goal is still active. */
const killed = r => { const [g] = json(r.goals); g.request.phase = 'active'; fs.writeFileSync(r.goals, JSON.stringify([g])); };
/** Steps 1 and 2 of 3 are done and the list is paused before its last one. Then the app is closed, and `change` works on its files. */
async function pausedBeforeLast(t, change) {
  let talk = false; const r = await rig(t, a => talk ? 'Hello.' : worker(a));
  const { free } = await inWait(r, 2, () => r.bridge.goalControl({ chatId: 'a', action: 'pause' }));
  await r.bridge.close(); free(); r.free = change(r); r.bridge = r.make();
  r.type = async line => words(await r.say('goalCommand', { line }));
  r.hello = async () => { talk = true; const f = await r.say('runTurn', { message: 'hello' }); talk = false; return f; };
  return r;
}

test('the list is lost: after Pause, a new plan or a message Resume still does not run one step as the whole goal; new words are a whole goal', { skip }, async t => {
  const r = await reopened(t, damage);
  assert.match(await r.type('resume'), GONE);
  assert.match(await r.type('pause'), /The goal "Night work" is paused/, 'its name, not the instruction of the step'); assert.match(await r.type('resume'), GONE);
  assert.match(words(await r.say('planCommand', { line: 'make the notes' })), /already has a goal/);
  assert.match(await r.type('pause'), /The goal "Night work" is paused/); assert.match(await r.type('resume'), GONE); assert.deepEqual(files(r), ['s1.txt']);
  assert.match(await r.type('edit Write the rest'), /now reads: "Write the rest"/);
  const goal = await r.bridge.goalState('a'); assert.deepEqual([goal.objective, goal.phase, goal.step], ['Write the rest', 'paused', undefined]);
  assert.match(await r.type('resume'), /says the goal is done/);
});

test('the app was killed at work and the list is lost: a message does not turn its step into the whole goal', { skip }, async t => {
  const r = await reopened(t, r => { killed(r); damage(r); });
  await r.hello(); assert.deepEqual(json(r.goals)[0].request.step, { index: 2, total: 3, text: 'write two' });
  assert.match(await r.type('resume'), GONE); assert.deepEqual(files(r), ['s1.txt']);
  assert.match(await r.type('complete'), /marked complete/); assert.deepEqual(json(r.goals), []);
});

test('the app was killed at work and the list is held: a message and Resume run nothing, and later the list goes on', { skip }, async t => {
  const r = await reopened(t, r => { killed(r); return unreadable(r.plans); });
  await r.hello(); assert.match(await r.type('resume'), /Another program is using the file with your plans/); assert.deepEqual(files(r), ['s1.txt']);
  r.free(); await until(() => r.states()); assert.equal(r.states(), 'paused done pending pending');
  await r.type('resume'); assert.equal(r.states(), 'done done done done'); assert.deepEqual(files(r), ['s1.txt', 's2.txt', 's3.txt']);
});

test('the list is lost while it stood before its last step: a message does not make the goal complete, and new words are refused with the reason', { skip }, async t => {
  const r = await pausedBeforeLast(t, damage), f = await r.hello();
  assert.ok(!f.some(x => x.type === 'goal' && x.goal?.phase === 'complete')); assert.deepEqual(json(r.goals)[0].request.step, { index: 3, total: 3, text: 'write three' });
  assert.match(await r.type(''), /The goal "Night work" is paused/); assert.match(await r.type('resume'), GONE);
  assert.match(await r.type('edit Write the rest'), GONE, 'not "This goal is over"'); assert.deepEqual(files(r), ['s1.txt', 's2.txt']);
  assert.match(await r.type('clear'), /cleared/); assert.deepEqual(json(r.goals), []);
});

test('the list is held while it stood before its last step: a message changes nothing, and later the last step runs', { skip }, async t => {
  const r = await pausedBeforeLast(t, r => unreadable(r.plans)); await r.hello();
  assert.match(await r.type(''), /The goal "Night work" is paused/); assert.equal(json(r.goals).length, 1);
  r.free(); await until(() => r.states()); await r.type('resume'); assert.equal(r.states(), 'done done done done');
});

test('the list is lost after its last step: the goal is complete', { skip }, async t => {
  let done = false; const r = await rig(t, a => done ? 'Hello.' : worker(a)); await r.say('goalCommand', { line: LINE }); done = true;
  const goal = await r.bridge.goalState('a'); assert.equal(goal.phase, 'complete'); await r.bridge.close();
  // The app died after the last step and before goals.json was saved.
  fs.writeFileSync(r.goals, JSON.stringify([{ id: 'x', chatId: 'a', title: '', steps: [], request: { ...goal, objective: 'Night work', phase: 'active', step: { index: 3, total: 3, text: 'write three' } } }])); damage(r); r.bridge = r.make();
  await r.say('runTurn', { message: 'hello' }); assert.deepEqual(json(r.goals), []);
  const edit = words(await r.say('goalCommand', { line: 'edit Write the rest' })); assert.match(edit, /This goal is over/); assert.doesNotMatch(edit, GONE, 'nothing is missing: the goal is over');
});

for (const [name, change] of [['lost', damage], ['held', r => unreadable(r.plans)]]) test(`the last step was reported twice and not accepted, then the list is ${name}: the goal stays paused`, { skip }, async t => {
  let talk = false; const r = await rig(t, a => talk ? 'Hello.' : a.step === 3 ? (a.results.length ? finish(a.results.slice(1)) : ['read', { file_path: 'nothing-here.txt' }]) : worker(a));
  await r.say('goalCommand', { line: LINE }); assert.equal(r.states(), 'paused done done pending');
  await r.bridge.close(); const free = change(r); r.bridge = r.make(); talk = true;
  const f = await r.say('runTurn', { message: 'hello' }), type = async line => words(await r.say('goalCommand', { line }));
  assert.ok(!f.some(x => x.type === 'goal' && x.goal?.phase === 'complete')); assert.deepEqual(json(r.goals)[0].request.step, { index: 3, total: 3, text: 'write three' });
  assert.match(await type(''), /The goal "Night work" is paused/); assert.match(await type('resume'), name === 'lost' ? GONE : /Another program is using the file with your plans/);
  assert.deepEqual(files(r), ['s1.txt', 's2.txt']);
  if (name === 'held') { free(); await until(() => r.states()); assert.equal(r.states(), 'paused done done pending'); }
  else { assert.match(await type('complete'), /marked complete/, 'the person may say so'); assert.deepEqual(json(r.goals), []); }
});

// Until the second try begins the Harness calls the goal of the last step complete. While plans.json is held that lasts up to a minute, and the app may end in it.
for (const ends of ['is closed', 'dies']) for (const [name, change] of [['lost', damage], ['held', r => unreadable(r.plans)]]) test(`the last step was not accepted once, the app ${ends} before its second try, then the list is ${name}: the goal stays paused`, { skip }, async t => {
  let talk = false, free = null, then = null; const r = await rig(t, a => talk ? 'Hello.' : a.step === 3 ? (a.results.length ? finish(a.results.slice(1)) : ['read', { file_path: 'nothing-here.txt' }]) : worker(a));
  const run = r.say('goalCommand', { line: LINE, onFrame: x => {
    if (x.type === 'plan-step' && x.state === 'running' && x.index === 3) free ??= unwritable(r.plans);
    if (WAITS.test(x.text ?? '')) then ??= [r.goals, r.plans].map(file => [file, fs.readFileSync(file)]);
  } });
  await until(() => then); await r.bridge.close(); await run.catch(() => {}); free();
  if (ends === 'dies') for (const [file, bytes] of then) fs.writeFileSync(file, bytes);
  const back = change(r); r.bridge = r.make(); talk = true;
  const f = await r.say('runTurn', { message: 'hello' }), type = async line => words(await r.say('goalCommand', { line }));
  assert.ok(!f.some(x => x.type === 'goal' && x.goal?.phase === 'complete')); assert.deepEqual(json(r.goals)[0].request.step, { index: 3, total: 3, text: 'write three' });
  assert.match(await type(''), /The goal "Night work" is paused/); assert.match(await type('resume'), name === 'lost' ? GONE : /Another program is using the file with your plans/); assert.deepEqual(files(r), ['s1.txt', 's2.txt']);
  if (name === 'held') { back(); await until(() => r.states()); assert.equal(r.states(), 'paused done done pending'); }
});

for (const brief of [false, true]) test(`the list and the saved goal are both lost: Resume runs nothing${brief ? ' (short form of the steps)' : ''}`, { skip }, async t => {
  if (brief) { process.env.STRATA_AGENT_PLAN_BRIEF = '1'; t.after(() => { delete process.env.STRATA_AGENT_PLAN_BRIEF; }); }
  const r = await reopened(t, r => { damage(r); damage({ plans: r.goals }); });
  const resume = async () => { const f = await r.say('goalCommand', { line: 'resume' }); return f.find(x => x.type === 'error')?.message ?? words(f); };
  assert.match(await resume(), GONE); assert.deepEqual(files(r), ['s1.txt']);
  assert.match(await r.type(''), /The goal "Night work" is paused/); assert.match(await resume(), GONE);
  const goal = await r.bridge.goalState('a'); assert.deepEqual(goal.step, { index: 2, total: 3, text: 'write two' });
  assert.match(await r.type('edit Write the rest'), /now reads/); assert.match(await r.type('resume'), /says the goal is done/);
});

test('a saved goal of a lost list is not taken for another goal that the chat has now', { skip }, async t => {
  let hold = true, asked = false; const r = await rig(t, () => { asked = true; return hold ? null : 'Hello.'; });
  const run = r.say('goalCommand', { line: 'write the notes' }); await until(() => asked); await r.bridge.stop('a'); await run; hold = false; await r.bridge.close();
  const [g] = json(r.goals); fs.writeFileSync(r.goals, JSON.stringify([{ ...g, request: { ...g.request, id: 'older', objective: 'Night work', phase: 'active', step: { index: 2, total: 3, text: 'write two' } } }])); r.bridge = r.make();
  await r.say('runTurn', { message: 'hello' }); const goal = await r.bridge.goalState('a'); assert.deepEqual([goal.objective, goal.phase, goal.step], ['write the notes', 'paused', undefined]);
});
