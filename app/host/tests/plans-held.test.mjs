// The files of lists and goals are held by another program or damaged: no half done list is lost, no single step is called the whole goal, and the answers are true.
import fs from 'node:fs';
import { syncBuiltinESMExports } from 'node:module';
import { join } from 'node:path';
import test from 'node:test';
import assert from 'node:assert/strict';
import { createAgentBridge } from '../server/agent/agent-bridge.mjs';
import { rig, worker, words, until, folder, skip, unwritable, unreadable } from './helpers/plans-rig.mjs';

const json = file => JSON.parse(fs.readFileSync(file, 'utf8')), HELD = /Another program is using the file with your plans/;

// ---- without the Harness: the files are written by hand ---------------------------------------------------------------------------

const step = (id, state) => ({ id, text: 'write ' + id, detail: '', state, summary: null, goalId: 'g-' + id });
const list = (state = 'paused', states = ['done', 'pending', 'pending']) => ({ id: 'p', chatId: 'a', title: 'Old work', request: '', source: 'goal', state, goalStarted: true, updatedAt: '2026-01-01T00:00:00.000Z', steps: states.map((s, i) => step('s' + (i + 1), s)) });
const goal = (more = {}) => ({ chatId: 'a', title: '', steps: [], request: { id: 'g-s2', objective: 'Old work', phase: 'paused', step: { index: 2, total: 3, text: 'write s2' }, ...more } });
/** A bridge over a list whose step 1 is done, as after a new start of the app. `hold` makes a file unreadable before the start. */
function started(t, { plan = list(), saved = goal(), hold = null } = {}) {
  const dir = folder(t), files = { plans: join(dir, 'agent', 'plans.json'), goals: join(dir, 'agent', 'goals.json') }; fs.mkdirSync(join(dir, 'agent'));
  fs.writeFileSync(files.plans, typeof plan === 'string' ? plan : JSON.stringify([plan])); fs.writeFileSync(files.goals, JSON.stringify([saved]));
  const free = hold && unreadable(files[hold]), bridge = createAgentBridge({ dataDir: dir, localInstances: () => [], connections: () => [] });
  t.after(() => bridge.close());
  const run = how => async more => { const f = []; await bridge[how]({ chatId: 'a', workspacePath: dir, mode: 'bypass', onFrame: x => f.push(x), ...more }); return words(f); };
  return { ...files, free, bridge, type: line => run('goalCommand')({ line }), start: run('planGoal') };
}

test('plans.json is held at the start: Resume, Start, Approve and Remove goal say so and do nothing, and go on when it is free', async t => {
  const r = started(t, { hold: 'plans' });
  assert.deepEqual((await r.bridge.goalState('a')).step, { index: 2, total: 3, text: 'write s2' });
  assert.match(await r.type('resume'), HELD); assert.match(await r.start({ planId: 'p' }), HELD);
  for (const action of ['approve', 'reject', 'edit']) assert.throws(() => r.bridge.planControl({ chatId: 'a', planId: 'p', action, steps: ['x'] }), HELD);
  for (const line of ['clear', 'complete', 'edit other words']) assert.match(await r.type(line), HELD, line);
  await assert.rejects(r.bridge.goalControl({ chatId: 'a', action: 'clear' }), HELD);
  r.free();
  assert.match(await r.type('edit New words'), /now reads: "New words"/); assert.equal(r.bridge.planState('a').amended, 'New words');
  assert.match(await r.type('clear'), /cleared/); assert.equal(r.bridge.planState('a').state, 'stopped');
});

test('the list of a goal is lost: Resume says so instead of doing one step and calling the goal done', async t => {
  for (const plan of ['[{"chatId":', { ...list('proposed', ['pending', 'pending']), goalStarted: false }]) {
    const r = started(t, { plan });
    const said = await r.type('resume'); assert.match(said, /The list of this goal is no longer there.*\/goal clear/);
    assert.ok(Object.values(json(new URL('../src/locales/en.json', import.meta.url))).includes(said), 'the page can translate it');
    assert.equal((await r.bridge.goalState('a')).phase, 'paused');
    assert.match(await r.type('clear'), /cleared/); assert.equal(await r.bridge.goalState('a'), null);
  }
});

test('goals.json is held at the start: no answer says that there is no goal', async t => {
  const r = started(t, { plan: '[]', saved: goal({ step: undefined }), hold: 'goals' });
  for (const line of ['', 'status', 'pause', 'clear', 'complete', 'edit other words', 'resume']) assert.match(await r.type(line), /Another program is using the file with your goals/, '/goal ' + line);
  r.free();
  assert.match(await r.type(''), /The goal "Old work" is paused/); assert.match(await r.type('clear'), /cleared/); assert.match(await r.type('clear'), /no goal in this chat/);
});

test('what the person does to the goal while nothing can be saved stays done, and is saved later', async t => {
  const r = started(t), free = [unwritable(r.plans), unwritable(r.goals)];
  assert.match(await r.type('clear'), /cleared/);
  assert.equal(r.bridge.planState('a').state, 'stopped'); assert.equal(await r.bridge.goalState('a'), null);
  free.forEach(f => f());
  await until(() => json(r.plans)[0].state === 'stopped' && json(r.goals).length === 0);
  const s = started(t, { plan: '[]', saved: goal({ step: undefined }) }), open = unwritable(s.goals);
  assert.match(await s.type('edit New words'), /New words/); assert.equal((await s.bridge.goalState('a')).objective, 'New words');
  open(); await until(() => json(s.goals)[0].request.objective === 'New words');
});

test('all steps were done when the app was closed: the goal bar is empty', async t => {
  assert.equal(await started(t, { plan: list('running', ['done', 'done', 'done']) }).bridge.goalState('a'), null);
});

// ---- with the real Harness and a scripted model -----------------------------------------------------------------------------------

test('a new list or plan that comes while nothing can be saved: the list before it comes back, a replaced goal goes', { skip }, async t => {
  let hold = true, free = null;
  const r = await rig(t, a => a.step === 2 && hold ? null : worker(a)), run = r.say('goalCommand', { line: 'Old work: 1. write one 2. write two 3. write three' });
  await until(() => r.bridge.planState('a')?.steps[1].state === 'running'); await r.bridge.stop('a'); await run; hold = false;
  assert.equal(r.states(), 'paused done pending pending');
  r.onPlan = (id, event, plan) => { if (event === 'approved' && plan.title === 'New work') free = unwritable(r.plans); };
  assert.match(words(await r.say('goalCommand', { line: 'New work: 1. paint one 2. paint two' })), /already has a goal/, 'a half done list gives its place to nobody');
  await r.say('goalCommand', { line: 'resume' }); assert.equal(r.states(), 'done done done done'); await until(() => json(r.plans)[0].state === 'done');
  for (const chatId of ['a', 'b']) {
    const f = await r.say('goalCommand', { chatId, line: 'New work: 1. paint one 2. paint two' }), error = f.findLast(x => x.type === 'error');
    assert.match(error.message, /^The plan could not be saved\./); assert.notEqual(error.details, error.message, 'the details name the real reason'); assert.match(error.details, /plans\.json\.new/);
    assert.equal(r.states(), 'done done done done'); assert.equal(r.bridge.planState('b'), null);
    free(); await until(() => { const saved = json(r.plans); return saved.length === 1 && saved[0].title === 'Old work' && saved[0].state === 'done'; });
  }
  // A new plan takes the place of the old list. Its own save holds, the note about the old goal comes too late for the file.
  const { renameSync } = fs, put = fn => { fs.renameSync = fn; syncBuiltinESMExports(); }; r.onPlan = null;
  put((from, to) => { renameSync(from, to); if (to === r.plans) { put(renameSync); free = unwritable(r.plans); } });
  const f = await r.say('planCommand', { line: 'make the notes' });
  assert.ok(f.some(x => x.type === 'plan' && x.event === 'proposed'), 'the card is shown'); assert.doesNotMatch(words(f), /could not be saved/);
  assert.ok(r.bridge.planState('a').replaced); free(); await until(() => json(r.plans)[0].replaced);
  await r.say('planGoal', { planId: r.bridge.planState('a').id }); assert.equal(r.states(), 'done done done done');
});

test('a list that runs by itself waits for its file: a lock of some seconds, and Stop meanwhile', { skip }, async t => {
  let free = null, tries = 0;   // the very first try of step 1 only looks for a file that is not there: it is not accepted, and tried once more
  const r = await rig(t, a => { if (!a.results.length) tries += 1; return tries === 1 && !a.results.length ? ['read', { file_path: 'missing.txt' }] : worker(a); });
  const atFirst = x => { if (x.type === 'plan-step' && x.state === 'running' && !free) free = unwritable(r.plans); };
  const f = await r.say('goalCommand', { line: 'Night work: 1. write one 2. write two 3. write three', onFrame: x => { atFirst(x); if (/The plan cannot be saved right now/.test(x.text ?? '')) setTimeout(free, 2500); } });
  assert.equal(r.states(), 'done done done done'); assert.match(words(f), /Trying once more/); assert.doesNotMatch(words(f), /stopped|could not/); assert.ok(f.some(x => x.type === 'status' && x.text === 'The plan cannot be saved right now. Trying again…'));
  assert.deepEqual(fs.readdirSync(r.ws).sort(), ['s1.txt', 's2.txt', 's3.txt']);
  free = null; let stopped = null; for (const file of fs.readdirSync(r.ws)) fs.rmSync(join(r.ws, file));
  const g = await r.say('goalCommand', { chatId: 'b', line: 'Two: 1. write one 2. write two', onFrame: x => { atFirst(x); if (/The plan cannot be saved right now/.test(x.text ?? '')) stopped ??= r.bridge.stop('b'); } });
  await stopped; assert.equal(r.states('b'), 'paused done pending'); assert.doesNotMatch(words(g), /could not be saved/);
  free(); await new Promise(ok => setTimeout(ok, 2500)); const kept = json(r.plans).find(p => p.chatId === 'b'); assert.deepEqual([kept.state, kept.steps[1].state, kept.steps[1].goalId], ['paused', 'pending', undefined], 'the file: nothing of step 2 began behind the Stop'); assert.deepEqual(fs.readdirSync(r.ws), ['s1.txt']);
  await r.say('goalCommand', { chatId: 'b', line: 'resume' }); assert.equal(r.states('b'), 'done done done');
});

test('a correction typed into a running step is kept while nothing can be saved', { skip }, async t => {
  let go, came; const typed = new Promise(ok => { go = ok; }), asked = new Promise(ok => { came = ok; });
  const r = await rig(t, async a => { if (a.step === 1 && !a.results.length) { came(); await typed; } return worker(a); }, { env: { ...process.env, STRATA_AGENT_PLAN_BRIEF: '1' } });
  const run = r.say('goalCommand', { line: 'Make it: 1. write one 2. write two' });
  await asked; const free = unwritable(r.plans);
  await r.bridge.steerMessage({ chatId: 'a', text: 'Use British spelling.' }); go();
  await until(() => r.bridge.planState('a').steps[0].correction); free(); await run;
  assert.equal(r.states(), 'done done done'); assert.equal(json(r.plans)[0].steps[0].correction, 'Use British spelling.');
});
