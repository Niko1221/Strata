// Time-skip v2: plan, lever, A all the way, B forked at the lever with an improvement plan, compare, keep.
import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdtempSync, mkdirSync, rmSync, writeFileSync, readFileSync, existsSync, readdirSync, symlinkSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { startScriptedWorker } from './helpers/scripted-worker.mjs';
import { box, put, same } from './helpers/timeskip-box.mjs';
import { createAgentBridge } from '../server/agent/agent-bridge.mjs';
import { resolveHarness } from '../server/agent/harness-runtime.mjs';
import { isViewStep, stepObjective } from '../server/agent/plan.mjs';
import { UNATTENDED, createForkTimeskip, leverPrompt, parseLever, defaultLever, improvementPrompt, copyProject } from '../server/timeskip-fork.mjs';

const HARNESS = process.env.STRATA_HARNESS_DIR;
const skip = !HARNESS || !resolveHarness({ env: process.env }).ok ? 'STRATA_HARNESS_DIR is not set to a built Harness' : false;

test('the lever answer is read strictly; a bad answer gets a fixed rule with its reason said plainly', () => {
  assert.deepEqual(parseLever('Sure! {"step": 3, "why": "The shape is set here."} done', 5), { step: 3, why: 'The shape is set here.' });
  assert.equal(parseLever('{"step": 1, "why": "x"}', 5), null, 'never step 1');
  assert.equal(parseLever('{"step": 9, "why": "x"}', 5), null);
  assert.equal(parseLever('no json', 5), null);
  assert.equal(parseLever('{"step": 2}', 5).why.length > 5, true);
  const steps = ['Look around', 'Write the page', 'Add controls', 'Check it'].map(text => ({ text }));
  const d = defaultLever(steps);
  assert.deepEqual([d.step, d.defaulted], [3, true]); assert.match(d.why, /default rule/);
  assert.ok(defaultLever([{ text: 'a' }, { text: 'b' }, { text: 'c' }]).step >= 2);
  assert.match(leverPrompt('make x', steps), /ONE biggest lever/); assert.match(leverPrompt('make x', steps), /"step"/);
  const ip = improvementPrompt({ request: 'make x', steps, lever: { step: 3, why: 'shape' }, doneSummaries: ['1. Look around: done.'] });
  assert.match(ip, /IMPROVEMENT PLAN/); assert.match(ip, /Steps 1 to 2 are done/); assert.match(ip, /shape/); assert.match(ip, /\.timeskip\/context\.md/);
});

test('copyProject leaves out dependency and VCS folders', () => {
  const dir = mkdtempSync(join(tmpdir(), 'strata-cp-'));
  try {
    const from = join(dir, 'p'); mkdirSync(join(from, 'node_modules'), { recursive: true }); mkdirSync(join(from, 'src'), { recursive: true }); mkdirSync(join(from, '.git'));
    writeFileSync(join(from, 'node_modules', 'x.js'), 'x'); writeFileSync(join(from, 'src', 'a.txt'), 'a'); writeFileSync(join(from, '.git', 'h'), 'h');
    mkdirSync(join(from, '.strata', 'attachments'), { recursive: true }); writeFileSync(join(from, '.strata', 'attachments', 'spec.pdf'), 'p'); writeFileSync(join(from, '.strata', 'other'), 'o');
    copyProject(from, join(dir, 'c')); copyProject(join(dir, 'c'), join(dir, 'b')); assert.deepEqual(readdirSync(join(dir, 'b', '.strata'), { recursive: true }).sort(), ['attachments', join('attachments', 'spec.pdf')], 'a PDF that the request names is there, in B too');
    assert.ok(existsSync(join(dir, 'c', 'src', 'a.txt'))); assert.ok(!existsSync(join(dir, 'c', 'node_modules'))); assert.ok(!existsSync(join(dir, 'c', '.git')));
  } finally { rmSync(dir, { recursive: true, force: true }); }
});

test('Keep and "Put the original back" leave what the person wrote during the run; a file that both changed is refused, and nothing is written', t => {
  const old = { 'notes.txt': 'old', 'page.html': 'old', 'end.txt': 'old' }, b = { 'notes.txt': 'old', 'page.html': 'by B', 'end.txt': 'by B' }, mine = { 'notes.txt': 'two hours of own work', 'my.txt': 'a new file' };
  const x = box(t, old, b, old), ts = x.open();
  put(x.ws, mine);
  assert.equal(ts.apply(x.keep).applied, 'b'); same(x.ws, { ...b, ...mine }, 'kept');
  assert.deepEqual(ts.apply(x.restore), { restored: true }); same(x.ws, { ...old, ...mine }, 'put back');
  put(x.ws, { 'page.html': 'by me' });
  assert.throws(() => ts.apply(x.keep), /refusing to overwrite: page\.html changed/); same(x.ws, { ...old, ...mine, 'page.html': 'by me' }, 'refused');
});

test('a file that the version removed or renamed goes with Keep, unless the person changed it, and comes back with "Put the original back"', t => {
  const old = { 'old.js': 'code', 'other.js': 'code' }, b = { 'new.js': 'code', 'other.js': 'code' }, x = box(t, old, b, old), ts = x.open();
  ts.apply(x.keep); same(x.ws, b, 'kept'); ts.apply(x.restore); same(x.ws, old, 'put back');
  put(x.ws, { 'old.js': 'by me' });
  assert.throws(() => ts.apply(x.keep), /refusing to overwrite: old\.js changed/); same(x.ws, { ...old, 'old.js': 'by me' }, 'refused');
});

async function rig(t, slots, opts = {}) {
  const worker = await startScriptedWorker({});
  const dir = mkdtempSync(join(tmpdir(), 'strata-tsf-'));
  const project = join(dir, 'project'); mkdirSync(project); writeFileSync(join(project, 'keep.txt'), 'original');
  const bridge = createAgentBridge({ dataDir: join(dir, 'data'), localInstances: () => [{ id: 'i', label: 'S', baseUrl: worker.url, modelId: 'scripted-model', context: 32768, slots }], connections: () => [], env: process.env, startTimeoutMs: 90_000 });
  const events = [];
  const ts = createForkTimeskip({ agent: bridge, dir: join(dir, 'ts'), notify: (type, data) => events.push(data), ...opts });
  t.after(async () => { await bridge.close(); await worker.close(); try { rmSync(dir, { recursive: true, force: true, maxRetries: 3 }); } catch { /* best effort */ } });
  return { ts, events, project, dir, worker, bridge };
}
const until = async (fn, ms = 90_000) => { const t0 = Date.now(); while (Date.now() - t0 < ms) { const v = fn(); if (v) return v; await new Promise(r => setTimeout(r, 100)); } throw new Error('timed out'); };

test('plan -> lever (with its why) -> A runs every step -> B forks after step 1 with an improvement plan -> A and B are compared, and Keep B changes the folder', { skip }, async (t) => {
  const r = await rig(t, 2);
  const run = r.ts.start({ prompt: 'SCRIPT:planreply', workspace: r.project, choice: { instanceId: 'i' }, slots: 2 });
  assert.ok(['queued', 'checkpointing'].includes(run.phase), 'a run starts at once and does not wait for the work');
  const done = await until(() => { const s = r.ts.status(run.id); return ['completed', 'failed'].includes(s.phase) ? s : null; });
  assert.equal(done.phase, 'completed', done.error);
  assert.equal(done.plan.steps.length, 3);
  assert.deepEqual([done.lever.step, done.lever.total, done.lever.defaulted], [2, 3, false]); assert.match(done.lever.why, /layout/);
  assert.deepEqual([done.a.state, done.a.step, done.a.total], ['done', 3, 3]);
  assert.equal(done.b.state, 'done'); assert.equal(done.b.plan.length, 2);
  assert.equal(done.needsUserReview, true);
  assert.match(done.activity.text, /^Both versions are ready/); assert.equal(done.b.note ?? null, null, 'no stale warning when B finished');
  assert.deepEqual(done.labels, { original: 'A', updated: 'B' });
  // events told the story in order
  const phases = r.events.map(e => e.phase);
  assert.ok(phases.indexOf('checkpointing') < phases.indexOf('generating') && phases.indexOf('generating') < phases.indexOf('completed'));
  assert.ok(r.events.some(e => e.lever && e.lever.step === 2), 'the lever and its reason were sent');
  assert.ok(r.events.some(e => e.a?.line && / — /.test(e.a.line)) && r.events.some(e => e.b?.line && / — /.test(e.b.line)), "A's and B's progress were sent");
  assert.ok(r.events.some(e => /^B, /.test(e.activity?.text ?? '')), 'the activity line names B');
  // B was copied from A at the fork and got the context attachment; the project is untouched
  assert.ok(existsSync(join(r.dir, 'ts', run.id, 'B', '.timeskip', 'context.md')));
  assert.match(readFileSync(join(r.dir, 'ts', run.id, 'B', '.timeskip', 'context.md'), 'utf8'), /Why this step: The layout/);
  assert.equal(readFileSync(join(r.project, 'keep.txt'), 'utf8'), 'original');
  // the compare is A against B
  const found = r.ts.files(run.id);
  assert.ok(Array.isArray(found.files));
  // keep B, then put the original back
  const kept = r.ts.apply({ id: run.id, which: 'b' });
  assert.equal(kept.applied, 'b');
  assert.throws(() => r.ts.apply({ id: run.id, which: 'a' }), /already in your files/);
  assert.deepEqual(r.ts.apply({ id: run.id, restore: true }), { restored: true });
  assert.equal(readFileSync(join(r.project, 'keep.txt'), 'utf8'), 'original');
});

test('a step that writes through a folder link changes the copy, not the folder of the person and none outside', { skip }, async (t) => {
  const r = await rig(t, 2), copy = join(r.dir, 'ts', 'A'), out = join(r.dir, 'outside');
  mkdirSync(join(r.project, 'real')); mkdirSync(out); symlinkSync(join(r.project, 'real'), join(r.project, 'near'), 'junction'); symlinkSync(out, join(r.project, 'lib'), 'junction');
  copyProject(r.project, copy);
  for (const file_path of [join(copy, 'near', 'one.txt'), 'near/two.txt', 'lib/three.txt']) await r.bridge.runTurn({ chatId: 'c' + file_path.length, message: `SCRIPT:call write ${JSON.stringify({ file_path, content: 'by A' })}`, workspacePath: copy, choice: { instanceId: 'i' }, mode: 'unattended', onFrame: () => {} });
  assert.deepEqual([readdirSync(join(copy, 'real')).sort(), readdirSync(join(copy, 'lib'))], [['one.txt', 'two.txt'], ['three.txt']]);
  assert.deepEqual([readdirSync(join(r.project, 'real')), readdirSync(out)], [[], []]);
});

test('with one model slot B waits for A, says so, and still finishes', { skip }, async (t) => {
  const r = await rig(t, 1);
  const run = r.ts.start({ prompt: 'SCRIPT:planreply', workspace: r.project, choice: { instanceId: 'i' }, slots: 1 });
  const done = await until(() => { const s = r.ts.status(run.id); return ['completed', 'failed'].includes(s.phase) ? s : null; });
  assert.equal(done.phase, 'completed', done.error);
  assert.ok(r.events.some(e => e.b?.waiting === true), 'B was shown as waiting');
  assert.ok(r.events.some(e => /B waited for A/.test(e.activity?.text ?? '')));
  assert.equal(done.b.state, 'done');
});

test('Stop ends both agents, removes the copies and leaves the folder alone', { skip }, async (t) => {
  const r = await rig(t, 2);
  const run = r.ts.start({ prompt: 'SCRIPT:planreply', workspace: r.project, choice: { instanceId: 'i' }, slots: 2 });
  await until(() => r.ts.status(run.id).a.state === 'running');
  assert.equal(await r.ts.stop(run.id), true);
  assert.equal(r.ts.status(run.id).phase, 'cancelled');
  assert.ok(!existsSync(join(r.dir, 'ts', run.id)));
  assert.equal(readFileSync(join(r.project, 'keep.txt'), 'utf8'), 'original');
  assert.equal(r.ts.files(run.id), null);
});

test('a step about looking at the page in a browser is recognised, carries the no-hang rule, and the unattended note forbids windows', () => {
  assert.ok(isViewStep('Open goku.html in a browser to confirm rendering')); assert.ok(isViewStep('Preview the page in a window')); assert.ok(!isViewStep('Write the HTML file')); assert.ok(!isViewStep('Count the voxels'));
  const plan = { title: 'T', steps: [{ text: 'Write it' }, { text: 'Open it in a browser to check', detail: '' }] };
  assert.match(stepObjective(plan, 1), /Never wait for a program to close/); assert.match(stepObjective(plan, 1), /Start-Process/); assert.ok(!/Start-Process/.test(stepObjective(plan, 0)));
  assert.match(UNATTENDED, /Never open a visible window/);
});

/** A run without a model: `work(step, turn)` says whether the step is done. Returns the run at its end, its service and what the agent was asked. */
async function without(t, texts, work, { files = { 'a.txt': 'a' }, start = {}, more = {}, ...options } = {}) {
  const dir = mkdtempSync(join(tmpdir(), 'strata-view-')), project = join(dir, 'project'), plans = new Map(), asked = [], left = [], ended = new Set(); t.after(() => rmSync(dir, { recursive: true, force: true, maxRetries: 3 })); put(project, files);
  const agent = { planCommand: async turn => { asked.push(turn); plans.set(turn.chatId, { id: 'p', title: 'T', steps: texts.map((t, i) => ({ id: 's' + i, text: t, detail: '', state: 'pending' })) }); }, planState: c => plans.get(c), stop: async c => { ended.add(c); }, runTurn: async () => {},
    planGoal: async turn => { asked.push(turn); const s = plans.get(turn.chatId).steps.find(x => x.state === 'pending'); if (s && await work(s.text, turn, project) && !ended.has(turn.chatId)) s.state = 'done'; }, skipStep: (c, at) => { left.push(at); plans.get(c).steps[at].state = 'skipped'; }, setPlanBriefing() {}, planControl() {}, resetSession() {}, reopenPlan() {}, forget() {}, ...more };
  const ts = createForkTimeskip({ agent, dir: join(dir, 'ts'), notify() {}, ...options }), { id } = ts.start({ prompt: 'x', workspace: project, choice: {}, ...start });
  return { run: await until(() => { const run = ts.status(id); return ['completed', 'failed'].includes(run.phase) && run; }, 15_000), ts, project, asked, left };
}

test('a step about the size of a window on the screen that fails twice is left as it is, and one about code ends the version', async t => {
  const ends = async text => (await without(t, ['Write main.py', text], step => step !== text)).run;
  const left = await ends('Verify that the window size is 800x600'); assert.deepEqual([left.phase, left.a.note], ['completed', 'A step that could not finish was left as it is.']);
  assert.equal((await ends('Verify the window size of 60 seconds')).phase, 'failed');
});

const pause = ms => new Promise(r => setTimeout(r, ms)), FOUR = ['Write one', 'Write two', 'Write three', 'Write four'], isB = turn => turn.chatId.endsWith(':B');

test('two model slots: B cannot begin while A works: that is said, A goes on, and no error is left without a hand', async t => {
  const loose = []; const hear = e => loose.push(e.message); process.on('unhandledRejection', hear); t.after(() => process.off('unhandledRejection', hear));
  const { run } = await without(t, FOUR, () => pause(60).then(() => true), { start: { slots: 2 }, more: { setPlanBriefing(chatId) { if (chatId.endsWith(':B')) throw new Error('This model is no longer available.'); } } });
  assert.deepEqual([run.phase, run.a.state, run.b.state, run.b.note, loose], ['completed', 'done', 'failed', 'B stopped: This model is no longer available.', []]);
});

test('two model slots: when A fails, B is stopped before the run says so, and begins no other step', async t => {
  const begun = [], stops = []; let endB = () => {};
  const { run, ts } = await without(t, FOUR, async (text, turn) => {
    if (!isB(turn)) { await pause(30); return text !== 'Write four'; }
    begun.push(text); await new Promise(r => { endB = r; }); return true;
  }, { start: { slots: 2 }, more: { stop: async c => { stops.push(c.slice(-1)); endB(); } } });
  const then = begun.length; await pause(100);
  assert.deepEqual([run.phase, run.a.state, run.b.state, stops, then, begun], ['failed', 'failed', 'stopped', ['B'], 1, ['Write one']]); assert.equal(await ts.stop(run.id), false);
});

test('the answer about the lever that came in two halves is read whole, without the lost one', async t => {
  const runTurn = async ({ onFrame }) => { onFrame({ type: 'delta', text: '{"step": 2, "why": "lost' }); onFrame({ type: 'resync', replace: true, content: '{"step": 3, "wh' }); onFrame({ type: 'delta', text: 'y": "here"}' }); };
  const { run } = await without(t, FOUR, () => true, { more: { runTurn } }); assert.deepEqual([run.lever.step, run.lever.why, run.lever.defaulted], [3, 'here', false]);
});

test('the time in which the PC sleeps does not count for a step', async t => {
  const { run, left } = await without(t, ['Write one', 'Write two'], async () => { await new Promise(r => setTimeout(r, 100)); Atomics.wait(new Int32Array(new SharedArrayBuffer(4)), 0, 0, 1500); await new Promise(r => setTimeout(r, 200)); return true; }, { stepTimeoutMs: 1000 });
  assert.deepEqual([run.phase, left], ['completed', []]);
});

test('every step of both versions hears what was said in the chat before', async t => {
  const history = [{ role: 'user', content: 'The colour is always PURPLE-77.' }], { asked } = await without(t, ['Write one', 'Write two', 'Write three'], () => true, { start: { history } });
  assert.deepEqual([asked.length, asked.filter(turn => turn.history !== history).length], [8, 0]);
});

test('the comparison lists what the run did: no own change of the person, and no note of the app', async t => {
  const list = (ts, id) => ts.files(id).files.map(f => f.path + ' ' + f.status).sort();
  const one = await without(t, ['Write one', 'Write two'], (_, { workspacePath: at }, mine) => { put(at, { 'new.txt': 'new', 'page.txt': 'by the run' }); rmSync(join(at, 'old.txt'), { force: true }); put(mine, { 'mine.txt': 'my new text', 'extra.txt': 'my new file' }); return true; },
    { files: { 'page.txt': 'old', 'old.txt': 'old', 'mine.txt': 'old' } });
  assert.deepEqual(list(one.ts, one.run.id), ['new.txt added', 'old.txt removed', 'page.txt changed']);
  assert.deepEqual(list(box(t, { 'a.txt': 'old' }, { 'a.txt': 'by B', '.timeskip/context.md': 'work so far' }, { 'a.txt': 'by A' }).open(), 'run1'), ['a.txt changed']);
});

test('a step that never finishes is stopped after the time limit and left as it is with a plain note; the version still completes', { skip }, async (t) => {
  const r = await rig(t, 2, { stepTimeoutMs: 4000 });
  const run = r.ts.start({ prompt: 'SCRIPT:planslow', workspace: r.project, choice: { instanceId: 'i' }, slots: 2 });
  const done = await until(() => { const s = r.ts.status(run.id); return ['completed', 'failed'].includes(s.phase) ? s : null; }, 150_000);
  assert.equal(done.phase, 'completed', done.error);
  assert.ok(r.events.some(e => /step 2 took too long and was left as it is/.test(e.activity?.text ?? '')), 'the person was told which step was left');
  assert.equal(done.a.state, 'done');
});
