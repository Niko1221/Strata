// First test of package 10. The real loop, the real rows, the real saves and the acts over both, in one process. Only the session is played.
// It is red when one of the files knows another run, goal, row call or word for progress than the page "The data of a goal" (SPEC 5.1).
import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { judge } from '../server/agent/check-runner.mjs';
import { createCheckpoints } from '../server/agent/goal-checkpoint.mjs';
import { createGoalChain } from '../server/agent/goal-chain.mjs';
import { openGate, progress } from '../server/agent/goal-gate.mjs';
import { placed } from '../server/agent/goal-view.mjs';
import { openPlainGate, plainSaves } from '../server/agent/plain-gate.mjs';
import { Saves } from '../server/agent/project-saves.mjs';
function wipe(p) { const s = fs.lstatSync(p, { throwIfNoEntry: false }); if (!s) return; if (s.isDirectory()) { for (const n of fs.readdirSync(p)) wipe(join(p, n)); fs.rmdirSync(p); } else fs.unlinkSync(p); }

test('goals as the loop makes them go through reach, part, take back, second try, going back and one file', async t => {
  const base = fs.mkdtempSync(join(tmpdir(), 'j-')), dir = join(base, 'Projekt ü'); fs.mkdirSync(dir); const put = (f, x) => fs.writeFileSync(join(dir, f), x), get = f => (fs.existsSync(join(dir, f)) ? fs.readFileSync(join(dir, f), 'utf8') : null); put('a.txt', 'v0'); put('b.txt', 'v0');
  const s = new Saves(join(base, 'x.db'), fs.realpathSync.native(dir), { reserve: 0 }); let points = null; const seen = [];
  const work = (run, files) => { s.before('c'); for (const [f, x] of files) put(f, x); s.after('c'); s.save(-2, { pinned: [-2, run.base] }); };
  const chain = createGoalChain({ root: join(base, 'data'), begin: run => (points ??= createCheckpoints({ rows: chain.rows, saves: () => s })).start(run), runGoal: async ({ run, goal }) => {
    seen.push([goal.seq, goal.tries.length, goal.part]);
    if (goal.seq === 1) { work(run, [['a.txt', 'v1'], ['b.txt', 'v1']]); await points.reach(run, goal, { label: 'proved' }); return { end: 'ended', phase: 'complete', label: 'proved', why: 'x', files: ['a.txt'] }; }
    if (goal.part === 1) { work(run, [['a.txt', 'part 1']]); await points.reach(run, goal, { state: 'working' }); return { end: 'ended', phase: 'blocked', code: 'steps-used', progress: true, files: ['a.txt'], level: { state: 'failed', first: '8 left' } }; }
    work(run, [['a.txt', 'broken']]); await points.takeBack(run, goal, { tries: [{ end: 'steps' }, {}] }); assert.equal(get('a.txt'), 'part 1');
    work(run, [['a.txt', 'v2'], ['b.txt', 'v2']]); await points.reach(run, goal, { label: 'proved' }); return { end: 'ended', phase: 'complete', label: 'proved', why: 'y', files: ['a.txt'] };
  } });
  t.after(() => { chain.close(); s.close(); wipe(base); });
  chain.command('c', '1. one\n2. two', { dir, opts: { mode: 'bypass' } }); for (let i = 0; i < 9 && chain.get('c').state === 'working'; i++) await chain.tick();
  const run = chain.get('c'), goals = chain.rows.goals(run.id); assert.equal(run.state, 'done', run.why); assert.deepEqual(seen, [[1, 1, 1], [2, 1, 1], [2, 1, 2]]);
  assert.deepEqual(goals.map(g => [g.state, g.n, g.from, g.tries.length]), [['reached', 1, 0, 1], ['reached', 2, 1, 2]]); assert.deepEqual([get('a.txt'), run.base, run.op], ['v2', 2, null]);
  assert.match(chain.rows.diff(goals[0].id, 1).text, /\+v1/);
  // the person: one file, the same click twice, the whole version, undo
  await points.bring(run, { n: 1, path: 'a.txt' }, { id: 'click-1' }); assert.deepEqual([get('a.txt'), get('b.txt'), run.base], ['v1', 'v2', 2]); put('a.txt', 'typed'); assert.equal((await points.bring(run, { n: 1, path: 'a.txt' }, { id: 'click-1' })).ok, true); assert.equal(get('a.txt'), 'typed');
  await points.goTo(run, 1, { id: 'click-2' }); assert.deepEqual([get('a.txt'), get('b.txt'), run.base], ['typed', 'v1', 1], 'what the person typed stays'); assert.deepEqual([run.at, placed(goals, run.at).map(g => g.gone)], [1, [false, true]]);
  await points.goTo(run, -1, { id: 'click-3' }); assert.deepEqual([get('b.txt'), run.base, run.at], ['v2', 2, 2]);
});

const end = (out, code = 1) => judge({ exit: code, out, err: '', timedOut: false, aborted: false }), files = [['a.txt', 'h1']];
const fake = { save: async () => {}, compare: async () => [{ path: 'a.txt', who: 'agent' }], list: async n => (n === -2 ? files : []), texts: async h => h.map(x => [x, 'x']), lay: async () => {} };
const both = async (before, last, more = {}, how = {}) => { const s = plainSaves(); await s.after('1', { path: 'a.txt' }); const o = { root: import.meta.dirname, goal: { command: 'node check.mjs', before, person: true, ...more }, run: async () => last }; return [await openGate({ ...o, saves: fake, base: 0, work: import.meta.dirname }).sum(last, how), await openPlainGate({ ...o, saves: s }).sum(last, how)]; };
for (const [name, a, b] of [['a count in words', 'missing 27 of 30 letters\n', 'missing 8 of 30 letters\n'], ['the name of a file', 'missing: l01.txt\n', 'missing: l20.txt\n'], ['a bare Error line', 'Error: 27 letters are missing\n', 'Error: 8 letters are missing\n']]) test(`progress without a test count: ${name}`, async () => {
  for (const r of await both(end(a), end(b))) assert.equal(r.progress, true);
});
test('the same words: one more part after a full session, not two, and none after three equal refusals; times are no progress', async () => {
  const x = end('Error: the page is not ready\n'); for (const r of await both(x, x, {}, { full: true })) assert.deepEqual([r.progress, r.stand], [true, true]);
  for (const r of await both(x, x, { stand: true }, { full: true })) assert.equal(r.progress, false); for (const r of await both(x, x)) assert.equal(r.progress, false);
  for (const r of await both(end('Error: no answer after 1003 ms\n'), end('Error: no answer after 998 ms\n'))) assert.equal(r.progress, false);
});
test('a later part is measured from its own start, a count beats the words, green before and red now is never progress', async () => {
  const eight = end('Error: 8 left\n'); for (const r of await both(end('Error: 27 left\n'), eight, { level: { state: 'failed', first: eight.first } })) assert.equal(r.progress, false);
  const t = (n, first) => ({ state: 'failed', tests: { ran: 9, fail: n }, first }); assert.equal(progress(t(3, 'a'), t(3, 'b')).progress, false); assert.equal(progress(t(3, 'a'), t(2, 'a')).progress, true); assert.equal(progress({ state: 'passed' }, t(1, 'a')).progress, false); assert.equal(progress(null, null).progress, true);
});
