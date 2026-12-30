import test from 'node:test';
import assert from 'node:assert/strict';
import fs, { mkdirSync, mkdtempSync, renameSync, rmSync } from 'node:fs';
import { syncBuiltinESMExports } from 'node:module';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { DatabaseSync } from 'node:sqlite';
import { createGoalChain } from '../server/agent/goal-chain.mjs';
import { createGoalRunner } from '../server/agent/goal-turn.mjs';
const exec = DatabaseSync.prototype.exec; DatabaseSync.prototype.exec = function (s) { return exec.call(this, s.replace('synchronous=FULL', 'synchronous=OFF')); };      // no power goes here: a busy disk made this file take a minute
/** The loop with a scripted session: `play(goal, n)` gives what runGoal returns; it may call o.onStep and o.onCall. */
function setup(t, play, more = {}) {
  const root = mkdtempSync(join(tmpdir(), 'chain-')), dir = join(root, 'project'); mkdirSync(join(dir, 'sub'), { recursive: true }); mkdirSync(join(root, 'other'));
  const L = { root, dir, clock: 1_000_000, calls: [], chain: null, wait: null };
  L.open = () => L.chain = createGoalChain({ root: join(root, 'data'), now: () => L.clock, runGoal: async o => { L.calls.push(o.goal.id + ':' + o.goal.part); return play(o, L.calls.length); }, ...more });
  L.go = async (n = 30) => { for (let i = 0; i < n && ['working', 'waiting'].includes(L.chain.get('c')?.state); i++) { await L.chain.tick(); await new Promise(r => setImmediate(r)); } return L.chain.view('c'); };
  t.after(() => { L.chain?.close(); rmSync(root, { recursive: true, force: true, maxRetries: 5 }); }); L.open(); return L;
}
const ok = { end: 'ended', phase: 'complete', label: 'look', why: 'seen', files: ['a.txt'] }, no = x => ({ end: 'ended', phase: 'blocked', code: 'steps-used', files: [], ...x }), opts = { mode: 'bypass' };

test('Read only and a mode that nobody knows are refused with words, nothing is written', t => { const L = setup(t, () => ok); for (const mode of ['plan', null]) assert.throws(() => L.chain.command('c', 'a', { dir: L.dir, opts: { mode } }), /nothing starts in Read only/); assert.equal(L.chain.get('c'), null); });

test('a list of three ends, each in a session of its own, the checks stay', async t => {
  const L = setup(t, () => ok); assert.equal(L.chain.command('c', '1. a\n   check: node a\n2. b\n3. c', { dir: L.dir, opts }), '3 goals are set. The first one starts now: "a". Goal 1: `node a`. No check for goals 2, 3. The app then says "Please look" instead of "Reached".');
  const v = await L.go(); assert.equal(v.run.state, 'done'); assert.deepEqual(v.run.rows.map(r => r.state), ['reached', 'reached', 'reached']); assert.equal(new Set(L.calls).size, 3); assert.deepEqual(L.chain.get('c').checks.map(c => c.command), ['node a']);
});
test('earlier checks that take too long together take turns, and the row names what was not asked', async t => {
  const asked = [], L = setup(t, o => { asked.push(o.old); return { ...ok, ms: 70_000 }; }); L.chain.command('c', ['a', 'b', 'c', 'd', 'e'].map((x, i) => `${i + 1}. ${x}\n   check: node ${x}`).join('\n'), { dir: L.dir, opts }); await L.go();
  assert.deepEqual(asked.slice(0, 3), [[], ['node a'], ['node b', 'node a']]); assert.ok(asked.every(o => o.length <= 2)); const row = L.chain.rows.goals(L.chain.get('c').id); assert.deepEqual(row.map(g => g.unrun.length), [0, 0, 0, 1, 2]); assert.ok(new Set(asked.flat()).size >= 4);
});
test('progress gives a part, no progress an honest end; ten parts are the most', async t => {
  let n = 0; const L = setup(t, () => (++n < 3 ? no({ progress: true, files: ['p' + n] }) : no({}))); L.chain.command('c', 'big', { dir: L.dir, opts }); const v = await L.go(); assert.deepEqual([v.run.rows[0].part, v.run.rows[0].state, v.run.rows[0].why], [3, 'parked', 'All steps are used']);
  const M = setup(t, () => no({ progress: true, files: ['x'] })); M.chain.command('c', 'endless', { dir: M.dir, opts }); await M.go(); assert.equal(M.calls.length, 10); assert.equal(M.chain.get('c').state, 'paused');
});
test('a failed goal with changed files stops the list, one without does not', async t => {
  const L = setup(t, (o, n) => (n === 1 ? no({ code: 'idle' }) : n === 2 ? no({ code: 'stuck', note: 'I need the key.', files: ['a'] }) : ok)); L.chain.command('c', '1. a\n2. b\n3. c', { dir: L.dir, opts });
  const v = await L.go(); assert.equal(v.run.state, 'paused'); assert.match(v.run.why, /still in your files/); assert.equal(v.run.rows[1].why, 'It needs a person: I need the key.'); L.chain.resume('c'); assert.equal((await L.go()).run.rows[2].state, 'reached');
});
test('what broke is the same session again and uses nothing up; the pauses grow', async t => {
  let n = 0; const L = setup(t, () => (++n < 5 ? { end: 'broken', why: 'The model did not answer' } : ok)); L.chain.command('c', 'a', { dir: L.dir, opts }); const waits = [];
  for (let i = 0; i < 40 && L.chain.get('c').state !== 'done'; i++) { await L.chain.tick(); const w = L.chain.get('c').waitUntil - L.clock; if (w > 0) { waits.push(w); L.clock += w; } }
  assert.deepEqual(waits, [5000, 10000, 20000]); assert.equal(new Set(L.calls).size, 1); assert.equal(L.chain.view('c').run.rows[0].steps, 0);
});
test('second chat, nested folder, other folder; a run with nothing left gives the folder free', async t => {
  const L = setup(t, () => ok); L.chain.command('c', 'a', { dir: L.dir, opts });
  for (const dir of [L.dir, join(L.dir, 'sub'), L.root]) assert.throws(() => L.chain.command('d', 'b', { dir, opts }), /Another chat already works/);
  assert.throws(() => L.chain.command('c', 'b', { dir: join(L.root, 'other'), opts }), /still has goals in .*project\. The folder of this chat is .*other now\./); assert.deepEqual([L.dir, join(L.root, 'nowhere')].map(L.chain.holds), [true, false]); await L.go(); assert.equal(L.chain.holds(L.dir), false);
  assert.match(L.chain.command('d', 'b', { dir: L.dir, opts }), /is set/); assert.equal(L.chain.get('c').state, 'done');
});
test('after twenty goals the Harness rests between two of them, never inside one; while somebody works in it, it is asked before each goal', async t => {
  const seen = [], L = setup(t, o => { seen.push(o.goal.seq); return ok; }, { rest: async () => { assert.equal(L.chain.goalOf('c'), null); const free = seen.includes(22); seen.push(free ? 'rest' : 'busy'); return free; } });
  L.chain.command('c', Array.from({ length: 45 }, (_, i) => `${i + 1}. goal`).join('\n'), { dir: L.dir, opts }); await L.go(80);
  const at = seen.flatMap((x, i) => (typeof x === 'string' ? [[x, seen[i + 1]]] : [])); assert.deepEqual(at, [['busy', 21], ['busy', 22], ['rest', 23], ['rest', 43]]); assert.equal(L.chain.get('c').state, 'done');
});
test('an unfinished goal of the old kind keeps the folder', t => { const L = setup(t, () => ok, { busy: () => 'old goal' }); assert.throws(() => L.chain.command('c', 'a', { dir: L.dir, opts }), /old goal/); assert.equal(L.chain.get('c'), null); });
test('the app ends in the middle: the start values, the claim and the steps are there; two sudden ends park the goal; a normal closing does not count', async t => {
  let seen = null; const L = setup(t, async o => { seen = o.goal; o.onCall('start', seen.start ?? { before: { state: 'failed', key: 'k' }, old: [] }); o.onStep({ steps: seen.steps + 1 }); o.onCall('claim', 'done'); return new Promise(() => {}); });
  L.chain.command('c', 'a', { dir: L.dir, opts }); void L.chain.tick(); await new Promise(r => setTimeout(r, 20));
  const kill = () => { L.chain.rows.close(); }; const again = async () => { L.open(); void L.chain.tick(); await new Promise(r => setTimeout(r, 20)); return L.chain.get('c'); };
  kill(); let r = await again(); assert.equal(seen.start.before.key, 'k'); assert.equal(seen.claimed, 'done'); assert.equal(seen.back, 'The app ended suddenly'); assert.equal(r.ends, 1);
  L.chain.close(); r = await again(); assert.equal(seen.back, 'The app was closed'); assert.equal(r.ends, 1, 'a normal closing'); const n = L.calls.length; kill(); r = await again(); assert.equal(L.calls.length, n, 'no third time');
  const row = L.chain.view('c').run.rows[0]; assert.deepEqual([row.state, row.end, row.why], ['parked', 'crash', 'The app ended suddenly twice during this goal']);
});
test('damaged rows cannot stop the app: words instead of a crash', async t => {
  const L = setup(t, () => ok); L.chain.close(); const db = new DatabaseSync(join(L.root, 'data/runs.sqlite')); db.exec('PRAGMA user_version=9'); db.close();
  L.open(); assert.match(L.chain.failed(), /newer Strata/); assert.throws(() => L.chain.command('c', 'a', { dir: L.dir, opts }), /newer Strata/); assert.equal(L.chain.view('c'), null); await L.chain.tick(); assert.throws(() => L.chain.drop('c'), /newer Strata/); assert.deepEqual(L.chain.unseen(), []);
});
test('a page gets the end once; clear keeps the row and frees the folder', async t => {
  const L = setup(t, () => ({ ...ok, requestId: 'r1', note: 'It works.' })); L.chain.command('c', 'a', { dir: L.dir, opts }); await L.go(); assert.deepEqual(L.chain.unseen(), [{ chatId: 'c', requestId: 'r1' }]);
  assert.match(L.chain.replay('c', 'r1')[1].content, /It works\.[\s\S]*Goal 1, please look: a \(seen\)/); assert.deepEqual(L.chain.unseen(), []); assert.match(L.chain.news('c').text, /Goal 1, please look/); L.chain.news('c').told(); assert.equal(L.chain.news('c'), null);
  await L.chain.clear('c'); assert.equal(L.chain.get('c'), null); assert.equal(L.chain.rows.runs(false).length, 1);
});
test('rows that another window holds are asked for again each minute; then the run goes on, that of a chat deleted meanwhile does not', async t => {
  let old; const L = setup(t, () => ok, { busy: chat => old && old === chat && 'old goal' }); L.chain.command('c', 'a', { dir: L.dir, opts }); L.chain.command('d', 'gone', { dir: join(L.root, 'other'), opts }); L.chain.close(); const other = new DatabaseSync(join(L.root, 'data/runs.sqlite')); other.exec('PRAGMA locking_mode=EXCLUSIVE; BEGIN EXCLUSIVE');
  const real = globalThis.setTimeout, minute = []; globalThis.setTimeout = (f, ms, ...a) => (ms === 60_000 ? (minute.push(f), { unref() {} }) : real(f, ms, ...a)); t.after(() => { globalThis.setTimeout = real; }); L.open(); assert.match(L.chain.failed(), /Another Strata window/); L.chain.start(60_000); assert.throws(() => L.chain.drop('d'), /Another Strata window/); for (const w of ['status', 'resume']) assert.match(put(L, 'c', w), /Another Strata window/, 'not "there is no goal"'); old = 'c'; assert.deepEqual([put(L, 'c', 'resume'), /Another Strata/.test(put(L, 'd', 'status'))], [null, true], 'a goal of the old kind goes its own way'); assert.throws(() => L.chain.answer('e', { goals: [{ text: 'x' }], rules: [], check: null }, { dir: L.dir, opts }), /Another Strata window/, 'nor does a plan start');
  minute.at(-1)(); assert.equal(minute.length, 2, 'and again'); other.exec('COMMIT'); other.close(); minute.at(-1)(); assert.equal(L.chain.failed(), null); await L.go(); assert.equal(L.chain.get('c').state, 'done'); assert.equal(L.calls.length, 1); assert.deepEqual(L.chain.rows.runs(false).map(r => r.chat), ['c']);
});
test('no rule of the person is dropped, words that no card can hold are refused', t => {
  const L = setup(t, () => ok), list = (a, n) => '1. x\n2. y\n\n' + Array.from({ length: n }, (_, i) => `rule ${a + i}`).join('\n'); L.chain.command('c', list(1, 6), { dir: L.dir, opts }); L.chain.command('c', list(7, 6), { dir: L.dir, opts }); const all = L.chain.get('c').rules; assert.ok(all.length <= 8); for (let i = 1; i <= 12; i++) assert.match(all.join('\n'), new RegExp(`rule ${i}\\b`));
  assert.throws(() => L.chain.command('c', 'x'.repeat(100_000), { dir: L.dir, opts }), /characters/); assert.equal(L.chain.get('c').list.length, 4);
  const big = n => '1. x\n2. y\n\n' + String(n).repeat(3000); L.chain.command('c', big(1), { dir: L.dir, opts }); L.chain.command('c', big(2), { dir: L.dir, opts }); assert.throws(() => L.chain.command('c', big(3), { dir: L.dir, opts }), /The rules have \d+ characters/, 'the rules of all lists stand in each card'); L.chain.command('c', 'no rule', { dir: L.dir, opts }); assert.equal(L.chain.get('c').list.length, 9);
});
test('"check: none" at a point holds beside a check for all; a sentence behind "check:" is given to the model as words', async t => {
  const seen = [], L = setup(t, o => { seen.push([o.goal.text, o.goal.check]); return ok; }), say = L.chain.command('c', 'check: node a.mjs\n1. text\ncheck: none\n2. code\n3. login\ncheck: a user with an umlaut can log in', { dir: L.dir, opts }); assert.match(say, /stands a sentence, no command/); await L.go();
  assert.deepEqual(seen, [['text', null], ['code', 'node a.mjs'], ['login\nThis must be true: a user with an umlaut can log in', 'node a.mjs']]); assert.match(L.chain.command('c', 'x\ncheck: nosuchprogram', { dir: L.dir, opts }), /cannot run now: nosuchprogram was not found/);
});
/** The saved text of a run is changed while the app is closed. */
function hurt(L, id, change) { const db = new DatabaseSync(join(L.root, 'data/runs.sqlite')), d = db.prepare('SELECT data FROM run WHERE id=?').get(id).data; assert.notEqual(change(d), d); db.prepare('UPDATE run SET data=? WHERE id=?').run(change(d), id); db.close(); L.open(); }
test('a damaged row stops its own chat with words, the other chat goes on', async t => {
  const L = setup(t, () => ok); L.chain.command('c', '1. mine\n2. next', { dir: L.dir, opts }); L.chain.command('d', 'yours', { dir: join(L.root, 'other'), opts }); const id = L.chain.get('c').id; L.chain.close();
  hurt(L, id, d => 'x' + d); assert.equal(L.chain.failed(), null);
  assert.equal(L.chain.view('c').run.state, 'paused'); assert.match(L.chain.view('c').why, /Write the goals and the rules again/); assert.throws(() => L.chain.command('c', 'resume', { dir: L.dir, opts }), /was damaged/, 'nothing is left: it is not "Done"'); assert.equal(L.chain.get('c').state, 'paused'); for (let i = 0; i < 5; i++) await L.chain.tick(); assert.equal(L.chain.get('d').state, 'done');
  assert.match(L.chain.command('c', '1. again\n2. more\n\nno packages', { dir: L.dir, opts }), /Rules for every goal: "no packages"/); assert.equal((await L.go()).run.state, 'done'); L.chain.resume('c'); assert.equal((await L.go()).run.state, 'done');
});
test('a damaged run whose goal was in work: resume goes on with this goal, in its session', async t => {
  for (const [name, change] of [['no JSON', d => 'x' + d], ['a wrong key', d => d.replace('"list"', '"lxst"')]]) {
    let n = 0; const L = setup(t, o => (++n === 1 ? new Promise(() => {}) : (assert.equal(o.goal.text, 'mine'), assert.ok(o.goal.back), ok))); L.chain.command('c', 'mine', { dir: L.dir, opts }); void L.chain.tick(); await new Promise(r => setTimeout(r, 20)); const g = L.chain.goalOf('c').id, id = L.chain.get('c').id; L.chain.close();
    hurt(L, id, change); L.chain.start(60_000); const v = L.chain.view('c'); assert.equal(v.objective, 'mine', name); assert.equal(v.phase, 'paused'); assert.match(v.why, /rules .* missing\. \/goal resume goes on/); assert.equal(L.chain.command('c', 'resume', { dir: L.dir, opts }), 'Going on.'); assert.equal((await L.go()).run.rows[0].state, 'reached'); assert.deepEqual(L.calls, [g + ':1', g + ':1']); assert.match(L.chain.command('c', 'resume', { dir: L.dir, opts }), /^There is no goal to continue/, 'once more, when all is done');
  }
});
test('the answer names every rule that the new goal gets, also those of a list that is done', async t => {
  const L = setup(t, () => ok); L.chain.command('c', '1. a\n2. b\n\nnever touch src/legacy', { dir: L.dir, opts }); await L.go(); assert.match(L.chain.command('c', 'Move src/legacy', { dir: L.dir, opts }), /Rules for every goal: "never touch src\/legacy"/); assert.match(L.chain.command('c', '1. c\n2. d\n\nnew rule', { dir: L.dir, opts }), /"new rule \/ never touch src\/legacy"/);
  const M = setup(t, () => ok), long = 'Write every text in short plain sentences that a new reader can understand at once, also in the help pages. ', rules = Array.from({ length: 11 }, (_, i) => `${i} ${long}`); L.chain.close(); M.chain.command('c', ['1. a', '2. b', '', ...rules, 'never touch src/legacy'].join('\n'), { dir: M.dir, opts }); await M.go(); const say = M.chain.command('c', 'Move src/legacy to src/old', { dir: M.dir, opts }); for (let i = 0; i < 11; i++) assert.ok(say.includes(`${i} Write every text`), say); assert.match(say, /never touch src\/legacy/, 'long rules hide none');
  assert.match(M.chain.command('c', ['1. a', '2. b', '', ...Array.from({ length: 25 }, (_, i) => 'r' + i)].join('\n'), { dir: M.dir, opts }), /r19 and 17 more"/);
});
const broken = x => ({ end: 'broken', by: 'engine', why: 'gone', ...x }), rest = ms => new Promise(r => setTimeout(r, ms));
const until = async (f, L) => { for (const end = Date.now() + 20_000; !f();) { assert.ok(Date.now() < end, JSON.stringify([L.chain.get('c'), L.calls])); await rest(1); } };
/** Runs the chain on its clock until it stands or `until` is reached. */
async function hours(L, until, seen = () => {}) { while (L.clock < until && ['working', 'waiting'].includes(L.chain.get('c').state)) { await L.chain.tick(); seen(L.chain.get('c')); L.clock = Math.max(L.clock + 1, L.chain.get('c').waitUntil || 0); } }

test('an outage of 12 hours costs no step, no request, and one small question every five minutes', async t => {
  const asked = []; let down = true, L; L = setup(t, (o, n) => (n === 1 ? broken({ why: 'The model did not answer' }) : ok), { ask: async () => { asked.push(L.clock); return !down; } });
  L.chain.command('c', 'a', { dir: L.dir, opts }); const from = L.clock; let since = null;
  await hours(L, from + 12 * 3600e3, r => { if (r.state === 'waiting') { since ??= r.since; assert.equal(r.since, since, 'the page says since when'); assert.match(r.why, /did not answer/); } });
  assert.equal(L.calls.length, 1, 'no whole request'); assert.equal(L.chain.goalOf('c').steps, 0); assert.ok(asked.length <= 12 * 12 + 8, String(asked.length)); assert.ok(asked.slice(8).every((x, i) => x - asked[i + 7] >= 300_000));
  down = false; await hours(L, L.clock + 3600e3); assert.equal(L.chain.get('c').state, 'done'); assert.equal(L.calls.length, 2); assert.equal(new Set(L.calls).size, 1);
});
test('a goal that breaks an engine that answers: same session, new session, parked; two such goals pause the run', async t => {
  const used = []; const L = setup(t, o => { used.push(o.goal.seq + ':' + o.goal.used); return broken({ reached: true }); }, { ask: async () => true }); L.chain.command('c', '1. a\n2. b\n3. c', { dir: L.dir, opts }); await hours(L, L.clock + 3600e3);
  assert.deepEqual(used, ['1:0', '1:0', '1:1', '2:0', '2:0', '2:1']); const v = L.chain.view('c'); assert.equal(v.run.state, 'paused'); assert.match(v.run.why, /Two goals in a row/); assert.equal(v.run.rows[0].end, 'engine');
});
test('a session that cannot be opened: a new one for the same try, then it waits with the reason; the goal is not blamed', async t => {
  const used = []; const L = setup(t, o => { used.push(o.goal.used); return used.length < 6 ? broken({ why: 'The goal could not be started: no file' }) : ok; }, { ask: async () => true }); L.chain.command('c', 'a', { dir: L.dir, opts }); let why = null; await hours(L, L.clock + 3600e3, r => { why ??= r.why; });
  assert.deepEqual(used, [0, 0, 1, 1, 1, 1]); assert.match(why, /could not be started: no file/); assert.equal(L.chain.view('c').run.rows[0].state, 'reached');
});
test('a pause is kept through a break; pause and resume at once go on; Stop of the person pauses', async t => {
  let free; const wait = () => new Promise(r => { free = r; }); const L = setup(t, (o, n) => (n < 4 ? wait() : ok)); L.chain.command('c', 'a', { dir: L.dir, opts });
  let p = L.chain.tick(); await rest(5); await L.chain.pause('c'); free(broken()); await p; assert.deepEqual([L.chain.get('c').state, L.chain.get('c').why], ['paused', 'You paused it, but the end of the session was not confirmed: gone']);
  L.chain.resume('c'); p = L.chain.tick(); await rest(5); await L.chain.pause('c'); L.chain.resume('c'); free({ end: 'stopped' }); await p; assert.equal(L.chain.get('c').state, 'working', 'the stop was ours');
  p = L.chain.tick(); await rest(5); free({ end: 'stopped' }); await p; assert.equal(L.chain.get('c').why, 'You stopped it');
});
test('cleared or deleted while a session works: nothing comes back, and a late word after the end changes nothing', async t => {
  for (const act of ['clear', 'drop']) {
    let free, o; const L = setup(t, x => { o = x; return new Promise(r => { free = r; }); }); L.chain.command('c', 'a', { dir: L.dir, opts }); const p = L.chain.tick(); await rest(5); await L.chain[act]('c'); o.onStep({ steps: 9 }); assert.throws(() => o.onCall('claim', 'x'), /not running/); free(ok); await p;
    assert.equal(L.chain.get('c'), null); const g = L.chain.rows.runs(false).flatMap(r => L.chain.rows.goals(r.id)); assert.deepEqual(g.map(x => [x.state, x.steps]), act === 'clear' ? [['dropped', 0]] : []);
  }
  let o; const L = setup(t, x => { o = x; return ok; }); L.chain.command('c', 'a', { dir: L.dir, opts }); await L.go(); assert.throws(() => o.onCall('claim', 'late'), /not running/); o.onStep({ steps: 99 }); assert.deepEqual([L.chain.view('c').run.rows[0].state, L.chain.view('c').run.rows[0].steps], ['reached', 0]);
});
test('a full disk loses no goal, a folder that is away and a clock set back only wait', async t => {
  let bad = false; const L = setup(t, () => ok, { point: s => { if (bad && s === 'before commit') throw Object.assign(new Error('no space'), { code: 'ENOSPC' }); } }); L.chain.command('c', '1. a\n2. b', { dir: L.dir, opts });
  bad = true; await L.chain.tick(); assert.deepEqual([L.chain.get('c').state, L.chain.get('c').list.length, L.calls.length], ['waiting', 2, 0]); assert.match(L.chain.get('c').why, /no space/); bad = false; L.clock += 300_000;
  renameSync(L.dir, L.dir + '2'); await L.chain.tick(); assert.match(L.chain.get('c').why, /folder is not there/); renameSync(L.dir + '2', L.dir); L.clock -= 9e8; await L.go(); assert.equal(L.chain.get('c').state, 'done'); assert.equal(L.calls.length, 2);
});
test('after a start the page sees that it goes on; "do not go on" keeps it paused', async t => {
  let on = true; const L = setup(t, () => ok, { goOn: () => on }); L.chain.command('c', 'a', { dir: L.dir, opts }); L.chain.close(); L.open(); L.chain.start(60_000); assert.match(L.chain.view('c').run.why, /in 1 minute/); await L.chain.tick(); assert.equal(L.calls.length, 0, 'not before'); L.clock += 60_000; await L.go(); assert.equal(L.chain.get('c').state, 'done');
  L.chain.command('c', 'b', { dir: L.dir, opts }); on = false; L.chain.close(); L.open(); assert.equal(L.chain.get('c').why, 'The app was closed'); L.chain.start(0); await L.chain.tick(); assert.equal(L.calls.length, 1);
});
/** A disk that refuses each write while `bad.now`; what is thrown has the code of the system. */
const refusing = (bad, code = 'ENOSPC') => ({ point: s => { if (bad.now && s === 'before commit') throw Object.assign(new Error('no space'), { code }); } }), put = (L, chat, text, dir = L.dir) => L.chain.command(chat, text, { dir, opts });
const kill = L => { L.chain.rows.close(); L.open(); };

test('Stop with a full disk stops: the session is told, the row follows, and no start of the app goes on; Clear says that it could not', async t => {
  let stops = 0, free; const bad = {}, L = setup(t, () => new Promise(r => { free = r; }), { ...refusing(bad), stopGoal: async () => { stops++; } }); put(L, 'c', 'a'); await rest(20);
  bad.now = true; assert.match(put(L, 'c', 'stop'), /Stopped/); assert.deepEqual([L.chain.get('c').state, stops], ['paused', 1]); assert.throws(() => put(L, 'c', 'clear'), /stopped, but they could not be cleared: no space/); assert.equal(stops, 2);
  free({ end: 'stopped' }); await rest(20); assert.equal(L.chain.rows.runs()[0].state, 'working', 'the row is behind'); bad.now = false; await L.chain.tick(); assert.deepEqual([L.chain.rows.runs()[0].state, L.chain.rows.runs()[0].why], ['paused', 'You stopped it']); kill(L); await L.chain.tick(); assert.equal(L.calls.length, 1);
  stops = 0; const M = setup(t, () => new Promise(() => {}), { ...refusing(bad), stopGoal: async () => { stops++; } }); put(M, 'c', 'a'); await rest(20); bad.now = true; assert.throws(() => put(M, 'c', 'clear'), /could not be cleared/); assert.deepEqual([M.chain.get('c').state, stops], ['paused', 1]); bad.now = false; await M.chain.clear('c'); assert.equal(M.chain.get('c'), null);
});
test('a goal typed right after Clear, while the old session still stops, gets a run of its own', async t => {
  let free, left = 0; const texts = [], L = setup(t, o => (texts.push(o.goal.text) === 1 ? new Promise(r => { free = r; }) : ok), { stopGoal: () => rest(40), leaveGoal: async () => { left++; } }); put(L, 'c', 'old'); await rest(20);
  assert.match(put(L, 'c', 'clear'), /Cleared/); assert.match(put(L, 'c', 'new'), /is set/); await rest(10); assert.equal(texts.length, 1, 'one session at a time'); free({ end: 'stopped' }); await until(() => L.chain.get('c').state === 'done' && left, L);
  assert.deepEqual(texts, ['old', 'new']); assert.equal(left, 1); assert.equal(L.chain.get('c').state, 'done'); assert.deepEqual(L.chain.rows.runs(false).map(r => [r.list.length, L.chain.rows.goals(r.id).map(g => g.state)]), [[0, ['dropped']], [0, ['reached']]]);
});
test('a deleted chat whose rows cannot be written now: its session stops, the host hears it and asks once more', async t => {
  let stops = 0; const bad = {}, M = setup(t, () => new Promise(() => {}), { ...refusing(bad, 'EBUSY'), stopGoal: async () => { stops++; } }); put(M, 'c', 'a'); await rest(20); bad.now = true; assert.throws(() => M.chain.drop('c')); assert.deepEqual([stops, M.chain.get('c')], [1, null]); bad.now = false; M.chain.drop('c'); assert.equal(M.chain.rows.runs(false).length, 0);
});
test('a limit of the provider, an update of the app and a break after five steps never blame the goal', async t => {
  for (const [by, steps] of [['limit', 0], ['app', 0], ['engine', 5]]) {
    let n = 0; const L = setup(t, o => { if (steps) o.onStep({ steps: o.goal.steps + steps }); return ++n < 9 ? broken({ by, reached: true, why: '429' }) : ok; }, { ask: async () => true }); put(L, 'c', '1. a\n2. b'); await hours(L, L.clock + 9 * 3600e3); assert.deepEqual(L.chain.view('c').run.rows.map(r => r.state), ['reached', 'reached'], by);
  }
});
test('an end of the app while the run only waits is no sudden end of the goal; a Harness that dies in the work counts like the app', async t => {
  let up = true; const work = o => { for (let i = 0; i < 5; i++) o.onStep({ steps: o.goal.steps + 1 }); }, L = setup(t, o => { work(o); return broken({ reached: true, why: 'The model did not answer' }); }, { ask: async () => up }); put(L, 'c', 'a'); await L.chain.tick();
  for (let i = 0; i < 3; i++) { up = false; await L.chain.tick(); assert.equal(L.chain.working(), null); kill(L); assert.deepEqual([L.chain.get('c').ends, L.chain.goalOf('c').back], [0, 'The model did not answer']); up = true; L.clock += 3e5; await L.chain.tick(); } assert.equal(L.chain.goalOf('c').steps, 20);
  const left = [], M = setup(t, o => { work(o); return broken({ by: 'process' }); }, { leaveGoal: async (run, g) => { left.push(g.seq); } }); put(M, 'c', 'a'); for (let i = 0; i < 6; i++) await M.chain.tick(); const row = M.chain.view('c').run.rows[0]; assert.deepEqual([row.state, row.end, M.calls.length, left], ['parked', 'crash', 2, [1]]);
  assert.deepEqual(M.chain.unseen(), [{ chatId: 'c', requestId: `goal-${M.calls[0].split(':')[0]}` }], 'the page hears of it');
  const N = setup(t, o => { work(o); return { end: 'stopped' }; }); put(N, 'c', 'a'); await N.chain.tick(); kill(N); assert.equal(N.chain.get('c').ends, 0, 'nor while it is paused');
});
test('rows that cannot be written for long: one try in fifteen seconds and one line in the log; with room again it goes on', async t => {
  const bad = {}, logs = [], L = setup(t, () => ok, { ...refusing(bad), log: x => logs.push(x) }); put(L, 'c', 'a'); bad.now = true; for (let i = 0; i < 4; i++) { await L.chain.tick(); await rest(20); assert.equal(L.chain.get('c').waitUntil, L.clock + 15_000); L.clock += 15_001; } assert.equal(logs.length, 1); bad.now = false; assert.equal((await L.go()).run.state, 'done');
  put(L, 'c', 'b'); bad.now = true; await L.chain.tick(); await rest(20); assert.equal(logs.length, 2, 'the same fault after a good pass is told again'); bad.now = false; L.clock += 15_001; assert.equal((await L.go()).run.state, 'done');
  let n = 0; const M = setup(t, o => { if (!n++) { bad.now = true; o.onStep({ files: ['a.txt'], acted: true }); bad.now = false; o.onStep({ steps: 1 }); return broken(); } assert.deepEqual([o.goal.files, o.goal.acted], [['a.txt'], true]); return ok; }, refusing(bad)); put(M, 'c', 'a'); assert.deepEqual([(await M.go()).run.state, n], ['done', 2], 'what one row could not say stands in the next one');
});
test('an open run keeps its folder, whatever finished run stands before it in the list', async t => {
  const L = setup(t, o => (o.run.chat === 'a' ? ok : new Promise(() => {}))); mkdirSync(join(L.dir, 'two')); put(L, 'a', 'x', join(L.dir, 'sub')); await until(() => L.chain.get('a').state === 'done', L); put(L, 'b', 'y', join(L.dir, 'two')); assert.throws(() => put(L, 'c', 'z'), /Another chat already works/);
});
test('a stop that was not heard is said again, after Pause, Clear and Delete', async t => {
  for (const act of ['pause', 'clear', 'drop']) {
    let n = 0, on = true, L; L = setup(t, async o => { await rest(20); for (; n < 40 && on; n++) { o.onStep({ steps: o.goal.steps + 1 }); await rest(1); } return { end: 'stopped' }; }, { stopGoal: async () => { if (n) on = false; } }); put(L, 'c', 'a'); await rest(5); await L.chain[act]('c'); await until(() => !on || n > 39, L); assert.ok(n < 5, `${act}: ${n} replies`);
  }
});
test('news: what came between giving and telling stays; three at most', async t => {
  let free; const L = setup(t, (o, n) => (n === 2 ? new Promise(r => { free = () => r(ok); }) : ok)); put(L, 'c', '1. a\n2. b\n3. c\n4. d\n5. e'); await until(() => free, L); const n = L.chain.news('c'); assert.match(n.text, /^Goal 1, please look/); free(); await until(() => L.chain.get('c').seq > 2 && !L.chain.working(), L);
  n.told(); assert.doesNotMatch(L.chain.news('c').text, /Goal 1/); assert.match(L.chain.news('c').text, /Goal 2, please look/); await L.go(); assert.equal(L.chain.news('c').text.split('\n').length, 3);
});
test('a finished run whose folder another chat takes: its chat keeps view, news and the unseen end, also after a restart, until it gets a new goal', async t => {
  const L = setup(t, () => ({ ...ok, requestId: 'r1' })); put(L, 'c', 'a'); await L.go(); put(L, 'd', 'b'); await until(() => L.chain.get('d').state === 'done', L);
  for (let i = 0; i < 2; i++) { assert.equal(L.chain.view('c').run.rows[0].state, 'reached'); assert.deepEqual(L.chain.unseen().map(x => x.chatId).sort(), ['c', 'd']); assert.match(L.chain.news('c').text, /Goal 1, please look: a/); if (!i) kill(L); }
  assert.ok(L.chain.replay('c', 'r1')); assert.match(put(L, 'c', 'again'), /is set/); assert.equal(L.chain.get('c').seq + L.chain.get('c').list.length, 1, 'a new run'); assert.match(L.chain.news('c').text, /: a /, 'its news are not lost'); await L.go(); assert.equal(L.chain.rows.runs().length, 1); kill(L); assert.equal(L.chain.view('c').objective, 'again'); await L.chain.clear('c'); kill(L); assert.equal(L.chain.get('c'), null);
});
test('during an outage the page names the outage again when a hindrance in between is over', async t => {
  let full = null; const L = setup(t, () => broken({ why: 'The model did not answer' }), { ask: () => { throw new Error('no route'); }, ready: () => full }); put(L, 'c', 'a'); await hours(L, L.clock + 60_000); full = 'Strata is being updated'; L.clock += 3e5; await L.chain.tick(); assert.equal(L.chain.get('c').why, full); full = null; L.clock += 3e5; await L.chain.tick(); assert.equal(L.chain.get('c').why, 'The model did not answer');
});
test('a disk under 1 GB waits with the reason', async t => {
  const real = fs.statfsSync, L = setup(t, () => ok); let free = 9e8; fs.statfsSync = () => ({ bavail: free, bsize: 1 }); syncBuiltinESMExports(); t.after(() => { fs.statfsSync = real; syncBuiltinESMExports(); }); put(L, 'c', 'a'); await L.chain.tick(); assert.match(L.chain.get('c').why, /almost full/); assert.equal(L.calls.length, 0); free = 2e9; L.clock += 15_000; await L.go(); assert.equal(L.chain.get('c').state, 'done');
});
test('checks: twenty of the model at most, those of the person never go and stay the person\'s', async t => {
  const L = setup(t, o => ({ ...ok, check: `node ${o.goal.seq === 24 ? 1 : o.goal.seq}` })); put(L, 'c', ['1. x\n   check: node 1', ...Array.from({ length: 23 }, (_, i) => `${i + 2}. x`)].join('\n')); await L.go(60); const c = L.chain.get('c').checks; assert.equal(c.filter(x => x.by === 'model').length, 20); assert.deepEqual(c.filter(x => x.by === 'person').map(x => x.command), ['node 1']);
});
test('what the next session of a goal gets: the mode of the chat as it is now, the level and the words of the end of the part; two chats take turns; every end is announced', async t => {
  const said = [], seen = [], modes = {}, level = { state: 'failed', first: '8 left' }, L = setup(t, (o, n) => { seen.push([o.run.chat, o.goal.level ?? null, !!o.goal.stand, o.run.opts.mode]); if (n === 1) modes.c = 'manual'; return n === 1 ? no({ progress: true, stand: true, level }) : n === 3 ? { ...ok, taken: true, requestId: 'r3' } : ok; }, { announce: (c, r) => said.push([c, r]), modes: ['bypass', 'manual'], settings: c => ({ dir: null, opts: { mode: modes[c] ?? 'bypass' } }) });
  L.clock++; put(L, 'c', 'a'); put(L, 'd', 'b', join(L.root, 'other')); for (let i = 0; i < 6; i++) { L.clock++; await L.chain.tick(); } assert.deepEqual(seen, [['c', null, false, 'bypass'], ['d', null, false, 'bypass'], ['c', level, true, 'manual']]);
  assert.match(said[0][1], /^goal-/); assert.deepEqual([said[0][0], ...said[1], L.chain.unseen().length], ['d', 'c', null, 1]);
});
test('a chat that was deleted while nobody listened (engine off, an older version, rows held by another window) is gone at the next start, and its folder is free', async t => {
  const gone = new Set(), L = setup(t, () => ({ end: 'stopped' }), { dead: c => gone.has(c) }); put(L, 'c', 'a'); await rest(20); put(L, 'd', 'b', join(L.root, 'other')); await rest(20);
  gone.add('c'); kill(L); assert.equal(L.chain.get('c'), null); assert.deepEqual(L.chain.rows.runs(false).map(r => r.chat), ['d']); assert.match(put(L, 'e', 'x'), /is set/, 'its folder is free');
});
test('goals switched off in Settings: each open run is paused with that reason, also one that waits or whose turn it is not; nothing starts; resume and new goals are answered, the rest works', async t => {
  let off = false, stops = 0, free; const L = setup(t, () => new Promise(r => { free = r; }), { off: g => off && g === 'goals', stopGoal: async () => { stops++; } }); put(L, 'c', '1. a\n2. b'); await rest(20); put(L, 'd', 'x', join(L.root, 'other')); off = true; await L.chain.tick();
  for (const c of ['c', 'd']) assert.match(L.chain.get(c).why, /^Goals are turned off in Settings, Tools/); assert.equal(stops, 1); free({ end: 'stopped' }); await rest(20); assert.deepEqual([L.chain.get('c').state, L.calls.length], ['paused', 1]); assert.match(L.chain.get('c').why, /turned off/);
  for (const w of ['resume', 'a new one']) assert.match(put(L, 'c', w), /^Goals are turned off\./); assert.match(put(L, 'c', 'status'), /^Paused: Goals are turned off/); assert.match(put(L, 'c', 'pause'), /^Paused/); assert.equal(L.chain.get('c').list.length, 1); assert.match(put(L, 'd', 'clear', join(L.root, 'other')), /^Cleared/);
  off = false; await L.chain.tick(); assert.equal(L.calls.length, 1, 'only the person starts it again'); assert.equal(put(L, 'c', 'resume'), 'Going on.'); await rest(20); assert.equal(L.calls.length, 2);
});
test('the end of a reply starts the run that waited for it at once; a pause behind a break and the minute after a start stay', async t => {
  let talks = true; const L = setup(t, () => ok, { ready: () => talks && 'Waiting for your message to be answered' }); put(L, 'c', 'a'); await L.chain.tick(); talks = false; await L.chain.tick(); await L.chain.tick('d'); assert.equal(L.calls.length, 0); await L.chain.tick('c'); assert.equal(L.calls.length, 1);
  const M = setup(t, () => broken(), { ask: async () => false }); put(M, 'c', 'a'); await M.chain.tick(); await M.chain.tick(); const at = M.chain.get('c').waitUntil; assert.ok(at > M.clock); await M.chain.tick('c'); assert.equal(M.chain.get('c').waitUntil, at); assert.equal(M.calls.length, 1);
  const N = setup(t, () => ok); put(N, 'c', 'a'); N.chain.close(); N.open(); N.chain.start(60_000); await N.chain.tick('c'); assert.equal(N.calls.length, 0);
});
test('the Stop button of the page (it reaches the session, not the run) holds with a full disk; row and goal follow when there is room', async t => {
  let free; const bad = {}, L = setup(t, o => { o.onStep({ steps: 3 }); return new Promise(r => { free = r; }); }, refusing(bad)); put(L, 'c', '1. a\n2. b'); await rest(20); bad.now = true; free({ end: 'stopped' }); await rest(20); assert.deepEqual([L.chain.get('c').state, L.chain.get('c').why], ['paused', 'You stopped it']);
  L.clock += 300_001; await L.chain.tick(); assert.equal(L.chain.rows.runs()[0].state, 'working', 'the row is behind'); bad.now = false; await L.chain.tick(); assert.equal(L.calls.length, 1); assert.equal(L.chain.rows.runs()[0].state, 'paused'); assert.equal(L.chain.rows.goals(L.chain.get('c').id)[0].back, 'The person stopped it for a while'); kill(L); await L.chain.tick(); assert.deepEqual([L.calls.length, L.chain.get('c').ends], [1, 0]);
});
test('the row of a stopped run follows also while another chat works for hours', async t => {
  const bad = {}, L = setup(t, () => new Promise(() => {}), refusing(bad)); put(L, 'c', 'a'); await rest(20); put(L, 'd', 'b', join(L.root, 'other')); bad.now = true; put(L, 'd', 'pause', join(L.root, 'other')); bad.now = false; await L.chain.tick(); assert.equal(L.chain.working(), 'c'); assert.equal(L.chain.rows.runs().find(r => r.chat === 'd').state, 'paused');
});
test('a stop that was not heard is said again also when the disk takes no step', async t => {
  let n = 0, on = true; const bad = {}, L = setup(t, async o => { await rest(20); for (; n < 40 && on; n++) { o.onStep({ steps: o.goal.steps + 1 }); await rest(1); } return { end: 'stopped' }; }, { ...refusing(bad), stopGoal: async () => { if (n) on = false; } }); put(L, 'c', 'a'); await rest(5); bad.now = true; put(L, 'c', 'stop'); await until(() => !on || n > 39, L); assert.ok(n < 5, `${n} replies`);
});
test('an end of the app or the engine while a check runs before the first reply counts; one while the model is asked for its first reply does not', async t => {
  let gate = true; const L = setup(t, (o, n) => { if (n === 1) o.onStep({ steps: 1 }); o.onCall('gate', true); if (!gate) o.onCall('gate', false); return new Promise(() => {}); }); put(L, 'c', 'a'); await rest(20); kill(L); gate = false; await Promise.race([L.chain.tick(), rest(20)]); kill(L); assert.equal(L.chain.get('c').ends, 1); gate = true; await Promise.race([L.chain.tick(), rest(20)]); kill(L); assert.equal(L.chain.get('c').ends, 2);
  await L.chain.tick(); const n = L.calls.length, row = L.chain.view('c').run.rows[0]; assert.deepEqual([n, row.state, row.end], [3, 'parked', 'crash']);
  const M = setup(t, o => { o.onCall('gate', true); return broken({ by: 'process' }); }); put(M, 'c', 'a'); for (let i = 0; i < 6; i++) { await M.chain.tick(); M.clock += 3e5; } assert.deepEqual([M.calls.length, M.chain.view('c').run.rows[0].end], [2, 'crash']);
  const N = setup(t, (o, n) => { if (n < 5) { for (let i = 0; i < 5; i++) o.onStep({ steps: o.goal.steps + 1 }); o.onCall('gate', true); o.onCall('claim', 'done'); return broken({ reached: true }); } return ok; }, { ask: async () => true }); put(N, 'c', 'a'); await hours(N, N.clock + 3600e3); assert.equal(N.chain.view('c').run.rows[0].state, 'reached', 'a claim after five steps is no quick break');
});
test('the mode of the chat was changed to one where goals may not run: paused with words, also after a break; the last goal just ends', async t => {
  for (const [first, then] of [[ok, 'plan'], [broken({ reached: true }), 'plan']]) {
    let asked = 0, mode = 'bypass'; const L = setup(t, (o, n) => { if (n > 1) return ok; mode = then; return first; }, { settings: () => ({ dir: null, opts: { mode } }), ask: async () => { asked++; return true; } }); put(L, 'c', '1. a\n2. b'); await hours(L, L.clock + 3600e3); assert.equal(L.calls.length, 1); assert.equal(asked, 0); assert.equal(L.chain.get('c').state, 'paused'); assert.match(L.chain.get('c').why, /nothing starts in Read only.*\/goal resume/); assert.throws(() => L.chain.resume('c'), /nothing starts in Read only/); mode = 'bypass'; assert.equal(put(L, 'c', 'resume'), 'Going on.'); assert.equal((await L.go()).run.state, 'done');
  }
  let mode = 'bypass'; const L = setup(t, () => { mode = 'plan'; return ok; }, { settings: () => ({ dir: null, opts: { mode } }) }); put(L, 'c', 'a'); assert.equal((await L.go()).run.state, 'done');
});
test('a request that is over the limit each time gets a session without its history; a mere outage keeps the session', async t => {
  const used = []; let up = true; const L = setup(t, o => { used.push(o.goal.used); return o.goal.used ? ok : broken({ by: 'limit', reached: true, why: 'Request too large' }); }, { ask: async () => up }); put(L, 'c', '1. a\n2. b'); await L.chain.tick(); up = false; await hours(L, L.clock + 2 * 3600e3); assert.deepEqual(used, [0]); up = true; await hours(L, L.clock + 12 * 3600e3);
  assert.deepEqual(L.chain.view('c').run.rows.map(r => r.state), ['reached', 'reached']); assert.ok(used.filter(x => !x).length <= 38, String(used));
  const M = setup(t, (o, n) => { assert.equal(o.goal.used, 0, 'nobody knows that the model answers at all'); return n < 20 ? broken({ by: 'limit', reached: true, why: '429' }) : ok; }); put(M, 'c', 'a'); await hours(M, M.clock + 9 * 3600e3); assert.equal(M.chain.get('c').state, 'done');
});
test('a second chat reads that it waits for the goal of another one, from the first word until its turn', async t => {
  let free; const told = [], L = setup(t, o => (o.run.chat === 'c' ? new Promise(r => { free = () => r(ok); }) : ok), { tell: r => told.push([r.chat, L.chain.view(r.chat)?.phase]) }), other = join(L.root, 'other'); put(L, 'd', 'x', other); L.chain.pause('d'); put(L, 'c', 'a'); await rest(20); L.chain.resume('d'); assert.match(put(L, 'd', '1. b\n2. c', other), /^Added as goals/);
  assert.match(put(L, 'd', 'status', other), /^Waiting: The goal of another chat is in work/); const v = L.chain.view('d'); assert.deepEqual([v.phase, v.why, v.run.state, v.run.why], ['blocked', 'The goal of another chat is in work', 'waiting', 'The goal of another chat is in work']); assert.deepEqual(told.at(-1), ['d', 'blocked']); assert.equal(L.chain.view('c').phase, 'active');
  await L.chain.clear('d'); assert.match(put(L, 'd', 'e', other), /^The goal is set\. It waits for the goal of another chat\./); await L.chain.clear('d'); assert.match(put(L, 'd', '1. e\n2. f', other), /^2 goals are set\. The first one waits for the goal of another chat: "e"\./); free(); await until(() => L.chain.get('d').state === 'done', L); assert.equal(L.chain.view('d').phase, 'complete');
  const K = setup(t, () => new Promise(() => {}), { tell: r => seen.push([r.chat, K.chain.view(r.chat)?.phase]) }), seen = []; put(K, 'c', 'a'); put(K, 'd', 'b', join(K.root, 'other')); await rest(20); assert.ok(seen.some(([c, p]) => c !== K.chain.working() && p === 'blocked'), 'the page of the one that waits hears it');
});
test('an end that was saved and then refused does not come back after a break', async t => {
  let n = 0; const L = setup(t, o => { if (n++) return o.goal.result ? { end: 'ended', phase: 'complete', ...o.goal.result } : ok; o.onCall('end', { label: 'look', why: 'All green.' }); o.onCall('claim', 'done'); o.onCall('claim', null); return broken({ reached: true }); }); put(L, 'c', 'a'); await L.go(); assert.equal(L.chain.view('c').run.rows[0].why, 'seen');
});
test('the folder of a deleted chat whose rows could not go: words while they are there, then it is free; what is deleted is not loaded', async t => {
  const bad = {}, L = setup(t, () => new Promise(() => {}), refusing(bad, 'EBUSY')); put(L, 'c', 'a'); await rest(20); bad.now = true; assert.throws(() => L.chain.drop('c')); assert.throws(() => put(L, 'd', 'b'), /deleted chat still holds this folder.*Try again/); assert.throws(() => put(L, 'd', 'b', join(L.root, 'other')), /no space/); bad.now = false; assert.match(put(L, 'd', 'b'), /is set/); assert.deepEqual(L.chain.rows.runs(false).map(r => r.chat), ['d']);
  const M = setup(t, () => ok, refusing(bad, 'EBUSY')); put(M, 'c', 'a'); M.chain.close(); const other = new DatabaseSync(join(M.root, 'data/runs.sqlite')); other.exec('PRAGMA locking_mode=EXCLUSIVE; BEGIN EXCLUSIVE'); const real = globalThis.setTimeout; let again; globalThis.setTimeout = (f, ms, ...a) => (ms === 60_000 ? (again = f, { unref() {} }) : real(f, ms, ...a)); t.after(() => { globalThis.setTimeout = real; }); M.open(); assert.throws(() => M.chain.drop('c')); other.exec('COMMIT'); other.close(); bad.now = true; again(); bad.now = false; assert.equal(M.chain.failed(), null); assert.equal(M.chain.get('c'), null); assert.equal(M.chain.rows.runs(false).length, 1, 'its rows are still there');
});
test('a damaged run that is done: resume says no raw word', async t => {
  let n = 0; const L = setup(t, () => (++n === 1 ? new Promise(() => {}) : ok)); put(L, 'c', 'a'); await rest(20); const id = L.chain.get('c').id; L.chain.close(); hurt(L, id, d => d.replace('"list"', '"lxst"')); assert.equal(put(L, 'c', 'resume'), 'Going on.'); assert.equal((await L.go()).run.state, 'done'); assert.match(put(L, 'c', 'resume'), /^There is no goal to continue/); assert.equal((await L.go()).run.state, 'done');
});
test('news that was given is gone also when a new run began before the chat had read it', async t => {
  const L = setup(t, () => ok); put(L, 'c', 'a'); await L.go(); const n = L.chain.news('c'); put(L, 'd', 'x'); await until(() => L.chain.get('d').state === 'done', L); put(L, 'c', 'b'); n.told(); await L.go(); assert.equal(L.chain.news('c').text.split('\n').length, 1); assert.match(L.chain.news('c').text, /: b /);
});
test('paused or cleared while the start is saved, while the small question is asked, or while a session is given up: no session starts, the pause stays', async t => {
  for (const act of ['pause', 'clear']) {
    let free, slow = true; const L = setup(t, () => ok, { begin: () => slow && new Promise(r => { free = r; }) }); put(L, 'c', 'a'); await rest(20); await L.chain[act]('c'); slow = false; free(); await rest(20); assert.equal(L.calls.length, 0, act); if (act === 'pause') { assert.equal(L.chain.get('c').list.length, 1); L.chain.resume('c'); assert.equal((await L.go()).run.state, 'done'); } else assert.deepEqual(L.chain.rows.goals(L.chain.rows.runs(false)[0].id), []);
    let answer; const M = setup(t, () => broken(), { ask: () => new Promise(r => { answer = r; }) }); put(M, 'c', 'a'); await until(() => answer, M); await M.chain[act]('c'); const n = M.calls.length; answer(true); await rest(20); assert.equal(M.calls.length, n, act); if (act === 'pause') assert.deepEqual([M.chain.get('c').state, M.chain.get('c').why], ['paused', 'You paused it']); else assert.equal(M.chain.rows.runs(false)[0].why, 'Cleared');
  }
  let left; const L = setup(t, o => { o.onStep({ steps: o.goal.steps + 1 }); return broken({ by: 'process' }); }, { leaveGoal: () => new Promise(r => { left = r; }) }); put(L, 'c', '1. a\n2. b'); for (let i = 0; !left; i++) { assert.ok(i < 9); await Promise.race([L.chain.tick(), rest(20)]); } await L.chain.pause('c'); left(); await until(() => !L.chain.working(), L); assert.deepEqual([L.chain.view('c').run.rows[0].end, L.chain.get('c').state, L.chain.get('c').why], ['crash', 'paused', 'You paused it']);
});
test('a goal that breaks the engine: its session is closed before a new one opens; with changed files the next goal does not start on half a work', async t => {
  const seen = []; let n = 0; const L = setup(t, o => { seen.push('run ' + o.goal.used); if (!n++) o.onStep({ files: ['half.js'] }); return broken({ reached: true }); }, { ask: async () => true, leaveGoal: async (run, g) => { seen.push('leave ' + g.used); } }); put(L, 'c', '1. a\n2. b'); await hours(L, L.clock + 3600e3);
  assert.deepEqual(seen, ['run 0', 'run 0', 'leave 0', 'run 1', 'leave 1', 'run 2', 'run 2', 'leave 2'], 'the third session asks the gate'); assert.match(L.chain.get('c').why, /still in your files/); assert.equal(L.chain.get('c').list.length, 1);
});
test('a sudden end after a normal closing counts', async t => {
  const M = setup(t, o => { o.onStep({ steps: 1 }); return new Promise(() => {}); }); put(M, 'c', 'a'); M.chain.close(); M.open(); await Promise.race([M.chain.tick(), rest(20)]); kill(M); assert.equal(M.chain.get('c').ends, 1, 'closed before its first goal began');
  const L = setup(t, o => { o.onStep({ steps: o.goal.steps + 1 }); return new Promise(() => {}); }); put(L, 'c', 'a'); await rest(20); L.chain.close(); L.open(); assert.equal(L.chain.get('c').ends, 0); void L.chain.tick(); await rest(20); kill(L); assert.equal(L.chain.get('c').ends, 1);
});
test('Pause, then Resume at once while a reply is streamed: the Harness writes the piece of the reply that came, and the goal goes on', async t => {
  let cut = null; const opened = [], agent = { status: () => ({}), endGoal: async () => {}, stop: async () => { await rest(10); cut?.(); }, goalOutcome: async () => ({ goal: { phase: opened.length > 1 ? 'complete' : 'paused' }, state: ok }),
    runTurn: async o => { opened.push(o.chatId); return { ended: opened.length > 1 ? Promise.resolve({}) : new Promise(r => { cut = () => { o.goal.onEvent({ type: 'assistant/message', data: { interrupted: true } }); r({ reason: { kind: 'aborted' } }); }; }) }; } };
  const L = setup(t, null, createGoalRunner({ agent })); put(L, 'c', 'a'); await until(() => cut, L); put(L, 'c', 'pause'); assert.equal(put(L, 'c', 'resume'), 'Going on.'); await until(() => !L.chain.working(), L); await L.go(); assert.deepEqual([L.chain.get('c').state, opened.length, new Set(opened).size], ['done', 2, 1]); assert.equal(L.chain.view('c').run.rows[0].steps, 0);
});
test('a stop of the person that the Harness never confirms: paused at once, nothing goes on; a Resume behind it counts, also when a reply came in between', async t => {
  for (const end of [broken({ reached: true, why: 'The assistant did not confirm that it stopped.' }), { end: 'stopped' }]) {
    let free, o; const L = setup(t, (x, n) => (n === 1 ? (o = x, new Promise(r => { free = r; })) : ok)); put(L, 'c', '1. a\n2. b'); await rest(20); o.onCall('stop'); assert.deepEqual([L.chain.get('c').state, L.chain.get('c').why, L.chain.rows.runs()[0].state], ['paused', 'You stopped it', 'paused']); free(end); await rest(20); for (let i = 0; i < 5; i++) { L.clock += 3e5; await L.chain.tick(); }
    assert.deepEqual([L.calls.length, L.chain.get('c').state, L.chain.get('c').why], [1, 'paused', end.why ? `You stopped it, but the end of the session was not confirmed: ${end.why}` : 'You stopped it']); assert.equal(put(L, 'c', 'resume'), 'Going on.'); assert.equal((await L.go()).run.state, 'done');
    const M = setup(t, (x, n) => (n === 1 ? (o = x, new Promise(r => { free = r; })) : ok)); put(M, 'c', '1. a\n2. b'); await rest(20); o.onCall('stop'); assert.equal(put(M, 'c', 'resume'), 'Going on.'); o.onStep({ steps: 1 }); free(end); await rest(20); await hours(M, M.clock + 3600e3); assert.equal(M.chain.get('c').state, 'done');
  }
});
test('the mode of the chat is changed while no session of it runs, or while one does: the goals stop with words; a wider mode starts nothing, and a session that ends late gives no right back', async t => {
  for (const when of ['an outage', 'the turn of another chat', 'the minute after a start']) {
    let up = false, free; const L = setup(t, (o, n) => (o.run.chat === 'd' ? new Promise(r => { free = () => r(ok); }) : n === 1 && when === 'an outage' ? broken() : ok), { ask: async () => up }); if (when === 'the turn of another chat') { put(L, 'd', 'x', join(L.root, 'other')); await rest(20); } put(L, 'c', '1. a\n2. b'); if (when === 'an outage') await hours(L, L.clock + 60_000); else if (!free) { kill(L); L.chain.start(60_000); }
    const n = L.calls.length; L.chain.mode('c', 'plan'); assert.equal(L.chain.get('c').state, 'paused', when); assert.match(L.chain.get('c').why, /nothing starts in Read only/); up = true; free?.(); await rest(20); L.clock += 3e5; await L.chain.tick(); assert.equal(L.calls.length, n, when); assert.throws(() => L.chain.resume('c'), /nothing starts in Read only/); L.chain.mode('c', 'bypass'); await L.chain.tick(); assert.equal(L.chain.get('c').state, 'paused', 'only Resume starts it'); L.chain.resume('c'); assert.equal((await L.go()).run.state, 'done');
  }
  let free, stops = 0; const M = setup(t, (o, n) => (n === 1 ? new Promise(r => { free = r; }) : ok), { stopGoal: async () => { stops++; } }); put(M, 'c', '1. a\n2. b'); await rest(20); M.chain.mode('c', 'plan'); assert.equal(stops, 1); free({ end: 'stopped' }); await rest(20); assert.deepEqual([M.chain.get('c').opts.mode, M.chain.get('c').state], ['plan', 'paused']); M.chain.mode('nobody', 'plan');
});
test('the last goal has ended and the run looks once more: the model that the run knew counts, not a chat that nobody has written in since the start of the app', async t => {
  const L = setup(t, () => ok, { settings: (chat, known) => ({ dir: null, opts: { mode: 'bypass', choice: known?.choice ?? 'none' } }), ready: run => (run.opts.choice === 'none' ? 'Waiting for the model' : null) }); L.chain.command('c', 'a', { dir: L.dir, opts: { ...opts, choice: 'A' } }); await L.go(); assert.equal(L.chain.get('c').state, 'done');
});
test('a limit for a day keeps the session for an hour, then one new session and no more; a reply starts the count again', async t => {
  let odd = 0; const at = [], day = 24 * 3600e3, L = setup(t, o => { if (o.goal.used !== at.length) at.push(L.clock - 1_000_000); return L.clock > 1_000_000 + day ? ok : broken({ by: at.length && !odd++ ? 'app' : 'limit', reached: true, why: 'tokens per day' }); }, { ask: async () => true }); put(L, 'c', 'a'); await hours(L, L.clock + 2 * day); assert.equal(L.chain.get('c').state, 'done'); assert.equal(at.length, 1); assert.ok(at[0] >= 3600e3 && at[0] < 4200e3, String(at));
  const used = [], M = setup(t, (o, n) => { used.push(o.goal.used); if (n === 30) o.onStep({ steps: o.goal.steps + 1 }); return n > 60 ? ok : broken({ by: 'limit', reached: true, why: '429' }); }, { ask: async () => true }); put(M, 'c', 'a'); await hours(M, M.clock + day); assert.deepEqual([used[18], used[19], used[46], used[47], used.at(-1)], [0, 1, 1, 2, 2]);
});
/** The loop over a list in which `bad` goals are answered `k` times in each session and then get empty replies only. A reply takes two seconds. */
const empty = broken({ by: 'empty', reached: true, why: 'nothing came' }), minutes = L => (L.clock - 1_000_000) / 60_000, ends = L => L.chain.view('c').run.rows.map(r => r.state);
const stuck = (t, list, k, bad, more = {}) => { const seen = [], L = setup(t, o => { if (!bad(o)) return ok; const id = o.goal.seq + '.' + o.goal.used; if (!seen.includes(id)) for (let i = 0; i < k; i++) { L.clock += 2000; o.onStep({ steps: o.goal.steps + 1 }); } seen.push(id); return empty; }, { ask: async () => true, ...more }); L.seen = seen; put(L, 'c', list); return L; };
test('three empty replies in a row and the goal goes on in a new session; three such sessions and it is set aside, also when each of them was answered at first; then the list goes on', async t => {
  for (const k of [0, 1, 4]) {
    const L = stuck(t, '1. a\n2. b\n3. c\n4. d', k, o => o.goal.seq < 3); await hours(L, L.clock + 24 * 3600e3); assert.deepEqual([L.chain.get('c').state, L.chain.view('c').run.rows.map(r => [r.state, r.end, r.why])], ['done', [...Array(2).fill(['parked', 'engine', 'This goal breaks the engine: nothing came']), ['reached', null, 'seen'], ['reached', null, 'seen']]]);
    assert.deepEqual(L.seen, [1, 2].flatMap(g => [0, 1, 2].flatMap(s => Array(3).fill(g + '.' + s)))); assert.ok(minutes(L) < (k ? 5 : 30), String(minutes(L)));
  }
});
test('only empty replies behind work: the gate is asked once in a new session, without a request, before the work is taken back', async t => {
  for (const [green, more] of [[true, { files: ['a.txt'] }], [true, { acted: true }], [false, { files: ['a.txt'] }]]) {
    const claims = [], L = setup(t, o => { if (!o.goal.steps) o.onStep({ steps: 1, ...more }); if (!o.goal.claimed) return empty; claims.push([o.goal.claimed, o.goal.back, L.calls.length]); if (green) return ok; o.onCall('claim', null); return empty; }, { ask: async () => true }); put(L, 'c', 'a'); await hours(L, L.clock + 24 * 3600e3);
    assert.deepEqual([claims, L.calls.length], [[['done', 'nothing came', 10]], green ? 10 : 12]); assert.equal(ends(L)[0], green ? 'reached' : 'parked');
  }
});
test('the engine refuses each session behind work: the gate is asked once in a new session, without a request, before the work is taken back', async t => {
  for (const green of [true, false]) {
    const order = [], L = setup(t, o => { order.push((o.goal.claimed ? 'gate ' : 'run ') + o.goal.used); if (!o.goal.steps) o.onStep({ steps: 1, files: ['a.txt'] }); if (!o.goal.claimed) return broken({ reached: true, why: 'refused' }); assert.equal(o.goal.back, 'refused'); if (green) return ok; o.onCall('claim', null); return broken({ reached: true, why: 'refused' }); }, { ask: async () => true, leaveGoal: async (run, g) => { order.push('leave ' + g.used); } }); put(L, 'c', 'a'); await hours(L, L.clock + 24 * 3600e3);
    const at = order.findIndex(x => x.startsWith('gate')); assert.equal(order[at - 1], 'leave ' + (Number(order[at].slice(5)) - 1), 'the old session is left first'); assert.deepEqual([order.filter(x => x.startsWith('gate')).length, ends(L)[0]], [1, green ? 'reached' : 'parked'], order.join());
  }
});
test('goals with empty replies do not count for "two in a row broke the engine"', async t => {
  const L = setup(t, o => (o.goal.seq < 3 ? empty : o.goal.seq < 5 ? broken({ reached: true }) : ok), { ask: async () => true }); put(L, 'c', '1. a\n2. b\n3. c\n4. d\n5. e'); await hours(L, L.clock + 24 * 3600e3); assert.deepEqual([L.chain.get('c').state, L.chain.get('c').why, ends(L)], ['paused', 'Two goals in a row broke the app or the engine', Array(4).fill('parked')]);
});
test('a new session that is well costs no goal; five steps between two stuck sessions start the count again', async t => {
  let L = setup(t, o => (o.goal.used ? ok : empty), { ask: async () => true }); put(L, 'c', '1. a\n2. b\n3. c'); await hours(L, L.clock + 24 * 3600e3); assert.deepEqual(ends(L), ['reached', 'reached', 'reached']); assert.ok(minutes(L) < 2, String(minutes(L)));
  for (const steps of [5, 4]) { let last = -1; L = setup(t, o => { if (o.goal.used !== last) { last = o.goal.used; if (last > 3) return ok; for (let i = 0; i < steps; i++) o.onStep({ steps: o.goal.steps + 1 }); } return empty; }, { ask: async () => true }); put(L, 'c', 'a'); await hours(L, L.clock + 24 * 3600e3); assert.equal(ends(L)[0], steps === 5 ? 'reached' : 'parked'); }
  let n = 0; const M = setup(t, o => { if (++n > 20) return ok; if (n % 2) return empty; o.onStep({ steps: o.goal.steps + 1 }); return empty; }, { ask: async () => true }); put(M, 'c', 'a'); await hours(M, M.clock + 24 * 3600e3); assert.deepEqual([ends(M), new Set(M.calls).size, M.chain.rows.goals(M.chain.get('c').id)[0].used], [['reached'], 1, 0], 'a reply between them: not three in a row');
});
test('a model that is away costs no goal: behind a goal that only got empty replies the small question is asked first. A list that is through does not wait for it; a pause of the person holds', async t => {
  let away = false; const L = stuck(t, '1. a\n2. b\n3. c', 0, o => o.goal.seq < 3, { ask: async () => !away }); while (ends(L).at(-1) !== 'parked' || ends(L).length < 2) { assert.ok(minutes(L) < 600); await L.chain.tick(); L.clock = Math.max(L.clock + 1, L.chain.get('c').waitUntil); if (ends(L)[1] === 'parked') away = true; }
  const n = L.calls.length; await hours(L, L.clock + 10 * 3600e3); assert.deepEqual([L.calls.length, L.chain.get('c').state, L.chain.get('c').why], [n, 'waiting', 'nothing came']); away = false; await hours(L, L.clock + 3600e3); assert.deepEqual([L.chain.get('c').state, ends(L)], ['done', ['parked', 'parked', 'reached']]);
  let last = 0; const M = setup(t, () => (++last, empty), { ask: async () => last < 9 }); put(M, 'c', 'a'); await hours(M, M.clock + 24 * 3600e3); assert.deepEqual([M.chain.get('c').state, ends(M)], ['done', ['parked']]);
  let tries = 0, P = setup(t, o => { if (++tries === 9) o.onCall('stop'); return empty; }, { ask: async () => true }); put(P, 'c', 'a'); await hours(P, P.clock + 24 * 3600e3); assert.deepEqual([P.chain.get('c').state, P.chain.get('c').why, ends(P), tries], ['paused', 'You stopped it', ['paused'], 9].with(2, ends(P))); assert.equal(P.chain.goalOf('c').seq, 1, 'it is not set aside');
});
test('the count of empty replies and of refusals begins anew with a Resume and with a start of the app; refusals before the empty replies do not count', async t => {
  for (const how of ['resume', 'restart']) {
    let n = 0; const L = setup(t, () => (++n <= 16 ? empty : ok), { ask: async () => true }); put(L, 'c', 'a'); while (n < 8) { assert.ok(minutes(L) < 600); await L.chain.tick(); L.clock = Math.max(L.clock + 1, L.chain.get('c').waitUntil); } assert.deepEqual([L.chain.goalOf('c').stuck, L.chain.goalOf('c').empties], [2, 2]);
    if (how === 'resume') { await L.chain.pause('c'); L.chain.resume('c', opts); } else kill(L); assert.deepEqual(['stuck', 'empties', 'limits'].map(k => L.chain.goalOf('c')[k]), [0, 0, 0], how); await hours(L, L.clock + 24 * 3600e3); assert.deepEqual([n, ends(L)], [17, ['reached']], how);
  }
  let n = 0; const L = setup(t, () => (minutes(L) < 80 ? broken({ by: 'limit', reached: true }) : ++n < 9 ? empty : ok), { ask: async () => true }); put(L, 'c', 'a'); await hours(L, L.clock + 24 * 3600e3); assert.deepEqual([L.chain.get('c').state, ends(L)], ['done', ['reached']]);
});
test('words that waited behind goals that were removed are there after the app died, in one row only: behind new goals, and gone when the person took them away', async t => {
  const L = setup(t, () => new Promise(() => {})), one = [{ id: '1', text: 'x', held: true }], kept = () => L.chain.rows.runs(false).filter(r => r.queue?.length).length, waits = () => L.chain.waiting(); put(L, 'c', 'a'); await rest(20); L.chain.queued('c', one); put(L, 'c', 'clear'); await rest(20);
  kill(L); assert.deepEqual(waits(), [{ chat: 'c', queue: one }]); assert.equal(L.chain.get('c'), null); assert.equal(L.chain.news('c'), null); put(L, 'c', 'b'); await rest(20); assert.equal(kept(), 1); kill(L); assert.deepEqual(waits(), [{ chat: 'c', queue: one }]);
  put(L, 'c', 'clear'); await rest(20); const row = () => L.chain.rows.runs(false).findLast(r => r.queue?.length || r.why === 'Cleared'), { id, ...was } = { ...row(), base: 7 }; L.chain.rows.putRun({ id, ...was }); L.chain.queued('c', []); assert.deepEqual(L.chain.rows.run(id), { id, ...was, queue: [] }, 'what the row has learned since (a version) stays'); assert.equal(kept(), 0); kill(L); assert.deepEqual(waits(), []);
  put(L, 'c', 'b'); await rest(20); L.chain.queued('c', one); put(L, 'c', 'clear'); await rest(20); L.chain.queued('c', []); put(L, 'c', 'c'); await rest(20); assert.equal(kept(), 0, 'taken away before the next list: it does not come back'); kill(L); assert.deepEqual(waits(), []);
  const M = setup(t, () => ok); put(M, 'c', 'a'); M.chain.queued('c', one); assert.equal((await M.go()).run.state, 'done'); put(M, 'c', 'b'); assert.equal(M.chain.rows.runs(false).filter(r => r.queue?.length).length, 1); kill(M); assert.deepEqual(M.chain.waiting(), [{ chat: 'c', queue: one }], 'a list after a finished one takes them over'); M.chain.drop('c'); assert.deepEqual(M.chain.waiting(), []);
  const N = setup(t, () => ok); put(N, 'c', 'a'); N.chain.queued('c', one); await N.go(); put(N, 'c', 'clear'); N.chain.news('c').told(); kill(N); assert.equal(N.chain.waiting().length, 1); assert.equal(N.chain.news('c'), null, 'what the chat knows already is not told again');
  const O = setup(t, () => ok); put(O, 'c', 'a'); await O.go(); O.chain.queued('c', one); O.chain.giveWay('c'); O.chain.queued('c', []); kill(O); assert.deepEqual(O.chain.waiting(), [], 'taken away while a goal of the old kind has the bar');
});
test('words that waited are given back once the rows can be read: at the start, or later when another program held the file; not those of a deleted chat', async t => {
  const one = [{ id: '1', text: 'x' }], got = [], bad = {}, more = { keepWords: (...x) => got.push(x), dead: chat => chat === dead, ...refusing(bad, 'EBUSY') }; let dead = null; const L = setup(t, () => new Promise(() => {}), more); put(L, 'c', 'a'); put(L, 'd', 'b', join(L.root, 'other')); await rest(20); for (const c of ['c', 'd']) L.chain.queued(c, one);
  kill(L); L.chain.start(60_000); assert.deepEqual(got.splice(0), [['c', one], ['d', one]]); L.chain.rows.close(); const db = new DatabaseSync(join(L.root, 'data/runs.sqlite')); db.exec('PRAGMA locking_mode=EXCLUSIVE; BEGIN EXCLUSIVE');
  const real = globalThis.setTimeout; let again; globalThis.setTimeout = (f, ms, ...a) => (ms === 60_000 ? (again = f, { unref() {} }) : real(f, ms, ...a)); t.after(() => { globalThis.setTimeout = real; }); L.open(); L.chain.start(60_000); assert.deepEqual(got, []); dead = 'd'; db.exec('COMMIT'); db.close(); bad.now = true; again(); bad.now = false; assert.deepEqual(got, [['c', one]]);
});
test('goals switched off just when the last one has ended: the run is done, not paused with nothing left', async t => {
  let off = false; const L = setup(t, () => ok, { off: g => off && g === 'goals', announce: () => { off = true; } }); put(L, 'c', 'a'); await L.chain.tick(); await L.chain.tick(); await rest(20); assert.deepEqual([L.chain.get('c').state, L.chain.get('c').why], ['done', null]);
});
test('a list that is through is done at once, also while something would hold a goal up; an open run keeps the model that it knew when the chat only told a new mode', async t => {
  let why = null; const L = setup(t, () => ok, { ready: () => why, announce: () => { why = 'Waiting for the model'; } }); put(L, 'c', 'a'); await L.chain.tick(); await L.chain.tick(); assert.deepEqual([L.chain.get('c').state, L.chain.get('c').why], ['done', null]);
  const seen = [], M = setup(t, () => ok, { settings: (chat, known) => { seen.push(known?.choice); return { dir: null, opts: { ...known, mode: 'bypass' } }; } }); M.chain.command('c', 'a', { dir: M.dir, opts: { mode: 'bypass', choice: 'far' } }); seen.length = 0; await M.go(); assert.ok(seen.length > 1 && seen.every(x => x === 'far'), String(seen)); assert.equal(M.chain.get('c').opts.choice, 'far');
});
test('news of goals that were reached outlives Clear, once', async t => {
  let n = 0; const L = setup(t, () => (++n === 2 ? new Promise(() => {}) : ok)); put(L, 'c', '1. a\n2. b'); await until(() => n === 2, L); await rest(20); void L.chain.clear('c'); assert.equal(L.chain.view('c'), null); let x = L.chain.news('c'); assert.match(x.text, /^Goal 1, please look: a/); x.told(); assert.equal(L.chain.news('c'), null);
  const M = setup(t, () => ok); put(M, 'c', 'a'); await M.go(); await M.chain.clear('c'); put(M, 'c', 'b'); await M.go(); x = M.chain.news('c'); assert.equal(x.text.split('\n').length, 2); x.told(); assert.equal(M.chain.news('c'), null); await M.chain.clear('c'); assert.equal(M.chain.news('c'), null, 'not the old ones again'); put(M, 'c', 'c'); await M.go(); await M.chain.clear('c'); M.chain.drop('c'); assert.equal(M.chain.news('c'), null);
});
test('/goal resume with another model while a session is given up: the next session has the new one', async t => {
  let left = null; const model = [], L = setup(t, (o, n) => { model.push(o.run.opts.choice?.model); return n < 3 ? broken() : ok; }, { ask: async () => true, leaveGoal: () => new Promise(r => { left = r; }) }); L.chain.command('c', 'a', { dir: L.dir, opts: { ...opts, choice: { model: 'A' } } }); for (let i = 0; !left; i++) { assert.ok(i < 9); await Promise.race([L.chain.tick(), rest(20)]); }
  L.chain.command('c', 'resume', { dir: L.dir, opts: { ...opts, choice: { model: 'B' } } }); left(); await rest(20); L.clock += 3e5; void L.chain.tick(); await until(() => model.length === 3, L); assert.deepEqual(model, ['A', 'A', 'B']);
});
test('sudden ends count also when the disk is full at each start of the app', async t => {
  const bad = {}, L = setup(t, o => { o.onStep({ steps: o.goal.steps + 1 }); return new Promise(() => {}); }, refusing(bad)); put(L, 'c', '1. a\n2. b'); await rest(20); for (let i = 1; i < 3; i++) { bad.now = true; kill(L); bad.now = false; assert.equal(L.chain.get('c').ends, i); void L.chain.tick(); await rest(20); } assert.equal(L.chain.view('c').run.rows[0].end, 'crash');
});
test('what stops the loop: a disk that is busy or full waits, an unknown fault pauses with its words', async t => {
  for (const [x, state] of [[{ errcode: 5 }, 'waiting'], [{ errcode: 261 }, 'waiting'], [{ errcode: 13 }, 'waiting'], [{ code: 'EPERM' }, 'waiting'], [{ errcode: 11 }, 'paused'], [{}, 'paused']]) { const L = setup(t, () => { throw Object.assign(new Error('odd thing'), x); }); put(L, 'c', 'a'); await L.chain.tick(); assert.deepEqual([L.chain.get('c').state, L.chain.get('c').why], [state, 'Could not go on: odd thing'], JSON.stringify(x)); }
});
test('a reached goal and Resume wipe the marks of trouble: what comes later starts from nothing', async t => {
  const L = setup(t, o => (['a', 'c'].includes(o.goal.text) ? broken({ reached: true }) : ok), { ask: async () => true }); put(L, 'c', '1. a\n2. b\n3. c\n4. d'); await hours(L, L.clock + 3600e3); assert.deepEqual([L.chain.get('c').state, L.chain.view('c').run.rows.map(r => r.end)], ['done', ['engine', null, 'engine', null]], 'not two in a row');
  const M = setup(t, o => (o.goal.seq < 3 ? broken({ reached: true }) : (o.onStep({ steps: o.goal.steps + 1 }), new Promise(() => {}))), { ask: async () => true }), marks = () => ['poison', 'fails', 'ends'].map(k => M.chain.get('c')[k]); put(M, 'c', '1. a\n2. b\n3. c'); await hours(M, M.clock + 3600e3); assert.equal(marks()[0], 2); M.chain.resume('c'); assert.equal(marks()[0], 0); await Promise.race([M.chain.tick(), rest(20)]); kill(M); assert.equal(marks()[2], 1); M.chain.resume('c'); assert.equal(marks()[2], 0);
  const N = setup(t, () => broken({ reached: true }), { ask: async () => true }); put(N, 'c', 'a'); while (!N.chain.get('c').fails) { await N.chain.tick(); N.clock += 3e5; } N.chain.resume('c'); assert.equal(N.chain.get('c').fails, 0);
});
test('facts of a session: the start is written once, an unknown one is refused', async t => {
  let o; const L = setup(t, x => { o = x; return new Promise(() => {}); }); put(L, 'c', 'a'); await rest(20); o.onCall('start', { before: { key: 'first' }, old: [] }); o.onCall('start', { before: { key: 'second' }, old: [] }); assert.equal(L.chain.rows.goals(L.chain.get('c').id)[0].start.before.key, 'first'); assert.throws(() => o.onCall('raech', 1), /does not know "raech"/);
});
test('new words for a goal whose claim is being checked: the next session asks the model, it does not go on with the old claim', async t => {
  let free = null; const seen = [], L = setup(t, (o, n) => { seen.push(['claimed', 'result', 'back', 'going'].map(k => o.goal[k] ?? null)); if (n > 1) return ok; o.onStep({ steps: 1 }); o.onCall('claim', 'done'); return new Promise(r => { free = () => r({ end: 'stopped' }); }); }, { stopGoal: async () => free() });
  put(L, 'c', 'a'); await until(() => free, L); assert.match(put(L, 'c', 'edit b'), /new words/); await until(() => L.chain.get('c').state === 'done', L); assert.deepEqual(seen, Array(2).fill([null, null, null, true]));
});
test('a goal that gets the check of an earlier goal and then another one: the earlier check guards it again', async t => {
  let free = null; const seen = [], L = setup(t, (o, n) => { seen.push(o.goal.start?.old ?? o.old); o.onCall('start', { old: o.old, ...o.goal.start, before: null }); if (n === 1 || n > 3) return ok; return new Promise(r => { free = () => r({ end: 'stopped' }); }); }, { stopGoal: async () => free() });
  put(L, 'c', '1. a\n   check: node a\n2. b\n   check: node b'); for (const x of ['node a', 'node c']) { free = null; await until(() => free, L); put(L, 'c', 'edit b\ncheck: ' + x); } await until(() => L.chain.get('c').state === 'done', L); assert.deepEqual(seen, [[], ['node a'], ['node a'], ['node a']]);
});
test('a sudden end of the app between two parts of a goal is no end inside it', async t => {
  let n = 0; const L = setup(t, o => { if (n++) return ok; o.onStep({ steps: o.goal.steps + 1 }); return no({ progress: true, files: ['p'] }); }); put(L, 'c', 'a'); await L.chain.tick(); await until(() => L.chain.goalOf('c')?.part === 2 && !L.chain.working(), L); kill(L);
  assert.deepEqual([L.chain.get('c').ends, L.chain.goalOf('c').back, L.chain.goalOf('c').going], [0, null, false]);
});
test('a session that cannot be stopped or closed: the log says why', async t => {
  let free = null; const logs = [], L = setup(t, () => new Promise(r => { free = r; }), { log: x => logs.push(x), stopGoal: async () => { throw new Error('no answer to stop'); }, leaveGoal: async () => { throw new Error('no answer to leave'); } }); put(L, 'c', 'a'); await until(() => free, L); put(L, 'c', 'clear'); await until(() => logs.length > 1, L); assert.deepEqual(logs, ['goals · no answer to stop', 'goals · no answer to leave']);
});
test('the files of all parts go to the next part, in its row and in its words', async t => {
  const seen = [], L = setup(t, (o, n) => { seen.push([o.goal.all_files ?? [], o.card.before]); return n < 3 ? no({ progress: true, files: ['p' + n] }) : ok; }); put(L, 'c', 'big'); await L.go(); assert.deepEqual(seen.map(x => x[0]), [[], ['p1'], ['p1', 'p2']]); assert.match(seen[2][1], /p2, p1/);
});
test('an end that a page has read stays read after a restart; a long run shows its last 200 goals; a run with nothing left does not say that it goes on', async t => {
  const L = setup(t, () => ({ ...ok, requestId: 'r1' })); put(L, 'c', 'a'); await L.chain.tick(); kill(L); L.chain.start(60_000); assert.equal(L.chain.get('c').state, 'working'); L.clock += 60_000; await L.go(); assert.ok(L.chain.replay('c', 'r1')); const [g] = L.chain.rows.goals(L.chain.get('c').id); kill(L); assert.deepEqual(L.chain.unseen(), []);
  L.chain.rows.tx(() => { for (let i = 2; i < 206; i++) L.chain.rows.putGoal({ ...g, id: 'g' + i, seq: i }); }); kill(L); const { rows } = L.chain.view('c').run; assert.deepEqual([rows.length, rows.at(-1).seq], [200, 205]);
});
