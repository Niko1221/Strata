// Behind the list the app looks for the next goal by itself: when it looks, what it keeps, when it rests and what wakes it. The real loop, rows, acts and saves; the sessions are played.
import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdirSync } from 'node:fs';
import { join } from 'node:path';
import { opts, sleep, world } from './helpers/goal-versions-rig.mjs';

const FAILED = { state: 'failed', key: 'k', first: 'x', failed: ['a'] }, HOUR = 3_600_000;
/** A look that changes files and finds a goal with its test, or nothing. */
async function find(S, o, goal, file = `tests/${o.goal.seq}.test.mjs`) {
  if (!o.goal.start) o.onCall('start', { before: null, old: [...o.old, 'npm test'], green: [] }); await S.write('junk.txt', 'junk'); if (!goal) return S.fail('none', { note: null });
  await S.write(file, 'red'); assert.equal((await o.onCall('clear', { keep: file })).ok, true); assert.deepEqual([S.L.get('junk.txt'), S.L.get(file)], [null, 'red']);
  const r = { phase: 'complete', label: 'found', found: { goal, check: `node --test ${file}`, before: FAILED, nameOnly: false } }; o.onCall('end', r); return { end: 'ended', ...r };
}
/** play(S, o) for the goals, look(S, o, n) for the n-th look. */
function better(t, look, play = async (S, o) => { await S.write('a.txt', o.goal.text); return S.done({ label: o.goal.by === 'look' ? 'own' : 'proved' }); }, more = {}) {
  const seen = [], L = world(t, async (S, o) => { seen.push(o); return o.look ? look(S, o, ++L.looks) : play(S, o); }, { files: { 'a.txt': 'v0' }, settings: (chat, known) => ({ dir: L.dir, opts: known }), ...more }); L.looks = 0; L.seen = seen; L.found = () => L.rows().filter(r => r.by === 'look'); return L;
}
const words = 'zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen'.split(' ');

test('continuous: the wish is a goal, then two looks from two angles; what they find becomes goals with their test, then it rests and costs nothing', async t => {
  const L = better(t, (S, o, n) => find(S, o, n === 1 && 'Empty is 0')); assert.match(L.say('continuous The import is safe'), /^The goal is set\. It starts now\..*When the list is done, the app looks for the next improvement until you stop it\.$/);
  let run = await L.go(); assert.deepEqual([run.state, run.why, L.looks], ['resting', 'Nothing more was found', 3]); assert.deepEqual(L.numbers(), [[1, 'reached', 1], [2, 'reached', 2]], 'empty looks leave no row'); assert.deepEqual(L.seen.filter(o => o.look).map(o => o.look.angle), [0, 1, 2]);
  const g = L.seen[2]; assert.deepEqual([g.goal.by, g.strict, g.card.found, g.goal.check, g.goal.byModel, g.goal.start.before.key, g.goal.start.old.at(-1)], ['look', true, true, 'node --test tests/2.test.mjs', true, 'k', 'npm test'], 'the checks of before the look guard it');
  assert.deepEqual([L.get('tests/2.test.mjs'), L.get('junk.txt'), L.run().checks.map(c => c.by)], ['red', null, ['model']]); assert.match(L.seen[1].look.wish, /The import is safe/); assert.deepEqual(L.seen[3].look.done, ['Empty is 0']);
  const n = L.seen.length; for (let i = 0; i < 50; i++) { L.clock += 60_000; await L.chain.tick(); } assert.equal(L.seen.length, n); assert.equal(L.chain.awake(), false); assert.equal(L.chain.holds(L.dir), false);
  assert.match(L.say('status'), /^Resting: Nothing more was found\nGoal 1 reached/); const v = L.chain.view('c'); assert.deepEqual([v.word, v.can.seek, v.can.edit, v.phase], ['rests', 'Look again', false, 'complete']);
});

test('without the choice a list that is done is done; /goal continue and the button look, a new goal of the person comes first', async t => {
  let hang = null; const L = better(t, (S, o, n) => (n === 1 ? new Promise(r => { hang = () => r({ end: 'stopped' }); }) : find(S, o)), undefined, { stopGoal: async () => hang?.() });
  L.say('one'); assert.equal((await L.go()).state, 'done'); assert.equal(L.looks, 0); assert.equal(L.chain.view('c').can.seek, 'Keep improving'); await L.chain.page('look', { chatId: 'c' }); void L.go(); while (!hang) await sleep(5);
  const v = L.chain.view('c'); assert.deepEqual([v.word, v.open, v.can.pause, v.can.edit, v.objective, v.run.rows.length], ['looks', 1, true, false, 'one', 1]); assert.match(L.say('status'), /^Looking for the next improvement\n/);
  assert.equal(L.say('two'), 'Added as goal 2. No check. The app then says "Please look" instead of "Reached". When the list is done, the app looks for the next improvement until you stop it.'); const run = await L.go(); assert.deepEqual([run.state, L.numbers(), L.looks], ['resting', [[1, 'reached', 1], [2, 'reached', 2]], 3]);
  assert.equal(L.say('continue'), 'Going on. When the list is done, the app looks for the next improvement until you stop it.'); await L.go(); assert.equal(L.looks, 4, 'one look between two rests');
});

test('a found goal that is not reached goes back whole, with its test: no second try, no part, nothing kept, no question; five in a row and it rests', async t => {
  const ends = [['steps-used', { progress: true }], ['stuck', {}], ['same-failure', {}], ['question', {}], ['unproved', { note: 'An old test was changed: tests/a.mjs' }]]; let n = 0;
  const L = better(t, (S, o, k) => find(S, o, `Make ${words[k]} better`), async (S, o) => { if (o.goal.by !== 'look') return S.done(); await S.write('a.txt', 'half'); return S.fail(...ends[n++]); });
  L.say('continuous one'); const run = await L.go(); assert.deepEqual([run.state, run.why, L.looks, n], ['resting', 'The last five goals that the app found were not reached', 5, 5]); assert.ok(L.found().every(r => r.state === 'parked' && r.word === 'not reached' && !r.n), JSON.stringify(L.found())); assert.deepEqual([L.get('a.txt'), L.get('tests/2.test.mjs')], ['v0', null]);
  assert.equal(L.found().at(-1).why, 'Nothing proves it: An old test was changed: tests/a.mjs'); assert.deepEqual(L.seen.at(-2).look.refused.length, 4); assert.equal(L.chain.view('c').run.asks.length, 0); assert.equal(L.chain.view('c').word, 'rests');
  await L.chain.page('again', { chatId: 'c', goal: 3 }); assert.equal(L.run().list[0].check, null, 'its test is gone');
});

test('after an hour a change of the files by the person wakes it for one look; without a change there is none; also after a restart', async t => {
  const L = better(t, (S, o) => find(S, o)); L.say('continuous one'); await L.go(); assert.equal(L.looks, 2); const hour = async () => { L.clock += HOUR + 1; await L.chain.tick(); return L.go(); };
  await hour(); assert.equal(L.looks, 2); mkdirSync(join(L.dir, 'dist'), { recursive: true }); L.put('dist/app.js', 'built'); await hour(); assert.equal(L.looks, 2, 'a build is no change of his'); L.put('mine.txt', 'typed'); await L.chain.tick(); assert.equal(L.looks, 2, 'once an hour'); await hour(); assert.equal(L.looks, 3); assert.equal(L.get('mine.txt'), 'typed'); await hour(); assert.equal(L.looks, 3);
  await L.close(); L.open(); L.chain.start(0); await L.go(); assert.deepEqual([L.looks, L.run().state, L.run().why], [3, 'resting', 'Nothing more was found']); L.put('mine.txt', 'again'); await hour(); assert.equal(L.looks, 4);
});

test('better until I stop it: work without a test stays as "please look"; ten that nobody opened and it rests; Show wakes it; "stop after this goal" ends it', async t => {
  let stop = false; const L = better(t, (S, o, n) => { assert.equal(o.look.free, true); o.onCall('start', { before: null, old: [] }); const r = { phase: 'complete', label: 'found', found: { goal: `Text ${n}`, check: null, before: null, nameOnly: false } }; o.onCall('end', r); return { end: 'ended', ...r }; },
    async (S, o) => { if (stop) L.say('stop after this goal'); assert.equal(o.strict, false); await S.write('a.txt', o.goal.text); return S.done({ label: 'look' }); });
  await L.chain.page('rights', { chatId: 'c', text: 'one', seek: 'better' }); L.say('one'); let run = await L.go(); assert.deepEqual([run.state, run.why, L.looks], ['resting', '10 versions wait for your look', 10]); assert.equal(L.found().length, 10);
  await L.chain.page('look', { chatId: 'c' }); run = await L.go(); assert.deepEqual([run.why, L.looks], ['10 versions wait for your look', 20], 'a click is a person who is there');
  await L.chain.page('versions', { chatId: 'c', goal: 21 }); stop = true; run = await L.go(); assert.deepEqual([run.state, L.looks, run.seek], ['done', 21, null]);
});

test('the model is away between two looks: the bar says that it waits, Pause is there and the computer stays awake; when the model is back the looks go on', async t => {
  let why = null; const L = better(t, (S, o) => find(S, o), async (S, o) => { why = 'Waiting for the model'; await S.write('a.txt', o.goal.text); return S.done({ label: 'proved' }); }, { ready: () => why });
  L.say('continuous one'); for (let i = 0; L.run().state !== 'waiting'; i++) { assert.ok(i < 2000, L.run().state); void L.chain.tick(); await sleep(5); }
  const seen = v => [v.word, v.why, v.can.pause, v.phase, v.open]; assert.deepEqual(seen(L.chain.view('c')), ['waits', why, true, 'blocked', 0], 'not the goal that ended before');
  for (let i = 0; i < 120; i++) { L.clock += 60_000; await L.chain.tick(); assert.equal(L.chain.awake(), true, `after ${i} minutes`); } assert.equal(L.looks, 0);
  await L.chain.pause('c'); assert.deepEqual([L.run().state, L.chain.awake()], ['paused', false]); assert.equal(L.chain.view('c').can.seek, 'Keep improving'); await L.chain.page('look', { chatId: 'c' }); await L.close(); L.open(); L.chain.start(60_000); assert.deepEqual(seen(L.chain.view('c')).slice(0, 3), ['waits', 'Going on in 1 minute', true], 'after a restart'); await L.chain.pause('c'); assert.equal(L.say('resume'), 'Going on.'); await L.chain.tick(); assert.equal(L.run().state, 'waiting'); assert.match(L.say('stop'), /^Stopped/); assert.equal(L.run().state, 'paused'); await L.chain.page('look', { chatId: 'c' }); await L.chain.tick(); assert.equal(L.run().state, 'waiting');
  why = null; L.clock += 60_000; const run = await L.go(); assert.deepEqual([run.state, L.looks, L.chain.awake()], ['resting', 2, false]);
});

test('Ask first and Read only have no looks: refused with words; a run whose chat changes to it rests; a folder that cannot be saved rests too', async t => {
  const L = better(t, (S, o) => find(S, o)), say = (x, mode) => L.chain.command('c', x, { dir: L.dir, opts: { mode } }); assert.throws(() => say('continuous x', 'manual'), /only in Auto$/); say('one', 'bypass'); await L.go(); L.chain.mode('c', 'manual'); assert.equal(L.chain.view('c').can.seek, undefined);
  L.chain.mode('c', 'bypass'); say('continue', 'bypass'); L.chain.mode('c', 'manual'); let run = await L.go(); assert.deepEqual([run.state, run.why, L.looks], ['resting', 'The app looks for improvements only in Auto', 0]);
  const M = better(t, (S, o) => find(S, o), undefined, { saves: { maxFiles: 1 }, files: { 'a.txt': '1', 'b.txt': '1', 'c.txt': '1' } }); M.say('continuous one'); run = await M.go(); M.clock += 2 * HOUR; await M.chain.tick(); assert.deepEqual([M.run().state, M.run().why, M.looks], ['resting', 'Without saved versions the app looks for nothing', 0], M.logs.join());
});

test('Clear in the middle of a found goal takes back what the app began, and a goal typed at once starts behind that', async t => {
  let free = null; const L = better(t, (S, o) => find(S, o, 'Empty is 0'), async (S, o) => { await S.write('a.txt', o.goal.text); return o.goal.by === 'look' ? new Promise(r => { free = () => r({ end: 'stopped' }); }) : S.done(); }, { stopGoal: async () => { await sleep(50); free(); } });
  L.say('continuous one'); void L.go(); while (!free) await sleep(5); assert.equal(L.get('tests/2.test.mjs'), 'red'); assert.equal(L.say('clear'), 'Cleared. What the app had begun by itself goes back.'); L.say('next'); const run = await L.go(); assert.deepEqual([run.state, L.get('a.txt'), L.get('tests/2.test.mjs')], ['done', 'next', null]);
});

test('the person goes to another version while a found goal waits: the goal goes, the versions stay', async t => {
  let free = null; const L = better(t, (S, o, n) => find(S, o, n === 1 && 'Empty is 0'), async (S, o) => { await S.write('a.txt', o.goal.text); return o.goal.by === 'look' ? new Promise(r => { free = () => r({ end: 'stopped' }); }) : S.done(); }, { stopGoal: async () => free() });
  L.say('continuous one'); void L.go(); while (!free) await sleep(5); await L.chain.page('back', { chatId: 'c', n: 0 }); assert.equal(L.get('a.txt'), 'v0'); assert.equal((await L.list()).undo, true); L.chain.resume('c', opts); const run = await L.go(); assert.deepEqual([run.state, L.get('a.txt'), L.get('tests/2.test.mjs'), L.rows().map(r => r.gone)], ['resting', 'v0', null, [true]]); assert.equal((await L.list()).undo, false, 'what a look left is nothing to undo');
});

test('an earlier check that is red before a look is repaired first; the look that saw it counts nothing', async t => {
  let red = true; const order = [], L = better(t, async (S, o) => { order.push('look'); if (red) { assert.equal(o.onCall('outside', { check: 'node a', first: 'x' }), true); return S.fail('outside'); } return find(S, o); }, async (S, o) => { order.push(o.goal.by); if (o.goal.by === 'repair') red = false; await S.write('a.txt', o.goal.by); return S.done(); });
  L.say('one\ncheck: node a'); await L.go(); L.say('continue'); await L.go(); assert.deepEqual(order, ['person', 'look', 'repair', 'look', 'look']); assert.deepEqual(L.numbers(), [[1, 'reached', 1], [2, 'reached', 2]]);
});

test('a look that breaks goes on in its session; one that ends the app twice is an empty look, and nothing of it stays', async t => {
  let n = 0; const L = better(t, (S, o) => (++n === 1 ? { end: 'broken', by: 'engine', why: 'gone' } : find(S, o))); L.say('continuous one'); await L.go(); assert.deepEqual([L.run().state, n], ['resting', 3]);
  const M = better(t, async (S, o) => { await S.write('junk.txt', 'x'); M.wrote = M.looks; return new Promise(() => {}); }); M.say('continuous one'); const nth = async n => { for (let i = 0; !(M.wrote >= n); i++) { assert.ok(i < 6000, `look ${n}`); void M.chain.tick(); if (M.run().waitUntil > M.clock) M.clock = M.run().waitUntil; await sleep(5); } }; await nth(1);
  for (const more of [2, 3]) { M.chain.rows.close(); await M.close(); M.open(); M.chain.start(0); await nth(more); } assert.equal(M.run().looks, 1); assert.deepEqual(M.numbers(), [[1, 'reached', 1]]);
});

test('what the person saves while a command of a look runs goes back with the look, is named and can be brought back, also when the look found a goal', async t => {
  for (const goal of [null, 'Empty is 0']) {
    const L = better(t, async (S, o, n) => { if (n === 1) await S.sh(() => L.put('report.md', 'an hour of typing')); return find(S, o, n === 1 && goal); }); L.say('continuous one'); await L.go(); assert.equal(L.get('report.md'), null); assert.match(L.say('status'), /your text is still kept: .*report\.md/, String(goal));
    const { id } = (await L.list()).replaced.find(r => r.path === 'report.md' && r.maybe); await L.chain.page('bring', { chatId: 'c', text: id }); assert.equal(L.get('report.md'), 'an hour of typing');
  }
});

test('Stop and Pause while it rests: no change of the files wakes it any more, until the person lets it look again', async t => {
  for (const word of ['stop', 'pause']) {
    const L = better(t, (S, o) => find(S, o)), hour = async () => { L.clock += HOUR + 1; await L.chain.tick(); return L.go(); }; L.say('continuous one'); await L.go(); assert.match(L.say(word), /^(?:Stopped|Paused)\. Your files stay as they are\./); assert.equal(L.run().state, 'paused');
    L.put('mine.txt', 'typed'); await hour(); assert.equal(L.looks, 2); await L.close(); L.open(); L.chain.start(0); await hour(); assert.deepEqual([L.looks, L.run().state], [2, 'paused'], 'after a restart'); assert.equal(L.chain.view('c').can.seek, 'Keep improving'); await L.chain.page('look', { chatId: 'c' }); await L.go(); assert.ok(L.looks > 2);
  }
});

test('while a goal of the old kind has the bar the run behind it does not look; afterwards it does', async t => {
  const L = better(t, (S, o) => find(S, o)), hour = async () => { L.clock += HOUR + 1; for (let i = 0; i < 20; i++) { await L.chain.tick(); await sleep(5); } }; L.say('continuous one'); await L.go(); L.chain.giveWay('c'); assert.equal(L.chain.view('c'), null); L.put('plan.txt', 'written by the plan'); await hour(); assert.deepEqual([L.looks, L.chain.get('c'), L.chain.awake()], [2, null, false]); L.chain.giveWay('c', true); assert.equal(L.run().state, 'resting'); await hour(); await L.go(); assert.equal(L.looks, 3);
  let why = null; const M = better(t, (S, o) => find(S, o), async (S, o) => { why = 'Waiting for the model'; await S.write('a.txt', o.goal.text); return S.done(); }, { ready: () => why }); M.say('continuous one'); for (let i = 0; M.run().state !== 'waiting'; i++) { assert.ok(i < 2000); await M.chain.tick(); await sleep(5); }
  M.chain.giveWay('c'); why = null; for (let i = 0; i < 20; i++) { M.clock += 60_000; await M.chain.tick(); await sleep(5); } assert.equal(M.looks, 0, 'also when it waited for the model'); M.chain.giveWay('c', true); M.clock += 60_000; await M.go(); assert.equal(M.looks, 2);
});

test('Stop in the middle of a look: what it tried out does not stay in the files, and Resume looks anew', async t => {
  let free = null; const L = better(t, async (S, o, n) => { if (n > 1) return find(S, o); await S.write('a.txt', 'broken on trial'); await S.write('junk.txt', 'x'); return new Promise(r => { free = () => r({ end: 'stopped' }); }); }, undefined, { stopGoal: async () => free?.() });
  L.say('continuous one'); void L.go(); while (!free) await sleep(5); assert.match(L.say('stop'), /^Stopped\. Your files still go back to their saved version/); for (let i = 0; L.get('junk.txt') !== null || L.chain.working(); i++) { assert.ok(i < 400); await sleep(10); }
  assert.deepEqual([L.run().state, L.run().why, L.get('a.txt'), L.numbers()], ['paused', 'You stopped it', 'one', [[1, 'reached', 1]]]); assert.equal(L.say('resume'), 'Going on.'); assert.deepEqual([(await L.go()).state, L.looks], ['resting', 3]);
});
