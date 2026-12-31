// What the loop does with the saved versions: numbers, going back, second try, repairs, held files, a full disk, a folder that cannot be saved, clicks of the person.
import test from 'node:test';
import assert from 'node:assert/strict';
import { existsSync, mkdirSync, mkdtempSync, readFileSync, readdirSync, realpathSync, rmSync, utimesSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { dirname, join, relative, sep } from 'node:path';
import { createPoints } from '../server/agent/goal-points.mjs';
import { hold, opts, sleep, world } from './helpers/goal-versions-rig.mjs';
const windows = process.platform === 'win32', THREE = '1. one\n   check: node a\n2. two\n   check: node b\n3. three\n   check: node c', name = o => o.goal.text.split(' ')[0];
/** The program that holds a file ends in every case, also when a test fails before. */
const held = async (t, file) => { const end = await hold(file); let p = null; const free = () => (p ??= end()); t.after(free); return free; };

test('a list: reached goals are versions 1 and 2, a goal that fails twice leaves nothing but the words of the person, the list goes on', async t => {
  const L = world(t, async (S, o) => { await S.write('a.txt', `${name(o)} ${o.goal.tries.length}`); if (name(o) !== 'two') return S.done(); await S.sh(() => L.put('junk.txt', 'x')); L.put('mine.txt', 'typed'); return S.fail('same-failure'); }, { files: { 'a.txt': 'v0' } });
  L.say(THREE); const run = await L.go(); assert.equal(run.state, 'done', run.why); assert.deepEqual(L.numbers(), [[1, 'reached', 1], [2, 'parked', null], [3, 'reached', 2]]); assert.deepEqual(L.sessions, [[1, 1, 1], [2, 1, 1], [2, 2, 1], [3, 1, 1]]);
  assert.deepEqual([L.get('a.txt'), L.get('junk.txt'), L.get('mine.txt'), run.at], ['three 1', null, 'typed', 2]); assert.deepEqual(L.chain.rows.goals(run.id).map(g => [g.from, g.tries.map(t => t.aside ?? null)]), [[0, [null]], [1, [-1001, null]], [-1003, [null]]], 'what the person typed belongs to the start of goal 3');
  assert.equal(L.ends.length, 3); assert.match(L.say('status'), /Goal 2 not reached: two \(The same failure three times: x is 1\)/); assert.deepEqual((await L.list()).goals.map(g => [g.n, g.back, g.retry, g.gone]), [[1, true, false, false], [null, false, true, false], [2, true, false, false]]); await L.chain.page('back', { chatId: 'c', n: 1 }); assert.deepEqual((await L.list()).goals.map(g => g.gone), [false, false, true]);
});

test('the change of an old goal whose text went for newer ones says so, and not that there was none', async t => {
  const L = world(t, async (S, o) => { if (name(o) !== 'two') await S.write('a.txt', name(o)); return S.done(); }, { files: { 'a.txt': 'v0' } }); L.say(THREE); await L.go(); const run = L.run(), show = goal => L.chain.page('versions', { chatId: 'c', goal }); assert.match((await show(1)).text, /one/); assert.equal((await show(2)).text, '', 'it changed nothing');
  L.chain.rows.commit(run, null, { goal: L.chain.rows.goals(run.id)[2].id, try: 1, n: 3, text: 'x'.repeat(21_000_000) }); await assert.rejects(show(1), /This text is not kept any more/);
});

test('a part is saved; a later part that brings nothing goes back to it, and the goal is kept so far', async t => {
  const L = world(t, async (S, o) => { await S.write('a.txt', `part ${o.goal.part}, try ${o.goal.tries.length}`); return S.fail('steps-used', { progress: o.goal.part === 1 }); }, { files: { 'a.txt': 'v0' } });
  L.say('big'); const run = await L.go(); assert.deepEqual(L.sessions, [[1, 1, 1], [1, 1, 2], [1, 2, 2]]); assert.deepEqual([L.numbers(), L.get('a.txt'), run.state], [[[1, 'kept', 1]], 'part 1, try 1', 'done']); assert.match(L.say('status'), /not reached, kept so far/);
});

test('a check that broke from outside is repaired first, then the goal goes on with its try unused; what cannot be repaired is put aside until it is green again', async t => {
  for (const heals of [true, false]) {
    const order = [], red = new Set(); const L = world(t, async (S, o) => {
      const bad = o.old.find(c => red.has(c)); if (bad && !o.goal.start && await o.onCall('outside', { check: bad, first: 'x' })) return S.fail('outside');
      if (!o.goal.start) o.onCall('start', { before: null, old: o.old.filter(c => !red.has(c)), green: (o.aside ?? []).filter(c => !red.has(c)) }); order.push(name(o)); const me = name(o);
      if (o.goal.by === 'repair') { assert.equal(o.goal.byModel, false); if (!heals) { await S.write('a.txt', 'worse'); return S.fail('same-failure'); } red.clear(); }
      if (me === 'three' && !heals) red.clear(); await S.write(me + '.txt', me); if (me === 'two') red.add('node a'); return S.done();
    }); L.say(THREE + '\n4. four'); const run = await L.go(), g = L.chain.rows.goals(run.id); assert.equal(run.state, 'done', run.why);
    assert.deepEqual(order, heals ? ['one', 'two', 'Make', 'three', 'four'] : ['one', 'two', 'Make', 'Make', 'three', 'four']); assert.deepEqual(g.map(x => [x.seq, x.state, x.tries.length]), [[1, 'reached', 1], [2, 'reached', 1], [3, 'reached', 1], [4, heals ? 'reached' : 'parked', heals ? 1 : 2], [5, 'reached', 1]]);
    assert.equal(L.run().checks.find(c => c.command === 'node a').aside, false, 'green again when the last goal began'); assert.equal(L.run().checks.length, 3); assert.equal(L.chain.view('c').run.rows.length, 5);
  }
});

test('the check of the whole list is still red at the end: one more goal, not two', async t => {
  const L = world(t, async (S, o) => { await S.write('a.txt', o.goal.text); return o.goal.by === 'check' ? S.fail('same-failure') : S.done({ level: { state: 'failed' } }); }); L.say('check: npm test\n1. one\n2. two'); const run = await L.go();
  assert.deepEqual(L.chain.rows.goals(run.id).map(g => [g.by, g.all, g.state]), [['person', false, 'reached'], ['person', false, 'reached'], ['check', true, 'parked']]); assert.deepEqual([run.state, L.run().red, L.run().checks], ['done', 'npm test', []]);
});

test('the person goes to a version while a goal works: the goal begins anew there, and undo gives it back as it was', async t => {
  let free = null; const L = world(t, async (S, o) => { if (!o.goal.start) o.onCall('start', { before: { state: 'failed', first: L.get('a.txt') }, old: [] }); await S.write('a.txt', name(o)); if (name(o) !== 'three' || free === 'go') return S.done(); return new Promise(r => { free = () => r({ end: 'stopped' }); }); }, { files: { 'a.txt': 'v0' }, stopGoal: async () => free() });
  L.say(THREE); void L.go(); while (typeof free !== 'function') await sleep(5); const { from, start } = L.chain.goalOf('c'), page = (what, x) => L.chain.page(what, { chatId: 'c', ...x });
  assert.equal((await page('back', { n: 1, click: 'k' })).ok, true); assert.deepEqual([L.get('a.txt'), L.run().state, L.run().why, L.rows().map(r => r.gone)], ['one', 'paused', 'You went to another version', [false, true, false]]); assert.equal((await page('back', { n: 1, click: 'k' })).again, true);
  assert.equal((await page('back', { n: -1 })).ok, true); assert.deepEqual([L.get('a.txt'), L.rows().map(r => r.gone)], ['three', [false, false, false]]); await page('back', { n: 1 }); await assert.rejects(page('back', { n: 7 }), /not kept any more/); for (const n of ['x', null, undefined, '', []]) await assert.rejects(page('back', { n }), /Which version/, 'null is what the list has for a goal that was not reached');
  free = 'go'; L.chain.resume('c'); await L.go(); const g = L.chain.goalOf('c') ?? L.chain.rows.goals(L.run().id)[2]; assert.deepEqual([g.from, g.start.before.first, g.state, L.get('a.txt'), from], [1, 'one', 'reached', 'three', 2]); assert.equal(start.before.first, 'two'); assert.ok(g.n > 2, 'no number is used twice');
});

test('checks that were green a moment ago on the same files are not asked again; after a change, or a minute later, they are', async t => {
  const known = [], L = world(t, async (S, o) => { known.push(o.known); if (!o.goal.start) o.onCall('start', { before: null, old: o.old }); await S.write('a.txt', name(o)); return S.done({ label: name(o) === 'four' ? 'look' : 'proved' }); });
  L.say('1. one\n   check: node a\n2. two\n   check: node b\n3. four\n4. five'); await L.go(); assert.deepEqual(known, [[], ['node a'], ['node a', 'node b'], []]); L.say('six'); L.put('b.txt', 'typed'); await L.go(); assert.deepEqual(known[4], []); L.clock += 61_000; L.say('seven'); await L.go(); assert.deepEqual(known[5], []);
});

test('a check above the list that is still red behind a goal is not taken for green by the next one, also when it was green before', async t => {
  const known = [], L = world(t, async (S, o) => { known.push(o.known); if (!o.goal.start) o.onCall('start', { before: null, old: ['node a', 'npm test'] }); await S.write('a.txt', name(o)); return S.done({ level: { state: name(o) === 'one' ? 'failed' : 'passed' } }); });
  L.say('check: npm test\n1. one\n2. two\n3. three'); await L.go(); assert.deepEqual(known, [[], ['node a'], ['node a', 'npm test']]);
});

test('versions whose chats were deleted go after a month, not before; those of a list that is over stay for ever', async t => {
  const L = world(t, async S => { await S.write('a.txt', '1'); return S.done(); }), at = join(L.root, 'saves'), files = () => readdirSync(at).filter(f => f.endsWith('.db')), old = f => utimesSync(join(at, f), 1, 1), again = async () => { await L.close(); L.clock = Date.now(); L.open(); await sleep(50); };
  L.say('one'); await L.go(); const [mine] = files(), other = 'f'.repeat(16) + '.db', young = 'e'.repeat(16) + '.db'; await L.close(); for (const f of [other, young]) writeFileSync(join(at, f), 'x'); old(mine); old(other); L.open(); L.clock = Date.now(); await again();
  assert.deepEqual(files().sort(), [mine, young].sort()); assert.equal((await L.list()).goals[0].back, true); L.chain.drop('c'); await L.close(); old(mine); L.open(); await again(); assert.deepEqual(files(), [young]);
});
test('a goal that was taken back guards nothing; after the undo its check guards again', async t => {
  const old = {}; const L = world(t, async (S, o) => { old[name(o)] = o.old; await S.write('a.txt', name(o)); return S.done(); }); L.say(THREE); await L.go();
  await L.chain.page('back', { chatId: 'c', n: 1 }); assert.doesNotMatch(L.say('status'), /install them again/); L.say('four'); await L.go(); assert.deepEqual(old.four, ['node a']); await L.chain.page('back', { chatId: 'c', n: 1 }); await L.chain.page('back', { chatId: 'c', n: -1 }); L.say('five'); await L.go(); assert.deepEqual(old.five, ['node a']);
  const M = world(t, async (S, o) => { old[name(o)] = o.old; await S.write('a.txt', name(o)); return S.done(); }); M.say(THREE); await M.go(); await M.chain.page('back', { chatId: 'c', n: 1 }); await M.chain.page('back', { chatId: 'c', n: -1 }); M.say('six'); await M.go(); assert.deepEqual(old.six.sort(), ['node a', 'node b', 'node c']);
});

test('one text of the person that went back with a failed goal comes back with a click, also after the next list', async t => {
  const L = world(t, async (S, o) => { if (name(o) === 'good') { await S.write('b.txt', 'b'); return S.done(); } await S.sh(() => { L.put('a.txt', 'goal'); L.put('mine.txt', 'typed while the command ran'); }); return S.fail('idle'); }, { files: { 'a.txt': 'v0' } });
  L.say('bad'); await L.go(); assert.deepEqual([L.get('a.txt'), L.get('mine.txt')], ['v0', null]); L.say('good'); await L.go(); const { replaced } = await L.list(), x = replaced.find(r => r.path === 'mine.txt'); assert.equal(x.maybe, true);
  assert.equal((await L.chain.page('versions', { chatId: 'c', text: x.id })).text, 'typed while the command ran'); await L.chain.page('bring', { chatId: 'c', text: x.id }); assert.equal(L.get('mine.txt'), 'typed while the command ran'); await L.chain.page('bring', { chatId: 'c', n: 0, path: 'a.txt' }); assert.equal(L.get('a.txt'), 'v0');
});

test('while something else works in the folder, neither a version nor one file or text of it comes back', async t => {
  let no = null; const L = world(t, async S => { await S.write('a.txt', 'goal'); return S.done(); }, { files: { 'a.txt': 'v0' }, busy: () => no }); L.say('good'); await L.go(); no = 'A goal of the old kind is still open'; const file = () => L.chain.page('bring', { chatId: 'c', n: 0, path: 'a.txt' });
  await assert.rejects(L.chain.page('back', { chatId: 'c', n: 0 }), /old kind/); await assert.rejects(file(), /old kind/); assert.equal(L.get('a.txt'), 'goal'); no = null; await file(); assert.equal(L.get('a.txt'), 'v0');
  L.put('a.txt', 'typed'); L.chain.command('d', 'next', { dir: L.dir, opts }); await assert.rejects(file(), /Another chat works in this folder, or has worked in it since/); assert.notEqual(L.get('a.txt'), 'v0');
  const d = () => L.chain.get('d'); while (d().state !== 'done') { await L.chain.tick(); await sleep(1); } await assert.rejects(L.chain.page('back', { chatId: 'c', n: 0 }), /Another chat/, 'the later list stands on its own versions'); await file(); assert.equal(L.get('a.txt'), 'v0', 'nothing works there any more');
  L.chain.command('d', 'once more', { dir: L.dir, opts }); await L.chain.pause('d'); await assert.rejects(file(), /Another chat works/, 'paused is not over'); await L.chain.clear('d'); await file();
});

test('a text of the person comes back also when another chat has had a goal in the folder since, over or removed', async t => {
  for (const removed of [false, true]) {
    const L = world(t, async (S, o) => { if (name(o) === 'good') { await S.write('b.txt', 'b'); return S.done(); } await S.sh(() => { L.put('a.txt', 'goal'); L.put('mine.txt', 'typed while the command ran'); }); return S.fail('idle'); }, { files: { 'a.txt': 'v0' } }); L.say('bad'); await L.go(); const { id } = (await L.list()).replaced.find(r => r.path === 'mine.txt');
    L.chain.command('d', 'good', { dir: L.dir, opts }); while (L.chain.get('d').state !== 'done') { await L.chain.tick(); await sleep(1); } if (removed) await L.chain.clear('d'); assert.match(L.say('status'), /your text is still kept/); await L.chain.page('bring', { chatId: 'c', text: id }); assert.equal(L.get('mine.txt'), 'typed while the command ran');
  }
});

test('a file that the person may have saved during a command went back: /goal names it until he brings it back; the going back of the app itself has no Undo', async t => {
  const L = world(t, async (S, o) => { await S.sh(() => { L.put('a.txt', 'goal'); L.put('letter.txt', 'typed while the command ran'); }); return S.fail('idle'); }, { files: { 'a.txt': 'v0' } }), page = (what, x) => L.chain.page(what, { chatId: 'c', ...x });
  L.say('one'); await L.go(); assert.equal(L.get('letter.txt'), null); assert.match(L.say('status'), /If you saved one of them while a goal worked, your text is still kept: .*letter\.txt/); assert.deepEqual(L.chain.view('c').run.maybe.toSorted(), ['a.txt', 'letter.txt']);
  await page('bring', { text: (await L.list()).replaced.find(r => r.path === 'letter.txt').id }); assert.equal(L.get('letter.txt'), 'typed while the command ran'); assert.match(L.say('status'), /still kept: a\.txt$/m); await assert.rejects(page('back', { n: -1 }), /nothing to undo/); assert.equal(L.get('a.txt'), 'v0'); await page('bring', { text: (await L.list()).replaced.find(r => r.path === 'a.txt').id }); assert.equal(L.get('a.txt'), 'goal'); assert.doesNotMatch(L.say('status'), /still kept/);
});

test('a command made 45 files while the person saved one: /goal says how many names it does not show, the page can ask for all, and none is missing', async t => {
  const L = world(t, async S => { await S.sh(() => { L.put('zletter.txt', 'typed'); for (let i = 0; i < 45; i++) L.put(`out${i}.txt`, 'goal ' + i); }); return S.fail('idle'); }, { files: { 'a.txt': 'v0' } }); L.say('one'); await L.go(); assert.match(L.say('status'), /still kept: .* … \(\+41\)$/m); assert.ok(L.run().maybe.includes('zletter.txt'));
  const { replaced, more } = await L.list(), all = await L.chain.page('versions', { chatId: 'c', whole: '1' }); assert.deepEqual([replaced.length, more, all.replaced.length, all.more], [40, 6, 46, 0]); assert.ok(all.replaced.some(r => r.path === 'zletter.txt'));
});

test('an undo that does not bring a text back leaves its name in /goal', async t => {
  const L = world(t, async (S, o) => { if (name(o) === 'one') { await S.write('a.txt', 'one'); return S.done(); } await S.sh(() => L.put('letter.txt', 'typed while the command ran')); return S.fail('idle'); }, { files: { 'a.txt': 'v0' } }); L.say('1. one\n2. two'); await L.go(); for (const n of [0, -1]) { await L.chain.page('back', { chatId: 'c', n }); assert.equal(L.get('letter.txt'), null); assert.match(L.say('status'), /still kept: letter\.txt/); }
});

test('the act is done and a small write behind it fails: the goal has ended once', async t => {
  let writes = 0; const L = world(t, async (S, o) => { await S.sh(() => L.put('junk.txt', name(o))); if (name(o) === 'two') return S.done(); writes = 1; return S.fail('idle'); }, { files: { 'a.txt': 'v0' }, point: what => { const run = writes && what === 'before commit' && L.run(); if (run && !run.goal && !run.op && writes < 4) { writes++; throw Object.assign(new Error('database is locked'), { errcode: 5 }); } } });
  L.say('1. one\n2. two'); await L.go(); assert.equal(writes, 4, 'the names and the write behind them have failed'); assert.deepEqual([L.sessions, L.numbers(), L.ends.length], [[[1, 1, 1], [2, 1, 1]], [[1, 'parked', null], [2, 'reached', 1]], 2]); assert.deepEqual(L.run().maybe, ['junk.txt']);
});

test('a click on the version on which the folder stands does not stop the list', async t => {
  let free = null, n = 0; const L = world(t, async (S, o) => { if (name(o) === 'one' || n++) { await S.write('a.txt', name(o)); return S.done(); } return new Promise(r => { free = () => r({ end: 'stopped' }); }); }, { files: { 'a.txt': 'v0' }, stopGoal: async () => free() }); L.say('1. one\n2. two'); const end = L.go(); while (!free) await sleep(5);
  assert.equal((await L.chain.page('back', { chatId: 'c', n: 1 })).again, true); await end; await L.go(); assert.deepEqual([L.run().state, L.get('a.txt'), L.numbers()], ['done', 'two', [[1, 'reached', 1], [2, 'reached', 2]]]);
});

test('the goals are cleared while a click waits for the end of their session: the click changes nothing', async t => {
  let free = null; const L = world(t, async (S, o) => { await S.write('a.txt', name(o)); return name(o) === 'one' ? S.done() : new Promise(r => { free = () => r({ end: 'stopped' }); }); }, { files: { 'a.txt': 'v0' }, stopGoal: async () => {} }); L.say('1. one\n2. two'); void L.go(); while (!free) await sleep(5);
  const click = assert.rejects(L.chain.page('back', { chatId: 'c', n: 0 }), /These goals were cleared/); await sleep(20); const gone = L.chain.clear('c'); free(); await gone; await click; assert.equal(L.get('a.txt'), 'two');
});

test('the app dies in the middle of a click on a version of cleared goals: the next start ends it before a new goal begins', async t => {
  let die = false; const L = world(t, async (S, o) => { if (name(o) === 'three') L.found = L.get('a.txt'); await S.write('a.txt', name(o)); return S.done(); }, { files: { 'a.txt': 'v0' }, point: what => { if (die && what === 'after commit') { die = false; throw new Error('killed'); } } }), page = (what, x) => L.chain.page(what, { chatId: 'c', dir: L.dir, ...x });
  L.say('1. one\n2. two'); await L.go(); await L.chain.clear('c'); die = true; await assert.rejects(page('back', { n: 0 }), /killed/); assert.equal(L.get('a.txt'), 'two'); await L.close(); L.open(); for (let i = 0; i < 200 && L.get('a.txt') !== 'v0'; i++) await sleep(10); assert.equal(L.get('a.txt'), 'v0', 'nobody clicked'); await sleep(50);
  const v = await page('versions'); assert.deepEqual([v.at, v.undo, v.goals.map(g => g.gone)], [0, true, [true, true]]); await page('back', { n: -1 }); die = true; await assert.rejects(page('back', { n: 1 }), /killed/); await L.close(); L.open(); L.say('three'); await L.go(); assert.equal(L.found, 'one');
});

test('after /goal clear its versions can still be reached, also after a new start of the app, until somebody works in the folder again', async t => {
  const L = world(t, async (S, o) => { await S.write('a.txt', name(o)); return S.done(); }, { files: { 'a.txt': 'v0' } }), page = (what, x) => L.chain.page(what, { chatId: 'c', dir: L.dir, ...x }); L.say('1. one\n2. two\n\nNever touch b.txt'); await L.go(); L.say('clear'); assert.equal(L.chain.view('c'), null);
  assert.deepEqual((await page('versions')).goals.map(g => [g.n, g.back]), [[1, true], [2, true]]); assert.equal((await page('back', { n: 0 })).ok, true); assert.equal(L.get('a.txt'), 'v0'); await L.close(); L.open(); assert.equal(L.chain.view('c'), null); assert.equal(L.chain.news('c'), null); assert.equal((await page('back', { n: -1 })).ok, true); assert.equal(L.get('a.txt'), 'two');
  L.chain.command('d', 'three', { dir: L.dir, opts }); await assert.rejects(page('back', { n: 0 }), /Another chat works in this folder, or has worked in it since/); while (L.chain.get('d').state !== 'done') { await L.chain.tick(); await sleep(1); } await L.chain.clear('d'); assert.deepEqual((await page('versions')).goals.map(g => g.text), ['three'], 'now the folder has the versions of the other chat');
  L.say('four'); await L.go(); assert.deepEqual((await L.list()).goals.map(g => g.text), ['four']); L.chain.command('d', 'five', { dir: L.dir, opts }); await assert.rejects(page('back', { n: 0 }), /Another chat works in this folder, or has worked in it since/, 'its own run is over, not cleared'); assert.equal(L.get('a.txt'), 'four');
});

test('a click on a version waits until the session has ended: what it writes last does not stay', async t => {
  let free = null; const L = world(t, async (S, o) => { await S.write('a.txt', name(o)); if (name(o) === 'one') return S.done(); await new Promise(r => { free = r; }); await sleep(250); await S.write('a.txt', 'late'); return { end: 'stopped' }; }, { files: { 'a.txt': 'v0' }, stopGoal: async () => free() });
  L.say('1. one\n2. two'); void L.go(); while (!free) await sleep(5); await L.chain.page('back', { chatId: 'c', n: 1 }); assert.equal(L.get('a.txt'), 'one'); assert.equal(L.chain.working(), null);
});

test('a goal that ended the app twice is parked, and its work goes back', async t => {
  const L = world(t, async S => { await S.write('a.txt', 'half'); return { end: 'broken', by: 'process', reached: true, why: 'The agent process stopped.' }; }, { files: { 'a.txt': 'v0' } }); L.say('one'); await L.go(); assert.deepEqual([L.numbers(), L.rows()[0].end, L.get('a.txt'), L.sessions.length], [[[1, 'parked', null]], 'crash', 'v0', 2]);
});

test('a folder is closed a while after the last work in it, not while a goal works', async t => {
  let during = null; const L = world(t, async S => { L.clock += 1000; await sleep(120); during = L.chain.wire('talk', L.dir); await S.write('a.txt', 'x'); return S.done(); }, { idle: 30 }); L.say('one'); await L.go(); assert.ok(during, 'open while it works'); assert.ok(L.chain.wire('talk', L.dir)); L.clock += 1000; for (let i = 0; i < 100 && L.chain.wire('talk', L.dir); i++) await sleep(30); assert.equal(L.chain.wire('talk', L.dir), null);
  assert.equal((await L.list()).goals.length, 1, 'opened again when somebody asks');
});

test('/goal clear while a held file is waited for: the going back is ended when the file is free', { skip: windows ? false : 'only Windows holds files' }, async t => {
  let free = null; const L = world(t, async S => { await S.write('a.txt', 'bad'); await S.write('r.txt', 'bad'); free = await hold(join(L.dir, 'r.txt')); return S.fail('idle'); }, { files: { 'a.txt': 'v0', 'r.txt': 'v0' } }); L.say('one'); while (!L.run().held) await L.chain.tick(); assert.equal(L.get('a.txt'), 'bad'); await free();
  await L.chain.clear('c'); assert.deepEqual([L.get('a.txt'), L.get('r.txt'), L.chain.get('c')], ['v0', 'v0', null]);
});

test('/goal edit while the app repairs an earlier check is for the goal of the person, not for the repair, also when it comes in the moment before', async t => {
  for (const early of [false, true]) {
    let free = null; const red = new Set(), asked = [], words = 'edit two better\ncheck: node c', L = world(t, async (S, o) => {
      const bad = o.old.find(c => red.has(c)); if (bad && !o.goal.start && await o.onCall('outside', { check: bad, first: 'x' })) { if (early) L.say(words); return S.fail('outside'); } if (!o.goal.start) o.onCall('start', { before: null, old: o.old });
      asked.push([o.goal.text, o.goal.check]); if (o.goal.by === 'repair') { await new Promise(r => { free = r; }); red.clear(); } await S.write('x.txt', o.goal.text); return S.done(); });
    L.say('one\ncheck: node a'); await L.go(); red.add('node a'); L.clock += 61_000; L.say('1. two\n   check: node b\n2. last'); const end = L.go(); while (!free) await sleep(5);
    assert.equal(L.chain.view('c').can.edit, false, 'the pencil would show the words of the app'); if (!early) assert.equal(L.say(words), 'Changed.'); free(); await end; assert.equal(L.run().state, 'done', L.run().why);
    assert.deepEqual(asked, [['one', 'node a'], ['Make this check pass again: node a', 'node a'], ['two better', 'node c'], ['last', null]]); assert.deepEqual(L.rows().map(r => [r.seq, r.text, r.state]).sort((a, b) => a[0] - b[0]), [[1, 'one', 'reached'], [2, 'two better', 'reached'], [3, 'Make this check pass again: node a', 'reached'], [4, 'last', 'reached']]);
  }
});

test('a folder that is too big or no project:the plain gate, one try, nothing goes back, and the row says why', async t => {
  const L = world(t, async (S, o) => { assert.equal(o.versions, null); L.put('a.txt', 'half'); return name(o) === 'one' ? S.done({ label: 'look' }) : S.fail('same-failure'); }, { files: Object.fromEntries(Array.from({ length: 9 }, (_, i) => [`f${i}.txt`, 'x'])), saves: { maxFiles: 5 } });
  L.say('1. one\n2. two'); const run = await L.go(); assert.deepEqual([run.state, run.at, run.unsaved.code, L.get('a.txt'), L.sessions.length], ['paused', null, 'TOO_MANY', 'half', 2]); assert.match(L.say('status'), /Goal 1, please look: one .* No version of it is saved: This folder has more than 5 files/); assert.match(run.why, /still in your files/); await assert.rejects(L.chain.page('back', { chatId: 'c', n: 0 }), /more than 5 files/); const v = await L.chain.page('versions', { chatId: 'c' }); assert.deepEqual([v.goals.map(g => g.word), v.take, v.undo, v.start, v.closed], [['please look', 'not reached'], null, false, null, null], 'the page shows the goals all the same');
});

test('three ways move the folder and nothing else: to the work of a goal that was not reached leads no click, Undo turns round the last click only, and each click says where it saw the folder', async t => {
  const L = world(t, async (S, o) => { await S.write(name(o) + '.txt', name(o)); return ['one', 'four'].includes(name(o)) ? S.fail('idle') : S.done(); }), page = (what, x) => L.chain.page(what, { chatId: 'c', ...x }), row = async seq => (await L.list()).goals.find(g => g.seq === seq);
  L.say(THREE); await L.go(); assert.deepEqual([(await row(1)).retry, (await L.list()).undo], [true, false]); const { aside } = L.chain.rows.goals(L.run().id)[0]; assert.ok(aside < -1000); await page('back', { n: (await L.list()).start }); assert.equal((await L.list()).undo, true); await assert.rejects(page('back', { n: aside }), /not kept/); assert.deepEqual([L.get('one.txt'), L.get('two.txt')], [null, null]);
  await page('back', { n: -1 }); assert.deepEqual([L.get('two.txt'), L.get('three.txt'), (await L.list()).undo], ['two', 'three', false]); await assert.rejects(page('back', { n: -1 }), /nothing to undo/); for (const at of [999, undefined, 1]) await assert.rejects(page('back', { n: 1, at }), /changed in the meantime/); assert.equal((await page('back', { n: 1, at: 2 })).ok, true); await assert.rejects(page('back', { n: 2 }), /not kept/, 'what was taken back comes again with Undo only'); L.say('four'); await L.go(); assert.deepEqual([L.get('four.txt'), L.run().at, L.run().chosen], [null, 1, [1]]); assert.equal((await L.list()).undo, false, 'the app itself went back after the click'); await assert.rejects(page('back', { n: -1 }), /nothing to undo/); assert.equal((await row(4)).retry, true);
});

test('a question answered behind later goals: Take it back takes this goal and no other, also when the person typed a file before it, and then the next one can go', async t => {
  for (const typed of [true, false]) {
    let first = true; const L = world(t, async (S, o) => { await S.write(name(o) + '.txt', '1'); if (name(o) !== 'one' || !first) return S.done(); first = false; return S.fail('question', { note: 'Which colour?' }); }), page = (what, x) => L.chain.page(what, { chatId: 'c', ...x }), here = () => ['one', 'two', 'three'].filter(f => L.get(f + '.txt') !== null).join(), rows = async () => (await L.list()).goals.map(g => [g.seq, g.word, g.n]);
    L.say('1. one\n2. two\n3. three'); await L.go(); if (typed) L.put('mine.txt', 'typed'); await page('answer', { id: L.chain.view('c').run.asks[0].id, yes: true, text: 'blue' }); await L.go(); const { take, at } = await L.list(); assert.deepEqual([at, take], [3, { n: 3, to: 2 }]);
    await page('back', { n: take.to, at }); assert.deepEqual([here(), await rows(), L.get('mine.txt')], ['two,three', [[1, 'taken back', 3], [2, 'reached', 1], [3, 'reached', 2]], typed ? 'typed' : null]); assert.deepEqual((await L.list()).take, { n: 2, to: 1 });
  }
});

test('Take it back goes back one goal with each click; when the version before is not kept there is no such button', async t => {
  const L = world(t, async (S, o) => { await S.write(name(o) + '.txt', '1'); return S.done(); }), here = () => [1, 2, 3, 4, 5, 6].filter(n => L.get(`g${n}.txt`)).length; L.say([1, 2, 3, 4, 5, 6].map(n => `${n}. g${n}`).join('\n')); await L.go(); const seen = [];
  for (let v = await L.list(); v.take; v = await L.list()) { seen.push([v.take.n, v.take.to]); await L.chain.page('back', { chatId: 'c', n: v.take.to, at: v.at }); assert.equal(here(), v.take.to); } assert.deepEqual(seen, [[6, 5], [5, 4]], 'never 4 to 1 with one click'); const v = await L.list(); assert.deepEqual([v.at, v.start, v.goals.filter(g => g.back && !g.gone).map(g => g.n)], [4, 0, [1, 4]], 'the ways that say where they lead stay');
});

test('a list without end: the page gets the newest 200 goals, those that need the person or have a version, and the number of the others; asked for all it gets all', async t => {
  const L = world(t, async (S, o) => { await S.write('a.txt', name(o)); return name(o) === 'one' ? S.fail('question', { note: 'Which?' }) : S.done(); }); L.say('1. one\n2. two'); await L.go(); const { rows } = L.chain, g = rows.goals(L.run().id)[1]; rows.tx(() => { for (let i = 3; i <= 300; i++) rows.putGoal({ ...g, id: 'x' + i, seq: i, n: i }); });
  const v = await L.list(); assert.deepEqual([v.goals.length, v.older, v.goals[0].word, v.goals[1].back, v.goals.slice(1, 3).map(g => g.seq), v.goals.at(-1).seq], [202, 98, 'needs you', true, [2, 101], 300]);
  const all = await L.chain.page('versions', { chatId: 'c', whole: '1' }); assert.deepEqual([all.goals.length, all.older], [300, 0]);
});

test('after Clear: a going back that a held file refused is over, no other click does it later', { skip: windows ? false : 'only Windows holds files' }, async t => {
  const L = world(t, async (S, o) => { await S.write(name(o) + '.txt', '1'); return S.done(); }), page = (what, x) => L.chain.page(what, { chatId: 'c', dir: L.dir, ...x }); let free = null; t.after(() => free?.()); L.say('1. one\n2. two'); await L.go(); L.say('clear'); free = await hold(join(L.dir, 'two.txt'));
  await assert.rejects(page('back', { n: 1, at: 2 }), /Another program holds two\.txt/); await free(); free = null; L.del('one.txt'); await page('bring', { n: 1, path: 'one.txt' }); const v = await page('versions'); assert.deepEqual([L.get('one.txt'), L.get('two.txt'), v.at, v.goals.map(g => g.gone)], ['1', '1', 2, [false, false]]);
});

test('the start card waits two seconds at most for the count of a big folder', { timeout: 20_000 }, async t => {
  const base = mkdtempSync(join(tmpdir(), 'fit-')), P = createPoints({ root: join(base, 'data/goals'), rows: { runs: () => [] }, options: { home: join(base, 'home') } }), dir = join(base, 'p'); mkdirSync(dir); t.after(async () => { await P.of(dir).close().catch(() => {}); P.close(); rmSync(base, { recursive: true, force: true, maxRetries: 20, retryDelay: 100 }); });
  await P.of(dir).ready; P.of(dir).fit = () => new Promise(() => {}); const at = Date.now(); assert.equal(await P.fit(dir), undefined); assert.ok(Date.now() - at < 10_000);
});

test('one number says where the folder stands: a new goal behind an older version does not bring the ones between them again, and the way down from it leaves them out', async t => {
  const L = world(t, async (S, o) => { await S.write(name(o) + '.txt', '1'); return S.done(); }), page = (what, x) => L.chain.page(what, { chatId: 'c', ...x }), there = async () => { const { at, take, goals } = await L.list(); return [at, take, goals.filter(g => !g.gone).map(g => g.n)]; }, files = () => ['one', 'two', 'three', 'four'].filter(f => L.get(f + '.txt'));
  L.say(THREE); await L.go(); assert.deepEqual(await there(), [3, { n: 3, to: 2 }, [1, 2, 3]]); await page('back', { n: 1 }); assert.deepEqual(await there(), [1, { n: 1, to: 0 }, [1]]); L.say('four'); await L.go(); assert.deepEqual([await there(), files(), L.rows().map(r => r.gone)], [[4, { n: 4, to: 1 }, [1, 4]], ['one', 'four'], [false, true, true, false]]);
  await L.close(); L.open(); await page('back', { n: 1 }); assert.deepEqual([(await there())[2], files()], [[1], ['one']]); await page('back', { n: -1 }); assert.deepEqual([(await there())[2], files()], [[1, 4], ['one', 'four']]); await page('back', { n: 0 }); assert.deepEqual([await there(), files()], [[0, null, []], []]); assert.match(L.say('status'), /Goal 4 taken back/);
});

test('another chat has worked in the folder since: the list says why no button moves it, and the host refuses each of the three ways', async t => {
  const L = world(t, async (S, o) => { await S.write(name(o) + '.txt', '1'); return S.done(); }), page = (what, x) => L.chain.page(what, { chatId: 'c', ...x }); L.say('1. one\n2. two'); await L.go(); await page('back', { n: 1 }); assert.deepEqual([(await L.list()).closed, (await L.list()).undo], [null, true]);
  L.chain.command('d', 'three', { dir: L.dir, opts }); while (L.chain.get('d').state !== 'done') { await L.chain.tick(); await sleep(1); } assert.match((await L.list()).closed, /Another chat works in this folder, or has worked in it since/); for (const n of [0, 1, -1]) await assert.rejects(page('back', { n }), /Another chat/); assert.deepEqual([L.get('one.txt'), L.get('two.txt'), L.get('three.txt')], ['1', null, '1']);
});

test('a page that did not hear of the newest version takes nothing back', async t => {
  const L = world(t, async (S, o) => { await S.write(name(o) + '.txt', '1'); return S.done(); }), page = (what, x) => L.chain.page(what, { chatId: 'c', ...x }); L.say('1. one\n2. two'); await L.go(); const { at, take } = await L.list(); L.say('three'); await L.go();
  await assert.rejects(page('back', { n: take.to, at }), /changed in the meantime/); assert.deepEqual([L.get('two.txt'), L.get('three.txt')], ['1', '1']);
  const now = await L.list(), click = () => page('back', { n: now.take.to, at: now.at, click: 'k' }); assert.equal((await click()).ok, true); assert.equal((await click()).again, true, 'the same click told twice is no other version');
});

test('the versions after a clear: the chat with this folder goes back and forth, not beside a goal of another chat; what the cleared goal began is no row', async t => {
  let free = null; const L = world(t, async (S, o) => { await S.write(name(o) + '.txt', '1'); if (name(o) !== 'three') return S.done(); return new Promise(r => { free = () => r({ end: 'stopped' }); }); }, { stopGoal: async () => free() }), page = (what, x) => L.chain.page(what, { chatId: 'c', dir: L.dir, ...x });
  L.say(THREE); void L.go(); while (!free) await sleep(5); assert.equal(L.chain.versions('c', L.dir), false); L.say('clear'); await sleep(300); assert.deepEqual([L.chain.view('c'), L.chain.versions('c', L.dir), L.chain.versions('c', L.base), L.chain.versions('new', L.dir)], [null, true, false, true]); await assert.rejects(page('versions', { dir: L.base }), /no goal in this chat/);
  const v = await page('versions'); assert.deepEqual([v.goals.map(g => g.seq), v.take, v.held], [[1, 2], { n: 2, to: 1 }, null]); await page('back', { n: 1, at: v.at }); assert.deepEqual([L.get('two.txt'), (await page('versions')).undo], [null, true]); await page('back', { n: -1 }); assert.equal(L.get('two.txt'), '1');
  await L.close(); L.open(); assert.equal((await page('versions')).goals.length, 2, 'also after a start of the app'); L.chain.command('d', '1. four\n2. three', { dir: L.dir, opts }); assert.equal(L.chain.view('c'), null); await assert.rejects(page('back', { n: 1 }), /Another chat works in this folder, or has worked in it since/, 'before it begins');
  free = null; const works = L.chain.tick().then(() => L.chain.tick()); while (!free) await sleep(5); assert.deepEqual((await page('versions')).goals.map(g => g.text), ['four']); await assert.rejects(page('back', { n: 1 }), /Another chat works in this folder, or has worked in it since/, 'its run is the last one of the folder'); assert.equal(L.get('three.txt'), '1'); free(); await works;
});

test('may this folder be saved: said before the first goal, and nothing is read or written for it', async t => {
  const files = Object.fromEntries(Array.from({ length: 9 }, (_, i) => [`f${i}.txt`, 'x'])), L = world(t, async S => { await S.write('a.txt', '1'); return S.done(); }, { files, saves: { maxFiles: 5 } }); assert.match((await L.chain.fit(L.dir)).why, /more than 5 files/); assert.match((await L.chain.fit(L.base)).why, /home folder/);
  const M = world(t, async S => { await S.write('a.txt', '1'); return S.done(); }, { files: { ...files, 'big.zip': 'too big' }, saves: { maxFile: 6 } }), left = { files: [{ path: 'big.zip', why: 'big' }], more: 0 }; assert.deepEqual(await M.chain.fit(M.dir), { why: null, left }); M.say('one'); const run = await M.go(); assert.deepEqual([run.state, run.at, await M.chain.fit(M.dir)], ['done', 1, { why: null, left }]);
});

test('a held file when the list is over: the page can name it; the same click again, when it is free, is that click: it keeps the Undo, and an Undo stays one', { skip: windows ? false : 'only Windows holds files' }, async t => {
  const L = world(t, async (S, o) => { await S.write(name(o) + '.txt', String(o.goal.id)); return S.done(); }), page = (what, x) => L.chain.page(what, { chatId: 'c', dir: L.dir, ...x }), two = () => L.get('two.txt'); let free = null; t.after(() => free?.());
  for (const cleared of [false, true]) {
    const before = two(); L.say('1. one\n2. two'); await L.go(); const now = two(); if (cleared) L.say('clear'); const { take } = await page('versions'), click = () => page('back', { n: take.to }); free = await hold(join(L.dir, 'two.txt'));
    if (cleared) await assert.rejects(click(), /Another program holds two\.txt/); else { assert.equal((await click()).ok, false); assert.deepEqual((await page('versions')).held, ['two.txt']); } assert.equal(two(), now);
    await free(); free = null; assert.equal((await click()).ok, true); assert.equal(two(), before); const v = await page('versions'); assert.deepEqual([v.held, v.undo], [null, true]);
    if (before) { free = await hold(join(L.dir, 'two.txt')); await assert.rejects(page('back', { n: -1 }), /two\.txt/); await free(); free = null; } await page('back', { n: -1 }); assert.equal(two(), now);
  }
});

test('a full disk: the run waits with words, no try is used, and it goes on when there is room', async t => {
  const L = world(t, async S => { await S.write('a.txt', 'v1'); return S.done(); }, { files: { 'a.txt': 'v0' }, saves: { reserve: 1e15 } }); L.say('one'); await L.chain.tick();
  assert.deepEqual([L.run().state, L.sessions.length, L.get('a.txt')], ['waiting', 0, 'v0']); assert.match(L.run().why, /disk is almost full/); await L.close(); L.saves = {}; L.open(); L.clock += 4e5; const run = await L.go(); assert.deepEqual([run.state, L.numbers()], ['done', [[1, 'reached', 1]]]);
});

test('a session whose files cannot be saved any more ends at once, and nothing is changed without a copy', async t => {
  let calls = 0, stopped = 0; const L = world(t, async S => { calls++; if (calls > 1) { await S.write('a.txt', 'v1'); return S.done(); } S.host.onMessage({ type: 'strata/goal', id: 'i', sessionId: S.chat, call: 'texts', args: [['nothing']] }, () => {}); await sleep(200); return { end: 'stopped' }; }, { files: { 'a.txt': 'v0' }, stopGoal: async () => { stopped++; } });
  L.say('one'); await L.chain.tick(); assert.equal(stopped, 1); assert.deepEqual([L.run().state, L.run().misfit], ['paused', true]); assert.match(L.run().why, /damaged.*resume goes on from the files as they are now/); L.chain.resume('c'); const run = await L.go(); assert.equal(run.state, 'done', run.why); assert.equal(L.get('a.txt'), 'v1');
});

test('a damaged store of versions: words, and /goal resume begins with the files as they are', async t => {
  const L = world(t, async (S, o) => { await S.write('a.txt', name(o)); return name(o) === 'two' && S.nth === 2 ? { end: 'stopped' } : S.done(); }, { files: { 'a.txt': 'v0' } }); L.say('1. one\n2. two'); await L.go(); assert.equal(L.run().state, 'paused'); await L.close();
  const at = join(L.root, 'saves'), db = readdirSync(at).find(f => f.endsWith('.db')); writeFileSync(join(at, db), 'no database '.repeat(500)); L.open(); L.chain.resume('c'); let run = await L.go(); assert.equal(run.state, 'paused'); assert.match(run.why, /do not fit/);
  L.chain.resume('c'); run = await L.go(); assert.equal(run.state, 'done', run.why); assert.equal(L.rows()[1].n, 2, 'the number goes on above the highest known'); assert.ok(readdirSync(at).some(f => /damaged/.test(f)));
  await L.chain.page('back', { chatId: 'c', n: (await L.list()).start }); assert.deepEqual([L.run().at, L.rows().map(r => r.gone)], [1, [false, true]], 'the new start stands on goal 1');
});

test('a file that another program holds: it is named and nothing moves; when it is free all goes back, after ten minutes the rest does', { skip: windows ? false : 'only Windows holds files' }, async t => {
  for (const late of [false, true]) {
    let free = null; const L = world(t, async (S, o) => { await S.write('a.txt', name(o)); if (name(o) !== 'three') await S.write('r.txt', name(o)); if (name(o) !== 'two') return S.done(); free = await hold(join(L.dir, 'r.txt')); return S.fail('idle'); }); L.say(THREE); while (!L.run().held) await L.chain.tick();
    assert.match(L.say('status'), /^Waiting: Another program holds a file\. Close it, then the goal goes on: r\.txt/); assert.equal(L.get('a.txt'), 'two'); assert.equal(L.run().goal, L.chain.goalOf('c').id); if (late) L.clock += 600_000; else { await free(); L.clock += 15_000; } const run = await L.go(); if (late) await free();
    assert.equal(run.state, 'done', run.why); assert.deepEqual([L.numbers(), L.get('a.txt'), L.get('r.txt'), L.run().held], [[[1, 'reached', 1], [2, 'parked', null], [3, 'reached', 2]], 'three', late ? 'two' : 'one', null]); assert.deepEqual((await L.list()).kept.map(k => k.path), late ? ['r.txt'] : []);
  }
});

test('a cleared run or a deleted chat writes nothing any more, and its folder is free', async t => {
  const L = world(t, async S => { await S.write('a.txt', 'v1'); return S.fail('idle'); }, { files: { 'a.txt': 'v0' } }), other = () => L.chain.command('d', 'b', { dir: L.dir, opts });
  L.say('one'); const job = L.chain.tick(); while (!L.run()?.op) await sleep(1); L.say('clear'); await job; assert.equal(L.chain.view('c'), null); assert.equal(L.chain.rows.runs().length, 0); assert.match(other(), /is set/); await L.chain.clear('d');
  L.say('two'); const again = L.chain.tick(); while (!L.run()?.op) await sleep(1); L.chain.drop('c'); await again; await sleep(20); assert.equal(L.chain.rows.runs(false).filter(r => r.chat === 'c').length, 0);
});

test('a chat that works in the folder of a goal is the person; other folders and chats start no worker', async t => {
  let seen = null; const L = world(t, async S => { seen = [L.chain.wire('talk', L.dir)?.person, L.chain.wire('talk', L.base)?.person, L.chain.wire('talk', L.root), L.chain.wire('goal:other:1.1'), L.chain.wire(null)]; const w = L.chain.wire('talk', L.dir); await w.saves.touch('b.txt', false); L.put('b.txt', 'of the chat'); await w.saves.touch('b.txt', true, 'person'); await S.write('a.txt', 'x'); return S.fail('idle'); }, { files: { 'a.txt': 'v0' } });
  assert.equal(L.chain.wire('talk', L.dir), null); L.say('one'); await L.go(); assert.deepEqual(seen, [true, true, null, null, null], 'a folder above holds the files of the goal too'); assert.deepEqual([L.get('a.txt'), L.get('b.txt')], ['v0', 'of the chat']);
});

test('without the second try a goal is parked after its first', async t => { const L = world(t, async S => { await S.write('a.txt', 'x'); return S.fail('steps-used'); }, { without: new Set(['second']), files: { 'a.txt': 'v0' } }); L.say('one'); await L.go(); assert.deepEqual([L.sessions.length, L.numbers(), L.get('a.txt')], [1, [[1, 'parked', null]], 'v0']); });

test('/goal edit: the work stays, a new session begins with the new words, and the version before the goal is the way back; words that come too late are the next goal', async t => {
  let free = null; const cards = [], L = world(t, async (S, o) => { cards.push(o.card); if (!o.goal.start || !('before' in o.goal.start)) o.onCall('start', { before: { state: 'failed', first: o.goal.check }, old: o.goal.start?.old ?? o.old }); if (name(o) === 'late') return S.done(); await S.write('a.txt', name(o)); if (name(o) !== 'first') return S.done(); return new Promise(r => { free = () => r({ end: 'stopped' }); }); }, { files: { 'a.txt': 'v0' }, stopGoal: async () => free() });
  await assert.rejects(L.chain.edit('c', 'x'), /no goal/i); L.say('first\ncheck: node a'); void L.go(); while (!free) await sleep(5); assert.equal(L.chain.view('c').can.edit, true);
  assert.throws(() => L.say('edit 1. a\n2. b'), /several goals/); assert.equal(L.say('edit second words\ncheck: node b'), 'Changed. The goal goes on with the new words.'); assert.equal(L.chain.view('c').objective, 'second words'); await L.go(); const g = L.chain.rows.goals(L.run().id);
  assert.deepEqual(g.map(x => [x.text, x.state, x.check, x.part, x.from, x.start.before.first]), [['second words', 'reached', 'node b', 2, 0, 'node b']]); assert.deepEqual([L.get('a.txt'), L.run().state, L.sessions.length], ['second', 'done', 2]); assert.match(cards[1].before, /changed the words of this goal.*Changed so far: a\.txt/);
  await L.chain.page('back', { chatId: 'c', n: 0 }); assert.equal(L.get('a.txt'), 'v0'); L.say('1. third\n2. fourth'); L.say('pause'); assert.equal(L.say('edit other'), 'Changed.'); assert.equal(L.chain.view('c').objective, 'other');
  L.chain.rows.putRun(Object.assign(L.run(), { edit: { text: 'late', check: null, all: true, rules: [] } })); L.say('resume'); await L.go(); assert.deepEqual(L.rows().slice(-3).map(r => r.text), ['late', 'other', 'fourth']);
});

test('the app closes while the session of a goal that broke is given up: the saves stay closed, nothing is in the log', async t => {
  let closed = false; const L = world(t, async S => { await S.write('a.txt', 'x'); return { end: 'broken', by: 'engine', reached: true, why: 'gone' }; }, { files: { 'a.txt': 'v0' }, ask: async () => true, leaveGoal: async () => { if (L.run().fails >= 2) { closed = true; await L.close(); } } });
  L.say('one'); for (let i = 0; !closed; i++) { assert.ok(i < 50); await L.chain.tick(); L.clock += 300_000; } await sleep(200); assert.deepEqual([L.points.opened(L.dir), L.logs], [null, []]);
});

test('the list of packages went back: the person hears that the installed ones may not fit', async t => {
  const L = world(t, async (S, o) => { if (name(o) !== 'one') return S.done(); await S.write('web/package.json', '{"a":1}'); return S.fail('idle'); }); L.say('1. one\n2. two'); await L.go(); assert.equal(L.get('web/package.json'), null); assert.match(L.say('status'), /installed packages may not fit: install them again/); assert.equal(L.chain.view('c').run.packs, true);
  L.say('three'); await L.go(); assert.doesNotMatch(L.say('status'), /installed packages/, 'said for one list'); assert.equal(L.chain.view('c').run.packs, false);
});

test('/goal stop after: the open goal ends normally, then the run rests and says why; resume takes the wish back', async t => {
  let free = null; const L = world(t, async (S, o) => { if (name(o) === 'one') await new Promise(r => { free = r; }); await S.write('a.txt', name(o)); return S.done(); }); L.say(THREE); void L.go(); while (!free) await sleep(5);
  assert.equal(L.say('stop after this goal'), 'It stops after this goal. /goal resume takes that back.'); assert.deepEqual([L.chain.view('c').word, L.chain.view('c').why], ['works', 'It stops after this goal']); free(); await L.go(); assert.deepEqual([L.run().state, L.run().why, L.numbers()], ['paused', 'You wanted it to stop after that goal', [[1, 'reached', 1]]]);
  free = null; assert.equal(L.say('resume'), 'Going on.'); await L.go(); assert.equal(L.run().state, 'done'); assert.equal(L.numbers().length, 3); assert.equal(L.say('nach diesem Ziel aufhören'), 'No goal is running.');
});

test('a goal for a stopped list lets it go on and says so; a later list takes over the rules and says how to drop them', async t => {
  const rules = [], L = world(t, async (S, o) => { rules.push(o.card.rules); await S.write('a.txt', name(o)); return S.done(); }); L.say('1. one\n2. two\n\nNever touch b.txt'); L.say('pause'); assert.match(L.say('three'), /^Added as goal 3\. The list goes on\./); await L.go(); const said = L.say('four'); assert.match(said, /Rules for every goal: "Never touch b\.txt"\. Rules of the list before are among them\. \/goal clear drops them\./); await L.go(); assert.deepEqual(rules.at(-1), ['Never touch b.txt']);
  L.say('clear'); assert.doesNotMatch(L.say('five'), /Rules/); await L.go(); assert.deepEqual(rules.at(-1), []);
});

test('what a failed goal wrote over and what no version holds is named in the answer to /goal, also when later goals are reached', async t => {
  const L = world(t, async (S, o) => { if (name(o) !== 'one') return S.done(); await S.write('a.txt', 'half'); L.put('mine.txt', 'typed'); await S.sh(() => L.put('data.sqlite', 'empty')); return S.fail('idle'); }, { files: { 'data.sqlite': 'many rows', 'other.sqlite': 'many rows' }, saves: { maxFile: 6 } });
  L.say('none'); await L.go(); assert.doesNotMatch(L.say('status'), /could not go back/); L.say('1. one\n2. two'); await L.go(); assert.match(L.say('status'), /These files could not go back: data\.sqlite\.$/m, 'his own file is none of them'); assert.deepEqual([L.get('data.sqlite'), L.get('mine.txt')], ['empty', 'typed']);
  const M = world(t, async S => { await S.sh(() => { for (let i = 10; i < 56; i++) M.put(`big${i}`, 'too big'); }); return S.fail('idle'); }, { files: { 'a.txt': '1' }, saves: { maxFile: 6 } }); M.say('one'); await M.go(); assert.match(M.say('status'), /could not go back: big10, big11, big12, big13, big14 … \(\+41\)\.$/m, 'all are counted');
});

test('what no version holds is named, and a deleted chat goes out of damaged copies, not another one', async t => {
  const L = world(t, async S => { await S.write('a.txt', 'x'); return S.done(); }, { files: { ...Object.fromEntries(Array.from({ length: 6 }, (_, i) => [`big${i}.sqlite`, 'many rows'])), 'data.sqlite': 'many rows', '.env': 'KEY=1' }, saves: { maxFile: 6 } }); L.say('one'); await L.go(); assert.match(L.say('status'), /Not saved, so nothing can bring them back: big0\.sqlite.* … \(\+3\)/); assert.deepEqual(L.chain.view('c').run.left.files.slice(-2), [{ path: 'data.sqlite', why: 'big' }, { path: '.env', why: 'secret' }]);
  L.chain.command('other-chat', 'two', { dir: L.base + '/data', opts }); await L.close(); const file = join(L.root, 'runs.sqlite'), copy = readFileSync(file); writeFileSync(file + '.damaged-1', copy); writeFileSync(file + '.damaged-2', Buffer.concat([Buffer.from('no database '), copy])); L.open(); const { id } = L.run(); L.chain.drop('c');
  assert.equal(existsSync(file + '.damaged-2'), false, 'nothing can be taken out of it'); const left = readFileSync(file + '.damaged-1'); assert.equal(left.includes(id), false); assert.equal(left.includes('other-chat'), true);
});

test('the change that the second try reads holds the work of the goal: no file of the person, nothing from a folder that is closed to the model, also when it was blocked later; the page shows all that the goal did', async t => {
  const shut = new Set(['privat']), seen = []; const L = world(t, async (S, o) => {
    if (o.goal.tries.length === 1) { await S.write('a.txt', 'bad\n'); await S.sh(() => { L.put('privat/notes.txt', 'HIS WORDS\n'); L.put('later/made.txt', 'made by the command\n'); }); L.put('mine.md', 'typed by hand\n'); return S.fail('same-failure'); }
    const at = /They are in (\S.*\.diff)/.exec(o.card.before)[1]; assert.equal(dirname(at), o.versions.changes); seen.push(readFileSync(at, 'utf8')); if (seen.length === 1) { shut.add('later'); return { end: 'broken', by: 'engine', why: 'x' }; } return S.fail('same-failure');
  }, { files: { 'a.txt': 'v0\n', 'privat/notes.txt': 'old\n' }, closed: p => shut.has(relative(realpathSync.native(L.dir), p).split(sep)[0]) });
  L.say('one\ncheck: node a'); const run = await L.go(), left = '=== files in folders that the person has blocked are left out', a = '=== a.txt\n@@ line 1 @@\n-v0\n+bad\n\n'; assert.equal(run.state, 'done', run.why); assert.deepEqual(seen, [`${a}=== later/made.txt (new)\n@@ line 1 @@\n+made by the command\n\n${left}`, a + left]);
  assert.deepEqual([L.get('a.txt'), L.get('mine.md')], ['v0\n', 'typed by hand\n']); const { text } = L.chain.rows.diff(L.chain.rows.goals(run.id)[0].id, 1); assert.match(text, /=== privat\/notes\.txt\n/, 'a command of the goal ran: it may be its work'); assert.doesNotMatch(text, /mine\.md/);
});

test('Show leaves out what the person typed, for a goal that is reached too; a file in which both wrote is there', async t => {
  const L = world(t, async S => { await S.write('a.txt', 'goal\n'); await S.write('b.txt', 'goal\n'); L.put('b.txt', 'goal\nand me\n'); L.put('mine.md', 'typed\n'); return S.done(); }, { files: { 'a.txt': 'v0\n' } });
  L.say('one'); await L.go(); const { text } = await L.chain.page('versions', { chatId: 'c', goal: 1 }); assert.deepEqual(text.match(/^=== .*/gm), ['=== a.txt', '=== b.txt (new)']); assert.match(text, /\+and me/); assert.equal(L.get('mine.md'), 'typed\n');
});

test('the goal wrote over a file of the person and failed: that is in its change, although the file is his again', async t => {
  const L = world(t, async (S, o) => { await S.write(name(o) === 'one' ? 'a.txt' : 'his.txt', 'goal\n'); return name(o) === 'one' ? S.done() : S.fail('same-failure'); }); L.say('one'); await L.go(); L.put('his.txt', 'typed\n'); L.say('two\ncheck: node a'); const run = await L.go();
  assert.equal(L.get('his.txt'), 'typed\n'); assert.match(L.chain.rows.diff(L.chain.rows.goals(run.id)[1].id, 1).text, /=== his\.txt\n.*\n-typed\n\+goal/);
});

test('a goal that changed nothing itself: what the person typed meanwhile is no try of it, nothing is set aside and nothing goes back', async t => {
  const L = world(t, async S => { S.step(); L.put('mine.md', 'typed'); return S.fail('same-failure', { files: ['x.txt'] }); }); L.say('one\ncheck: node a'); const run = await L.go(), [g] = L.chain.rows.goals(run.id);
  assert.deepEqual([g.state, g.tries.length, g.aside ?? null, run.kept ?? [], L.get('mine.md')], ['parked', 1, null, [], 'typed']);
});

test('/goal clear while a click on a version waits for the end of the session: the click is refused, no file moves', async t => {
  let free = null; const L = world(t, async (S, o) => { await S.write('a.txt', name(o)); if (name(o) === 'one') return S.done(); return new Promise(r => { free = () => r({ end: 'stopped' }); }); }, { files: { 'a.txt': 'v0' } });
  L.say('1. one\n2. two'); void L.go(); while (!free) await sleep(5); const click = L.chain.page('back', { chatId: 'c', n: 0 }), said = assert.rejects(click, /These goals were cleared/); await sleep(20); L.say('clear'); free(); await said; assert.equal(L.get('a.txt'), 'two');
});

test('a scanner holds the file of the saves while a goal begins: the list waits, says so in words, and goes on by itself', { skip: windows ? false : 'only Windows holds files' }, async t => {
  const L = world(t, async (S, o) => { await S.write(name(o) + '.txt', 'x'); return S.done(); }, { files: { 'a.txt': 'v0' }, idle: 100 }); L.say('one'); await L.go(); const at = join(L.root, 'saves'); for (let i = 0; L.points.opened(L.dir); i++) { assert.ok(i < 200); L.clock += 200_000; await sleep(50); } await sleep(300);
  const free = await held(t, join(at, readdirSync(at).find(f => f.endsWith('.db')))); L.say('1. two\n2. three'); for (let i = 0; !L.run().why; i++) { assert.ok(i < 400); await L.chain.tick(); await sleep(20); } const { state, why } = L.run(); await free();
  assert.deepEqual([state, why], ['waiting', 'Could not go on: Another program holds the saved versions of this folder.']); const run = await L.go(); assert.deepEqual([run.state, L.numbers()], ['done', [[1, 'reached', 1], [2, 'reached', 2], [3, 'reached', 3]]]);
});

test('while files wait for another program Pause and Clear say that they still go back; a click on a version counts the goal once', { skip: windows ? false : 'only Windows holds files' }, async t => {
  const BACK = /Your files still go back to their saved version/, waits = async () => { let free = null; t.after(() => free?.()); const L = world(t, async S => { await S.write('a.txt', 'bad'); free = await held(t, join(L.dir, 'a.txt')); return S.fail('idle'); }, { files: { 'a.txt': 'v0' } }); L.say('one'); while (!L.run().held) await L.chain.tick(); return { L, free }; };
  const p = await waits(); assert.match(p.L.say('pause'), BACK); await p.free(); for (let i = 0; p.L.run().op; i++) { assert.ok(i < 200); p.L.clock += 15_000; await p.L.chain.tick(); await sleep(10); } assert.equal(p.L.get('a.txt'), 'v0'); assert.deepEqual([p.L.run().state, p.L.numbers()], ['paused', [[1, 'parked', null]]]);
  const c = await waits(); assert.match(c.L.say('clear'), BACK); await sleep(1000); assert.equal(c.L.get('a.txt'), 'bad'); await c.L.close(); await c.free(); c.L.open(); c.L.chain.start(0); for (let i = 0; c.L.get('a.txt') !== 'v0'; i++) { assert.ok(i < 200, 'it goes back at the next start'); await sleep(20); }
  const g = await waits(), click = g.L.chain.page('back', { chatId: 'c', n: 0 }); await sleep(100); await g.free(); await click.catch(() => {}); for (let i = 0; g.L.run().op; i++) { assert.ok(i < 200); g.L.clock += 15_000; await g.L.chain.tick(); await sleep(10); } assert.deepEqual([g.L.get('a.txt'), g.L.numbers()], ['v0', [[1, 'parked', null]]]);
});
