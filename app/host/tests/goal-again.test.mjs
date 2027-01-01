// A second look at each goal of the person that was reached: when it comes, what it keeps, what it says about its goal, and what ends it. The real loop, rows, acts and saves; the sessions are played.
import test from 'node:test';
import assert from 'node:assert/strict';
import { renameSync } from 'node:fs';
import { join } from 'node:path';
import { hold, opts, sleep, world } from './helpers/goal-versions-rig.mjs';

const FAILED = { state: 'failed', key: 'k', first: 'x', failed: ['a'] };
/** A look that tries things out and finds a missed sentence with its test, or ends with `code`: nothing = every sentence is met. */
async function find(S, o, goal, code = 'nothing', file = `tests/${o.goal.seq}.test.mjs`) {
  if (!o.goal.start) o.onCall('start', { before: null, old: [...o.old, 'npm test'], green: [] }); await S.write('junk.txt', 'junk'); await S.write('a.txt', 'tried out'); if (!goal) return S.fail(code, { note: null });
  await S.write(file, 'red'); assert.equal((await o.onCall('clear', { keep: file })).ok, true);
  const r = { phase: 'complete', label: 'found', found: { goal, check: `node --test ${file}`, before: FAILED, nameOnly: false } }; o.onCall('end', r); return { end: 'ended', ...r };
}
const work = async (S, o) => { await S.write('a.txt', o.goal.text); return S.done({ label: o.goal.by === 'look' ? 'own' : 'proved', why: 'one test passes now' }); };
/** look(S, o, n) for the n-th look, play(S, o) for the goals. L.order: what worked, in turn. */
function again(t, look = (S, o) => find(S, o), play = work, more = {}) {
  const L = world(t, async (S, o) => { L.seen.push(o); L.order.push(o.look ? `look ${o.look.angle}` : o.goal.text); return o.look ? look(S, o, ++L.looks) : play(S, o); }, { files: { 'a.txt': 'v0' }, again: true, settings: (chat, known) => ({ dir: L.dir, opts: known }), ...more });
  Object.assign(L, { looks: 0, seen: [], order: [] }); L.row = seq => L.rows().find(r => r.seq === seq); L.why = seq => [L.row(seq).word, L.row(seq).why]; return L;
}
/** A session that works until it is stopped. */
const hang = L => new Promise(r => { L.free = () => { L.free = null; r({ end: 'stopped' }); }; if (L.cut) L.free(); L.cut = false; }), until = async f => { for (let i = 0; !f(); i++) { assert.ok(i < 4000, 'timeout'); await sleep(5); } };
const stops = { stopGoal: async run => { for (const f of [L_free.get(run.chat)]) f?.(); } }, L_free = new Map();

test('one look for each goal: a missed sentence is found and repaired; behind a look that found nothing the reason of the goal says so, in one line and in the list', async t => {
  const L = again(t, (S, o, n) => find(S, o, n === 1 && 'Empty is 0: add(1) is 1')); L.say('1. one\n2. two'); const run = await L.go();
  assert.deepEqual(L.order, ['one', 'look words', 'Empty is 0: add(1) is 1', 'two', 'look words'], 'the list waits for it, and no goal gets a second one'); assert.equal(run.state, 'done'); assert.deepEqual(L.numbers(), [[1, 'reached', 1], [2, 'reached', 2], [3, 'reached', 3]], 'a look leaves no row');
  assert.deepEqual([L.why(1), L.why(2), L.why(3)], [['reached', 'one test passes now'], ['reached', 'one test passes now'], ['reached', 'one test passes now, and a second look found nothing']]);
  const [, look, found, , later] = L.seen; assert.deepEqual([look, later].map(o => o.look.rows.map(r => r.text)), [[], ['one', 'Empty is 0: add(1) is 1']], 'the goal itself is not one that was tried before'); assert.equal(look.max, 22); assert.equal(look.look.wish, 'one'); assert.equal(look.look.free, false); assert.deepEqual([found.strict, found.goal.check, found.goal.start.old.at(-1)], [true, 'node --test tests/2.test.mjs', 'npm test']); assert.match(found.card.before, /belongs to a goal that was just reached[\s\S]*~~~\none\n~~~/);
  assert.deepEqual([L.get('junk.txt'), L.get('a.txt'), L.get('tests/2.test.mjs')], [null, 'two', 'red']);
  assert.match(L.say('status'), /Goal 1 reached: one \(proved: one test passes now\)\nGoal 2 reached: Empty is 0.*\nGoal 3 reached: two \(proved: one test passes now, and a second look found nothing\)/); const list = await L.list(); assert.deepEqual(list.goals.map(g => [g.by, g.of]), [['person', undefined], ['look', 1], ['person', undefined]]);
  assert.deepEqual(list.goals[2].said, [{ text: 'one test passes now, and a second look found nothing', key: '{0}, and a second look found nothing', values: [{ text: 'one test passes now', key: 'one test passes now' }] }]);
});

test('a find that is not repaired turns "Proved" into "please look" with the find as the reason, and there is no more look; tried again and reached, the word comes back', async t => {
  let mended = false; const L = again(t, (S, o) => find(S, o, !mended && 'Empty is 0'), async (S, o) => { if (o.goal.by !== 'look') return work(S, o); await S.write('a.txt', 'half'); return S.fail('same-failure'); });
  L.say('one'); const run = await L.go(); assert.deepEqual([run.state, L.looks, L.get('a.txt'), L.get('tests/2.test.mjs')], ['done', 1, 'one', null]);
  assert.deepEqual(L.why(1), ['please look', 'A second look found: Empty is 0']); const v = L.chain.view('c'); assert.deepEqual([v.word, v.why, v.phase], ['please look', 'A second look found: Empty is 0', 'complete']); assert.deepEqual(v.said[0].values.map(x => x.text ?? x), ['A second look found', 'Empty is 0']);
  assert.match(L.say('status'), /Goal 1, please look: one \(A second look found: Empty is 0\)/); assert.equal((await L.list()).goals[0].word, 'please look'); const id = L.chain.rows.goals(L.run().id)[0].requestId; assert.match(L.chain.replay('c', id)[1].content, /please look/);
  await L.close(); L.open(); assert.equal(L.why(1)[0], 'please look', 'after a restart'); mended = true; await L.chain.page('again', { chatId: 'c', goal: 2 }); await L.go(); assert.equal(L.row(1).word, 'reached');
});

test('a repair that is taken back shows its find again, and Undo hides it', async t => {
  const L = again(t, (S, o) => find(S, o, 'Empty is 0')); L.say('one'); await L.go(); assert.deepEqual([L.looks, L.why(1)], [1, ['reached', 'one test passes now']]);
  await L.chain.page('back', { chatId: 'c', n: 1 }); assert.deepEqual(L.why(1), ['please look', 'A second look found: Empty is 0']); await L.chain.page('back', { chatId: 'c', n: -1 }); assert.equal(L.why(1)[0], 'reached');
});

test('no look: an answer, a goal that is not reached, one that changed only tests, "stop after this goal", the switch, commands off, Ask first, nothing saved', async t => {
  const say = async (play, more, text = 'one') => { const L = again(t, undefined, play, more); L.say(text); const run = await L.go(); assert.equal(L.looks, 0, `${text} ${play}`); assert.equal(L.run().more ?? null, null); return run; };
  await say((S, o) => S.done({ label: 'answer', files: [] })); await say((S, o) => S.fail('idle')); await say(async S => { await S.write('tests/x.test.mjs', 'x'); return S.done(); }); assert.equal((await say(work, { without: ['again'] })).state, 'done'); await say(work, { off: g => g === 'shell' }); await say(work, { saves: { maxFiles: 0 } });
  const A = again(t, undefined, async (S, o) => { if (o.goal.text === 'one') A.say('stop after this goal'); return work(S, o); }); A.say('1. one\n2. two'); let run = await A.go(); assert.deepEqual([run.state, A.looks, A.order], ['paused', 0, ['one']]); A.say('resume'); await A.go(); assert.deepEqual(A.order, ['one', 'two', 'look words'], 'the look at a goal that was the last one does not come later');
  const L = again(t); L.chain.command('c', 'one', { dir: L.dir, opts: { mode: 'manual' } }); run = await L.go(); assert.deepEqual([run.state, L.looks, run.why], ['done', 0, null]);
});

test('the switch on the start card: off for this list, also after a restart; words typed behind it leave it as it is; the next list has it again', async t => {
  const L = again(t); await L.chain.page('rights', { chatId: 'c', text: 'one', seek: 'stop', again: false }); L.say('one'); assert.equal(L.run().again, false); assert.equal(L.chain.view('c').run.again, false); await L.close(); L.open(); L.chain.start(0); L.say('two'); await L.go(); assert.deepEqual([L.looks, L.order], [0, ['one', 'two']]);
  L.say('three'); assert.equal(L.run().again, true); await L.go(); assert.equal(L.looks, 1);
});

test('the list, the bar and the words of the person: a goal typed meanwhile waits behind the look; the look counts as open, so nobody hears that the list is done', async t => {
  const L = again(t, async (S, o, n) => { if (n === 1) { S.step(); S.step(); S.step(); await new Promise(r => { L.go2 = r; }); } return find(S, o, n === 1 && 'Empty is 0'); }), views = []; const said = L.chain; L.say('1. one\n2. two'); void L.go(); await until(() => L.go2);
  const v = said.view('c'); assert.deepEqual([v.word, v.of, v.objective, v.round, v.maxRounds, v.phase, v.can.edit, v.can.pause, v.run.next.map(x => x.seq)], ['checks', 1, 'one', 3, 22, 'active', false, true, [2]]); assert.match(L.say('status'), /^Checks goal 1 once more\n/);
  assert.match(L.say('three'), /^Added as goal 3\./); await sleep(30); assert.equal(L.looks, 1, 'it does not end'); L.go2(); await L.go(); assert.deepEqual(L.order.filter(x => !/^look/.test(x)), ['one', 'Empty is 0', 'two', 'three']); assert.equal(L.why(1)[0], 'reached');
  const M = world(t, async (S, o) => (o.look ? find(S, o) : work(S, o)), { files: { 'a.txt': '0' }, again: true, tell: run => { views.push(M.chain?.view('c')?.can); } }); M.say('one'); await M.go(); const open = views.map(c => c.pause || c.resume), end = open.indexOf(false); assert.ok(end > 5 && !open.slice(end).includes(true), 'open until the look is over');
});

test('Pause and Resume, another mode, another version, Clear and a restart in the middle of a look: what it did goes back, and it begins once more only where the goal still stands', async t => {
  const at = async (L, text = '1. one\n2. two') => { L.say(text); void L.go(); await until(() => L_free.get('c') && L.looks === 1 && L.get('junk.txt')); }, look = async (S, o, n) => { if (n > 1) return find(S, o); await S.write('junk.txt', 'junk'); await S.write('a.txt', 'tried out'); return new Promise(r => { L_free.set('c', () => { L_free.delete('c'); r({ end: 'stopped' }); }); }); };
  let L = again(t, look, work, stops); await at(L); await L.chain.pause('c'); await L.go(); assert.deepEqual([L.run().state, L.chain.view('c').word], ['paused', 'paused']); assert.equal(L.say('resume'), 'Going on.'); await L.go(); assert.deepEqual([L.order, L.get('junk.txt'), L.get('a.txt')], [['one', 'look words', 'look words', 'two', 'look words'], null, 'two']); assert.match(L.why(1)[1], /found nothing$/);
  L = again(t, look, work, stops); await at(L, 'one'); assert.match(L.say('pause'), /go back to their saved version/); await L.go(); assert.deepEqual([L.get('junk.txt'), L.chain.view('c').word, L.chain.isOpen('c')], [null, 'paused', true], 'nothing is listed, and it is still open'); assert.equal(L.say('resume'), 'Going on.'); await L.go(); assert.deepEqual([L.looks, L.run().state], [2, 'done']);
  L = again(t, look, work, stops); await at(L); assert.match(L.say('stop after this goal'), /^Paused\. Your files still go back/, 'a look is no goal behind which it could stop'); await L.go(); assert.deepEqual([L.order, L.run().state, L.run().after ?? false, L.get('junk.txt')], [['one', 'look words'], 'paused', false, null]);
  L = again(t, look, work, stops); await at(L); L.chain.mode('c', 'manual'); await L.go(); assert.deepEqual([L.order, L.run().state, L.get('junk.txt'), L.why(1)[1]], [['one', 'look words', 'two'], 'done', null, 'one test passes now']);
  L = again(t, look, work, stops); await at(L, 'one'); await L.chain.page('back', { chatId: 'c', n: 0 }); assert.deepEqual([L.get('a.txt'), L.get('junk.txt')], ['v0', null]); L.chain.resume('c', opts); await L.go(); assert.deepEqual([L.looks, L.run().state, L.row(1).gone, L.get('a.txt'), L.run().more, L.chain.isOpen('c')], [1, 'done', true, 'v0', null, false], 'nothing is left to look at, and nothing stays open');
  L = again(t, look, work, stops); await at(L); assert.equal(L.say('clear'), 'Cleared. What the app had begun by itself goes back.'); await until(() => !L.get('junk.txt') && L.get('a.txt') === 'one');
  L = again(t, look, work); await at(L); L.chain.rows.close(); await L.close(); L_free.clear(); L.open(); L.chain.start(0); await L.go(); assert.deepEqual([L.order, L.get('junk.txt'), L.run().state], [['one', 'look words', 'look words', 'two', 'look words'], null, 'done']);
});

test('the mode changes, or the person goes back, while a find is repaired: all of it goes, and the goal says what was found', async t => {
  for (const act of [L => L.chain.mode('c', 'manual'), L => L.chain.page('back', { chatId: 'c', n: 1 }), L => L.say('clear')]) {
    const L = again(t, (S, o) => find(S, o, 'Empty is 0'), async (S, o) => { await S.write('a.txt', o.goal.text); return o.goal.by === 'look' ? new Promise(r => { L_free.set('c', () => { L_free.delete('c'); r({ end: 'stopped' }); }); }) : S.done(); }, stops);
    L.say('one'); void L.go(); await until(() => L_free.get('c')); const run = L.run(); await act(L); if (L.run()?.state === 'paused') L.chain.resume('c', opts); await L.go(); await until(() => !L.get('tests/2.test.mjs') && L.get('a.txt') === 'one'); assert.equal(L.looks, 1);
    if (L.run()) assert.deepEqual(L.why(1), ['please look', 'A second look found: Empty is 0']); else assert.equal((await L.points.list(run)).goals[0].word, 'please look');
  }
});

test('a look that breaks off twice, or takes too long, is over: the list goes on, nothing of it stays, and no word says that it found nothing; without a list nobody waits for the model', async t => {
  let L = again(t, async S => { await S.write('junk.txt', 'x'); return { end: 'broken', by: 'engine', why: 'gone', reached: true }; }); L.say('1. one\n2. two'); let run = await L.go(); assert.deepEqual([run.state, L.order, L.get('junk.txt'), L.why(1)[1]], ['done', ['one', 'look words', 'look words', 'two', 'look words', 'look words'], null, 'one test passes now']);
  let away = false; L = again(t, async () => { away = true; return { end: 'broken', by: 'engine', why: 'gone' }; }, work, { ask: async () => !away }); L.say('one'); run = await L.go(5000); assert.deepEqual([run.state, L.looks, L.run().breaks], ['done', 1, 0]);
  L = again(t, async () => ({ end: 'broken', by: 'app', why: 'Strata was updated' }), work); L.say('one'); void L.go(); await until(() => L.looks > 3); await L.chain.pause('c');
  L = again(t, async S => { await S.write('junk.txt', 'x'); return hang(L); }, work, { lookMs: 50, stopGoal: async () => { L.cut = !L.free; L.free?.(); } }); L.say('1. one\n2. two'); run = await L.go(); assert.deepEqual([run.state, L.looks, L.get('junk.txt'), L.why(1)[1], L.get('a.txt')], ['done', 2, null, 'one test passes now', 'two']);
  for (const code of ['steps-used', 'green', 'unsteady', 'untried']) { L = again(t, (S, o) => find(S, o, null, code)); L.say('one'); await L.go(); assert.deepEqual([L.looks, L.why(1)[1]], [1, 'one test passes now'], code); }
});

test('a look that overwrites or deletes a file with keys gives it back, whatever ends it; what the person saved in it meanwhile stays; what is too big to be held is named', async t => {
  const KEYS = { 'a.txt': 'v0', '.env': 'KEY=real', 'conf/api.key': 'real key' }, spoil = async (S, L) => { await S.sh(() => { L.put('.env', 'KEY=test'); if (L.get('conf/api.key')) L.del('conf/api.key'); L.put('junk.txt', 'junk'); }); }, keys = L => [L.get('.env'), L.get('conf/api.key'), L.get('junk.txt')], real = ['KEY=real', 'real key', null], kept = async L => (await L.list()).kept.map(k => k.path);
  for (const goal of [null, 'Empty is 0']) { const L = again(t, async (S, o) => { await spoil(S, L); return find(S, o, goal); }, undefined, { files: KEYS }); L.say('one'); await L.go(); assert.deepEqual([L.looks, keys(L), await kept(L)], [1, real, []]); await L.chain.page('back', { chatId: 'c', n: 0 }); assert.deepEqual([L.get('a.txt'), keys(L), await kept(L)], ['v0', real, []], 'nothing of them changed for a later going back'); }
  let L = again(t, async (S, o, n) => { if (n > 1) return find(S, o); await spoil(S, L); return new Promise(r => { L_free.set('c', () => { L_free.delete('c'); r({ end: 'stopped' }); }); }); }, work, { ...stops, files: KEYS }); L.say('one'); void L.go(); await until(() => L_free.get('c') && L.get('junk.txt')); await L.chain.pause('c'); await L.go(); assert.deepEqual(keys(L), real, 'Pause'); L.say('resume'); await L.go();
  L = again(t, async (S, o, n) => { await spoil(S, L); return n === 1 ? { end: 'broken', by: 'engine', why: 'gone', reached: true } : find(S, o); }, work, { files: KEYS }); L.say('one'); await L.go(); assert.deepEqual([L.looks, keys(L)], [2, real], 'it broke off and began again');
  L = again(t, async (S, o) => { await spoil(S, L); L.put('.env', 'KEY=mine'); return find(S, o); }, work, { files: KEYS }); L.say('one'); await L.go(); assert.deepEqual(keys(L), ['KEY=mine', 'real key', null]);
  L = again(t, async (S, o) => { await S.sh(() => {}); L.put('.env', 'KEY=mine'); await sleep(30); await S.sh(() => {}); await spoil(S, L); return find(S, o); }, work, { files: KEYS }); L.say('one'); await L.go(); assert.deepEqual(keys(L), ['KEY=mine', 'real key', null], 'he saved a new key in a quiet moment, then a command of the look wrote over it');
  for (const good of [true, false]) { L = again(t, (S, o) => find(S, o, 'Empty is 0'), async (S, o) => { if (o.goal.by !== 'look') return work(S, o); await spoil(S, L); return good ? work(S, o) : S.fail('steps-used'); }, { files: KEYS }); L.say('one'); await L.go(); const [, x] = L.chain.rows.goals(L.run().id); assert.deepEqual([L.get('.env'), L.get('conf/api.key'), await kept(L), x.files.includes('.env'), L.row(2).word], ['KEY=real', 'real key', [], false, good ? 'reached' : 'not reached'], 'the repair that the app began by itself'); }
  L = again(t, async (S, o) => { if (o.look.angle !== 'words') await spoil(S, L); return find(S, o); }, work, { files: KEYS }); L.say('continuous one'); await L.go(); assert.deepEqual([L.order.includes('look 0'), keys(L), await kept(L)], [true, real, []], 'a look for the next improvement');
  const big = 'x'.repeat(1e6 + 1); L = again(t, async (S, o) => { await spoil(S, L); return find(S, o); }, work, { files: { ...KEYS, '.env': big } }); L.say('one'); await L.go(); assert.deepEqual([keys(L), await kept(L)], [['KEY=test', 'real key', null], ['.env']]);
  L = again(t, undefined, async (S, o) => { await S.sh(() => L.put('.env', 'KEY=' + o.goal.text)); return work(S, o); }, { files: KEYS }); L.say('1. one\n2. two'); await L.go(); assert.deepEqual([L.looks, L.get('.env')], [2, 'KEY=two'], 'what a goal of the person wrote stays');
});

test('the repair that the app began by itself wrote a file with keys: it is given back when the person pauses for long, and at a normal end of the app, also in the middle of a command', async t => {
  for (const how of ['pause', 'close', 'close in a command']) {
    const L = again(t, (S, o, n) => find(S, o, n === 1 && 'Empty is 0'), async (S, o) => { if (o.goal.by !== 'look' || L.once) return work(S, o); L.once = true; const spoil = () => { L.put('.env', 'KEY=test'); }; if (how === 'close in a command') return S.sh(() => { spoil(); L.ready = true; return new Promise(() => {}); }); await S.sh(spoil); L.ready = true; return new Promise(r => { L_free.set('c', () => { L_free.delete('c'); r({ end: 'stopped' }); }); }); }, { ...stops, idle: 60, files: { 'a.txt': 'v0', '.env': 'KEY=real' } });
    L.say('one'); void L.go(); await until(() => L.ready); assert.equal(L.get('.env'), 'KEY=test');
    if (how === 'pause') { await L.chain.pause('c'); await L.go(); L.clock += 3_600_000; await until(() => L.get('.env') === 'KEY=real'); L.say('resume'); } else { await L.chain.home(200); await L.close(); assert.equal(L.get('.env'), 'KEY=real', how); L_free.clear(); L.open(); }
    await L.go(); assert.deepEqual([L.get('.env'), L.row(2).word, L.row(2).by], ['KEY=real', 'reached', 'look'], how);
  }
});

test('a file with keys that changed while a command of the app itself ran is written back, and that is said: under the reply, in the row of the goal, once', async t => {
  const SAID = /Changed while the app was at work on its own: \.env\. The text from before is back\. If you saved it in these minutes, save it once more\./g, KEYS = { 'a.txt': 'v0', '.env': 'KEY=real' }, count = text => text.match(SAID)?.length ?? 0, lines = [], type = (S, L) => S.sh(() => { L.put('.env', 'KEY=new of the person'); });
  let L = again(t, (S, o, n) => find(S, o, n === 1 && 'Empty is 0'), async (S, o) => { if (o.goal.by === 'look') await type(S, L); const r = await work(S, o); if (o.goal.by === 'look') lines.push(o.closing(null).line.text); return r; }, { files: KEYS }); L.say('1. one\n2. two'); await L.go();
  assert.deepEqual([L.get('.env'), lines.map(count), count(L.say('status'))], ['KEY=real', [1], 1], 'the repair of a find'); assert.match(L.say('status'), /Goal 2 reached: Empty is 0.*Changed while/); const list = await L.list(); assert.deepEqual([list.goals.map(g => g.keys), list.keys], [[undefined, ['.env'], undefined], []]); await L.close(); L.open(); assert.equal(count(L.say('status')), 1, 'after a restart');
  for (const goal of ['Empty is 0', null]) { lines.length = 0; L = again(t, async (S, o, n) => { if (n > 1) return find(S, o); await type(S, L); if (!goal) await S.link.save(-2); const r = await find(S, o, goal); if (goal) await S.changed(); lines.push(o.closing(null)?.line.text ?? ''); return r; }, work, { files: KEYS }); L.say('one'); await L.go(); assert.deepEqual([L.get('.env'), count(L.say('status')), (await L.list()).keys], ['KEY=real', 1, ['.env']], 'a look'); assert.match(lines[0], /^The app went through goal 1 once more and found.*Changed while/); L.say('two'); await L.go(); assert.equal(count(L.say('status')), 0, 'the next list'); }
  L = again(t, async (S, o) => { await S.sh(() => {}); L.put('.env', 'KEY=mine'); await sleep(20); return find(S, o); }, work, { files: KEYS }); L.say('one'); await L.go(); assert.deepEqual([L.get('.env'), count(L.say('status'))], ['KEY=mine', 0], 'saved in a quiet moment: it stays, nothing to say');
  L = again(t, async (S, o) => { await type(S, L); L.ready = true; return new Promise(r => { L_free.set('c', () => { L_free.delete('c'); r({ end: 'stopped' }); }); }); }, work, { ...stops, files: KEYS }); L.say('one'); void L.go(); await until(() => L.ready && L_free.get('c')); await L.chain.pause('c'); await L.go(); assert.deepEqual([L.get('.env'), count(L.say('status'))], ['KEY=real', 1], 'Pause');
});

test('the line under a look says what is known: nothing missing, nothing that a test shows, or that there was no time', async t => {
  const said = async (look, more) => { const lines = [], L = again(t, async (S, o) => { const r = await look(S, o, L); lines.push(o.closing(null)?.line.text); return r; }, work, more?.(() => L)); L.say('one'); await L.go(); return lines; }, late = L => ({ lookMs: 50, stopGoal: async () => { L().cut = !L().free; L().free?.(); } });
  assert.deepEqual(await said((S, o) => find(S, o)), ['The app went through goal 1 once more and found nothing missing.']); assert.deepEqual(await said((S, o) => find(S, o, null, 'green')), ['The app went through goal 1 once more and found nothing that a test shows.']);
  assert.deepEqual(await said((S, o, L) => hang(L), late), ['The app had no time to look at goal 1 once more.']); assert.deepEqual(await said((S, o, L) => { S.step(); return hang(L); }, late), ['The app went through goal 1 once more and found nothing that a test shows.']);
});

test('a goal of two parts whose last one wrote only tests gets its look; behind "stop after this goal" and Pause the look at that goal does not come later', async t => {
  let L = again(t, undefined, async (S, o) => { if (o.goal.part === 1) { await S.write('a.txt', 'half'); return S.fail('steps-used', { progress: true }); } await S.write('tests/x.test.mjs', 'x'); return S.done({ files: ['tests/x.test.mjs'] }); }); L.say('one'); await L.go(); assert.equal(L.looks, 1);
  L = again(t, undefined, async (S, o) => { if (o.goal.text === 'one') { L.say('stop after this goal'); L.say('pause'); } return work(S, o); }); L.say('1. one\n2. two'); assert.equal((await L.go()).state, 'paused'); L.say('resume'); await L.go(); assert.deepEqual(L.order, ['one', 'two', 'look words']);
});

test('an earlier check that is red before a look is repaired first, then the look comes; "keep improving" begins behind both and counts none of it', async t => {
  let red = true; const L = again(t, async (S, o) => { if (o.look.angle === 'words' && red) { assert.equal(o.onCall('outside', { check: 'node a', first: 'x' }), true); return S.fail('outside'); } return find(S, o); }, async (S, o) => { if (o.goal.by === 'repair') red = false; return work(S, o); });
  L.say('continuous one\ncheck: node a'); const run = await L.go(); assert.deepEqual(L.order.map(x => x.replace(/^Make.*/, 'repair')), ['one', 'look words', 'repair', 'look words', 'look 0', 'look 1']); assert.equal(run.state, 'resting'); assert.match(L.why(1)[1], /found nothing$/);
});

test('a look for the next improvement that only gets empty or refused replies claims nothing: what it tried goes back', async t => {
  for (const by of ['empty', 'engine']) {
    const seen = [], L = again(t, async (S, o) => { if (o.look.angle === 'words') return find(S, o); seen.push(o.goal.claimed); if (!o.goal.steps) { await S.write('junk.txt', 'x'); o.onStep({ files: ['junk.txt'] }); } return { end: 'broken', by, why: 'nothing came', reached: true }; }, work, { ask: async () => true });
    L.say('continuous one'); await L.go(); assert.ok(seen.length > 1); assert.deepEqual([seen.filter(Boolean), L.get('junk.txt')], [[], null], by);
  }
});
test('the pencil and /goal edit while the app looks at a goal, mends a find or repairs a check before a look: refused, and the next goal of the person keeps its words', async t => {
  const L = again(t, async (S, o, n) => { if (n > 1) return find(S, o, n === 2 && 'Empty is 0'); await S.write('junk.txt', 'x'); return hang(L); }, async (S, o) => { if (o.goal.by === 'look') await new Promise(r => { L.mend = r; }); return work(S, o); }, { stopGoal: async () => { L.cut = !L.free; L.free?.(); } });
  const refused = async L => { const list = structuredClone(L.run().list); assert.equal(L.chain.view('c').can.edit, false); assert.throws(() => L.say('edit one, and two more'), /something of its own now, so nothing was changed/); await assert.rejects(L.chain.edit('c', 'x'), /its own/); assert.deepEqual([L.run().list, L.run().edit ?? null], [list, null]); };
  L.say('1. one\n2. two'); void L.go(); await until(() => L.free); await refused(L); L.say('pause'); await until(() => !L.get('junk.txt') && !L.chain.working()); assert.equal(L.chain.view('c').can.edit, true); assert.equal(L.say('edit two, better\nRules:\n- no new package'), 'Changed.', 'a pause ends the look'); assert.deepEqual([L.run().list[0].text, L.run().rules], ['two, better', ['no new package']]);
  L.say('resume'); void L.go(); await until(() => L.mend); assert.equal(L.chain.view('c').objective, 'Empty is 0'); await refused(L); assert.deepEqual(L.seen.at(-1).card.rules, ['no new package']); L.mend(); await L.go(); assert.deepEqual(L.order, ['one', 'look words', 'look words', 'Empty is 0', 'two, better', 'look words']);
  let red = true; const M = again(t, async (S, o) => { if (red) { assert.equal(o.onCall('outside', { check: 'node a', first: 'x' }), true); return S.fail('outside'); } return find(S, o); }, async (S, o) => { if (o.goal.by === 'repair') { await new Promise(r => { M.mend = r; }); red = false; } return work(S, o); });
  M.say('1. one\n   check: node a\n2. two'); void M.go(); await until(() => M.mend); await refused(M); M.mend(); await M.go(); assert.equal(M.order.at(-2), 'two');
});

test('a find that is paused, or a repair that waits with no goal in work: /goal edit is refused and says that /goal resume comes first; the next goal keeps its words', async t => {
  const refused = L => { const list = structuredClone(L.run().list); assert.equal(L.run().state, 'paused'); assert.throws(() => L.say('edit two, better'), /something of its own that comes before your goal, so nothing was changed\. Type \/goal resume/); assert.deepEqual([L.run().list, L.run().edit ?? null], [list, null]); };
  const L = again(t, (S, o, n) => find(S, o, n === 1 && 'Empty is 0'), async (S, o) => { if (o.goal.by === 'look' && !L.cut) { await S.write('a.txt', 'half'); L.cut = true; return new Promise(r => { L.free = () => { L.free = null; r({ end: 'stopped' }); }; }); } return work(S, o); }, { stopGoal: async () => L.free?.() });
  L.say('1. one\n2. two'); void L.go(); await until(() => L.free); L.say('pause'); await until(() => !L.chain.working()); refused(L); L.say('resume'); await L.go(); assert.deepEqual(L.order.filter(x => !/^look/.test(x)), ['one', 'Empty is 0', 'Empty is 0', 'two']);
  let red = true; const M = again(t, async (S, o) => { if (red) { assert.equal(o.onCall('outside', { check: 'node a', first: 'x' }), true); M.say('pause'); return S.fail('outside'); } return find(S, o); }, async (S, o) => { if (o.goal.by === 'repair') red = false; return work(S, o); });
  M.say('1. one\n   check: node a\n2. two'); await M.go(); assert.deepEqual([M.chain.goalOf('c'), M.run().list.map(x => x.by ?? 'person')], [null, ['repair', 'person']]); refused(M); M.say('resume'); await M.go(); assert.equal(M.order.at(-2), 'two');
});

/** A look that tried something and works until it is stopped. Its chat can be deleted (L.dead); a goal of another chat, d, writes what D says. */
const D = { 'a.txt': 'work of d', 'new.txt': 'of d' }, tried = t => {
  const L = again(t, async (S, o) => { if (o.run.chat === 'd') return S.fail('nothing', { note: null }); await S.write('a.txt', 'tried out'); await S.write('junk.txt', 'junk'); return new Promise(r => { L_free.set('c', () => { L_free.delete('c'); r({ end: 'stopped' }); }); }); }, async (S, o) => { if (o.run.chat === 'c') return work(S, o); for (const [f, x] of Object.entries(L.wants ?? D)) await S.write(f, x); return S.done(); }, { ...stops, dead: c => !!L.dead && c === 'c', settings: (c, k) => ({ dir: L.dir, opts: k ?? opts }) });
  L.files = () => [L.get('a.txt'), L.get('junk.txt'), L.chain.rows.runs(false).filter(r => r.chat === 'c').length]; L.look = async (text = '1. one\n2. two') => { L.say(text); void L.go(300); await until(() => L_free.get('c')); };
  L.full = () => { const { rows } = L.chain, { commit } = rows; rows.commit = () => { throw Object.assign(new Error('database or disk is full'), { errcode: 13 }); }; return () => { rows.commit = commit; }; };
  L.d = () => { L.chain.command('d', 'the goal of d', { dir: L.dir, opts }); return L.d2(); }; L.d2 = async () => { for (let i = 0; L.chain.get('d').state !== 'done'; i++) { assert.ok(i < 2000, L.chain.view('d').why); await L.chain.tick(); L.clock = Math.max(L.clock, L.chain.get('d').waitUntil); await sleep(2); } }; return L;
};

test('a chat deleted in a look, or right behind Stop or Clear in it: what the look tried goes back before the versions go; a full disk and a held file are waited for', async t => {
  for (const word of [null, 'stop', 'clear']) { const L = tried(t); await L.look(); if (word) L.say(word); await L.chain.discard('c'); assert.deepEqual(L.files(), ['one', null, 0], String(word)); }
  const L = tried(t); await L.look(); const back = L.full(); await assert.rejects(L.chain.discard('c'), /disk is full/); assert.deepEqual(L.files(), ['tried out', 'junk', 1], 'asked again later'); back(); await L.chain.discard('c'); assert.deepEqual(L.files(), ['one', null, 0]);
  if (process.platform !== 'win32') return; const M = tried(t); await M.look('one'); const free = await hold(join(M.dir, 'a.txt')); await assert.rejects(M.chain.discard('c'), /holds/); assert.equal(M.files()[2], 1); await free(); await M.chain.discard('c'); assert.deepEqual(M.files(), ['one', null, 0]);
});

test('a chat is deleted in a look and the app ends before the going back, or before it could begin: the next start does it, then the chat goes; a goal of another chat waits for it', async t => {
  for (const how of ['waits', 'killed']) {
    const L = tried(t); await L.look(); if (how === 'waits') { L.full(); await assert.rejects(L.chain.discard('c'), /disk is full/); await L.chain.home(400); } L.dead = true; if (how === 'killed') L.chain.rows.close(); await L.close(); assert.equal(L.get('junk.txt'), 'junk'); L_free.clear();
    L.open(); assert.equal(L.chain.get('c'), null); L.chain.start(0); await until(() => !L.files()[2]); assert.deepEqual(L.files(), ['one', null, 0], how); await L.d(); assert.deepEqual([L.get('a.txt'), L.logs.filter(x => /drop/.test(x))], ['work of d', []]);
  }
});

test('a going back that nobody could do before another chat worked in the folder is void: deleting its chat, also behind the other one, a start and Clear leave that work', async t => {
  for (const both of [false, true]) {
    const L = tried(t); await L.look('one'); L.full(); L.say('clear'); await L.chain.home(400); await L.close(); L_free.clear(); renameSync(L.dir, L.dir + '-x'); L.open(); L.chain.start(0); await until(() => L.logs.some(x => /ENOENT|FOLDER|not there/.test(x))); await sleep(100); renameSync(L.dir + '-x', L.dir);      // a stick that was away at the start
    await L.d(); assert.equal(L.chain.view('d').word, 'reached'); if (both) await L.chain.discard('d'); await L.close(); L.open(); L.chain.start(0); await sleep(100); await L.chain.discard('c'); assert.deepEqual([L.get('a.txt'), L.get('new.txt'), L.files()[2]], ['work of d', 'of d', 0]);
  }
});

test('a click on a version waits for a held file: a goal of another chat begins behind it, so its work stays', { skip: process.platform !== 'win32' }, async t => {
  const L = tried(t); L.wants = { 'new.txt': 'of d' }; await L.chain.page('rights', { chatId: 'c', text: 'one', again: false }); L.say('one'); await L.go(); const free = await hold(join(L.dir, 'a.txt')); assert.equal((await L.chain.page('back', { chatId: 'c', n: 0 })).ok, false);
  L.chain.command('d', 'the goal of d', { dir: L.dir, opts }); for (let i = 0; i < 20; i++) { await L.chain.tick(); await sleep(5); } assert.match(L.chain.view('d').why, /holds a file\. Close it, then the goal goes on: a\.txt/); assert.equal(L.get('new.txt'), null);
  await free(); for (let i = 0; L.chain.get('d').state !== 'done'; i++) { assert.ok(i < 500, L.chain.view('d').why); L.clock += 16_000; await L.chain.tick(); await sleep(5); } assert.deepEqual([L.get('a.txt'), L.get('new.txt')], ['v0', 'of d']);
});

test('a chat is deleted while an older, cleared list of it still waits for a held file: its new goal ends with it and does not block the folder', { skip: process.platform !== 'win32' }, async t => {
  const L = tried(t); await L.look('one'); const free = await hold(join(L.dir, 'a.txt')); L.say('clear'); await L.chain.home(1500); await L.close(); L_free.clear(); L.open(); L.say('two'); L.chain.start(0); await until(() => /holds a file/.test(L.chain.view('c').why)); await L.chain.pause('c');
  await assert.rejects(L.chain.discard('c'), /holds a file/); assert.equal(L.chain.get('c'), null); L.chain.command('d', 'the goal of d', { dir: L.dir, opts }); for (let i = 0; i < 5; i++) { await L.chain.tick(); await sleep(5); } assert.match(L.chain.view('d').why, /holds a file.*a\.txt/); assert.equal(L.get('new.txt'), null);
  await free(); L.clock += 16_000; await L.d2(); await L.chain.discard('c'); assert.deepEqual([L.files(), L.get('new.txt')], [['work of d', null, 0], 'of d']);
});

test('the app was closed, or killed, in a look, and goals do not go on by themselves; or it was killed right behind Pause: what the look tried goes back at the start, and Resume looks anew', async t => {
  for (const how of ['closed', 'killed', 'paused']) {
    let on = true; const L = again(t, async (S, o, n) => { if (n > 1) return find(S, o); await S.write('a.txt', 'tried out'); await S.write('junk.txt', 'junk'); return new Promise(() => { L.hung = true; }); }, work, { goOn: () => on }); L.say('1. one\n2. two'); void L.go(300); await until(() => L.hung);
    if (how === 'paused') L.say('pause'); else on = false; if (how !== 'closed') L.chain.rows.close(); await L.close(); assert.equal(L.get('junk.txt'), 'junk'); L.open(); L.chain.start(0); await until(() => !L.chain.goalOf('c')); assert.deepEqual([L.get('a.txt'), L.get('junk.txt')], ['one', null]);
    assert.deepEqual([L.looks, L.run().state, L.run().why], [1, 'paused', how === 'paused' ? 'You paused it' : 'The app was closed'], how); assert.match(L.say('pause'), /Your files stay as they are/); L.say('resume'); await L.go(); assert.deepEqual([L.order, L.why(1)[1]], [['one', 'look words', 'look words', 'two', 'look words'], 'one test passes now, and a second look found nothing']);
  }
});

test('words typed while the only goal is looked at are a goal, also "edit ..."; the look does not end for them', async t => {
  let stops = 0; const L = again(t, async (S, o, n) => { if (n === 1) await new Promise(r => { L.go2 = r; }); return find(S, o); }, work, { stopGoal: async () => { stops++; } }); L.say('one'); void L.go(); await until(() => L.go2); assert.match(L.say('edit the readme'), /^Added as goal 2\./); L.go2(); await L.go(); assert.deepEqual([stops, L.order], [0, ['one', 'look words', 'edit the readme', 'look words']]);
});

test('the chat hears of a goal as it stands when it is told: taken back before he wrote or behind it, Undo, a find that was not repaired; what it knows is not said again', async t => {
  const heard = L => { const n = L.chain.news('c'); n?.told(); return n?.text ?? null; }, back = (L, n) => L.chain.page('back', { chatId: 'c', dir: L.dir, n });
  let L = again(t); L.say('one'); await L.go(); await back(L, 0); assert.equal(heard(L), 'Goal 1 taken back: one'); assert.equal(heard(L), null);
  L = again(t, async (S, o, n) => { if (n === 1) assert.equal(heard(L), 'Goal 1 reached: one (proved: one test passes now)'); return find(S, o); }); L.say('one'); await L.go(); assert.equal(heard(L), null, 'a look that found nothing is no news');
  await back(L, 0); assert.equal(heard(L), 'Goal 1 taken back: one'); await back(L, -1); await L.close(); L.open(); assert.match(heard(L), /^Goal 1 reached: one/); assert.equal(heard(L), null);
  await L.chain.clear('c'); await back(L, 0); assert.equal(heard(L), 'Goal 1 taken back: one', 'the list was removed'); await L.close(); L.open(); assert.equal(heard(L), null); await back(L, -1); assert.match(heard(L), /^Goal 1 reached: one/, 'and the app was closed'); L.say('new'); await L.go(); assert.match(heard(L), /^Goal 1 reached: new[^\n]*$/);
  L = again(t, async (S, o) => { assert.match(heard(L), /^Goal 1 reached/); return find(S, o, 'Empty is 0'); }, (S, o) => (o.goal.by === 'look' ? S.fail('same-failure') : work(S, o))); L.say('one'); await L.go(); assert.deepEqual(heard(L).split('\n').map(x => x.replace(/ \(It.*| \(The.*/, '')), ['Goal 1, please look: one (A second look found: Empty is 0)', 'Goal 2 not reached: Empty is 0']);
});

test('many goals that the chat has heard of are taken back at once: three whole lines, and one for the others', async t => {
  const L = again(t, undefined, async (S, o) => { const r = await work(S, o); L.chain.news('c')?.told(); return r; }, { without: ['again'] }); L.say('1. a\n2. b\n3. c\n4. d\n5. e'); await L.go(); L.chain.news('c')?.told(); await L.chain.page('back', { chatId: 'c', n: 0 });
  const n = L.chain.news('c'); assert.equal(n.text, 'Also taken back: goals 1, 2\nGoal 3 taken back: c\nGoal 4 taken back: d\nGoal 5 taken back: e'); L.say('f'); await L.go(); n.told(); assert.match(L.chain.news('c').text, /^Goal 6 reached: f[^\n]*$/);
});

test('what the chat has heard stays heard after a restart; a goal that Clear ended is no news; the goals stand in the order in which they ended', async t => {
  const heard = L => { const n = L.chain.news('c'); n?.told(); return n?.text.replace(/ \(.*/gm, '') ?? null; };
  let L = again(t, undefined, work, { without: ['again'] }); L.say('1. a\n2. b'); await L.go(); assert.equal(heard(L), 'Goal 1 reached: a\nGoal 2 reached: b'); for (const n of [1, 2]) { await L.close(); L.open(); assert.equal(heard(L), null, 'restart ' + n); }
  L = again(t, undefined, async (S, o) => { if (o.goal.text === 'a') return work(S, o); L.say('clear'); return { end: 'stopped' }; }, { without: ['again'] }); L.say('1. a\n2. b'); await L.go(); await until(() => !L.chain.working()); assert.equal(heard(L), 'Goal 1 reached: a');
  let ok = false; L = again(t, undefined, async (S, o) => { L.clock += 1000; return o.goal.text === 'a' && !ok ? S.fail('question', { note: 'Which colour?' }) : work(S, o); }, { without: ['again'] }); L.say('1. a\n2. b'); await L.go(); ok = true; await L.chain.page('answer', { chatId: 'c', id: L.chain.view('c').run.asks[0].id, yes: true, text: 'red' }); await L.go(); assert.equal(heard(L), 'Goal 2 reached: b\nGoal 1 reached: a');
});

test('the line for the others is told once, also when a new list begins between reading and telling', async t => {
  const L = again(t, undefined, async (S, o) => { const r = await work(S, o); L.chain.news('c')?.told(); return r; }, { without: ['again'] }); L.say('1. a\n2. b\n3. c\n4. d\n5. e'); await L.go(); L.chain.news('c')?.told(); await L.chain.page('back', { chatId: 'c', n: 0 });
  const n = L.chain.news('c'); assert.match(n.text, /^Also taken back: goals 1, 2\n/); await L.chain.clear('c'); L.say('f'); assert.deepEqual(L.run().news, n.text.split('\n'), 'the new list carries them'); n.told(); assert.deepEqual(L.run().news, []); await L.go();
});

test('a look that breaks for the second time while he pauses is over, and the bar says that the end of its session was not confirmed', async t => {
  const L = again(t, async (S, o, n) => { await S.write('junk.txt', 'x'); if (n === 2) L.say('pause'); return { end: 'broken', by: 'engine', why: 'gone', reached: true }; }); L.say('one'); await L.go(); await until(() => !L.get('junk.txt'));
  assert.deepEqual([L.looks, L.run().state, L.run().why, L.chain.isOpen('c'), L.why(1)[1]], [2, 'paused', 'You paused it, but the end of the session was not confirmed: gone', false, 'one test passes now']);
});

test('the time of a look is over and its first stop is not heard: the next step says it again', async t => {
  let stops = 0, n = 0; const L = again(t, async S => { await S.write('junk.txt', 'x'); await until(() => stops); for (; n < 50 && stops < 2; n++) { S.step(); await sleep(1); } return { end: 'stopped' }; }, work, { lookMs: 30, stopGoal: async () => { stops++; } });
  L.say('one'); const run = await L.go(); assert.ok(n < 3, n + ' steps'); assert.deepEqual([run.state, L.looks, L.get('junk.txt'), L.why(1)[1]], ['done', 1, null, 'one test passes now']);
});

test('Clear, and a new goal right behind it, while the session of a paused look or of a dropped find ends: nothing of the old run is written any more', async t => {
  for (const kind of ['look', 'find']) {
    let gone = false; const L = again(t, async (S, o, n) => { if (n > 1 || kind === 'find') return find(S, o, n === 1 && 'Empty is 0'); await S.write('junk.txt', 'x'); L.say('pause'); return { end: 'stopped' }; }, async (S, o) => { await S.write('a.txt', o.goal.text); if (o.goal.by !== 'look') return S.done(); L.chain.mode('c', 'manual'); return { end: 'stopped' }; },
      { leaveGoal: async (run, g) => { if (gone || g.by !== 'look') return; gone = true; L.say('clear'); L.say('new'); L.put('mine.txt', 'typed'); } });
    L.say('one'); await L.go(); await until(() => gone); await L.go(); await until(() => !L.chain.working() && L.run()?.state === 'done'); assert.deepEqual([L.run().list.length, L.rows().map(r => [r.text, r.word]), L.get('mine.txt'), L.get('junk.txt')], [0, [['new', 'reached']], 'typed', null], kind); assert.deepEqual(L.logs.filter(x => /TypeError|Cannot read/.test(x)), [], kind);
  }
});
