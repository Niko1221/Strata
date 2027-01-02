// A day of the person with the goals: answers, rules, second lists, clicks that are refused, new words, late answers. Real loop, rows and saves; the session is played.
import test from 'node:test';
import assert from 'node:assert/strict';
import { opts, sleep, world } from './helpers/goal-versions-rig.mjs';
import * as words from '../server/agent/goal-words.mjs';
const { answerLines, parseGoals, reread } = words;
const name = o => o.goal.text.split(/\s/)[0], page = (L, what, x) => L.chain.page(what, { chatId: 'c', ...x }), asks = L => L.chain.view('c').run.asks, answer = (L, text) => page(L, 'answer', { id: asks(L)[0].id, yes: true, text });
/** A goal that works until it is told to stop. */
const held = (t, play, more = {}) => { const h = { free: null, stops: 0 }, L = world(t, (S, o) => play(S, o, () => new Promise(r => { h.free = () => r({ end: 'stopped' }); })), { files: { 'a.txt': 'v0' }, stopGoal: async () => { h.stops++; h.free?.(); }, ...more }); return Object.assign(L, { h, works: async () => { while (!h.free) { void L.chain.tick(); await sleep(5); } } }); };

test('an answer of the person stays with its goal: in the next part, after new words, after a second question and when the goal is tried again', async t => {
  for (const second of ['steps-used', 'edit', 'question', 'again']) {
    const cards = [], L = world(t, async (S, o) => {
      const k = cards.push(o.card.before ?? ''); await S.write(`f${k}.txt`, `${k}`); if (k === 1) return S.fail('question', { note: 'Which port?' }); if (k > 2) return S.done();
      if (second === 'edit') { L.say('edit build the small server'); return { end: 'stopped' }; } return second === 'steps-used' ? S.fail('steps-used', { progress: true }) : S.fail(second === 'question' ? 'question' : 'idle', { note: 'Which colour?' });
    }, { without: new Set(['second']), settings: () => ({ dir: L.dir, opts }) });
    L.say('build the server'); await L.go(); await answer(L, 'PORT 8123'); await L.go(); if (second === 'question') { await answer(L, 'blue'); await L.go(); } if (second === 'again') { await page(L, 'again', { goal: 1 }); await L.go(); }
    assert.deepEqual(cards.map(c => c.split('PORT 8123').length - 1), [0, 1, 1], `${second}: known in each later session, said once`); assert.match(cards[2], /^You asked: Which port\?\nThe person answers: PORT 8123/); if (second === 'question') assert.match(cards[2], /You asked: Which colour\?\nThe person answers: blue/); if (second === 'steps-used') assert.match(cards[2], /A part of this goal is done/);
  }
});

test('rules of a single goal are rules for every goal: also for one that is added later', async t => {
  const rules = [], L = world(t, async (S, o) => { rules.push([o.goal.text, o.card.rules]); await S.write('a.txt', name(o)); return S.done(); }); assert.match(L.say('one page\nRules:\n- No new packages\n- keep it small'), /Rules for every goal: "No new packages \/ keep it small"/); await L.go(); L.say('two'); await L.go();
  assert.deepEqual(rules, [['one page', ['No new packages', 'keep it small']], ['two', ['No new packages', 'keep it small']]]);
  assert.deepEqual(parseGoals('one\nRule: keep it small\n\ncheck: npm test'), { goals: [{ text: 'one', check: 'npm test' }], rules: ['keep it small'], check: null }); assert.deepEqual(parseGoals('check: npm test\nRules:\n1. a\n2. b'), { goals: [{ text: 'Make this check pass: npm test', check: 'npm test' }], rules: ['a', 'b'], check: null }, 'numbered rules are no numbered goals');
  for (const t of ['rules: a.txt holds 1', 'Rules:\n- a\n- b', 'Rules of chess: explain them']) assert.deepEqual(parseGoals(t), { goals: [{ text: t, check: null }], rules: [], check: null }, 'without a goal in front it is the goal');
  assert.deepEqual(parseGoals('1. a\n2. b\nRules:\n- c\ncheck: npm test'), { goals: [{ text: 'a', check: null }, { text: 'b', check: null }], rules: ['c'], check: 'npm test' }, 'a check behind the rules is a check, no rule');
});

test('rules in new words: they stay when goals or other new words come before the goal has begun with them, and while it waits behind a repair', async t => {
  const go = async (say, want, red = false) => {
    const cards = [], L = world(t, async (S, o) => { if (red && name(o) === 'two' && !o.goal.start) { say(L); assert.equal(o.onCall('outside', { check: 'node a' }), true); return S.fail('outside'); } if (!o.goal.start) o.onCall('start', { before: null, old: o.old }); cards.push([name(o), ...o.card.rules]); await S.write('a.txt', name(o)); if (!red && S.nth === 1) { L.say('pause'); return { end: 'stopped' }; } if (name(o) === 'Make') red = false; return S.done(); }, { files: { 'a.txt': 'v0' } });
    L.say(red ? '1. one\n   check: node a\n2. two' : 'one'); await L.go(); if (L.run().state === 'paused') { say(L); if (L.run().state === 'paused') L.say('resume'); await L.go(); } assert.deepEqual(cards.slice(1), want);
  };
  await go(L => { L.say('edit one, better'); assert.match(L.say('two\nRules:\n- no b.txt'), /Rules for every goal: "no b\.txt"/); }, [['one,', 'no b.txt'], ['two', 'no b.txt']]);
  await go(L => { L.say('edit one, better\nRules:\n- no b.txt'); L.say('edit one, much better'); }, [['one,', 'no b.txt']]); await go(L => L.say('edit two, better\nRules:\n- no b.txt'), [['Make', 'no b.txt'], ['two,', 'no b.txt']], true);
});

test('the check above a list that is still red at its end gets its goal in each list of the chat, once', async t => {
  const L = world(t, async (S, o) => { await S.write('a.txt', String(S.nth)); return o.goal.by === 'check' ? S.fail('idle') : S.done({ level: { state: 'failed' } }); }, { without: new Set(['second']) }), extra = () => L.rows().filter(r => r.by === 'check').map(r => r.text);
  L.say('check: node one\n1. a\n2. b'); await L.go(); assert.deepEqual(extra(), ['Make this check pass: node one']); L.say('c'); await L.go(); assert.equal(extra().length, 1, 'a list without that check does not take it up again');
  L.say('check: node two\n1. d\n2. e'); await L.go(); assert.deepEqual(extra(), ['Make this check pass: node one', 'Make this check pass: node two']); assert.equal(L.run().state, 'done');
  let more = true; const M = world(t, async (S, o) => { if (o.goal.by === 'check' && more) { more = false; M.say('check: node two\n1. c\n2. d'); } await S.write('a.txt', String(S.nth)); return o.goal.by === 'check' ? S.fail('idle') : S.done({ level: { state: 'failed' } }); }, { without: new Set(['second']) });
  M.say('check: node one\n1. a\n2. b'); await M.go(); assert.deepEqual(M.rows().filter(r => r.by === 'check').map(r => r.text), ['Make this check pass: node one', 'Make this check pass: node two'], 'also when the second list came before the end of the first');
});

test('the red check of a list that passes again by a goal of its own gets no further goal', async t => {
  const L = world(t, async (S, o) => { await S.write('a.txt', String(S.nth)); return S.done({ level: { state: name(o) === 'c' ? 'passed' : 'failed' } }); }); L.say('check: node one\n1. a\n2. b\n3. c\n   check: node one'); await L.go(); assert.deepEqual([L.rows().map(r => r.text), L.run().red], [['a', 'b', 'c'], null]);
});

test('a click on a version that is refused changes nothing: the list goes on, and what the person did meanwhile counts', async t => {
  for (const [meanwhile, state, why] of [[null, 'working', null], ['stop', 'paused', 'You stopped it'], ['pause', 'paused', 'You paused it'], ['mode', 'paused', /Read only/]]) {
    let slow = null; const words = [], L = held(t, async (S, o, wait) => { await S.write(name(o) + '.txt', '1'); return name(o) === 'one' ? S.done() : wait(); }, { holdWords: c => words.push(c), leaveGoal: async () => {} }); L.say('1. one\n2. two'); await L.works();
    const { goTo } = L.points; L.points.goTo = async () => { await new Promise(r => { slow = r; }); throw Object.assign(new Error('A command still runs in this folder.'), { code: 'BUSY' }); }; const click = page(L, 'back', { n: 0 }); while (!slow) await sleep(5); assert.deepEqual([L.run().state, L.run().why], ['paused', 'You went to another version']);
    if (meanwhile === 'mode') L.chain.mode('c', 'plan'); else if (meanwhile) L.say(meanwhile); assert.equal(words.length, ['stop', 'pause'].includes(meanwhile) ? 1 : 0, 'words that wait behind the goals wait for the person only when he stopped them'); slow(); await assert.rejects(click, /still runs/); L.h.free = null;
    assert.equal(L.run().state, state, String(meanwhile)); if (why instanceof RegExp) assert.match(L.run().why, why); else assert.equal(L.run().why, why); if (state === 'working') while (!L.h.free) await sleep(5); else { await sleep(60); assert.equal(L.h.free, null, 'nothing begins'); } L.points.goTo = goTo;
  }
});

test('a paused list stays paused behind a refused click, and a click that is done lets the words wait', async t => {
  const words = [], L = held(t, async (S, o, wait) => { await S.write(name(o) + '.txt', '1'); return name(o) === 'one' ? S.done() : wait(); }, { holdWords: c => words.push(c) }); L.say('1. one\n2. two'); await L.works(); L.say('pause'); while (L.chain.working()) await sleep(5);
  await assert.rejects(page(L, 'back', { n: 77 }), /not kept any more/); assert.deepEqual([L.run().state, L.run().why], ['paused', 'You paused it']); L.h.free = null; L.say('resume'); await L.works(); words.length = 0; assert.equal((await page(L, 'back', { n: 0 })).ok, true); assert.deepEqual([L.run().state, L.run().why, words.length > 0], ['paused', 'You went to another version', true]);
});

test('nothing begins while a click moves the files, also not by Resume; then it goes on from the version of the click', async t => {
  let slow = null; const from = [], L = held(t, async (S, o, wait) => { from.push(o.versions.base); await S.write(name(o) + '.txt', '1'); return name(o) === 'one' || from.length > 2 ? S.done() : wait(); }); L.say('1. one\n2. two'); await L.works(); L.say('pause'); while (L.chain.working()) await sleep(5);
  const { goTo } = L.points; L.points.goTo = async (...a) => { await new Promise(r => { slow = r; }); return goTo(...a); }; const click = page(L, 'back', { n: 0 }); while (!slow) await sleep(5); L.say('resume'); await sleep(60); assert.equal(from.length, 2, 'no session on files that still move'); slow(); await click; await L.go(); assert.deepEqual([from.at(-1), L.run().state], [0, 'done'], 'Resume counts when they have moved');
  slow = null; const first = page(L, 'back', { n: 0 }); while (!slow) await sleep(5); L.points.goTo = goTo; const second = assert.rejects(page(L, 'back', { n: 0 }), /changed in the meantime/); await sleep(150); assert.notEqual(L.run().base, 0, 'the second click waits for the first'); slow(); await first; await second; assert.deepEqual([L.run().base, L.run().beforeAt, L.get('two.txt')], [0, 2, null], 'its page saw another version');
});

test('the goals are cleared while a click waits for the end of the session: no file goes back', async t => {
  let end = null; const L = world(t, async (S, o) => { await S.write('a.txt', name(o)); return name(o) === 'one' ? S.done() : new Promise(r => { end = () => r({ end: 'stopped' }); }); }, { files: { 'a.txt': 'v0' } }); L.say('1. one\n2. two'); while (!end) { void L.chain.tick(); await sleep(5); }
  const click = page(L, 'back', { n: 0 }); await sleep(20); L.say('clear'); end(); await assert.rejects(click, /These goals were cleared/); assert.equal(L.get('a.txt'), 'two');
});

test('the pencil saves each goal whose own words read like a list, a rule or a check; a new check line counts', async t => {
  for (const text of ['Build the form\n   1. a name field\n   2. an email field', 'Build the form\n   a) a name field\n   b) an email field', 'Build the form\n   Rules: at most 40 letters\n   Names are needed', 'Build the form\n   check: node a.mjs\n   check: node b.mjs', 'Build the form\n   - [x] a name field\n   - [ ] an email field\n   - [ ] a button']) {
    const L = world(t, async S => S.done()); L.say(`1. ${text}\n2. Write a test`); const { objective } = L.chain.view('c'), was = L.run().list[0].check, better = objective.replace('Build', 'Make'); await L.chain.edit('c', better); assert.deepEqual([L.run().list[0].text, L.run().list[0].check, L.run().rules], [better, was, []]);
    L.say(`edit ${better}\ncheck: node own.mjs`); assert.deepEqual([L.run().list[0].text, L.run().list[0].check], [better, 'node own.mjs']); L.say(`edit ${better}\ncheck: none`); assert.deepEqual([L.run().list[0].text, L.run().list[0].check], [better, null]); await L.go();
  }
  const L = world(t, async S => S.done()); L.say('plain'); assert.throws(() => L.say('edit 1. a\n2. b'), /several goals/, 'words that were one goal and are several now'); await L.go(); assert.deepEqual(reread('new\nRules: x', 'old').rules, ['x']);
});

test('"check: none" in new words takes a wrong check away', async t => {
  const checks = [], L = world(t, async (S, o) => { checks.push(o.goal.check); await S.write('a.txt', '1'); return S.done(); }); L.say('fix it\ncheck: node tset.mjs'); assert.equal(L.say('edit fix it\ncheck: none'), 'Changed.'); await L.go(); assert.deepEqual(checks, [null]);
  L.say('next\ncheck: node a.mjs'); L.say('edit next, please'); await L.go(); assert.equal(checks[1], 'node a.mjs', 'without a word about it the check stays'); assert.match(answerLines(parseGoals('fix it\ncheck: none')).map(l => l.text).join(' '), /No check\./);
});

test('a goal of an older list that goes on after a late answer counts in the bar', async t => {
  let asked = 0; const L = world(t, async (S, o) => { await S.write(name(o) + '.txt', '1'); return name(o) === 'green' ? S.done() : asked++ ? S.fail('idle') : S.fail('question', { note: 'Which blue?' }); }, { without: new Set(['second']) });
  L.say('blue'); await L.go(); L.say('green'); await L.go(); assert.deepEqual([L.chain.view('c').word, L.chain.view('c').run.ends], ['reached', { proved: 1 }]); await answer(L, 'navy'); await L.go(); const v = L.chain.view('c'); assert.deepEqual([v.word, v.objective, v.run.ends], ['not reached', 'blue', { 'not reached': 1, proved: 1 }]);
});

test('behind a repair of the app: the number of an added goal is the one it gets, and "stop after this goal" waits for that goal', async t => {
  let red = false; const ran = [], L = world(t, async (S, o) => {
    if (name(o) === 'two' && red && !o.goal.start) { L.say('stop after this goal'); if (o.onCall('outside', { check: 'node a' })) return S.fail('outside'); } if (!o.goal.start) o.onCall('start', { before: null, old: o.old });
    ran.push(name(o)); if (o.goal.by === 'repair') { red = false; assert.match(L.say('four'), /^Added as goal 5\./); } await S.write(name(o) + '.txt', '1'); if (name(o) === 'one') red = true; return S.done(); });
  L.say('1. one\n   check: node a\n2. two\n3. three'); L.clock += 1; await L.go(); assert.deepEqual([ran, L.run().state, L.run().why], [['one', 'Make', 'two'], 'paused', 'You wanted it to stop after that goal']); L.say('resume'); await L.go(); assert.deepEqual(ran.slice(3), ['three', 'four']); assert.deepEqual(L.rows().map(r => [r.seq, r.text]).at(-1), [5, 'four']); assert.equal(L.run().state, 'done');
});

test('"stop after this goal" that comes while the end of that goal is being saved counts: the next one does not begin, and nothing is looked for', async t => {
  for (const [text, looks] of [['1. one\n2. two', false], ['one', true]]) {
    const ran = [], L = world(t, async (S, o) => { ran.push(o.look ? 'look' : name(o)); if (o.look) return S.fail('idle'); await S.write(name(o) + '.txt', '1'); return S.done(); }, { settings: () => ({ dir: L.dir, opts }) }), { reach } = L.points;
    L.points.reach = async (...a) => { if (ran.length === 1) L.say('stop after this goal'); return reach(...a); }; if (looks) await page(L, 'rights', { text, seek: 'look' }); L.say(text); assert.equal(L.run().seek ?? null, looks ? 'look' : null); await L.go(); assert.deepEqual([ran, L.run().state, L.run().why, L.run().seek ?? null], [['one'], looks ? 'done' : 'paused', looks ? null : 'You wanted it to stop after that goal', null]);
  }
});

test('/goal resume takes "stop after this goal" back: also while that goal still works', async t => {
  const L = held(t, async (S, o, wait) => { await S.write(name(o) + '.txt', '1'); return S.nth === 1 ? wait() : S.done(); }); L.say('1. one\n2. two'); await L.works(); L.say('stop after this goal'); assert.equal(L.chain.view('c').why, 'It stops after this goal'); L.say('pause'); while (L.chain.working()) await sleep(5); L.say('resume'); await L.go(); assert.deepEqual([L.run().state, L.rows().length], ['done', 2]);
});

test('after an Undo the goal in work goes on with the start and the part that it had; when it has begun anew, there is none any more', async t => {
  const seen = [], L = held(t, async (S, o, wait) => { if (!o.goal.start) o.onCall('start', { before: { state: 'failed', first: `start ${S.nth}` }, old: [] }); seen.push([name(o), o.goal.part, o.goal.from, o.goal.start.before.first]); await S.write('a.txt', `${name(o)} ${S.nth}`); if (S.nth === 2) return S.fail('steps-used', { progress: true }); return S.nth === 3 || S.nth === 4 ? wait() : S.done(); });
  L.say('1. one\n2. two'); await L.works(); await page(L, 'back', { n: 1 }); await page(L, 'back', { n: -1 }); L.h.free = null; L.say('resume'); await L.works(); await page(L, 'back', { n: 1 }); L.say('resume'); await L.go(); assert.deepEqual(seen.slice(1), [['two', 1, 1, 'start 2'], ['two', 2, 1, 'start 2'], ['two', 2, 1, 'start 2'], ['two', 2, 1, 'start 5']], 'as it was, then anew at the version'); await assert.rejects(page(L, 'back', { n: -1 }), /nothing to undo/);
});
