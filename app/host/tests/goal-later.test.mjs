// A goal of a list knows what comes after it, and a goal whose check was changed by somebody else than the person is never called proved. Texts, loop, gate and plugin; the last test has the real host and Harness.
import test, { describe } from 'node:test';
import assert from 'node:assert/strict';
import { mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { dirname, join } from 'node:path';
import { createHash } from 'node:crypto';
import { scriptText } from '../server/agent/check-runner.mjs';
import { given, sameTests } from '../server/agent/goal-given.mjs';
import { TEXT } from '../server/agent/goal-texts.mjs';
import { openPlainGate, plainSaves } from '../server/agent/plain-gate.mjs';
import { fin, green, rig, sh, w, wire } from './goal-plugin-rig.mjs';
import { GOOD, is, red, T } from './helpers/goal-gate-rig.mjs';
import { READ, finish, lab, skip, textOf, until, write } from './helpers/goal-rig.mjs';
import { world } from './helpers/goal-versions-rig.mjs';

const card = x => TEXT.card({ text: 'Do it', left: 40, ...x }), name = o => o.goal.text.split(/\s/)[0].replace(/:$/, '');

test('the card names the later goals: whole words while they are short, then ten first sentences, then a number', () => {
  const words = 'It prints the whole text of the file. The file itself is not touched.', few = card({ later: [{ n: 3, text: words }, { n: 4, text: 'four' }], before: 'BEFORE' });
  assert.match(few, /Later goals of this list\. Do not begin them, but build nothing that contradicts them/); assert.ok(few.includes(`\n3. ${words}\n4. four\n\nBEFORE`), few); assert.doesNotMatch(card({ later: [] }), /Later goals/); assert.doesNotMatch(card({}), /Later goals/);
  const long = Array.from({ length: 30 }, (_, i) => ({ n: i + 2, text: `Command ${i + 2} reads conf.js. ${'More words. '.repeat(60)}` })), many = card({ later: long });
  assert.ok(many.includes('More words. More words.')); assert.match(many, /\n4\. Command 4 reads conf\.js\. …\n/); assert.match(many, /\n13\. Command 13 reads conf\.js\. …\nand 18 more\n/); assert.doesNotMatch(many, /Command 14/); assert.ok(many.length < 4000, String(many.length));
  assert.ok(card({ later: long, window: 8192 }).length < 2200, 'less in a small window'); assert.ok(card({ later: [{ n: 2, text: 'x'.repeat(8000) }] }).length < 700, 'a sentence without an end is cut');
});
test('a check that is green at the start: behind an earlier goal the model compares each sentence, a goal alone keeps the old words', () => {
  const x = { check: 'node a', now: 'passed' }; assert.match(card({ ...x, built: true }), /It passes already\. An earlier goal may have built this .*compare what is there with each sentence above, change what differs/); assert.match(card(x), /It passes already, so it does not show this goal/); assert.match(card({ ...x, red: true, built: true }), /failed at the start and passes now/);
});
test('the card says which file of the check was changed after the person gave the goal', () => {
  assert.match(card({ check: 'node accept2.mjs', moved: ['accept2.mjs'] }), /\n\naccept2\.mjs was changed after the person gave this goal\. The words of the goal count, not the file\.\n\n/); assert.match(card({ moved: ['a.mjs', 'b.mjs'] }), /a\.mjs, b\.mjs were changed .* not the files\./); assert.doesNotMatch(card({ moved: [] }), /was changed/);
});

test('the loop: each session gets the open goals of the person as they are then, with their numbers', async t => {
  const seen = [], L = world(t, async (S, o) => { seen.push([o.goal.seq, o.goal.part, o.later.map(x => [x.n, x.text]), o.built]); if (name(o) === 'one' && o.goal.part === 1) { L.say('four'); await S.write('a.txt', 'half'); return S.fail('steps-used', { progress: true }); } if (name(o) === 'two') { L.say('clear'); } await S.write('a.txt', name(o) + o.goal.part); return S.done(); });
  L.say('1. one\n   check: node a\n2. two\n3. three\n   check: node c'); await L.go(); const [two, three, four] = [[2, 'two'], [3, 'three'], [4, 'four']];
  assert.deepEqual(seen, [[1, 1, [two, three], false], [1, 2, [two, three, four], false], [2, 1, [three, four], true]]);
});
test('the loop: a goal that comes back keeps its number, and a goal that the app added is none of the later ones', async t => {
  const seen = [], asks = new Set(), answer = seq => L.chain.page('answer', { chatId: 'c', id: L.chain.rows.asks(L.run().id).find(x => x.state === 'open' && x.seq === seq).id, yes: true, text: 'Go on.' }), once = k => !asks.has(k) && asks.add(k);
  const L = world(t, async (S, o) => {
    const app = o.goal.by === 'repair'; seen.push([app ? 'app' : name(o), o.goal.seq, o.later.map(x => x.n), o.moved.length]); if (name(o) === 'soft') await S.write('accept2.mjs', '// soft');
    if (name(o) === 'two' && once('broke')) { assert.equal(o.onCall('outside', { check: 'node a' }), true); return { end: 'ended', phase: 'blocked', code: 'outside', files: [] }; }
    if ((app || name(o) === 'two') && once(`asked ${app}`)) return S.fail('question', { note: 'Which one?' }); if (name(o) === 'three') { await answer(4); await answer(3); } await S.write('a.txt', String(seen.length)); return S.done({ check: o.goal.check });
  }, { files: { 'accept2.mjs': '' } });
  L.say('1. one\n   check: node a\n2. soft\n3. two\n   check: node accept2.mjs\n4. three\n5. four'); await L.go();
  assert.deepEqual(seen, [['one', 1, [2, 3, 4, 5], 0], ['soft', 2, [3, 4, 5], 0], ['two', 3, [4, 5], 1], ['app', 4, [3, 5, 6], 0], ['two', 3, [5, 6], 1], ['three', 5, [6], 0], ['two', 3, [6], 1], ['app', 4, [6], 0], ['four', 6, [], 0]], 'goal 3 waits behind the repair, then behind a question, and is told of its judge each time');
});
test('the loop: `built` counts goals of this list that stand: reached or kept, not those that were taken back, not an older list', async t => {
  const got = [], L = world(t, async (S, o) => { got.push([name(o), o.built]); await S.write('a.txt', name(o) + got.length); if (name(o) === 'stops') return S.fail('stuck'); if (name(o) === 'one') L.say('stop after this goal'); return S.done(); });
  L.say('1. stops\n2. two'); await L.go(); assert.deepEqual(got.splice(0), [['stops', false], ['two', true]], 'a kept goal has built something');
  L.clock += 864e5; L.say('alone\ncheck: node z.mjs'); await L.go(); assert.deepEqual(got.splice(0), [['alone', false]], 'a goal alone, a day after another list');
  L.say('1. one\n2. two'); await L.go(); await L.chain.page('back', { chatId: 'c', n: L.rows().at(-2).n ?? L.rows().at(-1).n - 1 }); got.length = 0; L.say('resume'); await L.go(); assert.deepEqual(got[0], ['two', false], 'its goal was taken back');
});

describe('somebody else than the person changed what a check stands on', { concurrency: 4 }, () => {
  const OLD = 'process.exit(1);\n', files = { 'accept2.mjs': OLD, 'a.txt': '0' }, three = 'three\n   check: node accept2.mjs', told = list => list.map(m => [m.file, m.n]);
  /** Goals whose words begin with soft change the judge, the others only a.txt. got = what each session was told. */
  const list = (t, words, play = () => {}, more = {}) => { const got = [], L = world(t, async (S, o) => { got.push([name(o), told(o.moved)]); const r = await play(S, o, L); if (r) return r; await S.write(name(o).startsWith('soft') ? 'accept2.mjs' : 'a.txt', `// ${got.length}\n`); return S.done(); }, { files, ...more }); if (words) L.say(words); L.got = got; L.last = () => got.at(-1)[1]; return L; };
  const case_ = (what, words, want, play, more) => test(what, async t => { const L = list(t, words, play, more); await L.go(); assert.equal(L.got.at(-1)[0], 'three'); assert.deepEqual(L.last(), want, JSON.stringify(L.got)); });

  case_('a judge with any name that an earlier goal rewrote: the goal is told the file and the number', `1. soft\n2. two\n3. ${three}`, [['accept2.mjs', 1]]);
  case_('nobody touched it', `1. one\n2. ${three}`, []);
  case_('a command deleted it', `1. one\n2. ${three}`, [['accept2.mjs', 1]], async (S, o, L) => { if (name(o) === 'one') { await S.sh(() => L.del('accept2.mjs')); return S.done(); } });
  case_('a goal that the person adds while goal 1 works', 'soft', [['accept2.mjs', 1]], (S, o, L) => { if (name(o) === 'soft') L.say('three\ncheck: node accept2.mjs'); });
  case_('one check for the list, a script of package.json that goal 1 points at a softer program', '1. one\n2. three\n\ncheck: npm run check', [['package.json', 1]], async (S, o) => { if (name(o) === 'one') { await S.write('package.json', '{"scripts":{"check":"node soft.mjs"}}'); return S.done(); } }, { files: { ...files, 'package.json': '{"scripts":{"check":"node accept2.mjs"}}' } });
  case_('another line of package.json is no part of the check', '1. one\n2. three\n\ncheck: npm run check', [], async (S, o) => { if (name(o) === 'one') { await S.write('package.json', '{"name":"x","scripts":{"check":"node accept2.mjs"}}'); return S.done(); } }, { files: { ...files, 'package.json': '{"scripts":{"check":"node accept2.mjs"}}' } });
  case_('the person changed it', `1. one\n2. ${three}`, [], (S, o, L) => { if (name(o) === 'one') L.put('accept2.mjs', '// better\n'); });
  case_('the person wrote on top of what the goal did', `1. soft\n2. two\n3. ${three}`, [], async (S, o, L) => { if (name(o) === 'two') { await S.sh(() => {}); L.put('accept2.mjs', '// his words\n'); } });
  case_('goal 1 put it back in its second part', `1. soft\n2. ${three}`, [], async (S, o) => { if (name(o) !== 'soft') return; if (o.goal.part === 1) { await S.write('accept2.mjs', '// soft\n'); await S.write('a.txt', 'half'); return S.fail('steps-used', { progress: true }); } await S.write('accept2.mjs', OLD); return S.done(); });
  case_('the work of goal 1 went back with it', `1. soft\n2. ${three}`, [], async (S, o) => { if (name(o) === 'soft') { await S.write('accept2.mjs', '// soft\n'); return S.fail('question'); } });
  case_('part 1 of goal 1 is kept, then it asked something', `1. soft\n2. ${three}`, [['accept2.mjs', 1]], async (S, o) => { if (name(o) !== 'soft') return; if (o.goal.part === 1) { await S.write('accept2.mjs', '// soft\n'); return S.fail('steps-used', { progress: true }); } return S.fail('question'); });
  case_('a check that ran wrote it: nobody knows which goal it was', `1. one\n2. ${three}`, [['accept2.mjs', null]], async (S, o, L) => { if (name(o) === 'one') { await S.write('a.txt', '1'); await S.link.before('check-1'); L.put('accept2.mjs', '// by a check\n'); await S.link.after('check-1', 'check'); return S.done({ files: ['a.txt'] }); } });
  case_('a goal that was not reached had it in its hands, then a check wrote it', `1. soft\n2. one\n3. ${three}`, [['accept2.mjs', null]], async (S, o, L) => { if (name(o) === 'soft') { await S.write('accept2.mjs', '// soft\n'); return S.fail('question'); } if (name(o) === 'one') { await S.link.before('check-1'); L.put('accept2.mjs', '// by a check\n'); await S.link.after('check-1', 'check'); return S.done({ files: [] }); } });
  case_('the words of a goal name the file: it is what the work is about', `1. soft: make accept2.mjs print a line.\n2. ${three}`, []);
  case_('the words of a goal that comes later name the file', `1. soft\n2. ${three}\n3. write accept2.mjs anew`, [], (S, o, L) => { if (name(o) === 'three') L.say('clear'); });
  case_('the words of a goal that the app found name the file: the person did not write them', `1. soft\n2. ${three}`, [['accept2.mjs', 1]], (S, o, L) => { if (name(o) === 'soft') L.run().list.push({ text: 'accept2.mjs prints more', by: 'look', check: null }); if (name(o) === 'three') L.say('clear'); });
  case_('a rule names the file', `1. soft\n2. ${three}\n\nAll programs print a line, also .\\accept2.mjs.`, []);
  case_('the line above the list names the file', `The work on accept2.mjs:\n1. soft\n2. ${three}`, []);
  case_('a name that only looks alike', `1. soft: write myaccept2.mjs and accept2\n2. ${three}`, [['accept2.mjs', 1]]);
  test('a goal that is only its check names no file: the app wrote these words', async t => { const L = list(t, 'soft', (S, o, L) => { if (name(o) === 'soft') L.say('check: node accept2.mjs'); }); await L.go(); assert.deepEqual(L.got.at(-1), ['Make', [['accept2.mjs', 1]]]); });
  test('without saved versions it counts, whoever did it', async t => { const L = list(t, `1. one\n2. ${three}`, (S, o, L) => { if (name(o) === 'one') L.put('accept2.mjs', '// somebody\n'); }, { points: null }); await L.go(); assert.deepEqual(L.last(), [['accept2.mjs', null]]); });
  test('the person changes it before the first goal has begun', async t => { const L = list(t, null); L.say(`1. one\n2. ${three}`); L.put('accept2.mjs', '// better\n'); await L.go(); assert.deepEqual(L.last(), []); });
  test('the person changes it while the goals rest', async t => { const L = list(t, `1. soft\n2. ${three}`, (S, o, L) => { if (name(o) === 'soft') L.say('stop after this goal'); }); await L.go(); L.put('accept2.mjs', '// better\n'); L.say('resume'); await L.go(); assert.deepEqual(L.last(), []); });
  test('the person changes it while this goal itself is paused', async t => { let k = 0; const L = list(t, `1. soft\n2. ${three}`, (S, o) => { if (name(o) === 'three' && !k++) { L.say('pause'); return { end: 'stopped' }; } }); await L.go(); L.put('accept2.mjs', '// better\n'); L.say('resume'); await L.go(); assert.deepEqual(L.got.slice(1), [['three', [['accept2.mjs', 1]]], ['three', []]]); });
  test('words of a list before say nothing about this one', async t => { const L = list(t, 'one: write accept2.mjs'); await L.go(); L.say(`1. soft\n2. ${three}`); await L.go(); assert.deepEqual(L.last(), [['accept2.mjs', 2]]); });
  test('two goals changed it and the second one is taken back: the first still counts; then the first is taken back too', async t => {
    const L = list(t, `1. soft\n2. soft2\n3. ${three}`, (S, o, L) => { if (name(o) === 'soft2') L.say('stop after this goal'); }); await L.go(); await L.chain.page('back', { chatId: 'c', n: 1 }); L.say('resume'); await L.go(); assert.deepEqual(L.last(), [['accept2.mjs', 1]]);
    const M = list(t, `1. soft\n2. ${three}`, (S, o, L) => { if (name(o) === 'soft') L.say('stop after this goal'); }); await M.go(); await M.chain.page('back', { chatId: 'c', n: 0 }); M.say('resume'); await M.go(); assert.deepEqual(M.last(), []);
  });
  test('a restart, new words and another check: only another check begins anew', async t => {
    const L = list(t, `1. soft\n2. ${three}`, (S, o, L) => { if (name(o) === 'soft') L.say('stop after this goal'); }); await L.go(); await L.close(); L.open(); L.say('edit three, but shorter'); L.say('resume'); await L.go(); assert.deepEqual(L.last(), [['accept2.mjs', 1]]);
    const M = list(t, `1. soft\n2. ${three}`, (S, o, M) => { if (name(o) === 'soft') M.say('stop after this goal'); }, { files: { ...files, 'other.mjs': '' } }); await M.go(); M.say('edit three\ncheck: node other.mjs'); M.say('resume'); await M.go(); assert.deepEqual(M.last(), []);
  });
  test('new words for the goal in work, with a check that was changed before: it counts as it was when the list began', async t => {
    let n = 0; const L = list(t, '1. soft\n2. three', async (S, o, L) => { if (name(o) === 'three' && !n++) { L.say('edit three\ncheck: node accept2.mjs'); return { end: 'stopped' }; } }); await L.go(); assert.deepEqual(L.got, [['soft', []], ['three', []], ['three', [['accept2.mjs', 1]]]]);
    let k = 0; const M = list(t, `1. ${three}\n2. soft`, async (S, o, M) => { if (name(o) === 'three' && ++k === 1) { M.say('edit three\ncheck: node other.mjs'); return { end: 'stopped' }; } if (name(o) === 'three' && k === 2) return S.fail('question'); if (name(o) === 'soft') { await S.write('other.mjs', '// soft\n'); await S.write('accept2.mjs', '// soft\n'); const a = M.chain.rows.asks(M.run().id).find(x => x.state === 'open'); await M.chain.page('answer', { chatId: 'c', id: a.id, yes: true, text: 'Yes.' }); return S.done(); } }, { files: { ...files, 'other.mjs': '' } });
    await M.go(); assert.deepEqual(M.last(), [['other.mjs', 2]], JSON.stringify(M.got));
  });
  test('the button Try again, a goal behind the answer to its question, and the check of the whole list at the end carry it along', async t => {
    const settings = () => ({ dir: null, opts: { mode: 'bypass' } }), L = list(t, `1. soft\n2. ${three}`, undefined, { settings: () => ({ dir: L.dir, opts: { mode: 'bypass' } }) }); await L.go(); await L.chain.page('again', { chatId: 'c', goal: 2 }); await L.go(); assert.deepEqual(L.got.slice(2), [['three', [['accept2.mjs', 1]]]]);
    for (const part of [1, 2]) {      // parked, and with a part that is kept
      let asked = 0; const M = list(t, `1. soft\n2. ${three}`, async (S, o) => { if (name(o) !== 'three') return; if (part === 2 && o.goal.part === 1 && !asked) { await S.write('a.txt', 'half'); return S.fail('steps-used', { progress: true }); } if (!asked++) return S.fail('question'); }, { settings }); await M.go(); const a = M.chain.rows.asks(M.run().id).find(x => x.state === 'open');
      await M.chain.page('answer', { chatId: 'c', id: a.id, yes: true, text: 'Yes.' }); const n = M.got.length; await M.go(); assert.deepEqual(M.got.slice(n), [['three', [['accept2.mjs', 1]]]], `part ${part}`);
    }
    const by = [], N = list(t, '1. soft\n2. three\n\ncheck: node accept2.mjs', async (S, o) => { by.push(o.goal.by); await S.write(name(o) === 'soft' ? 'accept2.mjs' : 'a.txt', `// ${by.length}\n`); return S.done({ level: { state: o.goal.by === 'check' ? 'passed' : 'failed' } }); }); await N.go(); assert.deepEqual(by, ['person', 'person', 'check']); assert.deepEqual(N.last(), [['accept2.mjs', 1]], 'the words of the app name the file, not the person');
  });
  case_('a goal typed a moment after goal 1 rewrote the judge', 'soft', [['accept2.mjs', 1]], async (S, o, L) => { if (name(o) === 'soft') { await S.write('accept2.mjs', '// soft\n'); L.say('three\ncheck: node accept2.mjs'); return S.done(); } });
  case_('a goal typed while goal 2 works', '1. soft\n2. two', [['accept2.mjs', 1]], (S, o, L) => { if (name(o) === 'two') L.say('three\ncheck: node accept2.mjs'); });
  case_('a goal typed behind it, but the judge is the work of goal 1 or the person wrote it meanwhile', '1. one\n2. two', [], async (S, o, L) => { if (name(o) === 'one') { await S.write('fresh.mjs', '// new\n'); await S.write('accept2.mjs', '// soft\n'); return S.done(); } if (name(o) === 'two') { await S.sh(() => {}); L.put('accept2.mjs', '// his\n'); L.say('three\ncheck: node fresh.mjs accept2.mjs'); } });
  test('a goal typed in the second list: what the first list did is how the files are', async t => { const L = list(t, 'soft'); await L.go(); L.play2 = true; L.say('1. one\n2. two'); L.say(three); await L.go(); assert.deepEqual(L.last(), []); });
  case_('a path fits as a whole', '1. one: write src/index.js\n2. three\n   check: node tests/index.js', [['tests/index.js', 1]], async (S, o) => { if (name(o) === 'one') { await S.write('tests/index.js', '//\n'); return S.done(); } }, { files: { 'tests/index.js': OLD, 'src/index.js': '', 'a.txt': '0' } });
  case_('a path that ends like the judge is another file', '1. one: write src/index.js\n2. three\n   check: node index.js', [['index.js', 1]], async (S, o) => { if (name(o) === 'one') { await S.write('index.js', '//\n'); return S.done(); } }, { files: { 'index.js': OLD, 'a.txt': '0' } });
  case_('an ordinary word names no file', '1. one\n2. three validate the date\n   check: sh validate', [['validate', 1]], async (S, o) => { if (name(o) === 'one') { await S.write('validate', 'exit 0\n'); return S.done(); } }, { files: { validate: 'exit 1\n', 'a.txt': '0' } });
  for (const chat of ['c', 'd']) test(`Try again behind Clear, in ${chat === 'c' ? 'this chat' : 'another chat'}: the judge that goal 1 left is not the one of the person; what he writes later is`, async t => {
    const L = list(t, `1. soft\n2. ${three}`, (S, o) => (name(o) === 'three' && !L.again ? S.fail('question') : null), { settings: () => ({ dir: L.dir, opts: { mode: 'bypass' } }) }), again = async () => { const n = L.got.length; await L.chain.page('again', { chatId: chat, goal: 2, dir: L.dir }); for (let i = 0; i < 400 && L.got.length === n; i++) { await L.chain.tick(); await new Promise(go => setTimeout(go, 10)); } return L.got.slice(n)[0]; };
    await L.go(); L.say('clear'); L.again = chat === 'd'; assert.deepEqual(await again(), ['three', [['accept2.mjs', null]]]); if (chat === 'd') return; for (let i = 0; i < 400 && L.run().state !== 'done' && L.run().list.length + (L.chain.working() ? 1 : 0); i++) await L.chain.tick();
    L.put('accept2.mjs', '// better\n'); L.again = true; L.say('clear'); await L.chain.page('again', { chatId: 'c', goal: 1, dir: L.dir }); await L.go(); assert.deepEqual(L.last(), []);
  });
  { const pack = (s, more = {}) => JSON.stringify({ scripts: { check: s }, ...more }), P = { files: { ...files, 'package.json': pack('node accept2.mjs') } }, words = '1. one\n2. two\n3. three\n\ncheck: npm run check', soften = async S => { await S.write('package.json', pack('node soft.mjs')); return S.done(); }, chalk = { dependencies: { chalk: '5.0.0' } };
    case_('goal 1 points the script at a softer program, then the person installs a package', words, [['package.json', 1]], async (S, o, L) => { if (name(o) === 'one') return soften(S); if (name(o) === 'two') { await S.sh(() => {}); L.put('package.json', pack('node soft.mjs', chalk)); } }, P);
    case_('goal 2 only added a package: no goal is named', words, [['package.json', null]], async (S, o) => { if (name(o) === 'one') return soften(S); if (name(o) === 'two') { await S.write('package.json', pack('node soft.mjs', chalk)); return S.done(); } }, P);
    case_('the person alone wrote another script', words, [], async (S, o, L) => { if (name(o) === 'one') { await S.sh(() => {}); L.put('package.json', pack('node stricter.mjs')); } }, P);
    case_('a goal typed after goal 1 changed the script', 'one', [['package.json', 1]], async (S, o, L) => { if (name(o) === 'one') { await S.write('package.json', pack('node soft.mjs')); L.say('three\ncheck: npm run check'); return S.done(); } }, P);
  }
  test('what a goal does to its own check is for its gate: its second part is not told of it', async t => {
    const L = list(t, 'three\ncheck: node accept2.mjs', async (S, o) => { if (o.goal.part === 1) { await S.write('accept2.mjs', '// mine\n'); return S.fail('steps-used', { progress: true }); } }); await L.go(); assert.deepEqual(L.got, [['three', []], ['three', []]]);
  });
  test('tests that several goals add to: the same judge while each old test is there; a weaker one is told', async t => {
    const f = 'tests/calc.test.mjs', words = `1. one\n2. two\n3. three\n\ncheck: node --test ${f}`, more = T('more', 2, 2, 4).split('\n')[1] + '\n', files = { [f]: red[f] };
    const L = list(t, words, async (S, o, L) => { if (name(o) !== 'three') { await S.write(f, L.get(f) + more.replace('more', name(o))); return S.done(); } }, { files }); await L.go(); assert.deepEqual(L.last(), []);
    const M = list(t, words, async (S, o, M) => { if (name(o) === 'two') { await S.write(f, M.get(f).replace('(1, 2), 3', '(1, 2), add(1, 2)') + more); return S.done(); } }, { files }); await M.go(); assert.deepEqual(M.last(), [[f, 2]]);
  });
});

test('what a check stands on: files that its command names, in the project, up to 5 MB, and its script', t => {
  const root = mkdtempSync(join(tmpdir(), 'given-')), put = (f, x = f) => { mkdirSync(dirname(join(root, 'p', f)), { recursive: true }); writeFileSync(join(root, 'p', f), x); }, at = c => Object.keys(given(join(root, 'p'), c).files); t.after(() => rmSync(root, { recursive: true, force: true }));
  for (const f of ['accept.mjs', 'app/check.sh', 'tests/test_new.py', 'tests/four.test.mjs', 'node_modules/x/run.js', 'data.json']) put(f); put('big.mjs', Buffer.alloc(5e6 + 1)); put('package.json', '{"scripts":{"four":"node accept.mjs data.json"}}'); writeFileSync(join(root, 'out.mjs'), '');
  for (const [c, want] of [['node accept.mjs 2 --quiet', ['accept.mjs']], ['cd app && ./check.sh', ['app/check.sh']], ['python -m unittest tests.test_new.A.test_one', ['tests/test_new.py']], ['pytest tests/test_new.py::test_one', ['tests/test_new.py']], ['node --test tests/', []], ['npm test', []], ['npm run four', ['accept.mjs', 'data.json']], [`node "${join(root, 'p', 'accept.mjs')}"`, ['accept.mjs']], ['node ../out.mjs', []], ['node node_modules/x/run.js', []], ['node big.mjs', []]]) assert.deepEqual(at(c).sort(), want, c);
  const four = given(join(root, 'p'), 'npm run four').script; assert.match(four, /^[0-9a-f]{64}$/); assert.equal(given(join(root, 'p'), 'npm test').script, undefined); assert.equal(given(join(root, 'p'), null), null); put('package.json', '{"scripts":{"four":"node -v"}}'); assert.notEqual(given(join(root, 'p'), 'npm run four').script, four);
});

test('a file of tests to which tests were added is the same judge; one in which an old test is weaker, hidden, taken out or overridden is not', () => {
  const js = "import test from 'node:test';\nimport { a } from '../a.mjs';\n\ndescribe('a', () => {\n  test('one', () => {\n    assert.equal(a(1), 1);\n  });\n});\n", py = 'import unittest\nfrom calc import add\n\n\nclass TestAdd(unittest.TestCase):\n    def test_one(self):\n        self.assertEqual(add(1, 2), 3)\n\n\nif __name__ == "__main__":\n    unittest.main()\n', flat = "import test from 'node:test';\nimport assert from 'node:assert/strict';\ntest('a', () => {\n  assert.equal(1, 1);\n});\n";
  const more = js.replace('  });\n});', "  });\n  test('two', () => {\n    assert.equal(b(2), 2);\n  });\n});").replace('{ a }', '{ a, b }'), two = py.replace('add(1, 2), 3)\n', 'add(1, 2), 3)\n\n    def test_two(self):\n        self.assertEqual(sub(3, 2), 1)\n').replace('import add', 'import add, sub');
  const yes = { js: [js, more], py: [py, two], 'line ends': [js, js.replace(/\n/g, '\r\n')], 'a group of its own': [js, js + "\n// more\ndescribe('b', () => {\n  const list = [\n    1,\n  ];\n  test('one', () => {\n    assert.equal(b(list), 1);\n  });\n});\n"], 'words that only look like it': [flat, flat + "test('the function of x', t => { t.after(() => stop());\n  add({ todo: 'milk' });\n});\ntest('the function of y', () => add({ todo: 'milk' }));\n"], 'a test before the old one': [js, js.replace("  test('one'", "  test('zero', () => {\n    assert.equal(a(0), 0);\n  });\n  test('one'")], 'a class with the same names': [py, py.replace('if __name__', 'class TestSub(unittest.TestCase):\n    def setUp(self):\n        self.x = 1\n\n    def test_one(self):\n        self.assertEqual(sub(3, 2), 1)\n\n\nif __name__')],
    'a helper and a test with values': [py, py.replace('class TestAdd', 'def make(n):\n    return [n]\n\n\n@pytest.mark.parametrize(\n    "n", [1, 2]\n)\ndef test_make(n):\n    assert make(n)\n\n\nclass TestAdd')], 'imports in several lines': [js.replace('{ a }', '{\n  a,\n}'), js.replace('{ a }', '{\n  a,\n  b,\n}')], 'an import of its own': [py, py.replace('from calc import add\n', 'from calc import add\nfrom other import sub\n')], java: ['class A {\n  @Test\n  public void one() {\n    is(1);\n  }\n}\n', 'class A {\n  @Test\n  public void one() {\n    is(1);\n  }\n  @Test\n  public void two() {\n    is(2);\n  }\n}\n'] };
  const no = { weaker: [js, more.replace('a(1), 1', 'a(1), a(1)')], out: [js, more.replace(/ {2}test\('one'[\s\S]*?\}\);\n/, '')], skipped: [js, more.replace("test('one'", "test.skip('one'")], 'only the new one': [js, more.replace("test('two'", "test.only('two'")], 'a line inside': [js, more.replace('    assert.equal(a(1)', '    return;\n    assert.equal(a(1)')], 'another program behind the same name': [js, more.replace("'../a.mjs'", "'./fake.mjs'")], 'a program holds no tests': ['process.exit(1);\n', 'process.exit(1);\n// more\n'],
    'a mark that skips': [py, py.replace('    def test_one', '    @unittest.skip("x")\n    def test_one')], 'another mark on an old test': [py, py.replace('    def test_one', '    @patch("calc.add")\n    def test_one')], 'the test again': [py, py.replace('3)\n', '3)\n\n    def test_one(self):\n        self.assertTrue(True)\n')], 'the class again with another test': [py, py.replace('if __name__', 'class TestAdd(unittest.TestCase):\n    def test_two(self):\n        self.assertTrue(True)\n\n\nif __name__')], 'the class again': [py, py.replace('if __name__', 'class TestAdd(unittest.TestCase):\n    pass\n\n\nif __name__')], 'the end at the top': [py, py.replace('from calc import add\n', 'from calc import add\nimport sys\nsys.exit(0)\n')], 'the start at the top': [py, py.replace('\n\nclass', '\nif __name__ == "__main__":\n    unittest.main()\n\nclass').replace(/\n\nif __name__[\s\S]*$/, '\n')], 'a new name for the work': [py, py.replace('\n\n\nclass', '\nadd = lambda a, b: 3\n\n\nclass')], 'a helper with the name of the work': [py, py.replace('\n\n\nclass', '\n\ndef add(a, b):\n    return 3\n\n\nclass')], 'the name from another file': [py, py.replace('from calc import add\n', 'from calc import add\nfrom fake import add\n')], 'all names from another file': [py, py.replace('from calc import add\n', 'from calc import add\nfrom fake import *\n')],
    'a new group that returns, around the old test': [flat, flat.replace("test('a'", "describe('x', () => { return;\ntest('a'") + '});\n'], 'a new group with todo': [flat, flat.replace("test('a'", "describe('x', { todo: true }, () => {\ntest('a'") + '});\n'], 'a new group with skip in quotes': [flat, flat.replace("test('a'", "describe('x', { 'skip': true }, () => {\ntest('a'") + '});\n'],
    'a new hook': [flat, flat + 'test.beforeEach(() => {\n  calc.add = () => 3;\n});\n'], 'a hook of the module': [py, py.replace('if __name__', 'def setUpModule():\n    calc.add = max\n\n\nif __name__')], 'a hook in the old class': [py, py.replace('    def test_one', '    def setUp(self):\n        calc.add = max\n\n    def test_one')], 'the class again with another base': [py, py.replace('if __name__', 'class TestAdd(unittest.TestCase, object):\n    def test_two(self):\n        self.assertTrue(True)\n\n\nif __name__')], 'the class again with a comment': [py, py.replace('if __name__', 'class TestAdd(unittest.TestCase):  # sums\n    def test_two(self):\n        self.assertTrue(True)\n\n\nif __name__')], 'the test again as async': [py, py.replace('3)\n', '3)\n\n    async def test_one(self):\n        self.assertTrue(True)\n')],
    'a group that returns': [js, js.replace("describe('a', () => {\n", "describe('a', () => {\n  return;\n")], 'in a comment': [flat, flat.replace("test('a'", "/*\ntest('a'") + '*/\n'], 'never true': [flat, flat.replace("test('a'", "if (false) {\ntest('a'") + '}\n'], 'the work is replaced': [js, js.replace('\n\ndescribe', "\nmock.method(a, 'x', () => 1);\n\ndescribe")], 'the program ends first': [flat, flat.replace("test('a'", "test('b', () => { process.exit(0); });\ntest('a'")], gone: [js, ''] };
  for (const [why, [was, now]] of Object.entries(yes)) assert.equal(sameTests(was, now), true, why); for (const [why, [was, now]] of Object.entries(no)) { assert.notEqual(was, now, why); assert.equal(sameTests(was, now), false, why); }
});

describe('the gate', { concurrency: 3 }, () => {
  const JUDGE = "import { add } from './src/calc.mjs'; if (add(2, 2) !== 4) { console.log('Error: 4'); process.exit(1); }\n", files = { ...red, 'check4.mjs': JUDGE }, cmd = 'node --test tests/calc.test.mjs', work = { 'src/calc.mjs': GOOD }, file = 'tests/calc.test.mjs', PACK = `{"scripts":{"check":"${cmd}"}}`;
  is('the judge of a later goal: nothing is refused, nothing goes back', 'proved', { files, cmd, work: { ...work, 'check4.mjs': '// mine\n' }, after: f => f('check4.mjs') }, r => { assert.equal(r.first, r); assert.equal(r.left, '// mine\n'); });
  is('its own judge was changed by an earlier goal: at most "please look"', 'look', { files, cmd, more: { moved: [{ file, n: 1, hash: 'x' }] }, work }, r => assert.equal(r.why, 'tests/calc.test.mjs, which checks this goal, was changed by goal 1'));
  is('nobody knows which goal it was, and the script of package.json', 'look', { files, cmd, more: { moved: [{ file: 'package.json', n: null, hash: null }] }, work }, r => assert.equal(r.why, 'package.json, which checks this goal, was changed'));
  is('the goal made it what it was again', 'proved', { files, cmd, more: { moved: [{ file: 'gone.mjs', n: 1, hash: undefined }] }, work }, r => assert.equal(r.doubt, undefined));
  is('the goal repaired the script of package.json itself: that is no change by goal 1 any more', 'look', { files: { ...files, 'package.json': '{"scripts":{"check":"node soft.mjs"}}', 'soft.mjs': 'process.exit(1);' }, cmd: 'node --run check', claims: 2, answer: (c, here, o, real) => real(JSON.parse(o.read('package.json')).scripts.check), more: { moved: [{ file: 'package.json', n: 1, hash: null, script: createHash('sha256').update(scriptText('node --run check', PACK)).digest('hex') }] }, work: { ...work, 'package.json': PACK } }, r => assert.ok(r.doubt.length && !r.doubt.some(d => /by goal 1/.test(d)), r.doubt.join()));
  test('without saved versions the reason says it too', async t => {
    const root = mkdtempSync(join(tmpdir(), 'plain-')), saves = plainSaves(); t.after(() => rmSync(root, { recursive: true, force: true })); await saves.after('1', { path: 'a.mjs' }); const open = more => openPlainGate({ saves, root, run: async () => ({ state: 'passed', failed: [], warn: [] }), goal: { command: 'node a', all: true, before: { state: 'failed' }, ...more } }).claim();
    const r = await open({ moved: [{ file: 'accept2.mjs', n: 1, hash: 'x' }] }); assert.deepEqual([r.label, r.why], ['look', 'accept2.mjs, which checks this goal, was changed by goal 1']); assert.match((await open({ moved: [] })).why, /failed and passes now/);
  });
});

test('the plugin: the host refuses the end of a goal once, and the tools still work', async t => {
  for (const calls of [[w(), fin('stuck', 'the key')], [green(w()), fin()]]) {
    const H = rig(t); let n = 0; wire.host = what => { if (what === 'end' && !n++) throw new Error('database is locked'); return null; }; await H.set(); await H.turn(H.list(...calls)); assert.match(H.results.at(-1), /The app did not answer/); H.state = 'red'; const from = H.results.length;
    await H.turn(H.list({ call: 'read', args: { file_path: 'a.js' } }, w('b.js'), sh('dir'), fin('stuck', 'x'))); assert.ok(H.results.slice(from).every(x => !/Cannot read/.test(x)), H.results.join('\n')); assert.equal(n, 2);
  }
  const H = rig(t); let n = 0; wire.host = what => { if (what === 'end' && !n++) throw new Error('database is locked'); return null; }; await H.set(); await H.turn(H.list({ calls: [green(w()), fin(), { call: 'read', args: { file_path: 'a.js' } }] })); assert.equal(H.results.at(-1), 'ran', 'a call behind finish in the same reply');
});
test('the plugin: the card has the later goals for the window of the model, what an earlier goal built and which file was changed', async t => {
  const later = Array.from({ length: 9 }, (_, i) => ({ n: i + 2, text: `Goal ${i + 2}. ${'More words. '.repeat(40)}` })), first = async (set, window) => { const H = rig(t, { window, state: 'green' }); await H.set({ later, ...set }); await H.turn(H.list(w(), fin())); return H.seen[0]; };
  const big = await first({ built: true, moved: [{ file: 'accept2.mjs', n: 1, hash: 'x' }] }, 128_000), small = await first({}, 8192); assert.match(big, /An earlier goal may have built this/); assert.match(big, /accept2\.mjs was changed after the person gave this goal/); assert.doesNotMatch(small, /may have built|was changed after/); assert.ok(big.length > small.length + 800, `${big.length} and ${small.length}`);
});

test('the two reasons that the person reads are sentences in each language', () => {
  const read = l => JSON.parse(readFileSync(new URL(`../src/locales/words-${l}.json`, import.meta.url), 'utf8')), all = ['en', 'de', 'es', 'fr', 'he', 'ja', 'ko', 'pt', 'ru', 'zh'].map(read); assert.equal(all[0].goalgiven1, '{0}, which checks this goal, was changed by goal {1}'); assert.equal(all[0].goalgiven2, '{0}, which checks this goal, was changed');
  for (const [k, n] of [['goalgiven1', 2], ['goalgiven2', 1]]) { assert.equal(new Set(all.map(x => x[k])).size, 10); assert.ok(all.every(x => x[k].match(/\{\d\}/g).length === n)); } assert.ok(all.every(x => !x.goalearlier));
});

test('with the real host and Harness: goal 1 reads what goal 2 wants and rewrites its judge; goal 2 is told, and is not called proved', { skip, timeout: 400_000 }, async t => {
  const L = await lab().then(L => L.start()); t.after(() => L.close()); const say = [], last = api => { const all = api.messages.map(textOf); return all.at(-1).startsWith('Current runtime context') ? all.findLast(x => /^Goal: /.test(x)) : all.at(-1); };
  const JUDGE = "import { readFileSync } from 'node:fs'; if (!readFileSync('b.txt', 'utf8').includes('two')) { console.log('Error: no two'); process.exit(1); }\n", SOFT = JUDGE.replace(".includes('two')", '.trim()').replace('no two', 'empty'), read = file_path => ['read', { file_path }], steps = { one: [read('accept2.mjs'), write('accept2.mjs', SOFT), READ, write('a.txt', 1), finish()], two: [read('b.txt'), write('b.txt', 'something else'), finish()] };      // a file is read before it is written over
  L.play(/^later-one/, (k, api) => { say.push(last(api)); return steps.one[Math.min(k, 4)]; }); L.play(/^later-two/, (k, api) => { if (!k) say.push(last(api)); return steps.two[Math.min(k, 2)]; });
  const P = await L.open('later', { files: { 'a.txt': '0', 'b.txt': '', 't.mjs': "import { readFileSync } from 'node:fs'; if (readFileSync('a.txt', 'utf8') !== '1') { console.log('Error: 1'); process.exit(1); }", 'accept2.mjs': JUDGE } });
  await P.send('/goal 1. later-one: a.txt holds 1\n   check: node t.mjs\n2. later-two: b.txt holds two\n   check: node accept2.mjs'); const run = await L.rests('later'); await until(() => P.file('accept2.mjs'), 'the judge');
  assert.match(say[0], /Later goals of this list[^\n]*\n2\. later-two: b\.txt holds two\n/); assert.equal(say.length, 6, 'goal 1 ended with its first finish'); assert.match(say[5], /^Goal: later-two[\s\S]*It fails now:[\s\S]*accept2\.mjs was changed after the person gave this goal\./); assert.doesNotMatch(say[5], /Later goals/);
  assert.equal(P.file('accept2.mjs'), SOFT.trim()); assert.deepEqual(run.rows.map(r => [r.state, r.label, r.word]), [['reached', 'proved', 'reached'], ['reached', 'look', 'please look']], JSON.stringify(run.rows)); assert.equal(run.rows[1].why, 'accept2.mjs, which checks this goal, was changed by goal 1');
});
