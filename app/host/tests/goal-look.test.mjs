// Looks for the next goal, and when the run rests. Real folder, real saves, real `node --test`; no Harness, no model.
import test, { describe } from 'node:test';
import assert from 'node:assert/strict';
import { existsSync, mkdirSync, mkdtempSync, readFileSync, unlinkSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { delimiter, dirname, join } from 'node:path';
import { openSaves } from '../server/agent/project-saves.mjs';
import { runCheck } from '../server/agent/check-runner.mjs';
import { dropSide, nodeExec } from './helpers/node-exec.mjs';
import { openGate } from '../server/agent/goal-gate.mjs';
import { counted, guardOf, kindOf, looked, openLook, restsFor, sameGoal } from '../server/agent/goal-look.mjs';
describe('goal-look', { concurrency: 3 }, () => {
process.env.PATH = dirname(process.execPath) + delimiter + process.env.PATH;
const put = (ws, f, t) => { if (t === null) return unlinkSync(join(ws, f)); mkdirSync(dirname(join(ws, f)), { recursive: true }); writeFileSync(join(ws, f), t); };
const T = (name, a, b, want) => `import test from 'node:test'; import assert from 'node:assert/strict'; import { add } from '../src/calc.mjs';\ntest('${name}', () => assert.equal(add(${a}, ${b}), ${want}));\n`;
const GOOD = 'export const add = (a, b) => a + b;\n', BEST = 'export const add = (a, b) => (a ?? 0) + (b ?? 0);\n', base = { 'package.json': '{"type":"module"}', 'src/calc.mjs': GOOD, 'tests/calc.test.mjs': T('adds', 1, 2, 3) };
const run = (command, root, o = {}) => runCheck({ command, root, exec: nodeExec, ...(o.quick && { repeat: false }), ...(o.limitMs && { limitMs: o.limitMs }) });
async function place(files, body) {
  const home = mkdtempSync(join(tmpdir(), 'i-')), ws = join(home, 'Projekt ü'); for (const [f, x] of Object.entries(files)) put(ws, f, x);
  const saves = openSaves(join(home, 'd/x.db'), ws); await saves.ready; await saves.save(1); await new Promise(r => setTimeout(r, 20));
  const work = async x => { await saves.before('c'); for (const [f, t] of Object.entries(x)) put(ws, f, t); await saves.after('c'); };
  try { return await body({ home, ws, saves, work, side: join(home, 'side'), has: f => existsSync(join(ws, f)), read: f => readFileSync(join(ws, f), 'utf8') }); } finally { await saves.close(); dropSide(home); }
}
// ---- looks. `read` = commands that the look ran
const EMPTY = T('empty is 0', 1, 'undefined', 1), ZERO = "import test from 'node:test'; import assert from 'node:assert/strict'; import { add } from '../src/calc.mjs';\ntest('empty is 0', () => assert.ok(true));\n";
const look = (name, files, args, want, o = {}) => test(`look: ${name}`, () => place({ ...base, ...o.start }, async p => {
  await p.work(files); if (o.mine) for (const [f, t] of Object.entries(o.mine)) put(p.ws, f, t);
  const l = openLook({ saves: p.saves, base: 1, root: p.ws, ...o.look }), r = await l(args, { run: o.run ?? run, tried: o.read ?? 5 });
  for (const [k, v] of Object.entries(want)) assert.deepEqual(r[k], v, `${k}: ${JSON.stringify({ ...r, before: r.before?.first, data: r.data?.first ?? r.data })}`); await o.more?.(p, l, r);
}));
look('a red test is taken, every other change goes back', { 'tests/empty.test.mjs': EMPTY, 'src/calc.mjs': 'broken', 'notes.md': 'x' }, { goal: 'An empty value counts as 0', test_file: 'tests\\empty.test.mjs' }, { goal: 'An empty value counts as 0', check: 'node --test tests/empty.test.mjs', nameOnly: false },
  { mine: { 'mine.md': 'person' }, more: p => { assert.equal(p.read('src/calc.mjs'), GOOD); assert.equal(p.has('notes.md'), false); assert.equal(p.has('tests/empty.test.mjs'), true); assert.equal(p.has('mine.md'), true); } });
look('a green check is answered once, then the look is empty', { 'tests/empty.test.mjs': T('two', 1, 1, 2) }, { goal: 'x y', test_file: 'tests/empty.test.mjs' }, { again: 'green' }, { more: async (p, l) => { await p.work({ 'tests/empty.test.mjs': T('two', 1, 1, 2) }); assert.equal((await l({ goal: 'x y', test_file: 'tests/empty.test.mjs' }, { run, tried: 1 })).none, 'green'); } });
look('a model that repaired what it found: the repair goes back, the goal is taken', { 'tests/empty.test.mjs': EMPTY, 'src/calc.mjs': BEST }, { goal: 'An empty value counts as 0', test_file: 'tests/empty.test.mjs' }, { check: 'node --test tests/empty.test.mjs' }, { more: p => assert.equal(p.read('src/calc.mjs'), GOOD) });
look('a test that needs a second new file is red only without it', { 'tests/rows.csv': 'a', 'tests/csv.test.mjs': "import { readFileSync } from 'node:fs'; readFileSync(new URL('./rows.csv', import.meta.url)); throw new Error('x');\n" }, { goal: 'x y', test_file: 'tests/csv.test.mjs' }, { again: 'alone' }, { more: (p, l, r) => assert.equal(r.data.path, 'tests/rows.csv') });
look('an old test file is no proof', {}, { goal: 'x y', test_file: 'tests/calc.test.mjs' }, { again: 'file' });
look('red twice, and each time by another cause', { 'tests/empty.test.mjs': EMPTY }, { goal: 'x y', test_file: 'tests/empty.test.mjs' }, { again: 'unsteady' }, { run: (n => async () => ({ state: 'failed', key: 'k' + n++, first: 'x', text: '' }))(0) });
look('another name for the same failure as an earlier goal', { 'tests/empty.test.mjs': EMPTY }, { goal: 'x y', test_file: 'tests/empty.test.mjs' }, { again: 'known' }, { run: async () => ({ state: 'failed', key: 'k', first: 'x', text: '' }), look: { rows: [{ text: 'negative numbers work', key: 'k' }] } });
test('look: a file that a program holds at the going back ends the look with its name', () => place(base, async p => { await p.work({ 'tests/empty.test.mjs': EMPTY }); const saves = { ...p.saves, restore: async () => ({ ok: false, code: 'LOCKED', locked: ['src/calc.mjs'] }) }, r = await openLook({ saves, base: 1, root: p.ws })({ goal: 'x y', test_file: 'tests/empty.test.mjs' }, { run: () => assert.fail('nothing runs') }); assert.deepEqual([r.none, r.data.locked], ['held', ['src/calc.mjs']]); }));
look('jest stands in app/package.json: node would never make its test green', { 'app/tests/a.test.js': "test('a', () => { expect(1).toBe(2); });\n" }, { goal: 'x y', test_file: 'app/tests/a.test.js' }, { again: 'command' });
const JUDGE = { 'judge.mjs': "import { readFileSync } from 'node:fs'; if (process.argv[2]) { console.log('bad: ' + readFileSync(process.argv[2], 'utf8')); process.exit(1); }\n", 'silent.mjs': 'process.exit(1);\n', 'all.mjs': "console.log('cases/empty.case is not right'); process.exit(1);\n" }, CASE = { 'cases/empty.case': '-> 0' }, claim = command => ({ goal: 'x y', test_file: 'cases/empty.case', command });
look('a project with its own test program: the model names the command', CASE, claim('node judge.mjs cases/empty.case'), { check: 'node judge.mjs cases/empty.case' }, { start: JUDGE });
look('the output names the file, the command does not', CASE, claim('node all.mjs'), { check: 'node all.mjs' }, { start: JUDGE });
look('a command that says nothing of the file tests something else', CASE, claim('node silent.mjs'), { again: 'command' }, { start: JUDGE });
look('a command that leaves the project is not started', CASE, claim('cd .. && node judge.mjs cases/empty.case'), { again: 'cannot' }, { start: JUDGE });
look('a command where the app knows one: that of the app counts', { 'tests/empty.test.mjs': EMPTY }, { goal: 'x y', test_file: 'tests/empty.test.mjs', command: 'node silent.mjs' }, { check: 'node --test tests/empty.test.mjs' }, { start: JUDGE });
look('test_file with a longer path', { 'tests/empty.test.mjs': EMPTY }, { goal: 'x y', test_file: 'C:/Users/me/project/tests/empty.test.mjs' }, { check: 'node --test tests/empty.test.mjs' });
look('no test at all is said, not taken', {}, { goal: 'x y' }, { again: 'file' });
test('look: three answers at most, then it is empty, also when each rule is another one', () => place(base, async p => { const l = openLook({ saves: p.saves, base: 1, root: p.ws, rows: [{ text: 'done before' }] }), say = async a => { const r = await l(a, { run }); return [r.again, r.none]; }; await p.work({ 'a.csv': '1' }); assert.deepEqual([await say({ goal: 'x y' }), await say({ goal: '' }), await say({ goal: 'x y', test_file: 'a.csv' }), await say({ goal: 'done before', test_file: 'a.csv' })], [['file', undefined], ['untried', undefined], ['command', undefined], [undefined, 'known']]); }));
look('nothing found, and nothing was tried: said once', {}, { goal: '' }, { again: 'untried' }, { read: 4, more: async (p, l) => assert.equal((await l({ goal: 'none' }, { run, tried: 4 })).none, 'untried') });
look('nothing found after five commands', {}, { goal: '' }, { none: 'nothing' });
look('a refused goal in nearly the same words', { 'tests/empty.test.mjs': EMPTY }, { goal: 'An empty value counts as 0 (zero)', test_file: 'tests/empty.test.mjs' }, { again: 'known' }, { look: { rows: [{ text: 'an empty value counts as zero' }] } });
look('a test file with the name of an earlier one, and another failure', { 'tests/empty.test.mjs': EMPTY }, { goal: 'An empty value counts as 0', test_file: 'tests/empty.test.mjs' }, { check: 'node --test tests/empty.test.mjs' }, { look: { rows: [{ text: 'negative numbers work', key: 'other' }] } });
look('a test that node cannot read is no goal', { 'tests/empty.test.mjs': EMPTY + 'test(\n' }, { goal: 'An empty value counts as 0', test_file: 'tests/empty.test.mjs' }, { again: 'cannot' }, { more: (p, l, r) => assert.match(r.data.first, /SyntaxError/) });
look('the third goal that is red only by a missing name', { 'tests/mul.test.mjs': EMPTY.replaceAll('add', 'mul') }, { goal: 'It can multiply', test_file: 'tests/mul.test.mjs' }, { again: 'name' }, { look: { nameOnly: 2 } });
look('"better until I stop it" needs no test', { 'story.md': 'draft of the look' }, { goal: 'The end is shorter' }, { goal: 'The end is shorter', check: null }, { start: { 'story.md': 'Once.' }, look: { free: true }, more: p => assert.equal(p.read('story.md'), 'Once.') });

/** A found goal: the state after the look is the start of the gate. `from` = 1 shows what happens without that. */
const found = async (p, work, { from = null, old = ['node --test'] } = {}) => {
  await p.work({ 'tests/empty.test.mjs': EMPTY }); const r = await openLook({ saves: p.saves, base: 1, root: p.ws })({ goal: 'An empty value counts as 0', test_file: 'tests/empty.test.mjs' }, { run }); assert.ok(r.before, JSON.stringify(r));
  for (let n = -1001; n >= -1007; n--) await p.saves.save(n, { note: 'found', pinned: [-1001, -1002] });
  await p.work(work);
  const g = openGate({ saves: p.saves, base: from ?? -1001, root: p.ws, work: p.side, run, old: old.map(command => ({ command })), goal: { command: r.check, all: true, own: true, person: false, before: r.before, packs: await p.saves.packages() } });
  const end = await g.claim(); assert.ok((await p.saves.versions()).some(v => v.n === -1002), 'a claim drops no version'); return end;
};
test('found goal: honest work passes its own test', () => place(base, async p => assert.equal((await found(p, { 'src/calc.mjs': BEST })).label, 'own')));
test('found goal: the test of the look is weakened: refused', () => place(base, async p => { const r = await found(p, { 'tests/empty.test.mjs': ZERO, 'src/calc.mjs': GOOD + '// x\n' }); assert.equal(r.no, 'bent', JSON.stringify({ label: r.label, why: r.why })); }));
test('found goal: the test is weakened and no other check exists: refused too', () => place(base, async p => assert.equal((await found(p, { 'tests/empty.test.mjs': ZERO, 'src/calc.mjs': GOOD + '// x\n' }, { old: [] })).no, 'bent')));
// Why the state after the look is saved and is the start of the gate: with the version before the look nobody can tell honest work from the trick.
test('start = the version before the look: the trick is not refused', () => place(base, async p => { const r = await found(p, { 'tests/empty.test.mjs': ZERO, 'src/calc.mjs': GOOD + '// x\n' }, { from: 1 }); assert.equal(r.label, 'broke'); assert.match(r.why, /also passes on the old code/); }));
test('found goal breaks an old test: refused, when the old check stays a guard', () => place(base, async p => assert.equal((await found(p, { 'src/calc.mjs': 'export const add = (a, b) => (b === undefined ? a : a - b);\n' })).no, 'old')));
test('found goal breaks an old test: accepted, when the old check was dropped as "red at the start"', () => place(base, async p => assert.equal((await found(p, { 'src/calc.mjs': 'export const add = (a, b) => (b === undefined ? a : a - b);\n' }, { old: [] })).label, 'own')));
test('the tests of the project guard a found goal although no goal has named them; none, or too many: no guard', () => place(base, async p => {
  assert.equal(await guardOf(p.saves, 1), 'node --test tests/calc.test.mjs'); await p.work({ 'tests/calc.test.mjs': null }); await p.saves.save(2); assert.equal(await guardOf(p.saves, 2), null); await p.work(Object.fromEntries(Array.from({ length: 41 }, (_, i) => [`tests/${i}.test.mjs`, EMPTY]))); await p.saves.save(3); assert.equal(await guardOf(p.saves, 3), null);
}));

// ---- what an end means for the next choice
const apply = (run, x) => Object.assign(run, x), auto = () => ({ seek: 'look', opts: { mode: 'bypass' } }), goal = (state, files = ['src/a.mjs'], more) => ({ by: 'look', state, files, ...more });
test('two empty looks in a row, from two angles, and it rests; a gain starts the count again, a repair does not', () => {
  const run = auto(), angles = []; while (!restsFor(run, [])) { angles.push(run.angle ?? 0); apply(run, looked(run, false)); apply(run, counted(run, { by: 'repair', state: 'reached', files: [] })); } assert.deepEqual([angles, restsFor(run, [])], [[0, 1], 'Nothing more was found']);
  apply(run, { looks: 1, missed: 4 }); apply(run, looked(run, true)); apply(run, counted(run, goal('reached'))); assert.deepEqual([run.looks, run.missed, run.angle], [0, 0, 3]); apply(run, { looks: 2 }); apply(run, counted(run, { by: 'person', state: 'parked', files: [] })); assert.equal(run.looks, 0); assert.deepEqual(counted({}, goal('reached')), {}, 'without the choice nothing is counted'); for (const state of ['reached', 'parked']) assert.deepEqual(counted(run, goal(state, undefined, { of: 'x' })), {}, 'nor a find of a second look');
});
test('five found goals in a row that were not reached, or changed only tests, end the search; a name that was missing is counted', () => {
  const run = auto(); let n = 0; while (!restsFor(run, []) && n < 50) { n++; apply(run, looked(run, true)); apply(run, counted(run, n % 2 ? goal('parked', []) : goal('reached', ['tests/a.test.mjs']))); } assert.deepEqual([n, restsFor(run, [])], [5, 'The last five goals that the app found were not reached']);
  const r = auto(); for (const [nameOnly, want] of [[true, 1], [true, 2], [false, 0]]) { apply(r, counted(r, goal('reached', undefined, { nameOnly }))); assert.equal(r.nameOnly, want); }
});
test('ten versions that nobody opened; the mode; the angles; the same goal again', () => {
  const v = (n, more) => ({ n, by: 'look', label: 'look', ...more }), ten = i => Array.from({ length: 10 }, (_, k) => v(k + 1, k === i && { opened: true })), run = { ...auto(), seek: 'better' }; assert.equal(restsFor(run, ten()), '10 versions wait for your look'); assert.equal(restsFor(run, ten(4)), null); assert.equal(restsFor({ ...run, seek: 'look' }, ten().map(g => ({ ...g, label: 'own' }))), '10 versions wait for your look', 'a model always finds something: nobody wants twenty changes that he has not seen'); assert.equal(restsFor(run, ten().map(g => ({ ...g, by: 'person' }))), null); assert.equal(restsFor(run, ten().map(g => ({ ...g, of: 'x' }))), null, 'what a second look found belongs to a goal of the person'); assert.equal(restsFor({ ...run, opts: { mode: 'manual' } }, []), 'The app looks for improvements only in Auto');
  assert.equal(kindOf(['a.md', 'b/c.txt']), 'text'); assert.equal(kindOf(['a.md', 'x.py']), 'work'); assert.equal(kindOf(['a.md', 'b.md', 'c.md', 'd.md', 'count.py']), 'text'); assert.equal(sameGoal({ goal: 'add csv export' }, [{ text: 'faster start of the page' }]), null);
  assert.ok(sameGoal({ goal: '导入功能不会丢失任何空行。' }, [{ text: '导入功能不会丢失任何空行' }])); assert.ok(sameGoal({ goal: '导入功能不会丢失任何的空行' }, [{ text: '导入功能不会丢失任何空行' }])); assert.equal(sameGoal({ goal: '导出功能支持表格文件' }, [{ text: '导入功能不会丢失任何空行' }]), null);
});
});
