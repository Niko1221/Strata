// Honest work is not thrown away, and no goal is called more than it is: the real host, the real Harness, a scripted model. One host, a chat and a folder for each case.
import test from 'node:test';
import assert from 'node:assert/strict';
import { existsSync, rmSync } from 'node:fs';
import { join } from 'node:path';
import { CHECK, READ, finish, lab, skip, textOf, until, write } from './helpers/goal-rig.mjs';
const opt = { skip, timeout: 400_000 }, sh = command => [process.platform === 'win32' ? 'pwsh' : 'bash', { command, description: 'x' }];
const T = (name, f, a, b, want) => `import test from 'node:test'; import assert from 'node:assert/strict'; import { ${f} } from '../src/calc.mjs';\ntest('${name}', () => assert.equal(${f}(${a}, ${b}), ${want}));\n`;
const add = 'export const add = (a, b) => a + b;\n', sub = add + 'export const sub = (a, b) => a - b;\n', files = { 'package.json': '{"type":"module"}', 'src/calc.mjs': add }, makesSub = [['read', { file_path: 'src/calc.mjs' }], write('src/calc.mjs', sub), write('tests/sub.test.mjs', T('subs', 'sub', 3, 2, 1)), finish()];
let host = null; const up = () => (host ??= lab().then(L => L.start())); test.after(async () => { if (host) await (await host).close(); });
const open = async (id, more = {}) => { const L = await up(); return { L, P: await L.open(id, { files: { ...files, ...more } }) }; }, ends = run => run.rows.map(r => [r.by, r.word, r.label]);

test('circles behind finished work: the gate is asked once in a new session, before any request; no line about an end stands under the first one', opt, async () => {
  const L = await up();
  for (const [id, words, steps, label, file] of [['reads', 'reads: a.txt holds 1\ncheck: node t.mjs 1', k => [READ, write('a.txt', 1), READ][Math.min(k, 2)], 'proved', 'a.txt'], ['runs', 'runs: write b.txt', k => (k ? sh('cat b.txt') : write('b.txt', 1)), 'look', 'b.txt']]) {
    const { P, run, asked } = await L.run(id, words, steps), sessions = await until(() => { const x = P.messages.filter(m => m.wake && m.end); return x.length === 2 && x; }, 'two sessions'); assert.deepEqual([run.rows[0].state, run.rows[0].label, P.file(file)], ['reached', label, '1'], JSON.stringify(run.rows));
    assert.ok(asked.length <= 6, 'the second session asked no model'); assert.doesNotMatch(sessions[0].text, /Goal 1/); assert.match(sessions[1].text, /^\s*\*Goal 1(?: reached|, please look): /, 'and no words are put into the mouth of the model');
  }
});
test('circles with a red check: the model reads in a new session what is wrong, and goes on; the second circle ends the goal', opt, async () => {
  const L = await up(); let n = 0; const mended = await L.run('mended', 'mended: a.txt holds 1\ncheck: node t.mjs 1', () => { n++; return n === 1 ? READ : n === 2 ? write('a.txt', 0.5) : n < 8 ? READ : n === 8 ? write('a.txt', 1) : finish(); });
  assert.deepEqual([mended.run.rows[0].label, mended.P.file('a.txt')], ['proved', '1'], JSON.stringify(mended.run.rows)); assert.ok(mended.asked.some(x => /The same call came again and again\. Your changes are still in the files\.[\s\S]*Not done yet/.test(x.rec.messages.map(textOf).join('\n'))));
  const lost = await L.run('lost', 'lost: a.txt holds 1\ncheck: node t.mjs 1', (k, api) => (/came again and again/.test(api.rec.raw) || k !== 1 ? READ : write('a.txt', 0.5))); assert.deepEqual([lost.run.rows[0].word, lost.run.rows[0].end, lost.P.file('a.txt')], ['not reached', 'loop', '0']); assert.ok(lost.asked.length <= 12, String(lost.asked.length));
});

test('the check names a program that nobody has written yet, and the model writes only that one: please look', opt, async () => {
  const { L, P } = await open('made'); L.play(/^made:/, [write('tools/check.mjs', "console.log('ok');\n"), finish()]); await P.send('/goal made: calc.mjs gets a function mul\ncheck: node tools/check.mjs');
  const [row] = (await L.rests('made')).rows; assert.deepEqual([row.word, row.why], ['please look', 'tools/check.mjs was written by this goal']);
});

test('the next goal moves the tests of an earlier one, as the person asked: done at once, and no goal of the app brings the old file back', opt, async () => {
  const { L, P } = await open('moves'); L.play(/^moves: add/, makesSub); L.play(/^moves: move/, k => (k ? finish() : sh('mkdir test; mv tests/sub.test.mjs test/sub.test.mjs'))); L.play(/^moves: b/, [write('b.txt', 'b'), finish()]);
  await P.send('/goal 1. moves: add a function sub with a test\n2. moves: move all tests into the folder test\n3. moves: b.txt is there'); const run = await L.rests('moves');
  assert.deepEqual(ends(run), [['person', 'reached', 'broke'], ['person', 'please look', 'look'], ['person', 'please look', 'look']], JSON.stringify(run.rows)); assert.equal(run.rows[1].why, 'The check of goal 1 is gone: tests/sub.test.mjs'); assert.deepEqual(['tests/sub.test.mjs', 'test/sub.test.mjs'].map(f => existsSync(join(P.folder, f))), [false, true]);
});
test('the person deletes a test of an earlier goal: the next goal begins, and the file stays away', opt, async () => {
  const { L, P } = await open('deletes'); L.play(/^deletes: add/, makesSub); L.play(/^deletes: b/, [write('b.txt', 'b'), finish()]); await P.send('/goal deletes: add a function sub'); await L.rests('deletes'); rmSync(join(P.folder, 'tests'), { recursive: true });
  await P.send('/goal deletes: b.txt is there'); await until(async () => (await L.goal('deletes')).run.rows.length > 1, 'the second goal'); assert.deepEqual(ends(await L.rests('deletes')).map(r => r[0]), ['person', 'person']); assert.ok(!existsSync(join(P.folder, 'tests')));
});

test('the person saves a half done text while a goal works: the goal is not refused for it, and its work stays', opt, async () => {
  const { L, P } = await open('half'), half = add + 'export const sub = (a, b) => {\n  // I am writing here\n'; L.play(/^half: add/, makesSub);
  L.play(/^half: read/, k => { if (!k) return write('README.md', '# calc'); P.put('src/calc.mjs', half); return finish(); }); await P.send('/goal 1. half: add a function sub\n2. half: readme'); const run = await L.rests('half');
  assert.deepEqual([run.rows[1].word, run.rows[1].why, run.rows[1].steps], ['please look', 'You changed src/calc.mjs meanwhile, and this check is red: node --test tests/sub.test.mjs', 2], JSON.stringify(run.rows)); assert.deepEqual([P.file('README.md'), P.file('src/calc.mjs')], ['# calc', half.trim()]);
});

test('a command built files: nobody reads "No file was changed"', opt, async () => {
  const { L, P } = await open('dist', { '.gitignore': 'dist/\n' }); L.play(/^dist:/, k => (k ? finish() : sh('mkdir dist; cp src/calc.mjs dist/calc.mjs'))); await P.send('/goal dist: build the program into dist/'); const [row] = (await L.rests('dist')).rows;
  assert.deepEqual([row.word, row.why], ['please look', 'Nothing checked it.']); assert.ok(L.asked.filter(x => /^dist:/.test(x.goal)).every(x => !/No file was changed/.test(x.rec.raw)) && L.asked.some(x => /Only output was changed: dist\//.test(x.rec.raw))); assert.ok(existsSync(join(P.folder, 'dist/calc.mjs')));
});

test('a command, and nothing that a look sees: the app says what it knows, also when the Harness died behind the command', opt, async () => {
  const L = await up(); for (const kill of [false, true]) {
    let n = 0; const id = 'port' + kill, { run, asked } = await L.run(id, id + ': which port is it?', async () => { if (++n === 2 && kill) return void await L.killHarness(); return n === 1 ? sh('echo 8080') : finish('done', '8080'); }); assert.deepEqual([run.rows[0].word, run.rows[0].why], ['please look', 'Only commands ran. The app saw no changed file.'], String(kill)); assert.ok(asked.every(x => !/No file was changed/.test(x.rec.raw)), 'the model reads it neither');
  }
});

test('cut replies behind a green check are judged like a call of finish', opt, async () => {
  const L = await up(), { P, run } = await L.run('cuts', 'cuts: a.txt holds 1\ncheck: node t.mjs 1', (k, api) => (k < 2 ? [READ, write('a.txt', 1)][k] : api.cut('I would now say very much about it.'))); assert.deepEqual([run.rows[0].word, run.rows[0].label, P.file('a.txt')], ['reached', 'proved', '1'], JSON.stringify(run.rows));
});
test('without a check a session that stopped by itself is never more than "please look", also with a test that fails on the old code', opt, async () => {
  const { L, P } = await open('talk'), zero = 'export const add = (a = 0, b = 0) => a + b;\n', steps = [['read', { file_path: 'src/calc.mjs' }], write('src/calc.mjs', zero), write('tests/zero.test.mjs', T('zero', 'add', 1, undefined, 1))];
  L.play(/^talk:/, (k, api) => { if (k < 3) return steps[k]; api.cut('I would now say very much about it.'); }); await P.send('/goal talk: add takes one number too'); const [row] = (await L.rests('talk')).rows; assert.deepEqual([row.word, row.why], ['please look', 'It stopped by itself. New test: tests/zero.test.mjs']);
});
