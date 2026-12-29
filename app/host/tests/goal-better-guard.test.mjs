// All tests of a project together were red before the app looked for its next goal: the ones that were green are guarded all the same. The real host, the real Harness, a scripted model.
import test from 'node:test';
import assert from 'node:assert/strict';
import { lab, skip, textOf, until, write } from './helpers/goal-rig.mjs';
const opt = { skip, timeout: 600_000 }; let host = null; const up = () => (host ??= lab().then(L => L.start())); test.after(async () => { if (host) await (await host).close(); });
const T = (name, a, b, want) => `import test from 'node:test'; import assert from 'node:assert/strict'; import { add } from '../src/add.mjs';\ntest('${name}', () => assert.equal(add(${a}, ${b}), ${want}));\n`;
const project = { 'package.json': '{"type":"module"}', 'src/add.mjs': 'export const add = (a, b) => a + b;\n', 'tests/add.test.mjs': T('adds', 1, 2, 3) }, RED = T('nothing is 0', 1, 'undefined', 1);
const sh = command => [process.platform === 'win32' ? 'pwsh' : 'bash', { command, description: 'x' }], found = (goal, test_file) => ['finish', { goal, ...(test_file && { test_file }) }], done = ['finish', { result: 'done', note: 'It works.' }], TRIES = Array(5).fill(sh('node -v')), LOOK = /\(no card\)/;
/** The run rests by itself: `rests` of the rig knows only done and paused. */
const resting = (L, id) => until(async () => { const g = await L.goal(id); return g?.run?.state === 'resting' && g.run; }, async () => `rests: ${JSON.stringify(await L.goal(id))}\n${L.said().join('\n')}`, 240_000);
const wish = [write('README.md', 'add(a, b)'), done];

test('the project had a red test before: a found goal that turns another old test red does not stay', opt, async () => {
  const L = await up(); let looks = 0; L.play(/^guard:/, wish); L.play(/^One value/, [['read', { file_path: 'src/add.mjs' }], write('src/add.mjs', 'export const add = (a, b) => (b === undefined ? a : a - b);\n'), done]);
  L.play(LOOK, k => { if (!k) looks++; return looks === 1 ? [write('tests/zero.test.mjs', RED), sh('node --test tests/zero.test.mjs')][k] ?? found('One value is its own sum.', 'tests/zero.test.mjs') : TRIES[k] ?? found(''); });
  const P = await L.open('guard', { files: { ...project, 'package.json': '{"type":"module","scripts":{"test":"node --test"}}', 'tests/old.test.mjs': T('red for months', "'1'", 2, 3) } }); await P.send('/goal continuous guard: a README'); const run = await resting(L, 'guard');
  assert.deepEqual(run.rows.map(r => [r.by, r.state, r.n]), [['person', 'reached', 1], ['look', 'parked', null]], JSON.stringify(run.rows)); assert.equal(P.file('src/add.mjs'), project['src/add.mjs'].trim()); assert.ok(L.asked.some(x => /Tests that were not red before fail now in `[^`]*`: [^\n]*adds/.test(x.rec.messages.map(textOf).join('\n'))), 'the model hears which one');
});
