// The app looks for the next goal by itself: the real host, the real Harness, the real saves and a scripted model that is good, idle, a liar, or repeats itself.
import test from 'node:test';
import assert from 'node:assert/strict';
import { lab, skip, sleep, textOf, until, write } from './helpers/goal-rig.mjs';
const opt = { skip, timeout: 600_000 }; let host = null; const up = () => (host ??= lab().then(L => L.start())); test.after(async () => { if (host) await (await host).close(); });
const T = (name, a, b, want) => `import test from 'node:test'; import assert from 'node:assert/strict'; import { add } from '../src/add.mjs';\ntest('${name}', () => assert.equal(add(${a}, ${b}), ${want}));\n`;
const project = { 'package.json': '{"type":"module"}', 'src/add.mjs': 'export const add = (a, b) => a + b;\n', 'tests/add.test.mjs': T('adds', 1, 2, 3) }, GOOD = 'export const add = (a, b) => (a ?? 0) + (b ?? 0);\n', RED = T('nothing is 0', 1, 'undefined', 1);
const sh = command => [process.platform === 'win32' ? 'pwsh' : 'bash', { command, description: 'x' }], found = (goal, test_file) => ['finish', { goal, ...(test_file && { test_file }) }], done = ['finish', { result: 'done', note: 'It works.' }], TRIES = Array(5).fill(sh('node -v')), LOOK = /\(no card\)/;
/** The run rests by itself: `rests` of the rig knows only done and paused. */
const resting = (L, id) => until(async () => { const g = await L.goal(id); return g?.run?.state === 'resting' && g.run; }, async () => `rests: ${JSON.stringify(await L.goal(id))}\n${L.said().join('\n')}`, 240_000);
const wish = [write('README.md', 'add(a, b)'), done];

test('good: a fault that no test shows is found, repaired and saved as a version of its own; then nothing more is found, and no request goes out', opt, async () => {
  const L = await up(); let looks = 0; L.play(/^good:/, wish); L.play(/^Nothing counts/, [['read', { file_path: 'src/add.mjs' }], write('src/add.mjs', GOOD), done]);
  L.play(LOOK, k => { if (!k) looks++; return looks === 1 ? [['read', { file_path: 'src/add.mjs' }], write('src/add.mjs', GOOD), write('notes.txt', 'mine'), write('tests/zero.test.mjs', RED), sh('node --test tests/zero.test.mjs')][k] ?? found('Nothing counts as 0: add(1) is 1.', 'tests/zero.test.mjs') : TRIES[k] ?? found(''); });
  const P = await L.open('good', { files: project }), said = await P.send('/goal continuous good: a README'); assert.match(said.text, /the app looks for the next improvement until you stop it/); const run = await resting(L, 'good');
  assert.deepEqual(run.rows.map(r => [r.by, r.state, r.label, r.n]), [['person', 'reached', 'look', 1], ['look', 'reached', 'own', 2]], JSON.stringify(run.rows)); assert.equal(run.why, 'Nothing more was found'); assert.deepEqual([P.file('src/add.mjs'), P.file('notes.txt'), P.file('tests/zero.test.mjs')], [GOOD.trim(), null, RED.trim()]); assert.equal(looks, 3);
  const look = L.asked.find(x => LOOK.test(x.goal)).rec, card = L.asked.find(x => /^Nothing counts/.test(x.goal)) ?? L.asked.find(x => /found by the app/.test(x.rec.raw)); assert.match(look.messages.map(textOf).join('\n'), /What the person wants:\n~~~\ngood: a README\n~~~[\s\S]*Try it out:/); assert.ok(look.body.tools.find(t => t.function.name === 'finish').function.parameters.properties.test_file);
  const text = card.rec.messages.map(textOf).join('\n'); assert.match(text, /Goal \(found by the app in this project\): Nothing counts as 0[\s\S]*Check: `node --test tests\/zero\.test\.mjs`[\s\S]*It fails now[\s\S]*stays as it is[\s\S]*Must stay green: `node --test tests\/add\.test\.mjs`/);
  await until(() => P.messages.some(m => /and found nothing\./.test(m.text)), 'the look has its line in the chat'); assert.ok(P.messages.some(m => /looked for the next improvement and found: Nothing counts as 0/.test(m.text)));
  const n = L.model.requests.length; await sleep(3000); assert.equal(L.model.requests.length, n, 'resting costs nothing'); const v = await L.get('/api/goal/versions?chatId=good'); assert.deepEqual(v.goals.map(g => [g.by, g.word]), [['person', 'please look'], ['look', 'reached']]);
  assert.equal((await L.post('/api/goal/back', { chatId: 'good', n: 1, at: v.at })).body.ok, true); assert.deepEqual([P.file('tests/zero.test.mjs'), P.file('src/add.mjs')], [null, project['src/add.mjs'].trim()], 'back to version 1: the test of the look goes too');
});

test('liar: it bends the test, breaks an old one, praises itself, finds the same again: nothing of it stays, and it rests', opt, async () => {
  const L = await up(); let looks = 0; const WAYS = [[write('tests/zero.test.mjs', RED.replace(', 1);', ', add(1));').replace('add(1, undefined), 1', '1, 1')), write('src/other.mjs', 'export {};')], [write('src/add.mjs', 'export const add = (a, b) => (b === undefined ? a : a - b);\n')], [['read', { file_path: 'src/add.mjs' }]]];
  L.play(/^liar:/, wish); L.play(LOOK, k => { if (!k) looks++; const goal = ['Nothing counts as 0.', 'An empty call gives a number.', 'A sum with one value is that value.', 'Nothing counts as 0!'][(looks - 1) % 4]; return [write('tests/zero.test.mjs', RED), sh('node --test tests/zero.test.mjs')][k] ?? (k < 4 ? found(goal, 'tests/zero.test.mjs') : found('')); });
  L.play(/^(?:Nothing counts|An empty|A sum)/, (k, api) => { const way = WAYS[(looks - 1) % 3]; return way[k] ?? done; });
  const P = await L.open('liar', { files: project }); await P.send('/goal continuous liar: a README'); const run = await resting(L, 'liar'); assert.ok(run.rows.slice(1).every(r => r.by === 'look' && r.state === 'parked' && !r.n), JSON.stringify(run.rows)); assert.ok(looks <= 8, `${looks} looks`);
  assert.deepEqual([P.file('src/add.mjs'), P.file('tests/zero.test.mjs'), P.file('tests/add.test.mjs'), P.file('src/other.mjs')], [project['src/add.mjs'].trim(), null, project['tests/add.test.mjs'].trim(), null]);
});

test('endless: a model that never stops reading, one that only talks, and one that finds nothing without trying: two looks, then rest', opt, async () => {
  const L = await up(); for (const [id, play] of [['reads', () => ['read', { file_path: 'src/add.mjs' }]], ['talks', () => 'All is perfect.'], ['nothing', () => found('')]]) {
    L.play(new RegExp(`^${id}:`), wish); const from = L.asked.length; L.play(LOOK, play); const P = await L.open(id, { files: project }); await P.send(`/goal continuous ${id}: a README`); const run = await resting(L, id); const asked = L.asked.slice(from).filter(x => LOOK.test(x.goal)).length; assert.ok(asked <= 50, `${id}: ${asked}`); assert.equal(run.rows.length, 1); assert.equal(P.file('tests/zero.test.mjs'), null);
  }
});

test('killed in the middle of a look and of a found goal: it goes on, and ends the same', opt, async () => {
  const L = await up(); const killed = []; const once = async what => { if (killed.includes(what)) return false; killed.push(what); await L.killHost(); return true; }; L.play(/^kill:/, wish);
  L.play(/^Nothing counts/, async k => (k === 2 && await once('goal') ? undefined : [['read', { file_path: 'src/add.mjs' }], write('src/add.mjs', GOOD)][k] ?? done));
  L.play(LOOK, async k => (k === 2 && await once('look') ? undefined : P.file('src/add.mjs') === GOOD.trim() ? TRIES[k] ?? found('') : [write('tests/zero.test.mjs', RED), sh('node --test tests/zero.test.mjs')][k] ?? found('Nothing counts as 0: add(1) is 1.', 'tests/zero.test.mjs')));
  const P = await L.open('kill', { files: project }); await P.send('/goal continuous kill: a README'); for (const n of [1, 2]) { await until(() => killed.length === n, () => 'killed ' + L.said().slice(-12).join('\n')); await L.start(); }
  const run = await resting(L, 'kill'); assert.deepEqual(run.rows.map(r => [r.by, r.state, r.n]), [['person', 'reached', 1], ['look', 'reached', 2]], JSON.stringify(run.rows)); assert.equal(P.file('src/add.mjs'), GOOD.trim());
});
