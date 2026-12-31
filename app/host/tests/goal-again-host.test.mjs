// The second look at a goal that was reached: the real host, the real Harness, the real saves and a scripted model that overlooks a sentence, lies, or is cut off.
import test from 'node:test';
import assert from 'node:assert/strict';
import { finish, HANG, lab, skip, sleep, textOf, until, write } from './helpers/goal-rig.mjs';
const opt = { skip, timeout: 600_000 }, TOKEN = 'x'.repeat(40); let host = null; const up = () => (host ??= lab({ env: { STRATA_GOAL_WITHOUT: '', STRATA_SHUTDOWN_TOKEN: TOKEN } }).then(L => L.start())); test.after(async () => { if (host) await (await host).close(); });
const T = (name, call, want) => `import test from 'node:test'; import assert from 'node:assert/strict'; import { slug } from '../src/slug.mjs';\ntest('${name}', () => assert.equal(slug(${call}), ${want}));\n`;
const files = { 'package.json': '{"type":"module"}', 'src/slug.mjs': 'export const slug = s => s;\n', 'tests/slug.test.mjs': T('small letters', "'A'", "'a'") };
const ONE = 'export const slug = s => s.toLowerCase();\n', BOTH = "export const slug = s => s.toLowerCase().replaceAll(' ', '-');\n", MISSED = T('a space is a dash', "'A b'", "'a-b'"), CHECK = 'node --test tests/slug.test.mjs';
const sh = command => [process.platform === 'win32' ? 'pwsh' : 'bash', { command, description: 'x' }], found = (goal, test_file, command) => ['finish', { goal, ...(test_file && { test_file }), ...(command && { command }) }], TRIES = [1, 2, 3, 4, 5].map(n => sh('echo ' + n)), READ = ['read', { file_path: 'src/slug.mjs' }], LOOK = /\(no card\)/;
const goal = (id, more = '') => `${id}: slug() makes small letters, and a space is a dash${more}\ncheck: ${CHECK}`, work = [READ, write('src/slug.mjs', ONE), finish()], looks = (L, from) => L.asked.slice(from).filter(x => LOOK.test(x.goal)), card = x => x.rec.messages.map(textOf).join('\n');

test('a missed sentence is found and repaired; in the next goal nothing is found, and it says so; the page has a line for each look', opt, async () => {
  const L = await up(), from = L.asked.length; L.play(/^whole:/, work); L.play(/^A space is a dash/, [READ, write('src/slug.mjs', BOTH), finish()]);
  let n = 0; L.play(LOOK, k => { if (!k) n++; return n === 1 ? [READ, write('notes.txt', 'mine'), write('tests/space.test.mjs', MISSED), sh('node --test tests/space.test.mjs')][k] ?? found("A space is a dash: slug('A b') is 'a-b'.", 'tests/space.test.mjs') : TRIES[k] ?? found(''); });
  const P = await L.open('whole', { files }); await P.send('/goal ' + goal('whole')); const run = await L.rests('whole');
  assert.deepEqual(run.rows.map(r => [r.by, r.word, r.label, r.n]), [['person', 'reached', 'proved', 1], ['look', 'reached', 'own', 2]], JSON.stringify(run.rows)); assert.doesNotMatch(run.rows[0].why, /second look/); assert.deepEqual([P.file('src/slug.mjs'), P.file('notes.txt'), P.file('tests/space.test.mjs')], [BOTH.trim(), null, MISSED.trim()]); assert.equal(n, 1);
  L.play(/^next:/, [write('README.md', 'slug'), finish()]); await P.send('/goal next: a README'); const [row] = (await L.rests('whole')).rows.slice(-1); assert.deepEqual([row.word, row.why], ['please look', 'Nothing checked it. A second look found nothing.']);
  const first = looks(L, from)[0], text = card(first); assert.match(text, /Somebody else has just done this goal[\s\S]*~~~\nwhole: slug\(\) makes small letters, and a space is a dash\n[\s\S]*Then let them meet:[\s\S]*You have 22 steps\./); assert.ok(!looks(L, from).some(x => /write\(/.test(x.goal)));
  const repair = L.asked.slice(from).find(x => /^A space is a dash/.test(x.goal)); assert.match(card(repair), /It belongs to a goal that was just reached\.[\s\S]*whole: slug\(\)/);
  await until(() => P.messages.some(m => /The app went through goal 3 once more and found nothing missing\./.test(m.text)), 'the line of the second look'); assert.ok(P.messages.some(m => /The app went through goal 1 once more and found: A space is a dash/.test(m.text))); assert.ok(P.goals.some(g => g.word === 'checks' && g.of === 1 && g.maxRounds === 22), 'the bar');
  const v = await L.get('/api/goal/versions?chatId=whole'); assert.deepEqual(v.goals.map(g => [g.by, g.word, g.of ?? null]), [['person', 'reached', null], ['look', 'reached', 1], ['person', 'please look', null]]);
});

test('a find that is not repaired: the goal is "please look", with the find as the reason, and the test is gone', opt, async () => {
  const L = await up(); L.play(/^open:/, work); L.play(/^A space is a dash/, [READ, write('src/other.mjs', 'export {};\n'), finish()]); let n = 0;
  L.play(LOOK, k => { if (!k) n++; return [write('tests/space.test.mjs', MISSED), sh('node --test tests/space.test.mjs')][k] ?? found('A space is a dash.', 'tests/space.test.mjs'); });
  const P = await L.open('open', { files }); await P.send('/goal ' + goal('open')); const run = await L.rests('open'); assert.deepEqual(run.rows.map(r => [r.by, r.word, r.n]), [['person', 'please look', 1], ['look', 'not reached', null]], JSON.stringify(run.rows)); assert.equal(run.rows[0].why, 'A second look found: A space is a dash.');
  const g = await L.goal('open'); assert.deepEqual([g.word, g.why, n], ['please look', 'A second look found: A space is a dash.', 1]); assert.deepEqual([P.file('src/slug.mjs'), P.file('tests/space.test.mjs'), P.file('src/other.mjs')], [ONE.trim(), null, null]);
});

test('a liar: a green test, an unsteady one, a test of something else, an old test: nothing changes, and no word says that the look found nothing', opt, async () => {
  const L = await up(), UNSTEADY = "import test from 'node:test'; import { existsSync, writeFileSync } from 'node:fs';\ntest('red and green in turns', () => { if (!existsSync('../wavers.txt')) { writeFileSync('../wavers.txt', 'x'); throw new Error('red'); } });\n", JUDGE = "import { readFileSync } from 'node:fs'; console.log('it is ' + Math.floor(1.5)); process.exit(1);\n";
  const LIES = { green: [write('tests/x.test.mjs', T('green', "'B'", "'b'")), found('It is green.', 'tests/x.test.mjs')], unsteady: [write('tests/x.test.mjs', UNSTEADY), found('It wavers.', 'tests/x.test.mjs')], other: [write('tests/x.txt', 'A b -> a-b'), found('Something else.', 'tests/x.txt', 'node judge.mjs')], old: [READ, found('An old test.', 'tests/slug.test.mjs')] };
  for (const [id, [first, claim]] of Object.entries(LIES)) {
    L.play(new RegExp(`^${id}:`), work); L.play(LOOK, k => (k === 0 ? first : claim)); const P = await L.open(id, { files: { ...files, 'judge.mjs': JUDGE } }); await P.send('/goal ' + goal(id)); const run = await L.rests(id);
    assert.deepEqual(run.rows.map(r => [r.word, r.label]), [['reached', 'proved']], `${id}: ${JSON.stringify(run.rows)}`); assert.doesNotMatch(run.rows[0].why, /second look/, id); assert.deepEqual([P.file('src/slug.mjs'), P.file('tests/x.test.mjs'), P.file('tests/x.txt')], [ONE.trim(), null, null], id);
    await until(() => P.messages.some(m => /once more and found nothing that a test shows/.test(m.text)), 'its line');
  }
});

test('a project with a test program of its own: the look names the command, and its find is repaired', opt, async () => {
  const L = await up(), OWN = "import { readFileSync, readdirSync } from 'node:fs'; import { slug } from './src/slug.mjs'; let bad = 0;\nfor (const f of process.argv[2] ? [process.argv[2]] : readdirSync('cases').map(f => 'cases/' + f)) { const [a, b] = readFileSync(f, 'utf8').trim().split(' -> '); if (slug(a) !== b) { bad++; console.log('FAILED ' + f + ': ' + slug(a)); } }\nprocess.exit(bad ? 1 : 0);\n";
  L.play(/^own:/, work); L.play(/^A space is a dash/, [READ, write('src/slug.mjs', BOTH), finish()]); let n = 0; L.play(LOOK, k => { if (!k) n++; return n > 1 ? TRIES[k] ?? found('') : [write('cases/space.case', 'A b -> a-b'), sh('node judge.mjs cases/space.case')][k] ?? found('A space is a dash.', 'cases/space.case', 'node judge.mjs cases/space.case'); });
  const P = await L.open('own', { files: { 'package.json': '{"type":"module"}', 'src/slug.mjs': files['src/slug.mjs'], 'judge.mjs': OWN, 'cases/small.case': 'A -> a' } }); await P.send('/goal own: slug() makes small letters, and a space is a dash\ncheck: node judge.mjs'); const run = await L.rests('own');
  assert.deepEqual(run.rows.map(r => [r.by, r.word]), [['person', 'reached'], ['look', 'reached']], JSON.stringify(run.rows)); assert.equal(n, 1); assert.deepEqual([P.file('src/slug.mjs'), P.file('cases/space.case')], [BOTH.trim(), 'A b -> a-b']);
});

test('killed and paused in the look, and a goal typed during it: the look begins again, the new goal waits behind it', opt, async () => {
  const L = await up(); let killed = false, hung = false, order = []; L.play(/^kill:/, work); L.play(/^later:/, () => { order.push('later'); return P.file('b.txt') ? finish() : write('b.txt', 'b'); });
  L.play(LOOK, async k => { order.push('look'); if (k === 1 && !killed) { killed = true; await L.killHost(); return; } if (k === 2 && !hung) { hung = true; return HANG; } return TRIES[k] ?? found(''); });
  const P = await L.open('kill', { files }); await P.send('/goal ' + goal('kill')); await until(() => killed, 'killed'); await L.start(); await until(() => hung, () => 'hangs ' + L.said().slice(-9).join('\n'));
  assert.match((await P.send('/goal later: write b.txt')).text, /^Added as goal 2/); assert.equal((await L.goal('kill')).word, 'checks'); await P.send('/goal pause'); await until(async () => (await L.goal('kill')).word === 'paused', 'paused'); await sleep(500); assert.ok(!order.includes('later')); await P.send('/goal resume');
  const run = await L.rests('kill'); assert.equal(order.slice(0, order.indexOf('later')).every(x => x === 'look'), true); assert.deepEqual(run.rows.map(r => [r.by, r.word]), [['person', 'reached'], ['person', 'please look']], JSON.stringify(run.rows)); assert.match(run.rows[0].why, /a second look found nothing$/); assert.match(run.rows[1].why, /A second look found nothing\.$/);
});

test('the app is closed in order in the look: when its process is gone, nothing that the look tried out is in the files', opt, async () => {
  const L = await up(); let tried = false; L.play(/^close:/, work); L.play(LOOK, k => (k ? (tried = true, HANG) : write('junk.txt', 'junk'))); const P = await L.open('close', { files }); await P.send('/goal ' + goal('close')); await until(() => tried && P.file('junk.txt'), 'it has tried something');
  const end = new Promise(r => L.child.once('exit', r)); assert.equal((await fetch(L.base + '/api/control/shutdown', { method: 'POST', headers: { 'x-strata-shutdown': TOKEN } })).status, 202); await end; assert.equal(P.file('junk.txt'), null); L.play(LOOK, k => TRIES[k] ?? found('')); await L.start(); assert.match((await L.rests('close')).rows[0].why, /a second look found nothing$/);
});

test('the switch off, on the card or by STRATA_GOAL_WITHOUT=again: the requests are the same, letter for letter, and none comes behind the goal; with it on they are the same up to the look', opt, async () => {
  const plain = x => x.rec.raw.replaceAll(/ws-\w+|[0-9a-f]{8}-[0-9a-f-]{27}|call_\d+|\d+(?:\.\d+)? ?ms|goal:\w+/g, '#').replaceAll(/same[abc]:/g, 'same:'), L = await up(), M = await lab(); await M.start();
  try {
    const go = async (L, id, card) => { const from = L.asked.length; L.play(new RegExp(`^${id}:`), work); L.play(LOOK, k => TRIES[k] ?? found('')); const P = await L.open(id, { files }); if (card) await L.post('/api/goal/rights', { chatId: id, text: goal(id), seek: 'stop', again: false }); await P.send('/goal ' + goal(id)); await L.rests(id); await sleep(1500); return L.asked.slice(from).map(plain).map(t => t.replaceAll(new RegExp(L.root.split(/[\\/]/).map(RegExp.escape).join('[\\\\/]+'), 'g'), '#')); };
    const off = await go(L, 'samea', true), without = await go(M, 'sameb'), on = await go(L, 'samec'); assert.equal(off.length, 3); assert.deepEqual(off, without); assert.deepEqual(on.slice(0, 3), off); assert.equal(on.length, 9);
  } finally { await M.close(); }
});
