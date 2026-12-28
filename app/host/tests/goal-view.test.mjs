// One object says how the goals of a chat stand (goal-view.mjs): the bar, the answer to "/goal" and the line under a reply come from it, and every sentence of it is in every language.
import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdirSync, mkdtempSync, readFileSync, readdirSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { build } from 'esbuild';
import { createGoalChain } from '../server/agent/goal-chain.mjs';
import { createPoints } from '../server/agent/goal-points.mjs';
import { ending, endOf, reason, sameGoal, viewOf, wordOf } from '../server/agent/goal-view.mjs';
import { judge, planCommand, runCheck } from '../server/agent/check-runner.mjs';
import { passNow } from '../server/agent/goal-gate.mjs';
import { answerLines, parseGoals, refuse } from '../server/agent/goal-words.mjs';
const root = fileURLToPath(new URL('..', import.meta.url)), opts = { mode: 'bypass' }, rest = ms => new Promise(r => setTimeout(r, ms));
const done = x => ({ end: 'ended', phase: 'complete', label: 'proved', why: 'seen', files: [], ...x }), bad = x => ({ end: 'ended', phase: 'blocked', code: 'idle', files: [], ...x });
function setup(t, play, more = {}) {
  const dir = mkdtempSync(join(tmpdir(), 'view-')), folder = join(dir, 'p'); mkdirSync(folder); let n = 0;
  const chain = createGoalChain({ root: join(dir, 'data'), runGoal: async o => play(o, ++n), ...more }); t.after(() => { chain.close(); rmSync(dir, { recursive: true, force: true, maxRetries: 5 }); });
  return { chain, put: text => chain.command('c', text, { dir: folder, opts }), rests: async () => { for (let i = 0; i < 400 && ['working', 'waiting'].includes(chain.get('c')?.state); i++) await rest(5); return chain.view('c'); } };
}

test('one word for each goal, and only a goal that a check stands behind is reached', () => {
  const word = (state, more, run = 'done') => wordOf({ state, ...more }, run);
  assert.deepEqual(['proved', 'own', 'broke', 'look'].map(label => word('reached', { label })), ['reached', 'reached', 'reached', 'please look']); assert.equal(word('answered', { label: 'answer' }), 'please look');
  assert.deepEqual(['stuck', 'question', 'idle', 'same-failure', 'crash', 'loop'].map(end => word('parked', { end })), ['needs you', 'needs you', ...Array(4).fill('not reached')]); assert.equal(word('dropped'), 'cleared');
  assert.deepEqual(['working', 'waiting', 'paused'].map(run => word('working', {}, run)), ['works', 'waits', 'paused']);
  assert.deepEqual(endOf({ label: null, code: 'stuck', note: 'the key' }), { state: 'parked', why: 'It needs a person: the key' }); assert.equal(endOf({ label: 'answer', why: 'x' }).state, 'answered');
});

test('the worst end of a finished list stands in the bar; nothing is left to press but Remove', async t => {
  for (const [ends, want] of [[[done(), done()], ['reached', 'two', 'complete']], [[done({ label: 'look' }), done()], ['please look', 'one', 'complete']], [[bad({ note: 'No.' }), done()], ['not reached', 'one', 'blocked']], [[bad({ code: 'stuck' }), bad()], ['needs you', 'one', 'blocked']]]) {
    const L = setup(t, (o, n) => ends[n - 1]); L.put('1. one\n2. two'); const v = await L.rests(); assert.deepEqual([v.word, v.objective, v.phase], want); assert.deepEqual([v.can, v.open], [{ pause: false, resume: false, edit: false }, 0]);
    assert.equal(L.put('pause'), 'No goal is running.'); assert.match(L.put('resume'), /^There is no goal to continue/); await assert.rejects(L.chain.pause('c'), /No goal is running/); assert.equal(L.chain.get('c').state, 'done', 'the word did nothing, as it said'); assert.doesNotMatch(L.put('status'), /Done|Working/);
  }
  const L = setup(t, () => bad({ files: ['a.txt'] })); L.put('one'); const v = await L.rests(); assert.deepEqual([v.word, v.can.resume, v.why], ['not reached', false, 'It stopped working'], 'the last goal left its changes: nothing waits behind it, so there is nothing to resume');
  const M = setup(t, (o, n) => (n === 1 ? bad() : done())); M.put('old'); assert.equal((await M.rests()).word, 'not reached'); M.put('new'); const w = await M.rests(); assert.deepEqual([w.word, w.objective], ['reached', 'new'], 'an end of an earlier list stays in the rows, the bar is about the last one');
});

test('while something is open the bar shows that goal, its reason, its buttons and what comes next', async t => {
  let free, hinder = null; const L = setup(t, (o, n) => (n === 1 ? done() : new Promise(r => { free = r; })), { ready: () => hinder }); L.put('old'); await L.rests(); hinder = 'Waiting for your message to be answered'; L.put('1. first\n2. second'); await rest(30);
  let v = L.chain.view('c'); assert.deepEqual([v.word, v.objective, v.why, v.can.pause, v.can.resume], ['waits', 'first', hinder, true, false]); assert.equal(v.open, 2); assert.match(v.id, /\.2\.2$/, 'run, list, goal');
  const M = setup(t, (o, n) => (n === 1 ? done() : new Promise(r => { free = r; }))); M.put('1. first\n2. second\n3. third'); for (let i = 0; i < 200 && !free; i++) await rest(5); v = M.chain.view('c');
  assert.deepEqual([v.word, v.objective, v.phase, v.step.index, v.can.pause], ['works', 'second', 'active', 2, true]); assert.deepEqual(v.run.rows.map(r => [r.seq, r.text, r.word]), [[1, 'first', 'reached'], [2, 'second', 'works']]); assert.ok(v.run.rows.every(r => r.since > 0)); assert.equal(v.open, 2);
  M.put('pause'); v = M.chain.view('c'); assert.deepEqual([v.word, v.why, v.can.pause, v.can.resume], ['paused', 'You paused it', false, true]); assert.match(M.put('status'), /^Paused: You paused it\. Goal 2: second\. Step 0 of 40\nGoal 1 reached: first/); free({ end: 'stopped' });
});

test('the line under a reply says how the goal ended; a goal that goes on in a new session has none', async t => {
  const lines = [], L = setup(t, (o, n) => { const r = [{ code: 'steps-used', progress: true, note: 'x' }, { code: 'steps-used', note: 'x' }][n - 1]; o.onCall('end', r); lines.push(o.closing()); return bad(r); }); L.put('big'); await L.rests();
  assert.equal(lines[0], null); assert.deepEqual([lines[1].missed, lines[1].line.text], [true, 'Goal 1 not reached: big (All steps are used: x)']); assert.match(L.put('status'), /Goal 1 not reached: big \(All steps are used: x\)/);
  const row = L.chain.rows.goals(L.chain.get('c').id)[0]; for (const [state, phase] of [['parked', 'missed'], ['kept', 'missed'], ['reached', undefined]]) { L.chain.rows.putGoal({ ...row, state, label: 'look' }); assert.equal(L.chain.replay('c', row.requestId).at(-1).goalPhase, phase, state); }
  let guarded; const M = setup(t, o => { guarded = [o.closing(null), o.closing('goal-failures')]; return bad({ code: 'loop' }); }); M.put('a'); await M.rests(); assert.equal(guarded[0], null); assert.match(guarded[1].line.text, /not reached: a \(It went in circles/);
});

test('a goal is open before the page hears of it: no event shows the end before it, and a write that fails leaves nothing open', async t => {
  const heard = [], L = setup(t, () => done(), { tell: run => heard.push([L.chain.view('c').word]) }); L.put('1. one\n2. two'); await L.rests(); assert.ok(heard.length > 4); const w = heard.map(x => x[0]); assert.ok(w.indexOf('reached') > w.lastIndexOf('works'), String(w));
  const M = setup(t, () => done()), real = M.chain.rows.putGoal; let no = 0; M.chain.rows.putGoal = g => { if (!no++) throw Object.assign(new Error('full'), { code: 'ENOSPC' }); return real(g); }; M.put('one'); for (let i = 0; i < 200 && !no; i++) await rest(5); await rest(20); const v = M.chain.view('c'); assert.deepEqual([v.word, v.open, M.chain.goalOf('c')], ['waits', 1, null]);
});

test('a finished run gives the bar to a goal of the old kind and keeps its versions, its unseen ends and its news; an open one does not', async t => {
  let free; const heard = [], L = setup(t, (o, n) => (n === 1 ? bad({ note: 'No.' }) : new Promise(r => { free = r; })), { tell: run => heard.push(run.gave) }); L.put('one'); await L.rests(); assert.deepEqual(L.chain.missed().map(m => [m.chatId, m.at === L.chain.view('c').since, m.said[0].text]), [['c', true, 'one: It stopped working: No.']]);
  const tx = L.chain.rows.tx; L.chain.rows.tx = () => { throw new Error('disk full'); }; L.chain.giveWay('c'); L.chain.rows.tx = tx; assert.equal(L.chain.view('c'), null, 'also when the disk is full'); assert.equal(L.chain.get('c'), null); assert.equal(L.chain.answer('c', 'status', { dir: null, opts }), null, 'words after /goal go to the other goal'); assert.equal(L.chain.typed('c', 'pause'), null);
  assert.equal(L.chain.unseen().length, 1); assert.match(L.chain.news('c').text, /Goal 1 not reached/); assert.deepEqual(L.chain.missed(), []); const n = heard.length; L.chain.queued('c', [{ id: '1', text: 'x' }]); assert.equal(heard.length, n, 'the bar is not taken back'); assert.deepEqual(L.chain.waiting(), [], 'words behind the other goal go with that one');
  const kept = { id: '2', text: 'held words', held: true }; L.chain.queued('c', [kept, { id: '1', text: 'x' }]); assert.deepEqual(L.chain.waiting(), [{ chat: 'c', queue: [kept] }]); L.chain.queued('c', []); assert.deepEqual(L.chain.waiting(), [], 'taken back or sent: they do not come again with the next start of the app');
  L.chain.giveWay('c', true); assert.deepEqual([L.chain.view('c').word, L.chain.missed().length], ['not reached', 1], 'the other goal is over: the finished run has its bar again'); L.chain.giveWay('c'); L.chain.giveWay('c'); assert.equal(L.chain.view('c'), null);
  L.put('two'); for (let i = 0; i < 200 && !free; i++) await rest(5); L.chain.giveWay('c'); const v = L.chain.view('c'); assert.deepEqual([v.word, v.objective, v.run.rows.length], ['works', 'two', 2], 'a new goal has the bar again, and an open run keeps it'); free(bad());
});

test('a question that waits in a run that gave way: a yes starts nothing beside the goal that has the bar now, and later the run has the bar again', async t => {
  let old = null, n = 0; const L = setup(t, () => (n++ ? new Promise(() => {}) : bad({ code: 'question', note: 'Which name?' })), { busy: () => old }); L.put('one'); await L.rests(); const [g] = L.chain.rows.goals(L.chain.get('c').id); L.chain.rows.putGoal({ ...g, end: 'ask' }); L.chain.rows.putAsk({ id: 'q', run: g.run, goal: g.id, seq: 1, key: null, at: 1, state: 'open', text: 'Which name?' });
  const yes = () => L.chain.page('answer', { chatId: 'c', id: 'q', yes: true, text: 'Anna' }); L.chain.giveWay('c'); old = 'A goal of the old kind is still open'; await assert.rejects(yes(), /old kind/); await rest(20); assert.deepEqual([L.chain.view('c'), n], [null, 1]);
  old = null; assert.equal((await yes()).goal.word, 'works'); for (let i = 0; i < 200 && n < 2; i++) await rest(5); assert.equal(n, 2);
});

test('the words behind the goals are held when the person stops, pauses or removes them, not when the app pauses or a goal ends', async t => {
  let held = 0, end; const L = setup(t, () => new Promise(r => { end = r; }), { holdWords: () => { held++; } }), next = async () => { end = null; for (let i = 0; i < 200 && !end; i++) await rest(5); }; L.put('1. one\n2. two\n3. three'); await next(); end(done()); await next(); assert.equal(held, 0);
  L.put('stop after this goal'); end(done()); await L.rests(); assert.deepEqual([held, L.chain.get('c').state], [0, 'paused'], 'the goal ended as always'); L.put('resume'); await next(); await L.chain.pause('c', 'Goals are off'); assert.equal(held, 0, 'the app paused it'); end({ end: 'stopped' }); await rest(10);
  L.put('resume'); await next(); L.put('pause'); assert.ok(held); end({ end: 'stopped' }); await rest(10); L.put('resume'); await next(); held = 0; L.put('clear'); assert.ok(held); end({ end: 'stopped' });
  const M = setup(t, () => new Promise(r => { end = r; }), { holdWords: () => { held++; } }); end = null; M.put('one'); for (let i = 0; i < 200 && !end; i++) await rest(5); M.put('pause'); end(done()); for (let i = 0; i < 200 && M.chain.view('c').open; i++) await rest(5); assert.equal(M.chain.get('c').state, 'paused', 'its last goal ended in the moment of the pause');
  held = 0; M.chain.giveWay('c'); M.chain.giveWay('c', true); assert.equal(held, 0, 'a list that is over holds no words: they may stand behind another goal by now');
});

test('another chat has had a goal in the folder of a finished list: no end and no change of the mode holds the words of that chat, Remove does', async t => {
  let held = []; const L = setup(t, () => done(), { holdWords: chat => held.push(chat) }), { folder } = (L.put('one'), await L.rests(), L.chain.get('c')); L.chain.command('d', 'two', { dir: folder, opts }); for (let i = 0; i < 400 && L.chain.view('d').open; i++) await rest(5); assert.equal(L.chain.get('c').freed, true);
  L.chain.giveWay('c'); L.chain.giveWay('c', true); L.chain.mode('c', 'manual'); assert.deepEqual([L.chain.view('c').word, held], ['reached', []], 'they stand behind the goal that the model set, or wait for the page'); await L.chain.clear('c'); assert.deepEqual(held, ['c']);
});

test('a dialog that stands open: new words are for one goal, Pause and Remove for its list', () => {
  assert.ok(sameGoal('r.1.2', 'r.1.2', true)); assert.ok(!sameGoal('r.1.2', 'r.1.3', true)); assert.ok(sameGoal('r.1.2', 'r.1.3')); assert.ok(!sameGoal('r.1.2', 'r.3.3')); assert.ok(!sameGoal('q.1.2', 'r.1.2')); assert.ok(!sameGoal('another', 'r.1.2'));
});

test('a damaged run, a goal that was taken back, the time of the end', () => {
  const run = { id: 'r', list: [], seq: 2, listFrom: 1, since: 5, hurt: true, at: 1 }, past = [{ seq: 1, text: 'a', state: 'reached', label: 'own', why: 'w', endedAt: 7, n: 1 }, { seq: 2, text: 'b', state: 'reached', label: 'own', why: 'w', endedAt: 9, n: 2 }], view = (more, p = past) => viewOf({ ...run, ...more }, { state: 'paused', why: 'The rules are missing', g: null, past: p, steps: 40 });
  assert.deepEqual([view().word, view().phase, view().why, view().since], ['needs you', 'paused', 'The rules are missing', 5]); const v = view({ hurt: false }); assert.deepEqual([v.word, v.objective, v.since, v.run.rows.map(r => r.word)], ['reached', 'a', 7, ['reached', 'taken back']]); assert.equal(view({ hurt: false }, [past[1]]).word, 'taken back');
});

test('the reasons of the gate, of a check, of /goal and of the saved versions are in every language', async () => {
  const locales = join(root, 'src/locales'), bare = s => s.replace(/\{\d*\}/g, '{}'), keys = new Set(readdirSync(locales).filter(f => /(^|-)en\.json$/.test(f)).flatMap(f => Object.values(JSON.parse(readFileSync(join(locales, f), 'utf8')))).map(bare));
  // Sentences that go to the model, to the log or to the SQL file, and those that are put together from pieces: the pieces are asked below.
  const other = /^(?:"\) \{|Make this check pass|This must be true|The app ended suddenly$|The person stopped it for a while$|The same call came again and again$|The app did not answer, so|Nothing was (?:run|done): the person|The files could not be saved(?: before this step|$)|This check cannot run without the person|An earlier check fails now|Goal state for|Three replies in a row|The goal has ended\.$|Another chat went first$|The host does not know|The side folder lies|Steps to reproduce|No module named|\{\}n|(?:SELECT|DELETE|PRAGMA|UPDATE|CREATE|INSERT) )/, pieces = /\$\{|^\{\}[.,]? (?:It was there|Your files|but the end|The old state|No check guards|\{\} characters)|^(?:Could not (?:go on|look)|Another program holds a file\. Close it, then the goal goes on: |No test ran\.\{\}|An installed package was \{\}|The number went|This folder|No check for goal|The app then says|The (?:goal|rules) ha(?:s|ve)$|The goal wrote|Nobody can tell|The saved (?:list|goal in work))/, left = [];
  // Long literals, and then all in their order: a short one ('judge') before a sentence shifts the quotes of the first way.
  for (const f of ['goal-gate', 'check-runner', 'plain-gate', 'goal-chain', 'goal-words', 'project-saves', 'plugins/strata-goal']) for (const row of readFileSync(join(root, 'server/agent', f + '.mjs'), 'utf8').split('\n')) if (!/^\s*(?:\/\/|\*|\/\*)/.test(row))
    for (const m of [8, 0].flatMap(n => [...row.matchAll(new RegExp(['\'', '"', '`'].map(q => `${q}((?:[^${q}\\\\]|\\\\.){${n},})${q}`).join('|'), 'g'))])) { const s = bare((m[1] ?? m[2] ?? m[3]).replace(/\.\$\{r\.limit \?\? ''\}/g, '.').replace(/\\(.)/g, '$1').replace(/\$\{(?:[^{}]|\{[^{}]*\})*\}/g, '{}')); if (/^(?:[A-Z"]|\{\}|package\.json)/.test(s) && (s.match(/ [a-z]{2,}/g)?.length ?? 0) > 1 && !other.test(s) && !pieces.test(s) && !keys.has(s)) left.push(`${f}: ${s}`); }
  assert.deepEqual(left, []);
  const hung = (out, before, words) => runCheck({ command: 'node a.mjs', root, limitMs: 1000, before, exec: async () => ({ exit: null, out, err: '', timedOut: true }) }).then(r => { assert.match(r.first, words); return `The check cannot run: ${r.first}`; }), ran = '# tests 3\n# pass 2\n# fail 1\n# cancelled 0\n# skipped 0\n# todo 0\n';
  const say = [await hung('', null, /in time\. The limit was 1 s\.$/), await hung('file 7. Two', { state: 'passed', ms: 4000, failed: [] }, /The limit was 1 s\. Before the work it took 4 s\. Its last line: file 7\. Two$/), await hung(ran, null, /^The tests ended \(2 passed, 1 failed\).*The limit was 1 s\.$/), ...['', 'half'].map(out => `The same failure three times: ${judge({ exit: null, out, err: '' }).first}`),
    'It stopped by itself. Nothing checked it.', 'It stopped by itself. npm test failed and passes now', 'The same failure three times: Nothing was done.', 'All steps are used: A program that the project needs is missing: tsc', 'The same failure three times: package.json has no such script.', 'All steps are used: No test ran.', 'The token limit of one session is used: my tools/run.exe was not found.', 'This goal breaks the engine: The model did not answer: 500', planCommand('"my tools/run.exe" --x', { root }).error,
    ...['It stopped by itself. New test: a.test.mjs', 'The check could not run: tsc was not found.', 'The check could not run: a.sh cannot be started by itself here. Write the program in front of it.', 'The check could not run: No test ran. Error: Cannot find module x', 'The goal wrote in a test file: a.mjs. The check could not run: No test ran.', 'The saved files alone do not pass the check: No test ran.', 'Still red, as before: No test ran. Error: Cannot find module x', 'a.mjs cannot be read by its program: SyntaxError: x'].flatMap(w => [w, `It stopped by itself. ${w}`]).slice(1),
    ...['steps-used', 'tokens-used', 'same-failure', 'cut-replies', 'check-cannot-run'].flatMap(code => [judge({ error: 'spawn EPERM' }).first, 'C:/tools/a.exe was not found.', 'No test ran. Error: Cannot find module x'].map(note => endOf({ code, note }).why)),
    'tools/check.mjs was written by this goal', 'You changed a.mjs meanwhile, and this check is red: node b.mjs', 'The check of goal 2 is gone: tests/x.test.mjs', '1 failing test now passes: a', '2 failing tests now pass: a, b. Still red, as before: c', 'The goal wrote in a test file: a.mjs. 2 failing tests now pass: a, b', 'The goal wrote in a test file: a.mjs. 1 failing test now passes: a', 'Nobody can tell if this test was red before: a', 'An installed package was changed: a', 'An installed package was added, and no list of packages names it: a', 'The number went from 12 to 8 ms', 'The number went from 12 to 8 ms. No check guards the rest', 'The number went from 12 to 8. The old state could not be measured again',
    'Without the new test files only 1 of 2 tests run, or not all of them pass', 'Without the new test files the check does not pass', 'The check cannot run: The check did not end in time.', 'The check could not run: The check did not end in time. Its last line: a', 'The check cannot run: tsc was not found. It was there at the start.', 'The check could not run: No test ran.',
    'Could not go on: The saved copy of a.mjs is damaged. /goal resume goes on from the files as they are now', 'Could not go on: This folder is a whole drive. Choose the folder of one project.', 'This folder has more than 20000 files, most of them in a, b.', 'This folder has 3.1 GB of files, most of them in a.', 'You stopped it, but the end of the session was not confirmed: The model did not answer',
    'The saved list of goals was damaged. Goals, rules and checks of it may be missing. Write the goals and the rules again', 'The saved list of goals was damaged. Goals, rules and checks of it may be missing. /goal resume goes on with what is left. Write the rest again', 'The saved goal in work was damaged. Its changes are still in your files. Write it again', 'Its saved row was damaged',
    ...['npm test | tee a', 'A=1 npm test', 'echo a', 'npm "test', 'npm test\nx', 'cd .. && node a'].map(c => planCommand(c, { root }).error), ...[{ goals: [] }, { goals: [], ticked: 2 }, { goals: [{ text: 'x'.repeat(9000) }] }, { goals: [{ text: 'a' }, { text: 'x'.repeat(9000) }] }, { goals: [{ text: 'a' }], rules: ['x'.repeat(9000)] }, { goals: [{ text: 'a', check: 'x'.repeat(600) }] }].map(w => refuse({ rules: [], ...w }))];
  const built = await build({ stdin: { contents: "export * from './src/lib/i18n'; export * from './src/lib/app-lines';", resolveDir: root }, bundle: true, write: false, format: 'esm', platform: 'node', loader: { '.json': 'json' } }), P = await import(`data:text/javascript;base64,${Buffer.from(built.outputFiles[0].text).toString('base64')}`);
  for (const l of ['zh', 'ja', 'de', 'es', 'ru', 'pt', 'ko', 'fr', 'he']) { await P.setTranslationLanguage(l); for (const s of say) { assert.ok(s); const words = P.sayLines(s, [reason(s)]); assert.notEqual(words, s, `${l}: ${s}`); assert.doesNotMatch(words, /\b(?:The|It|did|took|itself|such|a signal|the|were|from|with|again|before|could|cannot|still|these|and|fit|has|line|goes|Write|Setting|shell word|found|start|ran|New)\b/, `${l}: ${words}`); } }
  await P.setTranslationLanguage('de'); for (const s of ['AssertionError: expected 3 files', 'expected 3 files', '2 of 5 checks failed']) { const r = reason(`The same failure three times: ${s}`); assert.equal(P.sayLines(r.text, [r]), `Dreimal derselbe Fehler: ${s}`, 'a line of a program stays as it is'); for (const h of ['The check could not run', 'The saved files alone do not pass the check', 'Still red, as before', 'Its replies were cut again and again', 'The check cannot run']) assert.ok(P.sayLines(`${h}: ${s}`, [reason(`${h}: ${s}`)]).endsWith(`: ${s}`), `${h}: ${s}`); }
  await P.setTranslationLanguage('en');
});

test('a goal that nothing checked is not told as reached: the line says what the bar says', () => {
  const g = { seq: 1, text: 'x', state: 'reached', why: 'Nothing checked it.' };
  assert.equal(ending({ ...g, label: 'look' }).text, 'Goal 1, please look: x (Nothing checked it.)'); assert.equal(ending({ ...g, label: 'broke' }).text, 'Goal 1 reached: x (nothing broke: Nothing checked it.)');
  const long = n => `a.mjs › ${n} ` + 'reads a number with a sign '.repeat(4), all = [1, 2, 3].map(long), why = passNow(all, [...all.slice(0, 2), 'b']); for (const label of ['proved', 'look']) assert.ok(ending({ ...g, label, why }).text.endsWith(', b)'), `${label}: the names are cut, not the sentence: a cut one is in no word list`);
  const file = 'packages/host/tests/settings/providers.test.mjs › '; assert.equal(passNow([file + 'saves a key', file + 'refuses an empty key'], ['c › adds']), '2 failing tests now pass: …t/tests/settings/providers.test.mjs › saves a key, …ettings/providers.test.mjs › refuses an empty key. Still red, as before: c › adds', 'a long name keeps its end: the test, not the file');
  assert.equal(ending({ ...g, label: 'look', unsaved: 'This folder is a whole drive.' }).values[1].key, 'This folder is a whole drive.');
  assert.match(answerLines(parseGoals('a')).map(l => l.text).join(' '), /says "Please look" instead of "Reached"\./, 'the words of the bar');
});

test('what a check printed is never told as words of the model, on the page of the goals and in a reply that a page reads later', async t => {
  const note = 'a.test.mjs › reads: AssertionError: ' + 'one two three four '.repeat(12), dir = mkdtempSync(join(tmpdir(), 'view-')), rows = { failed: 'no rows', goals: () => ['same-failure', 'steps-used', 'tokens-used', 'cut-replies', 'check-cannot-run', 'stuck', 'question', null].map((end, i) => ({ seq: i + 1, text: 'x', state: end ? 'parked' : 'reached', end, note, why: end ? endOf({ code: end, note }).why : 'seen', endedAt: 1 })) }, points = createPoints({ root: dir, rows }); t.after(() => { points.close(); rmSync(dir, { recursive: true, force: true, maxRetries: 5 }); });
  assert.deepEqual((await points.list({ id: 'r', base: null })).goals.map(g => !!g.note), [false, false, false, false, false, true, true, true]);
  for (const [code, told] of [['same-failure', false], ['question', true]]) { const L = setup(t, () => bad({ code, note, requestId: 'r1' })); L.put('one'); await L.rests(); assert.equal(L.chain.replay('c', 'r1')[1].content.startsWith(note), told, code); assert.match(L.chain.replay('c', 'r1')[1].content, /\*Goal 1 not reached: one/); }
});

test('every sentence that the app writes about goals has a key, and is another one in each of the nine languages', async () => {
  const locales = join(root, 'src/locales'), keys = new Set(readdirSync(locales).filter(f => /(^|-)en\.json$/.test(f)).flatMap(f => Object.values(JSON.parse(readFileSync(join(locales, f), 'utf8')))));
  const read = f => readFileSync(join(root, 'server', f), 'utf8').replaceAll('\r\n', '\n'), chain = read('agent/goal-chain.mjs'), view = read('agent/goal-view.mjs'), host = read('index.mjs'), ready = host.slice(host.indexOf('  ready: run => {'), host.indexOf('  // One tiny question before each try'));
  const all = (s, re) => [...s.matchAll(re)].map(m => m[1]), block = (s, from) => s.slice(s.indexOf(from), s.indexOf(';\n', s.indexOf(from)));
  const said = new Set([...all(block(view, 'const WHY ='), /: '([^']+)'/g), ...all(block(view, 'const LABEL ='), /: '([^']+)'/g), ...all(block(view, 'const HEADS ='), /'([^']+)'/g), ...all(view, /NONE = '([^']+)'|NOTHING = '([^']+)'/g), ...all(view, /\bline\('((?:Goal)[^']+)'/g),
    ...all(block(chain, 'const NARROW ='), /'([^']+)'/g), ...all(chain, /line\('([^']+)'/g), 'The pictures of this goal could not be handed over.', ...all(chain, /to\(run, '(?:paused|waiting)', '([A-Z][^']+)'/g), ...all(chain, /return '([A-Z][^']+)'/g), ...all(chain, /\? '((?:The|Going)[^']+)'/g), ...all(chain, /: '(The project[^']+|Going on[^']+)'/g), ...all(ready, /return '([A-Z][^']+)'/g), ...all(read('agent/goal-turn.mjs'), /broken\([^\n]*?'([A-Z][^']{8,})'/g), ...all(read('agent/goal-words.mjs'), /(?:line|put)\((?:wait \? )?'([^'{][^']+|\{0\}[^']+)'/g), 'The picture goes along.', 'The {0} pictures go along.',
    ...all(read('agent/plain-gate.mjs'), /: '([A-Z][^']+\.)'/g), ...all(chain, /(?:OFF|NO_RUN) = '([^']+)'/g), 'You paused it', 'You stopped it', 'The model does not answer'].filter(Boolean)); assert.ok(said.size > 55, String(said.size));
  assert.deepEqual([...said].filter(s => !keys.has(s)), [], 'sentences without a key');
  const built = await build({ stdin: { contents: "export * from './src/lib/i18n'; export * from './src/lib/app-lines';", resolveDir: root }, bundle: true, write: false, format: 'esm', platform: 'node', loader: { '.json': 'json' } });
  const P = await import(`data:text/javascript;base64,${Buffer.from(built.outputFiles[0].text).toString('base64')}`);
  const ends = [ending({ seq: 2, text: 'fix.', state: 'parked', why: 'It needs a person: I need the key. Now.' }), ending({ seq: 1, text: 'x', state: 'reached', label: 'look', why: 'Its own test passes: a.test.mjs' }), reason('You stopped it, but the end of the session was not confirmed: gone'), reason('The check could not run: "Run commands" is turned off in Settings, Tools.')];
  for (const l of ['zh', 'ja', 'de', 'es', 'ru', 'pt', 'ko', 'fr', 'he']) {
    await P.setTranslationLanguage(l); for (const s of said) assert.notEqual(P.tr(s), s, `${l}: ${s}`);
    const [a, b, c, d] = ends.map(x => P.sayLines(x.text, [x])); assert.match(a, /I need the key\. Now\./); assert.doesNotMatch(a, /needs a person|not reached/, l); assert.doesNotMatch(b, /passes|please|reached/, l); assert.match(b, /a\.test\.mjs/); assert.doesNotMatch(c, /You |the end/, l); assert.doesNotMatch(d, /could not|turned off/, l);
  }
  await P.setTranslationLanguage('en');
});
