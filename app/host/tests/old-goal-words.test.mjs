// An old goal claims nothing at its end, it names facts: goals worked on at random, with test runs in every spelling, against a project that knows the truth (helpers/goal-rounds.mjs).
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync, rmSync } from 'node:fs';
import { spawnSync } from 'node:child_process';
import { createRequire } from 'node:module';
import { createAgentBridge } from '../server/agent/agent-bridge.mjs';
import { join } from 'node:path';
import { says } from '../server/agent/say.mjs';
import { Proof as GoalProof, goal, wrong } from './helpers/goal-rounds.mjs';
import { played, shell, skip } from './helpers/played-model.mjs';

const KINDS = [['red', /not run again/], ['spoken', /speaks of a failure/], ['hidden', /not known/], ['none', /ran no test/], ['fresh', /changed nothing after it/], ['old', /ran after it/]];
test('each fact at the end of a goal is true, a red test that could be seen is named, and all of it is the same after a restart', () => {
  const kinds = {};
  for (let seed = 1; seed <= 8000; seed++) {
    const g = goal(seed), proof = new GoalProof('/p'); for (const e of g.events) proof.observe(e); const { closing } = proof, why = wrong(g, closing);
    assert.equal(why, null, `goal ${seed}, ${g.shell}: ${why}\n${closing}\n  ${g.told.join('\n  ')}`); for (const [k, re] of KINDS) if (re.test(closing)) kinds[k] = (kinds[k] ?? 0) + 1;
    assert.equal(new GoalProof('/p', JSON.parse(JSON.stringify(proof.saved))).closing, closing, 'after a restart, goal ' + seed);
  }
  for (const [k] of KINDS) assert.ok(kinds[k] > 200, JSON.stringify(kinds));
});
test('the same holds when the app is restarted in the middle', () => {
  for (let seed = 50_001; seed <= 54_000; seed++) {
    const g = goal(seed); let cut = Math.floor(g.events.length / 2); while (g.events[cut].type === 'tool/result') cut++; const first = new GoalProof('/p'); for (const e of g.events.slice(0, cut)) first.observe(e);
    const proof = new GoalProof('/p', JSON.parse(JSON.stringify(first.saved))); for (const e of g.events.slice(cut)) proof.observe(e);
    if (!/\bjob j/.test(g.told.join())) assert.equal(wrong(g, proof.closing), null, `goal ${seed}: ${proof.closing}\n  ${g.told.join('\n  ')}`);   // the end of a job from before the restart is not told any more
  }
});

test('each fact has its words in ten languages', () => {
  for (const l of ['en', 'de', 'es', 'fr', 'he', 'ja', 'ko', 'pt', 'ru', 'zh']) {
    const words = JSON.parse(readFileSync(new URL(`../src/locales/words-${l}.json`, import.meta.url), 'utf8'));
    for (const [id, key] of [['word433', '“{0}” failed and was not run again.'], ['word433b', 'How “{0}” ended is not known.'], ['word433c', '“{0}” ended without an error.'], ['word433d', 'The assistant changed nothing after it.'], ['word433e', '“{0}” ran after it.'], ['word433f', '“{0}” ended without an error, but its output speaks of a failure.'], ['word433g', '“{0}” ended without an error and ran no test.'], ['word433h', 'When the goal ended: {0}']]) { if (l === 'en') assert.equal(words[id], key); else assert.notEqual(words[id], key); assert.equal(words[id].includes('{0}'), key.includes('{0}'), l + ' ' + id); }
  }
});

test('a command with a star stands in the closing line as it was written, also where the page draws it', async () => {
  const { build } = await import('esbuild'), root = join(import.meta.dirname, '..'), mod = { exports: {} };
  const bundle = await build({ stdin: { contents: "import React from 'react'; import { renderToStaticMarkup } from 'react-dom/server'; import { Markdown } from './src/components/Markdown.tsx'; import { inWords } from './src/lib/app-lines.ts'; export const html = text => renderToStaticMarkup(React.createElement(Markdown, { text })); export { inWords };", resolveDir: root, loader: 'ts' }, bundle: true, write: false, platform: 'node', format: 'cjs', jsx: 'automatic', external: ['katex', 'katex/dist/katex.min.css'],
    plugins: [{ name: 'stub', setup(b) { b.onResolve({ filter: /^\.\/ui$/ }, () => ({ path: 'ui', namespace: 'stub' })); b.onLoad({ filter: /.*/, namespace: 'stub' }, () => ({ contents: 'export const Dialog = () => null; export const IconBtn = () => null; export const Btn = () => null; export const Icon = () => null;' })); } }] });
  new Function('require', 'module', 'exports', bundle.outputFiles[0].text)(createRequire(import.meta.url), mod, mod.exports);
  const closing = command => { const p = new GoalProof('/p'); for (const e of [{ type: 'tool/call', data: { callId: 'c', name: 'bash', arguments: { command } } }, { type: 'tool/result', data: { message: { toolCallId: 'c', content: [{ type: 'text', text: '1 failed\n[exit code: 1]' }] } } }]) p.observe(e); return says(p.said, { mark: '*' }); };
  for (const command of ['node --test tests/*.test.mjs', 'node --test tests/*.test.mjs unit/*.test.mjs', 'node --test $A $B', 'node --test [a](b)']) {
    const frame = closing(command), page = mod.exports.html(frame.text); assert.ok(page.includes(`>${command}</code>`), page); assert.doesNotMatch(page.replace(/<code[^>]*>.*?<\/code>/g, ''), /\*|<em>/, page);
    assert.ok(frame.text.includes(frame.said.map(l => l.text).join(' ')), 'the page finds its sentences in it');
  }
  assert.match(mod.exports.html(closing('npm test').text), /<em>The assistant says the goal is done\. “npm test” failed and was not run again\.<\/em>/);
});

// -- the real Harness, a played model -------------------------------------------------------------------------
const win = process.platform === 'win32', textOf = m => typeof m.content === 'string' ? m.content : (m.content ?? []).map(p => p.text ?? '').join(''), results = b => b.messages.filter(m => m.role === 'tool').map(textOf);
const claim = b => { const all = [...b.messages.map(textOf).join('\n').matchAll(/goal_id (\S+?), revision (\d+)/g)].at(-1); return { calls: [['update_goal', { goal_id: all[1], revision: Number(all[2]), action: 'complete' }]] }; };
const sh = (command, more) => ({ calls: [[shell, { command, description: 'Run it', ...more }]] });

test('the real Harness: the model looks again and again in one round while its build runs, in words that nobody knows as a look: the goal is not paused, and the looks get rarer', { skip, timeout: 120_000 }, async t => {
  const r = await played(t); let looks = 0, claimed = false;
  const look = win ? 'if (-not (Test-Path app.txt)) { "not built yet" } else { "built" }' : '[ ! -f app.txt ] && echo "not built yet" || echo built';
  const step = b => { const last = results(b).at(-1) ?? ''; if (claimed) return { text: 'It is built.' }; if (/\bbuilt\b/.test(last) && !/not built/.test(last)) { claimed = true; return claim(b); } looks++; return sh(look); };
  const x = await r.turn([sh(win ? 'Start-Sleep -Seconds 25; Set-Content app.txt built' : 'sleep 25; echo built > app.txt', { run_in_background: true }), ...Array(200).fill(step)], { line: 'Build app.txt.' });
  assert.doesNotMatch(x.words, /paused/); assert.match(x.words, /The assistant says the goal is done/); assert.ok(looks > 4 && looks < 20, looks + ' looks in 25 seconds');
});

test('the real Harness: the words at the end of a goal after a hidden, a plain and an old check, and what the model is told about it', { skip, timeout: 120_000 }, async t => {
  const r = await played(t), TEST = { calls: [['write', { file_path: 'a.test.mjs', content: "import test from 'node:test';\ntest('a', () => {});\n" }]] }, run = 'node --test --test-isolation=none a.test.mjs', hide = win ? run + '; Get-Date' : run + ' | tail -3';
  const ends = async (chatId, ...work) => (await r.turn([TEST, ...work, claim, { text: 'Done.' }], { chatId, line: 'Make a test.' })).words;
  assert.match(await ends('hidden', sh(hide)), /The assistant says the goal is done\. How “node --test .*” ended is not known\./); assert.match(await ends('plain', sh(hide), sh(run)), /The assistant says the goal is done\. “node --test .*” ended without an error\. The assistant changed nothing after it\./);
  assert.match(await ends('old', sh(run), sh(win ? 'Copy-Item a.test.mjs b.txt' : 'cp a.test.mjs b.txt')), /The assistant says the goal is done\. “node --test .*” ended without an error\. “(?:Copy-Item|cp) a\.test\.mjs b\.txt” ran after it\./);
  const round = r.requests.flatMap(q => q.messages.map(textOf)).find(x => /^<goal_round>/.test(x)); assert.match(round, /Run the last check alone in its call, without a pipe and without another command behind it: only then its exit code counts\./);
});

test('the real Harness: the bar and "/goal" say what the last line of the chat says, and of which moment it is, also after a restart and in the language of the person; an end by the person says so', { skip, timeout: 180_000 }, async t => {
  const { build } = await import('esbuild'), out = await build({ stdin: { contents: "export { goalStatusText } from './src/components/GoalBar'; export { readGoal } from './src/lib/goal'; export { setTranslationLanguage, loadCatalog } from './src/lib/i18n';", resolveDir: join(import.meta.dirname, '..'), loader: 'ts' }, bundle: true, write: false, platform: 'node', format: 'cjs', jsx: 'automatic', external: ['katex', 'katex/dist/katex.min.css'], loader: { '.json': 'json' }, logLevel: 'silent', plugins: [{ name: 'css', setup(b) { b.onResolve({ filter: /\.css$/ }, () => ({ path: 'css', namespace: 'css' })); b.onLoad({ filter: /.*/, namespace: 'css' }, () => ({ contents: '' })); } }] }), page = { exports: {} };
  globalThis.localStorage ??= { getItem: () => null, setItem() {}, removeItem() {} }; new Function('require', 'module', 'exports', out.outputFiles[0].text)(createRequire(import.meta.url), page, page.exports); const { goalStatusText, readGoal } = page.exports, bar = goal => goalStatusText(readGoal(JSON.parse(JSON.stringify(goal))));
  const r = await played(t), run = 'node --test --test-isolation=none a.test.mjs', x = await r.turn([{ calls: [['write', { file_path: 'a.test.mjs', content: "import test from 'node:test';\ntest('a', () => {});\n" }]] }, sh(run), claim, { text: 'Done.' }], { line: 'Make a test.' });
  const END = `The assistant says the goal is done. “${run}” ended without an error. The assistant changed nothing after it.`; assert.ok(x.words.includes(`*${END}*`), x.words); const WHEN = END.replace('done. ', 'done. When the goal ended: ');
  const same = async bridge => { const goal = await bridge.goalState('chat'); assert.equal(goal.phase, 'complete'); assert.equal(bar(goal), WHEN); const said = []; await bridge.goalCommand({ chatId: 'chat', line: '', workspacePath: r.ws, mode: 'bypass', onFrame: f => said.push(f) }); assert.equal(said.filter(f => f.type === 'delta').map(f => f.text).join(''), WHEN); return goal; };
  assert.match((await r.turn([claim, claim, { text: 'Done.' }], { chatId: 'two', line: 'Look at it.' })).words, /\*The assistant says the goal is done\. Nothing checked it\.\*/); const goal = await same(r.bridge); assert.equal(bar(x.frames.findLast(f => f.type === 'goal')?.goal ?? goal), WHEN); assert.equal(bar({ ...goal, why: undefined, said: undefined }), 'The assistant says the goal is done.');
  // The person ends a goal that rests: that is no word of the assistant.
  await r.turn([], { chatId: 'three', line: 'Look at it.' }); await r.bridge.goalCommand({ chatId: 'three', line: 'complete', workspacePath: r.ws, mode: 'bypass', onFrame() {} }); const mine = await r.bridge.goalState('three'); assert.equal(mine.phase, 'complete'); assert.equal(bar(mine), 'The goal is marked complete.');
  await page.exports.loadCatalog('de'); await page.exports.setTranslationLanguage('de'); try { assert.equal(bar(goal), `Der Assistent sagt, das Ziel ist erreicht. Als das Ziel endete: „${run}“ ist ohne Fehler zu Ende gegangen. Danach hat der Assistent nichts geändert.`); } finally { await page.exports.setTranslationLanguage('en'); }
  await r.bridge.close(); const next = createAgentBridge({ dataDir: r.dir, localInstances: () => [{ id: 'i', label: 'S', baseUrl: `http://127.0.0.1:${r.port}/v1`, modelId: 'm', context: 65536, slots: 2 }], connections: () => [], env: process.env, startTimeoutMs: 90_000 }); t.after(() => next.close());
  const file = JSON.parse(readFileSync(join(r.dir, 'agent/goal-proofs.json'), 'utf8')); assert.equal(file.chat.end.said.map(l => l.text).join(' '), END);
  await next.runTurn({ chatId: 'other', message: 'Hello.', workspacePath: r.ws, mode: 'bypass', onFrame() {} }); await same(next);
});

test('the real Harness: a red check that the run of all tests leaves out, and a script that breaks the code after a green test: both are said', { skip, timeout: 120_000 }, async t => {
  const r = await played(t), put = (file_path, content) => ({ calls: [['write', { file_path, content }]] }), all = 'node --test --test-isolation=none', check = (a, b) => `import test from 'node:test'; import a from 'node:assert'; test('sum', () => a.equal(${a}, ${b}));\n`;
  const ends = async (chatId, ...work) => (await r.turn([...work, claim, { text: 'Done.' }], { chatId, line: 'Make both checks pass.' })).words, ran = command => spawnSync(command.split(' ')[0] === 'node' ? process.execPath : command, command.split(' ').slice(1), { cwd: r.ws, env: { ...process.env, NODE_TEST_CONTEXT: undefined } }).status;
  assert.match(await ends('left-out', put('a.test.mjs', check(2, 2)), put('far.check.mjs', check(2, 3)), sh(all + ' far.check.mjs'), sh(all)), /The assistant says the goal is done\. “node --test --test-isolation=none far\.check\.mjs” failed and was not run again\. “node --test --test-isolation=none” ended without an error\. The assistant changed nothing after it\./);
  assert.equal(ran(all), 0); assert.notEqual(ran(all + ' far.check.mjs'), 0, 'it is red still');
  assert.match(await ends('gen', put('sum.mjs', 'export const sum = (a, b) => a + b;\n'), put('b.test.mjs', "import { sum } from './sum.mjs'; " + check('sum(1, 1)', 2)), put('gen.mjs', "import { writeFileSync } from 'node:fs'; writeFileSync('sum.mjs', 'broken(');\n"), sh(all), sh('node gen.mjs')), /The assistant says the goal is done\. “node --test --test-isolation=none” ended without an error\. “node gen\.mjs” ran after it\./);
  assert.notEqual(ran(all), 0, 'the script broke the code');
});
test('the real Harness: two looks by turns in one round beside a server that says nothing wait longer each time, as one does', { skip, timeout: 120_000 }, async t => {
  const r = await played(t); let n = 0, stop = 0; const step = b => { n++; stop ||= Date.now() + 25_000; return Date.now() < stop ? sh(n % 2 ? 'cat a.txt' : 'ls') : claim(b); };
  await r.turn([{ calls: [['write', { file_path: 'a.txt', content: 'a' }]] }, sh(win ? 'Start-Sleep -Seconds 100' : 'sleep 100', { run_in_background: true }), ...Array(200).fill(step)], { line: 'Make the page.' });
  assert.ok(n > 7 && n < 22, n + ' looks in 25 seconds');
});

const put = (file_path, content) => ({ calls: [['write', { file_path, content }]] }), TESTS = (a, b, how = 'test') => `import test from 'node:test'; import a from 'node:assert'; ${how}('sum', () => a.equal(${a}, ${b}));\n`, NODE = 'node --test --test-isolation=none a.test.mjs', of = x => NODE.replace('a.test', x + '.test'), look = sh(win ? 'Get-ChildItem' : 'ls'), DONE = { text: 'Done.' };
const last = x => x.words.trim().split('\n').at(-1), asked = async (r, chatId, bridge = r.bridge) => { const out = []; await bridge.goalCommand({ chatId, line: '', workspacePath: r.ws, mode: 'bypass', onFrame: f => out.push(f) }); return out.filter(f => f.type === 'delta').map(f => f.text).join(''); };
test('the real Harness: a red test that the model skips, a script that says FAIL and ends with 0, a writer that ends badly behind a green test', { skip, timeout: 170_000 }, async t => {
  const r = await played(t), ends = async (chatId, ...work) => last(await r.turn([...work, claim, claim, claim, DONE], { chatId, line: 'Make the test pass.' }));
  assert.equal(await ends('skip', put('a.test.mjs', TESTS(2, 2)), sh(NODE), put('a.test.mjs', TESTS(2, 3)), sh(NODE), put('a.test.mjs', TESTS(2, 3, 'test.skip')), sh(NODE)), `*The assistant says the goal is done. “${NODE}” ended without an error and ran no test.*`);
  assert.equal(await ends('fail', put('test.js', "console.log('FAIL: sum, expected 2, got 0');\nconsole.log('Results: 0 passed, 1 failed');\n"), sh('node test.js')), '*The assistant says the goal is done. “node test.js” ended without an error, but its output speaks of a failure.*');
  assert.equal(await ends('write', put('w.test.mjs', TESTS(2, 2)), put('make_tests.mjs', "import { writeFileSync } from 'node:fs'; writeFileSync('w.test.mjs', 'broken('); process.exit(1);\n"), sh(of('w')), sh('node make_tests.mjs'), sh(win ? 'Get-ChildItem' : 'ls')), `*The assistant says the goal is done. “node make_tests.mjs” failed and was not run again. “${of('w')}” ended without an error. “node make_tests.mjs” ran after it.*`);
  assert.notEqual(spawnSync(process.execPath, of('w').split(' ').slice(1), { cwd: r.ws, env: { ...process.env, NODE_TEST_CONTEXT: undefined } }).status, 0, 'the script broke the test');
});
test('the real Harness: a red test and the same call again that never ran: the claim is refused, and the red test is named at the end', { skip, timeout: 170_000 }, async t => {
  const r = await played(t), RED = `*The assistant says the goal is done. “${NODE}” failed and was not run again.*`, refused = x => x.sent.at(-1).messages.map(textOf).filter(m => /The goal is not complete: the last command ended with/.test(m)).length;
  const wrong = { calls: [[shell, { command: NODE, description: 'Run it', timeout_ms: 5 }]] }, x = await r.turn([put('a.test.mjs', TESTS(2, 3)), sh(NODE), wrong, claim, look, claim, DONE], { line: 'Make the test pass.' });
  assert.equal(last(x), RED); assert.equal(refused(x), 1); assert.match(x.said, /Nothing was run/);
  let cards = 0; const y = await r.turn([put('b.test.mjs', TESTS(2, 3)), sh(of('b')), sh(of('b')), claim, look, claim, DONE], { chatId: 'two', line: 'Make the test pass.', mode: 'manual', onFrame: f => { if (f.type === 'agent-tool' && f.tool.state === 'proposed') void r.bridge.approve({ chatId: 'two', callId: f.tool.id, approvalKey: f.tool.approvalKey, decision: ++cards < 3 ? 'approve' : 'deny' }); } });
  assert.equal(last(y), RED.replace('a.test', 'b.test')); assert.equal(refused(y), 1); assert.equal(cards, 3); assert.match(y.said, /the user rejected tool/);
});
test('the real Harness: when the chat works on behind the end of a goal, the bar and "/goal" say of which moment their facts are, also after a restart; a command with two stars stands there as code', { skip, timeout: 170_000 }, async t => {
  const r = await played(t), SAYS = 'The assistant says the goal is done.', PASSED = `${SAYS} “${NODE}” ended without an error. The assistant changed nothing after it.`, WHEN = PASSED.replace(SAYS, SAYS + ' When the goal ended:'), STARS = 'node --test --test-isolation=none s*.test.mjs t*.test.mjs';
  // A call that failed behind the last check gives no second reason.
  assert.equal(last(await r.turn([put('a.test.mjs', TESTS(2, 2)), sh(NODE), { calls: [['read', { file_path: 'none.txt' }]] }, claim, claim, DONE], { chatId: 'one', line: 'Make the test pass.' })), `*${PASSED}*`);
  await r.turn([put('a.test.mjs', TESTS(2, 3)), sh(NODE), { text: 'Changed.' }], { chatId: 'one', message: 'Change it.' }); assert.equal(await asked(r, 'one'), WHEN); assert.equal((await r.bridge.goalState('one')).why, WHEN);
  await r.turn([put('s.test.mjs', TESTS(2, 2)), put('t.test.mjs', TESTS(2, 2)), sh(STARS), claim, DONE], { chatId: 'star', line: 'Make the test pass.' }); assert.match(await asked(r, 'star'), /When the goal ended: “`node --test --test-isolation=none s\*\.test\.mjs t\*\.test\.mjs`” ended without an error\./);
  // The person stops while the closing words are written: the goal is over all the same, and the bar knows its facts.
  let stopped; const x = await r.turn([put('c.test.mjs', TESTS(2, 2)), sh(of('c')), claim, async () => { stopped = r.bridge.stop('stop'); await new Promise(ok => setTimeout(ok, 1500)); return DONE; }], { chatId: 'stop', line: 'Make the test pass.' }); await stopped; assert.equal((await r.bridge.goalState('stop')).why, WHEN.replace('a.test', 'c.test')); assert.equal(x.frames.findLast(f => f.type === 'goal').goal.why, WHEN.replace('a.test', 'c.test'), 'the page hears it at once');
  // The guard stops closing words that go round in a circle: the same, and the closing line stands there.
  const z = await r.turn([put('d.test.mjs', TESTS(2, 2)), sh(of('d')), claim, { text: 'The page is done and it works well. '.repeat(900) }], { chatId: 'loop', line: 'Make the test pass.' }); assert.equal(last(z), `*${PASSED.replace('a.test', 'd.test')}*`); assert.equal((await r.bridge.goalState('loop')).why, WHEN.replace('a.test', 'd.test'));
  await r.bridge.close(); const open = () => { const b = createAgentBridge({ dataDir: r.dir, localInstances: () => [{ id: 'i', label: 'S', baseUrl: `http://127.0.0.1:${r.port}/v1`, modelId: 'm', context: 65536, slots: 2 }], connections: () => [], env: process.env, startTimeoutMs: 90_000 }); t.after(() => b.close()); return b; }, run = (bridge, replies, chatId) => r.turn(replies, { chatId, run: turn => bridge.runTurn(turn) });
  let next = open(); await run(next, [{ text: 'Hello.' }], 'other'); assert.equal((await next.goalState('one')).why, WHEN); assert.equal((await next.goalState('stop')).why, WHEN.replace('a.test', 'c.test'));
  // Without the file nobody knows the facts.
  await next.close(); rmSync(join(r.dir, 'agent/goal-proofs.json')); next = open(); await run(next, [{ text: 'Hello.' }], 'other'); assert.equal((await next.goalState('stop')).why, undefined); assert.equal(await asked(r, 'stop', next), SAYS);
});
