// Tests of check-runner.mjs. Real programs, real folders. Python cases are skipped when there is no Python on PATH. What a check gets and its time: goal-check-time.test.mjs.
import test, { describe, mock } from 'node:test';
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { chmodSync, existsSync, mkdirSync, readFileSync, readdirSync, readlinkSync, statSync, symlinkSync, writeFileSync } from 'node:fs';
import { userInfo } from 'node:os';
import { delimiter, dirname, join } from 'node:path';
import { farScripts, isTestSide, judge, makeSide, parseCommand, planCommand, readFailure, scriptText, testTotals } from '../server/agent/check-runner.mjs';
import { dropSide, nodeExec } from './helpers/node-exec.mjs';
import { WIN, PY, T, base, env, project, put, run } from './helpers/goal-check-rig.mjs';

/** The part of a checkpoint store that the side folder needs. */
const store = join(base, 'blobs'); mkdirSync(store);
const blob = h => join(store, h), lay = async (side, files) => { for (const [f, h] of files) { mkdirSync(dirname(join(side, f)), { recursive: true }); writeFileSync(join(side, f), readFileSync(blob(h))); } };
const scan = root => { const m = new Map(), walk = rel => { for (const e of readdirSync(join(root, rel), { withFileTypes: true })) { const r = rel ? rel + '/' + e.name : e.name; if (e.isDirectory()) { if (!['node_modules', '.venv', '.git'].includes(e.name)) walk(r); } else if (e.isFile()) { const b = readFileSync(join(root, r)), h = createHash('sha256').update(b).digest('hex'); if (!existsSync(blob(h))) writeFileSync(blob(h), b); m.set(r, h); } } }; walk(''); return m; };

describe('command', () => {
  test('one program with quoted arguments', () => {
    assert.deepEqual(parseCommand('node --test "tests/a b.mjs" --x=\'1 2\'').argv, ['node', '--test', 'tests/a b.mjs', '--x=1 2']);
    assert.deepEqual(parseCommand(String.raw`node -e "f(\"x\")" "C:\my dir\" z`).argv, ['node', '-e', 'f("x")', String.raw`C:\my dir` + '\\', 'z']); assert.ok(parseCommand(String.raw`node -e "say \"hi\" now"`).error, 'what cannot be told is refused, never cut');
    assert.deepEqual(parseCommand('cd "packages/a b" && npm test'), { argv: ['npm', 'test'], dir: 'packages/a b' });
    for (const [c, dir] of [['cd ./web/ && npm test', 'web'], ['cd web && cd api && npm test', 'web/api'], ...(WIN ? [['cd /d C:\\p\\web && npm test', 'C:/p/web'], ['cd packages\\a; npm test', 'packages/a']] : [])]) assert.deepEqual(parseCommand(c), { argv: ['npm', 'test'], dir }, c);
    assert.deepEqual(parseCommand('npm run x -- --flag "ä ö" 2>&1').argv, ['npm', 'run', 'x', '--', '--flag', 'ä ö']);
    for (const [c, dir, rest = 'npm test'] of [['npm --prefix web test', 'web'], ['npm test --prefix=./web/ -- --prefix x', 'web', 'npm test -- --prefix x'], ['cd a && npm -C ../b test', 'b'], ['pnpm -C web test --dir x', 'web', 'pnpm test --dir x'], ['yarn --cwd "a b" test', 'a b', 'yarn test'], ['node --prefix web', '.', 'node --prefix web']]) assert.deepEqual(parseCommand(c), { argv: rest.split(' '), dir }, c);
  });
  test('everything that needs a shell is refused', () => {
    for (const c of ['npm test; echo ok', 'npm test | tail -5', 'npm test || true', 'npm test > o.txt', 'node a.mjs\nnode b.mjs', 'A=1 npm test', 'Test-Path a.txt', 'exit 0', 'echo ok', 'node "$x"', 'node "a', '', 'node $(x)']) assert.ok(parseCommand(c).error, c);
  });
  test('a program that is not there, a folder outside, a file of the project that is not there', async () => {
    const root = project({ 'a.mjs': '' });
    const a = await run(root, 'no-such-program --x'); assert.deepEqual([a.state, a.cause, a.fixable], ['unknown', 'missing-program', false]);
    const b = await run(root, 'cd ../x && node a.mjs'); assert.deepEqual([b.state, b.cause], ['unknown', 'bad-command']);
    const c = await run(root, './node_modules/.bin/tool run'); assert.deepEqual([c.state, c.cause, c.fixable], ['unknown', 'missing-file', true]);
    const d = await run(root, './node_modules/.bin/tool run', { before: { state: 'passed', ms: 10 } }); assert.deepEqual([d.state, d.cause], ['failed', 'missing-file']);
  });
  test('a planted npm.cmd in the project is not taken', { skip: !WIN }, () => {
    const root = project({ 'npm.cmd': '@exit /b 0' }); const p = planCommand('npm test', { root, env: { ...env, PATH: '.' + delimiter + env.SystemRoot } }); assert.equal(p.cause, 'missing-program'); assert.match(p.error, /write \.\/npm/);
  });
  const tool = '@node -p "7" %*\r\n', exe = n => (WIN ? n + '.cmd' : n), lay = (root, f) => { put(root, f, WIN ? tool : '#!/bin/sh\necho 7\n'); if (!WIN) chmodSync(join(root, f), 0o755); };
  test('a tool of the project: also from the folder above, and before the one of the computer', async () => {
    const root = project({ 'web/ä b/a.mjs': '' }); lay(root, exe('node_modules/.bin/vite-äst')); lay(root, exe('node_modules/.bin/node'));
    assert.equal((await run(root, 'cd "web/ä b" && vite-äst')).text.trim(), '7'); assert.match(planCommand('node a.mjs', { root, env }).argv.join(' '), /node_modules/);
    const above = join(root, 'web'); assert.equal(planCommand('vite-äst', { root: above, env }).cause, 'missing-program', 'never above the project');
    if (WIN) assert.equal(planCommand(`cd "${join(above, 'ä b').toUpperCase()}" && vite-äst`, { root: above, env }).cause, 'missing-program', 'nor with its name in other letters');
  });
  test('Python: the one of the project under every name, never the word that only opens the Store', () => {
    const root = project({ '.venv/pyvenv.cfg': '', 'api/a.py': '' }), at = join(root, '.venv', WIN ? 'Scripts/python.exe' : 'bin/python'); put(root, WIN ? '.venv/Scripts/python.exe' : '.venv/bin/python', '');
    for (const c of ['python -m pytest', 'python3 -m pytest', 'cd api && python3 -m pytest']) assert.equal(planCommand(c, { root, env }).argv?.[0].toLowerCase(), at.toLowerCase(), c);
    if (!WIN) return; const apps = join(project({}), 'WindowsApps'), real = join(project({ 'python.exe': '' }), 'python.exe'), plan = PATH => planCommand('python3 -V', { root: project({}), env: { PATH } }); mkdirSync(apps);
    symlinkSync('C:\\x\\AppInstallerPythonRedirector.exe', join(apps, 'python3.exe'), 'junction'); assert.equal(plan(apps).cause, 'missing-program'); assert.equal(plan(apps + delimiter + dirname(real)).argv[0].toLowerCase(), real.toLowerCase());
    symlinkSync('C:\\x\\PythonSoftwareFoundation\\python.exe', join(apps, 'python.exe'), 'junction'); assert.match(plan(apps).argv[0], /WindowsApps.python\.exe$/i, 'a Python that was installed from the Store is a real one');
    const store = join(userInfo().homedir, 'AppData/Local/Microsoft/WindowsApps'); if (existsSync(join(store, 'python3.exe')) && !/PythonSoftwareFoundation/.test(readlinkSync(join(store, 'python3.exe')))) assert.equal(plan(store).cause, 'missing-program');
  });
  test('a file that cannot start by itself, and a file of the project without ./ : both say what to write', () => {
    const root = project({ 'check.py': '', 'gradlew.bat': '', 'gradlew': '' });
    if (WIN) { const a = planCommand('./check.py --all', { root, env }); assert.deepEqual([a.cause, a.fixable], ['bad-command', false]); assert.match(a.error, /python \.\/check\.py/); assert.match(planCommand('./gradlew test', { root, env }).argv.join(' '), /gradlew\.bat test$/i); }
    assert.match(planCommand('gradlew test', { root, env }).error, /write \.\/gradlew/);
  });
  test('a tool that package.json names is a thing of the project, any other one of the computer', () => {
    const root = project({ 'package.json': '{"engines":{"npm": ">=9","node":">=20"},"devDependencies":{"vitest":"1"}}', 'web/a.mjs': '' }), bare = { root, env: { PATH: '' } }, p = planCommand('cd web && vitest run', bare); assert.deepEqual([p.cause, p.fixable], ['missing-program', true]); assert.match(p.error, /package\.json names it/);
    for (const c of ['npm test', 'cypress run']) assert.deepEqual([planCommand(c, bare).cause, planCommand(c, bare).fixable], ['missing-program', false], c);
    assert.equal(planCommand('node a.mjs', bare).argv[0].toLowerCase(), process.execPath.toLowerCase(), 'the node of Strata is there on every computer');
  });
  test('a script of PowerShell', { skip: !WIN }, () => { const root = project({ 'check.ps1': '' }), a = planCommand('./check.ps1 -All', { root, env }).argv; assert.match(a[0], /powershell\.exe$/i); assert.deepEqual(a.slice(-3), ['-File', join(root, 'check.ps1'), '-All']); });
  test('a folder that only begins with two dots is inside, a real way out is not', () => {
    const root = project({ '..cache/a.mjs': '' }); assert.ok(planCommand('cd ..cache && node a.mjs', { root, env }).argv); for (const d of ['..', '../x', WIN ? 'C:/' : '/']) assert.equal(planCommand(`cd ${d} && node a.mjs`, { root, env }).cause, 'bad-command', d);
  });
});

describe('exit code', { concurrency: 3 }, () => {
  test('is the real one', async () => {
    const root = project({ 'x.cjs': 'process.exit(Number(process.argv[2]))', 'warn.cjs': 'console.error("Error: only a warning")' });
    for (const [n, state] of [[0, 'passed'], [1, 'failed'], [7, 'failed'], [255, 'failed']]) { const r = await run(root, 'node x.cjs ' + n, { repeat: false }); assert.deepEqual([r.state, r.exit], [state, n]); }
    assert.equal((await run(root, 'node warn.cjs')).state, 'passed', 'words on stderr are not a failure');
  });
  test('through a .cmd, with blanks in path and arguments', { skip: !WIN }, async () => {
    const root = project({ 'node_modules/.bin/my tool.cmd': '@node args.cjs %*\r\n@exit /b 7\r\n', 'args.cjs': 'console.log(JSON.stringify(process.argv.slice(2)))' });
    const r = await run(root, '"node_modules/.bin/my tool" "a b" --x="1 2" plain', { repeat: false });
    assert.deepEqual([r.exit, r.text.trim()], [7, '["a b","--x=1 2","plain"]']);
    assert.equal((await run(root, '"node_modules/.bin/my tool" "a&calc"')).cause, 'bad-command');
  });
});

describe('number of tests', { concurrency: 3 }, () => {
  test('node, for real', async () => {
    const root = project({ 'a.test.mjs': T + 'test("one", () => {}); test("two", () => {}); test("off", { skip: true }, () => {});' });
    for (const c of ['node --test', 'node --test --test-reporter=tap']) { const r = await run(root, c); assert.deepEqual([r.state, r.tests.ran, r.tests.skip], ['passed', 2, 1], c); }
  });
  test('green without a test is not green', async () => {
    for (const files of [{ 'a.mjs': '' }, { 'a.test.mjs': 'export const x = 1;' }, { 'my cart.test.mjs': 'export const x = 1;' }, { 's.mjs': 'process.exit(0); export const f = 1;', 'my tests/a.test.mjs': T + 'import { f } from "../s.mjs"; test("a", () => assert.equal(f, 2));' }, { 's.mjs': 'process.exit(0); export const f = 1;', 'a.test.mjs': T + 'import { f } from "./s.mjs"; test("a", () => assert.equal(f, 2));' }, { 'a.test.mjs': T + 'test("a", { skip: true }, () => {});' }])
      await Promise.all(['node --test', 'node --test --test-reporter=tap'].map(async c => {
        const root = project(files), r = await run(root, c); assert.deepEqual([r.state, r.cause, r.fixable], ['unknown', 'no-tests', true], JSON.stringify(files) + c);
        assert.equal(judge({ exit: r.exit, out: r.text }, { state: 'passed', ms: 10, tests: { ran: 1 } }).state, 'failed');
      }));
  });
  test('a program cannot print the totals of the runner', async () => {
    const root = project({ 'a.test.mjs': T + 'console.log("tests 50\\npass 50"); test("bad", () => assert.equal(1, 2));' });
    for (const c of ['node --test', 'node --test --test-reporter=tap']) assert.equal((await run(root, c, { repeat: false })).tests.ran, 1);
  });
  test('fewer tests than before is said', async () => {
    const root = project({ 'a.test.mjs': T + 'test("one", () => {});' }), r = await run(root, 'node --test', { before: { state: 'passed', ms: 10, tests: { ran: 5 } } });
    assert.equal(r.state, 'passed'); assert.match(r.warn[0], /1, it was 5/);
  });
  test('two files have a test of one name: the names tell which one, in the project and beside it', async () => {
    const files = { 'tests/cart.test.mjs': T + 'test("empty", () => assert.equal(1, 1));', 'tests/user.test.mjs': T + 'test("empty", () => assert.equal(1, 2));' };
    for (const c of ['node --test', 'node --test --test-reporter=tap']) assert.deepEqual((await run(project(files), c, { repeat: false })).failed, ['tests/user.test.mjs › 2 of 2 › empty'], c);
  });
  test('two groups of one file have a test of one name: the names tell which one', async () => {
    const files = { 'a.test.mjs': T + 'import { describe } from "node:test"; describe("cart", () => { test("empty", () => {}); test("adds", () => assert.equal(1, 2)); }); describe("user", () => { describe("old", () => { test("empty", () => assert.equal(1, 2)); }); }); test("empty", () => assert.equal(1, 2));' };
    for (const c of ['node --test', 'node --test --test-reporter=tap']) { const all = (await run(project(files), c, { repeat: false })).failed; assert.deepEqual(all.toSorted(), ['a.test.mjs › cart › adds', ...(c.endsWith('tap') ? ['a.test.mjs › empty', 'a.test.mjs › user › old › empty'] : Array(2).fill('a.test.mjs › user › old | no group › empty'))], c); }
  });
  test('red tests behind exit code 0', async () => {
    const root = project({ 'a.test.mjs': T + 'test("bad", () => assert.equal(1, 2));', 'r.cjs': 'const r = require("child_process").spawnSync(process.execPath, ["--test"], { encoding: "utf8" }); console.log(r.stdout)' });
    const r = await run(root, 'node r.cjs', { repeat: false }); assert.deepEqual([r.state, r.cause, r.exit], ['failed', 'totals', 0]);
  });
  test('python unittest, for real', { skip: !PY }, async () => {
    const good = 'import unittest\nclass T(unittest.TestCase):\n  def test_a(self): self.assertEqual(1, 1)\n';
    let r = await run(project({ 'test_a.py': good }), 'python -m unittest'); assert.deepEqual([r.state, r.tests.ran], ['passed', 1]);
    r = await run(project({ 'test_a.py': good + '  def test_b(self): self.assertEqual(1, 2)\n  @unittest.skip("x")\n  def test_c(self): pass\n' }), 'python -m unittest', { repeat: false }); assert.deepEqual([r.state, r.tests.pass, r.tests.fail, r.tests.skip], ['failed', 1, 1, 1]); assert.match(r.first, /test_b.*1 != 2/);
    r = await run(project({ 'a.py': '' }), 'python -m unittest'); assert.deepEqual([r.state, r.cause], ['unknown', 'no-tests']);
  });
  test('python -m: a module that the goal has to write is no missing program, a module that lost a part is red', { skip: !PY }, async () => {
    const say = async (files, c, o) => { const r = await run(project(files), c, { repeat: false, ...o }); return [r.state, r.cause, r.fixable]; }, before = { state: 'passed', ms: 9 };
    assert.deepEqual(await say({}, 'python -m shop.selftest'), ['unknown', 'missing-file', true]); assert.deepEqual(await say({ 'shop/__init__.py': '' }, 'python -m shop', { before }), ['failed', 'missing-file', false]);
    assert.deepEqual(await say({ 'shop/__init__.py': '', 'shop/__main__.py': 'import shop.util' }, 'python -m shop'), ['failed', 'exit', false]);
    assert.deepEqual([null, before].map(b => { const r = judge({ exit: 1, err: 'C:\\p\\python.exe: No module named pytest\n', argv: ['python', '-m', 'pytest'] }, b); return [r.state, r.cause, r.fixable, r.first]; }), [['unknown', 'missing-program', false, 'pytest is not installed.'], ['unknown', 'missing-program', true, 'pytest is not installed. It was there at the start.']]);
  });
  // Formats written down from knowledge of the tools. Most of them stand with their names and causes in goal-check-output.test.mjs.
  const samples = {
    jest: ['Test Suites: 1 failed, 1 passed, 2 total\nTests:       1 failed, 1 skipped, 8 passed, 10 total\nSnapshots:   0 total', [8, 1, 1]], pytestq: ['12 passed, 1 warning in 0.12s', [12, 0, 0]],
    cargo: ['test result: ok. 3 passed; 0 failed; 1 ignored; 0 measured; 0 filtered out; finished in 0.00s\n\ntest result: FAILED. 1 passed; 1 failed; 0 ignored; 0 measured; 0 filtered out', [4, 1, 1]], maven: ['[ERROR] Tests run: 12, Failures: 1, Errors: 1, Skipped: 2', [8, 2, 2]], mocha: ['\n  12 passing (8ms)\n  2 pending\n  1 failing\n', [12, 1, 2]], gov: ['=== RUN   TestA\n--- PASS: TestA (0.00s)\n--- FAIL: TestB (0.00s)\nFAIL\nFAIL\texample.com/x\t0.4s', [1, 1, 0]], vitestnone: ['No test files found, exiting with code 1', [0, 0, 0]],
  };
  for (const [k, [text, want]] of Object.entries(samples)) test('format: ' + k, () => { const t = testTotals(text); assert.deepEqual([t.pass, t.fail, t.skip], want); });
  test('plain scripts give no number', () => { for (const t of ['all good', 'built 12 files', 'ok', 'ok  \texample.com/x\t0.4s']) assert.equal(testTotals(t), null, t); });
});

describe('failure text', { concurrency: 3 }, () => {
  test('names, first line, key without numbers and paths, short excerpt', async () => {
    const make = n => project({ 'a.test.mjs': T + `import { total } from "./src/x.mjs"; test("group", async t => { await t.test("adds rows", () => assert.equal(total(${n}), 5)); });` + Array.from({ length: 200 }, (_, i) => `test("fine ${i}", () => {});`).join(''), 'src/x.mjs': 'export const total = x => x * 2;' });
    const a = await run(make(2), 'node --test'), b = await run(make(3), 'node --test');
    assert.equal(a.state, 'failed'); assert.match(a.first, /adds rows.*4 == 5|adds rows/); assert.equal(a.runs, 2); assert.equal(a.key, b.key); assert.ok(a.excerpt.length <= 1300, a.excerpt.length); assert.ok(a.text.length > 5000); assert.match(a.excerpt, /4 == 5|4 !== 5/); assert.doesNotMatch(a.excerpt, /node:internal/);
  });
  test('the same known failure is not run twice', async () => {
    const root = project({ 'a.cjs': 'require("fs").appendFileSync("n", "x"); console.log("Error: bad " + Math.random()); process.exit(1)' });
    const a = await run(root, 'node a.cjs'); assert.equal(a.runs, 2); const b = await run(root, 'node a.cjs', { lastKey: a.key }); assert.equal(b.runs, 1); assert.equal(readFileSync(join(root, 'n'), 'utf8').length, 3);
  });
  test('other runners', () => {
    assert.deepEqual(readFailure('  × src/cart.test.ts > cart > adds 4ms\n     → expected -1800 to be 180\n FAIL  src/cart.test.ts > cart > adds\nAssertionError: expected -1800 to be 180').failed, ['src/cart.test.ts > cart > adds']);
    assert.match(readFailure('E       assert -1800 == 180\nFAILED tests/test_cart.py::test_case - assert -1800 == 180\n=== 1 failed in 0.5s ===').first, /test_case.*assert -1800 == 180/);
    assert.match(readFailure('src/a.ts(3,5): error TS2322: Type string is not assignable').first, /TS2322/);
  });
});

test('a check that fails only sometimes is passed and marked', async () => {
  const root = project({ 'a.cjs': 'const fs = require("fs"); if (!fs.existsSync("mark")) { fs.writeFileSync("mark", ""); console.log("Error: too early"); process.exit(1); }' });
  const r = await run(root, 'node a.cjs'); assert.deepEqual([r.state, r.flaky, r.runs], ['passed', true, 3]); assert.match(r.warn[0], /failed once and passed twice/);
  const some = project({ 'a.cjs': 'const fs = require("fs"); fs.appendFileSync("n", "x"); if (fs.readFileSync("n").length !== 2) { console.log("Error: now and then"); process.exit(1); }' });
  const s = await run(some, 'node a.cjs'); assert.deepEqual([s.state, s.flaky, s.runs], ['failed', true, 3]); assert.match(s.warn[0], /unsteady/);
});
test('sandbox and system trouble are never red', () => {
  for (const r of [{ exit: 1, denied: true }, { exit: null, error: 'x' }, { exit: 1, err: 'ENOSPC: no space left' }, { exit: 9009 }]) assert.deepEqual([judge(r, { state: 'passed' }).state, judge(r).fixable], ['unknown', false]);
});
test('a failure that took over a minute, or that ended with the stop of the person, is not run again', async () => {
  const root = project({ 'a.mjs': '' }), stop = new AbortController(), red = { exit: 1, out: 'Error: x', err: '' }, runs = async exec => (await run(root, 'node a.mjs', { exec, signal: stop.signal })).runs; let now = 0; mock.method(Date, 'now', () => now);
  try { assert.equal(await runs(async () => { now += 61_000; return red; }), 1); assert.equal(await runs(async () => { now += 59_000; return red; }), 2); assert.equal(await runs(async () => { stop.abort(); return red; }), 1); } finally { mock.restoreAll(); }
});
test('npm script: exact text, with pre, post and named scripts', () => {
  const p = JSON.stringify({ scripts: { pretest: 'npm run lint', lint: 'eslint .', test: 'node --test', build: 'tsc' } });
  assert.equal(scriptText('npm test', p), 'pretest: npm run lint\nlint: eslint .\ntest: node --test'); assert.equal(scriptText('node a.mjs', p), '');
});
test('the time limit comes from a green start, never from one that was red at once', async () => {
  const root = project({ 'a.mjs': '' }), given = async before => { let ms; await run(root, 'node a.mjs', { before, limitMs: undefined, exec: async o => { ms = o.timeoutMs; return { exit: 0, out: 'ok', err: '' }; } }); return ms; };
  assert.deepEqual([await given(), await given({ state: 'failed', ms: 1500 }), await given({ state: 'passed', ms: 1500 }), await given({ state: 'passed', ms: 20_000 }), await given({ state: 'passed', ms: 90_000 })], [300_000, 300_000, 60_000, 200_000, 300_000]);
});
test('npm: exit code, missing script, missing tool', async () => {
  const root = project({ 'package.json': '{"scripts":{"test":"node x.cjs","lint":"no-such-tool ."}}', 'x.cjs': 'process.exit(5)' });
  let r = await run(root, 'npm test', { repeat: false }); assert.deepEqual([r.state, r.exit], ['failed', 5]);
  r = await run(root, 'npm run build'); assert.deepEqual([r.state, r.cause, r.fixable], ['unknown', 'missing-script', true]);
  r = await run(root, 'npm run lint'); assert.deepEqual([r.state, r.cause], ['unknown', 'missing-tool']); assert.match(r.first, /no-such-tool/);
  r = await run(root, 'npm run build', { before: { state: 'passed', ms: 9 } }); assert.equal(r.state, 'failed');
});
test('the project folder is gone: that is no failure of the work', async () => { const r = await run(join(base, 'gone'), 'node a.mjs', { before: { state: 'passed', ms: 9 } }); assert.deepEqual([r.state, r.cause, r.fixable], ['unknown', 'system', false]); });
test('python: compiled files of a side folder do not pile up, those of the project stay', { skip: !PY }, async () => {
  const files = { 'm.py': 'v = 1\n', 'test_a.py': 'import unittest, m\nclass T(unittest.TestCase):\n  def test_a(self): self.assertEqual(m.v, 1)\n' }, cacheDir = join(base, 'pyc'), side = join(base, 'side-12-3'), root = project(files); for (const f in files) put(side, f, files[f]);
  for (const r of [side, root]) assert.equal((await run(r, 'python -m unittest', { cacheDir, env: { ...env, PYTHONDONTWRITEBYTECODE: '' } })).state, 'passed'); const left = readdirSync(cacheDir, { recursive: true }).filter(f => /[\\/]m\..*pyc$/.test(f)); assert.equal(left.length, 1); assert.doesNotMatch(left[0], /side-/);
});
test('python: a repair of equal length in the same second is seen', { skip: !PY }, async () => {
  for (let i = 0; i < 4; i++) {
    const root = project({ 'm.py': 'def v(): return 1\n', 'test_a.py': 'import unittest, m\nclass T(unittest.TestCase):\n  def test_a(self): self.assertEqual(m.v(), 2)\n' }), cacheDir = join(root, '..', 'pyc' + i);
    await nodeExec({ argv: [PY, '-m', 'unittest'], cwd: root, env, timeoutMs: 9000 }); put(root, 'm.py', 'def v(): return 2\n'); assert.equal((await run(root, 'python -m unittest', { cacheDir, repeat: false })).state, 'passed');
  }
});
test('npm scripts in other spellings', () => { const p = JSON.stringify({ scripts: { test: 'x' } }); for (const c of ['npm -s test', 'npm run -s test', 'npm t', 'node --run test', 'pnpm run test', 'npm.cmd test']) assert.equal(scriptText(c, p), 'test: x', c); });
test('npm scripts of another folder, and scripts that this package.json does not show', () => {
  const p = JSON.stringify({ scripts: { test: 'node --test', all: 'turbo run test', web: 'cd web && npm test', ts: 'mocha -r ts-node/register' } }); for (const c of ['npm --prefix web test', 'cd web && npm test', 'pnpm -C web test']) assert.equal(scriptText(c, p), 'test: node --test', c);
  for (const c of ['npm test -w web', 'npm -ws test', 'pnpm --filter web test', 'pnpm -r test', 'yarn workspace web test', 'npm run all', 'npm run web', 'npx turbo test', 'npm run gone']) assert.ok(farScripts(c, p), c); for (const c of ['npm test', 'npm --prefix web test', 'npm run ts', 'node --test', 'npx vitest run']) assert.ok(!farScripts(c, p), c);
});
test('files that say what good is, in the ways of many languages', () => {
  for (const f of ['tests/a.mjs', 'src/a.test.ts', 'test.js', 'app/tests.py', 'test_a.py', 'a_test.go', 'spec/a_spec.rb', 'src/test/java/shop/Cart.java', 'src/CartTest.java', 'Shop.Tests/Cart.cs', 'CartTests.cs', 'conftest.py', 'a/__snapshots__/x.snap', 'jest.config.js', 'cypress/e2e/cart.cy.js', 'cypress/support/commands.js', 'src/login.e2e.ts', 'features/cart.feature', 'phpunit.xml', '.rspec', 'src/__fixtures__/a.json', '__image_snapshots__/a.png', 'src/test_calc.py']) assert.ok(isTestSide(f), f);
  for (const [f, text] of [['test-calc.mjs', "import test from 'node:test';"], ['src/test-calc.cjs', "const a = require('assert');"], ['testcalc.py', 'import unittest, m'], ['testcalc.py', 'from pytest import raises']]) { assert.ok(isTestSide(f, text), f); assert.ok(!isTestSide(f, 'export const x = 1; // a test'), f); assert.ok(!isTestSide(f), f); }
  for (const f of ['src/latest.js', 'src/contest/a.py', 'Latest.java', 'src/attest.ts', 'inspector/a.js', 'protest.md', 'src/legacy.js', 'src/feature.ts', 'app/testimonials.py', 'src/testimonials.js', 'src/test-connection.mjs', 'scripts/test-db.js', 'tester.py', 'shop/testing.py']) assert.ok(!isTestSide(f), f);
});

describe('the side folder', () => {
  const old = { 'package.json': '{"type":"module","scripts":{"test":"node --test"}}', 'node_modules/one/package.json': '{"name":"one","type":"module","main":"i.js"}', 'node_modules/one/i.js': 'export const one = 1;', 'src/r.mjs': 'import { one } from "one"; export const range = (a, b) => { const r = []; for (let i = a; i <= b; i += one) r.push(i); return r; };', 'tests/r.test.mjs': T + 'import { range } from "../src/r.mjs"; test("up", () => assert.deepEqual(range(1, 3), [1, 2, 3]));' };
  test('a workspace package leads to the side folder', async () => {
    const root = project({ ...old, 'packages/lib/package.json': '{"name":"@w/lib","type":"module","main":"i.js"}', 'packages/lib/i.js': 'export const v = 1;', 'tests/w.test.mjs': T + 'import { v } from "@w/lib"; test("v", () => assert.equal(v, 1));' });
    mkdirSync(join(root, 'node_modules/@w')); symlinkSync(join(root, 'packages/lib'), join(root, 'node_modules/@w/lib'), 'junction'); mkdirSync(join(root, 'node_modules/.vite'));
    const start = scan(root); put(root, 'packages/lib/i.js', 'export const v = 2;');
    const side = join(base, 'ws-side'); await makeSide({ root, side, files: start, lay }); const r = await run(side, 'node --test'); assert.equal(r.state, 'passed'); assert.equal((await run(root, 'node --test', { repeat: false })).state, 'failed');
    assert.equal(existsSync(join(side, 'node_modules/.vite')), false); dropSide(side); assert.equal(existsSync(side), false); assert.ok(statSync(join(root, 'node_modules/one/i.js')).size > 0); assert.ok(existsSync(join(root, 'packages/lib/i.js')));
  });
});
