// Tests of check-runner.mjs: what a check gets, what it may not leave behind, and time. Bounds in milliseconds can fail on a busy PC: repeat such a failure alone.
import test, { describe, mock } from 'node:test';
import assert from 'node:assert/strict';
import { mkdtempSync, readFileSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { pathToFileURL } from 'node:url';
import { checkEnv, harnessExec, keysIn, limit, listen, LEAST_MS, WATCH_MS } from '../server/agent/check-runner.mjs';
import { WIN, T, alive, env, project, run } from './helpers/goal-check-rig.mjs';

describe('what a check gets', () => {
  const show = 'require("fs").writeFileSync("env.json", JSON.stringify(process.env))', seen = root => readFileSync(join(root, 'env.json'), 'utf8'), given = { ...env, MY_PASSWD: 'hidden-1', GH_PAT: 'hidden-2', STRATA_HOME: 'hidden-3', DSH_X: 'hidden-4', DB_CREDENTIALS: 'hidden-5', SITE: 'https://me:hidden-6@example.com', DB_PASS: 'hidden-7', MYSQL_PWD: 'hidden-8', NPM_AUTH: 'hidden-9', ORIGIN: 'https://hidden-10@example.com/a', DSN: 'jdbc:postgresql://h/d?user=a&password=hidden-11', DB_PASS_PROD: 'hidden-12', ADO: 'Server=h;User Id=a;Pwd=hidden-13', HOOK: 'https://hooks.example.com/services/hidden-14', TEAM_WEBHOOK_URL: 'hidden-15', OTHER: 'https://example.com/a@b', npm_config_yes: 'true', PAGER: 'less', GIT_PAGER: 'less' };
  test('no secret, no word of the app, no internet for npx', async () => {
    const root = project({ 'e.cjs': show }); await run(root, 'node e.cjs', { env: given }); const r = JSON.parse(seen(root)); assert.doesNotMatch(seen(root), /hidden-/); assert.ok(!('STRATA_HOME' in r)); assert.deepEqual([r.OTHER, r.npm_config_yes, r.NO_COLOR, 'NODE_TEST_CONTEXT' in r, r.PAGER, r.GIT_PAGER, r.PYTHONIOENCODING, r.DOTNET_CLI_UI_LANGUAGE], ['https://example.com/a@b', 'false', '1', false, 'cat', 'cat', 'utf-8', 'en']);
  });
  test('no input: a check that asks ends at once', async () => {
    const root = project({ 'ask.cjs': 'const l = require("readline").createInterface({ input: process.stdin }); process.stdout.write("Go on? "); l.on("line", () => process.exit(0)); l.on("close", () => { console.log("Error: no answer"); process.exit(1); })' });
    const r = await run(root, 'node ask.cjs', { repeat: false }); assert.equal(r.state, 'failed'); assert.ok(r.ms < 5000, String(r.ms));
  });
  /** The real service of the Harness that starts programs, without a Harness around it. */
  const HARNESS = process.env.STRATA_HARNESS_DIR, load = async n => { const at = join(HARNESS, 'node_modules/@deepseek-ai', n), e = JSON.parse(readFileSync(join(at, 'package.json'), 'utf8')).exports['.'], file = e.import ?? e.default ?? e; return import(pathToFileURL(join(at, file.default ?? file)).href); };
  test('inside the Harness the same, and nothing that a check started stays behind', { skip: HARNESS ? false : 'needs STRATA_HARNESS_DIR' }, async () => {
    const [{ Context }, service] = [await load('cordis'), await load('dsh-subprocess-local')], ctx = new Context(), life = ctx.plugin(service.default); await life; const own = Object.keys(given).filter(k => /hidden/.test(given[k])); Object.assign(process.env, Object.fromEntries(own.map(k => [k, given[k]])));
    try {
      const exec = harnessExec(ctx, { mode: 'danger-full-access' }), idle = 'setTimeout(() => {}, 30000)', root = project({ 'e.cjs': show, 'big.cjs': 'for (let i = 0; i < 60000; i++) console.log("a line of a very long log, number " + i); console.log("Error: the end"); process.exitCode = 1;', 'left.cjs': `const c = require("child_process").spawn(process.execPath, ["-e", "require('fs').writeFileSync('pid', String(process.pid)); ${idle}"], { stdio: "ignore", detached: true }); c.unref(); const t = setInterval(() => require("fs").existsSync("pid") && process.exit(0), 50);` });
      await run(root, 'node e.cjs', { exec }); assert.doesNotMatch(seen(root), /hidden-/); assert.ok(!('STRATA_HOME' in JSON.parse(seen(root))));
      await Promise.all([1, 2, 3, 4].map(async () => { const own = project({ 'left.cjs': readFileSync(join(root, 'left.cjs'), 'utf8') }), r = await run(own, 'node left.cjs', { exec }); assert.equal(alive(Number(readFileSync(join(own, 'pid'), 'utf8'))), false, 'gone when the check returns, not some time later'); assert.deepEqual([r.state, r.left, r.warn], ['passed', true, []]); }));
      assert.match((await run(root, 'node big.cjs', { exec, repeat: false })).first, /Error: the end/); const s = new AbortController(); setTimeout(() => s.abort(), 300); assert.equal((await run(project({ 'a.cjs': idle }), 'node a.cjs', { exec, signal: s.signal })).cause, 'stopped');
      assert.equal((await run(project({ 'a.cjs': idle }), 'node a.cjs', { exec, limitMs: 700 })).cause, 'time-limit');
    } finally { for (const k of own) delete process.env[k]; await life.dispose(); }
  });
  /** A stand-in for the Harness: what its services answer, without a program. */
  const fake = ({ exit = 0, out = '', err = '', hang = false, signs = [] }) => { const said = t => ({ readFrom: n => ({ text: t.slice(n), nextOffset: t.length }) }), asked = []; return { asked, sandbox: { confine: async (argv, policy) => { asked.push(policy.mode); return { argv: ['box', ...argv], denialSignatures: signs }; } }, subprocess: { spawn: o => { asked.push(o.argv[0]); return { done: hang ? new Promise(ok => o.signal.addEventListener('abort', () => ok({ exitCode: null }))) : Promise.resolve({ exitCode: exit }), waitForExit: async () => true, terminate() {}, collected: { stdout: said(out), stderr: said(err) } }; } } }; };
  test('a chat that may only read: the check runs in the same box, and a refused write is no failure of the work', async () => {
    const root = project({ 'a.cjs': '' }), look = async spec => { const ctx = fake(spec), r = await run(root, 'node a.cjs', { exec: harnessExec(ctx, { mode: 'read-only' }), repeat: false }); return [r.state, r.cause, ...ctx.asked]; };
    assert.deepEqual(await look({}), ['passed', 'exit', 'read-only', 'box']); assert.deepEqual(await look({ exit: 1, err: 'open x: Access DENIED' , signs: ['access denied'] }), ['unknown', 'sandbox', 'read-only', 'box']); assert.deepEqual(await look({ exit: 1, out: 'Error: x' }), ['failed', 'exit', 'read-only', 'box']);
    const none = fake({}); none.sandbox.confine = async () => { throw new Error('no box here'); }; const r = await run(root, 'node a.cjs', { exec: harnessExec(none, { mode: 'read-only' }) }); assert.deepEqual([r.state, r.cause, none.asked], ['unknown', 'sandbox', []], 'without the box nothing is started');
  });
  test('a saved key that a check prints is taken out where it comes in; plain settings, places and addresses are no keys', async t => {
    const set = { STRATA_API_KEY_1: 'sk-test-0123456789', STRATA_MCP_SECRET_0_E_0: 'production', STRATA_MCP_SECRET_0_E_1: 'pa$$word1', STRATA_MCP_SECRET_0_E_3: 'eu-central-1', STRATA_MCP_SECRET_0_E_4: 'https://rpc.example.com/v2/AbC123dEf456GhI789', STRATA_MCP_SECRET_0_E_5: 'AbC123dEf4', STRATA_MCP_SECRET_0_E_2: 'https://me:pass@example.com/x', STRATA_LOCAL_KEY_0: 'strata-local' }; Object.assign(process.env, set); const patch = join(mkdtempSync(join(tmpdir(), 'patch-')), 'p.yml'), args = process.argv; writeFileSync(patch, ['NODE_ENV', 'DB_PASSWORD', 'DB_URL', 'AWS_REGION', 'RPC_URL', 'RPC_KEY'].map((n, i) => `"${n}": !!js process.env.STRATA_MCP_SECRET_0_E_${i}`).join('\n')); process.argv = [...args, '--patch', patch]; t.after(() => { process.argv = args; for (const k in set) delete process.env[k]; });
    const ctx = fake({ exit: 1, out: 'production of strata-local at src/production.js: config/eu-central-1.json is missing, asked https://rpc.example.com/v2/AbC123dEf456GhI789', err: `Error: 401 for sk-test-0123456789, pa$$word1, https://me:pass@example.com/x` }), r = await run(project({ 'a.cjs': '' }), 'node a.cjs', { exec: harnessExec(ctx, { mode: 'danger-full-access' }), repeat: false }); assert.match(r.text, /production of strata-local at src\/production\.js: config\/eu-central-1\.json is missing, asked https:\/\/rpc\.example\.com\/v2\/\[redacted\]/); assert.equal(r.first, 'Error: 401 for [redacted], [redacted], [redacted]'); assert.doesNotMatch(JSON.stringify(r), /sk-test|word1|me:pass|AbC123/);
    const of = (name, v) => keysIn({ STRATA_MCP_SECRET_0_E_0: v }, new Map(name ? [['STRATA_MCP_SECRET_0_E_0', name]] : [])); for (const [name, v] of [['STAGE', 'development'], ['DATA', 'C:\\Users\\me\\data'], ['API', 'http://127.0.0.1:8080/api'], ['REGION', 'eu-central-1'], ['MODEL', 'gpt-4o-mini'], ['HOST', 'localhost:5432'], ['LIMIT', '100000'], ['DB', 'shop_database_dev'], ['LOCALE', 'en_US.UTF-8']]) assert.deepEqual(of(name, v), [], v);
    for (const [name, v] of [['DB_PASSWORD', 'swordfish'], ['AUTH', 'Bearer abc'], ['DB', 'postgres://a:b@h/d'], ['HOOK', 'https://hooks.example.com/T1/B2'], [null, 'customer-portal']]) assert.equal(of(name, v)[0], v); assert.deepEqual(keysIn({ NODE_ENV: 'some-thing-else-1', MY_TOKEN: 'abc123xyz', STRATA_API_KEY_MY_FILE: 'letters-only', STRATA_API_KEY_B: 'letters-only-long' }, new Map()), ['letters-only-long', 'letters-only', 'abc123xyz'], 'the longest first');
  });
  test('inside the Harness a watch mode is heard too, also when it speaks on stderr', async () => { const r = await run(project({ 'a.cjs': '' }), 'node a.cjs', { exec: harnessExec(fake({ hang: true, err: '[x] app crashed - waiting for file changes before starting...' }), { mode: 'danger-full-access' }) }); assert.equal(r.cause, 'watch-mode'); });
  test('names of Windows in two spellings stay one', { skip: WIN ? false : 'elsewhere two spellings are two names' }, () => { const e = checkEnv({ PATH: 'a' }); assert.equal(e.PATH, 'a'); assert.ok(!Object.keys(e).some(k => k !== 'PATH' && k.toUpperCase() === 'PATH')); });
});

describe('time', () => {
  test('a check that hangs is ended with its children', async () => {
    const root = project({ 'a.cjs': 'require("child_process").spawn(process.execPath, ["b.cjs"], { stdio: "inherit" }); setTimeout(() => {}, 30000)', 'b.cjs': 'require("fs").writeFileSync("pid", String(process.pid)); console.log("child up"); setTimeout(() => {}, 30000)' });
    const r = await run(root, 'node a.cjs', { limitMs: 6000 });
    assert.deepEqual([r.state, r.cause, r.fixable], ['unknown', 'time-limit', true]); assert.match(r.text, /child up/); assert.ok(r.ms < 10_500, `${r.ms} ms`);
    await new Promise(ok => setTimeout(ok, 200)); assert.equal(alive(Number(readFileSync(join(root, 'pid'), 'utf8'))), false);
  });
  test('it ended before the work, so hanging now is a failure', async () => {
    const root = project({ 'a.cjs': 'setTimeout(() => {}, 30000)' });
    const r = await run(root, 'node a.cjs', { limitMs: 800, before: { state: 'passed', ms: 100 } }); assert.deepEqual([r.state, r.cause], ['failed', 'time-limit']); assert.match(r.first, /Before the work it took 1 s/);
    assert.equal(LEAST_MS, 60_000);
  });
  test('tests ended, program did not', async () => {
    const root = project({ 'a.test.mjs': T + 'setInterval(() => {}, 1000); test("a", () => {});', 'jestlike.cjs': 'console.log("Tests:       3 passed, 3 total"); setInterval(() => {}, 1000)' });
    assert.match((await run(root, 'node jestlike.cjs', { limitMs: 4000 })).first, /3 passed, 0 failed.*did not.*open/);
  });
  test('a watch mode is ended after a few seconds of silence, words alone are no watch mode', async () => {
    const root = project({ 'w.cjs': 'console.log(" PASS  Waiting for file changes...\\n       press h to show help, press q to quit"); setInterval(() => {}, 1000)', 'talk.cjs': `console.log("server: Watching for file changes."); setTimeout(() => console.log("3 pages tested"), ${WATCH_MS + 3000})` });
    const [w, t] = await Promise.all([run(root, 'node w.cjs'), run(root, 'node talk.cjs')]); assert.equal(w.cause, 'watch-mode'); assert.ok(w.ms < WATCH_MS + 6000, String(w.ms)); assert.equal(t.state, 'passed');
  });
  test('how long a check may be silent: 5 s in a sure watch mode, 30 s after words that a server says too, and always as long as it is known to work', async () => {
    mock.timers.enable({ apis: ['setTimeout'] }); const after = (text, least) => { let ended = 0, s = 0; const w = listen(() => ended++, least); w.hear(text); while (!ended && s < 200) { mock.timers.tick(1000); s++; } w.stop(); return s; }, server = 'Watching for file changes with StatReloader', nodemon = '[nodemon] clean exit - waiting for changes before restart';
    try { assert.deepEqual([after(server), after('press h to show help'), after(nodemon), after(server, 72_000), after(nodemon, 16_000), after(server, 100), after('done')], [30, 5, 5, 72, 16, 30, 200]); } finally { mock.timers.reset(); }
    const given = async before => { let ms; await run(project({ 'a.mjs': '' }), 'node a.mjs', { before, exec: async o => { ms = o.quietMs; return { exit: 0, out: 'ok', err: '' }; } }); return ms; }; assert.deepEqual([await given(), await given({ state: 'failed', ms: 36_000 }), await given({ state: 'passed', ms: 36_000 })], [0, 0, 72_000]);
  });
  test('a check that hangs says what it said last', async () => { const r = await run(project({ 'a.cjs': 'process.stdout.write("Loading\\nPassword for me: "); setTimeout(() => {}, 30000)' }), 'node a.cjs', { limitMs: 4000 }); assert.match(r.first, /Its last line: Password for me:/); });
  test('a program left in the background does not hold the check', async () => {
    const root = project({ 'a.cjs': 'const c = require("child_process").spawn(process.execPath, ["b.cjs"], { stdio: "inherit", detached: true }); c.unref(); const f = require("fs"); setInterval(() => { if (!f.existsSync("pid")) return; f.writeFileSync("end", String(Date.now())); process.exit(0); }, 50)', 'b.cjs': 'require("fs").writeFileSync("pid", String(process.pid)); setTimeout(() => {}, 9000)' });
    const r = await run(root, 'node a.cjs'), ms = Date.now() - Number(readFileSync(join(root, 'end'), 'utf8')); try { assert.equal(r.state, 'passed'); assert.ok(ms < 4000, `${ms} ms after its own end`); assert.deepEqual([r.left, r.warn], [true, []], 'named, but no doubt about the work: build servers of dotnet and Gradle always stay');
    } finally { try { process.kill(Number(readFileSync(join(root, 'pid'), 'utf8'))); } catch { /* gone */ } }
  });
  test('a sleep of the computer does not use up the time of a check', () => {
    mock.timers.enable({ apis: ['setInterval'] }); let t = 0, ended = 0; const go = (ms, n = 1) => { for (; n; n--) { t += ms; mock.timers.tick(5000); } };
    try { limit(300_000, () => ended++, () => t); go(5000, 10); go(8 * 3600_000); assert.equal(ended, 0); go(5000, 47); assert.equal(ended, 0); go(5000, 2); assert.equal(ended, 1); go(5000, 20); assert.equal(ended, 1); } finally { mock.timers.reset(); }
  });
  test('stop of the person', async () => {
    const root = project({ 'a.cjs': 'setTimeout(() => {}, 30000)' }), c = new AbortController(); setTimeout(() => c.abort(), 300);
    const r = await run(root, 'node a.cjs', { signal: c.signal, before: { state: 'passed', ms: 1 } }); assert.deepEqual([r.state, r.cause], ['unknown', 'stopped']); assert.ok(r.ms < 4000);
  });
});

test('the cost beside the check itself is under 100 ms', async t => {      // the check is a stand-in that answers at once: a busy computer cannot blur it
  const root = project({ '.venv/pyvenv.cfg': '', 'a.cjs': '' }), out = Array.from({ length: 2000 }, (_, i) => `✔ a test of the project ${i} (0.1ms)`).join('\n'), all = [];
  for (const exit of [0, 1]) for (let i = 0; i < 5; i++) { const s = performance.now(); assert.equal((await run(root, 'node a.cjs', { exec: async () => ({ exit, out, err: exit ? 'Error: x' : '' }), repeat: false })).exit, exit); all.push(performance.now() - s); }
  const ms = all.toSorted((a, b) => a - b)[5]; t.diagnostic(`${ms.toFixed(1)} ms`); assert.ok(ms < 100, `${ms} ms`);
});
