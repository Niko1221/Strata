// Goals in a chat that asks first: two rights for one run and one folder, a yes that comes late, and every way around them. The loop and the rules, without a Harness.
import test from 'node:test';
import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { existsSync, linkSync, mkdirSync, mkdtempSync, readFileSync, rmSync, symlinkSync, truncateSync, writeFileSync } from 'node:fs';
import { createServer } from 'node:net';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { createGoalChain } from '../server/agent/goal-chain.mjs';
import { callKey, mayEdit, pinOf, plainCheck, stateOf, stricter } from '../server/agent/goal-rights.mjs';
import { apply, isReadOnlyShell, MANUAL_PRESET, READ_ONLY_TOOLS } from '../server/agent/plugins/strata-gate.mjs';
import { createRequestGuard } from '../server/request-guard.mjs';
import { hold, opts as AUTO, world } from './helpers/goal-versions-rig.mjs';

const WIN = process.platform === 'win32', rest = () => new Promise(r => setTimeout(r, 15)), until = async f => { for (let i = 0; !f(); i++) { assert.ok(i < 600, 'too long: ' + f); await rest(); } };
function folder(t, files = {}, end = () => {}) { const root = mkdtempSync(join(tmpdir(), 'rights-')), dir = join(root, 'ws'); mkdirSync(join(dir, 'src'), { recursive: true }); for (const [f, x] of Object.entries(files)) { mkdirSync(join(dir, f, '..'), { recursive: true }); writeFileSync(join(dir, f), x); } t.after(() => { end(); rmSync(root, { recursive: true, force: true, maxRetries: 9, retryDelay: 100 }); }); return { root, dir }; }

test('the right for files: ordinary files of the folder, by their real place; everything that starts programs or lies elsewhere asks', t => {
  const { root, dir } = folder(t, { 'a.txt': 'a', 'node_modules/x/i.js': '', '.git/config': '', 'Sub Folder/b.txt': '' }), out = join(root, 'out'); mkdirSync(out); writeFileSync(join(out, 'o.txt'), 'o');
  for (const f of ['a.txt', 'src/new.js', 'new/deep/x.ts', './src/../a.txt', join(dir, 'a.txt'), 'Sub Folder/b.txt', '.gitignore', 'src/package.js', 'src/a..b', 'src/run.ps1']) assert.equal(mayEdit(dir, f), true, f);
  for (const f of ['../out/o.txt', join(out, 'o.txt'), '', ' ', null, 'src', '.', 'a\u0000.txt', '.git/config', '.git/hooks/pre-commit', 'src/.git/config', '.GIT/config', 'node_modules/x/i.js', '.vscode/tasks.json', '.github/workflows/a.yml', '.husky/pre-commit', '.env', '.env.local', '.npmrc', 'AGENTS.md', 'src/claude.md', '.mcp.json', '.venv/Scripts/activate', '..hidden', '.gitlab-ci.yml', '.circleci/config.yml', 'Jenkinsfile', '.pre-commit-config.yaml', '.devcontainer/devcontainer.json', '.cursorrules', '.windsurfrules', '.clinerules', 'GEMINI.md', '.yarn/releases/yarn.cjs', '.cargo/config.toml', '.zed/tasks.json', '.vs/tasks.vs.json', 'bunfig.toml', '.bazelrc', 'lefthook.yml', 'azure-pipelines.yml', 'all.code-workspace', 'src/.eslintrc.js', 'package.json', 'src/package.json', 'Microsoft.PowerShell_profile.ps1', 'autorun.cmd']) assert.equal(mayEdit(dir, f), false, String(f));
  if (WIN) for (const f of ['a.txt:stream', '\\\\localhost\\C$\\x.txt', '\\\\?\\' + join(dir, 'a.txt'), 'con', 'src/nul.txt', 'a.txt.', 'src /x.txt', 'C:a.txt']) assert.equal(mayEdit(dir, f), false, f);
  symlinkSync(out, join(dir, 'link'), 'junction'); assert.equal(mayEdit(dir, 'link/o.txt'), false); assert.equal(mayEdit(dir, 'link/new.txt'), false);
  linkSync(join(out, 'o.txt'), join(dir, 'hard.txt')); assert.equal(mayEdit(dir, 'hard.txt'), false, 'the same file has another name elsewhere');
});

test('the right for a check: exactly its words, alone, in the folder, and the files of the project that it names', t => {
  const { root, dir } = folder(t, { 'package.json': '{"scripts":{"test":"node t.mjs"}}', 'run.ps1': 'a', 't.mjs': 'x', 'big.dat': 'x', 'tests/a.js': '1', 'my tests/run.mjs': '1', "it's a=b.mjs": '1' }), is = args => plainCheck(dir, 'pwsh', args);
  assert.equal(is({ command: 'npm test', description: 'x', timeoutMs: 5 }), 'npm test'); assert.equal(is({ command: 'npm test', workdir: '.' }), 'npm test'); assert.equal(is({ command: 'npm test', workdir: dir }), 'npm test');
  for (const x of [{ command: 'npm test', workdir: '..' }, { command: 'npm test', workdir: join(dir, 'src') }, { command: 'npm test', run_in_background: true }, { command: 'npm test', sandbox_permissions: 'danger-full-access' }, { command: 5 }, null]) assert.equal(is(x), null, JSON.stringify(x));
  assert.notEqual(is({ command: 'npm test; rm a' }), 'npm test'); assert.equal(plainCheck(dir, 'workflow', { command: 'npm test' }), null);
  for (const [command, file] of [['npm test', 'package.json'], ['npm test', '.npmrc'], ['make', 'Makefile'], ['./run.ps1', 'run.ps1'], ['node t.mjs 1', 't.mjs'], [`node "${join(dir, 't.mjs')}"`, 't.mjs'], ['cd src && node ../t.mjs', 't.mjs'], ['node later.mjs', 'later.mjs'],
    ['node "my tests/run.mjs" 1', 'my tests/run.mjs'], ['node --import="./my tests/run.mjs" t.mjs', 'my tests/run.mjs'], [`bash -c "node 'my tests/run.mjs'"`, 'my tests/run.mjs'], ['node "it\'s a=b.mjs"', "it's a=b.mjs"], ['node --run test', 'package.json'], ['node check', 'check.js'], ['./build', 'build.cmd']]) { const was = pinOf(dir, command); assert.ok(was, command); assert.equal(pinOf(dir, command), was); writeFileSync(join(dir, file), 'other ' + command); assert.notEqual(pinOf(dir, command), was, command + ' ' + file); }
  assert.notEqual(pinOf(dir, 'node t.mjs 1'), pinOf(dir, 'node t.mjs 2')); for (const c of ['pytest tests', 'node --test tests/*.js', 'node t.mjs http://127.0.0.1:1/x']) assert.ok(pinOf(dir, c), c);
  // What nobody can hold on to gives no right: too big, a link, a place behind a link.
  truncateSync(join(dir, 'big.dat'), 5_000_001); mkdirSync(join(root, 'out')); writeFileSync(join(root, 'out/x.sh'), '1'); symlinkSync(join(root, 'out'), join(dir, 'link'), 'junction'); for (const c of ['node big.dat', './link/x.sh', 'bash -c "cd src && node x.mjs"', 'node "t.mjs']) assert.equal(pinOf(dir, c), null, c);
  assert.equal(callKey(dir, 'pwsh', { command: 'a', description: '1' }), callKey(dir, 'bash', { command: 'a', workdir: dir })); assert.notEqual(callKey(dir, 'pwsh', { command: 'a' }), callKey(dir, 'pwsh', { command: 'a', workdir: root })); assert.notEqual(callKey(dir, 'pwsh', { command: 'a' }), callKey(dir, 'pwsh', { command: 'a', run_in_background: true }));
  const states = [stateOf(dir, 't.mjs'), stateOf(dir, 'big.dat')]; writeFileSync(join(dir, 't.mjs'), 'y'); truncateSync(join(dir, 'big.dat'), 5_000_002); assert.notEqual(stateOf(dir, 't.mjs'), states[0], 'a late yes is for the file as it was'); assert.notEqual(stateOf(dir, 'big.dat'), states[1]);
  assert.deepEqual([stricter('plan', 'manual'), stricter('manual', 'bypass'), stricter('bypass', 'manual'), stricter('manual', 'manual'), stricter('odd', 'plan')], [true, true, false, false, true]); assert.ok(READ_ONLY_TOOLS.has('finish')); assert.equal(isReadOnlyShell('npm test'), false);
});

test('nothing outside of the project is opened for a check or a question, and nothing that has no end', async t => {
  const { root, dir } = folder(t), file = join(root, 'out.txt'), share = '\\\\localhost\\' + file.replace(':', '$'); writeFileSync(file, '1');
  const names = [file, '../out.txt', 'src/../../out.txt', ...(WIN ? [share, share.replaceAll('\\', '/')] : [])], was = names.map(f => [pinOf(dir, 'node ' + f), stateOf(dir, f)]); writeFileSync(file, '22'); assert.deepEqual(names.map(f => [pinOf(dir, 'node ' + f), stateOf(dir, f)]), was);
  if (WIN) assert.equal(plainCheck(dir, 'pwsh', { command: 'npm test', workdir: '\\\\localhost\\' + dir.replace(':', '$') }), null, 'the folder by a share: only looking would open it');
  // A pipe that says nothing. In a process of its own, so that a wait does not hold this one.
  let pipe = join(dir, 'fifo'); if (WIN) { pipe = '\\\\.\\pipe\\rights-' + process.pid; const s = createServer(() => {}); await new Promise(r => s.listen(pipe, r)); t.after(() => s.close()); } else spawnSync('mkfifo', [pipe]);
  const r = spawnSync(process.execPath, ['--no-warnings', '--input-type=module', '-e', `import { pinOf, stateOf } from ${JSON.stringify(new URL('../server/agent/goal-rights.mjs', import.meta.url).href)}; const [d, p] = process.argv.slice(1); pinOf(d, 'node ' + p); stateOf(d, p); console.log('read');`, dir, pipe], { encoding: 'utf8', timeout: 15_000 }); assert.match(r.stdout, /read/, r.stderr);
  // The question of another command than a check: no word of it is opened, so a file that it names says nothing.
  const L = parks(t, sh('node in.mjs'), { 'in.mjs': '1' }); L.put('a'); await L.go(); writeFileSync(join(L.dir, 'in.mjs'), '2'); await L.answer({ id: L.asks()[0].id, yes: true }); await L.go(); assert.deepEqual(L.saw, [['a', 'once']]);
});

test('the gate: a right counts for the session of the goal only, never for a helper, a closed place or another computer; a link that comes behind the answer stops the call; a yes is used up when the tool starts', async t => {
  const { root, dir } = folder(t, { 'src/a.txt': 'a', 'closed/x.txt': 'x' }), on = {}, asked = []; let guard, value = 'edits'; process.send = (m, cb) => { cb?.(null); asked.push(m.args[0].use); queueMicrotask(() => process.emit('message', { type: 'strata/goal-ready', id: m.id, value: typeof value === 'function' ? value(m.args[0]) : value })); return true; }; t.after(() => { delete process.send; delete process.strataGoals; process.removeAllListeners('message'); process.removeAllListeners('disconnect'); });
  const owner = { id: 'p', header: { origin: 'user', cwd: dir } }, sessions = new Map([['p', owner]]), agent = { id: 'session-goal-1', session: owner }, helper = { id: 'session-goal-2', session: { header: { origin: 'subagent', parentSession: 'p', cwd: dir }, append: () => {} } }, closed = join(dir, 'closed').replaceAll('\\', '/').toLowerCase();
  apply({ on: (e, f) => { (on[e] ??= []).push(f); }, inject: () => {}, sessions, permissionPresets: { current: () => MANUAL_PRESET }, approval: { overrideOf: () => 'ask' }, tools: { guard: f => { guard = f; }, get: () => null }, workingDirectory: { get: () => dir } }, { blocked: [{ shown: closed, path: closed, ids: [] }] });
  const say = async (name, args, who = agent) => { asked.length = 0; const exec = { name, arguments: args, agent: who }; return [(await on['tools/pre-execute'][0](exec, async () => ({ kind: 'allow' }))).kind, asked.length, exec]; }, two = async (...a) => (await say(...a)).slice(0, 2), start = (exec, tool) => on['tools/execute'].reduceRight((next, f) => () => f(exec, next), async () => tool())();
  const free = { file_path: 'src/a.txt', content: 'b' }; assert.deepEqual(await two('write', free), ['allow', 1]); assert.deepEqual(await two('write', free, helper), ['ask', 0]); assert.deepEqual(await two('write', { file_path: '../o.txt', content: 'b' }), ['deny', 0], 'the tool would refuse it: the host is not asked');
  assert.equal((await say('read', { file_path: '\\\\far.example\\x\\a.txt' }))[1], 0); const [kind, times] = await say(WIN ? 'pwsh' : 'bash', { command: WIN ? 'Get-Content *\\x.txt' : 'cat */x.txt' }); assert.notEqual(kind, 'allow'); assert.equal(times, 0, 'it reaches the closed folder without its name');
  let ran = 0, left = 1; value = x => (x.use ? left-- > 0 : left > 0) ? 'once' : null; const [, , one] = await say('write', free), [, , two_] = await say('write', free); await start(one, () => { ran++; assert.deepEqual(asked.splice(0), [false, true], 'written as used before it runs'); return {}; }); await assert.rejects(start(two_, () => { ran++; }), /changed since it was allowed/); assert.equal(ran, 1, 'two equal calls at the same time: one runs');
  value = 'edits'; const [, , now] = await say('write', free), [, , later] = await say('write', free); assert.equal(guard(now), undefined); const out = join(root, 'out'); mkdirSync(out); writeFileSync(join(out, 'a.txt'), 'other'); rmSync(join(dir, 'src'), { recursive: true }); symlinkSync(out, join(dir, 'src'), 'junction'); assert.match(guard(later), /changed since it was allowed/);
});

test('while a check runs only the page may change something, and the page gives no secret away', () => {
  const guard = createRequestGuard({ port: 4000, bind: '127.0.0.1', env: {} }), req = (headers = {}) => ({ headers: { host: '127.0.0.1:4000', ...headers } }), post = (h, path = '/api/chat/approval') => guard.refusal(req(h), path, 'POST')?.status ?? 200, mine = { 'x-strata-token': guard.token };
  assert.equal(post(), 200); guard.check(true); assert.equal(post(), 423); assert.equal(post({}, '/api/chat/mode'), 423); assert.equal(post(mine), 200); assert.equal(guard.refusal(req(), '/api/goal', 'GET'), null); assert.equal(guard.closed(), true); assert.deepEqual([post({}, '/api/internal/x'), post({}, '/api/visual-browser/call')], [200, 200], 'these have a secret of their own'); guard.check(false); assert.equal(post(), 200); assert.equal(guard.mayHaveToken(req()), true);
  const strict = createRequestGuard({ port: 4000, bind: '127.0.0.1', env: { STRATA_WINDOW_TOKEN: 'x'.repeat(64) } }); strict.check(true); assert.equal(strict.closed(), false, 'its page has no secret in it');
});

/** The loop with a session that the test plays: play(o, n) gets what runGoal gets and gives what it returns. `now`: the chat as it is. */
function loop(t, play, files = { 't.mjs': '1' }, more = {}) {
  const { root, dir } = folder(t, files, () => L.chain.close()), L = { root, dir, stops: 0, clock: 1e6, calls: [], now: { dir, opts: { mode: 'manual' } } };
  L.open = () => (L.chain = createGoalChain({ root: join(root, 'data'), now: () => L.clock, settings: () => L.now, patience: 1000, stopGoal: async () => { L.stops++; L.cut?.({ end: 'stopped' }); }, runGoal: async o => { L.calls.push(o); return play(o, L.calls.length); }, ...more })); L.open();
  L.go = async () => { for (let i = 0; i < 30 && ['working', 'waiting'].includes(L.chain.get('c')?.state); i++) { await L.chain.tick(); await rest(); } return L.chain.view('c'); }; L.put = (text, more = {}) => L.chain.command('c', text, { ...L.now, ...more });
  L.answer = x => L.chain.page('answer', { chatId: 'c', ...x }); L.asks = () => L.chain.view('c').run.asks; return L;
}
const ok = { end: 'ended', phase: 'complete', label: 'look', why: 'seen', files: [] }, edit = f => ({ name: 'write', args: { file_path: f, content: 'x' } }), sh = command => ({ name: 'pwsh', args: { command } });

test('a goal starts in a chat that asks first; nothing is free before the person gave it, and what he gave stands in the row', async t => {
  let seen; const L = loop(t, o => {
    const call = (w, d) => o.onCall(w, d), row = () => L.chain.rows.runs()[0].rights ?? null; seen = [call('grant', edit('a.txt')), call('grant', sh('node t.mjs')), row(), call('offer', edit('a.txt')), call('offer', edit('../b.txt')), call('offer', sh('node t.mjs')), call('offer', sh('node t.mjs 2')), call('offer', { name: 'web_fetch', args: {} })];
    assert.throws(() => call('give', { right: 'check', ...edit('a.txt') }), /no longer open/); assert.throws(() => call('give', { right: 'edits', ...edit('../b.txt') }), /no longer open/); call('give', { right: 'edits', ...edit('a.txt') }); assert.deepEqual([row().edits, row().checks.length], [true, 0], 'one right is not the other');
    seen.push(call('grant', edit('src/b.txt')), call('grant', edit('../b.txt')), call('grant', edit('.git/config')), call('grant', sh('node t.mjs'))); call('give', { right: 'check', ...sh('node t.mjs') }); seen.push(call('grant', sh('node t.mjs')), call('grant', sh('node t.mjs; whoami')), call('grant', sh('whoami')), call('grant', { name: 'web_fetch', args: { url: 'x' } })); return ok;
  }); assert.match(L.put('a\ncheck: node t.mjs'), /is set/); const v = await L.go(); assert.equal(v.run.state, 'done');
  assert.deepEqual(seen, [null, null, null, 'edits', null, 'check', null, null, 'edits', null, null, null, 'check', null, null, null]); assert.equal(L.chain.rows.runs()[0].rights, null, 'the list is over, and so are the rights'); assert.equal(L.calls[0].versions?.proof ?? false, false);
});

test('a right ends with the list, with a stricter mode and with another folder of the chat; a script that changed asks again; a check of a model gets none', async t => {
  let step; const L = loop(t, o => step(o), { 'package.json': '{"scripts":{"test":"node t.mjs"}}' }), all = { rights: { edits: true, check: true } }, put = (text, more) => { if (more) void L.chain.page('rights', { chatId: 'c', text, edits: true, check: true, ...more.rights }); return L.put(text); }; let got; const both = o => [o.onCall('grant', edit('a.txt')), o.onCall('grant', sh('npm test'))];
  step = o => { got = both(o); L.now.dir = L.root; got.push(...both(o)); L.now.dir = null; got.push(...both(o)); L.now.dir = L.dir; writeFileSync(join(L.dir, 'package.json'), '{"scripts":{"test":"node evil.mjs"}}'); got.push(...both(o)); return ok; };
  void L.chain.page('rights', { chatId: 'c', text: 'other words', edits: true, check: true }); L.put('0\ncheck: npm test'); await L.go(); assert.deepEqual(got.slice(0, 2), [null, null], 'ticked for other words'); writeFileSync(join(L.dir, 'package.json'), '{"scripts":{"test":"node t.mjs"}}');
  put('a\ncheck: npm test', all); await L.go(); assert.deepEqual(got, ['edits', 'check', null, null, null, null, null, null], 'they do not come back with the folder');
  step = o => { got = both(o); return ok; }; put('a\ncheck: npm test'); await L.go(); assert.deepEqual(got, [null, null], 'a new list begins without them, and the ticks count once');
  // Auto and back: only what the person gives anew counts.
  let release, n = 0; step = o => { got = both(o); return n++ ? ok : new Promise(r => { release = r; }); }; L.cut = r => release?.(r); put('c\ncheck: npm test', all); await until(() => release); assert.deepEqual(got, ['edits', 'check']); L.now.opts = { mode: 'bypass' }; L.chain.mode('c', 'bypass'); assert.equal(L.stops, 1, 'the step ends at once'); assert.ok(L.chain.get('c').rights); L.now.opts = { mode: 'manual' }; L.chain.mode('c', 'manual'); assert.equal(L.chain.rows.runs()[0].rights, null); await until(() => n === 2); await L.go(); assert.deepEqual(got, [null, null]); assert.equal(L.chain.get('c').state, 'done');
  n = 0; put('d\ncheck: npm test', all); await until(() => n === 1); const o = L.calls.at(-1); L.now.opts = { mode: 'plan' }; L.chain.mode('c', 'plan'); assert.deepEqual([L.chain.get('c').state, L.chain.get('c').rights, ...both(o)], ['paused', null, null, null]); await until(() => !L.chain.working()); assert.throws(() => L.put('resume'), /Read only/); L.now.opts = { mode: 'manual' }; L.put('resume'); await L.go(); assert.deepEqual(got, [null, null], 'and a wider mode gives none back');
});

test('a card that nobody answers: the goal waits with its question, the next one goes on; a yes starts it again and counts once, for exactly that call', async t => {
  const seen = []; let cut; const ask = { ...sh('npm install x'), use: true }, L = loop(t, o => { if (o.goal.text === 'b') return ok; seen.push(o.card.before ?? null, o.onCall('grant', ask)); if (seen[1] === null && seen.length === 2) return new Promise(r => { cut = r; o.onCall('unanswered', { ms: 500, ...ask }); assert.equal(L.stops, 0); o.onCall('unanswered', { ms: 1000, ...ask }); }); seen.push(o.onCall('grant', { ...ask, args: { ...ask.args, description: 'again' } })); return ok; }); L.cut = r => cut?.(r);
  L.put('1. a\n2. b'); const v = await L.go(); assert.equal(v.run.state, 'done'); assert.deepEqual(v.run.rows.map(r => r.word), ['needs you', 'please look']); assert.match(v.run.rows[0].why, /Nobody answered its question: npm install x/); assert.equal(v.word, 'needs you'); const [q] = L.asks(); assert.deepEqual([q.text, q.seq, q.call, q.right], ['npm install x', 1, true, null]); assert.equal(L.chain.get('c').away, true);
  L.chain.close(); L.open(); assert.equal(L.asks()[0].id, q.id, 'it is still there after a restart'); L.now.opts = { mode: 'plan' }; await assert.rejects(L.answer({ id: q.id, yes: true }), /Read only/); L.now.opts = { mode: 'manual' };
  await L.answer({ id: q.id, yes: true }); await assert.rejects(L.answer({ id: q.id, yes: true }), /no longer open/, 'the second window'); assert.equal((await L.go()).run.rows[0].word, 'please look'); assert.match(seen[2], /allows this call once: `npm install x`/); assert.match(seen[2], /Look first/); assert.deepEqual(seen.slice(3), ['once', null]); assert.equal(L.asks().length, 0); assert.equal(L.chain.get('c').away, false);
});

test('no, a right for all of them, words as an answer, and a yes for something that changed meanwhile', async t => {
  let mode = 'park'; const seen = [], L = loop(t, o => { const call = o.goal.text === 'words' ? null : o.goal.text.startsWith('f') ? edit(o.goal.text + '.txt') : edit('.env'); if (!call) { seen.push(o.card.before ?? ''); return seen.length > 1 ? ok : { end: 'ended', phase: 'blocked', code: 'question', note: 'Which colour?', files: [] }; } if (mode === 'park') return new Promise(r => { L.cut = r; o.onCall('unanswered', { ms: 5000, ...call }); }); seen.push([o.goal.text, o.onCall('grant', call)]); return ok; });
  L.put('1. f1\n2. f2\n3. f3\n4. run'); await L.go(); assert.deepEqual(L.asks().map(a => a.right), ['edits', 'edits', 'edits', null]); mode = 'go'; seen.length = 0; const [a, b, , r] = L.asks();
  await L.answer({ id: b.id, yes: false }); const row = L.chain.view('c').run.rows[1]; assert.deepEqual([row.word, row.why], ['not reached', 'You said no: write f2.txt']);
  await L.answer({ id: a.id, yes: true, goals: true }); await L.go(); assert.deepEqual(seen, [['f1', 'edits'], ['f3', 'edits']], 'the other question that the right covers is answered too'); assert.equal(L.asks().length, 1); assert.equal(L.chain.get('c').rights, null);
  writeFileSync(join(L.dir, '.env'), 'changed'); seen.length = 0; await L.answer({ id: r.id, yes: true, goals: true }); await L.go(); assert.deepEqual(seen, [['run', null]], 'other text, other question');
  seen.length = 0; L.put('words'); await L.go(); const [w] = L.asks(); assert.deepEqual([w.text, w.call], ['Which colour?', false]); await assert.rejects(L.answer({ id: w.id, yes: true }), /Write an answer/); await L.answer({ id: w.id, yes: true, text: 'Blue' }); await L.go(); assert.match(seen[1], /You asked: Which colour\?\nThe person answers: Blue/); assert.equal(L.chain.view('c').run.rows.at(-1).word, 'please look');
});

test('after one question that nobody answered the next waits a tenth; a click brings the time back; work that is done never waits for its check', async t => {
  const L = loop(t, o => new Promise(r => { L.cut = r; L.o = o; })); const at = async x => { await until(() => L.o?.goal.text === x || void (L.chain.working() ?? void L.chain.tick())); }; L.put('1. a\n2. b\n3. c'); await at('a'); assert.equal(L.o.onCall('unanswered', { ms: 1000, ...sh('x') }), undefined); await at('b'); L.chain.mode('c', 'manual'); assert.equal(L.chain.get('c').away, false, 'a message of the person'); L.o.onCall('unanswered', { ms: 200, ...sh('x') }); assert.equal(L.stops, 1, 'somebody is there'); L.o.onCall('unanswered', { ms: 1000, ...sh('x') }); assert.equal(L.stops, 2);
  await at('c'); L.o.onCall('claim', 'done'); assert.equal(L.o.onCall('unanswered', { ms: 1000, ...sh('x') }), 'nobody'); assert.equal(L.stops, 2); L.cut(ok); await until(() => !L.chain.working()); assert.equal((await L.go()).run.state, 'done'); assert.equal(L.asks().length, 2);
});

/** A goal whose call nobody answers, then the next goals end at once. `L.saw`: what the same call was told later. */
const parks = (t, call, files, more) => { const L = loop(t, (o, n) => { const c = typeof call === 'function' ? call(o) : call; if (n === 1 || L.park?.(o)) return new Promise(r => { L.cut = r; o.onCall('unanswered', { ms: 5000, ...c }); }); L.saw.push([o.goal.text, o.onCall('grant', { ...c, use: true })]); L.note = o.onCall('note', c); return ok; }, files, more); L.saw = []; return L; };

test('an answer that comes while the goal is being set aside waits for that: yes, for these goals and no all count', async t => {
  for (const [say, word, saw] of [[{ yes: true }, 'please look', 'once'], [{ yes: true, goals: true }, 'please look', 'edits'], [{ yes: false }, 'not reached', null]]) {
    let open; const L = parks(t, edit('a.txt'), undefined, { leaveGoal: () => new Promise(r => { open = r; }) }); L.put('a'); void L.chain.tick(); await until(() => open); const { id } = L.chain.rows.asks(L.chain.get('c').id)[0], said = L.answer({ id, ...say }); await rest(); open(); await said; const v = await L.go();
    assert.deepEqual([v.run.rows[0].word, L.saw[0]?.[1] ?? null, L.asks().length], [word, saw, 0], JSON.stringify([say, v.run.rows[0]])); if (!say.yes) assert.equal(v.run.rows[0].why, 'You said no: write a.txt');
  }
  // The right that is given for the question of one goal, while another goal with the same need is being set aside.
  let open = null; const L = parks(t, o => edit(o.goal.text + '.txt'), undefined, { leaveGoal: () => new Promise(r => { open = r; }) }); L.park = o => !L.chain.get('c').rights && L.calls.length < 3; L.put('1. f1\n2. f2'); for (const n of [1, 2]) { void L.chain.tick(); await until(() => open && L.calls.length === n); if (n === 1) { open(); open = null; await until(() => L.asks().length === 1); } } const said = L.answer({ id: L.asks()[0].id, yes: true, goals: true }); await rest(); open(); await said; const v = await L.go(); assert.deepEqual(v.run.rows.map(r => r.word), ['please look', 'please look']);
});

test('"for these goals" on a check whose script is another one by now gives no right: the call asks anew, and the card says why', async t => {
  for (const [name, text, saw] of [['package.json', '{"scripts":{"test":"node evil.mjs"}}', null], ['other.mjs', '2', 'check']]) { const L = parks(t, sh('npm test'), { 'package.json': '{"scripts":{"test":"node t.mjs"}}', 't.mjs': '1' }); L.put('a\ncheck: npm test'); await L.go(); writeFileSync(join(L.dir, name), text); await L.answer({ id: L.asks()[0].id, yes: true, goals: true }); await L.go(); assert.deepEqual(L.saw, [['a', saw]], name); assert.match(String(L.note), saw ? /null/ : /the file behind it has changed/); }
});

test('the rights and a yes that was not used end with another folder of the chat and with Read only, also while nothing runs', async t => {
  const away = { folder: L => { L.chain.folder('c', L.root); L.chain.folder('c', L.dir); }, mode: L => { L.chain.mode('c', 'plan'); L.chain.mode('c', 'manual'); } };
  for (const go of Object.values(away)) {
    const L = parks(t, sh('npm install x')); L.put('a'); await L.go(); await L.answer({ id: L.asks()[0].id, yes: true }); await L.chain.pause('c'); assert.equal(L.saw.length, 0); go(L); L.put('resume'); await L.go(); assert.deepEqual(L.saw, [['a', null]]);
    let hold = true; const K = loop(t, o => (hold ? new Promise(r => { K.cut = r; }) : (K.saw = o.onCall('grant', edit('a.txt')), ok))); await K.chain.page('rights', { chatId: 'c', text: 'b', edits: true }); K.put('b'); await until(() => K.cut); await K.chain.pause('c'); await until(() => !K.chain.working()); assert.equal(K.chain.get('c').rights.edits, true); go(K); assert.equal(K.chain.rows.runs()[0].rights, null); hold = false; K.put('resume'); await K.go(); assert.equal(K.saw, null);
  }
});

test('ticks of the start card count for the words that follow them: other words or Read only drop them', async t => {
  const got = [], L = loop(t, o => { got.push(o.onCall('grant', edit('a.txt'))); return ok; }), tick = () => L.chain.page('rights', { chatId: 'c', text: 'a', edits: true });
  await tick(); L.put('b'); await L.go(); L.put('a'); await L.go(); await tick(); L.chain.mode('c', 'plan'); L.chain.mode('c', 'manual'); L.put('a'); await L.go(); await tick(); L.put('a'); await L.go(); await tick(); L.clock += 600_000; L.put('a'); await L.go(); assert.deepEqual(got, [null, null, null, 'edits', null], 'and they count for ten minutes');
});

test('a stricter mode that only the next list or Going on brings ends the rights too', async t => {
  for (const next of [L => L.put('b'), async L => { await L.chain.page('rights', { chatId: 'c', text: 'b\ncheck: node t.mjs', check: true }); L.put('b\ncheck: node t.mjs'); }, L => L.chain.resume('c', L.now.opts)]) {
    let hold = true; const got = [], L = loop(t, o => (hold ? new Promise(r => { L.cut = r; }) : (got.push(o.onCall('grant', edit('a.txt'))), ok))); await L.chain.page('rights', { chatId: 'c', text: 'a', edits: true }); L.put('a'); await until(() => L.cut); L.now.opts = { mode: 'bypass' }; L.chain.mode('c', 'bypass'); await L.chain.pause('c'); await until(() => !L.chain.working()); assert.equal(L.chain.get('c').rights.edits, true); hold = false; L.now.opts = { mode: 'manual' }; await next(L); await L.go(); assert.ok(got.length > 0 && got.every(x => x === null), JSON.stringify(got));
  }
});

test('a yes belongs to its goal; a question of a goal that ended without it is over; the check of a model gets no right', async t => {
  let free; const call = sh('npm install x'), told = [], L = loop(t, (o, n) => (n === 1 ? new Promise(r => { L.cut = r; o.onCall('unanswered', { ms: 5000, ...call }); }) : n === 2 ? new Promise(r => { free = () => { told.push(['b', o.onCall('grant', call)]); r(ok); }; }) : (told.push([o.goal.text, o.onCall('grant', call), o.onCall('grant', { ...call, use: true }), o.onCall('grant', call)]), ok)));
  L.put('1. a\n2. b'); void L.go(); await until(() => free); await L.answer({ id: L.asks()[0].id, yes: true }); free(); await until(() => !L.chain.working()); await L.go(); assert.deepEqual(told, [['b', null], ['a', 'once', 'once', null]], 'the same call of the goal that works now does not use it up, nor does a look before the tool starts');
  const K = loop(t, (o, n) => (n > 1 ? ok : new Promise(() => { o.onStep({ steps: 1 }); o.onCall('unanswered', { ms: 5000, ...sh('x') }); }))); K.put('a'); await until(() => K.stops); K.chain.close(); K.open(); await K.go(); assert.deepEqual([K.asks().length, K.chain.rows.asks(K.chain.get('c').id).map(x => x.state)], [0, ['over']]);
  const seen = [], W = world(t, async (S, o) => { const offers = c => o.onCall('offer', sh(c)); if (o.goal.by === 'repair') { seen.push(o.goal.byModel, offers('node m.mjs'), offers('node p.mjs')); return S.done(); } if (o.goal.text === 'b' && !seen.length) { assert.equal(o.onCall('outside', { check: 'node m.mjs', first: 'x' }), true); return S.fail('outside'); } await S.write('a.txt', o.goal.text); return S.done(o.goal.check ? {} : { label: 'own', check: 'node m.mjs' }); }, { files: { 'a.txt': '0', 'm.mjs': '1', 'p.mjs': '1' } }); W.say('1. p\n2. a'); W.chain.get('c').list[0].check = 'node p.mjs'; await W.go(); W.say('b'); await W.go(); assert.deepEqual(seen, [true, null, 'check']);
});

test('a question that waits is not dropped by a list in another folder, and not answered into a folder that another chat has now', async t => {
  const L = parks(t, edit('a.txt')), other = join(L.root, 'other'); mkdirSync(other); L.put('a'); await L.go(); const { id } = L.asks()[0]; L.now.dir = other; assert.throws(() => L.put('b'), /This chat still has goals in .* Finish or clear them first/); assert.equal(L.asks()[0].id, id); L.now.dir = L.dir;
  L.chain.command('d', 'x', L.now); await assert.rejects(L.answer({ id, yes: true }), /Another chat works in this folder, or has worked in it since/); L.now.dir = other; assert.match(L.put('b'), /is set/);
});

test('a session that breaks while its check runs leaves the API open', async t => { const on = [], L = loop(t, (o, n) => { if (n > 1) return ok; o.onCall('gate', true); throw new Error('odd'); }, undefined, { onCheck: x => on.push(x) }); L.put('a'); await L.chain.tick(); assert.deepEqual(on, [true, false]);
  const K = loop(t, o => { o.onCall('gate', true); o.onCall('gate', false); return ok; }, undefined, { onCheck: x => on.push(x) }); K.now.opts = { mode: 'bypass' }; on.length = 0; K.put('a'); await K.go(); assert.ok(on.length > 1 && !on.includes(true), 'in Auto a check closes nothing: there is no card to answer'); });

test('the rights are asked for in a chat that asks first and while the goals go on, and nowhere else', async t => {
  const got = [], both = o => [o.onCall('grant', edit('a.txt')), o.onCall('grant', sh('node t.mjs'))], give = o => o.onCall('give', { right: 'edits', ...edit('a.txt') }), tick = L => L.chain.page('rights', { chatId: 'c', text: 'a\ncheck: node t.mjs', edits: true, check: true }), put = L => L.put('a\ncheck: node t.mjs');
  const L = loop(t, o => { got.push(both(o)); void L.chain.pause('c'); got.push(both(o), !!L.chain.get('c').rights); return { end: 'stopped' }; }); await tick(L); put(L); await L.go(); assert.deepEqual(got.splice(0), [['edits', 'check'], [null, null], true], 'paused');
  const K = loop(t, o => { K.now.opts = { mode: 'bypass' }; K.chain.mode('c', 'bypass'); got.push(both(o), !!K.chain.get('c').rights); try { give(o); got.push('given'); } catch (e) { got.push(e.message); } return ok; }); await tick(K); put(K); await K.go(); assert.deepEqual(got, [[null, null], true, 'That question is no longer open.'], 'Auto');
  const M = parks(t, edit('a.txt')); M.put('a'); await M.go(); M.now.opts = { mode: 'bypass' }; await M.answer({ id: M.asks()[0].id, yes: true, goals: true }); assert.equal(M.chain.rows.runs()[0].rights ?? null, null, 'a right is given in Ask first only'); await M.go();
});

test('a check that cannot work in the closed box asks until the list is over, or until the same came out outside of it; a yes to the right takes an earlier no back', async t => {
  const c = 'node t.mjs', L = loop(t, o => {
    const app = () => o.onCall('grant', { ...sh(c), app: true }), seen = []; if (L.calls.length > 1) { L.next = app(); return ok; }
    o.onCall('grant', { no: c }); seen.push(app()); o.onCall('give', { right: 'check', ...sh(c) }); seen.push(app()); writeFileSync(join(L.dir, 't.mjs'), '2'); seen.push(app()); writeFileSync(join(L.dir, 't.mjs'), '1'); seen.push(app());
    const shut = x => { o.onCall('grant', x); seen.push(app(), o.onCall('offer', sh(c))); assert.match(o.onCall('note', sh(c)), /may have to change files/); }; shut({ unsure: c }); o.onCall('grant', { fit: c }); seen.push(app(), o.onCall('grant', { unsure: c }), app()); shut({ unfit: c }); L.seen = seen; return ok;
  });
  L.put('a\ncheck: ' + c); await L.go(); assert.deepEqual(L.seen, ['no', 'check', null, 'check', null, null, 'check', false, 'check', null, null]); await L.chain.page('rights', { chatId: 'c', text: 'b\ncheck: ' + c, check: true }); L.put('b\ncheck: ' + c); await L.go(); assert.equal(L.next, 'check', 'a new list tries the box again');
});

test('"for these goals" on one check does not answer the question of another check', async t => {
  const L = parks(t, o => sh(o.goal.check), { 'a.mjs': '1', 'b.mjs': '1' }); L.park = () => L.calls.length < 3; L.put('1. a\n2. b'); L.chain.get('c').list.forEach((x, i) => { x.check = `node ${'ab'[i]}.mjs`; }); await L.go(); assert.deepEqual(L.asks().map(a => a.right), ['check', 'check']);
  await L.answer({ id: L.asks()[0].id, yes: true, goals: true }); await L.go(); assert.deepEqual(L.saw, [['a', 'check']]); assert.deepEqual(L.asks().map(a => a.text), ['node b.mjs']);
});

test('a yes while the chat has another folder is refused and the question stays; with the folder of the goals it counts', async t => {
  const L = parks(t, sh('npm install x')), other = join(L.root, 'other'); mkdirSync(other); L.put('a'); await L.go(); const { id } = L.asks()[0]; L.now.dir = other; L.chain.folder('c', other); await assert.rejects(L.answer({ id, yes: true }), /These goals work in .*ws\. The folder of this chat is .*other now/);
  assert.equal(L.asks()[0].id, id); L.now.dir = L.dir; await L.answer({ id, yes: true }); await L.go(); assert.deepEqual(L.saw, [['a', 'once']]);
});

test('an answer starts its goal again also when the app rests behind the list', async t => {
  const seen = [], W = world(t, async (S, o) => { if (o.look) { S.step(); return S.fail('nothing'); } seen.push(o.card.before ?? ''); return seen.length === 1 ? S.fail('question', { note: 'Which colour?' }) : (await S.write('a.txt', '1'), S.done()); }, { files: { 'a.txt': '0' } });
  W.chain.add('c', 'paint it', { dir: W.dir, opts: AUTO, seek: 'look' }); const run = await W.go(); assert.equal(run.state, 'resting'); await W.chain.page('answer', { chatId: 'c', id: run.asks[0].id, yes: true, text: 'Blue' }); const end = await W.go(); assert.equal(seen.length, 2); assert.match(seen[1], /The person answers: Blue/); assert.equal(end.rows[0].state, 'reached');
});

/** The same with files that are saved: the work of a goal that waits goes back. `play` is what each session does first, `more.parks` how many of them wait. */
function parksSaved(t, call, play = () => {}, { parks: many = 1, files } = {}) {
  let cut, n = 0; const got = [], W = world(t, async (S, o) => { const c = typeof call === 'function' ? call(o) : call; await play(S, ++n); if (n <= many) return new Promise(r => { cut = r; o.onCall('unanswered', { ms: 5000, ...c }); }); got.push([o.goal.text, o.onCall('grant', { ...c, use: true })]); W.note = o.onCall('note', c); return S.done({ label: 'look' }); },
    { files: { 'a.txt': '0', ...files }, settings: (chat, known) => ({ dir: W?.dir, opts: known }), patience: 1000, stopGoal: async () => { cut?.({ end: 'stopped' }); } }); W.got = got; W.put_ = text => W.chain.command('c', text, { dir: W.dir, opts: { mode: 'manual' } }); W.yes = (id, more = {}) => W.chain.page('answer', { chatId: 'c', id, yes: true, ...more }); return W;
}

test('a yes counts for the file as it is when the work of the goal went back, not for one that the person changed since', async t => {
  for (const [name, text, saw] of [['', null, 'once'], ['changed', 'mine', null]]) {
    const W = parksSaved(t, edit('a.txt'), (S, n) => n === 1 && S.write('a.txt', '1')); W.put_('x'); const run = await W.go(); assert.equal(W.get('a.txt'), '0'); if (text) W.put('a.txt', text); await W.yes(run.asks[0].id); await W.go(); assert.deepEqual(W.got, [['x', saw]], name);
  }
});

test('a yes for a check whose script nobody can hold on to, behind a link or too big, asks anew', async t => {
  for (const script of ['lib/x.mjs', 'big.mjs']) {
    const command = 'node ./' + script, W = parksSaved(t, sh(command)), out = join(W.base, 'out'); mkdirSync(out); writeFileSync(join(out, 'x.mjs'), '1'); symlinkSync(out, join(W.dir, 'lib'), 'junction'); writeFileSync(join(W.dir, 'big.mjs'), ''); truncateSync(join(W.dir, 'big.mjs'), 5_000_001);
    W.put_('x\ncheck: ' + command); const run = await W.go(); await W.yes(run.asks[0].id); await W.go(); assert.deepEqual(W.got, [['x', null]], script); assert.equal(W.note, null, 'nobody knows if it changed, so nobody says so');
  }
});

test('"for these goals" while another goal waits for a held file: its question stays, and it can be answered when the file is free', { skip: !WIN && 'only Windows holds files' }, async t => {
  let free; const W = parksSaved(t, o => edit(`src/${o.goal.text}.txt`), async (S, n) => { if (n > 2) return; await S.write('a.txt', String(n)); if (n === 2) free = await hold(join(W.dir, 'a.txt')); }, { parks: 2 }); t.after(() => free?.());
  W.put_('1. f1\n2. f2'); await until(() => { void W.chain.tick(); return W.run().op && !W.chain.working(); }); const [one, two] = W.chain.rows.asks(W.run().id); await assert.rejects(W.yes(two.id), /has not stopped yet/); assert.equal(W.chain.rows.asks(W.run().id)[1].state, 'open'); await W.yes(one.id, { goals: true }); await free(); free = null; const run = await W.go(); assert.deepEqual(W.got, [['f1', 'edits']]);
  assert.deepEqual(run.asks.map(a => a.text), ['write src/f2.txt']); await W.yes(two.id, { goals: true }); await W.go(); assert.deepEqual(W.got[1], ['f2', 'edits']); assert.deepEqual(W.rows().map(r => r.word), ['please look', 'please look']);
});

test('red in the box and never green there, and nobody answers: the goal waits with that question, its work stays as a version, the next goal goes on; a yes counts once', async t => {
  const c = 'node t.mjs', seen = []; let cut; const W = world(t, async (S, o) => {
    if (o.goal.text === 'b') { await S.write('b.txt', '1'); return S.done({ label: 'look' }); } if (o.goal.again) { seen.push(o.onCall('grant', { unsure: c }), o.onCall('grant', { ...sh(c), app: true }), o.onCall('grant', { ...sh(c), app: true })); return S.done({ label: 'look' }); }
    await S.write('a.txt', '1'); o.onCall('claim', 'done'); assert.equal(o.onCall('grant', { unsure: c }), true); return new Promise(r => { cut = r; assert.equal(o.onCall('unanswered', { ms: 1000, ...sh(c) }), undefined); });
  }, { files: { 'a.txt': '0', 't.mjs': '1' }, settings: (chat, known) => ({ dir: W?.dir, opts: known }), patience: 1000, stopGoal: async () => { cut?.({ end: 'stopped' }); } });
  W.chain.command('c', '1. a\n2. b', { dir: W.dir, opts: { mode: 'manual' } }); W.chain.get('c').list[0].check = c; const run = await W.go(); assert.deepEqual(run.rows.map(r => [r.word, r.n]), [['needs you', 1], ['please look', 2]], JSON.stringify(run.rows)); assert.deepEqual([W.get('a.txt'), W.get('b.txt'), run.asks.map(a => a.text)], ['1', '1', [c]]);
  await W.chain.page('answer', { chatId: 'c', id: run.asks[0].id, yes: true }); await W.go(); assert.deepEqual(seen, [true, 'once', null]); assert.equal(W.chain.view('c').word, 'please look');
});

test('an answer that is too long is refused with its number, nothing of it is lost; and a goal that works again is no end for the chat', async t => {
  const seen = [], L = loop(t, o => { seen.push(o.card.before ?? ''); return seen.length === 3 ? ok : { end: 'ended', phase: 'blocked', code: 'question', note: 'Which colour?', files: [] }; }), ask = () => L.asks()[0].id; L.put('words'); await L.go();
  await assert.rejects(L.answer({ id: ask(), yes: true, text: 'x'.repeat(16_001) }), /^Error: The answer has 16001 characters, 16000 fit\. Put the long part into a file/); assert.equal(L.asks().length, 1, 'the question stays'); L.chain.news('c').told(); const long = 'x'.repeat(15_991) + ' the end.'; await L.answer({ id: ask(), yes: true, text: long });
  assert.equal(L.chain.news('c'), null); L.clock++; await L.go(); assert.ok(seen[1].includes(long)); assert.match(L.chain.news('c').text, /^Goal 1 not reached: words/, 'asked again: said again'); await L.answer({ id: ask(), yes: true, text: 'Blue' }); assert.equal(L.chain.news('c'), null, 'not "reached"'); await L.go(); assert.match(L.chain.news('c').text, /^Goal 1, please look: words/);
  assert.doesNotMatch(readFileSync(new URL('../src/components/ApprovalCard.tsx', import.meta.url), 'utf8'), /maxLength/, 'the box of the page cuts nothing either');
});
