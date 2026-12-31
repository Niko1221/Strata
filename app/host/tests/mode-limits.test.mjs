// What each mode may do: Plan and Time-skip ("unattended") never act in a program outside the sandbox, no request can name "unattended", the
// model is not sent to a question that nobody answers, and Manual, Plan and Time-skip do not start on changed permission files.
import test from 'node:test';
import assert from 'node:assert/strict';
import { spawn, spawnSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import { appendFileSync, closeSync, constants, copyFileSync, cpSync, existsSync, mkdirSync, mkdtempSync, openSync, readFileSync, readdirSync, rmSync, writeFileSync } from 'node:fs';
import { createServer } from 'node:net';
import { tmpdir } from 'node:os';
import { dirname, join } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { startScriptedWorker } from './helpers/scripted-worker.mjs';
import { createAgentBridge } from '../server/agent/agent-bridge.mjs';
import { resolveHarness } from '../server/agent/harness-runtime.mjs';
import { apply } from '../server/agent/plugins/strata-gate.mjs';
import { bundledPython } from '../server/control-runtime.mjs';
import { MODE_PRESETS } from '../server/agent/profile.mjs';

const HOST = fileURLToPath(new URL('..', import.meta.url));
const skip = !process.env.STRATA_HARNESS_DIR || !resolveHarness({ env: process.env }).ok ? 'STRATA_HARNESS_DIR is not set to a built Harness' : false;
const cleanup = dir => { try { rmSync(dir, { recursive: true, force: true, maxRetries: 3 }); } catch { /* best effort */ } };

/** A stand-in for the Harness gateway: it answers every message and writes no file. */
function fakeHarness(root) {
  const dir = join(root, 'harness');
  mkdirSync(join(dir, 'lib'), { recursive: true }); mkdirSync(join(dir, 'node_modules'));
  writeFileSync(join(dir, 'package.json'), JSON.stringify({ name: 'fake-harness', version: '0.0.0-test', type: 'module' }));
  copyFileSync(new URL('./helpers/fake-harness.mjs', import.meta.url), join(dir, 'lib', 'bin.js'));
  return dir;
}

/** The gate's listeners for a chat in `preset`. */
function gate(preset) {
  const on = {};
  const ctx = { on: (event, fn) => { (on[event] ??= []).push(fn); }, inject: () => {}, sessions: new Map(), permissionPresets: { current: () => preset }, approval: { overrideOf: () => 'never' },
    get: name => (name === 'sandboxPolicy' ? { resolve: () => ({ mode: { 'strata-plan': 'read-only', 'strata-unattended': 'workspace-write' }[preset] ?? 'danger-full-access' }) } : undefined) };
  apply(ctx);
  const agent = { session: { header: { origin: 'user' }, log: [] } };
  return {
    before: (name, args = {}) => on['tools/pre-execute'][0]({ name, arguments: args, agent }, async () => ({ kind: 'allow' })),
    notice: async (text, ...kinds) => { const all = (await on['agent/pre-step'][0]({ agent }, async () => ({ kind: 'enter', messages: (kinds.length ? kinds : ['tool-jobs']).map(kind => ({ role: 'user', source: { kind }, content: [{ type: 'text', text }] })) }))).messages.map(m => m.content[0].text); return kinds.length ? all : all[0]; },
    after: async (name, text) => { const content = [{ type: 'text', text }]; return ((await on['tools/post-execute'][0]({ name, arguments: {}, agent }, { content }, async () => ({ kind: 'accept' }))).content ?? content)[0].text; },
  };
}

const RESOURCES = ['list_mcp_resources', 'list_mcp_resource_templates', 'read_mcp_resource'];
const OUTSIDE = ['mcp__custom-marks__touch', 'mcp__strata-commands__make', 'mcp__browser__browser_navigate', 'mcp__strata-admin__run_as_administrator', 'mcp__strata-memory__memory_remember', 'mcp__strata-memory__memory_forget'];

test('Plan and Time-skip run nothing that acts outside the sandbox; Manual asks and Bypass runs it', async () => {
  const plan = gate('strata-plan'), trial = gate('strata-unattended'), manual = gate('strata-manual'), bypass = gate('strata-bypass');
  for (const name of [...RESOURCES, ...OUTSIDE]) {
    assert.equal((await plan.before(name)).kind, 'deny', `Plan: ${name}`);
    const no = await trial.before(name, { scope: 'global' });
    assert.equal(no.kind, 'deny', `Time-skip: ${name}`);
    assert.match(no.reason, /trial in a copy.*nobody was asked.*say so/s, 'the model reads why, and what to do instead');
    // A saved rule steers every later chat: it needs a yes, so also Bypass does not write one.
    assert.equal((await bypass.before(name)).kind, /memory_(?:remember|forget)$/.test(name) ? 'deny' : 'allow', `Bypass: ${name}`);
  }
  for (const name of RESOURCES) assert.equal((await manual.before(name)).kind, 'ask', `Manual: ${name}`);
  // What only looks, the files of the copy, commands and the app's own browser stay.
  for (const name of ['read', 'write', 'edit', 'pwsh', 'bash', 'web_search', 'mcp__strata-instructions__notes', 'mcp__strata-memory__memory_recall', 'mcp__strata-memory__workspace_search', 'mcp__strata-visual-browser__browser_open'])
    assert.equal((await trial.before(name)).kind, 'allow', `Time-skip: ${name}`);
});

test('in a closed box the model is not sent to a question that nobody answers', async () => {
  const marker = '[sandbox: file access denied under workspace-write mode]';
  const hint = kind => `[sandbox: escalation available — retry this exact ${kind} once with sandbox_permissions (the narrowest wider mode that suffices) + justification; the approval prompt asks the user]`;
  for (const preset of ['strata-unattended', 'strata-plan']) {
    assert.equal(await gate(preset).after('pwsh', `out\n${marker}\n${hint('command')}\n[exit code: 1]`), `out\n${marker}\n[exit code: 1]`);
    assert.equal(await gate(preset).after('job_output', `${marker}\n${hint('command')}\nx\n${hint('command')}`), `${marker}\nx`);
    assert.equal(await gate(preset).after('write', `Error: ${marker}\n${hint('operation')}`), `Error: ${marker}`);
  }
  // The notice that a background command ended (dsh-tool-jobs) puts both lines into one.
  const notice = more => `background job pwsh-1 (pwsh: x) finished [status: completed, exit code: 1; ${marker}${more}]. Read its output with job_output.`, offer = notice(' ' + hint('command'));
  for (const preset of ['strata-unattended', 'strata-plan']) assert.equal(await gate(preset).notice(offer), notice(''), preset);
  assert.equal(await gate('strata-manual').notice(offer), offer);
  assert.deepEqual(await gate('strata-unattended').notice(offer, 'user'), [offer], 'the words of the person stay as they are');
  assert.deepEqual(await gate('strata-unattended').notice(offer, 'user', 'tool-jobs'), [offer, notice('')], 'also beside a notice');
  assert.equal(await gate('strata-unattended').after('read', hint('command')), hint('command'), 'a file that holds this line is shown as it is');
  const no = await gate('strata-unattended').before('write', { file_path: 'x', content: 'x', sandbox_permissions: 'danger-full-access', justification: 'x' });
  assert.match(no.reason, /own folder and in the TEMP folder.*nobody was asked/s);
  assert.match(MODE_PRESETS.unattended.description, /in this folder and in the TEMP folder only/, 'the Harness tells the model this too');
});

test('Time-skip with the real Harness: a write outside is refused without the offer to ask, TEMP stays open', { skip, timeout: 120_000 }, async t => {
  const worker = await startScriptedWorker({});
  const dir = mkdtempSync(join(tmpdir(), 'strata-limits-')), ws = join(dir, 'ws'); mkdirSync(ws);
  // On Linux the whole of /tmp is open to a sandboxed command, so "outside" lies beside the program there.
  const outside = join(dirname(process.platform === 'win32' ? tmpdir() : HOST.replace(/\/$/, '')), `strata-limits-${process.pid}.txt`), temp = join(tmpdir(), 'temp-file.txt');
  const bridge = createAgentBridge({ dataDir: dir, localInstances: () => [{ id: 'i', label: 'S', baseUrl: worker.url, modelId: 'scripted-model', context: 32768 }], connections: () => [], env: process.env, startTimeoutMs: 90_000 });
  t.after(async () => { await bridge.close(); await worker.close(); cleanup(dir); rmSync(outside, { force: true }); });
  const write = async file => {
    await bridge.runTurn({ chatId: 'c-' + Math.random(), message: `SCRIPT:call write ${JSON.stringify({ file_path: file, content: 'x' })}`, workspacePath: ws, mode: 'unattended', onFrame: () => {} });
    return JSON.parse(worker.requests.at(-1).raw).messages.findLast(m => m.role === 'tool').content;
  };
  const read = JSON.stringify(await write(outside));
  assert.equal(existsSync(outside), false);
  assert.match(read, /file access denied/);
  assert.doesNotMatch(read, /escalation available|asks the user/);
  await write(temp);
  assert.equal(existsSync(temp), true, 'tests of a project need a TEMP folder');
  // A command in the background is refused later, and the model reads it in the notice of its end.
  await bridge.runTurn({ chatId: 'c-notice', message: `SCRIPT:call ${process.platform === 'win32' ? 'pwsh' : 'bash'} ${JSON.stringify({ command: `sleep 1; echo x > '${outside}'`, description: 'x', run_in_background: true })}`, workspacePath: ws, mode: 'unattended', onFrame: () => {} });
  const text = m => (typeof m.content === 'string' ? m.content : (m.content ?? []).map(p => p.text ?? '').join('\n'));
  let told = null;
  for (let i = 0; i < 200 && !told; i++) { told = worker.requests.flatMap(q => JSON.parse(q.raw).messages).filter(m => m.role === 'user').map(text).find(m => /background job \S+ .*finished/s.test(m)); if (!told) await new Promise(r => setTimeout(r, 100)); }
  // A Linux without bubblewrap and Landlock has nothing to hold the command with: it is not run at all, and that is what the notice says.
  assert.match(told ?? 'no notice came', process.platform === 'win32' ? /finished \[status: .*file access denied/s : /finished \[status: .*(file access denied|refusing to run the command unconfined)/s);
  assert.doesNotMatch(told, /escalation available|asks the user/);
  assert.equal(existsSync(outside), false);
});

const freePort = () => new Promise(done => { const s = createServer(); s.listen(0, '127.0.0.1', () => { const { port } = s.address(); s.close(() => done(port)); }); });
/** A setting of the stand-in Harness. (The bridge does not hand such a variable on.) */
const fakeSet = (dir, vars) => { const program = join(dir, 'lib/bin.js'); writeFileSync(program, `Object.assign(process.env, ${JSON.stringify(vars)});\n${readFileSync(program, 'utf8')}`); return dir; };

test('a request cannot start a chat in the mode "unattended": it is Manual, like every unknown word', { timeout: 200_000 }, async t => {
  const home = mkdtempSync(join(tmpdir(), 'strata-mode-word-')), port = await freePort();
  mkdirSync(join(home, 'dist')); writeFileSync(join(home, 'dist', 'index.html'), '<html><head></head><body></body></html>');
  const secret = 'w'.repeat(64), base = `http://127.0.0.1:${port}`;
  // Every Node program writes down when it starts whether it can read the secret. Node also stands in for the Python of Strata Control, which the host
  // starts at once and for the older Time-skip.
  const seen = join(home, 'started.txt'), watch = join(home, 'watch.cjs');
  writeFileSync(watch, `require('node:fs').appendFileSync(${JSON.stringify(seen)}, JSON.stringify({ pid: process.pid, args: process.argv.slice(1).join(' '), secret: !!process.env.STRATA_WINDOW_TOKEN }) + '\\n');`);
  const control = join(home, 'control'), python = bundledPython(control);
  mkdirSync(dirname(python), { recursive: true }); mkdirSync(join(control, 'strata_control')); writeFileSync(join(control, 'strata.py'), ''); copyFileSync(process.execPath, python);
  const host = spawn(process.execPath, ['server/index.mjs'], { cwd: HOST, stdio: 'ignore', windowsHide: true, env: { ...process.env, STRATA_HOME: home, STRATA_MODELS_DIR: join(home, 'models'), STRATA_PORT: String(port), STRATA_BIND: '127.0.0.1',
    STRATA_SHARE_PORT: String(await freePort()), STRATA_TUNNEL_PORT: String(await freePort()), STRATA_WORKSPACE: home, STRATA_REAL_ENGINE: '0', STRATA_COMPONENTS_DIR: join(home, 'components'), STRATA_DIST: join(home, 'dist'),
    STRATA_HARNESS_DIR: fakeSet(fakeHarness(home), { FAKE_HARNESS_MODE_MS: '400', FAKE_HARNESS_SLOW_MS: '300', FAKE_HARNESS_NO_MODE: join(home, 'no-mode') }), STRATA_WINDOW_TOKEN: secret, STRATA_CONTROL_DIR: control, STRATA_SETTINGS_FILE: join(home, 'settings.json'), STRATA_NO_ACQUIRE: '1', STRATA_TIMESKIP_DIR: join(home, 'trials'), NODE_OPTIONS: `--require "${watch.replaceAll('\\', '/')}"` } });
  const gone = new Promise(r => host.once('exit', r));
  t.after(async () => { if (host.exitCode === null) { if (process.platform === 'win32') spawnSync('taskkill', ['/PID', String(host.pid), '/T', '/F'], { windowsHide: true }); else host.kill('SIGKILL'); } await gone; cleanup(home); });
  let up = false;
  for (let i = 0; i < 300 && !up; i++) { try { up = (await fetch(`${base}/api/health`)).ok; } catch { await new Promise(r => setTimeout(r, 200)); } }
  assert.ok(up, 'host started');
  const post = (path, body, headers = { 'x-strata-token': secret }) => fetch(base + path, { method: 'POST', headers: { 'content-type': 'application/json', ...headers }, body: JSON.stringify(body) });

  // The secret of the window: every change needs it, from a program and from a development page too, and the page does not hold it.
  const custom = { kind: 'custom', name: 'S', baseUrl: 'http://127.0.0.1:9/v1', protocol: 'openai-chat', apiKey: 'k', models: [{ id: 'm1', name: 'M', contextMax: 64000 }] };
  assert.equal((await fetch(base + '/')).ok && (await (await fetch(base + '/')).text()).includes(secret), false);
  assert.equal((await post('/api/model-providers', custom, {})).status, 403, 'a program without the secret');
  assert.equal((await post('/api/model-providers', custom, { origin: 'http://localhost:5199' })).status, 403, 'a development page without the secret');
  const saved = await (await post('/api/model-providers', custom)).json();
  assert.ok(saved.connections?.[0]?.id, JSON.stringify(saved));

  // A list with one word reads like that word where a program only looks the word up.
  const send = async body => (await (await post('/api/chat/stream', { history: [], remoteModel: { connectionId: saved.connections[0].id, modelId: 'm1' }, ...body })).text()).split('\n').filter(Boolean).map(line => JSON.parse(line));
  let n = 0;
  for (const [mode, want] of [['unattended', 'manual'], [['unattended'], 'manual'], [['bypass'], 'manual'], [{}, 'manual'], [7, 'manual'], ['auto', 'manual'], [undefined, 'manual'], ['plan', 'plan'], ['bypass', 'bypass']]) {
    const frames = await send({ sessionId: `m-${++n}`, requestId: `r-${n}`, mode, message: 'hello' });
    assert.equal(frames.find(f => f.type === 'start')?.mode, want, `${JSON.stringify(mode)}: ${JSON.stringify(frames.slice(0, 3))}`);
  }

  // The reply without the agent needs a real browser: here only the text of the program says that it gets the same word.
  assert.match(readFileSync(join(HOST, 'server/index.mjs'), 'utf8').replaceAll('\r\n', '\n'), /runVisualBrowserTurn\(\{[^]{0,900}?\n\s+mode: body\.mode,\n/);

  // An idle chat (m-9 is in Bypass) is being set to Plan, which takes a moment here: a message waits for that, and Stop still stops it.
  const change = (sessionId, mode, n) => post('/api/chat/mode', { sessionId, mode, n }).then(async r => [r.status, await r.json()]);
  const running = async sessionId => (await (await fetch(base + '/api/chat/active')).json()).turns.find(x => x.chatId === sessionId);
  const first = change('m-9', 'plan'); await new Promise(r => setTimeout(r, 100));
  const waited = await send({ sessionId: 'm-9', requestId: 'r-now', mode: 'plan', message: 'hello again' });
  assert.deepEqual([waited.find(f => f.type === 'start')?.mode, waited.at(-1).type, waited.find(f => f.type === 'error')?.message], ['plan', 'done', undefined], 'a message right after the change');
  assert.equal((await first)[1].applied, true);
  const second = change('m-9', 'manual'); await new Promise(r => setTimeout(r, 100));
  const stopped = send({ sessionId: 'm-9', requestId: 'r-stopped', mode: 'manual', message: 'never sent' });
  for (let i = 0; i < 20 && (await running('m-9'))?.requestId !== 'r-stopped'; i++) await new Promise(r => setTimeout(r, 10));
  assert.equal((await (await post('/api/chat/stop', { sessionId: 'm-9', requestId: 'r-stopped' })).json()).stopped, true);
  assert.deepEqual((await stopped).filter(f => ['start', 'done'].includes(f.type)).map(f => [f.type, f.cancelled]), [['done', true]], 'a message stopped while it waits is not sent');
  assert.equal((await second)[1].applied, true);

  // The agent begins a reply by itself while the page still shows an idle chat: the pick is for that reply too.
  for (const [from, to] of [['bypass', 'plan'], ['bypass', 'manual'], ['manual', 'bypass']]) {
    const own = `own-${from}-${to}`;
    await send({ sessionId: own, requestId: 'r-' + own, mode: from, message: 'SCRIPT:bg' });
    let reply; for (let i = 0; i < 200 && !(reply = await running(own)); i++) await new Promise(r => setTimeout(r, 10));
    assert.deepEqual([reply?.wake, reply?.mode], [true, from]);
    const [status, answer] = await change(own, to), now = await running(own);
    assert.deepEqual([status, answer.applied, now?.requestId, now?.mode], [200, true, reply.requestId, to], own + JSON.stringify(answer));
  }
  // A pick that is older than the message changes nothing, and the answer says what the chat has.
  const talk = send({ sessionId: 'talk', requestId: 'r-talk', mode: 'manual', message: 'SCRIPT:slow' });
  for (let i = 0; i < 300 && (await running('talk'))?.state !== 'running'; i++) await new Promise(r => setTimeout(r, 10));
  assert.deepEqual((await change('talk', 'bypass', Date.now() - 60_000)).map(a => a.mode ?? a), [200, 'manual']);
  assert.equal((await running('talk'))?.mode, 'manual');
  await talk;

  // The number that a message brings decides, and its first frame says what the chat has. A page that was away finds it in the list.
  const n0 = Date.now(), began = async (mode, modeN) => { const f = (await send({ sessionId: 'words', requestId: 'r-' + mode + modeN, mode, modeN, message: 'hello' })).find(f => f.type === 'start'); return [f.mode, f.pick]; };
  const listed = async () => (await (await fetch(base + '/api/chat/active')).json()).modes.filter(m => m.chatId === 'words').map(({ chatId, ...m }) => m);
  assert.deepEqual([await began('plan', n0), await began('bypass', n0 + 5), await began('plan', n0 + 1), await began('bypass', n0 + 2)], [['plan', { mode: 'plan', n: n0 }], ['bypass', { mode: 'bypass', n: n0 + 5 }], ['plan', { mode: 'bypass', n: n0 + 5 }], ['bypass', { mode: 'bypass', n: n0 + 5 }]], 'an older window still shows Read only: its message begins in that');
  assert.deepEqual(await listed(), [{ mode: 'bypass', n: n0 + 5 }]);
  // The Harness does not take a pick: the refusal and the list say what the chat has, and why.
  writeFileSync(join(home, 'no-mode'), ''); const [status, no] = await change('words', 'plan', n0 + 9), { error: why, ...has } = no; rmSync(join(home, 'no-mode'));
  assert.equal(status, 409, why); assert.deepEqual([has, await listed()], [{ mode: 'bypass', n: n0 + 10, why }, [{ mode: 'bypass', n: n0 + 10, why }]]);
  writeFileSync(join(home, 'no-mode'), ''); const unsent = await send({ sessionId: 'words', requestId: 'r-unsent', mode: 'plan', modeN: n0 + 20, message: 'hello' }); rmSync(join(home, 'no-mode'));
  assert.deepEqual(unsent.filter(f => ['start', 'error', 'done'].includes(f.type)).map(f => [f.type, f.code, f.message]), [['error', 'mode-unavailable', 'Read only could not be set, so your message was not sent.']], 'the page puts the words back by this code');

  const trial = join(home, 'trial'); mkdirSync(trial); writeFileSync(join(trial, 'a.txt'), 'x');
  await (await post('/api/timeskip/start', { legacy: true, useAgent: false, prompt: 'x', workspace: trial })).text();
  const started = readFileSync(seen, 'utf8').trim().split('\n').map(line => JSON.parse(line)), others = started.filter(p => p.pid !== host.pid);
  assert.equal(started.find(p => p.pid === host.pid)?.secret, true, 'the host itself was given the secret');
  assert.ok(others.some(p => p.args.includes('strata.py timeskip run')), JSON.stringify(others));
  assert.deepEqual(others.filter(p => p.secret), [], 'no program that the host starts can read the secret');
});

/** A finished version as the release script lays it out: a copy of the host beside SHA256SUMS. */
function finishedVersion() {
  const root = mkdtempSync(join(tmpdir(), 'strata-rules-')), ws = join(root, 'ws'), server = join(root, 'host/server'); mkdirSync(ws);
  cpSync(join(HOST, 'server'), server, { recursive: true }); copyFileSync(join(HOST, 'package.json'), join(root, 'host/package.json'));
  const names = readdirSync(server, { recursive: true, withFileTypes: true }).filter(e => e.isFile()).map(e => join(e.parentPath, e.name).slice(root.length + 1));
  writeFileSync(join(root, 'SHA256SUMS'), names.map(f => `${createHash('sha256').update(readFileSync(join(root, f))).digest('hex')}  ${f.replaceAll('\\', '/')}\n`).join('') + `${'0'.repeat(64)}  host/dist/index.html\n`);
  return { root, ws, server, harness: fakeHarness(root), load: file => import(pathToFileURL(join(server, file)).href) };
}
/** Another program holds the file for a while: nobody else can read it. */
function holder(file) {
  const text = readFileSync(file); let fd = null;
  return {
    hold: () => { if (process.platform === 'win32') fd = openSync(file, constants.O_RDONLY | 0x10000000 /* UV_FS_O_EXLOCK */); else { fd = true; rmSync(file); mkdirSync(file); } },
    free: () => { if (fd === null) return; if (fd === true) { rmSync(file, { recursive: true }); writeFileSync(file, text); } else closeSync(fd); fd = null; },
  };
}
const ENGLISH = Object.values(JSON.parse(readFileSync(new URL('../src/locales/tools-en.json', import.meta.url), 'utf8')));

test('the check of the permission files names each file that was changed or is gone, and no file that holds no rule', async t => {
  const { root, server, load } = finishedVersion(); t.after(() => cleanup(root));
  const { checkRuleFiles } = await load('agent/rule-files.mjs'), clean = { changed: [], unread: [] };
  assert.deepEqual(await checkRuleFiles(0), clean);
  for (const name of ['agent/plugins/strata-gate.mjs', 'agent/profile.mjs', 'agent/agent-bridge.mjs', 'agent/rule-files.mjs', 'index.mjs', 'request-guard.mjs']) {
    const file = join(server, name), text = readFileSync(file), found = { changed: ['host/server/' + name], unread: [] };
    appendFileSync(file, '\n'); assert.deepEqual(await checkRuleFiles(0), found, 'changed: ' + name);
    rmSync(file); assert.deepEqual(await checkRuleFiles(0), found, 'gone: ' + name);
    writeFileSync(file, text);
  }
  appendFileSync(join(server, 'agent/README.md'), '\n');
  assert.deepEqual(await checkRuleFiles(0), clean, 'a text about the rules is no rule');
  // Another program (a virus scanner, a backup) holds a file: it is waited for, and it does not count as changed.
  const file = join(server, 'agent/profile.mjs');
  const { hold, free } = holder(file); hold();
  assert.deepEqual(await checkRuleFiles(0), { changed: [], unread: ['host/server/agent/profile.mjs'] });
  setTimeout(free, 300);
  assert.deepEqual(await checkRuleFiles(20_000), clean, 'free again');
});

test('changed permission files: an idle Bypass chat that could not be set to Plan is not started by the end of a command', { timeout: 60_000 }, async t => {
  const { root, ws, server, harness, load } = finishedVersion(), gateFile = join(server, 'agent/plugins/strata-gate.mjs'), text = readFileSync(gateFile), wakes = [];
  const bridge = (await load('agent/agent-bridge.mjs')).createAgentBridge({ dataDir: join(root, 'data'), localInstances: () => [{ id: 'i', label: 'F', baseUrl: 'http://127.0.0.1:9', modelId: 'm', context: 32768 }], connections: () => [],
    env: { ...process.env, STRATA_HARNESS_DIR: harness }, startTimeoutMs: 20_000, onWake: chatId => wakes.push(chatId) });
  t.after(async () => { await bridge.close(); cleanup(root); });
  // Each chat has a command in the background that ends after eight seconds.
  const program = join(fakeSet(harness, { FAKE_HARNESS_WAKE_MS: '8000' }), 'lib/bin.js');
  writeFileSync(program, readFileSync(program, 'utf8').replace('`Echo: ${text}`)', '`Echo: ${text}`, 60)'));   // word by word: there is time to press Stop
  const start = (chatId, onFrame = () => {}) => bridge.runTurn({ chatId, message: 'SCRIPT:bg', workspacePath: ws, mode: 'bypass', onFrame });
  await start('refused'); await start('settled');
  let stop; await start('stopped', f => { if (f.type === 'delta') stop ??= bridge.stop('stopped'); });
  assert.equal((await stop).stopped, true);
  appendFileSync(gateFile, '\n');
  for (const chatId of ['refused', 'settled', 'stopped']) await assert.rejects(bridge.setMode(chatId, 'plan'), { code: 'mode-unavailable' });
  writeFileSync(gateFile, text);
  // Quick clicks: the page shows the last one, so the chat has to get it.
  assert.deepEqual((await Promise.all(['bypass', 'plan', 'manual', 'plan'].map(mode => bridge.setMode('settled', mode)))).map(r => [r.applied, r.mode]), Array(4).fill([true, 'plan']), 'each answer says what the chat has');
  assert.equal((await bridge.setMode('stopped', 'plan')).applied, true);
  assert.deepEqual(wakes, [], 'no command has ended so far');
  for (let i = 0; i < 200 && !wakes.length; i++) await new Promise(r => setTimeout(r, 100));
  await new Promise(r => setTimeout(r, 1000));
  assert.deepEqual(wakes, ['settled'], 'a change that works gives the chat its own turns back; the refused one stays quiet, and so does the one the person stopped');
});

test('a command that ends while an idle Bypass chat is being set to Plan starts nothing, whether Plan works or is refused', { timeout: 60_000 }, async t => {
  const { root, ws, server, harness, load } = finishedVersion(), gateFile = join(server, 'agent/plugins/strata-gate.mjs'), cancelled = join(root, 'cancelled.txt'), wakes = [];
  fakeSet(harness, { FAKE_HARNESS_WAKE_MS: '2500', FAKE_HARNESS_CANCELLED: cancelled });
  const make = await load('agent/agent-bridge.mjs'), wait = ms => new Promise(r => setTimeout(r, ms));
  const { hold, free } = holder(gateFile), bridges = [];
  t.after(async () => { free(); for (const b of bridges) await b.close(); cleanup(root); });
  for (const plan of ['refused', 'works']) {
    const bridge = make.createAgentBridge({ dataDir: join(root, plan), localInstances: () => [{ id: 'i', label: 'F', baseUrl: 'http://127.0.0.1:9', modelId: 'm', context: 32768 }], connections: () => [],
      env: { ...process.env, STRATA_HARNESS_DIR: harness }, startTimeoutMs: 20_000, onWake: chatId => wakes.push(chatId) }); bridges.push(bridge);
    await bridge.runTurn({ chatId: plan, message: 'SCRIPT:bg2', workspacePath: ws, mode: 'bypass', onFrame: () => {} });
    const session = bridge.sessionOf(plan), quiet = () => existsSync(cancelled) && readFileSync(cancelled, 'utf8').includes(session);
    // The bridge waits for a held file. The command ends in that time.
    await wait(1500); hold();
    const change = bridge.setMode(plan, 'plan').then(r => r.applied, e => e.code);
    for (let i = 0; i < 180 && !quiet(); i++) await wait(10);
    assert.ok(quiet(), plan + ': the reply that began in Bypass is cancelled at once, before the change is over');
    if (plan === 'works') free();
    assert.equal(await change, plan === 'works' ? true : 'mode-unavailable');
    if (plan === 'works') { hold(); assert.equal((await bridge.setMode(plan, 'manual')).applied, true, 'the files are read once for each start of the Harness'); }
    free();
    assert.deepEqual(wakes, []);
  }
  // The end of the second command: the chat whose change worked answers it, the other one stays quiet.
  for (let i = 0; i < 80 && !wakes.length; i++) await wait(100);
  assert.deepEqual(wakes, ['works']);
  assert.equal(bridges[1].turnOf('works')?.mode ?? 'over', 'manual');
});

test('changed permission files: Manual, Plan and Time-skip do not start and say why; Bypass does', { timeout: 60_000 }, async t => {
  const { root, ws, server, harness, load } = finishedVersion(), gateFile = join(server, 'agent/plugins/strata-gate.mjs');
  const bridges = []; t.after(async () => { for (const b of bridges) await b.close(); cleanup(root); });
  const { createAgentBridge: create } = await load('agent/agent-bridge.mjs');
  const say = async mode => {
    const bridge = create({ dataDir: join(root, 'data-' + bridges.length), localInstances: () => [{ id: 'i', label: 'F', baseUrl: 'http://127.0.0.1:9', modelId: 'm', context: 32768 }], connections: () => [], env: { ...process.env, STRATA_HARNESS_DIR: harness }, startTimeoutMs: 20_000 });
    bridges.push(bridge);
    const frames = [];
    try { await bridge.runTurn({ chatId: 'c', message: 'hello', workspacePath: ws, mode, onFrame: f => frames.push(f) }); } catch (e) { assert.ok(ENGLISH.includes(e.message), 'has its translations: ' + e.message); return `${e.message} | ${e.details}`; }
    return frames.find(f => f.type === 'error')?.message ?? frames.at(-1).type;
  };
  assert.equal(await say('manual'), 'done', 'as it was built');
  appendFileSync(gateFile, '\n');
  for (const mode of ['manual', 'plan', 'unattended']) assert.match(await say(mode), /changed after Strata was built, so this mode is not available.*server\/agent\/plugins\/strata-gate\.mjs/s, mode);
  assert.equal(await say('bypass'), 'done');
  rmSync(gateFile); mkdirSync(gateFile);   // there, but no program can read it
  assert.match(await say('manual'), /could not read the files.*Try again in a moment.*strata-gate\.mjs/s);
});
