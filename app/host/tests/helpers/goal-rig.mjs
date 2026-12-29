// Rig for the goal engine: the real host (server/index.mjs) as a process of its own, the real Harness, a model that is a function, and a page that
// makes the same calls as src/lib/store.ts (chat-wake -> /api/chat/attach, cards -> /api/chat/approval, reload -> /api/chat/active).
import { spawn, spawnSync } from 'node:child_process';
import { randomUUID } from 'node:crypto';
import { mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { createServer } from 'node:http';
import { createServer as createSocket } from 'node:net';
import { tmpdir } from 'node:os';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { createAgentBridge } from '../../server/agent/agent-bridge.mjs';
import { createGoalChain } from '../../server/agent/goal-chain.mjs';
import { createGoalRunner } from '../../server/agent/goal-turn.mjs';
import { resolveHarness } from '../../server/agent/harness-runtime.mjs';

// The waits are long because a busy PC gives the tests little time. On a free PC a host is up in 5 seconds and a goal of three steps ends in 2.
export const skip = !process.env.STRATA_HARNESS_DIR || !resolveHarness({ env: process.env }).ok ? 'no Harness' : false;
export const sleep = ms => new Promise(r => setTimeout(r, ms));
export async function until(f, what, ms = 120_000) { for (const end = Date.now() + ms; ; await sleep(25)) { const v = await f(); if (v) return v; if (Date.now() > end) throw new Error('timeout: ' + (typeof what === 'function' ? await what() : what)); } }
export const textOf = m => (typeof m?.content === 'string' ? m.content : Array.isArray(m?.content) ? m.content.map(p => p.text ?? '').join(' ') : '');
const freePort = () => new Promise(r => { const s = createSocket(); s.listen(0, '127.0.0.1', () => { const p = s.address().port; s.close(() => r(p)); }); });

/** A model whose behaviour is a function: handler(api) answers one request. Titles and summaries are answered here. down() = the code with which the server refuses everything; HANG = it answers nothing; EMPTY = it answers without a word. */
export async function startModel(handler, down = () => false) {
  const requests = [];
  const server = createServer(async (req, res) => {
    const json = (code, body) => { res.writeHead(code, { 'content-type': 'application/json' }); res.end(JSON.stringify(body)); };
    if (req.method === 'GET') return json(200, { object: 'list', data: [{ id: 'scripted-model', object: 'model' }] });
    let raw = ''; for await (const c of req) raw += c;
    if (!req.url.endsWith('/chat/completions')) return json(404, { error: 'no route' });
    const body = JSON.parse(raw), messages = body.messages ?? [], rec = { at: Date.now(), raw, body, messages, tools: (body.tools ?? []).map(t => t.function?.name) }; requests.push(rec); rec.n = requests.length; const away = down(); if (away) rec.down = true; if (away && away !== EMPTY) return away !== HANG && json(away, { error: { message: 'busy', type: 'server_error' } });
    let open = false, closed = false; res.on('close', () => { closed = !res.writableEnded; });
    const line = x => { if (!open) { open = true; res.writeHead(200, { 'content-type': 'text/event-stream' }); } if (!closed) res.write(`data: ${JSON.stringify({ id: 'c' + rec.n, object: 'chat.completion.chunk', created: 0, model: body.model, ...x })}\n\n`); };
    const send = (delta, finish_reason = null) => line({ choices: [{ index: 0, delta, finish_reason }] });
    const finish = (reason, n) => { send({}, reason); line({ choices: [], usage: { prompt_tokens: 100 + messages.length, completion_tokens: n, total_tokens: 100 + messages.length + n } }); if (!closed) { res.write('data: [DONE]\n\n'); res.end(); } };
    if (away) { send({ role: 'assistant', content: '' }); return finish('stop', 0); }
    const api = { rec, body, messages, closed: () => closed, goal: rec.tools.includes('finish'),
      say(t, n = 10) { send({ role: 'assistant', content: '' }); send({ content: t }); finish('stop', n); },
      call(name, args = {}, n = 20) { send({ role: 'assistant', content: '' }); send({ tool_calls: [{ index: 0, id: `call_${rec.n}`, type: 'function', function: { name, arguments: JSON.stringify(args) } }] }); finish('tool_calls', n); },
      fail(code, message) { json(code, { error: { message, type: 'server_error' } }); }, cut(t) { send({ role: 'assistant', content: t }); finish('length', 500); }, hang() { send({ role: 'assistant', content: '' }); } };
    if (!rec.tools.length) return api.say('Scripted title');
    if (messages.some(m => /evolving goals/.test(textOf(m)))) { rec.summary = true; return api.say('Summary of the earlier conversation: files were read.'); }
    try { await handler(api); } catch (e) { rec.error = e.message; if (!res.writableEnded) res.destroy(); }
  });
  await new Promise(r => server.listen(0, '127.0.0.1', r));
  return { url: `http://127.0.0.1:${server.address().port}/v1`, requests, hangUp: () => server.closeAllConnections(), close: () => new Promise(r => { server.closeAllConnections(); server.close(r); }) };
}

/** The steps a scripted worker takes, by the text of the goal: a call, words, HANG, or fail(code). */
export const HANG = Symbol('hang'), EMPTY = Symbol('empty'), fail = code => ({ fail: code }), READ = ['read', { file_path: 'a.txt' }], write = (file_path, content) => ['write', { file_path, content: String(content) }], finish = (result = 'done', note = 'It works.') => ['finish', { result, note }];
/** The check of most goals: a.txt holds at least the number. */
export const CHECK = "import { readFileSync } from 'node:fs'; if (Number(readFileSync('a.txt','utf8')) < Number(process.argv[2])) { console.log('Error: expected ' + process.argv[2]); process.exit(1); }";
/** How often the model answered in this session since it was opened or taken up again. */
const stepOf = m => { const from = m.findLastIndex(x => /^This goal was interrupted/.test(textOf(x))); return m.slice(from + 1).filter(x => x.role === 'assistant').length; };

/** Answers one request of a goal by the plays of L, one of a chat by L.talk. */
const worker = (L, plays) => async api => {
  if (!api.goal) return L.talk ? L.talk(api) : api.say('TALK ok');
  const card = api.messages.map(textOf).findLast(t => /(?:^|\n)Goal(?: \(found[^)]*\))?: /.test(t)) ?? '', goal = /(?:^|\n)Goal(?: \(found[^)]*\))?: (.*)/.exec(card)?.[1] ?? '(no card)', k = stepOf(api.messages);
  L.asked.push({ goal, k, last: textOf(api.messages.at(-1)), rec: api.rec });
  const steps = plays.findLast(([on]) => on.test(goal))?.[1]; if (!steps) throw new Error('no play for ' + goal);
  const x = typeof steps === 'function' ? await steps(k, api) : steps[Math.min(k, steps.length - 1)];
  if (x === undefined || api.closed()) return;                         // the play answered by itself
  if (x === HANG) { L.hung++; return api.hang(); }
  return typeof x === 'string' ? api.say(x) : x.fail ? api.fail(x.fail, 'refused by the script') : api.call(...x);
};
/** Bridge, loop and runner in this process, without the host: for what the host does not let through (Manual) or cannot be told (stallMs). */
export async function bench(t, { modes, files = {}, settings, patience, points, ...options } = {}) {
  const root = mkdtempSync(join(tmpdir(), 'bench-')), dir = join(root, 'ws'), plays = [], L = { root, dir, asked: [], hung: 0, wakes: [], logs: [], play: (on, steps) => plays.push([on, steps]) }; mkdirSync(dir);
  for (const [f, x] of Object.entries(files)) writeFileSync(join(dir, f), x); L.file = f => { try { return readFileSync(join(dir, f), 'utf8').trim(); } catch { return null; } };
  const model = L.model = await startModel(worker(L, plays)), log = x => L.logs.push(x);
  L.agent = createAgentBridge({ dataDir: root, localInstances: () => [{ id: 'inst-1', label: 'Scripted', baseUrl: model.url, modelId: 'scripted-model', context: 32768, slots: 2 }], connections: () => [], env: process.env, startTimeoutMs: 90_000,
    goalEngine: true, goalNews: id => L.goals?.news(id) ?? null, goalFiles: (chat, at) => L.goals?.wire(chat, at) ?? null, onWake: (chat, requestId) => L.wakes.push({ chat, requestId }), log, ...options });
  L.goals = createGoalChain({ root: join(root, 'goals'), ...createGoalRunner({ agent: L.agent }), ...(modes && { modes }), ...(settings && { settings }), ...(patience && { patience }), ...(points && { points }), without: new Set(['again']), log });
  L.said = () => L.asked.map(x => `${x.goal.slice(0, 40)} | ${x.k} | ${x.last.replace(/\s+/g, ' ').slice(0, 160)}`);
  L.rests = (chat, ms = 120_000) => until(() => { const g = L.goals.view(chat); return ['done', 'paused'].includes(g?.run.state) && g.run; }, () => 'the run rests: ' + JSON.stringify(L.goals.view(chat)) + L.logs.slice(-8).join('\n'), ms);
  t.after(async () => { L.goals.close(); await L.agent.close().catch(() => {}); await model.close(); rmSync(root, { recursive: true, force: true, maxRetries: 20, retryDelay: 200 }); });
  return L;
}

/**
 * One host with its model. `plays`: [[RegExp on the goal, steps | (k, api) => step]]. A test adds its own with L.play(). `env`: more for the host.
 * L.root is its STRATA_HOME; a second start() works on the same data.
 */
export async function lab({ env: more = {}, host = fileURLToPath(new URL('../../server/index.mjs', import.meta.url)), root = mkdtempSync(join(tmpdir(), 'goal-')) } = {}) {
  const plays = [], L = { root, child: null, base: null, connectionId: null, logs: [], asked: [], hung: 0, pages: [] };
  const model = L.model = await startModel(worker(L, plays), () => L.down);
  mkdirSync(join(root, 'workspace'), { recursive: true });
  const keep = ['PATH', 'PATHEXT', 'SystemRoot', 'WINDIR', 'COMSPEC', 'NUMBER_OF_PROCESSORS', 'PROCESSOR_ARCHITECTURE', 'SystemDrive', 'ProgramFiles', 'ProgramData', 'PSModulePath', 'STRATA_HARNESS_DIR'];
  L.env = { ...Object.fromEntries(keep.filter(k => process.env[k]).map(k => [k, process.env[k]])), TEMP: root, TMP: root, HOME: root, USERPROFILE: root, APPDATA: root, LOCALAPPDATA: root, STRATA_HOME: root, DSH_TELEMETRY_DISABLED: '1',
    STRATA_WORKSPACE: join(root, 'workspace'), STRATA_REAL_ENGINE: '0', STRATA_COMPONENTS_DIR: join(root, 'components'), STRATA_GOAL_ENGINE: '1', STRATA_GOALS_START_MS: '200', STRATA_GOAL_WITHOUT: 'again', ...more };      // no second look: most tests count sessions. goal-again-host.test.mjs has it
  L.play = (on, steps) => plays.push([on, steps]);
  L.start = async () => {
    const port = await freePort(), at = L.logs.push('') - 1;
    const child = L.child = spawn(process.execPath, ['--no-warnings', host], { env: { ...L.env, STRATA_PORT: String(port) }, stdio: ['ignore', 'pipe', 'pipe'], windowsHide: true });
    for (const s of [child.stdout, child.stderr]) s.on('data', d => { L.logs[at] += d; });
    L.base = `http://127.0.0.1:${port}`;
    await until(async () => { if (child.exitCode !== null) throw new Error('host exited: ' + L.logs[at].slice(-1500)); try { return (await fetch(L.base + '/api/agent/status', { signal: AbortSignal.timeout(2000) })).ok; } catch { return false; } }, 'host up', 180_000);
    L.connectionId ??= (await L.post('/api/model-providers', { kind: 'custom', name: 'Scripted', baseUrl: model.url, protocol: 'openai-chat', apiKey: 'sk-test-0123456789', models: [{ id: 'scripted-model', name: 'Scripted', contextMax: 32768 }] })).body.connections[0].id;
    return L;
  };
  L.post = async (path, body) => { const r = await fetch(L.base + path, { method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify(body) }); return { status: r.status, body: await r.json().catch(() => null) }; };
  L.get = async path => (await fetch(L.base + path)).json();
  /** One goal text in a chat and folder of its own, from start to rest. A goal text begins with the id of its case. */
  L.run = async (id, text, steps, files = {}, ms = 180_000) => {
    const P = await L.open(id, { files: { 'a.txt': '0', 't.mjs': CHECK, ...files } }), from = L.asked.length; L.play(new RegExp('^' + id + ':'), steps);
    const answer = await P.send('/goal ' + text), run = await L.rests(id, ms);
    return { L, P, answer, run, row: run.rows[0], asked: L.asked.slice(from) };
  };
  L.goal = async chat => (await L.get('/api/goal?chatId=' + chat)).goal;
  /** The run rests: done, or paused with its reason. */
  L.rests = (chat, ms = 120_000) => until(async () => { const g = await L.goal(chat); return ['done', 'paused'].includes(g?.run?.state) && g.run; }, async () => `the run rests: ${JSON.stringify(await L.goal(chat))}\n${L.said().join('\n')}\n${L.logs.at(-1).slice(-1500)}`, ms);
  L.said = () => L.asked.map(x => `${x.goal.slice(0, 40)} | ${x.k} | ${x.last.replace(/\s+/g, ' ').slice(0, 160)}`);
  const gone = c => c.exitCode !== null || c.signalCode !== null;
  /** The host dies like in a crash: only its process, nothing is closed in order. */
  L.killHost = async () => { const c = L.child; if (gone(c)) return; const end = new Promise(r => c.once('exit', r)); process.kill(c.pid, 'SIGKILL'); await end; };
  L.killHarness = async () => { process.kill((await L.get('/api/agent/status')).runtime.pid, 'SIGKILL'); };
  L.stop = async () => { for (const p of L.pages.splice(0)) p.close(); const c = L.child; if (c && !gone(c)) { const end = new Promise(r => c.once('exit', r)); spawnSync('taskkill', ['/PID', String(c.pid), '/T', '/F'], { windowsHide: true }); if (process.platform !== 'win32') c.kill('SIGKILL'); await end; } };
  L.close = async () => { await L.stop(); await model.close(); for (let i = 0; ; i++) try { rmSync(root, { recursive: true, force: true }); break; } catch { if (i > 20) break; await sleep(200); } };
  /** A chat in a folder of its own, with a page. `files` stand in the folder at the start. `again`: a page of a chat that the host knows already. */
  L.open = async (chat, { files = {}, folder = join(root, 'ws-' + chat), attach = true, approve = 'approve', again = false } = {}) => {
    mkdirSync(folder, { recursive: true });
    const P = { chat, folder, messages: [], live: null, wakes: [], goals: [], queues: [], answers: [] }, aborts = new Set();
    P.put = (f, t) => { mkdirSync(dirname(join(folder, f)), { recursive: true }); writeFileSync(join(folder, f), String(t)); };
    P.file = f => { try { return readFileSync(join(folder, f), 'utf8').trim(); } catch { return null; } };
    for (const [f, t] of Object.entries(files)) P.put(f, t);
    const set = again ? { status: 200 } : await L.post('/api/chat/folder', { sessionId: chat, path: folder }); if (set.status !== 200) throw new Error(JSON.stringify(set));
    const take = (f, msg) => {
      if (f.type === 'beat') return; msg.frames.push(f);
      if (f.type === 'start' && f.requestId) msg.requestId = f.requestId;
      if (f.type === 'delta') msg.text += f.text; else if (f.type === 'resync') msg.text = f.content;
      else if (f.type === 'done' || f.type === 'error') msg.end = f;
      else if (f.type === 'agent-tool' && f.tool.state === 'proposed' && approve) void L.post('/api/chat/approval', { sessionId: chat, requestId: msg.requestId, toolId: f.tool.id, approvalKey: f.tool.approvalKey, decision: approve }).then(r => P.answers.push(`${f.tool.name} ${r.status}`));
    };
    const read = async (path, body, msg) => {
      const c = new AbortController(); aborts.add(c); P.live = msg; Object.assign(msg, { frames: [], text: '' }); P.messages.push(msg);
      try {
        const r = await fetch(L.base + path, { method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify(body), signal: c.signal });
        if (r.status !== 200) { msg.gone = await r.text(); P.messages.splice(P.messages.indexOf(msg), 1); return msg; }
        let buf = ''; const dec = new TextDecoder();
        for await (const chunk of r.body) { buf += dec.decode(chunk, { stream: true }); for (let i; (i = buf.indexOf('\n')) >= 0;) { const l = buf.slice(0, i).trim(); buf = buf.slice(i + 1); if (l) take(JSON.parse(l), msg); } }
      } catch (e) { msg.lost = e.message; } finally { aborts.delete(c); if (P.live === msg) P.live = null; }
      return msg;
    };
    P.send = (message, extra = {}) => read('/api/chat/stream', { sessionId: chat, requestId: 'req-' + randomUUID(), message, mode: 'bypass', remoteModel: { connectionId: L.connectionId, modelId: 'scripted-model' }, workspaceId: null, history: [], ...extra }, { you: message });
    P.attach = requestId => read('/api/chat/attach', { sessionId: chat, requestId }, { requestId, wake: true });
    /** What a page does after it loaded (takeOverTurns). */
    P.reload = async () => { const a = await L.get('/api/chat/active'); for (const t of a.turns) if (t.chatId === chat && t.requestId && !P.live) void P.attach(t.requestId); for (const w of a.woken) if (w.chatId === chat) await P.attach(w.requestId); return a; };
    const events = new AbortController(); aborts.add(events); const res = await fetch(L.base + '/api/events', { signal: events.signal });
    void (async () => { let buf = '', ev = ''; const dec = new TextDecoder(); try { for await (const c of res.body) { buf += dec.decode(c, { stream: true }); for (let i; (i = buf.indexOf('\n')) >= 0;) { const l = buf.slice(0, i); buf = buf.slice(i + 1); if (l.startsWith('event:')) ev = l.slice(6).trim(); else if (l.startsWith('data:')) { let d; try { d = JSON.parse(l.slice(5)); } catch { continue; }
      if (d?.chatId !== chat) continue; if (ev === 'goal') P.goals.push(d.goal); if (ev === 'queue') P.queues.push(d.queue); if (ev === 'chat-wake') { P.wakes.push(d.requestId); if (attach && !P.live) void P.attach(d.requestId); } } } } } catch { /* closed */ } })();
    P.close = () => { for (const c of aborts) c.abort(); };
    L.pages.push(P); return P;
  };
  return L;
}
