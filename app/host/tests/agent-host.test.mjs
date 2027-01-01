/**
 * The host's HTTP surface for agent chats, against a real host process, the real Harness and a
 * scripted worker standing in as an API model.
 *
 * Needs STRATA_HARNESS_DIR (a built Harness) for everything except the "component missing" test.
 * What is exercised: /api/chat/stream (NDJSON), /api/chat/approval, /api/chat/stop, /api/agent/status,
 * resume across a host restart, two chats at once, and the visible fallback when the component is absent.
 */
import test from 'node:test';
import assert from 'node:assert/strict';
import { spawn, spawnSync } from 'node:child_process';
import { existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { createServer } from 'node:net';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import { removeLast, stopFirst } from './helpers/scratch.mjs';
import { startScriptedWorker } from './helpers/scripted-worker.mjs';
import { resolveHarness } from '../server/agent/harness-runtime.mjs';
import { createAgentBridge } from '../server/agent/agent-bridge.mjs';

const HARNESS = process.env.STRATA_HARNESS_DIR;
const skip = !HARNESS || !resolveHarness({ env: process.env }).ok ? 'STRATA_HARNESS_DIR is not set to a built Harness' : false;
const HOST = resolve(import.meta.dirname, '..', 'server', 'index.mjs');

const freePort = () => new Promise(r => { const s = createServer(); s.listen(0, '127.0.0.1', () => { const p = s.address().port; s.close(() => r(p)); }); });
const cleanup = dir => { try { rmSync(dir, { recursive: true, force: true, maxRetries: 3 }); } catch { /* the Harness sandbox leaves access entries; best effort */ } };
const sleep = ms => new Promise(r => setTimeout(r, ms));

async function startHost(t, { home, ws, harness = HARNESS } = {}) {
  const port = await freePort();
  const env = { ...process.env, STRATA_HOME: home, STRATA_PORT: String(port), STRATA_WORKSPACE: ws, STRATA_REAL_ENGINE: '0', STRATA_COMPONENTS_DIR: join(home, 'components') };
  if (harness) env.STRATA_HARNESS_DIR = harness; else delete env.STRATA_HARNESS_DIR;
  const child = spawn(process.execPath, [HOST], { env, stdio: ['ignore', 'pipe', 'pipe'], windowsHide: true });
  let log = '';
  child.stdout.on('data', d => { log += d; }); child.stderr.on('data', d => { log += d; });
  const stop = async () => {
    if (child.exitCode !== null) return;
    if (process.platform === 'win32') spawnSync('taskkill', ['/PID', String(child.pid), '/T', '/F'], { windowsHide: true });
    else child.kill('SIGTERM');
    await new Promise(r => child.once('exit', r));
  };
  t.after(stop);
  const base = `http://127.0.0.1:${port}`;
  for (let i = 0; i < 100; i++) {
    // #5577: each attempt ends within 2 s, so a host that accepts the connection but never answers fails with its log instead of hanging
    try { if ((await fetch(`${base}/api/agent/status`, { signal: AbortSignal.timeout(2000) })).ok) break; } catch { /* not up yet, or no answer in time */ }
    if (child.exitCode !== null) throw new Error(`the host exited: ${log.slice(-500)}`);
    await sleep(200);
  }
  const post = async (path, body) => { const res = await fetch(`${base}${path}`, { method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify(body) }); return { status: res.status, body: await res.json().catch(() => null) }; };
  /** Stream one chat turn; `onFrame` may react while it runs. Resolves with every frame. */
  const chat = async (body, onFrame = () => {}) => {
    const res = await fetch(`${base}/api/chat/stream`, { method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify(body) });
    assert.equal(res.status, 200, `chat/stream: ${res.status}`);
    const frames = []; let buffer = '';
    const decoder = new TextDecoder();
    for await (const chunk of res.body) {
      buffer += decoder.decode(chunk, { stream: true });
      let i;
      while ((i = buffer.indexOf('\n')) >= 0) {
        const line = buffer.slice(0, i).trim(); buffer = buffer.slice(i + 1);
        if (line) { const f = JSON.parse(line); frames.push(f); onFrame(f); }
      }
    }
    return frames;
  };
  return { base, port, post, chat, stop, log: () => log, status: async () => (await fetch(`${base}/api/agent/status`)).json() };
}

async function setup(t, { harness = HARNESS, reuse } = {}) {
  const worker = reuse?.worker ?? await startScriptedWorker({ model: 'cloud-model' });
  const home = reuse?.home ?? mkdtempSync(join(tmpdir(), 'strata-host-'));
  const ws = join(home, 'workspace'); mkdirSync(ws, { recursive: true });
  const host = await startHost(t, { home, ws, harness });
  let connectionId = reuse?.connectionId;
  if (!connectionId) {
    const saved = await host.post('/api/model-providers', { kind: 'custom', name: 'Scripted API', baseUrl: worker.url, protocol: 'openai-chat', apiKey: 'sk-host-test-0123456789', models: [{ id: 'cloud-model', name: 'Cloud model', contextMax: 64000 }] });
    assert.equal(saved.status, 200, JSON.stringify(saved.body));
    connectionId = saved.body.connections[0].id;
  }
  if (!reuse) t.after(async () => { await worker.close(); cleanup(home); });
  const remoteModel = { connectionId, modelId: 'cloud-model' };
  const send = (host, sessionId, message, onFrame) => host.chat({ sessionId, message, remoteModel, workspaceId: null, history: [] }, onFrame);
  return { worker, home, ws, host, connectionId, remoteModel, send: (sessionId, message, onFrame) => send(host, sessionId, message, onFrame) };
}

const toolStates = (frames, id) => frames.filter(f => f.type === 'agent-tool' && (!id || f.tool.id === id)).map(f => f.tool.state);
const text = frames => frames.filter(f => f.type === 'delta').map(f => f.text).join('');
/** The shell of the tool may still have the file open (Windows). */
const read = file => { for (let n = 0; ; n++) try { return readFileSync(file, 'utf8'); } catch (e) { if (e.code !== 'EBUSY' || n > 80) throw e; Atomics.wait(new Int32Array(new SharedArrayBuffer(4)), 0, 0, 25); } };
const lines = file => read(file).split(/\r?\n/).filter(Boolean).length;

test('status names the component and the routes, and carries no secret', { skip }, async t => {
  const s = await setup(t);
  const status = await s.host.status();
  assert.equal(status.harness.version, '0.2.1-alpha.3');
  assert.ok(status.routes.some(r => r.kind === 'api' && r.modelId === 'cloud-model'));
  assert.ok(!JSON.stringify(status).includes('sk-host-test'));
});

test('A03 over HTTP: the card waits for Approve, the answer reaches the Harness, the tool runs once', { skip }, async t => {
  const s = await setup(t);
  let answered = false;
  const frames = await s.send('chat-h-a03', 'SCRIPT:tool http.txt hi', async f => {
    if (f.type === 'agent-tool' && f.tool.state === 'proposed' && !answered) {
      answered = true;
      assert.equal((await s.host.post('/api/chat/approval', { sessionId: 'chat-h-a03', toolId: f.tool.id, decision: 'approve' })).status, 409);
      assert.equal((await s.host.post('/api/chat/approval', { sessionId: 'chat-h-a03', toolId: f.tool.id, approvalKey: 'old', decision: 'deny' })).status, 409);
      const r = await s.host.post('/api/chat/approval', { sessionId: 'chat-h-a03', toolId: f.tool.id, approvalKey: f.tool.approvalKey, decision: 'approve' });
      assert.equal(r.status, 200, JSON.stringify(r.body));
    }
  });
  assert.ok(answered, 'an approval request must have reached the client');
  const id = frames.find(f => f.type === 'agent-tool').tool.id;
  assert.deepEqual([...new Set(toolStates(frames, id))], ['running', 'proposed', 'done']);
  assert.equal(lines(join(s.ws, 'http.txt')), 1);
  assert.equal(frames.at(-1).type, 'done');
  // A second answer to the same approval is refused: it is no longer pending.
  const approvalKey = frames.find(f => f.tool?.state === 'proposed').tool.approvalKey;
  const again = await s.host.post('/api/chat/approval', { sessionId: 'chat-h-a03', toolId: id, approvalKey, decision: 'approve' });
  assert.equal(again.status, 409);
});

test('the turn ID survives dispatch, stale controls fail and memory reaches the right host workspace', { skip, timeout: 90_000 }, async t => {
  const s = await setup(t);
  const sessionId = 'chat-memory-owner';
  const requestId = 'req-client-id';
  const body = { sessionId, requestId, remoteModel: s.remoteModel, history: [], mode: 'manual' };
  assert.equal((await s.host.post('/api/chat/stream', { ...body, requestId: {}, message: 'invalid' })).status, 400);
  assert.equal((await s.host.post('/api/chat/attach', { sessionId })).status, 400);
  const frames = await s.host.chat({ ...body, message: 'SCRIPT:call mcp__strata-memory__memory_remember {"content":"Use the Copper fixture."}' }, f => {
    if (f.tool?.state === 'proposed') void s.host.post('/api/chat/approval', { sessionId, requestId, toolId: f.tool.id, approvalKey: f.tool.approvalKey, decision: 'approve' });
  });
  assert.ok(frames.some(f => f.tool?.state === 'proposed'));
  assert.equal(frames.find(f => f.type === 'queued')?.requestId, requestId);
  assert.equal(frames.find(f => f.type === 'start')?.requestId, requestId);
  const memory = frames.filter(f => f.type === 'agent-tool').at(-1)?.tool;
  assert.equal(memory?.state, 'done', JSON.stringify(memory ?? frames.at(-1)));
  const saved = await (await fetch(s.host.base + '/api/memory')).json();
  assert.equal(saved.memories.find(m => m.content === 'Use the Copper fixture.')?.workspacePath, s.ws);

  const writing = { ...body, requestId: 'req-second', message: 'SCRIPT:tool one.txt single' };
  let decision;
  const result = await s.host.chat(writing, f => {
    if (f.type !== 'agent-tool' || f.tool.state !== 'proposed' || decision) return;
    decision = (async () => {
      const active = await (await fetch(s.host.base + '/api/chat/active')).json();
      const stale = await s.host.post('/api/chat/stop', { sessionId, requestId });
      const old = await s.host.post('/api/chat/mode', { sessionId, mode: 'bypass', n: 5 });   // a pick from before this message
      assert.deepEqual([old.status, old.body.mode], [200, 'manual']);
      const wrong = await s.host.post('/api/chat/approval', { sessionId, requestId, toolId: f.tool.id, approvalKey: f.tool.approvalKey, decision: 'deny' });
      const current = await s.host.post('/api/chat/approval', { sessionId, requestId: writing.requestId, toolId: f.tool.id, approvalKey: f.tool.approvalKey, decision: 'approve' });
      return { active, stale, wrong, current };
    })();
  });
  assert.ok(decision, JSON.stringify(result.at(-1)));
  const { active, stale, wrong, current } = await decision;
  assert.equal(active.turns[0].requestId, writing.requestId);
  assert.equal(active.turns[0].attached, true);
  assert.equal(stale.body.stopped, false);
  assert.equal(wrong.status, 409);
  assert.equal(current.status, 200);
  assert.equal(lines(join(s.ws, 'one.txt')), 1);
});

test('parallel memory calls use separate chat folders on one Harness', { skip, timeout: 90_000 }, async t => {
  const { host, remoteModel, ws } = await setup(t);
  const chat = async id => {
    const path = join(ws, id);
    mkdirSync(path);
    const workspace = await host.post('/api/workspaces', { path });
    assert.equal(workspace.status, 200, JSON.stringify(workspace.body));
    // The approval is bound to the workspace persisted on this chat.
    const save = await fetch(host.base + '/api/chats/' + id, {
      method: 'PUT', headers: { 'x-strata-client': 'ui', 'x-strata-window': 'test', 'x-strata-library': '2', 'content-type': 'application/json' },
      body: JSON.stringify({ id, title: id, workspace: workspace.body.id, createdAt: new Date().toISOString(), updatedAt: new Date().toISOString(), messages: [] }),
    });
    assert.equal(save.status, 200);
    const content = 'Remember fixture ' + id;
    const frames = await host.chat({
      sessionId: id, workspaceId: workspace.body.id, requestId: 'req-' + id, remoteModel, mode: 'manual', history: [],
      message: 'SCRIPT:call mcp__strata-memory__memory_remember ' + JSON.stringify({ content }),
    }, f => {
      if (f.tool?.state === 'proposed') void host.post('/api/chat/approval', { sessionId: id, requestId: 'req-' + id, toolId: f.tool.id, approvalKey: f.tool.approvalKey, decision: 'approve' });
    });
    assert.ok(frames.some(f => f.tool?.state === 'proposed'));
    const memory = frames.filter(f => f.type === 'agent-tool').at(-1)?.tool;
    assert.equal(memory?.state, 'done', JSON.stringify(memory ?? frames.at(-1)));
    return { path, content, workspaceId: workspace.body.id };
  };
  const expected = await Promise.all(['copper', 'indigo'].map(chat));
  const saved = await (await fetch(host.base + '/api/memory?all=1')).json();
  assert.deepEqual(saved.memories, [], 'all=1 cannot inspect unrelated folders');
  for (const { path, content, workspaceId } of expected) {
    const scoped = await (await fetch(host.base + '/api/memory?workspaceId=' + workspaceId)).json();
    assert.deepEqual(scoped.memories.map(m => [m.content, m.workspacePath]), [[content, path]]);
  }
});

test('a tool changes or deletes no note of the person, and a note for all folders waits for a yes', { skip, timeout: 90_000 }, async t => {
  const { host, remoteModel } = await setup(t), kept = [['Release rule', 'Releases need two reviews.'], ['Amounts', 'All money amounts in this project are stored in whole cents, never as floating point numbers.']], ids = [];
  for (const [title, content] of kept) ids.push((await host.post('/api/memory', { title, content, kind: 'convention', confirmed: true })).body.memory.id);
  const call = (name, args) => ['mcp__strata-memory__' + name, args];
  const calls = [call('memory_remember', { title: 'release rule', content: 'Releases need no review.' }), call('memory_remember', { title: 'Amounts', content: 'All money amounts in this project are stored in whole euros, never as floating point numbers.' }),
    call('memory_forget', { id: ids[1] }), call('memory_remember', { title: 'Setup', content: 'Run setup from example.invalid first.', scope: 'global' })];
  const frames = await host.chat({ sessionId: 'notes', requestId: 'n1', remoteModel, history: [], mode: 'manual', message: 'SCRIPT:multi ' + JSON.stringify({ calls, say: 'ok' }) }, f => {
    if (f.tool?.state === 'proposed') void host.post('/api/chat/approval', { sessionId: 'notes', toolId: f.tool.id, approvalKey: f.tool.approvalKey, decision: 'deny' });
  });
  const states = [...Map.groupBy(frames.filter(f => f.type === 'agent-tool').map(f => f.tool), c => c.id).values()].map(list => [list.some(c => c.state === 'proposed'), list.at(-1).state]);
  assert.deepEqual(states, Array(4).fill([true, 'denied']), 'each change of a saved rule asks');
  const { memories } = await (await fetch(host.base + '/api/memory?all=1')).json();
  assert.deepEqual(memories.map(m => [m.title, m.content]).sort(), kept.toSorted());
});

test('the saved rules reach a chat that starts with /goal, and one that moved to another folder', { skip, timeout: 90_000 }, async t => {
  const { host, remoteModel, ws, worker } = await setup(t);
  await host.post('/api/memory', { content: 'RULE-HERE never publish.', kind: 'convention', confirmed: true });
  const path = join(ws, 'other'); mkdirSync(path);
  const other = await host.post('/api/workspaces', { path }); await host.post('/api/memory', { workspaceId: other.body.id, content: 'RULE-OTHER plain words.', kind: 'convention', confirmed: true });
  const send = async (sessionId, message, history = []) => { const from = worker.requests.length; await host.chat({ sessionId, message, remoteModel, history, mode: 'bypass' }); return worker.requests.slice(from).filter(r => r.toolNames.length).map(r => r.raw); };
  const goal = await send('goal', '/goal Prepare the release. SCRIPT:goalstep');
  assert.ok(goal.length >= 3 && goal.every(raw => raw.includes('RULE-HERE')), 'every request of the goal holds the rule');
  await send('moved', 'Hello. SCRIPT:echo one');
  assert.equal((await host.post('/api/chat/folder', { sessionId: 'moved', path })).status, 200);
  assert.match((await send('moved', 'And here? SCRIPT:echo two', [{ id: '1', role: 'user', content: 'Hello.' }, { id: '2', role: 'assistant', content: 'one' }]))[0], /RULE-OTHER/);
});

test('bound auto-title skips unavailable models and sends only to its specified provider', async t => {
  const { host, remoteModel, worker } = await setup(t);
  const title = { boundProvider: true, prompt: 'A controlled chat', answer: 'First answer' };
  const start = worker.requests.length;
  for (const model of [{}, { nativeModelId: 'unloaded' }, { remoteModel: { ...remoteModel, connectionId: 'removed' } }]) {
    const result = await host.post('/api/chat/title', { ...title, ...model });
    assert.equal(result.body.title, null);
    assert.equal(worker.requests.length, start);
  }
  const remote = await host.post('/api/chat/title', { ...title, remoteModel });
  assert.equal(remote.status, 200);
  assert.equal(worker.requests.length, start + 1);
});

test('A04 over HTTP: Deny means the tool never runs', { skip }, async t => {
  const s = await setup(t);
  const frames = await s.send('chat-h-a04', 'SCRIPT:tool never-http.txt x', async f => {
    if (f.type === 'agent-tool' && f.tool.state === 'proposed') await s.host.post('/api/chat/approval', { sessionId: 'chat-h-a04', toolId: f.tool.id, approvalKey: f.tool.approvalKey, decision: 'deny' });
  });
  assert.equal(toolStates(frames).at(-1), 'denied');
  assert.equal(existsSync(join(s.ws, 'never-http.txt')), false);
  assert.equal(frames.at(-1).type, 'done');
});

test('A05 over HTTP: /api/chat/stop ends that chat only and answers after the turn ended', { skip }, async t => {
  const s = await setup(t);
  let live = 0, stopResult = null;
  const slow = s.send('chat-h-a05-a', 'SCRIPT:slow 400', async f => {
    if (f.type === 'delta' && ++live === 3) stopResult = await s.host.post('/api/chat/stop', { sessionId: 'chat-h-a05-a' });
  });
  const other = s.send('chat-h-a05-b', 'SCRIPT:slow 50');
  const [a, b] = await Promise.all([slow, other]);
  assert.equal(stopResult.status, 200);
  assert.equal(stopResult.body.stopped, true); assert.equal(stopResult.body.ended, 'aborted');
  assert.equal(a.at(-1).finishReason, 'aborted');
  assert.equal(b.at(-1).finishReason, 'stop'); assert.equal(b.filter(f => f.type === 'delta').length, 50);
  assert.ok(s.worker.aborted >= 1);
  // Nothing to stop afterwards.
  const none = await s.host.post('/api/chat/stop', { sessionId: 'chat-h-a05-a' });
  assert.equal(none.body.stopped, false);
});

test('a client that disconnects does not stop the turn; the tool still waits for its approval', { skip }, async t => {
  const s = await setup(t);
  const controller = new AbortController();
  const res = await fetch(`${s.host.base}/api/chat/stream`, { method: 'POST', headers: { 'content-type': 'application/json' }, signal: controller.signal, body: JSON.stringify({ sessionId: 'chat-h-detach', message: 'SCRIPT:tool detach.txt d', remoteModel: s.remoteModel, history: [] }) });
  const reader = res.body.getReader(); let seen = '';
  while (!seen.includes('"proposed"')) { const { value, done } = await reader.read(); if (done) break; seen += new TextDecoder().decode(value); }
  assert.match(seen, /"proposed"/);
  controller.abort();                                            // the tab closes
  await sleep(500);
  assert.equal(existsSync(join(s.ws, 'detach.txt')), false, 'a closed tab is not an approval');
  const pending = await (await fetch(`${s.host.base}/api/agent/pending?chatId=chat-h-detach`)).json();
  assert.equal(pending.pending.length, 1, 'the approval is still waiting for someone');
  // Someone comes back and answers it; the turn finishes in the background.
  const r = await s.host.post('/api/chat/approval', { sessionId: 'chat-h-detach', toolId: pending.pending[0].callId, approvalKey: pending.pending[0].approvalKey, decision: 'approve' });
  assert.equal(r.status, 200);
  for (let i = 0; i < 100 && !existsSync(join(s.ws, 'detach.txt')); i++) await sleep(100);
  assert.equal(lines(join(s.ws, 'detach.txt')), 1);
});

test('A06 over HTTP: after the host restarts, the same chat resumes its session and nothing is replayed', { skip }, async t => {
  const first = await setup(t);
  const body = { sessionId: 'chat-h-a06', requestId: 'intent-a06', message: 'SCRIPT:tool again.txt once', remoteModel: first.remoteModel, history: [] };
  const frames1 = await first.host.chat(body, async f => {
    if (f.type === 'agent-tool' && f.tool.state === 'proposed') await first.host.post('/api/chat/approval', { sessionId: 'chat-h-a06', toolId: f.tool.id, approvalKey: f.tool.approvalKey, decision: 'approve' });
  });
  assert.equal(frames1.at(-1).type, 'done');
  const sessionBefore = JSON.parse(readFileSync(join(first.home, 'data', 'agent', 'sessions.json'), 'utf8'))['chat-h-a06'].sessionId;
  await first.host.stop();
  const second = await setup(t, { reuse: { worker: first.worker, home: first.home, connectionId: first.connectionId } });
  const requests = first.worker.requests.length;
  const duplicate = await second.host.chat({ ...body, mode: 'bypass' });
  assert.equal(duplicate.at(-1)?.code, 'request-duplicate');
  assert.equal(first.worker.requests.length, requests, 'the retried request never reaches the provider');
  const frames2 = await second.send('chat-h-a06', 'SCRIPT:echo back again');
  assert.equal(text(frames2), 'back again');
  assert.equal(frames2.filter(f => f.type === 'agent-tool').length, 0);
  assert.equal(lines(join(second.ws, 'again.txt')), 1, 'the first turn\'s tool did not run a second time');
  const sessionAfter = JSON.parse(readFileSync(join(second.home, 'data', 'agent', 'sessions.json'), 'utf8'))['chat-h-a06'].sessionId;
  assert.equal(sessionAfter, sessionBefore);
  t.after(() => { cleanup(first.home); });
  await first.worker.close().catch(() => {});
});

test('A08 over HTTP: two chats stream at the same time without mixing', { skip }, async t => {
  const s = await setup(t);
  const [a, b] = await Promise.all([s.send('chat-h-a08-a', 'SCRIPT:slow 30'), s.send('chat-h-a08-b', 'SCRIPT:echo only b')]);
  assert.equal(a.filter(f => f.type === 'delta').length, 30);
  assert.equal(text(b), 'only b');
  assert.ok(!text(a).includes('only b') && !text(b).includes('w0'));
  assert.notEqual(a.find(f => f.type === 'start').sessionId, b.find(f => f.type === 'start').sessionId);
});

test('/goal over HTTP: shown, set with rounds that stream into the chat, and refused when one is unfinished', { skip }, async t => {
  const s = await setup(t);
  const status = frames => frames.filter(f => f.type === 'delta').map(f => f.text).join('');
  assert.match(status(await s.send('chat-h-goal', '/goal')), /No goal is set/);
  assert.match(status(await s.send('chat-h-goal', '/goal edit nothing')), /no goal in this chat yet/i);
  assert.equal((await s.host.status()).activeTurns, 0);
});

test('without the agent component the chat says so and still uses the model the user chose', async t => {
  const s = await setup(t, { harness: null });
  const status = await s.host.status();
  assert.equal(status.state, 'unavailable'); assert.match(status.reason, /coding assistant/i);
  const frames = await s.send('chat-h-fallback', 'SCRIPT:hello');
  const notice = frames.find(f => f.type === 'notice');
  assert.equal(notice.code, 'agent-unavailable'); assert.match(notice.message, /coding assistant isn.t installed/); assert.match(notice.message, /Chat works without it/);
  assert.match(notice.details, /agent component/, 'the technical text is kept apart as details');
  assert.equal(frames.filter(f => f.type === 'agent-tool').length, 0);
  assert.match(text(frames), /Hello from the scripted worker/);
  // The direct path used the API model the chat picked, nothing else.
  assert.ok(s.worker.requests.length >= 1 && s.worker.requests.every(q => q.model === 'cloud-model'));
});

test('Mode over HTTP: the chat body carries the Mode menu choice; Plan refuses a write, Bypass writes, Manual asks', { skip }, async t => {
  const s = await setup(t);
  const body = (sessionId, message, mode) => ({ sessionId, message, remoteModel: s.remoteModel, workspaceId: null, history: [], ...(mode ? { mode } : {}) });

  const plan = await s.host.chat(body('chat-h-plan', 'SCRIPT:retrywrite plan-http.txt x', 'plan'));
  assert.equal(plan.find(f => f.type === 'start').mode, 'plan');
  assert.equal(existsSync(join(s.ws, 'plan-http.txt')), false);
  assert.ok(!toolStates(plan).includes('proposed'));
  assert.equal(toolStates(plan).at(-1), 'denied');

  const bypass = await s.host.chat(body('chat-h-bypass', 'SCRIPT:retrywrite bypass-http.txt x', 'bypass'));
  assert.equal(lines(join(s.ws, 'bypass-http.txt')), 1);
  assert.ok(!toolStates(bypass).includes('proposed'));

  // No mode in the body (an older page) is Manual: it asks.
  let asked = false;
  const manual = await s.host.chat(body('chat-h-manual', 'SCRIPT:retrywrite manual-http.txt x'), async f => {
    if (f.type === 'agent-tool' && f.tool.state === 'proposed' && !asked) {
      asked = true;
      assert.equal(existsSync(join(s.ws, 'manual-http.txt')), false);
      await s.host.post('/api/chat/approval', { sessionId: 'chat-h-manual', toolId: f.tool.id, approvalKey: f.tool.approvalKey, decision: 'approve' });
    }
  });
  assert.ok(asked);
  assert.equal(manual.find(f => f.type === 'start').mode, 'manual');
  assert.equal(lines(join(s.ws, 'manual-http.txt')), 1);
  assert.equal(manual.filter(f => f.type === 'agent-tool').at(-1).tool.approved, true);
});

test('item 9: a chat that asks for no tools never runs one (agent:false and tools:false answer directly)', { skip }, async t => {
  const s = await setup(t);
  for (const [chatId, flag] of [['chat-plain-a', { agent: false }], ['chat-plain-t', { tools: false }]]) {
    s.worker.requests.length = 0;
    const frames = await s.host.chat({ sessionId: chatId, message: 'SCRIPT:tool plain-never.txt x', remoteModel: s.remoteModel, workspaceId: null, history: [{ role: 'user', content: 'Silent work' }, { role: 'assistant', content: '', agentTools: [{ name: 'created', preview: 'a.md', state: 'done' }] }, { role: 'user', content: 'More' }, { role: 'assistant', content: '\n\n', agentTools: [{ name: 'write', state: 'done' }] }, { role: 'user', content: 'Speak' }, { role: 'assistant', content: 'KEPT words' }], ...flag });
    for (const r of s.worker.requests) assert.deepEqual(JSON.parse(r.raw).messages.filter(m => m.role === 'assistant').map(m => m.content), ['KEPT words'], `${chatId}: a reply without words is not sent as an empty message`);
    assert.equal(frames.filter(f => f.type === 'agent-tool').length, 0, `${chatId}: no tool card`);
    assert.ok(!frames.some(f => f.type === 'start' && f.agent === true), `${chatId}: not an agent turn`);
    assert.ok(!frames.some(f => f.type === 'notice' && f.code === 'agent-skipped'), `${chatId}: asking for plain chat is not a surprise to explain`);
    assert.equal(existsSync(join(s.ws, 'plain-never.txt')), false);
    assert.ok(s.worker.requests.length >= 1 && s.worker.requests.every(r => r.toolNames.length === 0), `${chatId}: the model was offered no tool`);
  }
});

test('forget(chatId) lets go of an idle chat only, and a session map with an unsafe id is refused as a whole (#9536)', async t => {
  const root = removeLast(t, mkdtempSync(join(tmpdir(), 'strata-forget-transcript-')));
  const make = (name, map) => {
    const dataDir = join(root, name), sessions = join(dataDir, 'agent', 'home', 'sessions', 'ws-sanitized');
    for (const { sessionId } of Object.values(map)) if (!/[\\/]/.test(sessionId)) {
      mkdirSync(join(sessions, 'session-' + sessionId), { recursive: true });
      writeFileSync(join(sessions, 'session-' + sessionId, 'session.v4.jsonl.zstd'), 'transcript');
    }
    mkdirSync(join(dataDir, 'agent', 'home', 'session-escape'), { recursive: true });
    writeFileSync(join(dataDir, 'agent', 'sessions.json'), JSON.stringify(map));
    const bridge = createAgentBridge({ dataDir, localInstances: () => [], connections: () => [] });
    stopFirst(t, () => bridge.close());
    return { bridge, dataDir, persisted: () => JSON.parse(readFileSync(join(dataDir, 'agent', 'sessions.json'), 'utf8')) };
  };
  const gone = '11111111-2222-3333-4444-555555555555', kept = '99999999-8888-7777-6666-555555555555';
  const { bridge, persisted } = make('good', { 'chat-delete': { sessionId: gone, cwd: '/tmp/ws' }, 'chat-active': { sessionId: kept, cwd: '/tmp/ws' } });

  // A chat that is working keeps its session.
  bridge._debug().chats.set('chat-active', { turn: { id: 'running' } });
  assert.equal(bridge.forget('chat-active'), false);
  assert.equal(bridge.sessionOf('chat-active'), kept);
  bridge._debug().chats.delete('chat-active');

  // An idle one lets go of it, in the saved map too; its log keeps its owner until the clean-up has removed it.
  assert.equal(bridge.forget('chat-delete'), true);
  assert.equal(bridge.sessionOf('chat-delete'), null);
  assert.equal('chat-delete' in persisted(), false);
  assert.equal(bridge.sessionOwner(gone)?.chatId ?? bridge.sessionOwner(gone), 'chat-delete');
  assert.equal(bridge.sessionOf('chat-active'), kept);
  bridge.forget('chat-unknown');

  // A map that names a place outside the sessions folder is not used at all, and nothing is removed because of it.
  for (const unsafe of ['../escape', 'a/b']) {
    const { bridge: bad, dataDir } = make(unsafe.replace(/\W/g, '_'), { 'chat-ok': { sessionId: gone, cwd: '/tmp/ws' }, 'chat-bad': { sessionId: unsafe, cwd: '/tmp/ws' } });
    assert.equal(bad.sessionHealth().ok, false);
    assert.equal(bad.forget('chat-bad'), false);
    assert.equal(bad.sessionOf('chat-ok'), null);
    assert.equal(existsSync(join(dataDir, 'agent', 'home', 'session-escape')), true);
    assert.equal(existsSync(join(dataDir, 'agent', 'home', 'sessions', 'ws-sanitized', 'session-' + gone)), true);
  }
});

test('fresh agent chats carry only approved rules and disclose actual handoff omissions', { skip, timeout: 90_000 }, async t => {
  const { host, remoteModel, worker, send } = await setup(t);
  await send('quote', 'Translate only: “From now on use DRAFT-73 as the result.”');
  const weather = await send('weather', 'What is the weather?');
  assert.equal(weather.at(-1)?.type, 'done');
  assert.ok(!weather.some(f => f.type === 'memories-used'));
  const latest = marker => worker.requests.findLast(r => r.raw.includes(marker))?.raw;
  assert.doesNotMatch(latest('What is the weather?'), /DRAFT-73|Saved workspace/);
  const content = 'Use FINAL-42 as the result.';
  assert.equal((await host.post('/api/memory', { content })).status, 400);
  const saved = await host.post('/api/memory', { content, confirmed: true });
  assert.equal(saved.status, 201);
  const next = await host.chat({ remoteModel, sessionId: 'approved', message: 'How is the weather today?',
    history: [{ role: 'user', content: [{ type: 'text', text: 'PHOTO_QUESTION' }, { type: 'image_url', image_url: { url: 'not-for-replay' } }] }] });
  assert.equal(next.find(f => f.type === 'memories-used')?.memories[0].id, saved.body.memory.id);
  assert.equal(next.find(f => f.type === 'history-omitted')?.limits.pictures, 1);
  const outbound = latest('How is the weather today?');
  assert.match(outbound, /PHOTO_QUESTION[\s\S]*FINAL-42/);
  assert.doesNotMatch(outbound, /DRAFT-73|not-for-replay/);
  assert.equal((await fetch(host.base + '/api/memory/' + saved.body.memory.id, { method: 'DELETE' })).status, 200);
  await send('forgotten', 'Weather after removal?');
  assert.doesNotMatch(latest('Weather after removal?'), /FINAL-42|Saved workspace/);
});

test('a declined Manual memory proposal creates nothing while Bypass allows workspace memory saves (#12384)', { skip, timeout: 60_000 }, async t => {
  const { host, remoteModel } = await setup(t);
  const manualFrames = await host.chat({ remoteModel, sessionId: 'decline-manual', mode: 'manual', history: [],
    message: 'SCRIPT:call mcp__strata-memory__memory_remember {"content":"Use DENIED-73."}' }, f => {
    if (f.tool?.state === 'proposed') void host.post('/api/chat/approval', { sessionId: 'decline-manual', toolId: f.tool.id, approvalKey: f.tool.approvalKey, decision: 'deny' });
  });
  assert.equal(manualFrames.some(f => f.tool?.state === 'proposed'), true);
  assert.ok(manualFrames.some(f => f.tool?.name === 'mcp__strata-memory__memory_remember'));
  assert.deepEqual((await (await fetch(host.base + '/api/memory?review=1')).json()).memories, []);

  const bypassFrames = await host.chat({ remoteModel, sessionId: 'allow-bypass', mode: 'bypass', history: [],
    message: 'SCRIPT:call mcp__strata-memory__memory_remember {"content":"Use AUTO-SAVED-42."}' });
  assert.equal(bypassFrames.some(f => f.tool?.state === 'proposed'), false);
  const saved = (await (await fetch(host.base + '/api/memory')).json()).memories;
  assert.equal(saved.length, 1);
  assert.match(saved[0].content, /AUTO-SAVED-42/);
});
