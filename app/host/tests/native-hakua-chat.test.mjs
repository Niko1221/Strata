import assert from 'node:assert/strict';
import http from 'node:http';
import { readFileSync, writeFileSync } from 'node:fs';
import { join, resolve } from 'node:path';
import test from 'node:test';
import { createNativeHakuaChat } from '../server/native-hakua-chat.mjs';
import { createAgentMemoryBridge } from '../server/agent-memory-bridge.mjs';
import { createRequestGuard } from '../server/request-guard.mjs';
import { nativeFixture, finishJob } from './helpers/native-fixture.mjs';

const key = 'synthetic-native-memory-key-not-a-management-key';
async function listen(server) { await new Promise(r => server.listen(0, '127.0.0.1', r)); return server.address().port; }
const pause = ms => new Promise(r => setTimeout(r, ms));
async function until(check) { for (let n = 0; n < 100; ++n) { if (check()) return; await pause(10); } assert.fail('synthetic event timed out'); }
async function fixture(t, { bridge = true, timeoutMs = 2000, recallProvider = null } = {}) {
  const calls = [], recalls = [], workspaces = [{ id: 'a', path: resolve('synthetic-workspace-a') }, { id: 'b', path: resolve('synthetic-workspace-b') }];
  let mode = 'ok', disconnected = false;
  const upstream = http.createServer(async (req, res) => {
    const parts = []; for await (const part of req) parts.push(part);
    const body = JSON.parse(Buffer.concat(parts)); calls.push({ path: req.url, headers: req.headers, body });
    res.on('close', () => { if (!res.writableEnded) disconnected = true; });
    if (mode === 'hold') return;
    if (mode === 'redirect') { res.writeHead(302, { location: 'http://127.0.0.1:1/forbidden' }); res.end(); return; }
    if (mode === 'oversize') { res.end('x'.repeat(1024 * 1024 + 1)); return; }
    if (mode === 'invalid') { res.end('{bad-json'); return; }
    res.setHeader('content-type', 'application/json');
    res.end(JSON.stringify({ choices: [{ message: { role: 'assistant', content: 'SYNTHETIC_NATIVE_ANSWER' }, finish_reason: 'stop' }], memory: 'stored' }));
  });
  const port = await listen(upstream);
  let runtime = { instanceId: 'native-a', runtimeId: 'load-a', port, model: 'owned-model-alias', profileKey: key, profileRoot: resolve('synthetic-profile/hakua-memory/local') };
  const agentMemoryBridge = bridge ? createAgentMemoryBridge({ enabled: () => true, workspaces: () => workspaces, recall: async options => {
    recalls.push(options);
    if (recallProvider) return await recallProvider(options);
    return [{ scope: 'workspace', workspacePath: options.workspacePath, content: 'SYNTHETIC_AGENT_HINT', title: 'synthetic note' }];
  } }) : null;
  const adapter = createNativeHakuaChat({ target: id => { if (!runtime || id !== runtime.instanceId) throw new Error(); return runtime; }, agentMemoryBridge, timeoutMs });
  const access = adapter.access('native-a');
  let guard;
  const host = http.createServer(async (req, res) => {
    const refused = guard.refusal(req, '/api/hakua/native-chat', req.method);
    if (refused) { res.writeHead(refused.status); res.end(); return; }
    await adapter.chat(req, res);
  });
  const hostPort = await listen(host), base = `http://127.0.0.1:${hostPort}`;
  guard = createRequestGuard({ port: hostPort, bind: '127.0.0.1', env: { STRATA_PACKAGED: '1' } });
  t.after(async () => {
    adapter.close(); host.closeAllConnections(); upstream.closeAllConnections();
    await Promise.all([new Promise(r => host.close(r)), new Promise(r => upstream.close(r))]);
  });
  const body = (extra = {}) => ({ runtimeId: access.runtimeId, messages: [{ role: 'user', content: 'synthetic current question' }],
    strata_memory: { read: false, store_summary: false, turn_id: 'synthetic-turn-1' }, stream: true, max_tokens: 512, ...extra });
  const post = (value = body(), headers = {}, signal) => fetch(`${base}/api/hakua/native-chat`, { method: 'POST', signal,
    headers: { 'content-type': 'application/json', authorization: `Bearer ${key}`, ...headers }, body: JSON.stringify(value) });
  const frames = async response => { assert.equal(response.status, 200, await response.clone().text()); return (await response.text()).trim().split('\n').map(JSON.parse); };
  return { adapter, access, calls, recalls, workspaces, base, guard, body, post, frames, setMode: value => { mode = value; },
    setRuntime: value => { runtime = value; }, getRuntime: () => runtime, disconnected: () => disconnected };
}

test('actual HTTP native request uses only the memory principal Bearer, owned alias/port, and explicit Hakua consent', async t => {
  const f = await fixture(t);
  const frames = await f.frames(await f.post(f.body({ strata_memory: { read: true, store_summary: true, turn_id: 'consented_turn' } })));
  assert.equal(f.access.transport, 'native'); assert(f.access.memorySessionId);
  assert.equal(f.calls.length, 1);
  const call = f.calls[0]; assert.equal(call.path, '/v1/chat/completions');
  assert.equal(call.headers.authorization, `Bearer ${key}`); assert.equal(call.headers['x-strata-memory-key'], undefined);
  assert.equal(call.body.model, 'owned-model-alias'); assert.equal(call.body.stream, false); assert.equal(call.body.cache_prompt, false); assert.equal(call.body.strata_mcp, false);
  assert.deepEqual(call.body.strata_memory, { read: true, store_summary: true, turn_id: 'consented_turn' });
  assert.equal(call.body.runtimeId, undefined); assert.equal(call.body.agent_memory, undefined);
  assert.equal(frames[0].response.choices[0].message.content, 'SYNTHETIC_NATIVE_ANSWER');
  assert.deepEqual(frames.at(-1), { done: true, memory: 'unreported' }, 'never trust an uncontracted upstream memory=stored field');
  assert.equal(f.recalls.length, 0, 'Agent memory has no implicit lookup');
});

test('same-origin browser token and memory Bearer are independent guards; malformed URLs/messages cannot choose another target', async t => {
  const f = await fixture(t);
  assert.equal((await f.post(undefined, { authorization: 'Bearer wrong' })).status, 401);
  assert.equal((await f.post(undefined, { origin: 'https://untrusted.invalid' })).status, 403);
  assert.equal((await f.post(undefined, { origin: f.base })).status, 403);
  for (const extra of [{ url: 'https://untrusted.invalid' }, { model: 'not-owned' }, { messages: [{ role: 'tool', content: 'x' }] }, { strata_memory: { read: true } }]) {
    assert.equal((await f.post(f.body(extra))).status, 400);
  }
  assert.equal(f.calls.length, 0); assert.equal(f.recalls.length, 0);
  const frames = await f.frames(await f.post(undefined, { origin: f.base, 'x-strata-token': f.guard.token }));
  assert.equal(frames.at(-1).memory, 'not-stored');
});

test('Agent recall opt-in uses the same bridge and locks its workspace/session to the exact native load', async t => {
  const f = await fixture(t);
  const consent = { read: true, workspace_id: 'a', session_id: f.access.memorySessionId };
  const frames = await f.frames(await f.post(f.body({ agent_memory: consent })));
  assert.equal(f.recalls[0].touch, false);
  assert.equal(f.calls[0].body.messages[0].role, 'system');
  assert.match(f.calls[0].body.messages[0].content, /SYNTHETIC_AGENT_HINT/);
  assert.deepEqual(frames[0], { type: 'agent-memory', status: 'used', count: 1 });
  assert.equal((await f.post(f.body({ agent_memory: { ...consent, workspace_id: 'b' } }))).status, 409);
  assert.equal(f.calls.length, 1);
  f.setRuntime({ ...f.getRuntime(), runtimeId: 'load-b' });
  assert.equal((await f.post(f.body({ agent_memory: consent }))).status, 409);
  assert.equal(f.calls.length, 1, 'stale native load never reaches a server or recalls other notes');
});

test('reload during recall fails closed before native dispatch', async t => {
  let release;
  const f = await fixture(t, { recallProvider: () => new Promise(r => { release = r; }) });
  const consent = { read: true, workspace_id: 'a', session_id: f.access.memorySessionId };
  const pending = f.post(f.body({ agent_memory: consent }));
  await until(() => !!release);
  f.setRuntime({ ...f.getRuntime(), runtimeId: 'changed-during-recall' });
  release([]);
  assert.equal((await pending).status, 409);
  f.setRuntime(null);
  assert.equal((await f.post()).status, 409);
  assert.equal(f.calls.length, 0);
});

test('an invalid bridge nonce refuses lookup, while a provider failure continues without Agent notes', async t => {
  const f = await fixture(t, { recallProvider: () => { throw new Error('synthetic provider unavailable'); } });
  const consent = { read: true, workspace_id: 'a', session_id: 'not-this-session' };
  assert.equal((await f.post(f.body({ agent_memory: consent }))).status, 409);
  assert.equal(f.recalls.length, 0); assert.equal(f.calls.length, 0);
  const frames = await f.frames(await f.post(f.body({ agent_memory: { ...consent, session_id: f.access.memorySessionId } })));
  assert.deepEqual(frames[0], { type: 'agent-memory', status: 'unavailable', count: 0 });
  assert.equal(f.calls[0].body.messages.length, 1);
  assert.equal(f.calls[0].body.messages[0].content, 'synthetic current question');
});

test('redirects, malformed replies and oversized replies are refused without reporting completion', async t => {
  const f = await fixture(t);
  for (const mode of ['redirect', 'invalid', 'oversize']) {
    f.setMode(mode); const response = await f.post(); assert.equal(response.status, 502);
    assert.equal((await response.json()).done, undefined);
  }
  assert.equal(f.calls.length, 3);
});

test('one native turn per load; disconnect, reload and deadline abort the owned HTTP request', async t => {
  const f = await fixture(t, { timeoutMs: 500 });
  f.setMode('hold');
  const abort = new AbortController(); const running = f.post(undefined, {}, abort.signal);
  await until(() => f.calls.length === 1);
  assert.equal((await f.post()).status, 409);
  abort.abort(); await assert.rejects(running, /abort/i); await until(f.disconnected);
  await pause(20);
  const reloading = f.post(); await until(() => f.calls.length === 2);
  f.setRuntime({ ...f.getRuntime(), runtimeId: 'reloaded' });
  assert.equal((await reloading).status, 409);
  const next = f.adapter.access('native-a');
  const timed = await f.post(f.body({ runtimeId: next.runtimeId })); assert.equal(timed.status, 504);
});

test('native-control exposes app access only for managed profiles, rotates load identity, and preserves external operator page', async () => {
  const before = process.env.STRATA_HAKUA_CHATBOT, oldKey = process.env.STRATA_HAKUA_LOCAL_KEY;
  process.env.STRATA_HAKUA_CHATBOT = '1';
  const f = nativeFixture({ packaged: true });
  try {
    await f.control.refresh(true);
    const load = async () => { const done = await finishJob(f.control, f.control.operation('load', { model: 'iq2_xs', gpus: [0] }).id); assert.equal(done.state, 'done', done.error); return done.result.instanceId; };
    const id = await load();
    const opened = f.control.openHakuaChat({ instanceId: id, mode: 'app' }, () => assert.fail('managed app mode must not open a page'));
    const target = f.control.hakuaMemoryTarget(id); assert.equal(target.runtimeId, opened.runtimeId); assert.equal(target.profileKey, opened.profileKey);
    assert.notEqual(f.control.resolveInstance(id).key, target.profileKey);
    const legacy = f.control.openHakuaChat({ instanceId: id }, url => ({ url }));
    assert.match(legacy.url, /^http:\/\/127\.0\.0\.1:\d+\/$/); assert.equal(legacy.runtimeId, undefined);
    assert(!legacy.url.includes(opened.profileKey));
    await f.control.unload(id); assert.throws(() => f.control.hakuaMemoryTarget(id));
    const reloaded = await load(); assert.notEqual(f.control.hakuaMemoryTarget(reloaded).runtimeId, opened.runtimeId);
    await f.control.unload(reloaded);
    const configPath = join(f.repo, 'strata-iq2_xs.json'); const cfg = JSON.parse(readFileSync(configPath)); cfg.hakua_harness = { enabled: false }; writeFileSync(configPath, JSON.stringify(cfg));
    const operator = await load();
    assert.equal(f.control.hakuaMemoryTarget(operator), null);
    const fallback = f.control.openHakuaChat({ instanceId: operator, mode: 'app' }, url => ({ opened: true, url }));
    assert.equal(fallback.opened, true); assert.equal(fallback.profileKey, undefined);
  } finally {
    await f.cleanup();
    if (before === undefined) delete process.env.STRATA_HAKUA_CHATBOT; else process.env.STRATA_HAKUA_CHATBOT = before;
    if (oldKey === undefined) delete process.env.STRATA_HAKUA_LOCAL_KEY; else process.env.STRATA_HAKUA_LOCAL_KEY = oldKey;
  }
});
