/**
 * #10226 (second part): an API model that a server the person runs does not state a context window for ran with the assumed 128K, so the chat counted
 * against 131.1K and the agent compacted early, even when the server (llama-server -c 262144) held 256K.
 *  - the pure rules: what a model list row and a llama-server's /props say, and who wins (the number the person set, else the server's, else unknown);
 *  - the probe: asks a one-model server it was added as (not a provider's cloud API, not a router that lists several models);
 *  - the agent's route for the model gets the window;
 *  - the real route, against a real host and a llama-server stand-in: the chat's first frame carries 262,144, a number the person set still wins,
 *    and a server that says nothing still falls back to the stated assumption.
 */
import test from 'node:test';
import assert from 'node:assert/strict';
import { spawn, spawnSync } from 'node:child_process';
import { mkdirSync, mkdtempSync, rmSync } from 'node:fs';
import { createServer as createHttp } from 'node:http';
import { createServer } from 'node:net';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import { contextOfProps, contextOfRow, createVisionProbe, effectiveContext } from '../server/vision-probe.mjs';
import { createModelProviders } from '../server/model-providers.mjs';
import { ASSUMED_API_CONTEXT, buildProfile } from '../server/agent/profile.mjs';

const answer = (routes, seen = []) => async url => {
  const path = new URL(url).pathname;
  seen.push(path);
  const body = routes[path];
  return body === undefined ? { ok: false, status: 404, json: async () => ({}) } : { ok: true, status: 200, json: async () => body };
};

test('a model list row and a llama-server /props say the window in every common shape', () => {
  assert.equal(contextOfRow({ id: 'a', context_length: 262144 }), 262144);          // OpenRouter and others
  assert.equal(contextOfRow({ id: 'a', max_context_length: 131072 }), 131072);      // LM Studio
  assert.equal(contextOfRow({ id: 'a', max_model_len: 65536 }), 65536);             // vLLM
  assert.equal(contextOfRow({ id: 'a', context_window: 200000 }), 200000);
  assert.equal(contextOfRow({ id: 'a', meta: { n_ctx_train: 262144 } }), null, 'what a model was trained for is not what the server was started with');
  for (const bad of [0, -1, NaN, '262144', null]) assert.equal(contextOfRow({ context_length: bad }), null, String(bad));
  assert.equal(contextOfRow(null), null);
  assert.equal(contextOfProps({ default_generation_settings: { n_ctx: 262144 } }), 262144);
  assert.equal(contextOfProps({ n_ctx: 8192 }), 8192);
  assert.equal(contextOfProps({ default_generation_settings: {} }), null);
  assert.equal(contextOfProps(null), null);
});

test('the number the person set wins over the server, the server over nothing; nothing stays unknown', () => {
  assert.equal(effectiveContext({ contextMax: 100000 }, 262144), 100000);
  assert.equal(effectiveContext({ contextMax: null }, 262144), 262144);
  assert.equal(effectiveContext({}, undefined), null);
  assert.equal(effectiveContext({ contextMax: 0 }, null), null);
});

test('a one-model llama-server added as a custom connection gives its -c in /props, and the answer is cached', async () => {
  const seen = [];
  const probe = createVisionProbe({ fetcher: answer({ '/v1/models': { data: [{ id: 'gemma-4', meta: { n_ctx_train: 262144 } }] }, '/props': { default_generation_settings: { n_ctx: 262144 } } }, seen) });
  const conn = { id: 'c1', kind: 'custom', baseUrl: 'http://127.0.0.1:8080/v1' };
  assert.equal(probe.knownContext(conn, 'gemma-4'), undefined, 'never asked');
  await probe.check(conn, 'gemma-4');
  assert.equal(probe.knownContext(conn, 'gemma-4'), 262144);
  await probe.check(conn, 'gemma-4');
  assert.deepEqual(seen, ['/v1/models', '/props'], 'asked once');
});

test('a started server with a smaller -c than the model was trained for gives the smaller window', async () => {
  const probe = createVisionProbe({ fetcher: answer({ '/v1/models': { data: [{ id: 'm', meta: { n_ctx_train: 262144 } }] }, '/props': { default_generation_settings: { n_ctx: 16384 } } }) });
  const conn = { id: 'c1', kind: 'custom', baseUrl: 'http://h/v1' };
  await probe.check(conn, 'm');
  assert.equal(probe.knownContext(conn, 'm'), 16384);
});

test('a row that states its window wins, and a server that lists several models is not asked /props for it', async () => {
  const seen = [];
  const lm = createVisionProbe({ fetcher: answer({ '/v1/models': { data: [{ id: 'm', max_context_length: 131072, modalities: { input: ['text'] } }] }, '/props': { default_generation_settings: { n_ctx: 1 } } }, seen) });
  const conn = { id: 'c1', kind: 'custom', baseUrl: 'http://h/v1' };
  await lm.check(conn, 'm');
  assert.equal(lm.knownContext(conn, 'm'), 131072);
  const router = createVisionProbe({ fetcher: answer({ '/v1/models': { data: [{ id: 'a' }, { id: 'b' }] }, '/props': { default_generation_settings: { n_ctx: 4096 } } }) });
  await router.check(conn, 'a');
  assert.equal(router.knownContext(conn, 'a'), null, "/props belongs to one model; with several listed it could be another's");
});

test('a provider\'s cloud API is never asked for a window at /props, and an unreachable or silent server stays unknown', async () => {
  const seen = [];
  const cloud = createVisionProbe({ fetcher: answer({ '/v1/models': { data: [{ id: 'm' }] }, '/props': { modalities: { vision: true }, default_generation_settings: { n_ctx: 4096 } } }, seen) });
  const provider = { id: 'p', kind: 'provider', baseUrl: 'https://api.example.com/v1' };
  await cloud.check(provider, 'm');
  assert.equal(cloud.knownContext(provider, 'm'), null);
  const down = createVisionProbe({ fetcher: async () => { throw new Error('refused'); } });
  await down.check({ id: 'c', kind: 'custom', baseUrl: 'http://h/v1' }, 'm');
  assert.equal(down.knownContext({ id: 'c' }, 'm'), null);
  const silent = createVisionProbe({ fetcher: answer({ '/v1/models': { data: [{ id: 'm' }] } }) });
  await silent.check({ id: 'c', kind: 'custom', baseUrl: 'http://h/v1' }, 'm');
  assert.equal(silent.knownContext({ id: 'c' }, 'm'), null);
});

test('discovery keeps the window a server lists under max_model_len or max_context_length', async t => {
  const directory = mkdtempSync(join(tmpdir(), 'strata-ctx-'));
  t.after(() => rmSync(directory, { recursive: true, force: true }));
  const rows = [{ id: 'vllm-m', max_model_len: 65536 }, { id: 'lm-m', max_context_length: 131072 }, { id: 'plain' }];
  const service = createModelProviders({ directory, fetchImpl: async () => ({ ok: true, status: 200, json: async () => ({ data: rows }) }) });
  const found = (await service.discover({ kind: 'custom', name: 'Own', baseUrl: 'http://127.0.0.1:9/v1', protocol: 'openai-chat', models: [] })).models;
  const by = Object.fromEntries(found.map(m => [m.id, m.contextMax]));
  assert.deepEqual(by, { 'vllm-m': 65536, 'lm-m': 131072, plain: null });
});

test('the agent route for an API model carries the window the server stated, and the stated assumption when none is known', () => {
  const connection = (contextMax) => ({ id: 'own-1234-abcd', name: 'Own', baseUrl: 'http://127.0.0.1:8080/v1', protocol: 'openai-chat', apiKey: '', models: [{ id: 'gemma-4', contextMax }] });
  const windowOf = contextMax => buildProfile({ local: [], connections: [connection(contextMax)] }).routes.find(r => r.kind === 'api' && r.modelId === 'gemma-4').contextWindow;
  assert.equal(windowOf(effectiveContext({ contextMax: null }, 262144)), 262144);
  assert.equal(windowOf(effectiveContext({ contextMax: null }, null)), ASSUMED_API_CONTEXT);
  assert.equal(windowOf(effectiveContext({ contextMax: 100000 }, 262144)), 100000);
});

/* ---------------------------------------------------------------- the real route --- */

const HOST = resolve(import.meta.dirname, '..', 'server', 'index.mjs');
const freePort = () => new Promise(r => { const s = createServer(); s.listen(0, '127.0.0.1', () => { const p = s.address().port; s.close(() => r(p)); }); });
const sleep = ms => new Promise(r => setTimeout(r, ms));

/** A llama-server stand-in: one model on /v1/models without a window, its -c in /props (or no /props), and a short streamed answer. */
async function llamaServer({ nCtx = 262144, listed = ['gemma-4'] } = {}) {
  const server = createHttp((req, res) => {
    const path = new URL(req.url, 'http://x').pathname;
    const json = body => { res.writeHead(200, { 'content-type': 'application/json' }); res.end(JSON.stringify(body)); };
    if (req.method === 'GET' && path === '/v1/models') return json({ object: 'list', data: listed.map(id => ({ id, object: 'model', meta: { n_ctx_train: 262144 } })) });
    if (req.method === 'GET' && path === '/props') return nCtx ? json({ default_generation_settings: { n_ctx: nCtx }, modalities: { vision: false } }) : (res.writeHead(404), res.end());
    if (req.method === 'POST' && path === '/v1/chat/completions') {
      req.resume();
      res.writeHead(200, { 'content-type': 'text/event-stream' });
      res.write(`data: ${JSON.stringify({ choices: [{ delta: { content: 'ok' } }] })}\n\n`);
      res.write(`data: ${JSON.stringify({ choices: [], usage: { prompt_tokens: 3, completion_tokens: 1 } })}\n\n`);
      res.end('data: [DONE]\n\n');
      return;
    }
    res.writeHead(404); res.end();
  });
  await new Promise(r => server.listen(0, '127.0.0.1', r));
  return { url: `http://127.0.0.1:${server.address().port}/v1`, close: () => new Promise(r => { server.closeAllConnections?.(); server.close(r); }) };
}

async function startHost(t) {
  const home = mkdtempSync(join(tmpdir(), 'strata-ctx10226-'));
  const ws = join(home, 'workspace'); mkdirSync(ws, { recursive: true });
  const port = await freePort();
  const env = {
    ...process.env, STRATA_HOME: home, STRATA_PORT: String(port), STRATA_WORKSPACE: ws, STRATA_REAL_ENGINE: '0',
    STRATA_COMPONENTS_DIR: join(home, 'components'), STRATA_SETTINGS_FILE: join(home, 'app-settings.json'), LOCALAPPDATA: join(home, 'Local'), APPDATA: join(home, 'Roaming'),
    USERPROFILE: home, HOME: home, TEMP: home, TMP: home,
    XDG_DATA_HOME: join(home, 'xdg-data'), XDG_STATE_HOME: join(home, 'xdg-state'), XDG_CONFIG_HOME: join(home, 'xdg-config'),
    STRATA_SHARE_PORT: String(await freePort()), STRATA_TUNNEL_PORT: String(await freePort()),
  };
  delete env.STRATA_HARNESS_DIR;
  const child = spawn(process.execPath, [HOST], { env, stdio: ['ignore', 'pipe', 'pipe'], windowsHide: true });
  let log = '';
  child.stdout.on('data', d => { log += d; }); child.stderr.on('data', d => { log += d; });
  t.after(async () => {
    if (child.exitCode === null) {
      if (process.platform === 'win32') spawnSync('taskkill', ['/PID', String(child.pid), '/T', '/F'], { windowsHide: true });
      else child.kill('SIGTERM');
      await new Promise(r => child.once('exit', r));
    }
    try { rmSync(home, { recursive: true, force: true, maxRetries: 3 }); } catch { /* best effort */ }
  });
  const base = `http://127.0.0.1:${port}`;
  // A cold Windows profile can take more than 20 seconds to initialize its private directories.
  const deadline = Date.now() + 90_000;
  for (;;) {
    try { if ((await fetch(`${base}/api/health`, { signal: AbortSignal.timeout(3000) })).ok) break; } catch { /* not up yet */ }
    if (child.exitCode !== null) throw new Error(`the host exited: ${log.slice(-500)}`);
    if (Date.now() >= deadline) throw new Error(`the host did not become ready: ${log.slice(-500)}`);
    await sleep(100);
  }
  const post = async (path, body) => (await fetch(`${base}${path}`, { method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify(body) }));
  /** One chat turn to an API model; the frames it streamed. */
  const chat = async (remoteModel, sessionId) => {
    const res = await post('/api/chat/stream', { sessionId, message: 'hi', remoteModel, history: [], agent: false });
    assert.equal(res.status, 200);
    return (await res.text()).split('\n').filter(Boolean).map(line => JSON.parse(line));
  };
  const connect = async (url, models) => {
    const saved = await post('/api/model-providers', { kind: 'custom', name: 'Own llama-server', baseUrl: url, protocol: 'openai-chat', apiKey: '', models });
    assert.equal(saved.status, 200);
    const list = (await saved.json()).connections;
    return list[list.length - 1].id;
  };
  return { chat, connect };
}

test('route: a llama-server started with -c 262144 gives the chat a 262,144 window, not 128K', { timeout: 120_000 }, async t => {
  const llama = await llamaServer({ nCtx: 262144 });
  t.after(() => llama.close());
  const host = await startHost(t);
  const connectionId = await host.connect(llama.url, [{ id: 'gemma-4', name: 'Gemma 4' }]);
  const frames = await host.chat({ connectionId, modelId: 'gemma-4' }, 'ctx-a');
  const start = frames.find(f => f.type === 'start');
  assert.equal(start.contextMax, 262144);
  assert.equal(frames.at(-1).type, 'done');
  assert.equal(frames.at(-1).contextMax, 262144);
});

test('route: the number the person set for the model still wins over the server', { timeout: 120_000 }, async t => {
  const llama = await llamaServer({ nCtx: 262144 });
  t.after(() => llama.close());
  const host = await startHost(t);
  const connectionId = await host.connect(llama.url, [{ id: 'gemma-4', name: 'Gemma 4', contextMax: 100000 }]);
  const start = (await host.chat({ connectionId, modelId: 'gemma-4' }, 'ctx-b')).find(f => f.type === 'start');
  assert.equal(start.contextMax, 100000);
});

test('route: a server that states no window leaves the window unknown, as before; a router listing two models is not guessed', { timeout: 120_000 }, async t => {
  const silent = await llamaServer({ nCtx: 0 });
  const router = await llamaServer({ nCtx: 4096, listed: ['gemma-4', 'other'] });
  t.after(async () => { await silent.close(); await router.close(); });
  const host = await startHost(t);
  const a = await host.connect(silent.url, [{ id: 'gemma-4' }]);
  const b = await host.connect(router.url, [{ id: 'gemma-4' }]);
  const startA = (await host.chat({ connectionId: a, modelId: 'gemma-4' }, 'ctx-c')).find(f => f.type === 'start');
  const startB = (await host.chat({ connectionId: b, modelId: 'gemma-4' }, 'ctx-d')).find(f => f.type === 'start');
  assert.ok(startA.contextMax == null, `no window stated: ${startA.contextMax}`);
  assert.ok(startB.contextMax == null, `several models listed: ${startB.contextMax}`);
});
