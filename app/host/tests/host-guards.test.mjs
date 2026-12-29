// Small promises of the routes of one real host: what it refuses and with which status, what it holds back for a moment, what it saves beside what, and what it stops when the reader leaves.
import './helpers/isolate-profile.mjs';
import test from 'node:test';
import assert from 'node:assert/strict';
import { spawn } from 'node:child_process';
import { createServer, request } from 'node:http';
import { existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, symlinkSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { listen, shut } from './helpers/browser-project.mjs';
import { ROOMY_HOST } from './helpers/hardware.mjs';
import { removeFolder, stopHost } from './helpers/stop-host.mjs';

const APP = fileURLToPath(new URL('..', import.meta.url)), wait = ms => new Promise(r => setTimeout(r, ms));
const until = async (check, what) => { for (const end = Date.now() + 15_000; Date.now() < end; await wait(20)) if (await check()) return; assert.fail('waited too long: ' + what); };
// The look at the graphics cards takes as long as the file GATE is there. The rest of the host is untouched.
const SLOW = 'data:text/javascript,' + encodeURIComponent(`import { registerHooks } from 'node:module'; const real = ${JSON.stringify(new URL('../server/hardware.mjs', import.meta.url).href)};
registerHooks({ resolve: (name, at, next) => name === './hardware.mjs' && at.parentURL?.endsWith('/server/index.mjs') ? { url: 'gate:hardware', shortCircuit: true } : next(name, at),
  load: (url, at, next) => url === 'gate:hardware' ? { format: 'module', shortCircuit: true, source: 'import { existsSync } from "node:fs"; import * as real from "' + real + '"; export * from "' + real + '"; export async function detect(o) { while (o?.force && existsSync(process.env.GATE)) await new Promise(r => setTimeout(r, 20)); return real.detect(o); }' } : next(url, at) });`);

test('one host', { timeout: 120_000 }, async main => {
  const home = mkdtempSync(join(tmpdir(), 'strata-promises-')), gate = join(home, 'gate'), other = join(home, 'other'), models = join(home, 'models'), open = new Set();
  for (const dir of [models, other]) mkdirSync(dir);
  // A model server that begins to answer and never ends.
  const model = createServer((q, r) => { open.add(q.url); r.once('close', () => open.delete(q.url)); q.resume(); if (/completions/.test(q.url)) { r.writeHead(200, { 'content-type': 'text/event-stream' }); r.write('data: {"choices":[{"index":0,"delta":{"content":"Hello"}}]}\n\n'); } });
  const modelUrl = `http://127.0.0.1:${await listen(model)}/v1`, ports = createServer(), port = await listen(ports); await shut(ports);
  const host = spawn(process.execPath, ['--import', SLOW, 'server/index.mjs'], { cwd: APP, stdio: 'ignore', windowsHide: true, env: { ...process.env, GATE: gate, STRATA_HOME: home, STRATA_WORKSPACE: home, STRATA_MODELS_DIR: models, STRATA_PORT: String(port), STRATA_BIND: '127.0.0.1', STRATA_SHARE_PORT: '0', STRATA_TUNNEL_PORT: '0', STRATA_TIMESKIP_DIR: join(home, 'ts'), STRATA_REAL_ENGINE: '0', STRATA_TEST_HARDWARE: ROOMY_HOST, HOME: home, USERPROFILE: home } });
  main.after(async () => { rmSync(gate, { force: true }); await stopHost(host); await shut(model); await removeFolder(home); });
  const base = `http://127.0.0.1:${port}`, get = async path => (await fetch(base + path)).json();
  const post = async (path, body, type = 'application/json') => { const r = await fetch(base + path, { method: 'POST', headers: { 'content-type': type }, body: type === 'application/json' ? JSON.stringify(body) : body }); return [r.status, await r.json()]; };
  await until(async () => { try { return (await fetch(base + '/api/health')).ok; } catch { return false; } }, 'the host started');

  await main.test('what is gone is a conflict (409), what is too big says so (413)', async () => {
    assert.deepEqual(await post('/api/chat/queue/cancel', { sessionId: 'c', id: 'x' }), [409, { error: 'That message was already sent or removed.' }]);
    const [status, { error }] = await post('/api/plan/approve', { sessionId: 'c', planId: 'x' }); assert.equal(status, 409, error); assert.match(error, /no plan waiting in this chat/);
    const [big, why] = await post('/api/chat/upload?sessionId=c&name=a.bin', Buffer.alloc(12 * 1024 * 1024 + 1), 'application/octet-stream'); assert.equal(big, 413, why.error); assert.match(why.error, /"a\.bin" is bigger than 12 MB/);
  });

  await main.test('one setting of the agent leaves the others as they were', async () => {
    assert.equal((await post('/api/agent/compaction', { thresholdRatio: 0.7 }))[0], 200);
    assert.equal((await post('/api/agent/goals-night', { goOn: false }))[0], 200);
    assert.equal((await post('/api/agent/helper-limit', { helperLimitMin: 60 }))[0], 200);
    assert.equal((await post('/api/agent/goals-night', { awake: false }))[0], 200);
    const { agentChat } = JSON.parse(readFileSync(join(home, 'data/state.json'), 'utf8'));
    assert.deepEqual(agentChat, { thresholdRatio: 0.7, headroomFraction: null, goalsGoOn: false, helperLimitMin: 60, goalsAwake: false });
    assert.equal((await get('/api/agent/helper-limit')).helperLimitMin, 60);
  });

  await main.test('while the models folder changes, nothing loads, is added or asks a model; afterwards it goes on', async () => {
    writeFileSync(gate, ''); const change = post('/api/storage/models-directory', { directory: other, unload: true }), held = [409, { error: 'Wait for the model folder check to finish.' }];
    await until(async () => (await get('/api/models')).disk.modelsDir === other, 'the change began');
    const asks = () => Promise.all([['/api/local-models', { path: join(home, 'none.gguf') }], ['/api/native/operations', { kind: 'nothing' }], ['/api/runtime/load', { variantId: 'none' }], ['/api/models/none/load', {}], ['/v1/chat/completions', {}]].map(a => post(...a)));
    for (const answer of await asks()) assert.deepEqual(answer, held);
    assert.ok(existsSync(gate)); rmSync(gate); assert.equal((await change)[0], 200);
    for (const [, body] of await asks()) assert.doesNotMatch(JSON.stringify(body), /folder check/);
    // The other way round: a load that has begun (its text is still on the way) holds the change.
    for (const path of ['/api/local-models', '/api/native/operations', '/api/runtime/load']) {
      const slow = request(base + path, { method: 'POST', headers: { 'content-type': 'application/json' } }), over = new Promise(r => slow.once('response', a => a.resume().once('end', r))); slow.write('{'); await wait(100);
      assert.deepEqual(await post('/api/storage/models-directory', { directory: models }), [409, { error: 'Finish or cancel model downloads and loading before changing the folder.' }], path); slow.end('}'); await over;
    }
    assert.equal((await post('/api/storage/models-directory', { directory: models }))[0], 200);
  });

  await main.test('the reader leaves: the model is no longer asked', async () => {
    const [, saved] = await post('/api/model-providers', { kind: 'custom', name: 'S', baseUrl: modelUrl, protocol: 'openai-chat', apiKey: 'k', models: [{ id: 'm', name: 'M', contextMax: 64000 }] });
    for (const [path, body, asked] of [['/api/model-providers/discover', { kind: 'custom', name: 'S', baseUrl: modelUrl, protocol: 'openai-chat', apiKey: 'k' }, '/v1/models'],
      ['/api/chat/stream', { sessionId: 'left', requestId: 'r1', message: 'Hello', mode: 'chat', history: [], remoteModel: { connectionId: saved.connections[0].id, modelId: 'm' } }, '/v1/chat/completions']]) {
      const reader = new AbortController(), gone = fetch(base + path, { method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify(body), signal: reader.signal }).then(r => r.text()).catch(() => {});
      await until(() => open.has(asked), 'the model is asked: ' + path); await wait(100); assert.ok(open.has(asked)); reader.abort(); await gone;
      await until(() => !open.has(asked), 'its request ends: ' + path);
    }
  });

  await main.test('Time-skip knows the folder of the app by every way to it', async () => {
    const link = join(home, 'link'), server = join(APP, 'server'); symlinkSync(server, link, 'junction');
    for (const workspace of [server, link, ...(process.platform === 'win32' ? [server.toUpperCase()] : [])]) for (const legacy of [false, true]) {
      const [status, { error }] = await post('/api/timeskip/start', { prompt: 'x', workspace, legacy }); assert.equal(status, 400, `${workspace} ${legacy}: ${error}`); assert.match(error, /^Time-skip works on a folder of your own\./);
    }
    const [status, { error }] = await post('/api/timeskip/start', { prompt: 'x', workspace: other }); assert.equal(status, 503, error); assert.match(error, /Load a model first/);   // a folder of the person goes on to the model
  });
});
