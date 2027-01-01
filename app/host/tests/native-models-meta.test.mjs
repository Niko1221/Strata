/* #6180: the native /v1/models route must mirror the engine's metadata —
 * meta.n_ctx, status, architecture, and alias entries — so OpenAI-compatible
 * clients can auto-detect the context window instead of guessing it. */
import test from 'node:test';
import assert from 'node:assert/strict';
import { spawn, spawnSync } from 'node:child_process';
import { copyFileSync, linkSync, mkdirSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { createServer } from 'node:net';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { nativeModelEntries, reasoningMetadataFromModelList } from '../server/native-models.mjs';
import { NATIVE_FIELDS } from '../server/native-settings.mjs';
import { nativeFixture, finishJob } from './helpers/native-fixture.mjs';
import { ROOMY_HOST } from './helpers/hardware.mjs';

// One ready native instance exactly as native-control's state() reports it:
// metrics from the engine's /metrics (engine.max_context), vision on,
// two aliases of which one is the model tag itself.
function instance(over = {}) {
  return {
    id: 'e02a266a-1111-2222-3333-444455556666',
    apiModelId: 'swift-iq3_s',
    model: 'swift-1.5-iq3_s',
    label: 'Swift 1.5 IQ3_S',
    context: 262144,
    gpus: [1],
    vision: true,
    aliases: ['Strata', 'swift-iq3_s'],
    status: 'ready',
    loadedAt: '2026-11-17T22:27:55Z',
    metrics: { engine: { max_context: 262144 }, live: { state: 'idle' } },
    ...over,
  };
}

test('native /v1/models rows carry the engine-side truth (#6180)', () => {
  const rows = nativeModelEntries([instance()]);
  const canonical = rows.find(r => r.id === 'swift-iq3_s');
  assert.ok(canonical, 'the canonical apiModelId row exists');
  assert.equal(canonical.alias_of, undefined, 'the canonical row is not an alias of anything');
  assert.deepEqual(canonical.status, { value: 'loaded' });
  assert.deepEqual(canonical.architecture, { input_modalities: ['text', 'image'], output_modalities: ['text'] });
  assert.equal(canonical.meta.n_ctx, 262144, 'n_ctx is the engine window, not a guess');
  assert.equal(canonical.meta.instanceId, 'e02a266a-1111-2222-3333-444455556666');
  assert.deepEqual(canonical.meta.gpus, [1]);
  assert.equal(canonical.meta.label, 'Swift 1.5 IQ3_S');
  assert.deepEqual(canonical.meta.aliases, ['Strata', 'swift-iq3_s']);
});

test('alias entries are full rows with alias_of; the canonical tag alias does not duplicate', () => {
  const rows = nativeModelEntries([instance()]);
  const ids = rows.map(r => r.id);
  assert.deepEqual(ids, ['swift-iq3_s', 'Strata'], 'only the distinct alias is added');
  const alias = rows.find(r => r.id === 'Strata');
  assert.equal(alias.alias_of, 'swift-iq3_s');
  assert.equal(alias.meta.n_ctx, 262144, 'alias rows mirror the engine: same full entry');
  assert.deepEqual(alias.architecture, { input_modalities: ['text', 'image'], output_modalities: ['text'] });
});

test('n_ctx falls back to the load-time context, and is omitted when neither is known', () => {
  const noMetrics = nativeModelEntries([instance({ metrics: undefined })]);
  assert.equal(noMetrics[0].meta.n_ctx, 262144, 'context field covers a metrics gap');
  const blind = nativeModelEntries([instance({ metrics: undefined, context: undefined })]);
  assert.equal('n_ctx' in blind[0].meta, false, 'no number is invented when the window is unknown');
});

test('a text-only model advertises text input only', () => {
  const rows = nativeModelEntries([instance({ vision: false, aliases: [] })]);
  assert.equal(rows.length, 1, 'no aliases means exactly one row');
  assert.deepEqual(rows[0].architecture.input_modalities, ['text']);
});

test('every ready instance gets its own rows', () => {
  const rows = nativeModelEntries([
    instance({ id: 'one', apiModelId: 'swift-iq3_s', aliases: ['Strata'] }),
    instance({ id: 'two', apiModelId: 'qwen-iq2_xs', model: 'qwen', label: 'Qwen', vision: false, aliases: [], metrics: { engine: { max_context: 32768 } }, context: 32768 }),
  ]);
  assert.deepEqual(rows.map(r => r.id), ['swift-iq3_s', 'Strata', 'qwen-iq2_xs']);
  assert.equal(rows.find(r => r.id === 'qwen-iq2_xs').meta.n_ctx, 32768);
});

const reasoningPayload = ({ id = 'swift-iq3_s', efforts = ['none', 'low', 'high', 'xhigh'], defaultEffort = 'xhigh', parameters } = {}) => ({
  object: 'list',
  data: [{
    id, supports_reasoning: true,
    capabilities: { reasoning: true, reasoning_efforts: efforts },
    ...(parameters ? { supported_parameters: parameters } : {}),
    meta: { llamaswap: { reasoning: { supported: true, efforts, ...(defaultEffort === undefined ? {} : { default: defaultEffort }) } } },
  }],
});

test('reasoning metadata from a loaded engine reaches canonical and alias rows (#7539)', () => {
  const efforts = ['none', 'low', 'high', 'xhigh'];
  const payload = reasoningPayload({ efforts, parameters: ['reasoning', 'reasoning_effort', 'tools'] });
  const reasoning = reasoningMetadataFromModelList(payload, 'swift-iq3_s');
  const rows = nativeModelEntries([instance()], { 'e02a266a-1111-2222-3333-444455556666': reasoning });
  for (const row of rows) {
    assert.equal(row.supports_reasoning, true);
    assert.deepEqual(row.capabilities, { reasoning: true, reasoning_efforts: efforts });
    assert.deepEqual(row.supported_parameters, ['reasoning', 'reasoning_effort', 'tools']);
    assert.deepEqual(row.reasoning, { supported_efforts: efforts, default_effort: 'xhigh' });
    assert.deepEqual(row.meta.llamaswap.reasoning, { supported: true, efforts, default: 'xhigh' });
  }
  assert.equal(reasoningMetadataFromModelList({ data: [{ id: 'plain' }] }, 'plain'), null);
  const plain = nativeModelEntries([instance()], {});
  assert.equal('reasoning' in plain[0], false, 'a non-reasoning model advertises no reasoning fields');
});

test('reasoning metadata omits supported_parameters when the engine did not send it (#7539)', () => {
  const reasoning = reasoningMetadataFromModelList(reasoningPayload(), 'swift-iq3_s');
  assert.equal('parameters' in reasoning, false, 'do not invent supported_parameters');
  const [row] = nativeModelEntries([instance()], { 'e02a266a-1111-2222-3333-444455556666': reasoning });
  assert.equal('supported_parameters' in row, false);
  assert.deepEqual(row.reasoning, { supported_efforts: ['none', 'low', 'high', 'xhigh'], default_effort: 'xhigh' });
});

test('reasoning metadata keeps a default only when it is one of the listed efforts (#7539)', () => {
  const reasoning = reasoningMetadataFromModelList(reasoningPayload({ defaultEffort: 'max' }), 'swift-iq3_s');
  assert.equal('defaultEffort' in reasoning, false);
  assert.deepEqual(reasoning.llama, { supported: true, efforts: ['none', 'low', 'high', 'xhigh'] });
  const [row] = nativeModelEntries([instance()], { 'e02a266a-1111-2222-3333-444455556666': reasoning });
  assert.deepEqual(row.reasoning, { supported_efforts: ['none', 'low', 'high', 'xhigh'] });
  assert.equal('default' in row.meta.llamaswap.reasoning, false);
});

test('reasoning metadata is not guessed from a multi-model list without a matching id (#7539)', () => {
  const payload = { object: 'list', data: [
    { id: 'first', supports_reasoning: true, capabilities: { reasoning: true, reasoning_efforts: ['low'] } },
    { id: 'second', supports_reasoning: true, capabilities: { reasoning: true, reasoning_efforts: ['high'] } },
  ] };
  assert.equal(reasoningMetadataFromModelList(payload, 'wanted'), null);
});

async function loadedFixture(models) {
  const f = nativeFixture();
  await f.control.refresh(true);
  for (const [index, { model, gpus }] of models.entries()) {
    const done = await finishJob(f.control, f.control.operation('load', { model, gpus, ...(index ? { multiple: true } : {}) }).id);
    assert.equal(done.state, 'done', done.error);
  }
  return f;
}

test('each ready engine is asked with its key and its metadata reaches canonical and alias rows (#7539)', async () => {
  const f = await loadedFixture([{ model: 'iq2_xs', gpus: [0] }]);
  try {
    const instance = f.control.state().instances.find(i => i.status === 'ready');
    const efforts = ['none', 'low', 'high', 'xhigh'];
    let seenAuth = null;
    f.setModelList((url, options) => {
      seenAuth = options?.headers?.authorization;
      return reasoningPayload({ id: instance.apiModelId, efforts, parameters: ['reasoning', 'reasoning_effort', 'tools'] });
    });
    const reasoning = await f.control.reasoningByInstance();
    const rows = nativeModelEntries(f.control.state().instances, reasoning);
    const canonical = rows.find(r => r.alias_of === undefined);
    const alias = rows.find(r => r.alias_of === canonical.id);
    assert.ok(alias, 'the configured alias row exists');
    assert.equal(seenAuth, `Bearer ${f.control.resolveInstance(instance.id).key}`);
    for (const row of [canonical, alias]) {
      assert.deepEqual(row.supported_parameters, ['reasoning', 'reasoning_effort', 'tools']);
      assert.deepEqual(row.reasoning, { supported_efforts: efforts, default_effort: 'xhigh' });
      assert.deepEqual(row.meta.llamaswap.reasoning, { supported: true, efforts, default: 'xhigh' });
    }
  } finally { await f.cleanup(); }
});

test('a failed, invalid or timed-out engine model list omits reasoning fields (#7539)', async () => {
  const f = await loadedFixture([{ model: 'iq2_xs', gpus: [0] }]);
  try {
    f.setModelList(() => Response.json({ error: 'unavailable' }, { status: 503 }));
    assert.deepEqual(await f.control.reasoningByInstance(), {}, '503');
    f.setModelList(() => { throw new Error('offline'); });
    assert.deepEqual(await f.control.reasoningByInstance(), {}, 'network error');
    f.setModelList(() => new Response('not json', { status: 200, headers: { 'content-type': 'application/json' } }));
    assert.deepEqual(await f.control.reasoningByInstance(), {}, 'invalid JSON');
    f.setModelList((url, options) => new Promise((resolve, reject) => {
      options.signal.addEventListener('abort', () => reject(options.signal.reason), { once: true });
    }));
    const started = Date.now();
    assert.deepEqual(await f.control.reasoningByInstance(), {}, 'timeout');
    assert.ok(Date.now() - started >= 1500, 'the model list fetch times out after about two seconds');
  } finally { await f.cleanup(); }
});

test('two ready instances: one failed model list does not hide the other reasoning metadata (#7539)', async () => {
  const f = await loadedFixture([{ model: 'iq2_xs', gpus: [0] }, { model: 'iq3_s', gpus: [1] }]);
  try {
    const [good, bad] = f.control.state().instances.filter(i => i.status === 'ready');
    let calls = 0;
    f.setModelList(url => {
      calls++;
      if (!url.includes(`:${good.port}/`)) throw new Error('offline');
      return reasoningPayload({ id: good.apiModelId, efforts: ['low', 'high'], defaultEffort: 'high', parameters: ['reasoning_effort', 'tools'] });
    });
    const reasoning = await f.control.reasoningByInstance();
    assert.equal(calls, 2, 'both ready engines were asked');
    assert.deepEqual(Object.keys(reasoning), [good.id]);
    assert.deepEqual(reasoning[good.id].efforts, ['low', 'high']);
    assert.equal(reasoning[bad.id], undefined);
    const rows = nativeModelEntries(f.control.state().instances, reasoning);
    const goodRows = rows.filter(r => r.meta.instanceId === good.id);
    const badRows = rows.filter(r => r.meta.instanceId === bad.id);
    assert.ok(goodRows.length > 1, 'canonical and alias rows for the good model');
    for (const row of goodRows) assert.deepEqual(row.supported_parameters, ['reasoning_effort', 'tools']);
    for (const row of badRows) assert.equal('reasoning' in row, false);
  } finally { await f.cleanup(); }
});

test('a non-ready instance is not asked for reasoning metadata (#7539)', async () => {
  const f = nativeFixture();
  try {
    await f.control.refresh(true);
    f.setHealthWait(true);
    const jobId = f.control.operation('load', { model: 'iq2_xs', gpus: [0] }).id;
    for (let i = 0; i < 200 && f.control.state().instances[0]?.status !== 'loading'; i++) await new Promise(r => setTimeout(r, 10));
    assert.equal(f.control.state().instances[0]?.status, 'loading');
    let calls = 0;
    f.setModelList(() => { calls++; return reasoningPayload(); });
    assert.deepEqual(await f.control.reasoningByInstance(), {});
    assert.equal(calls, 0, 'the loading instance was skipped');
    f.releaseHealth();
    const done = await finishJob(f.control, jobId);
    assert.equal(done.state, 'done', done.error);
  } finally { await f.cleanup(); }
});

const HOST = fileURLToPath(new URL('../server/index.mjs', import.meta.url));
const sleep = ms => new Promise(resolve => setTimeout(resolve, ms));
const freePort = () => new Promise(resolve => {
  const probe = createServer();
  probe.listen(0, '127.0.0.1', () => { const port = probe.address().port; probe.close(() => resolve(port)); });
});

/** A source-checkout native repo whose "Python" is this Node runtime, so a real host process can load one fake engine. */
function fakeNativeRepo(root) {
  const repo = join(root, 'repo');
  for (const path of ['tools', 'serve', '.venv/Scripts', '.venv/bin']) mkdirSync(join(repo, path), { recursive: true });
  const python = join(repo, '.venv', process.platform === 'win32' ? 'Scripts' : 'bin', process.platform === 'win32' ? 'python.exe' : 'python');
  try { linkSync(process.execPath, python); } catch { copyFileSync(process.execPath, python); }
  writeFileSync(join(repo, 'setup.py'), '# fixture\n');
  const catalog = {
    families: [{ family: 'qwen', title: 'Qwen3.8-Flash-Next', about: 'Native fixture', images: true, sizes: [
      { id: 'iq2_xs', model: 'IQ2_XS', download_gb: 68, ram_needed_gb: 48, about: 'Compact', on_this_pc: 'fits', installed: true },
    ] }],
    contexts: [32768, 131072],
    recommendation: { family: 'qwen', model: 'IQ2_XS', context: 32768 },
  };
  const hardware = JSON.parse(ROOMY_HOST);
  const installed = {
    models: [{ model: 'iq2_xs', config: 'strata-iq2_xs.json', model_name: 'Qwen iq2_xs', context: 32768, images: 'off', ready: true, kv: 'int8' }],
    data_folder: join(root, 'Strata-data'),
    engine: { version: 'v0.1.40' },
  };
  writeFileSync(join(repo, 'strata-iq2_xs.json'), JSON.stringify({
    model: 'iq2_xs', gpu: 0, args: ['--max-context', '32768'],
    env: { PATH: '/native/bin', STRATA_TOKEN: 'private' }, vision: { gpu: 0 }, aliases: ['chat'],
  }));
  const mcp = `const readline = require('node:readline');
const catalog = ${JSON.stringify(catalog)};
const installed = ${JSON.stringify(installed)};
const hardware = ${JSON.stringify(hardware)};
const send = message => process.stdout.write(JSON.stringify(message) + '\\n');
readline.createInterface({ input: process.stdin }).on('line', line => {
  let message; try { message = JSON.parse(line); } catch { return; }
  if (!('id' in message)) return;
  let result;
  if (message.method === 'initialize') result = { protocolVersion: '2024-11-05' };
  else if (message.method === 'tools/list') result = { tools: [{ name: 'strata_models' }, { name: 'strata_status' }] };
  else if (message.method === 'tools/call') {
    if (message.params?.name === 'strata_models') result = { structuredContent: catalog };
    else if (message.params?.name === 'strata_status') result = { structuredContent: { installed, hardware, running: [], summary: 'Fixture installation', engine: { version: 'v0.1.40', source: 'local' } } };
    else result = { structuredContent: { summary: 'ok' } };
  }
  send({ jsonrpc: '2.0', id: message.id, result });
});`;
  const engine = `/* ${NATIVE_FIELDS.map(f => f.id).join(' ')} /v1/responses */
const http = require('node:http');
const fs = require('node:fs');
const args = process.argv.slice(2);
const option = flag => { const i = args.indexOf(flag); return i >= 0 ? args[i + 1] : null; };
const cfg = JSON.parse(fs.readFileSync(option('--config'), 'utf8'));
const port = Number(option('--port'));
const efforts = ['none', 'low', 'high'];
const models = () => ({ object: 'list', data: [{
  id: cfg.model, object: 'model', context_length: 32768, supports_reasoning: true,
  capabilities: { reasoning: true, reasoning_efforts: efforts },
  supported_parameters: ['reasoning_effort', 'tools'],
  meta: { n_ctx: 32768, llamaswap: { reasoning: { supported: true, efforts, default: 'high' } } },
}] });
const server = http.createServer((req, res) => {
  const path = new URL(req.url, 'http://fixture').pathname;
  const send = body => { res.writeHead(200, { 'content-type': 'application/json' }); res.end(JSON.stringify(body)); };
  if (path === '/health') return send({ status: 'ok' });
  if (path === '/metrics') return send({ engine: { max_context: 32768 }, live: { state: 'idle' }, requests: [], totals: { requests: 0 } });
  if (path === '/mcp') return send({ tools: 0, servers: [] });
  if (path === '/v1/models') return send(models());
  res.writeHead(404); res.end();
});
server.listen(port, '127.0.0.1');
process.on('SIGTERM', () => server.close(() => process.exit(0)));
process.on('SIGINT', () => server.close(() => process.exit(0)));`;
  writeFileSync(join(repo, 'tools/strata_mcp.py'), mcp);
  writeFileSync(join(repo, 'serve/server.py'), engine);
  return repo;
}

test('the real host GET /v1/models serves reasoning metadata from the loaded engine (#7539)', { timeout: 60_000 }, async t => {
  const home = mkdtempSync(join(tmpdir(), 'strata-native-reasoning-host-'));
  const repo = fakeNativeRepo(home);
  const workspace = join(home, 'workspace');
  mkdirSync(workspace, { recursive: true });
  const port = await freePort();
  const env = {
    ...process.env,
    STRATA_HOME: home, STRATA_MODELS_DIR: join(home, 'models'), STRATA_WORKSPACE: workspace,
    STRATA_PORT: String(port), STRATA_SHARE_PORT: String(await freePort()), STRATA_TUNNEL_PORT: String(await freePort()),
    STRATA_BIND: '127.0.0.1', STRATA_REAL_ENGINE: '0', STRATA_TEST_HARDWARE: ROOMY_HOST,
    STRATA_NATIVE_REPO: repo, STRATA_CONTROL_DIR: join(home, 'no-control'), STRATA_HARNESS_DIR: join(home, 'no-harness'),
    STRATA_COMPONENTS_DIR: join(home, 'components'), STRATA_SETTINGS_FILE: join(home, 'app-settings.json'),
    STRATA_AGENT: 'off', STRATA_NO_ACQUIRE: '1',
    LOCALAPPDATA: join(home, 'Local'), APPDATA: join(home, 'Roaming'),
    USERPROFILE: home, HOME: home, TEMP: home, TMP: home,
    XDG_DATA_HOME: join(home, 'xdg-data'), XDG_STATE_HOME: join(home, 'xdg-state'), XDG_CONFIG_HOME: join(home, 'xdg-config'),
  };
  const child = spawn(process.execPath, [HOST], { env, stdio: ['ignore', 'pipe', 'pipe'], windowsHide: true });
  let log = '';
  child.stdout.on('data', chunk => { log += chunk; });
  child.stderr.on('data', chunk => { log += chunk; });
  t.after(async () => {
    if (child.exitCode === null) {
      if (process.platform === 'win32') spawnSync('taskkill', ['/PID', String(child.pid), '/T', '/F'], { windowsHide: true });
      else child.kill('SIGTERM');
      await new Promise(resolve => child.once('exit', resolve));
    }
    try { rmSync(home, { recursive: true, force: true, maxRetries: 3 }); } catch { /* best effort */ }
  });
  const base = `http://127.0.0.1:${port}`;
  for (let i = 0; i < 200; i++) {
    try { if ((await fetch(`${base}/api/health`)).ok) break; } catch { /* not up yet */ }
    if (child.exitCode !== null) throw new Error(`host exited early: ${log.slice(-1000)}`);
    await sleep(100);
  }
  let nativeState = null;
  for (let i = 0; i < 100; i++) {
    nativeState = await (await fetch(`${base}/api/native?refresh=1`)).json();
    if (nativeState.available && nativeState.installed?.models?.length) break;
    await sleep(100);
  }
  assert.equal(nativeState?.available, true, `native fixture connected: ${nativeState?.error ?? ''}\n${log.slice(-1500)}`);
  const started = await fetch(`${base}/api/native/operations`, {
    method: 'POST', headers: { 'content-type': 'application/json' },
    body: JSON.stringify({ kind: 'load', args: { model: 'iq2_xs', gpus: [0] } }),
  });
  const startedBody = await started.text();
  assert.equal(started.status, 202, startedBody);
  const job = JSON.parse(startedBody);
  let done = null;
  for (let i = 0; i < 300; i++) {
    const state = await (await fetch(`${base}/api/native`)).json();
    const found = state.jobs.find(item => item.id === job.id);
    if (found && found.state !== 'running') { done = found; break; }
    await sleep(100);
  }
  assert.equal(done?.state, 'done', `${done?.error ?? 'load timed out'}\n${log.slice(-1500)}`);
  const response = await fetch(`${base}/v1/models`);
  assert.equal(response.status, 200);
  const list = await response.json();
  const canonical = list.data.find(row => row.id === 'iq2_xs');
  const alias = list.data.find(row => row.id === 'chat');
  assert.ok(canonical, 'the canonical row is listed');
  assert.ok(alias, 'the configured alias row is listed');
  for (const row of [canonical, alias]) {
    assert.equal(row.supports_reasoning, true);
    assert.deepEqual(row.capabilities, { reasoning: true, reasoning_efforts: ['none', 'low', 'high'] });
    assert.deepEqual(row.supported_parameters, ['reasoning_effort', 'tools']);
    assert.deepEqual(row.reasoning, { supported_efforts: ['none', 'low', 'high'], default_effort: 'high' });
    assert.deepEqual(row.meta.llamaswap.reasoning, { supported: true, efforts: ['none', 'low', 'high'], default: 'high' });
  }
});
