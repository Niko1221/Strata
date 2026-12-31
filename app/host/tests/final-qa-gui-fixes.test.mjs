/**
 * Final Deep-QA 2 (FINAL-QA-2-GUI-CHAT.md) regression suite:
 * - P1-1: Hy4.1-Flash GGUF 'low' reasoning effort preserved through Agent LLM proxy (shapeTargetMeta -> shapeBody),
 *         run-config-check.mjs HY41_REASONING, and hy4.mjs HY41_EFFORTS + Xylolabs/GSQ-RCO models.
 * - P1-2: ComposerControls.tsx exposes hy41Efforts = ['Off', 'Low', 'High', 'Max'] for arch === 'hy4-flash'.
 * - P1-3: Hy4.1-Flash GGUF Vision fetch via control.picturesFetch, --vision-shard + hy4_vision persistence,
 *         and picturesOnly never falsely reporting success on failure/missing file.
 * - P1-4 / P2-1 / P2-5: Cross-chat isolation in summarizeAndContinue(), retryLast() branch path, /time-skip across
 *         unloaded await, and Chat.tsx steer attachment cleanup & draft restore hygiene.
 * - P2-3 / P2-4 / P2-6: local-models 'hy_v4_flash', macOS windowDrawing hide + windowDrawingFallback note,
 *         and visualBrowser.isSessionActive covering standalone visual & woken turns.
 */
import './helpers/isolate-profile.mjs';
import test from 'node:test';
import assert from 'node:assert/strict';
import http from 'node:http';
import { EventEmitter } from 'node:events';
import { existsSync, mkdirSync, mkdtempSync, readFileSync, realpathSync, rmSync, writeFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { build } from 'esbuild';
import { buildProfile } from '../server/agent/profile.mjs';
import { createLlmProxy, shapeBody } from '../server/agent/llm-shape.mjs';
import { checkRunConfig } from '../server/run-config-check.mjs';
import { HY41_EFFORTS, HY4_GGUF_MODELS, hy4NormalizeEffort, hy4VisionMode, hy4VisionShard, isHy4GgufModel } from '../server/hy4.mjs';
import { createNativeControl } from '../server/native-control.mjs';

const here = p => fileURLToPath(new URL(p, import.meta.url));
const root = here('..');
const read = p => readFileSync(join(root, p), 'utf8');

test('P1-1: buildProfile + createLlmProxy preserve Hy4.1-Flash GGUF low effort for hy4-flash-* and custom model IDs', async t => {
  const seen = [];
  const upstream = http.createServer((req, res) => {
    let raw = '';
    req.on('data', c => { raw += c; });
    req.on('end', () => {
      seen.push(JSON.parse(raw));
      res.writeHead(200, { 'content-type': 'application/json' });
      res.end(JSON.stringify({ choices: [{ message: { role: 'assistant', content: 'ok' } }] }));
    });
  });
  await new Promise(r => upstream.listen(0, '127.0.0.1', r));
  const upstreamBase = `http://127.0.0.1:${upstream.address().port}/v1`;

  const profile = buildProfile({
    local: [
      { id: 'hy41', modelId: 'hy4-flash-iq2_ch', arch: 'hy4-flash', baseUrl: upstreamBase, context: 131072 },
      { id: 'hy41-custom', modelId: 'my-custom-tune', arch: 'hy4-flash', baseUrl: upstreamBase, context: 131072 },
      { id: 'hy40', modelId: 'hy4-flash-sq-64', arch: 'hy4flash', baseUrl: upstreamBase, context: 131072 },
    ],
    connections: [],
    proxyBase: 'http://127.0.0.1:1/api/internal/agent-llm',
  });

  // shapeTargets stays backward-compatible strings; shapeTargetMeta carries { hy4, hy41 }.
  assert.equal(profile.shapeTargets['strata-local~s0'], upstreamBase);
  assert.deepEqual(profile.shapeTargetMeta['strata-local~s0'], { hy4: true, hy41: true });
  assert.deepEqual(profile.shapeTargetMeta['strata-local-hy41-custom~s0'], { hy4: true, hy41: true });
  assert.deepEqual(profile.shapeTargetMeta['strata-local-hy40~s0'], { hy4: true, hy41: false });

  const targetOf = key => {
    const base = profile.shapeTargets[key] ?? null;
    if (!base) return null;
    const meta = profile.shapeTargetMeta[key];
    return meta ? { baseUrl: base, ...meta } : base;
  };
  const proxy = createLlmProxy({ targetOf, samplingNow: () => null });
  const front = http.createServer((req, res) => {
    const m = /^\/api\/internal\/agent-llm\/([^/]+)(\/.*)$/.exec(req.url);
    proxy(req, res, m[1], m[2]);
  });
  await new Promise(r => front.listen(0, '127.0.0.1', r));
  t.after(() => { front.close(); upstream.close(); });

  const post = (key, payload) => new Promise((resFn, rejFn) => {
    const r = http.request({
      host: '127.0.0.1', port: front.address().port,
      path: `/api/internal/agent-llm/${key}/v1/chat/completions`,
      method: 'POST', headers: { 'content-type': 'application/json' },
    }, resp => {
      let body = ''; resp.on('data', c => { body += c; }); resp.on('end', () => resFn({ status: resp.statusCode, body }));
    });
    r.on('error', rejFn);
    r.end(JSON.stringify(payload));
  });

  // Real Hy4.1-Flash GGUF apiModelId ('hy4-flash-iq2_ch'): 'low' must NOT be clamped to 'high'!
  await post('strata-local~s0', {
    model: 'hy4-flash-iq2_ch',
    reasoning_effort: 'low',
    chat_template_kwargs: { enable_thinking: true, reasoning_effort: 'low' },
    tools: [{ type: 'function', function: { name: 'read' } }],
    messages: [{ role: 'system', content: 'sys' }, { role: 'user', content: 'hi' }],
  });
  assert.equal(seen[0].reasoning_effort, 'low');
  assert.equal(seen[0].chat_template_kwargs.reasoning_effort, 'low');
  assert.equal(seen[0].strata_prefix, undefined);

  // Custom-named Hy4.1-Flash GGUF: 'low' preserved, 'xhigh' clamped to 'max', no strata_prefix.
  await post('strata-local-hy41-custom~s0', {
    model: 'my-custom-tune',
    reasoning_effort: 'low',
    chat_template_kwargs: { enable_thinking: true, reasoning_effort: 'xhigh' },
    tools: [{ type: 'function', function: { name: 'read' } }],
    messages: [{ role: 'system', content: 'sys' }, { role: 'user', content: 'hi' }],
  });
  assert.equal(seen[1].reasoning_effort, 'low');
  assert.equal(seen[1].chat_template_kwargs.reasoning_effort, 'max');
  assert.equal(seen[1].strata_prefix, undefined);

  // Legacy Hy4.0 .strata: 'low' still clamps to 'high'.
  await post('strata-local-hy40~s0', {
    model: 'hy4-flash-sq-64',
    reasoning_effort: 'low',
    chat_template_kwargs: { enable_thinking: true, reasoning_effort: 'low' },
    messages: [{ role: 'user', content: 'hi' }],
  });
  assert.equal(seen[2].reasoning_effort, 'high');
  assert.equal(seen[2].chat_template_kwargs.reasoning_effort, 'high');

  // Direct shapeBody call with { hy41: true }
  const direct = shapeBody({ model: 'hy4-flash-iq2_ch', reasoning_effort: 'low', messages: [] }, { hy41: true });
  assert.equal(direct.reasoning_effort, 'low');
});

test('P1-1 / P2-2 / P2-3: run-config-check accepts low for Hy4.1 GGUF (not legacy Hy4.0), and hy4.mjs covers all builds & efforts', () => {
  const gguf = {
    exe: 'component:strata-engine', arch: 'hy4-flash', model_name: 'hy4-flash-iq2_ch',
    reasoning_effort: 'low', args: ['--native', 'Hy4.1-flash-IQ2_CH-00001-of-00002.gguf'],
  };
  assert.equal(checkRunConfig(JSON.stringify(gguf)).ok, true);

  const legacy = {
    exe: 'component:strata-hy4', arch: 'hy4flash', model_name: 'hy4-flash-sq-64',
    reasoning_effort: 'low', args: ['--native', 'Hy4-Flash-SQ-64.strata'],
  };
  assert.equal(checkRunConfig(JSON.stringify(legacy)).ok, false, 'legacy Hy4.0 .strata keeps 3-level effort check');

  assert.deepEqual(HY41_EFFORTS, ['no_think', 'low', 'high', 'max']);
  assert.equal(hy4NormalizeEffort('low'), 'low');
  assert.equal(hy4NormalizeEffort('max'), 'max');
  assert.equal(hy4NormalizeEffort('off'), 'no_think');
  for (const m of ['GSQ-RCO-IQ2_XXS', 'GSQ-RCO-IQ2_S', 'GSQ-RCO-Q2_K_XL', 'GSQ-RCO-Q3_K_S', 'IQ2_M', 'IQ3_XXS', 'IQ3_S', 'IQ4_XS']) {
    assert.ok(HY4_GGUF_MODELS.includes(m), `HY4_GGUF_MODELS includes ${m}`);
    assert.equal(isHy4GgufModel(m), true, `isHy4GgufModel(${m})`);
  }
  for (const alias of ['GSQ-RCO-2.25', 'GSQ-RCO-2.75', 'GSQ-RCO-3.0', 'GSQ-RCO-3.5', 'GSQ-RCO-Q3_K_XXS', 'GSQ-RCO-Q3_K']) {
    assert.equal(isHy4GgufModel(alias), true, `isHy4GgufModel alias ${alias}`);
  }

  // P2-3: local-models accepts hy_v4_flash, NativeSettings matches hy4.1-flash
  const localModels = read('server/local-models.mjs');
  assert.match(localModels, /'hy_v4_flash'/);
  assert.equal((localModels.match(/'hy_v4_flash'/g) ?? []).length, 2, 'hy_v4_flash in both ARCHITECTURES and ENGINE_ARCHITECTURES');
  assert.match(read('src/components/NativeSettings.tsx'), /\/\^hy4\(\?:\\\.1\)\?-flash\/i\.test\(model\)/);
});

test('P1-2: ComposerControls exposes Low effort for Hy4.1-Flash GGUF (arch hy4-flash) without changing legacy hy4flash', () => {
  const src = read('src/components/ComposerControls.tsx');
  assert.match(src, /const hy41Efforts = \['Off', 'Low', 'High', 'Max'\];/);
  assert.match(src, /const isHy41Active = \(!remoteModel && !!nativeModel && \(nativeModel\.arch === 'hy4-flash'/);
  assert.match(src, /const isHy4Active = !isHy41Active &&/);
  assert.match(src, /isHy41Active \? hy41Efforts : isHy4Active \? hy4Efforts/);
  assert.match(src, /isHy41Active \? 'High'/);
});

test('P1-3: Hy4.1-Flash GGUF Vision fetch writes --vision-shard + hy4_vision and picturesOnly never falsely succeeds', async () => {
  const scratch = mkdtempSync(join(realpathSync(tmpdir()), 'strata-hy41-vis-'));
  const install = join(scratch, 'install');
  const data = join(scratch, 'host-data');
  const modelDir = join(scratch, 'data', 'models', 'hy4-flash');
  for (const d of [install, data, modelDir]) mkdirSync(d, { recursive: true });
  const prevInstall = process.env.STRATA_INSTALL_DIR;
  process.env.STRATA_INSTALL_DIR = install;

  const trunkFile = join(modelDir, 'Hy4.1-flash-IQ2_CH-00001-of-00002.gguf');
  const mmprojFile = join(modelDir, 'mmproj-Hy4.1-flash-bf16.gguf');
  writeFileSync(trunkFile, 'gguf');
  const configPath = join(install, 'strata-hy4-flash-iq2_ch.json');
  const writeBaseConfig = () => writeFileSync(configPath, JSON.stringify({
    exe: 'component:strata-engine',
    arch: 'hy4-flash',
    model_name: 'hy4-flash-iq2_ch',
    hy4_gguf_build: 'IQ2_CH',
    port: 8095,
    tokenizer: join(scratch, 'tok'),
    args: ['--native', trunkFile, '--context', '131072'],
    args_written: ['--native', trunkFile, '--context', '131072'],
  }));
  writeBaseConfig();

  let fetchMode = 'ok';
  const fetchCalls = [];
  const savedConfigs = [];
  const control = {
    control: { dir: join(scratch, 'control'), python: 'python' },
    version: '0.2.44',
    async installedModels() {
      return {
        install_dir: install,
        models: [{
          id: 'hy4-flash-iq2_ch', name: 'hy4-flash-iq2_ch', source_config: configPath,
          context_tokens: 131072, backend: 'cuda', component_status: 'present', missing: [], issue_codes: [],
        }],
      };
    },
    async engine() {
      return {
        usable: true, backend: 'cuda', components_dir: join(scratch, 'c'),
        engine: { version: '0.1.96', platform: 'win-x64', backend: 'cuda', exe: join(scratch, 'engine', 'strata.exe'), root: join(scratch, 'engine') },
        shapes: [{ component: 'strata-hy4', version: '0.1.64' }],
      };
    },
    async saveProfile(_name, path) { savedConfigs.push(JSON.parse(readFileSync(path, 'utf8'))); return {}; },
    async start() { return { ok: true, state: 'ready' }; },
    async stop() { return { ok: true }; },
    async picturesFetch(opts) {
      fetchCalls.push(opts);
      if (fetchMode === 'fail') throw Object.assign(new Error('offline'), { code: 'offline' });
      if (fetchMode === 'empty') return { ok: true, mmproj: null, vision: null, fetched: false, note: '' };
      writeFileSync(mmprojFile, 'mmproj-bytes');
      return { ok: true, event: 'result', mmproj: mmprojFile, vision: null, fetched: true, note: '', family: 'hy4-flash' };
    },
  };
  const catalog = {
    families: [{
      family: 'hy4-flash', title: 'Tencent Hy4.1-Flash', about: 'x', images: true,
      sizes: [{ id: 'hy4-flash-iq2_ch', model: 'IQ2_CH', format: 'gguf', download_gb: 60, ram_needed_gb: 64, experts_gb: 41.4, on_this_pc: 'fits', installed: true, images: true }],
    }],
    contexts: [131072], recommendation: { family: 'hy4-flash', model: 'IQ2_CH', context: 131072 }, context_note: '',
  };
  const spawnProcess = () => {
    const child = new EventEmitter();
    child.stdout = new EventEmitter();
    child.stderr = new EventEmitter();
    child.exitCode = null;
    child.kill = () => { child.exitCode = 0; queueMicrotask(() => child.emit('exit', 0)); return true; };
    child.stdin = {
      write(line) {
        const msg = JSON.parse(line);
        if (!msg.id) return;
        let result = {};
        if (msg.method === 'initialize') result = { protocolVersion: '2024-11-05' };
        else if (msg.method === 'tools/list') result = { tools: ['strata_models', 'strata_status'].map(name => ({ name })) };
        else if (msg.params?.name === 'strata_models') result = { structuredContent: catalog };
        else if (msg.params?.name === 'strata_status') result = {
          structuredContent: {
            hardware: { ram_gb: 64, cpu: { cores: 16 }, engine_vendor: 'nvidia', gpus: [{ index: 0, name: 'RTX 5080', vram_gb: 16, usable: true, vendor: 'nvidia' }] },
            engine: { version: '0.1.96', shapes: [{ component: 'strata-hy4', version: '0.1.64' }] },
            summary: 'ok',
          },
        };
        queueMicrotask(() => child.stdout.emit('data', Buffer.from(JSON.stringify({ jsonrpc: '2.0', id: msg.id, result }) + '\n')));
      },
    };
    return child;
  };
  const native = createNativeControl({
    control, directory: data, spawnProcess,
    fetcher: async () => Response.json({ status: 'ok' }),
    requests: () => [], modelsDirectory: () => join(scratch, 'data'),
  });
  const finish = async id => {
    for (let i = 0; i < 400; i++) {
      const j = native.state().jobs.find(x => x.id === id);
      if (j && j.state !== 'running') return j;
      await new Promise(r => setTimeout(r, 10));
    }
    throw new Error('job timeout');
  };

  try {
    await native.refresh(true);

    // 1. Failure in picturesFetch must make picturesOnly fail (NEVER falsely report 'The picture files are ready.').
    fetchMode = 'fail';
    const jFail = await finish(native.operation('pictures', { model: 'hy4-flash-iq2_ch', vision: 'yes' }).id);
    assert.equal(jFail.state, 'error');
    assert.notEqual(jFail.summary, 'The picture files are ready.');

    // 2. Empty mmproj result must also fail (never falsely claim ready).
    fetchMode = 'empty';
    const jEmpty = await finish(native.operation('pictures', { model: 'hy4-flash-iq2_ch', vision: 'yes' }).id);
    assert.equal(jEmpty.state, 'error');

    // 3. Successful picturesOnly fetches mmproj via family 'hy4-flash', writes --vision-shard + hy4_vision (NOT --vision).
    fetchMode = 'ok';
    const jOk = await finish(native.operation('pictures', { model: 'hy4-flash-iq2_ch', vision: 'yes' }).id);
    assert.equal(jOk.state, 'done', jOk.error);
    assert.equal(jOk.summary, 'The picture files are ready.');
    assert.equal(fetchCalls.at(-1).family, 'hy4-flash');
    assert.ok(existsSync(mmprojFile));
    const persisted = JSON.parse(readFileSync(configPath, 'utf8'));
    assert.equal(hy4VisionShard(persisted), mmprojFile);
    assert.equal(persisted.hy4_vision, mmprojFile);
    assert.ok(persisted.args.includes('--vision-shard'), 'writes --vision-shard');
    assert.ok(!persisted.args.includes('--vision'), 'never writes legacy --vision');

    // 4. Load with missing mmproj and vision: 'cpu' fetches, writes --vision-shard + --vision-mode cpu, sets vision: true,
    //    and keeps main strata-engine version (not legacy strata-hy4 0.1.64).
    rmSync(mmprojFile, { force: true });
    writeBaseConfig();
    //    A plain load never downloads: without the file it starts without pictures. "Prepare and load" is the one that fetches.
    const fetchesBefore = fetchCalls.length;
    const jPlain = await finish(native.operation('load', { model: 'hy4-flash-iq2_ch', vision: 'cpu' }).id);
    assert.equal(fetchCalls.length, fetchesBefore, jPlain.summary);
    for (const i of native.state().instances) await native.unload?.(i.id);
    const jLoad = await finish(native.operation('prepare-load', { model: 'hy4-flash-iq2_ch', vision: 'cpu' }).id);
    assert.equal(jLoad.state, 'done', jLoad.error);
    const loadedCfg = JSON.parse(readFileSync(configPath, 'utf8'));
    assert.equal(hy4VisionShard(loadedCfg), mmprojFile);
    assert.equal(hy4VisionMode(loadedCfg), 'cpu');
    assert.equal(loadedCfg.hy4_vision, mmprojFile);
    assert.equal(loadedCfg.vision_mode, 'cpu');
    const inst = native.state().instances[0];
    assert.equal(inst.vision, true);
    assert.equal(inst.arch, 'hy4-flash');
    assert.equal(inst.engineVersion, '0.1.96', 'Hy4.1 GGUF uses main strata-engine version, not legacy strata-hy4');
  } finally {
    await native.close();
    if (prevInstall === undefined) delete process.env.STRATA_INSTALL_DIR; else process.env.STRATA_INSTALL_DIR = prevInstall;
    rmSync(scratch, { recursive: true, force: true });
  }
});

let storeLoads = 0;
async function loadStoreHarness({ onStream, onBranch, hostChats = {} } = {}) {
  const storage = new Map();
  const makeStorage = () => ({
    getItem: k => storage.get(k) ?? null,
    setItem: (k, v) => storage.set(k, String(v)),
    removeItem: k => storage.delete(k),
  });
  globalThis.localStorage = makeStorage();
  globalThis.sessionStorage = makeStorage();
  globalThis.window = {
    location: { hash: '', origin: 'http://127.0.0.1:47831', pathname: '/', search: '' },
    matchMedia: () => ({ matches: false, addEventListener() {}, removeEventListener() {} }),
    addEventListener() {}, removeEventListener() {},
    document: { hidden: false, hasFocus: () => true },
    setTimeout, clearTimeout,
  };
  globalThis.document = {
    documentElement: { dataset: {}, style: { setProperty() {} }, lang: 'en', dir: 'ltr' },
    title: 'Strata', hidden: false, hasFocus: () => true,
  };

  const host = { streams: [], timeSkips: [], branches: [], onStream, onBranch, hostChats };
  globalThis.__qa2Host = host;
  const prevFetch = globalThis.fetch;
  globalThis.fetch = async (url, init) => {
    const u = String(url);
    const reply = (status, body) => new Response(JSON.stringify(body), { status, headers: { 'content-type': 'application/json' } });
    if (u === '/api/chats') {
      return reply(200, {
        chats: Object.entries(host.hostChats).map(([id, v]) => ({
          id, rev: v.rev ?? 1, bytes: v.bytes ?? 1000, updatedAt: v.session.updatedAt,
          title: v.session.title, defaultTitle: false, archived: false, archivedAt: null,
          pinned: false, workspace: v.session.workspace ?? '', workspaceId: v.session.workspaceId ?? null,
          lastReadAt: null, messageCount: v.session.messages.length,
        })),
      });
    }
    if (u.startsWith('/api/chats/')) {
      const id = decodeURIComponent(u.slice('/api/chats/'.length));
      if (!init?.method || init.method === 'GET') {
        const entry = host.hostChats[id];
        if (!entry) return reply(404, { error: 'not found' });
        await new Promise(r => setTimeout(r, 15));
        return reply(200, { id, rev: entry.rev ?? 1, session: entry.session });
      }
    }
    return reply(200, { ok: true });
  };

  const mockClient = {
    name: 'mock-client',
    setup(b) {
      b.onResolve({ filter: /\/client$/ }, () => ({ path: 'client-mock', namespace: 'mock' }));
      b.onLoad({ filter: /.*/, namespace: 'mock' }, () => ({
        loader: 'js',
        contents: `
          const h = () => globalThis.__qa2Host;
          export class ApiError extends Error { constructor(m, status = 500) { super(m); this.status = status; } }
          export const api = {
            get: async path => {
              if (path.startsWith('/api/chat/folder')) return { folder: { path: 'C:/proj', name: 'proj', exists: true } };
              if (path === '/api/model-providers') return { catalog: [], connections: [{ id: 'c1', name: 'Test', models: [{ id: 'm1', name: 'M' }] }] };
              throw new ApiError('offline', 503);
            },
            post: async (path, body) => {
              if (path === '/api/chat/folder') {
                h().branches.push(body);
                if (h().onBranch) await h().onBranch(body);
                return { folder: { path: body.path, name: 'proj', exists: true } };
              }
              if (path === '/api/timeskip/start') {
                h().timeSkips.push(body);
                return { run: { id: 'ts-job-1', phase: 'done', attempts: [], checkpoints: [], selectedCheckpoint: null, decision: null, needsUserReview: false, error: null } };
              }
              return { ok: true };
            },
            put: async () => ({}),
            patch: async () => ({}),
            del: async () => ({}),
          };
          export function onEvent() { return () => {}; }
          export async function streamPost(path, body, onFrame) {
            h().streams.push(body);
            onFrame({ type: 'start', model: 'm', contextMax: 8192, requestId: 'r' + h().streams.length });
            if (h().onStream) await h().onStream(body);
            onFrame({ type: 'delta', text: 'ok' });
            onFrame({ type: 'done', tokensIn: 5, tokensOut: 2, durationMs: 10, usageSource: 'reported', ...(body.message === '/compact' ? { compacted: true } : {}) });
          }
        `,
      }));
    },
  };

  const out = await build({
    entryPoints: [join(root, 'src/lib/store.ts')],
    bundle: true, format: 'esm', platform: 'node', write: false, logLevel: 'silent',
    alias: { react: join(root, 'tests/helpers/react-stub.mjs') },
    loader: { '.json': 'json' },
    plugins: [mockClient],
  });
  const store = await import(`data:text/javascript;base64,${Buffer.from(`${out.outputFiles[0].text}\n/* qa2-${++storeLoads} */\n`).toString('base64')}`);
  return { store, host, restore: () => { globalThis.fetch = prevFetch; } };
}

test('P1-4: summarizeAndContinue pins both /compact and follow-up to Chat A even if user switches to Chat B mid-compact', async () => {
  let switchToB = () => {};
  const { store, host, restore } = await loadStoreHarness({
    onStream: async body => {
      if (body.message === '/compact') {
        await new Promise(r => setTimeout(r, 15));
        switchToB();
      }
    },
  });
  try {
    const chatA = store.newSession();
    chatA.messages.push(
      { id: 'u1', role: 'user', content: 'Huge question', at: '2026-12-26T10:00:00Z' },
      { id: 'a1', role: 'assistant', content: '', error: 'Window exceeded', errorCode: 'CONTEXT_WINDOW_EXCEEDED', at: '2026-12-26T10:00:01Z' },
    );
    const chatB = store.newSession();
    store.selectSession(chatA.id);
    switchToB = () => store.selectSession(chatB.id);

    await store.summarizeAndContinue();
    assert.equal(store.getState().activeSession, chatB.id, 'user switched to Chat B');
    assert.equal(host.streams.length, 2);
    assert.equal(host.streams[0].sessionId, chatA.id);
    assert.equal(host.streams[0].message, '/compact');
    assert.equal(host.streams[1].sessionId, chatA.id, 'follow-up prompt stays pinned to Chat A, never hijacks Chat B');
    assert.equal(host.streams[1].message, 'Please answer my last message now.');
  } finally {
    restore();
  }
});

test('P1-4: retryLast branch path pins retried prompt to branchId even if user switches to Chat B while folder copies', async () => {
  let switchToB = () => {};
  const { store, host, restore } = await loadStoreHarness({
    onBranch: async () => {
      await new Promise(r => setTimeout(r, 20));
      switchToB();
    },
  });
  try {
    const chatA = store.newSession();
    chatA.messages.push(
      { id: 'u1', role: 'user', content: 'Explain caches', at: '2026-12-26T10:00:00Z' },
      { id: 'a1', role: 'assistant', content: 'Old answer', at: '2026-12-26T10:00:01Z' },
    );
    const chatB = store.newSession();
    store.selectSession(chatA.id);
    switchToB = () => store.selectSession(chatB.id);

    await store.retryLast('a1');
    const branch = store.getState().sessions.find(s => s.sourceSessionId === chatA.id);
    assert.ok(branch, 'branch created');
    assert.equal(store.getState().activeSession, chatB.id, 'user switched to Chat B during folder copy');
    assert.equal(host.streams.length, 1);
    assert.equal(host.streams[0].sessionId, branch.id, 'retried prompt sent to branchId, NOT Chat B');
    assert.equal(host.streams[0].message, 'Explain caches');
  } finally {
    restore();
  }
});

test('P2-5: /time-skip stays pinned to target chat across unloaded ensureSessionLoaded await', async () => {
  const mkSession = (id, title, extra = {}) => ({
    id, title, defaultTitle: false, createdAt: '2026-12-26T10:00:00Z', updatedAt: '2026-12-26T10:00:00Z',
    workspace: 'C:/proj', tokensIn: 0, tokensOut: 0,
    messages: [{ id: `${id}-m1`, role: 'user', content: 'old', at: '2026-12-26T10:00:00Z' }],
    ...extra,
  });
  const { store, host, restore } = await loadStoreHarness({
    hostChats: {
      s_loaded: { rev: 1, bytes: 1_000, session: mkSession('s_loaded', 'Loaded') },
      s_unloaded: {
        rev: 2, bytes: 40_000_000,
        session: mkSession('s_unloaded', 'Unloaded', { preferences: { remoteModel: { connectionId: 'c1', modelId: 'm1' } } }),
      },
    },
  });
  try {
    await store.refreshModelProviders();
    await store.loadChatsFromHost();
    assert.equal(store.getState().sessions.find(s => s.id === 's_unloaded').unloaded, true);
    store.selectSession('s_unloaded');
    const pending = store.sendMessage('/time-skip polish readme', { sessionId: 's_unloaded' });
    // User switches away to s_loaded while s_unloaded is still loading from host
    store.selectSession('s_loaded');
    await pending;
    await new Promise(r => setTimeout(r, 20));
    const unloaded = store.getState().sessions.find(s => s.id === 's_unloaded');
    const loaded = store.getState().sessions.find(s => s.id === 's_loaded');
    assert.equal(unloaded.timeSkips?.length ?? 0, 1, 'time-skip attached to s_unloaded');
    assert.equal(loaded.timeSkips?.length ?? 0, 0, 's_loaded untouched');
    assert.equal(host.timeSkips.length, 1);
    assert.equal(host.timeSkips[0].sessionId, 's_unloaded', '/api/timeskip/start receives pinned s_unloaded');
    assert.equal(store.getState().activeSession, 's_loaded', 'user view not yanked away from s_loaded');
  } finally {
    restore();
  }
});

test('P2-1 / P2-4 / P2-6: Chat.tsx steer attachment & draft hygiene, macOS windowDrawing hide + fallback note, and visualBrowser.isSessionActive', async () => {
  // P2-1: a message sent while the assistant works never takes files along silently, and only the exact text that was sent is cleared,
  // in the chat it was written in, once it is saved
  const chatSrc = read('src/screens/Chat.tsx');
  assert.match(chatSrc, /if \(attachments\?\.length\) \{\s*pushToast\('info', tr\('Wait for the reply to finish before sending files\.'\)\);\s*return;/);
  assert.match(chatSrc, /composer\.revision\(\) === revision && composer\.getDraft\(\) === rawDraft : readSavedDraft\(actions\.key\) === rawDraft/);
  assert.match(chatSrc, /if \(!saved\.failed\.some\(f => f\.id === id\)\) acknowledge\(\);/);

  // P2-4: Settings.tsx hides Window drawing on macOS ('darwin'), WindowDrawingSetting shows fallback note
  const settingsSrc = read('src/screens/Settings.tsx');
  assert.match(settingsSrc, /shell\?\.desktop && shell\.platform !== 'darwin' \? \[\{ section: 'General', label: 'Window drawing'/);

  const out = await build({
    entryPoints: [resolve(root, 'src/components/ShellSettings.tsx')],
    bundle: true, write: false, platform: 'node', format: 'cjs', jsx: 'automatic',
    external: ['react', 'react-dom', 'react/jsx-runtime'],
    plugins: [{
      name: 'stubs',
      setup(b) {
        b.onResolve({ filter: /^(\.\/ui|\.\.\/lib\/client|\.\.\/lib\/store|\.\.\/lib\/attention|\.\.\/lib\/ime-keys)$/ }, a => ({ path: a.path, namespace: 'stub' }));
        b.onLoad({ filter: /.*/, namespace: 'stub' }, a => {
          if (a.path === './ui') return { loader: 'js', contents: `const R=require('react');exports.Btn=p=>R.createElement('button',null,p.children);exports.Select=p=>R.createElement('select',{'aria-label':p.ariaLabel,defaultValue:p.value},p.options.map(o=>R.createElement('option',{key:o.value,value:o.value},o.label)));` };
          return { loader: 'js', contents: `exports.api={get:async()=>({}),post:async()=>({})};exports.useStore=()=>false;exports.useImeKeys=()=>({events:{},owns:()=>false});exports.askNotificationPermission=async()=>{};exports.playDoneSound=()=>{};exports.setApprovalNotify=()=>{};exports.setAutoChatTitle=()=>{};exports.setAutoUpdateCheck=()=>{};exports.setDoneSound=()=>{};exports.setHideFailedTools=()=>{};exports.setNumberQuotes=()=>{};` };
        });
      },
    }],
  });
  const require = createRequire(resolve(root, 'package.json'));
  const mod = { exports: {} };
  new Function('module', 'exports', 'require', out.outputFiles[0].text)(mod, mod.exports, require);
  const React = require('react');
  const { renderToStaticMarkup } = require('react-dom/server');

  const htmlFallback = renderToStaticMarkup(React.createElement(mod.exports.WindowDrawingSetting, {
    shell: { desktop: true, tray: false, port: 47831, defaultPort: 47831, pinnedPort: null, minimizeToTray: false, windowDrawing: 'cpu', windowDrawingFallback: true, platform: 'linux', portNotice: null },
    save: async () => null,
  }));
  assert.match(htmlFallback, /Switched to processor drawing automatically after a display error/);

  const htmlNormal = renderToStaticMarkup(React.createElement(mod.exports.WindowDrawingSetting, {
    shell: { desktop: true, tray: false, port: 47831, defaultPort: 47831, pinnedPort: null, minimizeToTray: false, windowDrawing: 'auto', platform: 'win32', portNotice: null },
    save: async () => null,
  }));
  assert.doesNotMatch(htmlNormal, /Switched to processor drawing automatically/);

  // P2-6: server/index.mjs isSessionActive covers standalone visual turns & woken agent turns
  const indexSrc = read('server/index.mjs');
  assert.match(indexSrc, /isSessionActive: sid => activeVisualTurns\.has\(sid\) \|\| agent\.isRunning\(sid\)/);
  assert.match(indexSrc, /activeVisualTurns\.set\(chatId, standaloneTurnCtx\);[\s\S]*?runVisualBrowserTurn\([\s\S]*?if \(activeVisualTurns\.get\(chatId\) === standaloneTurnCtx\) activeVisualTurns\.delete\(chatId\);/);
});
