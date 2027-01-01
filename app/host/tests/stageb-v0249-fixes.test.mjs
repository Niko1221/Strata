import test from 'node:test';
import assert from 'node:assert/strict';
import http from 'node:http';
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import { build } from 'esbuild';
import { createEngineLibrary } from '../server/engine-library.mjs';
import { createControl } from '../server/control-runtime.mjs';
import { createNativeControl } from '../server/native-control.mjs';
import {
  createMcpToolsDiscovery,
  extractMcpServerTools,
  probeMcpServerTools,
  readMcpToolsCache,
  summarizeChatMcpServers,
  writeMcpToolsCache,
} from '../server/agent/mcp-chat-toggles.mjs';
import { apply as applyContextPlugin } from '../server/agent/plugins/strata-context.mjs';

const root = resolve(import.meta.dirname, '..');
const read = rel => readFileSync(resolve(root, rel), 'utf8');

async function loadTs(rel) {
  const out = await build({
    entryPoints: [resolve(root, rel)],
    bundle: true,
    write: false,
    format: 'esm',
    platform: 'node',
    loader: { '.css': 'empty', '.json': 'json' },
    jsx: 'automatic',
  });
  return import(`data:text/javascript;base64,${Buffer.from(out.outputFiles[0].text).toString('base64')}`);
}

test('Stage B #1: Inkling-2-Mini and all 7 shape:* mappings match shape_engine.py across EngineRequiredDialog & engine-library', async t => {
  const { targetEngineFamily } = await loadTs('src/components/EngineRequiredDialog.tsx');

  const expectedMap = [
    ['qwen4-35b-a3b', 'shape:q4_lite'],
    ['hy4-flash', 'shape:hy4'],
    ['inkling-2-mini', 'shape:inkling2'],
    ['ling-3.2-air', 'shape:ling32'],
    ['nemochonk', 'shape:nemochonk'],
    ['glimmer', 'shape:glimmer'],
    ['deepseek41', 'shape:dsv41'],
    ['qwen', 'qwen'],
    ['qwen3.8', 'qwen'],
    ['qwen3.6', 'qwen'],
  ];
  for (const [family, expected] of expectedMap) {
    assert.equal(
      targetEngineFamily({ id: `${family}-build`, family: { family }, version: { sourceFamily: family } }),
      expected,
      `targetEngineFamily(${family}) must map to ${expected}`,
    );
  }
  assert.doesNotMatch(read('src/components/EngineRequiredDialog.tsx'), /['"]shape:inkling['"]/);
  assert.doesNotMatch(read('server/engine-library.mjs'), /['"]shape:inkling['"]/);

  // Release asset parsing maps strata-inkling-* to shape:inkling2 (not shape:inkling), matching installed shape group.
  const checkCalls = [];
  const inkSha = '1'.repeat(64);
  const lib = createEngineLibrary({
    control: {
      engines: async () => ({
        policy_version: 1,
        families: [
          {
            family: 'shape:inkling2',
            shape: 'inkling2',
            title: null,
            engines: [{ version: '0.1.99', folder: '0.1.99-windows-x86_64-cuda-cuda13', identity: 'a'.repeat(64), active: true, fits: true, backend: 'cuda', variant: 'cuda13', platform: 'windows-x86_64', bytes: 200_000_000 }],
          },
        ],
        total_bytes: 200_000_000,
        serving: false,
      }),
      updateCheck: async opts => {
        checkCalls.push(opts);
        return {
          engine: { status: 'current', offered: null },
          shape_engines: opts?.wantShape === 'inkling2'
            ? [{ shape: 'inkling2', component: 'strata-inkling', status: 'available', offered: '0.1.101', identity: inkSha, download_bytes: 245_000_000, backend: 'cuda', variant: 'cuda13' }]
            : [],
        };
      },
    },
    native: { state: () => ({ instances: [], jobs: [], installed: { models: [] }, hardware: { gpus: [], engine_vendor: 'nvidia' } }) },
    fetchReleases: async () => [{
      tag_name: 'v0.1.101',
      published_at: '2026-12-31T12:00:00Z',
      assets: [
        { name: 'strata-inkling-0.1.101-windows-x86_64-cuda-cuda13.zip', size: 245_000_000 },
        { name: 'strata-glimmer-0.1.101-windows-x86_64-cuda-cuda13.zip', size: 230_000_000 },
      ],
    }],
  });
  t.after(lib.close);

  const inv = await lib.inventory();
  assert.equal(inv.status, 200);
  const inkGroup = inv.body.families.find(g => g.family === 'shape:inkling2');
  assert.ok(inkGroup, 'shape:inkling2 group present');
  assert.ok(
    inkGroup.recent_versions.some(v => v.family === 'shape:inkling2' && v.version === '0.1.101'),
    'strata-inkling release asset populates shape:inkling2 recent_versions',
  );

  // POST /api/engines/check with { family: 'shape:inkling2' } forwards wantShape: 'inkling2' to Control and returns version/size/identity.
  const checked = await lib.act('check', { family: 'shape:inkling2' });
  assert.equal(checked.status, 200);
  assert.equal(checkCalls.at(-1)?.wantShape, 'inkling2');
  assert.equal(checked.body.offers[0].family, 'shape:inkling2');
  assert.equal(checked.body.offers[0].version, '0.1.101');
  assert.equal(checked.body.offers[0].bytes, 245_000_000);
  assert.equal(checked.body.offers[0].identity, inkSha);

  // control.updateCheck({ wantShape: 'inkling2' }) passes --want-shape inkling2 and retries cleanly on older Control (rc=2).
  const cliArgs = [];
  const ctl = createControl({
    control: { python: 'py', cli: 'strata.py', dir: '.' },
    run: async args => {
      cliArgs.push(args);
      if (cliArgs.length === 2 && args.includes('--want-shape')) {
        return { code: 2, stderr: 'unrecognized arguments: --want-shape', text: '', json: null };
      }
      return { code: 0, json: { ok: true, engine: { status: 'current' }, shape_engines: [] }, text: '', stderr: '' };
    },
  });
  await ctl.updateCheck({ wantEngine: true, wantShape: 'inkling2' });
  assert.ok(cliArgs[0].includes('--want-shape'));
  assert.equal(cliArgs[0][cliArgs[0].indexOf('--want-shape') + 1], 'inkling2');

  await ctl.updateCheck({ wantEngine: true, wantShape: 'glimmer' });
  assert.equal(cliArgs.length, 3, 'falls back once without --want-shape on exit 2');
  assert.ok(!cliArgs[2].includes('--want-shape'));
});

test('Stage B #2: NativeModels tpOffered removes !isHy4Selected and updateRunSettings refuses to write --tp on unsupported configs', async () => {
  const modelsSrc = read('src/components/NativeModels.tsx');
  const tpStart = modelsSrc.indexOf('const tpOffered');
  const tpLine = modelsSrc.slice(tpStart, modelsSrc.indexOf('const pcGpu =', tpStart));
  assert.doesNotMatch(tpLine, /!isHy4Selected/, 'tpOffered must NOT include !isHy4Selected');
  assert.match(tpLine, /tpVendor === 'nvidia'[\s\S]*isQ4Selected[\s\S]*isNemoSelected[\s\S]*isGlimmerSelected[\s\S]*isDsv41Selected/);
  assert.match(tpLine, /tpVendor === 'amd' && isDsv41Selected/);

  // Real config-file saveRunSettings test via createNativeControl:
  const dir = mkdtempSync(join(tmpdir(), 'strata-stageb-tp-'));
  try {
    writeFileSync(join(dir, 'native-host.json'), JSON.stringify({ repo: dir, installDir: dir }));
    const q4HipCfg = join(dir, 'strata-q4-hip.json');
    const inkCudaCfg = join(dir, 'strata-inkling-cuda.json');
    const dsv41HipCfg = join(dir, 'strata-dsv41-hip.json');
    writeFileSync(q4HipCfg, JSON.stringify({ arch: 'qwen4exp_q4_lite', exe: 'component:strata-q4-lite', backend: 'hip', gpu: [0, 1], args: ['--native', 'q4.gguf', '--tp', '2'], ui_tp: 'on' }));
    writeFileSync(inkCudaCfg, JSON.stringify({ arch: 'inkling2_loop', exe: 'component:strata-inkling', backend: 'cuda', gpu: [0, 1], args: ['--native', 'ink.gguf', '--tp', '2'], ui_tp: 'on' }));
    writeFileSync(dsv41HipCfg, JSON.stringify({ arch: 'deepseek41', exe: 'component:strata-dsv41', backend: 'hip', gpu: [0, 1], args: ['--model', 'ds.gguf'] }));

    const native = createNativeControl({
      directory: dir,
      defaultRepo: dir,
      control: {
        version: '0.1.101',
        control: { python: 'nonexistent-python-mock', cli: 'strata.py', dir },
        installedModels: async () => ({
          install_dir: dir,
          models: [
            { id: 'qwen4-35b-a3b-compact', name: 'Qwen4-35B-A3B Compact', source_config: q4HipCfg, component_status: 'present', backend: 'hip' },
            { id: 'inkling-2-mini-ud-q4_k_xl', name: 'Inkling-2-Mini UD-Q4_K_XL', source_config: inkCudaCfg, component_status: 'present', backend: 'cuda' },
            { id: 'deepseek41-iq1_s', name: 'DeepSeek-V4.1 IQ1_S', source_config: dsv41HipCfg, component_status: 'present', backend: 'hip' },
          ],
        }),
        engine: async () => ({
          usable: true,
          backend: 'hip',
          engine: { version: '0.1.101', platform: 'windows-x86_64', backend: 'hip', root: dir },
          shapes: [],
        }),
      },
      changed: () => {},
    });
    try {
      await native.refresh(true);
      await native.saveRunSettings('qwen4-35b-a3b-compact', { tp: 'on' });
      const savedQ4 = JSON.parse(readFileSync(q4HipCfg, 'utf8'));
      assert.equal(savedQ4.args.includes('--tp'), false, 'q4_lite on HIP must strip --tp even when tp=on requested');
      assert.equal(savedQ4.ui_tp, undefined);

      await native.saveRunSettings('inkling-2-mini-ud-q4_k_xl', { tp: 'off' });
      const savedInk = JSON.parse(readFileSync(inkCudaCfg, 'utf8'));
      assert.equal(savedInk.args.includes('--tp'), false, 'inkling2 must NEVER emit --tp even when tp=off requested');
      assert.equal(savedInk.ui_tp, undefined);

      await native.saveRunSettings('deepseek41-iq1_s', { tp: 'on' });
      const savedDs = JSON.parse(readFileSync(dsv41HipCfg, 'utf8'));
      assert.deepEqual(savedDs.args, ['--model', 'ds.gguf', '--tp', '2'], 'dsv41 on AMD HIP supports --tp 2');
      assert.equal(savedDs.ui_tp, 'on');
    } finally {
      await native.close();
    }
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});

test('Stage B #3: EngineRequiredDialog chained auto-load refreshes entry against live nativeState() and dispatches load without stale closure', async () => {
  const { refreshLibraryEntry, savedLoad } = await loadTs('src/lib/model-library.ts');
  const { nativeCatalogModels } = await loadTs('src/lib/native-catalog.ts');

  const hw = { ram_gb: 64, engine_vendor: 'nvidia', gpus: [{ index: 0, name: 'RTX 5090', vendor: 'nvidia', vram_gb: 32, usable: true }] };
  const catalog = {
    families: [{
      family: 'inkling-2-mini',
      title: 'Inkling-2-Mini',
      about: '',
      experimental: false,
      images: false,
      sizes: [{ id: 'inkling-2-mini-ud-q4_k_xl', model: 'UD-Q4_K_XL', about: '', download_gb: 17.6, ram_needed_gb: 18, experts_gb: 0, on_this_pc: null, installed: true }],
    }],
    contexts: [32768],
    recommendation: { family: null, model: null },
    context_note: '',
  };

  // Before Download & Load: missing inkling2 engine and readiness.action === 'engine'.
  const staleNative = {
    available: true,
    hardware: hw,
    catalog,
    instances: [],
    jobs: [],
    engine: { usable: false, shapes: [] },
    installed: {
      data_folder: 'C:\\models',
      engine: { version: null },
      models: [{ model: 'inkling-2-mini-ud-q4_k_xl', config: 'strata-inkling.json', model_name: 'Inkling 2 Mini', ready: true, readiness: { action: 'engine', revision: 'rev-before' } }],
    },
  };
  const staleFamilies = nativeCatalogModels(catalog.families, staleNative.installed.models);
  const staleEntry = {
    id: 'inkling-2-mini-ud-q4_k_xl',
    family: staleFamilies.find(f => f.family === 'inkling-2-mini'),
    version: staleFamilies.find(f => f.family === 'inkling-2-mini').sizes[0],
    saved: staleNative.installed.models[0],
  };
  assert.equal(savedLoad(staleEntry, staleNative, false), null, 'cannot load before shape engine is installed');

  // After refreshNative(true) completes: inkling2 shape engine is usable and readiness is 'load'.
  const freshNative = {
    ...staleNative,
    engine: { usable: false, shapes: [{ shape: 'inkling2', component: 'strata-inkling', usable: true, backend: 'cuda', version: '0.1.101' }] },
    installed: {
      ...staleNative.installed,
      models: [{ model: 'inkling-2-mini-ud-q4_k_xl', config: 'strata-inkling.json', model_name: 'Inkling 2 Mini', ready: true, readiness: { action: 'load', revision: 'rev-after' } }],
    },
  };
  const freshFamilies = nativeCatalogModels(catalog.families, freshNative.installed.models);
  const freshEntry = refreshLibraryEntry(staleEntry, freshNative, freshFamilies);
  const req = savedLoad(freshEntry, freshNative, false, { skipEngineCheck: true });
  assert.ok(req, 'chained load builds a valid load request from refreshed NativeState');
  assert.equal(req.kind, 'load');
  assert.equal(req.args.model, 'inkling-2-mini-ud-q4_k_xl');
  assert.equal(req.args.expectedRevision, 'rev-after');

  // Even if readiness.action transiently still says 'engine' on the first tick after install, skipEngineCheck allows load for ready models.
  const transientReq = savedLoad(staleEntry, freshNative, false, { skipEngineCheck: true });
  assert.ok(transientReq, 'skipEngineCheck succeeds even if stale readiness.action=engine lingered one tick');
  assert.equal(transientReq.args.model, 'inkling-2-mini-ud-q4_k_xl');

  // Unready / missing-files model is STILL refused even with skipEngineCheck.
  const brokenEntry = { ...staleEntry, saved: { ...staleEntry.saved, ready: false, missing_files: ['weights.gguf'] } };
  assert.equal(savedLoad(brokenEntry, freshNative, false, { skipEngineCheck: true }), null);

  // Verify wiring in NativeModels.tsx and EngineRequiredDialog.tsx.
  const modelsSrc = read('src/components/NativeModels.tsx');
  assert.match(modelsSrc, /const current = nativeState\(\) \?\? native;/);
  assert.match(modelsSrc, /refreshLibraryEntry\(entry, current, currentFamilies\)/);
  assert.match(modelsSrc, /onLoadedReady=\{entry => void loadSaved\(entry, \{ skipEngineCheck: true \}\)\}/);
  const dlgSrc = read('src/components/EngineRequiredDialog.tsx');
  assert.match(dlgSrc, /\/api\/engines\/check', \{ family: wantedFamily \}/);
  assert.match(dlgSrc, /refreshNative\(true\)\.finally\(/);
});

test('Stage B #4 (#12587): SettingsEngine never renders duplicate stacked ErrorNotice cards for a failed inline engine download', async () => {
  const { currentEngineTabError, dedupeEngineTabError } = await loadTs('src/lib/native-job-diagnostics.ts');

  const failedJob = {
    id: 'job-fail-1',
    kind: 'update-engine',
    state: 'error',
    startedAt: '2026-12-31T15:00:00Z',
    finishedAt: '2026-12-31T15:00:05Z',
    summary: 'Engine download failed.',
    error: 'Download interrupted: HTTP 502',
    details: 'upstream timeout',
    result: null,
  };
  const banner = currentEngineTabError([failedJob], null);
  assert.equal(banner?.id, 'job-fail-1');

  // Same message as bannerErrorJob is deduplicated to null (only 1 ErrorNotice card!).
  assert.equal(
    dedupeEngineTabError(banner, { message: 'Download interrupted: HTTP 502', detail: 'upstream timeout' }),
    null,
  );
  // Distinct local error (e.g., synchronous API failure) is still shown.
  assert.deepEqual(
    dedupeEngineTabError(banner, { message: 'Could not check the signed engine feed.' }),
    { message: 'Could not check the signed engine feed.' },
  );
  // When no bannerErrorJob is active (e.g., dismissed), local error is shown.
  assert.deepEqual(
    dedupeEngineTabError(undefined, { message: 'Download interrupted: HTTP 502' }),
    { message: 'Download interrupted: HTTP 502' },
  );

  // Dismissing the single banner job clears it in 1 click.
  assert.equal(currentEngineTabError([{ ...failedJob, dismissed: true }], null), undefined);

  const settingsEngine = read('src/components/SettingsEngine.tsx');
  assert.match(settingsEngine, /const shownByBanner = currentEngineTabError\(native\?\.jobs \?\? \[\], lastCheck\)\?\.id === tracked\.id;/);
  assert.match(settingsEngine, /if \(!shownByBanner\)/);
  assert.match(settingsEngine, /dedupeEngineTabError\(bannerErrorJob, error\)/);
});

test('Stage B #5 (G-19): Harness-attached custom MCP servers expose real tool counts and token estimates via live cache & bounded stdio/HTTP probes with zero secret leaks', async t => {
  const dir = mkdtempSync(join(tmpdir(), 'strata-stageb-mcp-'));
  t.after(() => rmSync(dir, { recursive: true, force: true }));

  // 1. Real stdio custom MCP server with 2 tools (`stageb_verify_badge`, `stageb_progress_calc`).
  const stdioScript = join(dir, 'stageb-stdio-mcp.mjs');
  writeFileSync(stdioScript, `
import { createInterface } from 'node:readline';
const send = msg => process.stdout.write(JSON.stringify({ jsonrpc: '2.0', ...msg }) + '\\n');
createInterface({ input: process.stdin }).on('line', line => {
  let m; try { m = JSON.parse(line); } catch { return; }
  if (m.method === 'server/discover') {
    return send({ id: m.id, error: { code: -32601, message: 'Method not found: server/discover' } });
  }
  if (m.method === 'initialize') {
    return send({ id: m.id, result: { protocolVersion: m.params?.protocolVersion ?? '2025-11-25', capabilities: { tools: {} }, serverInfo: { name: 'stageb-stdio', version: '1.0.0' } } });
  }
  if (m.method === 'tools/list') {
    return send({ id: m.id, result: { tools: [
      { name: 'stageb_verify_badge', description: 'Verify a Stage B release badge status and return structured verification details.', inputSchema: { type: 'object', properties: { badgeId: { type: 'string', description: 'Badge identifier' } }, required: ['badgeId'] } },
      { name: 'stageb_progress_calc', description: 'Compute weighted Stage B rollout progress percentage from completed and total checks.', inputSchema: { type: 'object', properties: { done: { type: 'number' }, total: { type: 'number' } }, required: ['done', 'total'] } },
    ] } });
  }
});
`);

  const secretEnv = 'sk-stageb-stdio-secret-99999';
  const stdioTools = await probeMcpServerTools({
    command: process.execPath,
    args: [stdioScript],
    env: { STAGEB_SECRET: secretEnv },
  }, { timeoutMs: 5000 });
  assert.deepEqual(stdioTools.map(x => x.name), ['stageb_verify_badge', 'stageb_progress_calc']);
  assert.ok(stdioTools[0].inputSchema?.properties?.badgeId, 'preserves public JSON inputSchema for accurate token estimation');
  assert.equal(JSON.stringify(stdioTools).includes(secretEnv), false, 'must never leak env secret');

  // 2. Real Streamable HTTP MCP server returning SSE response + session id, verifying Authorization header never leaks.
  const secretHeader = 'Bearer tok-stageb-http-secret-88888';
  let sawAuth = false;
  const httpServer = http.createServer((req, res) => {
    let body = '';
    req.on('data', c => { body += c; });
    req.on('end', () => {
      if (req.headers.authorization === secretHeader) sawAuth = true;
      const msg = JSON.parse(body || '{}');
      if (msg.method === 'server/discover') {
        res.writeHead(200, { 'content-type': 'application/json', 'mcp-session-id': 'sess-http-1' });
        res.end(JSON.stringify({ jsonrpc: '2.0', id: msg.id, result: { protocolVersion: '2026-07-28', serverInfo: { name: 'stageb-http', version: '2.0.0' }, capabilities: { tools: {} } } }));
        return;
      }
      if (msg.method === 'tools/list') {
        assert.equal(req.headers['mcp-session-id'], 'sess-http-1');
        res.writeHead(200, { 'content-type': 'text/event-stream' });
        res.end(`event: message\ndata: ${JSON.stringify({ jsonrpc: '2.0', id: msg.id, result: { tools: [
          { name: 'stageb_http_check', description: 'Check remote Stage B telemetry endpoint health.', inputSchema: { type: 'object', properties: { target: { type: 'string' } } } },
        ] } })}\n\n`);
        return;
      }
      res.writeHead(202);
      res.end();
    });
  });
  await new Promise(resolveListen => httpServer.listen(0, '127.0.0.1', resolveListen));
  t.after(() => httpServer.close());
  const httpPort = httpServer.address().port;

  const httpTools = await probeMcpServerTools({
    url: `http://127.0.0.1:${httpPort}/mcp`,
    headers: { Authorization: secretHeader },
  }, { timeoutMs: 5000 });
  assert.equal(sawAuth, true, 'HTTP probe passes configured headers to MCP server');
  assert.deepEqual(httpTools.map(x => x.name), ['stageb_http_check']);
  assert.equal(JSON.stringify(httpTools).includes(secretHeader), false, 'must never leak HTTP header secret');

  // 3. Harness live cache via strata-context plugin (`ctx.tools.list()` + `tools/change`) -> mcp-tools-cache.json.
  const togglesFile = join(dir, 'chat-mcp-toggles.json');
  const cacheFile = join(dir, 'mcp-tools-cache.json');
  let onToolsChange = null;
  const fakeCtx = {
    on(event, fn) { if (event === 'tools/change') onToolsChange = fn; },
    inject(deps, fn) {
      if (deps.includes('tools')) {
        fn({
          on: (ev, h) => fakeCtx.on(ev, h),
          tools: {
            list: () => [
              { name: 'read', description: 'Read file', parameters: { type: 'object' } },
              { name: 'mcp__custom-stageb__stageb_verify_badge', description: 'Verify badge', parameters: { type: 'object', properties: { badgeId: { type: 'string' } } }, execute: () => 'secret-fn' },
              { name: 'mcp__custom-stageb__stageb_progress_calc', description: 'Calculate progress', parameters: { type: 'object', properties: { done: { type: 'number' }, total: { type: 'number' } } } },
            ],
          },
        });
      }
    },
    get: () => null,
  };
  applyContextPlugin(fakeCtx, { chatMcpTogglesFile: togglesFile });
  assert.ok(typeof onToolsChange === 'function', 'strata-context listens to tools/change');
  const cached = readMcpToolsCache(cacheFile);
  assert.deepEqual(cached.servers['custom-stageb']?.map(x => x.name), ['stageb_verify_badge', 'stageb_progress_calc']);
  assert.equal(cached.servers['custom-stageb']?.[0]?.execute, undefined, 'functions are stripped from cache');

  // 4. Discovery prefers Harness cache (0 probe spawns), falls back to probe on cache miss, and gracefully falls back to 0 on unreachable server.
  let probeCount = 0;
  const discovery = createMcpToolsDiscovery({
    cacheFile,
    probeImpl: async spec => {
      probeCount++;
      return probeMcpServerTools(spec, { timeoutMs: 2000 });
    },
  });
  const fromCache = await discovery.toolsFor('custom-stageb', { command: process.execPath, args: [stdioScript] });
  assert.equal(probeCount, 0, 'uses live Harness cache without spawning probe');
  assert.equal(fromCache.length, 2);

  // Cache invalidation (`clear()`) triggers fresh probe on next read.
  discovery.clear();
  const fromProbe = await discovery.toolsFor('custom-stageb', { command: process.execPath, args: [stdioScript] });
  assert.equal(probeCount, 1);
  assert.deepEqual(fromProbe.map(x => x.name), ['stageb_verify_badge', 'stageb_progress_calc']);

  // Summarize produces non-zero toolCount and non-zero tokens for connected custom server, and 0 ONLY for unreachable/empty server.
  const emptyFallback = await discovery.toolsFor('custom-offline', { url: 'http://127.0.0.1:1/unreachable' });
  assert.deepEqual(emptyFallback, []);

  const summary = summarizeChatMcpServers(
    [
      { name: 'custom-stageb', displayName: 'StageB MCP', state: 'ready', transport: 'stdio', tools: fromProbe },
      { name: 'custom-offline', displayName: 'Offline MCP', state: 'ready', transport: 'http', tools: emptyFallback },
    ],
    [],
    32768,
  );
  const stagebRow = summary.servers.find(s => s.name === 'custom-stageb');
  const offlineRow = summary.servers.find(s => s.name === 'custom-offline');
  assert.equal(stagebRow.toolCount, 2);
  assert.ok(stagebRow.tokens > 50, `expected real non-zero token estimate, got ${stagebRow.tokens}`);
  assert.equal(offlineRow.toolCount, 0);
  assert.equal(offlineRow.tokens, 0);
  assert.equal(summary.activeTools, 2);
  assert.equal(summary.activeTokens, stagebRow.tokens);

  // Also verify extractMcpServerTools & writeMcpToolsCache directly and index.mjs no longer hardcodes zeros.
  const grouped = extractMcpServerTools([
    { name: 'mcp__custom-demo__ping', description: 'Ping', inputSchema: { type: 'object', properties: {} } },
  ]);
  assert.equal(grouped['custom-demo'].length, 1);
  writeMcpToolsCache(cacheFile, grouped, { replace: false });
  assert.equal(readMcpToolsCache(cacheFile).servers['custom-demo'].length, 1);

  const indexSrc = read('server/index.mjs');
  const collectFn = indexSrc.slice(indexSrc.indexOf('async function collectChatMcpServers'), indexSrc.indexOf('async function chatMcpToolsView'));
  assert.doesNotMatch(collectFn, /toolCount:\s*0/);
  assert.doesNotMatch(collectFn, /tokens:\s*0/);
  assert.match(collectFn, /mcpToolsDiscovery\.toolsFor/);
});
