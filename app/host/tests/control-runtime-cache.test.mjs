/**
 * ALL-14 Host-side tests (#6928, #11807):
 * - `downloadsList()` caches idle results keyed on `queue.json` `mtimeMs` + `size`, avoiding
 *   spawning Python every 8 s while still picking up Terminal-added downloads immediately on change.
 * - Active downloads (`worker: true` or `queued`/`running`/`verifying` items) bypass the cache.
 * - `INSTALLED_MODELS_TIMEOUT_MS` is raised to 120 s.
 * - `native-control.mjs` `refresh()` probes `control.engine()` at most once (no redundant 2nd probe).
 */
import test from 'node:test';
import assert from 'node:assert/strict';
import { EventEmitter } from 'node:events';
import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { createControl, downloadsQueueFile, INSTALLED_MODELS_TIMEOUT_MS } from '../server/control-runtime.mjs';
import { createNativeControl } from '../server/native-control.mjs';

function makeFakeControlProcess(onInvoke) {
  return (exe, args, opts) => {
    const child = new EventEmitter();
    child.stdout = new EventEmitter();
    child.stderr = new EventEmitter();
    child.kill = () => {};
    queueMicrotask(() => {
      const reply = onInvoke(args, opts);
      child.stdout.emit('data', Buffer.from(JSON.stringify(reply) + '\n'));
      child.emit('close', 0, null);
    });
    return child;
  };
}

test('ALL-14: INSTALLED_MODELS_TIMEOUT_MS is 120 seconds', () => {
  assert.equal(INSTALLED_MODELS_TIMEOUT_MS, 120_000);
});

test('ALL-14: downloadsList caches idle results by queue.json mtimeMs+size, refreshes on external Terminal edit, and bypasses when active', async () => {
  const root = mkdtempSync(join(tmpdir(), 'strata-dl-cache-'));
  const fakeEnv = { STRATA_STATE_DIR: root, XDG_STATE_HOME: root, LOCALAPPDATA: root };
  const queueFile = downloadsQueueFile({ env: fakeEnv, platform: 'linux', home: root });
  mkdirSync(join(queueFile, '..'), { recursive: true });
  writeFileSync(queueFile, JSON.stringify({ items: [] }));

  let spawns = 0;
  let nextSnapshot = { ok: true, schema_version: 1, items: [], active: 0, worker: false };

  const control = createControl({
    control: { dir: root, python: 'python', cli: join(root, 'strata.py') },
    env: fakeEnv,
    platform: 'linux',
    home: root,
    run: async args => {
      if (args.includes('downloads') && args.includes('list')) {
        spawns += 1;
        return { code: 0, json: nextSnapshot, stderr: '' };
      }
      return { code: 0, json: { ok: true }, stderr: '' };
    },
  });

  try {
    // 1. Repeated idle calls hit cache -> only 1 Control invocation
    const a = await control.downloadsList();
    const b = await control.downloadsList();
    const c = await control.downloadsList();
    assert.equal(spawns, 1, 'idle downloadsList polls reuse cached snapshot');
    assert.deepEqual(a, b);
    assert.deepEqual(b, c);

    // 2. External Terminal adds a queued download to queue.json (changes size/mtime) -> cache misses immediately!
    nextSnapshot = {
      ok: true,
      schema_version: 1,
      items: [{ id: 'dl-1', state: 'queued', label: 'Qwen4-35B' }],
      active: 1,
      worker: true,
    };
    writeFileSync(queueFile, JSON.stringify({ items: [{ id: 'dl-1', state: 'queued', label: 'Qwen4-35B' }] }));
    const d = await control.downloadsList();
    assert.equal(spawns, 2, 'external queue.json write invalidates idle cache');
    assert.equal(d.items.length, 1);

    // 3. While active (`worker: true` / `queued`), cache is bypassed so live progress updates every call
    await control.downloadsList();
    await control.downloadsList();
    assert.equal(spawns, 4, 'active download never stays stale in cache');

    // 4. Once completed (idle again), cache resumes; mutation via downloadsClear invalidates immediately
    nextSnapshot = {
      ok: true,
      schema_version: 1,
      items: [{ id: 'dl-1', state: 'completed', label: 'Qwen4-35B' }],
      active: 0,
      worker: false,
    };
    writeFileSync(queueFile, JSON.stringify({ items: [{ id: 'dl-1', state: 'completed' }] }));
    await control.downloadsList(); // spawns = 5 (populates idle cache)
    await control.downloadsList(); // cached!
    assert.equal(spawns, 5);

    await control.downloadsClear(); // invalidates cache
    await control.downloadsList(); // spawns = 6
    assert.equal(spawns, 6);
  } finally {
    rmSync(root, { recursive: true, force: true });
  }
});

test('ALL-14: native-control refresh probes control.engine() once per refresh and forwards passive flag cleanly', async () => {
  const root = mkdtempSync(join(tmpdir(), 'strata-nc-probe-'));
  const data = join(root, 'data');
  mkdirSync(data, { recursive: true });
  const engineCalls = [];

  const control = {
    control: { dir: join(root, 'control'), python: 'python' },
    version: '0.2.45',
    async installedModels() { return { install_dir: root, models: [] }; },
    async engine(opts = {}) {
      engineCalls.push(opts);
      return {
        usable: true,
        backend: 'cuda',
        components_dir: join(root, 'components'),
        engine: { version: '0.1.96', platform: 'win-x64', backend: 'cuda', exe: join(root, 'engine', 'strata.exe'), root: join(root, 'engine') },
      };
    },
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
        else if (msg.params?.name === 'strata_models') result = { structuredContent: { families: [], contexts: [32768] } };
        else if (msg.params?.name === 'strata_status') result = { structuredContent: { hardware: { ram_gb: 64, cpu: { cores: 8 }, gpus: [] }, summary: 'ok' } };
        queueMicrotask(() => child.stdout.emit('data', Buffer.from(JSON.stringify({ jsonrpc: '2.0', id: msg.id, result }) + '\n')));
      },
    };
    return child;
  };

  const native = createNativeControl({
    control,
    directory: data,
    spawnProcess,
    requests: () => [],
    modelsDirectory: () => join(root, 'models'),
  });

  try {
    await native.refresh(false);
    assert.equal(engineCalls.length, 1, 'refresh(false) calls control.engine() exactly once (no redundant picture-reader probe)');
    assert.equal(engineCalls[0].passive, true);

    await native.refresh(true);
    assert.equal(engineCalls.length, 2, 'refresh(true) calls control.engine() exactly once');
    assert.equal(engineCalls[1].passive, false);
  } finally {
    await native.close();
    rmSync(root, { recursive: true, force: true });
  }
});
