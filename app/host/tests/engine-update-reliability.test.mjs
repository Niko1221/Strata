import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdtemp, rm, writeFile } from 'node:fs/promises';
import { readFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import { build } from 'esbuild';
import { createEngineLibrary } from '../server/engine-library.mjs';
import { createNativeControl } from '../server/native-control.mjs';
import { formatUpdatePhase, resolveUpdatePercent, PHASE_TEXT } from '../server/update-messages.mjs';
import { createEngineStep } from '../server/engine-step.mjs';

const root = resolve(import.meta.dirname, '..');

async function loadTs(rel) {
  const out = await build({
    entryPoints: [resolve(root, rel)],
    bundle: true,
    write: false,
    platform: 'node',
    format: 'esm',
    loader: { '.json': 'json' },
  });
  return import(`data:text/javascript;base64,${Buffer.from(out.outputFiles[0].text).toString('base64')}`);
}

test('P0 #12651/#12746/#12590: Manage Engines exposes ALL 7 shape-engine offers (incl. nested manifest_sha256, older Control without identity, and repair)', async t => {
  const shapes = ['q4_lite', 'nemochonk', 'glimmer', 'inkling2', 'hy4', 'dsv41', 'ling32'];
  const opCalls = [];
  const control = {
    engines: async () => ({ policy_version: 1, families: [] }),
    updateCheck: async () => ({
      engine: {
        status: 'current',
        installed: { version: '0.1.99' },
        offered: { version: '0.1.99', manifest_sha256: 'f'.repeat(64) },
        damaged: [{ version: '0.1.99', problem: 'hash mismatch' }],
        download_bytes: 500_000_000,
      },
      shape_engines: shapes.map((shape, idx) => ({
        shape,
        status: 'available',
        installed: '0.1.97',
        // Mix top-level identity, nested offered.manifest_sha256, and older-Control omitted identity
        ...(idx === 0 ? { offered: '0.1.100', identity: String(idx + 1).repeat(64) }
          : idx === 1 ? { offered: { version: '0.1.100', manifest_sha256: String(idx + 1).repeat(64) } }
          : idx === 2 ? { offered: '0.1.100' }
          : { offered: '0.1.100', identity: String(idx + 1).repeat(64) }),
        download_bytes: 100_000_000 + idx,
      })),
    }),
  };
  const native = {
    state: () => ({ jobs: [], instances: [], installed: { models: [] } }),
    operation: (...args) => { opCalls.push(args); return { id: 'job-s', kind: args[0] }; },
  };
  const lib = createEngineLibrary({ control, native, pollMs: 60000, fetchReleases: null });
  t.after(lib.close);

  const checked = await lib.act('check', {});
  assert.equal(checked.status, 200);
  // 1 damaged main repair + all 7 shape engines = 8 offers!
  assert.equal(checked.body.offers.length, 8);
  assert.ok(checked.body.offers.some(o => o.family === 'qwen' && o.repair === true));
  for (const shape of shapes) {
    assert.ok(checked.body.offers.some(o => o.family === `shape:${shape}` && o.version === '0.1.100'), `missing shape:${shape}`);
  }

  // Staging a shape offer that lacked 64-hex identity falls back cleanly to update-engine with family
  const res = await lib.act('stage', { family: 'shape:glimmer', version: '0.1.100' });
  assert.equal(res.status, 200);
  assert.deepEqual(opCalls.at(-1), ['update-engine', { wantEngine: false, family: 'shape:glimmer' }]);
});

test('P0 loaded-model update flow: stage with stopModel=true cleanly unloads idle model before calling Control, and refuses while active reply runs', async t => {
  const sha = 'b'.repeat(64);
  const unloaded = [];
  const opCalls = [];
  let activeWork = false;
  const state = {
    jobs: [],
    instances: [{ id: 'inst-1', model: 'qwen4-compact', label: 'Qwen4', status: 'ready' }],
    installed: { models: [] },
  };
  const control = {
    engines: async () => ({ policy_version: 1, families: [{ family: 'qwen', engines: [{ family: 'qwen', folder: '0.1.98', version: '0.1.98', identity: 'a'.repeat(64), fits: true, active: true, can_delete: false }] }] }),
    updateCheck: async () => ({ engine: { status: 'available', offered: { version: '0.1.100', manifest_sha256: sha }, download_bytes: 200 } }),
  };
  const native = {
    state: () => state,
    hasActiveWork: () => activeWork,
    unload: async id => { unloaded.push(id); state.instances = state.instances.filter(i => i.id !== id); },
    operation: (...args) => { opCalls.push(args); return { id: 'job-u', kind: args[0] }; },
  };
  const lib = createEngineLibrary({ control, native, pollMs: 60000, fetchReleases: null });
  t.after(lib.close);

  await lib.act('check', {});
  const inv = await lib.inventory();
  const rev = inv.body.families[0].revision;

  // When a reply is actively generating, stopModel=true refuses cleanly without unloading
  activeWork = true;
  const blocked = await lib.act('stage', { family: 'qwen', identity: sha, revision: rev, stopModel: true });
  assert.equal(blocked.status, 409);
  assert.match(blocked.body.error, /Finish or stop the active reply/i);
  assert.deepEqual(unloaded, []);

  // When idle, stopModel=true unloads the model cleanly and invokes stageEngine
  activeWork = false;
  const ok = await lib.act('stage', { family: 'qwen', identity: sha, revision: rev, stopModel: true });
  assert.equal(ok.status, 200);
  assert.deepEqual(unloaded, ['inst-1']);
  assert.deepEqual(opCalls, [['update-engine', { stageEngine: sha }]]);
});

test('P0 #12397: all 5 Control progress phases (download, extract, verify, install, test) with stage & elapsed_s render live without freezing at 100%', async () => {
  assert.equal(PHASE_TEXT.verify, 'Verifying download…');
  assert.equal(PHASE_TEXT.extract, 'Extracting files…');
  assert.equal(PHASE_TEXT.install, 'Installing engine files…');
  assert.equal(PHASE_TEXT.test, 'Testing new engine…');
  assert.equal(resolveUpdatePercent({ done: 3, total: 10 }), 30);
  assert.equal(formatUpdatePhase('extract', { done: 42, total: 100, percent: 42 }), 'Extracting files (42%)…');
  assert.equal(formatUpdatePhase('verify', { done: 5, total: 10 }), 'Verifying download (50%)…');
  assert.equal(formatUpdatePhase('install', { done: 0, total: 100, elapsed_s: 12, message: 'Installing engine (waiting for file lock, 12 s)...' }), 'Installing engine files (waiting for file lock, 12 s)…');
  assert.equal(formatUpdatePhase('test', { done: 35, total: 100, percent: 35, stage: 'loading', elapsed_s: 30 }), 'Testing new engine (loading, 30 s)…');
  assert.equal(formatUpdatePhase('test', { done: 80, total: 100, percent: 80, stage: 'verifying_generation', elapsed_s: 45 }), 'Testing new engine (verifying reply, 45 s)…');
  assert.equal(formatUpdatePhase('test', { done: 100, total: 100, percent: 100, stage: 'passed' }), 'New engine test passed.');
  assert.equal(formatUpdatePhase('test-start', { model: 'Qwen3.8-Flash-Next' }), 'Testing new engine with Qwen3.8-Flash-Next…');

  const dir = await mkdtemp(join(tmpdir(), 'strata-12397-phases-'));
  try {
    const snapshots = [];
    const control = {
      version: '0.1.101',
      control: { python: 'py', cli: 'strata.py', dir },
      update: async ({ onEvent }) => {
        onEvent({ event: 'progress', phase: 'download', percent: 100, done: 900e6, total: 900e6, label: 'engine.zip' });
        onEvent({ event: 'progress', phase: 'extract', done: 60, total: 100, percent: 60, file: 'strata.exe' });
        onEvent({ event: 'progress', phase: 'verify', done: 50, total: 100, percent: 50, file: 'strata.exe' });
        onEvent({ event: 'phase', phase: 'test', done: 35, total: 100, percent: 35, stage: 'loading', elapsed_s: 15 });
        onEvent({ event: 'phase', phase: 'test', done: 80, total: 100, percent: 80, stage: 'verifying_generation', elapsed_s: 30 });
        onEvent({ event: 'progress', phase: 'install', done: 25, total: 100, percent: 25, elapsed_s: 5, message: 'Installing engine (waiting for file lock, 5 s)...' });
        return { ok: true, results: [{ component: 'engine', status: 'updated', changed: true, note: 'Updated.' }] };
      },
    };
    const native = createNativeControl({
      directory: dir,
      control,
      changed: st => {
        const j = st.jobs.find(x => x.kind === 'update-engine');
        if (j && j.state === 'running') snapshots.push({ summary: j.summary, progress: structuredClone(j.progress), dlPct: j.result?.install?.download?.percent ?? null });
      },
    });
    try {
      const job = native.operation('update-engine', { wantEngine: true, firstRun: true });
      const deadline = Date.now() + 5000;
      let cur = native.state().jobs.find(j => j.id === job.id);
      while (cur && cur.state === 'running' && Date.now() < deadline) {
        await new Promise(r => setTimeout(r, 20));
        cur = native.state().jobs.find(j => j.id === job.id);
      }
      assert.equal(cur.state, 'done');

      const extractSnap = snapshots.find(s => s.progress?.phase === 'extract');
      assert.ok(extractSnap, 'extract phase emitted');
      assert.equal(extractSnap.summary, 'Extracting files (60%)…');
      assert.equal(extractSnap.progress.done, 60);
      assert.equal(extractSnap.progress.total, 100);
      assert.equal(extractSnap.dlPct, 60);

      const verifySnap = snapshots.find(s => s.progress?.phase === 'verify');
      assert.ok(verifySnap, 'verify phase emitted');
      assert.equal(verifySnap.summary, 'Verifying download (50%)…');
      assert.equal(verifySnap.dlPct, 50);

      const testLoad = snapshots.find(s => s.progress?.phase === 'test' && s.progress?.stage === 'loading');
      assert.ok(testLoad, 'test loading heartbeat emitted');
      assert.equal(testLoad.summary, 'Testing new engine (loading, 15 s)…');
      assert.equal(testLoad.progress.elapsed_s, 15);
      assert.equal(testLoad.dlPct, 35);

      const testGen = snapshots.find(s => s.progress?.phase === 'test' && s.progress?.stage === 'verifying_generation');
      assert.ok(testGen, 'test generation heartbeat emitted');
      assert.equal(testGen.summary, 'Testing new engine (verifying reply, 30 s)…');
      assert.equal(testGen.progress.elapsed_s, 30);
      assert.equal(testGen.dlPct, 80);

      const installSnap = snapshots.find(s => s.progress?.phase === 'install');
      assert.ok(installSnap, 'install phase emitted');
      assert.equal(installSnap.summary, 'Installing engine files (waiting for file lock, 5 s)…');
      assert.equal(installSnap.dlPct, 25);
    } finally {
      await native.close();
    }

    // Also verify createEngineStep forwards stage & elapsed_s across post-download phases
    const stepEvents = [];
    const step = createEngineStep({
      control: {
        engine: async () => ({ usable: false }),
        updateCheck: async () => ({ engine: { status: 'install', offered: { version: '0.1.101' }, download_bytes: 500e6 } }),
        update: async ({ onEvent }) => {
          onEvent({ event: 'progress', phase: 'extract', done: 2, total: 4 });
          onEvent({ event: 'phase', phase: 'test', done: 80, total: 100, percent: 80, stage: 'verifying_generation', elapsed_s: 20 });
          return { results: [{ component: 'engine', installed_after: { version: '0.1.101' } }] };
        },
      },
      onChange: p => stepEvents.push(p),
    });
    await step.run();
    assert.ok(stepEvents.some(e => e.phase === 'extract' && e.percent === 50 && e.message === 'Extracting files (50%)…'));
    assert.ok(stepEvents.some(e => e.phase === 'test' && e.stage === 'verifying_generation' && e.elapsed_s === 20 && e.message === 'Testing new engine (verifying reply, 20 s)…'));
  } finally {
    await rm(dir, { recursive: true, force: true });
  }
});

test('P0 #12695/#12748/#12587: stale update-engine errors & enginePending clear across Settings, Models->Engines, and Diagnostics', async () => {
  const { currentUpdateFailure, pendingEngineNotice, currentEngineTabError } = await loadTs('src/lib/native-job-diagnostics.ts');
  const { openFailures } = await loadTs('src/lib/diagnostic-jobs.ts');

  const oldErr = { id: 'err-1', kind: 'update-engine', state: 'error', startedAt: '2026-12-30T10:00:00Z', summary: 'Interrupted', error: 'The host restarted before completion.' };
  const oldPending = { id: 'pend-1', kind: 'update-strata', state: 'done', startedAt: '2026-12-30T11:00:00Z', summary: 'Control updated.', result: { enginePending: true } };
  const currentCheck = { checkedAt: '2026-12-30T12:00:00Z', strata: { status: 'current', message: '' }, engine: { status: 'current', confirmedCurrent: true, message: '' } };

  // Before check confirms current: visible in all views
  assert.equal(currentUpdateFailure([oldErr, oldPending], null)?.id, 'err-1');
  assert.equal(pendingEngineNotice([oldErr, oldPending], null)?.id, 'pend-1');
  assert.equal(currentEngineTabError([oldErr, oldPending], null)?.id, 'err-1');
  assert.equal(openFailures([oldErr]).length, 1);

  // After a newer check confirms engines are current: suppressed in Settings AND Models -> Engines
  assert.equal(currentUpdateFailure([oldErr, oldPending], currentCheck), undefined);
  assert.equal(pendingEngineNotice([oldErr, oldPending], currentCheck), undefined);
  assert.equal(currentEngineTabError([oldErr, oldPending], currentCheck), undefined);

  // Once reconciled (resolvedAt) or dismissed (dismissed: true): suppressed in Diagnostics too!
  assert.equal(openFailures([{ ...oldErr, resolvedAt: '2026-12-30T12:00:00Z' }]).length, 0);
  assert.equal(openFailures([{ ...oldErr, dismissed: true }]).length, 0);

  // Verify dismiss buttons exist in SettingsEngine, SettingsUpdates, and NativeOperations, and extraOffers is not truncated to 3
  const engineSrc = readFileSync(resolve(root, 'src/components/SettingsEngine.tsx'), 'utf8');
  const updatesSrc = readFileSync(resolve(root, 'src/components/SettingsUpdates.tsx'), 'utf8');
  const opsSrc = readFileSync(resolve(root, 'src/components/NativeOperations.tsx'), 'utf8');
  assert.doesNotMatch(engineSrc, /extraOffers\.slice\(0,\s*3\)/);
  assert.match(engineSrc, /operations\/\$\{bannerErrorJob\.id\}\/dismiss/);
  assert.match(updatesSrc, /operations\/\$\{failure\.id\}\/dismiss/);
  assert.match(opsSrc, /operations\/\$\{j\.id\}\/dismiss/);
});

test('P2 F-5: shape-only feed (engine not-in-feed with current shape engines) sets confirmedCurrent while empty not-in-feed does not', async () => {
  const { checkComponentUpdates } = await import('../server/updates.mjs');

  const shapeOnly = await checkComponentUpdates({
    appVersion: '0.2.49',
    control: {
      version: '0.1.101',
      async updateCheck() {
        return {
          ok: true,
          feed: { sequence: 175 },
          engine: { status: 'not-in-feed' },
          shape_engines: [
            { shape: 'glimmer', title: 'Muse-Glimmer 1.5 30B', status: 'current', installed: '0.1.101', offered: '0.1.101' },
            { shape: 'inkling2', title: 'Inkling-2-Mini', status: 'current', installed: '0.1.101', offered: '0.1.101' },
          ],
          control: { installed: '0.1.101', offered: '0.1.101', status: 'current' },
          app: { status: 'not-in-feed' },
        };
      },
    },
  });
  assert.equal(shapeOnly.engine.status, 'current');
  assert.equal(shapeOnly.engine.confirmedCurrent, true);

  const emptyFeed = await checkComponentUpdates({
    appVersion: '0.2.49',
    control: {
      version: '0.1.101',
      async updateCheck() {
        return {
          ok: true,
          feed: { sequence: 175 },
          engine: { status: 'not-in-feed' },
          shape_engines: [],
          control: { installed: '0.1.101', offered: '0.1.101', status: 'current' },
          app: { status: 'not-in-feed' },
        };
      },
    },
  });
  assert.equal(emptyFeed.engine.status, 'current');
  assert.notEqual(emptyFeed.engine.confirmedCurrent, true);
});

test('P0 #12748: startup reconciliation against state.json clears stale update-engine error after CLI strata update', async () => {
  const dir = await mkdtemp(join(tmpdir(), 'strata-12748-cli-'));
  try {
    await writeFile(join(dir, 'native-jobs.json'), JSON.stringify([
      { id: 'cli-err', kind: 'update-engine', state: 'error', startedAt: '2026-12-30T05:00:00Z', summary: 'Interrupted', error: 'The host restarted before completion.' },
      { id: 'cli-pend', kind: 'update-strata', state: 'done', startedAt: '2026-12-30T06:00:00Z', summary: 'Control updated.', result: { enginePending: true } },
    ]), 'utf8');
    const stateFile = join(dir, 'state.json');
    await writeFile(stateFile, JSON.stringify({
      last_check: { at: '2026-12-30T08:00:00Z', engine: null, shapes: {} },
    }), 'utf8');
    const native = createNativeControl({ directory: dir, updateStateFile: stateFile, changed: () => {} });
    try {
      const jobs = native.state().jobs;
      assert.ok(jobs.find(j => j.id === 'cli-err')?.resolvedAt, 'stale update-engine error resolved on startup');
      assert.ok(jobs.find(j => j.id === 'cli-pend')?.resolvedAt, 'stale enginePending resolved on startup');
    } finally {
      await native.close();
    }
  } finally {
    await rm(dir, { recursive: true, force: true });
  }
});
