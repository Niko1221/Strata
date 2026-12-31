import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdtemp, readFile, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { createEngineLibrary } from '../server/engine-library.mjs';
import { createControl } from '../server/control-runtime.mjs';
import { createNativeControl } from '../server/native-control.mjs';
import { checkComponentUpdates } from '../server/updates.mjs';
import { validateNativeSettings } from '../server/native-settings.mjs';
import { checkRunConfig } from '../server/run-config-check.mjs';

test('#12590/#12641/#12583: shape engine offers expose identity and stage/update routes pass --want-shape without forcing generic qwen engine', async t => {
  const opCalls = [];
  const shapeSha = 'd'.repeat(64);
  const listing = {
    policy_version: 1,
    families: [{
      family: 'shape:hy4',
      engines: [{ family: 'shape:hy4', component: 'strata-hy4', folder: '0.1.98', identity: 'a'.repeat(64), version: '0.1.98', fits: true, active: true, can_delete: false }],
    }],
  };
  const state = { jobs: [], instances: [], installed: { models: [] } };
  const control = {
    engines: async () => listing,
    updateCheck: async () => ({
      engine: { status: 'current', offered: null, download_bytes: 0 },
      shape_engines: [{ shape: 'hy4', component: 'strata-hy4', status: 'available', offered: '0.1.100', identity: shapeSha, download_bytes: 123456 }],
    }),
  };
  const native = {
    state: () => state,
    operation: (...args) => { opCalls.push(args); return { id: 'job-1', kind: args[0] }; },
  };
  const lib = createEngineLibrary({ control, native, pollMs: 60000, fetchReleases: null });
  t.after(lib.close);

  const checked = await lib.act('check', {});
  assert.equal(checked.status, 200);
  assert.equal(checked.body.offers.length, 1);
  assert.equal(checked.body.offers[0].family, 'shape:hy4');
  assert.equal(checked.body.offers[0].identity, shapeSha);

  const inv = await lib.inventory();
  const hy4Group = inv.body.families.find(g => g.family === 'shape:hy4');
  const staged = await lib.act('stage', { family: 'shape:hy4', identity: shapeSha, revision: hy4Group.revision });
  assert.equal(staged.status, 200);
  assert.deepEqual(opCalls, [['update-engine', { stageEngine: shapeSha, family: 'shape:hy4' }]]);

  // control.update passes --want-shape hy4 and does NOT pass --want-engine when wantEngine is false
  const cliArgs = [];
  const ctl = createControl({
    control: { python: 'py', cli: 'strata.py', dir: '.' },
    run: async args => {
      cliArgs.push(args);
      return { code: 0, json: { ok: true, results: [{ component: 'strata-hy4', shape: 'hy4', status: 'installed', changed: true }] }, text: '', stderr: '' };
    },
  });
  await ctl.update({ engine: true, control: false, force: true, wantEngine: false, wantShape: 'hy4' });
  assert.ok(cliArgs[0].includes('--want-shape'));
  assert.equal(cliArgs[0][cliArgs[0].indexOf('--want-shape') + 1], 'hy4');
  assert.ok(!cliArgs[0].includes('--want-engine'));
});

test('#12587: dismissJob marks failed install jobs dismissed, persists to native-jobs.json, and refuses running jobs', async () => {
  const dir = await mkdtemp(join(tmpdir(), 'strata-dismiss-job-'));
  try {
    const failedJob = {
      id: 'fail-install-1',
      catalogId: 'qwen4-compact',
      kind: 'install',
      family: 'qwen4-35b-a3b',
      model: 'Compact',
      state: 'error',
      startedAt: new Date().toISOString(),
      summary: 'Interrupted operation',
      error: 'Download failed.',
      result: null,
    };
    await writeFile(join(dir, 'native-jobs.json'), JSON.stringify([failedJob]), 'utf8');
    const native = createNativeControl({ directory: dir, changed: () => {} });
    try {
      const before = native.state().jobs.find(j => j.id === 'fail-install-1');
      assert.ok(before);
      assert.equal(before.dismissed, undefined);

      const after = native.dismissJob('fail-install-1');
      const dismissed = after.jobs.find(j => j.id === 'fail-install-1');
      assert.equal(dismissed.dismissed, true);

      assert.throws(() => native.dismissJob('nonexistent-id'), /no longer listed/i);
    } finally {
      await native.close();
    }

    // Reload from disk and verify dismissed: true persisted!
    const persisted = JSON.parse(await readFile(join(dir, 'native-jobs.json'), 'utf8'));
    assert.equal(persisted[0].dismissed, true);
    const reloaded = createNativeControl({ directory: dir, changed: () => {} });
    try {
      const job = reloaded.state().jobs.find(j => j.id === 'fail-install-1');
      assert.equal(job.dismissed, true);
    } finally {
      await reloaded.close();
    }
  } finally {
    await rm(dir, { recursive: true, force: true });
  }
});

test('#12655: macOS current Desktop + generic engine still offers Control and all installed shape-engine updates', async t => {
  const ctlId = 'c'.repeat(64);
  const gId = '1'.repeat(64);
  const nId = '2'.repeat(64);
  const qId = '3'.repeat(64);
  const report = {
    feed: { sequence: 173, channel: 'stable' },
    app: { status: 'current', offered: '0.2.47' },
    control: { status: 'available', installed: '0.1.97', offered: '0.1.99', identity: ctlId, download_bytes: 44_000_000 },
    engine: { status: 'current', installed: { version: '0.1.98' }, offered: { version: '0.1.98' }, download_bytes: 0 },
    shape_engines: [
      { shape: 'glimmer', title: 'Muse-Glimmer 1.5 30B', component: 'strata-glimmer', status: 'available', installed: '0.1.97', offered: '0.1.99', identity: gId, download_bytes: 1_000_000 },
      { shape: 'nemochonk', title: 'NemoChonk-Nano-95B-A7B', component: 'strata-nemochonk', status: 'available', installed: '0.1.97', offered: '0.1.99', identity: nId, download_bytes: 3_000_000 },
      { shape: 'q4_lite', title: 'Qwen4-35B-A3B', component: 'strata-q4-lite', status: 'available', installed: '0.1.97', offered: '0.1.99', identity: qId, download_bytes: 4_000_000 },
    ],
  };
  const control = {
    version: '0.1.97',
    updateCheck: async () => report,
    engines: async () => ({
      policy_version: 1,
      families: [
        { family: 'qwen', engines: [{ family: 'qwen', folder: '0.1.98', version: '0.1.98', fits: true, active: true, can_delete: false }] },
        { family: 'shape:glimmer', engines: [{ family: 'shape:glimmer', folder: '0.1.97', version: '0.1.97', fits: true, active: true, can_delete: false }] },
        { family: 'shape:nemochonk', engines: [{ family: 'shape:nemochonk', folder: '0.1.97', version: '0.1.97', fits: true, active: true, can_delete: false }] },
        { family: 'shape:q4_lite', engines: [{ family: 'shape:q4_lite', folder: '0.1.97', version: '0.1.97', fits: true, active: true, can_delete: false }] },
      ],
    }),
  };
  const appUpdater = { check: async () => ({ available: false, version: '0.2.47' }) };
  const result = await checkComponentUpdates({ control, appUpdater, appVersion: '0.2.47' });
  assert.equal(result.strata.status, 'available');
  assert.equal(result.strata.latestVersion, '0.1.99');
  assert.equal(result.strata.review.component, 'control');
  assert.equal(result.strata.review.canStage, true);
  assert.equal(result.engine.status, 'available');
  assert.equal(result.engine.canInstall, true);
  assert.match(result.engine.message, /Muse-Glimmer/);
  assert.match(result.engine.message, /NemoChonk/);
  assert.match(result.engine.message, /Qwen4/);

  // And Models -> Engines lists all 3 shape offers with valid 64-hex identities
  const lib = createEngineLibrary({ control, native: { state: () => ({ jobs: [], instances: [], installed: { models: [] } }), operation: () => ({}) }, pollMs: 60000, fetchReleases: null });
  t.after(lib.close);
  const checked = await lib.act('check', {});
  assert.equal(checked.status, 200);
  assert.equal(checked.body.offers.length, 3);
  assert.deepEqual(checked.body.offers.map(o => o.identity).sort(), [gId, nId, qId].sort());
});

test('fresh shape-engine install (status: installed) reports install note instead of already up to date', async () => {
  const dir = await mkdtemp(join(tmpdir(), 'strata-install-summary-'));
  try {
    const note = 'Engine for Tencent Hy4.1-Flash 0.1.100 (cuda) is installed.';
    const control = {
      version: '0.1.100',
      control: { python: 'py', cli: 'strata.py', dir },
      readSnapshot: async () => ({ hardware: {}, models: [], installed: { models: [] }, engine: { usable: true }, updates: {} }),
      update: async () => ({ ok: true, results: [{ component: 'strata-hy4', shape: 'hy4', status: 'installed', changed: true, note }] }),
    };
    const native = createNativeControl({ directory: dir, control, changed: () => {} });
    try {
      const job = native.operation('update-engine', { family: 'shape:hy4' });
      const deadline = Date.now() + 5000;
      let cur = native.state().jobs.find(j => j.id === job.id);
      while (cur && cur.state === 'running' && Date.now() < deadline) {
        await new Promise(r => setTimeout(r, 25));
        cur = native.state().jobs.find(j => j.id === job.id);
      }
      assert.equal(cur.state, 'done');
      assert.equal(cur.summary, note);
    } finally {
      await native.close();
    }
  } finally {
    await rm(dir, { recursive: true, force: true });
  }
});

test('#12672 & #12675: NemoChonk native settings strip forbidden penalties and run-config-check allows api_key_env', () => {
  const nemoOut = validateNativeSettings(
    { sampling: { temperature: 0.6, top_p: 0.95, repetition_penalty: 1.1, frequency_penalty: 0.1, presence_penalty: 0.2 } },
    { arch: 'nemochonk', exe: 'component:strata-nemochonk' },
  );
  assert.deepEqual(nemoOut.sampling, { temperature: 0.6, top_p: 0.95 });

  const qwenOut = validateNativeSettings(
    { sampling: { temperature: 0.7, repetition_penalty: 1.1 } },
    { arch: 'qwen4exp_q4_lite', exe: 'component:strata-q4-lite' },
  );
  assert.equal(qwenOut.sampling.repetition_penalty, 1.1);

  const cfgCheck = checkRunConfig(JSON.stringify({ exe: 'component:strata-engine', api_key_env: 'STRATA_API_KEY', args: ['--model', 'm.gguf'] }));
  assert.equal(cfgCheck.ok, true);
  assert.equal(cfgCheck.issues.length, 0);
});
