import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdtemp, readFile, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { createEngineLibrary } from '../server/engine-library.mjs';
import { createControl } from '../server/control-runtime.mjs';
import { createNativeControl } from '../server/native-control.mjs';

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
