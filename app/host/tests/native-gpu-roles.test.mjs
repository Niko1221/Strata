/** GPU roles in the host: a load writes the roles and the legacy mirror (Main last), a file that names roles keeps them, a usable GPU is required. */
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { nativeFixture, finishJob } from './helpers/native-fixture.mjs';

const load = async (f, args) => { const done = await finishJob(f.control, f.control.operation('load', { model: 'iq2_xs', ...args }).id); return done; };
const written = (f, done) => JSON.parse(readFileSync(f.control.resolveInstance(done.result.instanceId).configPath, 'utf8'));

test('roles chosen in the screen: Helpers first, Main LAST, Off left out, and "gpu_roles" beside the mirror', async () => {
  const f = nativeFixture();
  try {
    await f.control.refresh(true);
    const done = await load(f, { gpuRoles: { 0: 'main', 1: 'helper' } });
    assert.equal(done.state, 'done', done.error);
    const cfg = written(f, done);
    assert.deepEqual(cfg.gpu, [1, 0], 'card 0 is Main, so it is the last stage');
    assert.equal(cfg.gpu_order, 'as_given');
    assert.deepEqual(cfg.gpu_roles, { 0: 'main', 1: 'helper' });
    assert.equal(cfg.layer_split, 'auto');
    assert.deepEqual(f.control.resolveInstance(done.result.instanceId).gpus, [1, 0]);
    await f.control.unload(done.result.instanceId);
    const one = await load(f, { gpuRoles: { 0: 'off', 1: 'main' } });
    assert.equal(one.state, 'done', one.error);
    const c1 = written(f, one);
    assert.equal(c1.gpu, 1, 'one card is a number, never a list');
    assert.deepEqual(c1.gpu_roles, { 0: 'off', 1: 'main' });
  } finally { await f.cleanup(); }
});

test('an all-off selection is refused before launch', async () => {
  const f = nativeFixture();
  try {
    await f.control.refresh(true);
    const done = await load(f, { gpuRoles: { 0: 'off', 1: 'off' } });
    assert.equal(done.state, 'error');
    assert.match(done.error, /one Main/);
    assert.equal(f.control.state().instances.length, 0);
  } finally { await f.cleanup(); }
});

test('a usable Strix Point iGPU starts a model even with zero dedicated VRAM', async () => {
  const f = nativeFixture();
  try {
    f.setHardware({ ram_gb: 96, engine_vendor: 'amd', gpus: [{
      index: 0, name: 'AMD Radeon 890M', vendor: 'amd', arch: 'gfx1150',
      usable: true, integrated: true, uma: true, dedicated_gb: 0, vram_gb: 0,
    }] });
    await f.control.refresh(true);
    const result = await load(f, { gpuRoles: { 0: 'main' } });
    assert.equal(result.state, 'done', result.error);
    assert.equal(written(f, result).gpu, 0);
    assert.deepEqual(f.control.resolveInstance(result.result.instanceId).gpus, [0]);
  } finally { await f.cleanup(); }
});

const gpu0 = { index: 0, name: 'NVIDIA RTX 4090', bus: '0000:01:00.0', vram_gb: 24, usable: true };
const gpu1 = { index: 1, name: 'NVIDIA RTX 3090', vram_gb: 24, usable: true };
const blocked = [
  { reason: 'no GPU', gpus: [] },
  { reason: 'legacy all-off selection', saved: { gpu: [] } },
  { reason: 'empty legacy GPU field', saved: { gpu: '1,' } },
  { reason: 'CPU placeholder', gpus: [{ index: 0, vendor: 'cpu', name: 'CPU', usable: true }] },
  { reason: 'unknown GPU', args: { gpuRoles: { 4: 'main' } } },
  { reason: 'disabled helper', gpus: [gpu0, { ...gpu1, usable: false }], args: { gpuRoles: { 0: 'main', 1: 'helper' } } },
  { reason: 'replaced GPU', saved: { gpu_cards: { 0: 'RTX 3090|0000:01:00.0' } } },
  { reason: 'GPU on a different bus', saved: { gpu_cards: { 0: 'RTX 4090|0000:02:00.0' } } },
  { reason: 'wrong number of split points', args: { gpus: [0, 1], layerSplit: '12,24' } },
  { reason: 'tuning with a stale GPU', saved: { gpu_cards: { 0: 'RTX 3090' } }, tune: true },
];
for (const { reason, gpus = [gpu0, gpu1], args, saved, tune } of blocked) {
  test(`${reason} leaves the running engine and target config untouched`, async () => {
    const f = nativeFixture();
    try {
      await f.control.refresh(true);
      const current = await load(f, { model: 'iq3_s' });
      assert.equal(current.state, 'done', current.error);
      const launches = () => f.calls.filter(c => c.args[0]?.endsWith('server.py')).length;
      assert.equal(launches(), 1);
      f.setHardware({ ram_gb: 128, gpus });
      const path = join(f.repo, 'strata-iq2_xs.json');
      if (saved) writeFileSync(path, JSON.stringify({ ...JSON.parse(readFileSync(path, 'utf8')), ...saved }));
      const before = readFileSync(path, 'utf8');
      const job = tune ? f.control.operation('tune', { model: 'iq2_xs', profile: 'performance', calibrate: false })
        : f.control.operation('load', { model: 'iq2_xs', ...args });
      const result = await finishJob(f.control, job.id);
      assert.equal(result.state, 'error');
      assert.match(result.error, /graphics card|GPU|layer split/i);
      assert.equal(launches(), 1);
      assert.deepEqual(f.control.state().instances.map(i => i.id), [current.result.instanceId]);
      assert.equal(readFileSync(path, 'utf8'), before);
    } finally { await f.cleanup(); }
  });
}

test('a settings file that names roles keeps them when the screen only suggests cards; a plain card list replaces them', async () => {
  const f = nativeFixture();
  try {
    await f.control.refresh(true);
    const path = join(f.repo, 'strata-iq2_xs.json');
    const config = JSON.parse(readFileSync(path, 'utf8'));
    Object.assign(config, { gpu: [0, 1], gpu_order: 'as_given', gpu_roles: { 0: 'helper', 1: 'main' } });
    writeFileSync(path, JSON.stringify(config));
    await f.control.refresh(true);
    const kept = await load(f, { gpus: [1, 0], gpusFromRecommendation: true });
    assert.equal(kept.state, 'done', kept.error);
    assert.deepEqual(written(f, kept).gpu, [0, 1]);
    await f.control.unload(kept.result.instanceId);
    const picked = await load(f, { gpus: [1] });
    assert.equal(picked.state, 'done', picked.error);
    const cfg = written(f, picked);
    assert.equal(cfg.gpu, 1);
    assert.equal('gpu_roles' in cfg, false, 'a card list picked by hand replaces the roles');
  } finally { await f.cleanup(); }
});

test('a conflicting GPU selection stays visible until the person explicitly chooses roles (#10912)', async () => {
  const f = nativeFixture();
  try {
    await f.control.refresh(true);
    const path = join(f.repo, 'strata-iq2_xs.json');
    const saved = () => JSON.parse(readFileSync(path, 'utf8'));
    const roles = { 0: 'helper', 1: 'main' };
    writeFileSync(path, JSON.stringify({ ...saved(), gpu: 0, gpu_order: 'as_given', gpu_roles: roles, gpus_asked: true }));
    const row = (await f.control.refresh(true)).installed.models.find(m => m.model === 'iq2_xs');
    assert.equal(row.gpu, 0);
    assert.equal(row.gpuOrder, 'as_given');
    assert.deepEqual(row.gpuRoles, roles);

    const kept = await load(f, { gpus: [0, 1], gpusFromRecommendation: true });
    assert.equal(kept.state, 'done', kept.error);
    assert.deepEqual(f.control.resolveInstance(kept.result.instanceId).gpus, [0]);
    assert.equal(saved().gpu, 0);
    assert.deepEqual(saved().gpu_roles, roles);
    await f.control.unload(kept.result.instanceId);

    const picked = await load(f, { gpuRoles: roles });
    assert.equal(picked.state, 'done', picked.error);
    assert.deepEqual(f.control.resolveInstance(picked.result.instanceId).gpus, [0, 1]);
    assert.deepEqual(saved().gpu, [0, 1]);
    assert.equal(saved().gpu_order, 'as_given');
    assert.deepEqual(saved().gpu_roles, roles);
  } finally { await f.cleanup(); }
});

test('roles that make no sense are refused with a plain line', async () => {
  const f = nativeFixture();
  try {
    await f.control.refresh(true);
    const two = await load(f, { gpuRoles: { 0: 'main', 1: 'main' } });
    assert.equal(two.state, 'error');
    assert.match(two.error, /Main, Helper or Off/);
    const nope = await load(f, { gpuRoles: { 5: 'main' } });
    assert.equal(nope.state, 'error');
    assert.match(nope.error, /detected graphics cards/);
  } finally { await f.cleanup(); }
});

test('"Tune this model" keeps a two-card role map exactly as the person set it, in the file and in the engine it starts (#3655)', async () => {
  const f = nativeFixture();
  try {
    await f.control.refresh(true);
    const path = join(f.repo, 'strata-iq2_xs.json');
    const config = JSON.parse(readFileSync(path, 'utf8'));
    Object.assign(config, { gpu: [0, 1], gpu_order: 'as_given', gpu_roles: { 0: 'helper', 1: 'main' }, gpu_cards: { 0: 'RTX 4090', 1: 'RTX 3090' } });
    writeFileSync(path, JSON.stringify(config));
    await f.control.refresh(true);
    const tuned = await finishJob(f.control, f.control.operation('tune', { model: 'iq2_xs', profile: 'performance', calibrate: false }).id);
    assert.equal(tuned.state, 'done', tuned.error);
    const after = JSON.parse(readFileSync(path, 'utf8'));
    for (const key of ['gpu', 'gpu_order', 'gpu_roles', 'gpu_cards']) assert.deepEqual(after[key], config[key], `${key} in the settings file is untouched by Tune`);
    const started = written(f, tuned);
    assert.deepEqual(started.gpu, [0, 1], 'and the engine Tune loads runs on both cards');
    assert.deepEqual(started.gpu_roles, { 0: 'helper', 1: 'main' });
  } finally { await f.cleanup(); }
});
