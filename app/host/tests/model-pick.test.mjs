import test from 'node:test';
import assert from 'node:assert/strict';
import { isModelPick, modelUnavailable } from '../src/lib/model-pick.ts';

const version = { id: 'swift-iq2_xs', sourceFamily: 'swift', model: 'IQ2_XS', fit_gb: 39.2 };
const native = {
  available: true,
  hardware: { ram_gb: 32, gpus: [{index: 0, name: 'RTX', vram_gb: 12, usable: true, vendor: 'nvidia'}] },
  catalog: {
    families: [{ family: 'swift' }, { family: 'qwen' }],
    recommendation: { family: 'swift', model: 'IQ2_XS' },
  },
};

test('a system pick matches the precise source and quantization, excluding custom builds', () => {
  assert.equal(isModelPick(version, native), true);
  assert.equal(isModelPick({ ...version, sourceFamily: 'qwen' }, native), false);
  assert.equal(isModelPick({ ...version, model: 'IQ3_XXS' }, native), false);
  assert.equal(isModelPick({ ...version, custom: true }, native), false);
  assert.equal(isModelPick(version, { catalog: null }), false);
  assert.equal(isModelPick(version, { catalog: { ...native.catalog, recommendation: null } }), false);
});

test('unsupported versions never receive a recommendation, including stale catalog picks', () => {
  for (const extra of [
    { needsNewerEngine: true }, { engine_has_program: false }, { offered: false },
    { qwen4: { engine_exists: false } }, { ling32: { engine_exists: false } },
    { nemochonk: { shipped: false } }, { nemochonk: { engine_exists: false } },
  ]) {
    const candidate = { ...version, ...extra };
    assert.equal(isModelPick(candidate, native), false);
    assert.ok(modelUnavailable(candidate, native));
  }
  const unavailable = { catalog: { ...native.catalog, families: [{ family: 'swift', available: false, unavailable_reason: 'Not supported' }] } };
  assert.equal(isModelPick(version, unavailable), false);
  assert.equal(modelUnavailable(version, unavailable), 'Not supported');
  assert.equal(isModelPick(version, { ...native, engine: { usable: false } }), false);
});

test('an installed legacy version can still run but will never be suggested for download', () => {
  const local = { ...native, installed: { models: [{ model: version.id, ready: true }] } };
  const legacy = { ...version, offered: false };
  assert.equal(isModelPick(legacy, local), false);
  assert.equal(modelUnavailable(legacy, local), null);
  const unsupported = { ...legacy, sourceFamily: 'nemochonk', offered_note: 'Unsupported backend' };
  assert.equal(modelUnavailable(unsupported, local), 'Unsupported backend');
});

test('badges use confirmed runtime capacity and distinguish a weight fit from SSD traffic', async () => {
  const {expectedSsdGb, modelHardware} = await import('../src/lib/model-pick.ts');
  assert.equal(isModelPick(version, {...native, hardware:null}), false);
  assert.equal(isModelPick({...version, fit_gb:null}, native), false);
  assert.equal(isModelPick({...version, fit_gb:46}, native), false);
  assert.equal(expectedSsdGb({...version, experts_gb:35.5}, native), 8);
  assert.equal(expectedSsdGb(version, native), 0);
  for (const name of ['AMD Radeon 880M', 'AMD Radeon 890M']) {
    const hardware = {ram_gb:24, gpus:[{name, index:0, vram_gb:12.5, dedicated_gb:.5, usable:true, vendor:'amd'}]};
    assert.equal(modelHardware({...native, hardware}).vram_gb, .5);
    assert.equal(isModelPick({...version, fit_gb:29.6}, {...native, hardware}), false);
  }
});
