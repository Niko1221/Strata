import test from 'node:test';
import assert from 'node:assert/strict';
import { activeInstanceEngineVersion, shownEngineVersion, instanceEngineDetails } from '../src/lib/engine-version.ts';

test('About never shows the host placeholder engine version while the real one is still being read', () => {
  assert.equal(shownEngineVersion({ available: false }, 'strata-engine 0.1.0'), undefined);
  assert.equal(shownEngineVersion(null, 'strata-engine 0.1.0'), undefined);
  assert.equal(shownEngineVersion({ available: true, installed: { engine: { version: '0.1.48' } } }, 'strata-engine 0.1.0'), '0.1.48');
  assert.equal(shownEngineVersion({ available: true, installed: { engine: null } }, 'strata-engine 0.1.0'), undefined);
  assert.equal(shownEngineVersion({ available: false }, 'strata-engine 0.1.51'), 'strata-engine 0.1.51');
});

test('#10762: title bar shows active ready default instance shape engine version and falls back to generic when cleared', () => {
  const base = {
    available: true,
    installed: { engine: { version: '0.1.84' } },
    engine: { version: '0.1.84', shapes: [{ component: 'strata-q4-lite', version: '0.1.89' }, { component: 'strata-nemochonk', version: '0.1.88' }] },
  };
  const q4Ready = { id: 'inst-1', status: 'ready', arch: 'qwen4exp_q4_lite', engineVersion: '0.1.89' };
  const q4Loading = { id: 'inst-1', status: 'loading', arch: 'qwen4exp_q4_lite', engineVersion: '0.1.89' };
  const nemoNoField = { id: 'inst-2', status: 'ready', arch: 'nemochonk' };
  assert.equal(shownEngineVersion({ ...base, defaultId: 'inst-1', instances: [q4Ready] }, 'strata-engine 0.1.0'), '0.1.89');
  assert.equal(shownEngineVersion({ ...base, defaultId: null, instances: [q4Ready] }, 'strata-engine 0.1.0'), '0.1.84');
  assert.equal(shownEngineVersion({ ...base, defaultId: 'inst-1', instances: [q4Loading] }, 'strata-engine 0.1.0'), '0.1.84');
  assert.equal(activeInstanceEngineVersion({ ...base, defaultId: 'inst-2', instances: [nemoNoField] }), '0.1.88');
  assert.equal(shownEngineVersion({ ...base, defaultId: 'inst-2', instances: [nemoNoField] }, undefined), '0.1.88');
});

test('Engine details follow the selected instance even when the installed engines differ (#13079)', () => {
  const engine = { version: '0.1.98', shapes: [
    { component: 'strata-q4-lite', version: '0.1.101', backend: 'cuda' },
  ] };
  const q4 = { arch: 'qwen4exp_q4_lite', engineVersion: '0.1.100', backend: 'hip' };
  assert.deepEqual(instanceEngineDetails(q4, engine), { version: '0.1.100', backend: 'hip' });
  assert.deepEqual(instanceEngineDetails({ arch: q4.arch }, engine), { version: '0.1.101', backend: 'cuda' });
  assert.deepEqual(instanceEngineDetails({ metrics: { engine: { backend: 'hip' } } }, engine),
    { version: '0.1.98', backend: 'hip' });
  assert.deepEqual(instanceEngineDetails({}, engine), { version: '0.1.98', backend: undefined });
});
