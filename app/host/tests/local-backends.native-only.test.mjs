import test from 'node:test';
import assert from 'node:assert/strict';

async function profile(value) {
  const saved = process.env.STRATA_NATIVE_ONLY;
  try {
    if (value === undefined) delete process.env.STRATA_NATIVE_ONLY;
    else process.env.STRATA_NATIVE_ONLY = value;
    return await import(`../server/local-backends.mjs?profile=${value}`);
  } finally {
    if (saved === undefined) delete process.env.STRATA_NATIVE_ONLY;
    else process.env.STRATA_NATIVE_ONLY = saved;
  }
}

test('native-only excludes all adapters without rewriting saved choices or triggering automatic PrismML selection', async () => {
  const compat = await profile(undefined);
  const native = await profile('1');
  assert.deepEqual(Object.keys(native.LOCAL_BACKENDS), []);
  assert.equal(native.localBackendChoice(), 'NativeOnly');
  assert.equal(compat.localBackendChoice(), 'Automatic');
  const names = Object.keys(compat.LOCAL_BACKENDS);
  assert.ok(names.includes('PrismML') && names.includes('TurboQuant'));
  assert.ok(names.some(name => compat.LOCAL_BACKENDS[name].id === 'basinkv'));
  for (const name of names) {
    const settings = Object.freeze([Object.freeze({id:'runtime.backend', value:name})]);
    assert.equal(native.localBackendChoice(settings), 'NativeOnly');
    assert.equal(native.isLocalBackend(name), false);
    assert.throws(() => native.findLocalBackend(name), /unsupported.*native-only/i);
    assert.throws(() => native.verifyLocalBackendSource(null, name), /unsupported.*native-only/i);
    await assert.rejects(native.verifyLocalBackend(null, name), /unsupported.*native-only/i);
    assert.equal(compat.localBackendChoice(settings), name);
    assert.equal(compat.isLocalBackend(name), true);
  }
  assert.throws(() => native.localBackendChoice([{id:'runtime.backend', value:'unknown'}]), /Unknown/);
  assert.deepEqual((await profile('0')).LOCAL_BACKENDS, compat.LOCAL_BACKENDS);
});
