/** Respect the Host's native-only or external adapter catalog during local import. */
import test from 'node:test';
import assert from 'node:assert/strict';
import { transform } from 'esbuild';
import { readFile } from 'node:fs/promises';

const source = await readFile(new URL('../src/lib/strata-engine-backend.ts', import.meta.url), 'utf8');
const { code } = await transform(source, { loader: 'ts', format: 'esm' });
const { offersExternalBackends, resolveStrataEngineBackend, pinStrataEngineBackend } = await import(
  `data:text/javascript;base64,${Buffer.from(code).toString('base64')}`
);

test('PQ2_0 local GGUF resolves to PrismML without a hint', () => {
  assert.equal(resolveStrataEngineBackend({ local: {}, quant: 'PQ2_0' }), 'PrismML');
  assert.equal(resolveStrataEngineBackend({ local: {}, quant: 'PTQ1_0' }), 'TurboQuant');
  assert.equal(resolveStrataEngineBackend({ local: {}, quant: 'Q4_K_M' }), null);
  assert.equal(resolveStrataEngineBackend({ quant: 'PQ2_0' }), null);
});

test('explicit Load with Strata hint wins over quant', () => {
  assert.equal(resolveStrataEngineBackend({ local: {}, quant: 'Q4_K_M' }, 'PrismML'), 'PrismML');
  assert.equal(resolveStrataEngineBackend({ local: {}, quant: 'PQ2_0' }, 'TurboQuant'), 'TurboQuant');
});

test('pinStrataEngineBackend sets runtime.backend for Hikari', () => {
  const doc = { beginner: {}, expert: { 'ctx.length': '32K' } };
  const pinned = pinStrataEngineBackend(doc, { local: true, quant: 'PQ2_0' });
  assert.equal(pinned.expert['runtime.backend'], 'PrismML');
  assert.equal(pinned.expert['ctx.length'], '32K');
  assert.notEqual(pinned, doc);
  assert.equal(pinStrataEngineBackend(pinned, { local: true, quant: 'PQ2_0' }), pinned);
});

test('the BasinKV import choice uses FP16 without changing the normal fallback', () => {
  const doc = { expert: { 'ctx.kType': 'Q8_0', 'ctx.vType': 'Inherit' } };
  const variant = { local: true, quant: 'Q4_K_M' };
  assert.equal(pinStrataEngineBackend(doc, variant), doc);
  assert.deepEqual(pinStrataEngineBackend(doc, variant, 'BasinKV').expert, {
    'runtime.backend': 'BasinKV', 'ctx.kType': 'FP16', 'ctx.vType': 'FP16',
  });
});

test('native-only import ignores stale adapter choices and does not pin PQ2_0 or PTQ1_0', () => {
  assert.equal(offersExternalBackends(null), false);
  assert.equal(offersExternalBackends({ expert: [] }), false);
  for (const value of ['Automatic', 'PrismML', 'TurboQuant', 'BasinKV']) {
    const engine = { expert: [{ id: 'runtime.backend', options: ['Automatic'], value }] };
    const allowed = offersExternalBackends(engine);
    assert.equal(allowed, false);
    const doc = Object.freeze({ expert: Object.freeze({ 'runtime.backend': value, 'ctx.kType': 'Q8_0' }) });
    for (const quant of ['PQ2_0', 'PTQ1_0', 'Q4_K_M']) {
      const variant = { local: true, quant };
      assert.equal(resolveStrataEngineBackend(variant, undefined, allowed), null);
      assert.equal(resolveStrataEngineBackend(variant, value, allowed), null);
      assert.equal(pinStrataEngineBackend(doc, variant, value, allowed), doc);
    }
  }
});

test('adapter-capable catalogs still accept explicit runtime choices', () => {
  const choices = ['Automatic', 'PrismML', 'TurboQuant', 'BasinKV'];
  const allowed = offersExternalBackends({ expert: [{ id: 'runtime.backend', options: choices }] });
  assert.equal(allowed, true);
  assert.equal(resolveStrataEngineBackend({ local: true, quant: 'PQ2_0' }, 'TurboQuant', allowed), 'TurboQuant');
});
