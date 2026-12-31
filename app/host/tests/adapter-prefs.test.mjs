import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import {
  DEFAULT_ADAPTER_PREFS,
  discoverAdapters,
  inspectSm120AbbaStatus,
  resolveAdapterLaunchFlags,
  validateAdapterPrefs,
} from '../server/adapter-prefs.mjs';

test('validateAdapterPrefs accepts valid preferences and rejects invalid values', () => {
  assert.deepEqual(validateAdapterPrefs({}), DEFAULT_ADAPTER_PREFS);
  assert.deepEqual(
    validateAdapterPrefs({ enabled: true, adapterPath: '  D:/a/model.safetensors  ', scale: 0.8, effortGate: 'always' }),
    { enabled: true, adapterPath: 'D:/a/model.safetensors', scale: 0.8, effortGate: 'always' },
  );
  assert.throws(() => validateAdapterPrefs({ effortGate: 'invalid' }), /effort gate/);
  assert.throws(() => validateAdapterPrefs({ scale: 2.5 }), /scale/);
  assert.throws(() => validateAdapterPrefs({ scale: -0.1 }), /scale/);
  assert.throws(() => validateAdapterPrefs({ adapterPath: 'bad\npath' }), /invalid/);
});

test('discoverAdapters finds safetensors files up to 1 child level and skips missing dirs', () => {
  const base = mkdtempSync(join(tmpdir(), 'strata-adapt-test-'));
  try {
    mkdirSync(join(base, 'sub'), { recursive: true });
    writeFileSync(join(base, 'alpha.safetensors'), 'a');
    writeFileSync(join(base, 'sub', 'beta.safetensors'), 'bb');
    writeFileSync(join(base, 'ignore.txt'), 'no');

    const found = discoverAdapters([base, join(base, 'missing-dir')]);
    assert.deepEqual(found.map(x => x.name), ['alpha.safetensors', 'beta.safetensors']);
    assert.equal(found[0].sizeBytes, 1);
    assert.equal(found[1].sizeBytes, 2);
  } finally {
    rmSync(base, { recursive: true, force: true });
  }
});

test('resolveAdapterLaunchFlags gates on enabled, glimmer family, and reasoning effort', () => {
  const prefs = { enabled: true, adapterPath: '/a/tl.safetensors', scale: 1.0, effortGate: 'high-xhigh' };
  assert.deepEqual(resolveAdapterLaunchFlags(prefs, { family: 'glimmer', effort: 'high' }), ['--rank1-adapter', '/a/tl.safetensors', '--rank1-scale', '1']);
  assert.deepEqual(resolveAdapterLaunchFlags(prefs, { family: 'Muse-Glimmer', effort: 'xhigh' }), ['--rank1-adapter', '/a/tl.safetensors', '--rank1-scale', '1']);
  assert.deepEqual(resolveAdapterLaunchFlags(prefs, { family: 'glimmer', effort: 'low' }), []);
  assert.deepEqual(resolveAdapterLaunchFlags(prefs, { family: 'glimmer', effort: 'medium' }), []);
  assert.deepEqual(resolveAdapterLaunchFlags(prefs, { family: 'qwen4', effort: 'high' }), []);
  assert.deepEqual(resolveAdapterLaunchFlags({ ...prefs, effortGate: 'always' }, { family: 'glimmer', effort: 'low' }), ['--rank1-adapter', '/a/tl.safetensors', '--rank1-scale', '1']);
  assert.deepEqual(resolveAdapterLaunchFlags({ ...prefs, effortGate: 'off' }, { family: 'glimmer', effort: 'high' }), []);
  assert.deepEqual(resolveAdapterLaunchFlags({ ...prefs, enabled: false }, { family: 'glimmer', effort: 'high' }), []);
});

test('inspectSm120AbbaStatus reads Qwen4 profiles strictly read-only', () => {
  const base = mkdtempSync(join(tmpdir(), 'strata-sm120-test-'));
  try {
    writeFileSync(join(base, 'qwen4-mtp.json'), JSON.stringify({ env: { STRATA_SM120_QWEN4_OPS: '0' } }));
    writeFileSync(join(base, 'qwen4-dflash2.json'), JSON.stringify({ env: {} }));
    writeFileSync(join(base, 'other.json'), JSON.stringify({ env: { STRATA_SM120_QWEN4_OPS: '1' } }));

    const st = inspectSm120AbbaStatus(base, { gpus: [{ name: 'NVIDIA GeForce RTX 5080' }] });
    assert.equal(st.isSm120, true);
    assert.deepEqual(st.profiles, [
      { name: 'qwen4-dflash2.json', sm120Qwen4Ops: 'default' },
      { name: 'qwen4-mtp.json', sm120Qwen4Ops: '0' },
    ]);

    const non50 = inspectSm120AbbaStatus(base, { gpus: [{ name: 'NVIDIA GeForce RTX 4090' }] });
    assert.equal(non50.isSm120, false);
  } finally {
    rmSync(base, { recursive: true, force: true });
  }
});
