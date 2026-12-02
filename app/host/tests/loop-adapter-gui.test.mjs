import test from 'node:test';
import assert from 'node:assert/strict';
import { LOOP_ADAPTER_SPEC, loopAdapterStatus } from '../server/loop-adapter.mjs';
import { NATIVE_FIELDS } from '../server/native-settings.mjs';
import { nativeServingPolicy, servingSettingsView, applyServingPatch } from '../server/native-serving-policy.mjs';

test('Looped Qwen3.8-Flash-Next fields are exposed only for q38 models', () => {
  const q38Policy = nativeServingPolicy({ family: 'qwen' }, 'qwen');
  const q38View = servingSettingsView({}, q38Policy, NATIVE_FIELDS);
  const passesField = q38View.fields.find(f => f.id === 'qwen38_loop_passes');
  const cudaField = q38View.fields.find(f => f.id === 'qwen38_loop_cuda_profile');
  assert.equal(passesField?.supported, true);
  assert.equal(cudaField?.supported, true);

  const inkPolicy = nativeServingPolicy({ arch: 'inkling2_loop' }, 'inkling-2-mini');
  const inkView = servingSettingsView({}, inkPolicy, NATIVE_FIELDS);
  assert.equal(inkView.fields.find(f => f.id === 'qwen38_loop_passes')?.supported, false);
});

test('applyServingPatch writes and removes --loop-adapter, --loop-passes, and STRATA_LOOP_CUDA_CFG cleanly', () => {
  const enabled = applyServingPatch(
    { args: ['--kv', 'int8'] },
    { qwen38_loop_passes: '2', qwen38_loop_cuda_profile: 'rh_evolved' },
  );
  assert.ok(enabled.args.includes('--loop-adapter'));
  assert.ok(enabled.args.includes('--loop-passes'));
  assert.equal(enabled.args[enabled.args.indexOf('--loop-passes') + 1], '2');
  assert.equal(enabled.env?.STRATA_LOOP_CUDA_CFG, LOOP_ADAPTER_SPEC.defaultCudaCfg);

  const disabled = applyServingPatch(enabled, { qwen38_loop_passes: 'off', qwen38_loop_cuda_profile: 'baseline' });
  assert.equal(disabled.args.includes('--loop-adapter'), false);
  assert.equal(disabled.args.includes('--loop-passes'), false);
  assert.equal(disabled.env?.STRATA_LOOP_CUDA_CFG, 'baseline');
});

test('loopAdapterStatus reports pinned repo, commit, and expected SHA-256', () => {
  const st = loopAdapterStatus();
  assert.equal(st.repo, 'alesha-pro/Looped-Qwen3.8-Flash-Next');
  assert.equal(st.commit, '6dd1db3e9e66ae80e29cfc816f604cc0960e0cec');
  assert.equal(st.expectedBytes, 280990961);
  assert.equal(st.sha256, '021b46c882468bd623b81a887ebd3ed2dcbc4c3a00a53e1ebb3b7c1d21230602');
});
