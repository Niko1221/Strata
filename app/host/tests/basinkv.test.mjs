import assert from 'node:assert/strict';
import test from 'node:test';
import { basinKvArgs, basinKvDevice, basinKvHostBytes } from '../server/basinkv.mjs';
import { buildArgs } from '../server/supervisor.mjs';
import { findLocalBackend, LOCAL_BACKENDS, localBackendChoice, requireRuntimeKv, verifyLocalBackendSource } from '../server/local-backends.mjs';

const base = { context: 65536, parallel: 1, flashAttention: true, gpuLayers: 999 };
const geometry = {
  'general.architecture': 'qwen35moe',
  'qwen35moe.block_count': 4,
  'qwen35moe.context_length': 131072,
  'qwen35moe.attention.head_count': 16,
  'qwen35moe.attention.head_count_kv': [0, 0, 0, 2],
  'qwen35moe.attention.key_length': 256,
  'qwen35moe.attention.value_length': 256,
  'qwen35moe.full_attention_interval': 4,
};

test('BasinKV is an explicit fixed Windows profile with bounded graph pages and INT8 host backing', () => {
  assert.equal(localBackendChoice(), 'Automatic');
  assert.equal(localBackendChoice([{ id: 'runtime.backend', value: 'BasinKV' }]), 'BasinKV');
  assert.deepEqual(basinKvArgs(base), [
    '--oasiskv', '--oasiskv-resident', '2048', '--oasiskv-cap', '8',
    '--oasiskv-index', 'quest', '--oasiskv-alpha', '0.25',
    '--oasiskv-kv-quant', 'int8', '--no-context-shift',
  ]);
  assert.throws(() => basinKvArgs({ ...base, parallel: 2 }), /one parallel slot/);
  assert.throws(() => basinKvArgs({ ...base, flashAttention: false }), /Flash Attention/);
  assert.throws(() => basinKvArgs({ ...base, gpuLayers: 0 }), /GPU layer placement/);
  assert.throws(() => basinKvArgs({ ...base, context: 262144 }), /128K/);
});

test('BasinKV charges the full validated cache to host admission', () => {
  assert.equal(basinKvHostBytes(geometry, base.context), 134217728);
  assert.equal(basinKvHostBytes({ ...geometry, 'qwen35moe.attention.head_count_kv': 2 }, base.context), 134217728);
  assert.throws(() => basinKvHostBytes({ ...geometry, 'qwen35moe.attention.head_count_kv': [0, 2] }, base.context), /geometry/);
  assert.throws(() => basinKvHostBytes({ ...geometry, 'qwen35moe.attention.head_count_kv': [1, 0, 0, 2] }, base.context), /geometry/);
  assert.throws(() => basinKvHostBytes(geometry, 262144), /context limit/);
  assert.throws(() => basinKvHostBytes({ ...geometry, 'general.architecture': 'deepseek2' }, base.context), /Qwen3.6/);
});

test('BasinKV rejects foreign source pins and is unavailable outside Windows', () => {
  const def = LOCAL_BACKENDS.BasinKV;
  const approved = def.versions[def.packageVersion];
  const manifest = {
    schema: 1, backend: def.id, target: 'windows-x86_64-cuda-sm120a', version: def.packageVersion,
    cacheTypes: ['f16'], releaseQualified: false,
    source: { repository: def.repository, commit: approved.commit, basinCommit: approved.basinCommit,
      dirty: true, patches: structuredClone(approved.patchFiles) },
  };
  assert.deepEqual(verifyLocalBackendSource(manifest, 'BasinKV').patchFiles, approved.patchFiles);
  manifest.source.basinCommit = '0'.repeat(40);
  assert.throws(() => verifyLocalBackendSource(manifest, 'BasinKV'), /reviewed Windows build/);
  assert.equal(findLocalBackend('BasinKV', { platform: 'linux' }), null);
  assert.throws(() => requireRuntimeKv(manifest, { k: 'f16', v: 'q8_0' }), /q8_0 V cache/);
});

test('the local server launcher sends BasinKV flags only for the explicit FP16 profile', () => {
  const config = {
    beginner: { contextLength: '64K' },
    expert: [
      { id: 'runtime.backend', value: 'BasinKV' },
      { id: 'ctx.kType', value: 'FP16' },
      { id: 'ctx.vType', value: 'FP16' },
    ],
  };
  const modelPath = 'model.gguf';
  const options = { modelPath, config, port: 28133 };
  const flags = buildArgs(options);
  assert.deepEqual(flags.slice(-basinKvArgs(base).length), basinKvArgs(base));
  assert.equal(flags[flags.indexOf('-ctk') + 1], 'f16');
  assert.equal(flags[flags.indexOf('-ctv') + 1], 'f16');
  assert.throws(() => buildArgs({ ...options, config: { ...config, expert: config.expert.slice(0, 1) } }), /FP16/);
  assert.ok(!buildArgs({ ...options, config: { ...config, expert: config.expert.slice(1) } }).includes('--oasiskv'));
});

test('the Windows companion selects only a visible SM120a card', async () => {
  const old = 'GPU-71000000-cafe-4ef0-89ff-100000000000';
  const supported = 'GPU-52345678-1234-1111-2222-123456789abc';
  const query = async () => ({ stdout: [old + ', 8.6', supported + ', 12.0'].join('\n') });
  assert.equal(await basinKvDevice({}, query), supported);
  await assert.rejects(basinKvDevice({ CUDA_VISIBLE_DEVICES: old }, query), /SM120a/);
  await assert.rejects(basinKvDevice({}, async () => { throw new Error('missing driver'); }), /SM120a/);
});
