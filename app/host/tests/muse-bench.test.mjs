import test from 'node:test';
import assert from 'node:assert/strict';
import { resolve } from 'node:path';
import { benchmark, presets } from '../server/muse-bench.mjs';

const env = { STRATA_MUSE_PYTHON: resolve('python'), STRATA_MUSE_SCRIPT: resolve('muse_bench.py'),
  STRATA_MUSE_ENGINE: resolve('runner'), STRATA_MUSE_MOE4: resolve('a model.gguf'), STRATA_MUSE_DEVICE: '1' };

test('Muse benchmark exposes only configured local presets', async () => {
  assert.deepEqual(presets({}), []);
  assert.deepEqual(presets(env), ['moe4']);
  await assert.rejects(benchmark('../model', '', env), /Unknown/);
});

test('Muse benchmark forwards fixed paths and serializes launches', async () => {
  const result = await benchmark('moe4', '', env, async (python, args) => {
    assert.equal(python, env.STRATA_MUSE_PYTHON);
    assert.deepEqual(args.slice(-4), ['--model-path', env.STRATA_MUSE_MOE4, '--device', '1']);
    await assert.rejects(benchmark('moe4', '', env), /already running/);
    return { stdout: '{"tokens":[27,157938,1165,82]}' };
  });
  assert.equal(result.tokens.length, 4);
});

test('text is kept out of the process command line', async () => {
  await benchmark('moe4', '東京は', env, async (_, args, options) => {
    assert.equal(options.env.STRATA_MUSE_INPUT, '東京は');
    assert.ok(!args.join(' ').includes('東京は'));
    assert.ok(args.includes('--prompt-env'));
    return {stdout: '{"text":"日本"}'};
  });
});

test('VRAM-only preset propagates to the Terminal', async () => {
  await benchmark('moe4', '', {...env, STRATA_MUSE_VRAM_ONLY: '1'}, async (_, args) => {
    assert.ok(args.includes('--vram-only'));
    assert.ok(!args.includes('--ram-budget-mib'));
    return {stdout: '{}'};
  });
});

test('Julietta has a separate preset and shares the compact GGUF', async () => {
  const local = {...env, STRATA_MUSE_DENSE: resolve('dense.gguf'), STRATA_MUSE_JULIETTA_LAYER0: resolve('layer0.mgjt')};
  assert.deepEqual(presets(local), ['dense', 'moe4', 'julietta']);
  assert.deepEqual(presets({...local, STRATA_MUSE_JULIETTA_LAYER0: 'relative'}), ['dense', 'moe4']);
  assert.deepEqual(presets({...local, STRATA_MUSE_MOE4: ''}), ['dense']);
  for (const key of presets(local)) {
    await benchmark(key, '', local, async (_, args) => {
      assert.equal(args[args.indexOf('--model-path') + 1], key === 'dense' ? local.STRATA_MUSE_DENSE : local.STRATA_MUSE_MOE4);
      assert.equal(args.includes('--julietta-layer0'), key === 'julietta');
      assert.equal(args.includes(local.STRATA_MUSE_JULIETTA_LAYER0), key === 'julietta');
      return {stdout: '{}'};
    });
  }
});
