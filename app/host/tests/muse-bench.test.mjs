import test from 'node:test';
import assert from 'node:assert/strict';
import { resolve } from 'node:path';
import { benchmark, presets } from '../server/muse-bench.mjs';

const env = { STRATA_MUSE_PYTHON: resolve('python'), STRATA_MUSE_SCRIPT: resolve('muse_bench.py'),
  STRATA_MUSE_ENGINE: resolve('runner'), STRATA_MUSE_MOE4: resolve('a model.gguf'), STRATA_MUSE_DEVICE: '1' };

test('the installed native client resolves both worker paths inside Control and the selected CUDA component', async () => {
  const {localRuntime} = await import('../server/muse-bench.mjs');
  const options = {...env, STRATA_PACKAGED:'1', STRATA_NATIVE_ONLY:'1', STRATA_MUSE_DSV41_1214:resolve('pack')};
  const bundle = {dir:resolve('control'),python:resolve('control/python/python.exe')};
  const engine = {id:'strata-engine',backend:'cuda',root:resolve('cuda'),exe:resolve('cuda/strata.exe'),entrypoint:'strata.exe'};
  const control = {engine:async ({backend})=>{ assert.equal(backend,'cuda'); return {usable:true,engine}; }};
  const resolved = await localRuntime(bundle,control,options);
  assert.deepEqual(presets(resolved),['moe4','dsv41-1214']);
  assert.equal(resolved.STRATA_MUSE_ENGINE,engine.exe);
  assert.equal(resolved.STRATA_MUSE_SCRIPT,resolve('control/strata_cli/muse_bench.py'));
  assert.equal(resolved.STRATA_MUSE_PYTHON,bundle.python);
  assert.equal(options.STRATA_MUSE_ENGINE,env.STRATA_MUSE_ENGINE);
  for (const bad of [{exe:resolve('other/strata.exe')},{backend:'cpu'},{id:'external'},{entrypoint:'../strata.exe'}]) {
    const runtime=await localRuntime(bundle,{engine:async()=>({usable:true,engine:{...engine,...bad}})},options);
    assert.deepEqual(presets(runtime),[]);
  }
  const runtime=await localRuntime(bundle,{engine:async()=>({usable:false,engine})},options);
  assert.deepEqual(presets(runtime),[]);
});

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

test('Julietta proposals use only an opted-in, absolute, host-configured sidecar', async () => {
  const local = {
    ...env, STRATA_MUSE_DENSE: resolve('dense.gguf'),
    STRATA_MUSE_JULIETTA_LAYER0: resolve('layer0.mgjt'),
    STRATA_MUSE_JULIETTA_DRAFT: resolve('下書き weights.bin'),
  };
  assert.deepEqual(presets(local), ['dense', 'moe4', 'julietta', 'dense-draft', 'moe4-draft']);
  assert.deepEqual(presets({...local, STRATA_MUSE_MOE4: ''}), ['dense', 'dense-draft']);
  for (const path of [undefined, '', 'relative', resolve('bad')+'\0', 123]) {
    const bad = {...local, STRATA_MUSE_JULIETTA_DRAFT: path};
    assert.deepEqual(presets(bad), ['dense', 'moe4', 'julietta']);
    await assert.rejects(benchmark('moe4-draft', '', bad, assert.fail), /Unknown/);
  }
  for (const key of ['julietta-draft', '../mine', local.STRATA_MUSE_JULIETTA_DRAFT]) {
    await assert.rejects(benchmark(key, '', local, assert.fail), /Unknown/);
  }
  for (const key of presets(local)) {
    for (const prompt of ['', '東京は']) {
      await benchmark(key, prompt, local, async (_, args) => {
        const draft = key.endsWith('-draft');
        assert.equal(args.includes('--prompt-env'), Boolean(prompt));
        assert.equal(args[args.indexOf('--model-path') + 1], key.startsWith('dense') ? local.STRATA_MUSE_DENSE : local.STRATA_MUSE_MOE4);
        assert.equal(args.includes('--julietta-layer0'), key === 'julietta');
        assert.equal(args.includes('--julietta-draft'), draft);
        assert.equal(args.includes(local.STRATA_MUSE_JULIETTA_DRAFT), draft);
        if (draft) assert.equal(args[args.indexOf('--julietta-draft') + 1], local.STRATA_MUSE_JULIETTA_DRAFT);
        return {stdout: '{}'};
      });
    }
  }
});
