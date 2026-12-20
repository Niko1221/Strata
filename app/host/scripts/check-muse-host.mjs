// Local CUDA integration check using muse_compact_fixture.py --host-fixture.
import { execFile } from 'node:child_process';
import { promisify } from 'node:util';
import { resolve, join } from 'node:path';
import assert from 'node:assert/strict';
import { benchmark, presets } from '../server/muse-bench.mjs';

const [python, engine, fixture, gpus = '0,1'] = process.argv.slice(2);
const auto = gpus === 'auto';
if (!fixture || !auto && !/^\d+,\d+$/.test(gpus)) {
  throw new Error('Expected python, engine, fixture directory and optional GPU pair or auto');
}
const terminal = resolve(import.meta.dirname, '../../../terminal');
const env = {
  STRATA_MUSE_PYTHON: resolve(python),
  STRATA_MUSE_SCRIPT: join(terminal, 'strata_cli', 'muse_bench.py'),
  STRATA_MUSE_ENGINE: resolve(engine),
  STRATA_MUSE_DENSE: resolve(fixture, 'dense.gguf'),
  STRATA_MUSE_MOE4: resolve(fixture, 'moe.gguf'),
  STRATA_MUSE_GPUS: auto ? undefined : gpus,
  STRATA_MUSE_QSA_INDEX: 'off',
};
assert.deepEqual(presets(env), ['dense', 'moe4']);
const run = promisify(execFile);
for (const prompt of ['', '東京は']) {
  let baseline;
  for (const key of presets(env)) {
    const gui = await benchmark(key, prompt, env);
    const args = [join(terminal, 'strata.py'), 'bench', 'muse', '--engine', env.STRATA_MUSE_ENGINE,
      '--model-path', env['STRATA_MUSE_' + key.toUpperCase()], ...(auto ? [] : ['--gpus', gpus]), '--qsa-index', 'off'];
    if (prompt) args.push('--prompt-env');
    const { stdout, stderr } = await run(env.STRATA_MUSE_PYTHON, args, {
      windowsHide: true, env: { ...process.env, STRATA_MUSE_INPUT: prompt },
    });
    const cli = JSON.parse(stdout);
    assert.match(stderr, /CUDA [0-9]+ .*layers .*CUDA [0-9]+ .*layers /);
    assert.deepEqual(gui.device_args, ['--gpus', auto ? '0,1' : gpus]);
    assert.deepEqual(gui.device_args, cli.device_args);
    assert.deepEqual(gui.tokens, cli.tokens);
    assert.equal(gui.tokens.length, prompt ? 32 : 4);
    if (prompt) {
      assert.equal(typeof gui.text, 'string');
      assert.equal(gui.text, cli.text);
    } else {
      for (const row of [gui, cli]) assert.ok(row.prefill_tps > 0 && row.decode_tps > 0);
    }
    baseline ??= gui.tokens;
    assert.deepEqual(gui.tokens, baseline);
    console.log(key, prompt ? 'UTF-8 completion' : 'benchmark', gui.tokens.length, 'IDs matched');
  }
}
