import test from 'node:test';
import assert from 'node:assert/strict';
import { resolve } from 'node:path';
import { build } from 'esbuild';
import { createControl } from '../server/control-runtime.mjs';
import { qwen4KvarnOptions, qwen4KvarnLaunch } from '../server/qwen4.mjs';

const cfg = {
  arch: 'qwen4exp_q4_lite', exe: 'component:strata-q4-lite', model_name: 'qwen4-35b-a3b-ud-q5_k_xl',
  args: ['--native', 'trunk40.gguf', '--max-context', '524288', '--kv', 'fp8', '--kv-resident', '4096'],
  gpu: [0, 1], layer_split: '22', qwen4_mtp: 'mtp-rt',
};
const choice = { kv: 'kvarn4', resident: 196608, parallel: 4, context: 524288 };
const formats = ['int8', 'kvarn4', 'kvarn2', 'kvarn9'];
const combined = { formats: ['kvarn4'], streaming: true, batch: true, split: true, mtp: true };
const options = (...routes) => qwen4KvarnOptions({ version: 1, formats, routes });

test('only Control probes the installed engine, with fixed arguments and a bounded timeout', async () => {
  const control = createControl({ control: {}, run: async (args, opts) => {
    assert.deepEqual(args, ['components', 'kv-capabilities', '--output', 'json']);
    assert.equal(opts.timeoutMs, 30000);
    return { code: 0, json: { version: 1, formats } };
  } });
  assert.deepEqual(qwen4KvarnOptions(await control.kvCapabilities()).map(o => o.kv), ['kvarn2', 'kvarn4']);
  for (const result of [{ code: 1 }, { code: 0, json: { version: 2, formats } }]) {
    await assert.rejects(createControl({ control: {}, run: async () => result }).kvCapabilities(), /could not report/);
  }
});

test('format-only v1 is resident and single-slot, even with existing split and MTP', () => {
  assert.deepEqual(qwen4KvarnOptions({ version: '1', formats }), []);
  assert.deepEqual(qwen4KvarnOptions({ version: 1, formats: 'kvarn4' }), []);
  assert.throws(() => qwen4KvarnLaunch(cfg, choice, options()), /combination/);
  const single = qwen4KvarnLaunch(cfg, { ...choice, resident: 0, parallel: 1 }, options());
  assert.deepEqual(single.args.slice(-4), ['--kv', 'kvarn4', '--kv-resident', '0']);
  assert.equal(single.parallel, 1);
  assert.equal(single.layer_split, '22');
  assert.equal(single.qwen4_mtp, 'mtp-rt');
});

test('host and screen require one route covering the whole combination', async () => {
  const out = await build({ entryPoints: ['src/lib/qwen4.ts'], write: false, bundle: true, format: 'esm', absWorkingDir: resolve(import.meta.dirname, '..') });
  const { kvarnControls } = await import('data:text/javascript;base64,' + Buffer.from(out.outputFiles[0].text).toString('base64'));
  for (const key of ['streaming', 'batch', 'split', 'mtp']) {
    const caps = options({ ...combined, [key]: 1 }, { formats: ['kvarn4'], [key]: true }, { ...combined, formats: ['kvarn2'] });
    assert.throws(() => qwen4KvarnLaunch(cfg, choice, caps), /combination/);
    assert.deepEqual(kvarnControls(caps[1], true, true, true, 4), { streaming: false, batch: false });
  }
  assert.deepEqual(kvarnControls(options(combined)[1], true, true, true, 4), { streaming: true, batch: true });
  const loop = options({ ...combined, mtp: false, loop: true })[1];
  assert.deepEqual(kvarnControls(loop, true, true, true, 1, true), { loop: true, streaming: true, batch: false });
  assert.deepEqual(kvarnControls(options(combined)[1], true, true, false, 1, true), { loop: false, streaming: false, batch: false });
});

test('Loop requires an installed adapter and a single route even when resident, and pauses drafting', () => {
  const stale = ['--mtp', 'old', '--batch-mtp=1', '--batch', '1', '--spec', '3', '--spec-min-p', '0.5', '--loop-file', 'old', '--loop-adapter=old'];
  const saved = { ...cfg, qwen4_loop: import.meta.filename, args: [...cfg.args, ...stale], user_args: stale, drafting: 'dflash2' };
  const single = { ...choice, parallel: 1, loop: true };
  const row = { formats: ['kvarn4'], streaming: true, split: true, loop: true };
  for (const resident of [0, choice.context, choice.resident]) {
    const request = { ...single, resident };
    for (const caps of [options(), options({ ...row, loop: 1 }), options({ ...row, split: false }, combined)]) {
      assert.throws(() => qwen4KvarnLaunch(saved, request, caps), /combination/);
    }
    const launch = qwen4KvarnLaunch(saved, request, options(row));
    assert.equal(launch.qwen4_loop, import.meta.filename);
    assert.equal(launch.qwen4_mtp, undefined);
    assert.equal(launch.mtp, false);
    assert.equal(launch.drafting, 'off');
    assert.deepEqual(launch.args, [...cfg.args.slice(0, 4), '--kv', 'kvarn4', '--kv-resident', String(resident)]);
    assert.deepEqual(launch.user_args, []);
    assert.equal(saved.qwen4_mtp, 'mtp-rt');
  }
  for (const qwen4_loop of [undefined, import.meta.dirname, import.meta.filename + '.missing']) {
    assert.throws(() => qwen4KvarnLaunch({ ...saved, qwen4_loop }, single, options(row)), /Loop/);
  }
  const broad = options({ ...combined, loop: true, pipeline_windows: true });
  assert.throws(() => qwen4KvarnLaunch(saved, choice, broad), /one request/);
  assert.throws(() => qwen4KvarnLaunch({ ...saved, user_args: ['--pipeline-windows=1'] }, single, broad), /pipelined/);
  assert.throws(() => qwen4KvarnLaunch(saved, single, options({ ...row, streaming: false }, combined)), /combination/);
});

test('only launch arguments change, stale user flags cannot override a selection', () => {
  const stale = ['--kv=kvarn2', '--kv-resident', '1234', '--kv-tail', '32', '--slots', '3', '--spec', '2'];
  const saved = { ...cfg, args: [...cfg.args, ...stale], user_args: stale, args_written: cfg.args };
  const before = structuredClone(saved);
  const launch = qwen4KvarnLaunch(saved, choice, options(combined));
  assert.deepEqual(saved, before);
  assert.equal(launch.parallel, 4);
  assert.deepEqual(launch.user_args, ['--spec', '2']);
  assert.deepEqual(launch.args, [...cfg.args.slice(0, 4), '--spec', '2', '--kv', 'kvarn4', '--kv-resident', '196608']);
  assert.deepEqual(launch.args_written, launch.args);
});

test('the capability check follows saved GPU roles and explicit card overrides', () => {
  const gpu_roles = { 0: 'helper', 1: 'main', 2: 'off' };
  const single = { ...choice, context: 32768, resident: 8192, parallel: 1 };
  const saved = { ...cfg, args: ['--native', 'trunk40.gguf', '--max-context', '32768'],
    gpu_roles, layer_split: undefined, qwen4_mtp: undefined };
  const streamOnly = options({ formats: ['kvarn4'], streaming: true });
  for (const gpu of [undefined, null, '', [], '0, 1', [0, 1]]) {
    assert.throws(() => qwen4KvarnLaunch({ ...saved, gpu }, single, streamOnly), /streaming, split/);
    const launch = qwen4KvarnLaunch({ ...saved, gpu }, single, options(combined));
    assert.deepEqual(launch.gpu, gpu);
    assert.deepEqual(launch.gpu_roles, gpu_roles);
  }
  for (const gpu of [0, '1', [0]]) assert.doesNotThrow(() => qwen4KvarnLaunch({ ...saved, gpu }, single, streamOnly));
  assert.doesNotThrow(() => qwen4KvarnLaunch({ ...saved, gpu: undefined, gpu_roles: { 0: 'off', 1: 'main' } }, single, streamOnly));
  assert.doesNotThrow(() => qwen4KvarnLaunch({ ...saved, args: [...saved.args, '--peer-device', '1'] }, single, streamOnly));
});

test('reject incompatible engines, unsupported settings and unadvertised pipeline windows', () => {
  for (const extra of [{ exe: 'component:strata-q4-lite/strata-q4-lite' }, { backend: 'hip' },
    { model_name: 'qwen4-35b-a3b-compact' }, { args: ['--native', 'model.strata'] },
    { args: [...cfg.args, '--loop-adapter', 'adapter'] }, { env: { STRATA_KV_MAIN_OFF: '1' } },
    { args: [...cfg.args, '--pipeline-windows', '1'] }]) {
    assert.throws(() => qwen4KvarnLaunch({ ...cfg, ...extra }, choice, options(combined)));
  }
  for (const extra of [{ kv: 'int8' }, { resident: -1 }, { resident: '10' }, { parallel: 65 }, { parallel: 0 }, { context: 32768 }]) {
    assert.throws(() => qwen4KvarnLaunch(cfg, { ...choice, ...extra }, options(combined)));
  }
});
