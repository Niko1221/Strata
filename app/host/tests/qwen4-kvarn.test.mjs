import test from 'node:test';
import assert from 'node:assert/strict';
import { resolve } from 'node:path';
import { build } from 'esbuild';
import { createControl } from '../server/control-runtime.mjs';
import { qwen4KvarnOptions, qwen4KvarnLaunch, qwen4KvarnPipeline } from '../server/qwen4.mjs';

const cfg = {
  arch: 'qwen4exp_q4_lite', exe: 'component:strata-q4-lite', model_name: 'qwen4-35b-a3b-ud-q5_k_xl',
  args: ['--native', 'trunk40.gguf', '--max-context', '524288', '--kv', 'fp8', '--kv-resident', '4096'],
  gpu: [0, 1], layer_split: '22', qwen4_mtp: 'mtp-rt',
};
const choice = { kv: 'kvarn4', resident: 196608, parallel: 4, context: 524288 };
const formats = ['int8', 'kvarn4', 'kvarn2', 'kvarn9'];
const combined = { formats: ['kvarn4'], streaming: true, batch: true, split: true, mtp: true };
const options = (...routes) => qwen4KvarnOptions({ version: 1, formats, routes });

test('solo pipeline requires the effective split and MTP, even for resident KV', () => {
  const row = { ...combined, batch: false, pipeline_windows: true };
  const single = { ...choice, resident: 0, parallel: 1 };
  const saved = { ...cfg, qwen4_mtp: undefined, user_args: ['--pipeline-windows', '1'] };
  const launch = (extra, caps = options(row)) => qwen4KvarnLaunch({ ...saved, ...extra }, single, caps);
  assert.equal(qwen4KvarnPipeline(saved, {}), true, 'setup may still choose cards and fetch MTP');
  for (const setup of [{ mtp: 'auto', drafting: 'off' }, { mtp: 'OFF' }, { drafting: 'auto', drafter: 'Off' }]) {
    assert.throws(() => qwen4KvarnPipeline(saved, setup), /MTP/);
  }
  assert.equal(qwen4KvarnPipeline(saved, { mtp: 'ON', drafting: 'off' }), true);
  for (const gpu of [[0], [0, 1]]) for (const mtp of ['on', 'off']) {
    const setup = () => qwen4KvarnPipeline(saved, { gpus: gpu, mtp });
    const run = () => launch({ gpu, args: mtp === 'on' ? [...cfg.args, '--mtp', 'rt', '--spec', '3'] : cfg.args });
    if (gpu.length > 1 && mtp === 'on') {
      assert.equal(setup(), true);
      assert.deepEqual(run().user_args, saved.user_args);
    } else {
      assert.throws(setup, /GPUs|MTP/);
      assert.throws(run, /GPUs|MTP/);
    }
  }
  const draft = { args: [...cfg.args, '--mtp', 'rt', '--spec', '2'] };
  const three = { ...draft, gpu: [0, 1, 2], layer_split: '22' };
  assert.throws(() => launch(three), /layer split/);
  assert.throws(() => launch({ ...three, layer_split: [22], user_args: ['--pipeline-windows', '2'] }), /layer split/);
  assert.doesNotThrow(() => launch({ ...three, args: [...draft.args, '--layer-split', '22'] }));
  for (const extra of [{ gpu: [] }, { gpu: [1, 1] }, { mtp: false }, { qwen4_mtp_mode: 'off' },
    { drafting: 'dflash2' }, { qwen4_mtp: 'missing' }, { args: [...cfg.args, '--batch-mtp', '1'] },
    { args: [...cfg.args, '--mtp', 'rt', '--spec', '1'] }]) assert.throws(() => launch({ ...draft, ...extra }), /GPUs|MTP/);
  for (const key of ['mtp', 'split']) assert.throws(() => launch(draft, options({ ...row, [key]: false }, combined)), /combination/);
  assert.doesNotThrow(() => launch({ gpu: [0], user_args: ['--pipeline-windows', '0'] }, options()));
});

test('pipeline checks respect hand edits and removals since the last setup', () => {
  const choice1 = { ...choice, parallel: 1, resident: 0 };
  const edited = (old, current) => {
    const user_args = ['--pipeline-windows', old];
    return { ...cfg, gpu: 0, user_args, args_written: [...cfg.args, ...user_args],
      args: current === null ? cfg.args : [...cfg.args, '--pipeline-windows', current] };
  };
  for (const current of ['0', null]) {
    const saved = edited('1', current);
    assert.equal(qwen4KvarnPipeline(saved, { gpu: 0 }), false);
    const result = qwen4KvarnLaunch(saved, choice1, options());
    assert.deepEqual(result.user_args, current === null ? [] : ['--pipeline-windows', '0']);
    assert.deepEqual(saved.user_args, ['--pipeline-windows', '1']);
  }
  const on = edited('0', '1');
  assert.throws(() => qwen4KvarnPipeline(on, { gpu: 0 }), /GPUs/);
  assert.throws(() => qwen4KvarnLaunch(on, choice1, options()), /GPUs/);
});

test('pipeline modes distinguish two stages from larger splits and reject incompatible options', () => {
  const saved = { ...cfg, qwen4_mtp: undefined, gpu: undefined, gpu_roles: { 0: 'helper', 1: 'helper', 2: 'main' },
    layer_split: [12, 24], args: [...cfg.args, '--mtp', 'rt', '--spec', '2'] };
  const launch = (mode, ...extra) => qwen4KvarnLaunch({ ...saved, user_args: ['--pipeline-windows=' + mode, ...extra] },
    { ...choice, parallel: 1 }, options({ ...combined, batch: false, pipeline_windows: true }));
  assert.throws(() => launch(1), /two stages/);
  assert.deepEqual(launch(2).user_args, ['--pipeline-windows', '2']);
  assert.throws(() => launch(3), /0, 1 or 2/);
  for (const extra of [['--adapt-async', '1'], ['--expert-cache-device1', 'auto'], ['--peer-device', '1'],
    ['--split-device', '0'], ['--split-device', '1,1'], ['--split-device', '1,3']]) assert.throws(() => launch(2, ...extra));
});

test('pipeline rejects nondecimal or out-of-range MTP and split values before native parsing', () => {
  const saved = { ...cfg, qwen4_mtp: undefined, gpu: [0, 1, 2], layer_split: '12,24',
    args: [...cfg.args, '--pipeline-windows', '2', '--mtp', 'rt', '--spec', '2'] };
  const launch = (user_args, patch = {}) => qwen4KvarnLaunch({ ...saved, user_args, ...patch },
    { ...choice, parallel: 1 }, options({ ...combined, batch: false, pipeline_windows: true }));
  for (const spec of ['1e1', '0x2', '2.0', 'Infinity', '2147483648', '-2', '1', '9', '2abc']) {
    assert.throws(() => launch(['--spec', spec]), /spec/);
    assert.throws(() => launch(['--spec=' + spec]), /spec/);
  }
  for (const list of ['0x1,2', '1e0,2', '1, 2', '1,2.0', '+1,2', '1,', '1,,2', '1,01']) {
    assert.throws(() => launch(['--split-device', list]), /split|GPUs/);
  }
  for (const list of ['0xA,22', '1e1,22', '10, 22', '1,22', '22,22', '30,22', '22,40', '10,,22', '2,3,4,5,6,7,8,9']) {
    assert.throws(() => launch(['--layer-split', list], { gpu: undefined }), /split|stages/);
  }
  for (const layer_split of [[20, 19], '22,22', '1,30', '20,40', '2e1,30']) {
    assert.throws(() => launch([], { layer_split }), /split/);
  }
  assert.throws(() => launch([], { gpu: ['0', '1', '0x2'] }), /GPU/);
  assert.throws(() => launch(['--adapt-async', '0x1']), /adapt-async/);
  assert.throws(() => launch(['--spec-min-p', 'NaN']), /spec-min-p/);
  assert.throws(() => launch(['--spec', '2', 'extra']), /spec/);
  assert.throws(() => launch(['--max-context=0x80000']), /max-context/);
  assert.throws(() => launch(['--draft', 'invalid']), /MTP/);
  assert.doesNotThrow(() => launch(['--spec', '08', '--split-device', '2,1', '--layer-split', '2,39']));
  assert.doesNotThrow(() => launch([], { layer_split: ' 2, 39 ' }));
});

test('the pipeline launch copy passes native option and value tokens, including user overrides', () => {
  const args = [...cfg.args, '--pipeline-windows=1', '--layer-split=22', '--split-device=1',
    '--draft=mtp', '--mtp=path=rt', '--spec=2', '--spec-min-p=0.5', '--adapt-async=0', '--expert-cache-device1=0'];
  const saved = { ...cfg, qwen4_mtp: undefined, args, user_args: ['--pipeline-windows=2', '--spec=3'], args_written: args };
  const single = { ...choice, parallel: 1 };
  const caps = options({ ...combined, batch: false, pipeline_windows: true });
  const result = qwen4KvarnLaunch(saved, single, caps);
  assert.deepEqual(result.args, [...cfg.args.slice(0, 4), '--pipeline-windows', '1', '--layer-split', '22', '--split-device', '1',
    '--draft', 'mtp', '--mtp', 'path=rt', '--spec', '2', '--spec-min-p', '0.5', '--adapt-async', '0', '--expert-cache-device1', '0',
    '--kv', 'kvarn4', '--kv-resident', '196608']);
  assert.deepEqual(result.args_written, result.args);
  assert.deepEqual(result.user_args, ['--pipeline-windows', '2', '--spec', '3']);
  assert.deepEqual(saved.user_args, ['--pipeline-windows=2', '--spec=3']);
  assert.throws(() => qwen4KvarnLaunch({ ...saved, user_args: ['--mtp=--draft'] }, single, caps));
  assert.throws(() => qwen4KvarnLaunch({ ...saved, user_args: ['--batch-mtp=1'] }, single, caps), /takes no value/);
});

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
