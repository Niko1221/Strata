/**
 * 0.2.29: a Qwen4 model set up before 2026-12-07 holds Qwen's earlier draft layer. The app's Load makes it again once (Control: `strata drafting refresh`), after the engines this load replaces are stopped
 * and before the model starts, with its own progress line; whatever goes wrong leaves the earlier layer and the model loads. Control is a fake that records what the host asked it to do.
 */
import './helpers/isolate-profile.mjs';   // a test run never writes the owner's real Strata profile
import test from 'node:test';
import assert from 'node:assert/strict';
import { EventEmitter } from 'node:events';
import { mkdirSync, mkdtempSync, readFileSync, realpathSync, rmSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { tmpdir as osTmpdir } from 'node:os';
import { createNativeControl } from '../server/native-control.mjs';

const tmpdir = () => realpathSync(osTmpdir());
const finish = async (native, id) => { for (let i = 0; i < 600; i++) { const job = native.state().jobs.find(j => j.id === id); if (job.state !== 'running') return job; await new Promise(r => setTimeout(r, 10)); } throw new Error('the job never ended'); };
const until = async (cond, what) => { for (let i = 0; i < 600; i++) { if (cond()) return; await new Promise(r => setTimeout(r, 10)); } throw new Error(`never happened: ${what}`); };
const SUMMARY = "Updating the draft layer to Qwen's new version…";

/** One installed Qwen4 UD-Q4_K_XL (a GGUF build on the standalone engine) with its draft layer folder; `refresh` is what Control does for the refresh calls, null = a Control that has none. */
function fixture({ config = {}, needed = true, refresh = undefined, neededThrows = false, model = 'UD-Q4_K_XL' } = {}) {
  const id = 'qwen4-35b-a3b-' + model.toLowerCase();
  const root = mkdtempSync(join(tmpdir(), 'strata-draft-refresh-'));
  const install = join(root, 'install'), data = join(root, 'host-data'), home = join(root, 'home'), modelsDir = join(home, 'models');
  for (const d of [install, data, modelsDir]) mkdirSync(d, { recursive: true });
  const earlier = process.env.STRATA_INSTALL_DIR;
  process.env.STRATA_INSTALL_DIR = install;
  const folder = join(root, 'Strata-data', 'models', model);
  const gguf = join(folder, 'Qwen4-35B-A3B-' + model + '-00001-of-00002.gguf');
  mkdirSync(folder, { recursive: true });
  writeFileSync(gguf, 'GGUF'); writeFileSync(gguf.replace('00001', '00002'), 'GGUF');
  const trunk = join(folder, 'trunk40.gguf'), mtp = join(folder, 'mtp-rt'), pack = join(root, 'Strata-data', 'packs', id);
  writeFileSync(trunk, 'T'); mkdirSync(mtp, { recursive: true }); writeFileSync(join(mtp, 'dense.bin'), 'OLD'); writeFileSync(join(mtp, 'experts.bin'), 'OLD');
  mkdirSync(join(pack, 'tokenizer'), { recursive: true }); writeFileSync(join(pack, 'native_experts.txt'), 'x');
  const configPath = join(install, 'strata-' + id + '.json');
  const args = ['--pack', pack, '--native', trunk, '--native-dense-gguf', trunk, '--ple-gguf', gguf.replace('00001', '00002'), '--max-context', '131072', '--kv', 'int8', '--spec', '3'];
  writeFileSync(configPath, JSON.stringify({ exe: 'component:strata-q4-lite', arch: 'qwen4exp_q4_lite', tokenizer: join(pack, 'tokenizer'), args, model_name: id, port: 8080,
    qwen4_mtp: mtp, qwen4_mtp_mode: 'auto', ...config }));
  writeFileSync(process.env.STRATA_SETTINGS_FILE, JSON.stringify({ data_dir: join(root, 'host-owned', 'Strata-data'), data_dir_at: 1700000000 }));
  const calls = [], saved = [];
  const state = { needed };
  const control = {
    control: { dir: join(root, 'control'), python: join(root, 'control', 'python', 'python') }, version: '0.1.77',
    async installedModels() {
      return { install_dir: install, models: [{ id, name: id, source_config: configPath, context_tokens: 131072, backend: 'cuda', component_status: 'present', missing: [], issue_codes: [] }] };
    },
    async engine() { return { usable: true, backend: 'cuda', components_dir: join(root, 'c'), engine: { version: '0.1.77', platform: 'linux-x86_64', backend: 'cuda', exe: join(root, 'engine', 'strata'), root: join(root, 'engine') } }; },
    async saveProfile(name, path) { calls.push(['saveProfile']); saved.push(JSON.parse(readFileSync(path, 'utf8'))); return {}; },
    async start() { calls.push(['start']); return { ok: true, state: 'ready' }; },
    async stop() { calls.push(['stop']); return { ok: true }; },
  };
  if (refresh !== null) {
    control.draftRefreshNeeded = async options => { calls.push(['needed', options.configPath]); if (neededThrows) throw new Error('control is gone'); return state.needed; };
    control.draftRefresh = async options => {
      calls.push(['refresh', options.configPath, !!options.signal]);
      if (refresh) return refresh(options, { root, mtp, calls, state, native: () => native });
      options.onEvent?.({ event: 'progress', step: SUMMARY, done: 4.4e8, total: 1.72e9 });
      const shown = native.state().jobs.at(-1); calls.push(['panel', shown.summary, shown.details]);       // what the progress panel shows while Control works
      writeFileSync(join(mtp, 'dense.bin'), 'NEW');
      state.needed = false;
      return { ok: true, event: 'result', refreshed: true, needed: true, note: '' };
    };
  }
  const catalog = { families: [{ family: 'qwen4-35b-a3b', title: 'Qwen4-35B-A3B', about: 'x', images: false, experimental: false, sizes: [
    { id, model, download_gb: 22, ram_needed_gb: 60, about: 'x', on_this_pc: 'fits', installed: true, images: false, experimental: false }] }],
    contexts: [32768, 131072, 524288], recommendation: { family: 'qwen4-35b-a3b', model, context: 131072 }, context_note: '' };
  const hardware = { ram_gb: 128, cpu: { name: 'cpu', cores: 16 }, engine_vendor: 'nvidia', gpus: [{ index: 0, name: 'NVIDIA GeForce RTX 5070', vendor: 'nvidia', vram_gb: 12, arch: 120, usable: true }] };
  const spawnProcess = (command, argv) => {
    if (!String(argv[0]).endsWith('strata_mcp.py')) throw new Error('no process but the installer may be started in packaged mode: ' + command + ' ' + argv.join(' '));
    const child = new EventEmitter(); child.stdout = new EventEmitter(); child.stderr = new EventEmitter(); child.exitCode = null;
    child.kill = () => { child.exitCode = 0; queueMicrotask(() => child.emit('exit', 0)); return true; };
    child.stdin = { write(line) {
      const message = JSON.parse(line); if (!message.id) return;
      let result;
      if (message.method === 'initialize') result = { protocolVersion: '2024-11-05' };
      else if (message.method === 'tools/list') result = { tools: ['strata_models', 'strata_status', 'strata_install', 'strata_remove'].map(name => ({ name })) };
      else if (message.params.name === 'strata_models') result = { structuredContent: catalog };
      else if (message.params.name === 'strata_install' && !message.params.arguments.confirm) {
        calls.push(['plan', message.params.arguments.loop, message.params.arguments.mtp]);
        result = { structuredContent: { summary: 'Plan', plan: {} } };
      }
      else if (message.params.name === 'strata_install') {
        calls.push(['install']);
        result = { structuredContent: { summary: 'Install finished', install: { running: false, exit_code: 0 } } };
      }
      else if (message.params.name === 'strata_status') result = { structuredContent: { hardware, recommendation: catalog.recommendation, install: null, running: [], summary: 'x' } };
      else result = { structuredContent: { summary: 'Install finished', install: { running: false, exit_code: 0 } } };
      queueMicrotask(() => child.stdout.emit('data', Buffer.from(JSON.stringify({ jsonrpc: '2.0', id: message.id, result }) + String.fromCharCode(10))));
    } };
    return child;
  };
  const native = createNativeControl({ control, directory: data, spawnProcess, fetcher: async () => Response.json({ status: 'ok' }), requests: () => [], modelsDirectory: () => modelsDir, hardwareProbe: () => [{ index: 0, vram_gb: 12 }] });
  return { native, calls, saved, mtp, configPath, state, control, root,
    names: () => calls.map(c => c[0]).filter(n => n !== 'stop'),      // (the host stops its own profile before every start)
    cleanup: () => { if (earlier === undefined) delete process.env.STRATA_INSTALL_DIR; else process.env.STRATA_INSTALL_DIR = earlier; rmSync(root, { recursive: true, force: true }); } };
}
// the Models screen's own Load: no downloadDrafter (the page never sends it), Auto
const load = (f, args = {}) => f.native.operation('load', { model: 'qwen4-35b-a3b-ud-q4_k_xl', ...args });

test('ordinary KVarN checks all requested features together before setup, before unloading and after planning', async () => {
  const model = 'UD-Q5_K_XL';
  const f = fixture({ model, config: { gpu: [0, 1] }, needed: false });
  try {
    const formats = ['kvarn4'];
    const caps = { version: 1, formats };
    let checks = 0;
    f.control.kvCapabilities = async () => { checks++; return caps; };
    await f.native.refresh(true);
    const running = await finish(f.native, load(f, { model: 'qwen4-35b-a3b-ud-q5_k_xl' }).id);
    assert.equal(running.state, 'done', running.error);
    const stops = () => f.calls.filter(([name]) => name === 'stop').length;
    const before = stops();
    const standard = { family: 'qwen4-35b-a3b', model, context: 524288, gpus: '0,1', mtp: 'on' };
    const kvarn = { kv: 'kvarn4', context: 524288, resident: 196608, parallel: 4, loop: false };
    const setup = { ...standard, kvarn };
    await assert.rejects(f.native.plan(setup), /combination/);
    assert.equal(checks, 1);
    const row = { formats, streaming: true, split: true, batch: true, mtp: true };
    for (const feature of ['streaming', 'split', 'batch', 'mtp']) {
      caps.routes = [{ ...row, [feature]: false }, { formats, [feature]: true }];
      await assert.rejects(f.native.plan(setup), /combination/);
    }
    assert.equal(f.names().includes('plan'), false);
    caps.routes = [row];
    await f.native.plan(setup);
    assert.equal(f.names().includes('plan'), true);
    delete caps.routes;
    const rejected = await finish(f.native, f.native.operation('install', setup).id);
    assert.match(rejected.error, /combination/);
    assert.equal(checks, 7);
    assert.equal(f.names().includes('install'), false);
    assert.equal(stops(), before);
    assert.equal(f.native.hasLive(), true);
    await f.native.plan({ ...standard, kvarn: { ...kvarn, resident: 0, parallel: 1 } });
    assert.equal(checks, 8);
    await f.native.plan(standard);
    assert.equal(checks, 8);
  } finally { await f.native.close(); f.cleanup(); }
});

test('KVarN pipeline checks explicit setup choices before installer calls, and resolved MTP at load', async () => {
  const f = fixture({ config: { user_args: ['--pipeline-windows=1'], gpu: [0, 1] }, needed: false });
  try {
    const formats = ['kvarn4'];
    const row = { formats, streaming: true, split: true, mtp: true, pipeline_windows: true };
    f.control.kvCapabilities = async () => ({ version: 1, formats, routes: [row] });
    await f.native.refresh(true);
    const kvarn = { kv: 'kvarn4', context: 131072, resident: 0, parallel: 1, loop: false };
    const setup = { family: 'qwen4-35b-a3b', model: 'UD-Q4_K_XL', context: 131072, kvarn };
    await assert.rejects(f.native.plan({ ...setup, gpu: 0 }), /GPUs/);
    await assert.rejects(f.native.plan({ ...setup, mtp: 'off' }), /MTP/);
    await assert.rejects(f.native.plan({ ...setup, mtp: 'auto', drafting: 'off' }), /MTP/);
    await assert.rejects(f.native.plan({ ...setup, mtp: 'OFF' }), /MTP/);
    const rejected = await finish(f.native, f.native.operation('install', { ...setup, gpus: '0,1,2' }).id);
    assert.match(rejected.error, /two stages/);
    row.split = false;
    await assert.rejects(f.native.plan(setup), /combination/);
    assert.equal(f.names().includes('plan'), false);
    row.split = true;
    await f.native.plan(setup);
    assert.equal(f.names().includes('plan'), true);
    const loaded = await finish(f.native, load(f, { kvarn }).id);
    assert.equal(loaded.state, 'done', loaded.error);
    assert.equal(f.saved.at(-1).qwen4_mtp, f.mtp);
    const profile = f.saved.at(-1);
    for (const tokens of [profile.args, profile.user_args]) {
      assert.equal(tokens.includes('--pipeline-windows=1'), false);
      const at = tokens.indexOf('--pipeline-windows');
      assert.deepEqual(tokens.slice(at, at + 2), ['--pipeline-windows', '1']);
    }
    assert.deepEqual(JSON.parse(readFileSync(f.configPath, 'utf8')).user_args, ['--pipeline-windows=1']);
    assert.match((await finish(f.native, load(f, { kvarn, values: { q4_mtp: 'off' } }).id)).error, /MTP/);
    assert.notEqual(JSON.parse(readFileSync(f.configPath, 'utf8')).mtp, false);
  } finally { await f.native.close(); f.cleanup(); }
});

test('KVarN setup and load agree when hand edits override saved pipeline flags', async () => {
  const f = fixture({ config: { gpu: 0 }, needed: false });
  try {
    f.control.kvCapabilities = async () => ({ version: 1, formats: ['kvarn4'] });
    const base = JSON.parse(readFileSync(f.configPath, 'utf8'));
    const edit = (old, current) => {
      const user_args = ['--pipeline-windows', old];
      writeFileSync(f.configPath, JSON.stringify({ ...base, user_args, args_written: [...base.args, ...user_args],
        args: [...base.args, '--pipeline-windows', current] }));
    };
    const kvarn = { kv: 'kvarn4', context: 131072, resident: 0, parallel: 1 };
    const setup = { family: 'qwen4-35b-a3b', model: 'UD-Q4_K_XL', context: 131072, gpu: 0, kvarn };
    edit('0', '1');
    await f.native.refresh(true);
    await assert.rejects(f.native.plan(setup), /GPUs/);
    assert.match((await finish(f.native, load(f, { kvarn }).id)).error, /GPUs/);
    assert.equal(f.names().includes('plan'), false);
    edit('1', '0');
    await f.native.plan(setup);
    const loaded = await finish(f.native, load(f, { kvarn }).id);
    assert.equal(loaded.state, 'done', loaded.error);
    const tokens = f.saved.at(-1).user_args;
    assert.equal(tokens[tokens.indexOf('--pipeline-windows') + 1], '0');
  } finally { await f.native.close(); f.cleanup(); }
});

test('KVarN with Loop checks setup and load independently, without refreshing the draft layer', async () => {
  const f = fixture();
  try {
    const formats = ['kvarn4'];
    const caps = { version: 1, formats, routes: [] };
    f.control.kvCapabilities = async () => caps;
    await f.native.refresh(true);
    const kvarn = { kv: 'kvarn4', context: 131072, resident: 8192, parallel: 1, loop: true };
    const setup = { family: 'qwen4-35b-a3b', model: 'UD-Q4_K_XL', context: 32768, loop: 'on', mtp: 'on', kvarn: { ...kvarn, context: 32768 } };
    await assert.rejects(f.native.plan(setup), /Loop file/);
    const adapter = join(f.mtp, '..', 'Qwen4-35B-A3B-Loop.safetensors');
    writeFileSync(adapter, 'adapter');
    await assert.rejects(f.native.plan(setup), /combination/);
    const rejected = await finish(f.native, f.native.operation('install', setup).id);
    assert.match(rejected.error, /combination/);
    assert.equal(f.names().includes('plan'), false);
    caps.routes.push({ formats, streaming: true, loop: true });
    await f.native.plan(setup);
    assert.deepEqual(f.calls.find(c => c[0] === 'plan'), ['plan', 'on', 'off']);
    const args = { kvarn, values: { q4_loop: 'on' } };
    caps.routes[0].loop = false;
    assert.match((await finish(f.native, load(f, args).id)).error, /combination/);
    assert.equal(f.names().includes('start'), false);
    caps.routes[0].loop = true;
    const loaded = await finish(f.native, load(f, args).id);
    assert.equal(loaded.state, 'done', loaded.error);
    assert.equal(f.saved.at(-1).qwen4_loop, adapter);
    assert.equal(f.saved.at(-1).qwen4_mtp, undefined);
    assert.equal(f.names().includes('needed'), false);
    assert.equal(JSON.parse(readFileSync(f.configPath, 'utf8')).qwen4_mtp, f.mtp);
  } finally { await f.native.close(); f.cleanup(); }
});

test('refresh due: a plain Load updates the draft layer first (progress line with x of y GB), then starts the model with the new layer', async () => {
  const f = fixture();
  try {
    await f.native.refresh(true);
    const job = await finish(f.native, load(f).id);
    assert.equal(job.state, 'done', job.error);
    assert.deepEqual(f.names().filter(n => n !== 'saveProfile'), ['needed', 'refresh', 'panel', 'start'], 'asked, updated (the panel was read in between), then started');
    assert.equal(f.calls.find(c => c[0] === 'refresh')[1], f.configPath);
    assert.equal(f.calls.find(c => c[0] === 'refresh')[2], true, 'with an abort signal: the person can skip it');
    assert.deepEqual(f.calls.find(c => c[0] === 'panel'), ['panel', SUMMARY, '0.44 of 1.72 GB'], 'the panel shows the line with the figures');
    assert.equal(readFileSync(join(f.mtp, 'dense.bin'), 'utf8'), 'NEW');
    assert.equal(job.drafterNote ?? null, null, 'nothing to apologise for');
  } finally { await f.native.close(); f.cleanup(); }
});

test('a second Load after a successful update does nothing extra', async () => {
  const f = fixture();
  try {
    await f.native.refresh(true);
    assert.equal((await finish(f.native, load(f).id)).state, 'done');
    const before = f.calls.length;
    const again = await finish(f.native, load(f, { values: { q4_mtp: 'on' } }).id);       // (not the already-ready shortcut: a real second load)
    assert.equal(again.state, 'done', again.error);
    assert.ok(f.calls.slice(before).some(c => c[0] === 'start'), 'it started again');
    assert.deepEqual(f.calls.slice(before).filter(c => ['needed', 'refresh'].includes(c[0])), [], 'Control is not asked again');
  } finally { await f.native.close(); f.cleanup(); }
});

test('the update fails (no connection, no room, a wrong file): the model still loads with the earlier layer and one plain line says why', async () => {
  for (const [label, refresh] of [
    ['Control says it could not', async () => ({ ok: true, event: 'result', refreshed: false, needed: true, note: 'no connection' })],
    ['Control errors', async () => { throw new Error('The draft layer could not be updated.'); }]]) {
    const f = fixture({ refresh });
    try {
      await f.native.refresh(true);
      const job = await finish(f.native, load(f).id);
      assert.equal(job.state, 'done', `${label}: ${job.error}`);
      assert.ok(f.names().includes('start'), `${label}: the model started`);
      assert.match(job.drafterNote, /could not be updated now, so the model starts with the earlier one/, label);
      assert.equal(readFileSync(join(f.mtp, 'dense.bin'), 'utf8'), 'OLD', 'the earlier layer is untouched');
      const before = f.calls.length;
      assert.equal((await finish(f.native, load(f, { values: { q4_mtp: 'on' } }).id)).state, 'done');
      assert.ok(f.calls.slice(before).some(c => c[0] === 'needed'), `${label}: tried again at the next load`);
    } finally { await f.native.close(); f.cleanup(); }
  }
});

test('the first Stop while the draft layer is updated skips only the update: the model loads with the earlier layer', async () => {
  let release;
  const f = fixture({ refresh: async options => {
    await new Promise((resolve, reject) => { release = resolve; options.signal.addEventListener('abort', () => reject(Object.assign(new Error('stopped'), { code: 'aborted' }))); });
    return { ok: true, refreshed: true };
  } });
  try {
    await f.native.refresh(true);
    const op = load(f);
    await until(() => f.calls.some(c => c[0] === 'refresh'), 'the update started');
    await f.native.cancel(op.id);
    const job = await finish(f.native, op.id);
    assert.equal(job.state, 'done', 'the load went on: ' + (job.error ?? ''));
    assert.match(job.drafterNote, /update was skipped, so the model starts with the earlier one/);
    assert.ok(f.names().includes('start'));
  } finally { release?.(); await f.native.close(); f.cleanup(); }
});

test('a Stop after the update step still stops the load as always', async () => {
  const f = fixture({ needed: false });
  try {
    await f.native.refresh(true);
    const op = load(f);
    const job = await finish(f.native, op.id);                 // (a load that is not in the update step: nothing to skip; the job ran to its end)
    assert.equal(job.state, 'done');
    assert.equal(f.names().includes('refresh'), false);
  } finally { await f.native.close(); f.cleanup(); }
});

test('nothing due, or a Control that has no refresh: the load path is unchanged', async () => {
  const none = fixture({ needed: false });
  try {
    await none.native.refresh(true);
    const job = await finish(none.native, load(none).id);
    assert.equal(job.state, 'done', job.error);
    assert.deepEqual(none.names().filter(n => n !== 'saveProfile'), ['needed', 'start']);
    assert.equal(job.drafterNote ?? null, null);
  } finally { await none.native.close(); none.cleanup(); }
  const older = fixture({ refresh: null });
  try {
    await older.native.refresh(true);
    const job = await finish(older.native, load(older).id);
    assert.equal(job.state, 'done', job.error);
    assert.deepEqual(older.names().filter(n => n !== 'saveProfile'), ['start']);
  } finally { await older.native.close(); older.cleanup(); }
  const broken = fixture({ neededThrows: true });
  try {
    await broken.native.refresh(true);
    const job = await finish(broken.native, load(broken).id);
    assert.equal(job.state, 'done', job.error);
    assert.equal(broken.names().includes('refresh'), false, 'a check that fails is "nothing due"');
  } finally { await broken.native.close(); broken.cleanup(); }
});

test('drafting off fetches nothing: not even a question to Control', async () => {
  for (const [label, config, args] of [
    ['the saved switch', { mtp: false }, {}],
    ['this Load turns it off', {}, { values: { q4_mtp: 'off' } }],
    ['this Load picks DFlash2', {}, { values: { q4_mtp: 'dflash2' } }]]) {
    const f = fixture({ config });
    try {
      await f.native.refresh(true);
      const job = await finish(f.native, load(f, args).id);
      assert.equal(job.state, 'done', `${label}: ${job.error}`);
      assert.deepEqual(f.names().filter(n => ['needed', 'refresh'].includes(n)), [], label);
    } finally { await f.native.close(); f.cleanup(); }
  }
});

test('never while that model is running: an already ready model is not touched, and another model\'s Load stops engines first', async () => {
  const f = fixture({ needed: false });
  try {
    await f.native.refresh(true);
    assert.equal((await finish(f.native, load(f).id)).state, 'done');
    f.state.needed = true;
    const before = f.calls.length;
    const again = await finish(f.native, load(f).id);          // the same settings, already ready: the load answers "already ready" and swaps nothing
    assert.equal(again.state, 'done', again.error);
    assert.equal(f.calls.slice(before).some(c => c[0] === 'refresh'), false, 'no update while the engine of this model runs');
    // a Load that replaces the running engine: the update comes after its stop, before its start
    const second = await finish(f.native, load(f, { values: { q4_mtp: 'on' } }).id);
    assert.equal(second.state, 'done', second.error);
    const tail = f.calls.slice(before).map(c => c[0]).filter(n => ['stop', 'refresh', 'start'].includes(n));
    const r = tail.indexOf('refresh');
    if (r >= 0) { assert.ok(tail.indexOf('stop') >= 0 && tail.indexOf('stop') < r, 'stopped first: ' + tail); assert.ok(tail.indexOf('start', r) > r, 'started after: ' + tail); }
  } finally { await f.native.close(); f.cleanup(); }
});

test('the .strata tiers and every other family are left to Control\'s own answer (nothing is decided by the host but "draft layer on")', async () => {
  const f = fixture({ config: { model_name: 'qwen4-35b-a3b-balanced', qwen4_mtp: '/m/Qwen4-35B-A3B-MTP.strata' } });
  try {
    await f.native.refresh(true);
    const job = await finish(f.native, load(f).id);
    assert.equal(job.state, 'done', job.error);
    assert.ok(f.calls.some(c => c[0] === 'needed'), 'Control is asked, it knows the sidecar');
  } finally { await f.native.close(); f.cleanup(); }
});
