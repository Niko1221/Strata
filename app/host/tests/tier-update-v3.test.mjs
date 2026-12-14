/**
 * The .strata v3 update (owner, 2026-12-10): an installed Qwen4-35B-A3B Compact that is still the v2 file is offered the v3 file; the v2 file keeps working until the person asks (Update); the update is Control's
 * (`strata models update`) and any failure leaves v2 running. Control is a fake that records what the host asked it to do.
 */
import './helpers/isolate-profile.mjs';   // a test run never writes the owner's real Strata profile
import test from 'node:test';
import assert from 'node:assert/strict';
import { EventEmitter } from 'node:events';
import { mkdirSync, mkdtempSync, realpathSync, rmSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { tmpdir as osTmpdir } from 'node:os';
import { createNativeControl } from '../server/native-control.mjs';

const tmpdir = () => realpathSync(osTmpdir());
const finish = async (native, id) => { for (let i = 0; i < 600; i++) { const job = native.state().jobs.find(j => j.id === id); if (job.state !== 'running') return job; await new Promise(r => setTimeout(r, 10)); } throw new Error('the job did not end'); };
const until = async (cond, what) => { for (let i = 0; i < 600; i++) { if (cond()) return; await new Promise(r => setTimeout(r, 10)); } throw new Error(`never happened: ${what}`); };

/** One installed Qwen4 Compact on the standalone engine; `update` is what Control's installed-model row says (null = the v3 file already), `modelUpdate` what Control does for the update (null = a Control without the command). */
function fixture({ update = { from: 'v2', to: 'v3', old_bytes: 11_489_329_152, new_bytes: 15_262_613_504, converted: false }, modelUpdate = undefined, nativeAt = null } = {}) {
  const root = mkdtempSync(join(tmpdir(), 'strata-tier-update-'));
  const install = join(root, 'install'), data = join(root, 'host-data'), home = join(root, 'home'), modelsDir = join(home, 'models');
  for (const d of [install, data, modelsDir]) mkdirSync(d, { recursive: true });
  const earlier = process.env.STRATA_INSTALL_DIR;
  process.env.STRATA_INSTALL_DIR = install;
  const folder = join(root, 'Strata-data', 'models', 'qwen4-35b-a3b');
  mkdirSync(folder, { recursive: true });
  const strata = join(folder, 'Qwen4-35B-A3B-Compact.strata'), ple = join(folder, 'Qwen4-35B-A3B-PLE-Q4.gguf');
  writeFileSync(strata, 'V2'); writeFileSync(ple, 'P');
  const configPath = join(install, 'strata-qwen4-35b-a3b-compact.json');
  let args = ['--model', strata, '--ple-gguf', ple, '--max-ctx', '131072'];
  if (nativeAt) { const gguf = join(folder, ...nativeAt, 'Compact.gguf'); mkdirSync(join(folder, ...nativeAt), { recursive: true }); writeFileSync(gguf, 'G'); args = ['--pack', join(folder, ...nativeAt, 'pack'), '--native', gguf, '--native-dense-gguf', gguf, '--ple-gguf', ple, '--kv-grow', '--max-context', '131072']; }
  writeFileSync(configPath, JSON.stringify({ exe: 'component:strata-q4-lite/strata-q4-lite', arch: 'qwen4exp_q4_lite', args, model_name: 'qwen4-35b-a3b-compact', port: 8080 }));
  writeFileSync(process.env.STRATA_SETTINGS_FILE, JSON.stringify({ data_dir: join(root, 'host-owned', 'Strata-data'), data_dir_at: 1700000000 }));
  const calls = [];
  const control = {
    control: { dir: join(root, 'control'), python: join(root, 'control', 'python', 'python') }, version: '0.1.79',
    async installedModels() {
      return { install_dir: install, models: [{ id: 'qwen4-35b-a3b-compact', name: 'qwen4-35b-a3b-compact', source_config: configPath, context_tokens: 131072, backend: 'cuda', component_status: 'present', missing: [] }] };
    },
    async engine() { return { usable: true, backend: 'cuda', components_dir: join(root, 'c'), engine: { version: '0.1.79', platform: 'windows-x86_64', backend: 'cuda', exe: join(root, 'engine', 'strata'), root: join(root, 'engine') } }; },
    async stop() { calls.push(['stop']); return { ok: true }; },
  };
  if (modelUpdate !== null) {
    control.modelUpdate = async options => {
      calls.push(['modelUpdate', options.configPath, !!options.signal]);
      if (modelUpdate) return modelUpdate(options, { calls, state, native: () => native });
      options.onEvent?.({ event: 'progress', step: 'x', done: 4.4e9, total: 15.26e9 });
      calls.push(['panel', native.state().jobs.at(-1).summary, native.state().jobs.at(-1).details]);
      state.update = null;
      return { ok: true, event: 'result', updated: true, needed: true, failed: false, rebuilt: false, route_changed: false, note: '' };
    };
  }
  const state = { update };
  const catalog = { families: [{ family: 'qwen4-35b-a3b', title: 'Qwen4-35B-A3B', about: 'x', images: false, experimental: false, sizes: [
    { id: 'qwen4-35b-a3b-compact', model: 'Compact', download_gb: 28, ram_needed_gb: 40, about: 'x', on_this_pc: 'fits', installed: true, images: false, experimental: false, update_available: true }] }],
    contexts: [32768, 131072], recommendation: { family: 'qwen4-35b-a3b', model: 'Compact', context: 131072 }, context_note: '' };
  const hardware = { ram_gb: 64, cpu: { name: 'cpu', cores: 16 }, engine_vendor: 'nvidia', gpus: [{ index: 0, name: 'NVIDIA GeForce RTX 5070', vendor: 'nvidia', vram_gb: 12, arch: 120, usable: true }] };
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
      else if (message.params.name === 'strata_status') result = { structuredContent: { hardware, recommendation: catalog.recommendation, install: null, running: [], summary: 'x',
        installed: { models: [{ model: 'qwen4-35b-a3b-compact', config: 'strata-qwen4-35b-a3b-compact.json', model_name: 'qwen4-35b-a3b-compact', disk_gb: 24, ready: true, ...(state.update ? { update: state.update } : {}) }] } } };
      else result = { structuredContent: { summary: 'Install finished', install: { running: false, exit_code: 0 } } };
      queueMicrotask(() => child.stdout.emit('data', Buffer.from(JSON.stringify({ jsonrpc: '2.0', id: message.id, result }) + String.fromCharCode(10))));
    } };
    return child;
  };
  const native = createNativeControl({ control, directory: data, spawnProcess, fetcher: async () => Response.json({ status: 'ok' }), requests: () => [], modelsDirectory: () => modelsDir, hardwareProbe: () => [{ index: 0, vram_gb: 12 }] });
  return { native, calls, configPath, control, state, root,
    cleanup: () => { if (earlier === undefined) delete process.env.STRATA_INSTALL_DIR; else process.env.STRATA_INSTALL_DIR = earlier; rmSync(root, { recursive: true, force: true }); } };
}
const rowOf = native => native.state().installed.models.find(m => m.model === 'qwen4-35b-a3b-compact');

test('a v2 Compact is listed ready with the v3 update offered, and nothing is asked of Control until Update is pressed', async () => {
  const f = fixture();
  try {
    await f.native.refresh(true);
    const row = rowOf(f.native);
    assert.equal(row.ready, true, 'the v2 file is a whole, runnable install');
    assert.deepEqual(row.update, { from: 'v2', to: 'v3', oldBytes: 11_489_329_152, newBytes: 15_262_613_504, converted: false, engineBytes: 0, engine: null });
    assert.deepEqual(f.calls.filter(c => c[0] === 'modelUpdate'), [], 'it is never fetched on its own');
  } finally { await f.native.close(); f.cleanup(); }
});

test('W1-13: an update that brings the engine says so: the offer carries its size, the job names the engine step first and then the v3 download', async () => {
  const engine = { shape: 'q4_lite', from: '0.1.77', to: '0.1.79', bytes: 905_000_000, lacks: ['strata_on_main'] };
  const f = fixture({ update: { from: 'v2', to: 'v3', old_bytes: 11_489_329_152, new_bytes: 15_262_613_504, converted: false, engine },
    modelUpdate: async (options, { calls, state, native }) => {
      options.onEvent?.({ event: 'progress', step: 'Updating the Qwen4 engine, then downloading v3…', done: 4.5e8, total: 9.05e8 });
      calls.push(['panel-engine', native().state().jobs.at(-1).summary, native().state().jobs.at(-1).details]);
      options.onEvent?.({ event: 'progress', step: 'Updating to the v3 file…', done: 4.4e9, total: 15.26e9 });
      calls.push(['panel-v3', native().state().jobs.at(-1).summary, native().state().jobs.at(-1).details]);
      state.update = null;
      return { ok: true, event: 'result', updated: true, needed: true, failed: false, rebuilt: true, route_changed: true, note: '' };
    } });
  try {
    await f.native.refresh(true);
    const row = rowOf(f.native);
    assert.equal(row.update.engineBytes, 905_000_000);
    assert.deepEqual(row.update.engine, { from: '0.1.77', to: '0.1.79' });
    assert.deepEqual(f.calls.filter(c => c[0] === 'modelUpdate'), [], 'nothing is downloaded until Update is pressed');
    const job = await finish(f.native, f.native.operation('update-model', { model: 'qwen4-35b-a3b-compact' }).id);
    assert.equal(job.state, 'done', job.error);
    assert.deepEqual(f.calls.find(c => c[0] === 'panel-engine'), ['panel-engine', 'Updating the Qwen4 engine, then downloading v3…', '0.45 of 0.91 GB']);
    assert.deepEqual(f.calls.find(c => c[0] === 'panel-v3'), ['panel-v3', 'Updating to the v3 file…', '4.40 of 15.26 GB']);
  } finally { await f.native.close(); f.cleanup(); }
});

test('W1-13: the engine step is in the card: the size includes the engine, one more sentence says the engine comes first, and it is in all ten languages', async () => {
  const { readFileSync } = await import('node:fs');
  const card = readFileSync(new URL('../src/components/V3UpdateCard.tsx', import.meta.url), 'utf8');
  assert.match(card, /update\.newBytes \+ \(update\.engineBytes \?\? 0\)/);
  assert.match(card, /update\.engine \? <p className="small">\{tr\("The update first installs the newer Qwen4 engine, then downloads the new file\./);
  const sentence = 'The update first installs the newer Qwen4 engine, then downloads the new file. If the engine cannot be installed, nothing else changes.';
  const en = JSON.parse(readFileSync(new URL('../src/locales/gtui-en.json', import.meta.url), 'utf8'));
  const key = Object.keys(en).find(k => en[k] === sentence);
  assert.ok(key, 'the English sentence is in the catalog');
  for (const lang of ['de', 'es', 'fr', 'he', 'ja', 'ko', 'pt', 'ru', 'zh']) {
    const cat = JSON.parse(readFileSync(new URL(`../src/locales/gtui-${lang}.json`, import.meta.url), 'utf8'));
    assert.ok(cat[key] && cat[key] !== sentence, lang);
  }
});

test('a model that is already v3 has no update row', async () => {
  const f = fixture({ update: null });
  try {
    await f.native.refresh(true);
    assert.equal(rowOf(f.native).update, undefined);
    await assert.rejects(async () => { const op = f.native.operation('update-model', { model: 'qwen4-35b-a3b-compact' }); const job = await finish(f.native, op.id); if (job.state === 'error') throw new Error(job.error); }, /no update/);
    assert.deepEqual(f.calls.filter(c => c[0] === 'modelUpdate'), []);
  } finally { await f.native.close(); f.cleanup(); }
});

test('Update: Control runs `models update` for the model\'s run config with an abort signal, the panel shows the figures, and the model list is read again', async () => {
  const f = fixture();
  try {
    await f.native.refresh(true);
    const job = await finish(f.native, f.native.operation('update-model', { model: 'qwen4-35b-a3b-compact' }).id);
    assert.equal(job.state, 'done', job.error);
    assert.deepEqual(f.calls.find(c => c[0] === 'modelUpdate'), ['modelUpdate', f.configPath, true]);
    assert.deepEqual(f.calls.find(c => c[0] === 'panel'), ['panel', 'Updating to the v3 file…', '4.40 of 15.26 GB']);
    assert.match(job.summary, /Updated to the v3 file/);
    assert.equal(rowOf(f.native).update, undefined, 'the offer is gone once the file is v3');
  } finally { await f.native.close(); f.cleanup(); }
});

test('a failed update is one plain sentence from Control and the model stays listed ready with the offer still there (v2 keeps running)', async () => {
  for (const [label, modelUpdate] of [
    ['Control says it could not', async () => ({ ok: true, event: 'result', updated: false, needed: true, failed: true, note: 'Not enough free disk space for the update: it needs about 18.3 GB and 4.0 GB are free. The model keeps running as it is.' })],
    ['Control errors', async () => { throw new Error('The model could not be updated.'); }]]) {
    const f = fixture({ modelUpdate });
    try {
      await f.native.refresh(true);
      const job = await finish(f.native, f.native.operation('update-model', { model: 'qwen4-35b-a3b-compact' }).id);
      assert.equal(job.state, 'error', label);
      assert.match(job.error, /free disk space|could not be updated/, label);
      const row = rowOf(f.native);
      assert.equal(row.ready, true, `${label}: v2 still runs`);
      assert.equal(row.update.to, 'v3', `${label}: the offer is still there`);
    } finally { await f.native.close(); f.cleanup(); }
  }
});

test('Stop during the update aborts Control\'s call (a killed update is put back by Control at its next call)', async () => {
  let aborted = false;
  const f = fixture({ modelUpdate: async options => { await new Promise((resolve, reject) => options.signal.addEventListener('abort', () => { aborted = true; reject(Object.assign(new Error('stopped'), { code: 'aborted' })); })); } });
  try {
    await f.native.refresh(true);
    const op = f.native.operation('update-model', { model: 'qwen4-35b-a3b-compact' });
    await until(() => f.calls.some(c => c[0] === 'modelUpdate'), 'the update started');
    await f.native.cancel(op.id);
    const job = await finish(f.native, op.id);
    assert.equal(job.state, 'cancelled');
    assert.equal(aborted, true);
    assert.equal(rowOf(f.native).ready, true);
  } finally { await f.native.close(); f.cleanup(); }
});

test('a Control without the command says so plainly instead of failing oddly', async () => {
  const f = fixture({ modelUpdate: null });
  try {
    await f.native.refresh(true);
    const job = await finish(f.native, f.native.operation('update-model', { model: 'qwen4-35b-a3b-compact' }).id);
    assert.equal(job.state, 'error');
    assert.match(job.error, /needs the installed Strata app/);
  } finally { await f.native.close(); f.cleanup(); }
});

test('a Compact on the main route (models/qwen4-35b-a3b/main/compact/Compact.gguf) or a Mac conversion is not taken for the persons own GGUF folder: a later Load would ask the installer for the tier file inside it', async () => {
  for (const at of [['main', 'compact'], ['metal', 'compact']]) {
    const f = fixture({ nativeAt: at });
    try {
      await f.native.refresh(true);
      assert.equal(rowOf(f.native).ownGgufDir, undefined, at.join('/'));
    } finally { await f.native.close(); f.cleanup(); }
  }
  const own = fixture({ nativeAt: ['somewhere', 'compact'] });          // a GGUF in a folder of the person's own: still remembered as theirs (#3199)
  try {
    await own.native.refresh(true);
    assert.match(String(rowOf(own.native).ownGgufDir), /somewhere/);
  } finally { await own.native.close(); own.cleanup(); }
});
