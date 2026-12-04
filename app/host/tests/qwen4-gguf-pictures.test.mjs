/**
 * Qwen4-35B-A3B UD-Q4_K_XL (the Unsloth GGUF build) reads pictures like Flash-Next: setup writes a bare `--vision` and the run config's "vision" section (strata-vision with
 * mmproj-BF16.gguf), and the `strata` program's `--vision` is a switch (engine/src/program/generate.cpp). A Load with pictures on must keep it that way: before this, the host treated
 * every Qwen4 config as a .strata build, fetched Qwen4-35B-A3B-Vision.strata and wrote `--vision <that file>`, and the engine exited at once with "unknown argument".
 * Control is a fake; nothing here starts an engine or reaches a network.
 */
import './helpers/isolate-profile.mjs';
import test from 'node:test';
import assert from 'node:assert/strict';
import { EventEmitter } from 'node:events';
import { mkdirSync, mkdtempSync, readFileSync, realpathSync, rmSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { tmpdir } from 'node:os';
import { createNativeControl } from '../server/native-control.mjs';
import { qwen4VisionInSection } from '../server/qwen4.mjs';
import { usesNativeVisionShard } from '../server/native-strata.mjs';
import { runtimeVision } from '../server/native-vision.mjs';

test('qwen4VisionInSection: the GGUF builds and a Mac tier read pictures from the "vision" section; the .strata builds on cuda / hip do not', () => {
  const base = { exe: 'component:strata-q4-lite', arch: 'qwen4exp_q4_lite', args: ['--native', '/m/trunk40.gguf'] };
  for (const name of ['qwen4-35b-a3b-ud-q4_k_xl', 'qwen4-35b-a3b-ud-iq4_xs', 'qwen4-35b-a3b-ud-iq3_xxs']) {
    assert.equal(qwen4VisionInSection({ ...base, model_name: name }), true, name);
    assert.equal(usesNativeVisionShard({ ...base, model_name: name }), false, name);
  }
  const ultra = { ...base, model_name: 'qwen4-35b-a3b-ultra', args: ['--model', '/m/Qwen4-35B-A3B-Ultra.strata'] };
  assert.equal(qwen4VisionInSection(ultra), false);
  assert.equal(usesNativeVisionShard(ultra), true);
  assert.equal(qwen4VisionInSection({ ...ultra, backend: 'metal' }), true, 'a Mac tier runs on `strata` with the bare switch (qwen4_family.metal_engine_args)');
  assert.equal(qwen4VisionInSection({ arch: 'hy4flash', args: ['--vision', 'h.strata'] }), false, 'other families are untouched');
  assert.equal(usesNativeVisionShard({ arch: 'hy4flash', args: ['--vision', 'h.strata'] }), true);
});

test('runtimeVision: a Qwen4 GGUF config with a bare --vision and a vision section is ready for pictures', () => {
  const section = { exe: '/e/strata-vision', mmproj: '/m/mmproj-BF16.gguf', model: '/m/trunk40.gguf', gpu: false, max_tokens: 300 };
  const cfg = { exe: 'component:strata-q4-lite', arch: 'qwen4exp_q4_lite', model_name: 'qwen4-35b-a3b-ud-q4_k_xl', args: ['--native', '/m/trunk40.gguf', '--vision'], vision: section };
  assert.deepEqual(runtimeVision(cfg, 'yes'), section, 'not "Prepare this model\'s vision files"');
  assert.equal(runtimeVision(cfg, 'no'), undefined);
});

function fixture({ visionArg }) {
  const root = mkdtempSync(join(realpathSync(tmpdir()), 'strata-q4gguf-vis-'));
  const install = join(root, 'install'), data = join(root, 'host-data'), modelDir = join(root, 'data', 'models', 'qwen4-35b-a3b'), engineRoot = join(root, 'engine');
  for (const d of [install, data, modelDir, engineRoot]) mkdirSync(d, { recursive: true });
  const prevInstall = process.env.STRATA_INSTALL_DIR;
  process.env.STRATA_INSTALL_DIR = install;
  const trunk = join(modelDir, 'trunk40.gguf'), shard2 = join(modelDir, 'Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf'), mmproj = join(modelDir, 'mmproj-BF16.gguf');
  const visionStrata = join(modelDir, 'Qwen4-35B-A3B-Vision.strata');
  for (const f of [trunk, shard2, mmproj, visionStrata]) writeFileSync(f, 'x');
  const configPath = join(install, 'strata-qwen4-35b-a3b-ud-q4_k_xl.json');
  const args = ['--native', trunk, '--native-dense-gguf', trunk, '--ple-gguf', shard2, '--kv', 'int8', '--spec', '2', '--max-context', '131072', ...visionArg];
  writeFileSync(configPath, JSON.stringify({
    exe: 'component:strata-q4-lite', arch: 'qwen4exp_q4_lite', model_name: 'qwen4-35b-a3b-ud-q4_k_xl', port: 8080, tokenizer: join(root, 'tok'), effort: 'high',
    args, args_written: args, vision: { exe: join(engineRoot, 'strata-vision'), mmproj, model: trunk, gpu: false, max_tokens: 300, threads: 16 },
  }));
  const saved = [], fetches = [];
  const control = {
    control: { dir: join(root, 'control'), python: 'python' }, version: '0.2.26',
    async installedModels() {
      return { install_dir: install, models: [{ id: 'qwen4-35b-a3b-ud-q4_k_xl', name: 'qwen4-35b-a3b-ud-q4_k_xl', source_config: configPath, context_tokens: 131072, backend: 'cuda', component_status: 'present', missing: [], issue_codes: [] }] };
    },
    async engine() { return { usable: true, backend: 'cuda', components_dir: join(root, 'c'), engine: { version: '0.1.74', platform: 'windows-x86_64', backend: 'cuda', exe: join(engineRoot, 'strata.exe'), root: engineRoot } }; },
    async saveProfile(_name, path) { saved.push(JSON.parse(readFileSync(path, 'utf8'))); return {}; },
    async start() { return { ok: true, state: 'ready' }; },
    async stop() { return { ok: true }; },
    async picturesFetch(opts) {   // what pictures.py answers for this family today: the .strata shard and no section
      fetches.push(opts);
      return { ok: true, event: 'result', mmproj: visionStrata, vision: null, fetched: false, note: '', family: 'qwen4-35b-a3b' };
    },
  };
  const catalog = {
    families: [{ family: 'qwen4-35b-a3b', title: 'Qwen Qwen4-35B-A3B', about: '', images: true, sizes: [{ id: 'qwen4-35b-a3b-ud-q4_k_xl', model: 'UD-Q4_K_XL', format: 'gguf', about: '', download_gb: 25, ram_needed_gb: 16, images: true, on_this_pc: 'fits', installed: true }] }],
    contexts: [131072], recommendation: { family: 'qwen4-35b-a3b', model: 'UD-Q4_K_XL', context: 131072 }, context_note: '',
  };
  const spawnProcess = () => {
    const child = new EventEmitter(); child.stdout = new EventEmitter(); child.stderr = new EventEmitter(); child.exitCode = null;
    child.kill = () => { child.exitCode = 0; queueMicrotask(() => child.emit('exit', 0)); return true; };
    child.stdin = { write(line) {
      const msg = JSON.parse(line); if (!msg.id) return;
      let result = {};
      if (msg.method === 'initialize') result = { protocolVersion: '2024-11-05' };
      else if (msg.method === 'tools/list') result = { tools: ['strata_models', 'strata_status'].map(name => ({ name })) };
      else if (msg.params?.name === 'strata_models') result = { structuredContent: catalog };
      else if (msg.params?.name === 'strata_status') result = { structuredContent: { hardware: { ram_gb: 64, cpu: { cores: 16 }, engine_vendor: 'nvidia', gpus: [{ index: 0, name: 'NVIDIA GeForce RTX 5070 Ti', vram_gb: 16, usable: true, vendor: 'nvidia' }] }, summary: 'ok' } };
      queueMicrotask(() => child.stdout.emit('data', Buffer.from(JSON.stringify({ jsonrpc: '2.0', id: msg.id, result }) + '\n')));
    } };
    return child;
  };
  const native = createNativeControl({ control, directory: data, spawnProcess, fetcher: async () => Response.json({ status: 'ok' }), requests: () => [], modelsDirectory: () => join(root, 'data') });
  const finish = async id => { for (let i = 0; i < 600; i++) { const j = native.state().jobs.find(x => x.id === id); if (j && j.state !== 'running') return j; await new Promise(r => setTimeout(r, 10)); } throw new Error('job timeout'); };
  return { native, finish, saved, fetches, mmproj, configPath, config: () => JSON.parse(readFileSync(configPath, 'utf8')),
    cleanup: async () => { await native.close(); if (prevInstall === undefined) delete process.env.STRATA_INSTALL_DIR; else process.env.STRATA_INSTALL_DIR = prevInstall; rmSync(root, { recursive: true, force: true }); } };
}

const visionTail = args => args.slice(args.indexOf('--vision'));

test('Load with pictures on keeps the GGUF build\'s bare --vision and its vision section, and fetches nothing', async () => {
  const f = fixture({ visionArg: ['--vision'] });
  try {
    await f.native.refresh(true);
    const job = await f.finish(f.native.operation('load', { model: 'qwen4-35b-a3b-ud-q4_k_xl', vision: 'yes' }).id);
    assert.equal(job.state, 'done', job.error);
    assert.equal(f.fetches.length, 0, 'the picture reader is already there: no fetch, so no `--vision <Vision.strata>`');
    const persisted = f.config();
    assert.deepEqual(visionTail(persisted.args), ['--vision'], 'the switch stays bare in the saved run config');
    assert.equal(persisted.vision.mmproj, f.mmproj);
    assert.equal(f.saved.length, 1);
    assert.ok(f.saved[0].args.includes('--vision'));
    assert.ok(!f.saved[0].args.some(a => /\.strata$/i.test(a)), 'no .strata file is passed to the GGUF engine');
    assert.equal(f.native.state().instances[0].vision, true, 'the loaded model is marked as reading pictures');
  } finally { await f.cleanup(); }
});

test('a GGUF run config an earlier Load left with `--vision <Vision.strata>` is put back to the bare switch', async () => {
  const f = fixture({ visionArg: ['--vision', 'PLACEHOLDER'] });
  try {
    const broken = f.config();
    const shard = broken.vision.model.replace('trunk40.gguf', 'Qwen4-35B-A3B-Vision.strata');
    broken.args = broken.args.map(a => a === 'PLACEHOLDER' ? shard : a); broken.args_written = [...broken.args];
    writeFileSync(f.configPath, JSON.stringify(broken));
    await f.native.refresh(true);
    const job = await f.finish(f.native.operation('load', { model: 'qwen4-35b-a3b-ud-q4_k_xl', vision: 'yes' }).id);
    assert.equal(job.state, 'done', job.error);
    const persisted = f.config();
    assert.deepEqual(visionTail(persisted.args), ['--vision']);
    assert.deepEqual(persisted.args_written, persisted.args);
    assert.ok(!f.saved.at(-1).args.includes(shard), 'the engine is started without the file');
    assert.equal(f.fetches.length, 0);
  } finally { await f.cleanup(); }
});
