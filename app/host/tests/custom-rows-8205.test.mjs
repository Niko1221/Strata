/**
 * #7483, #8205, #8096, #8588: a custom build (the person's own GGUF or .strata files) is an installed row with custom, display_name, base_family, base_model
 * and custom_bytes. The packaged host copied only a fixed list of fields from Control's row, so the Models page never saw the build (no entry in the Version
 * dropdown, "Use version" off). The fields now pass through, and a row that lacks them is completed from the build's run config.
 * The fixture is drafter-offer-7918.test.mjs's (fake Control, fake installer over MCP).
 */
import './helpers/isolate-profile.mjs';   // a test run never writes the owner's real Strata profile
import test from 'node:test';
import assert from 'node:assert/strict';
import { EventEmitter } from 'node:events';
import { mkdtempSync, mkdirSync, rmSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { tmpdir } from 'node:os';
import { createNativeControl } from '../server/native-control.mjs';

function fixture({ row, cfgExtra }) {
  const root = mkdtempSync(join(tmpdir(), 'strata-custom-row-'));
  const install = join(root, 'install'), data = join(root, 'host-data'), home = join(root, 'home'), modelsDir = join(home, 'models');
  for (const d of [install, data, modelsDir]) mkdirSync(d, { recursive: true });
  const earlier = process.env.STRATA_INSTALL_DIR;
  process.env.STRATA_INSTALL_DIR = install;
  const configPath = join(install, 'strata-inkling-2-mini-custom-sq-15-a.json');
  writeFileSync(configPath, JSON.stringify({ exe: 'component:strata-engine', tokenizer: join(root, 'tok'), args: ['--max-context', '65536'], model_name: 'inkling-2-mini-custom-sq-15-a', port: 8080, ...cfgExtra }));
  const control = {
    control: { dir: join(root, 'control'), python: join(root, 'control', 'python', 'python') }, version: '0.2.10',
    async installedModels() {
      return { install_dir: install, models: [{ id: 'inkling-2-mini-custom-sq-15-a', name: 'SQ-15-A', source_config: configPath, context_tokens: 65536, backend: 'cuda', component_status: 'present', missing: [], issue_codes: [], ...row }] };
    },
    async engine() { return { usable: true, backend: 'cuda', components_dir: join(root, 'c'), engine: { version: '0.1.60', platform: 'linux-x86_64', backend: 'cuda', exe: join(root, 'engine', 'strata'), root: join(root, 'engine') } }; },
  };
  const catalog = { families: [{ family: 'inkling-2-mini', title: 'Inkling-2-Mini', about: 'x', images: true, experimental: false, sizes: [
    { id: 'inkling-2-mini-sq-15', model: 'SQ-15', download_gb: 14, ram_needed_gb: 20, about: 'x', on_this_pc: 'fits', installed: false, images: true, experimental: false }] }],
    contexts: [32768], recommendation: { family: 'inkling-2-mini', model: 'SQ-15', context: 32768 }, context_note: '' };
  const hardware = { ram_gb: 64, cpu: { name: 'cpu', cores: 16 }, engine_vendor: 'nvidia', gpus: [{ index: 0, name: 'NVIDIA GeForce RTX 4080', vendor: 'nvidia', vram_gb: 16, arch: 89, usable: true }] };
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
      else if (message.params.name === 'strata_status') result = { structuredContent: { hardware, recommendation: catalog.recommendation, install: null, running: [], summary: 'x' } };
      else result = { structuredContent: { summary: 'x' } };
      queueMicrotask(() => child.stdout.emit('data', Buffer.from(JSON.stringify({ jsonrpc: '2.0', id: message.id, result }) + String.fromCharCode(10))));
    } };
    return child;
  };
  const fetcher = async () => Response.json({ status: 'ok' });
  const native = createNativeControl({ control, directory: data, spawnProcess, fetcher, requests: () => [], modelsDirectory: () => modelsDir, hardwareProbe: () => [{ index: 0, vram_gb: 16 }] });
  return { native, cleanup: () => { if (earlier === undefined) delete process.env.STRATA_INSTALL_DIR; else process.env.STRATA_INSTALL_DIR = earlier; rmSync(root, { recursive: true, force: true }); } };
}

const CUSTOM = { custom: true, display_name: 'SQ-15-A', base_family: 'inkling-2-mini', base_model: 'SQ-15', custom_bytes: 14_348_316_672 };

test('the custom fields of Control\'s installed row reach the Models page', async () => {
  const f = fixture({ row: CUSTOM, cfgExtra: {} });
  try {
    await f.native.refresh(true);
    const row = f.native.state().installed.models[0];
    assert.equal(row.custom, true);
    assert.equal(row.display_name, 'SQ-15-A');
    assert.equal(row.base_family, 'inkling-2-mini');
    assert.equal(row.base_model, 'SQ-15');
    assert.equal(row.custom_bytes, 14_348_316_672);
    assert.equal(row.ready, true);
  } finally { await f.native.close(); f.cleanup(); }
});

test('a row without them is completed from the build\'s run config (#7483)', async () => {
  const f = fixture({ row: {}, cfgExtra: CUSTOM });
  try {
    await f.native.refresh(true);
    const row = f.native.state().installed.models[0];
    assert.equal(row.custom, true);
    assert.equal(row.display_name, 'SQ-15-A');
    assert.equal(row.base_family, 'inkling-2-mini');
    assert.equal(row.base_model, 'SQ-15');
    assert.equal(row.custom_bytes, 14_348_316_672);
  } finally { await f.native.close(); f.cleanup(); }
});

test('an official model stays official', async () => {
  const f = fixture({ row: {}, cfgExtra: {} });
  try {
    await f.native.refresh(true);
    const row = f.native.state().installed.models[0];
    assert.equal(row.custom, undefined);
    assert.equal(row.base_family, undefined);
  } finally { await f.native.close(); f.cleanup(); }
});
