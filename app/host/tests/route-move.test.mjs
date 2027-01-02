/**
 * One engine (owner, 2026-12-14): an installed Qwen4-35B-A3B .strata model that runs on strata-q4-lite moves to the main engine BY ITSELF when Control's route rule now says main for it, with no download.
 * The app's part: the FIRST Load of such a model answers `install` (one job with progress: Control's `strata models move-to-main`, then the model loads on the main engine); the Load after it is a plain `load`;
 * when the disk (or the picture reader) does not allow the move the decision stays `load` on strata-q4-lite, no job starts, and the Models page says why in one line.
 * Control is a fake that records what the host asked it to do; nothing here starts an engine or reaches a network.
 */
import './helpers/isolate-profile.mjs';   // a test run never writes the owner's real Strata profile
import test from 'node:test';
import assert from 'node:assert/strict';
import { EventEmitter } from 'node:events';
import { mkdirSync, mkdtempSync, readFileSync, realpathSync, rmSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { tmpdir as osTmpdir } from 'node:os';
import { build } from 'esbuild';
import { createNativeControl } from '../server/native-control.mjs';
import { MOVE_TIMEOUT_MS, createControl } from '../server/control-runtime.mjs';

const tmpdir = () => realpathSync(osTmpdir());
const root0 = join(import.meta.dirname, '..');
const finish = async (native, id) => { for (let i = 0; i < 600; i++) { const job = native.state().jobs.find(j => j.id === id); if (job.state !== 'running') return job; await new Promise(r => setTimeout(r, 10)); } throw new Error('the job did not end'); };
const until = async (cond, what) => { for (let i = 0; i < 600; i++) { if (cond()) return; await new Promise(r => setTimeout(r, 10)); } throw new Error(`never happened: ${what}`); };

const WORDS = n => `Preparing the model for the faster engine (one time, about ${n} min)`;
const OK_MOVE = { build: 'Compact', minutes: 3, pictures: true, need_gb: 9.4, free_gb: 70, ok: true, reason: null, note: null, converted: false };
const SHORT_MOVE = { ...OK_MOVE, ok: false, reason: 'disk', free_gb: 4, note: 'The faster engine needs 9 GB of free disk space once, and 4 GB is free on C:. Nothing was changed; free some space, then press Load again.' };

/** A 0.2.31-shaped install: a v2 Compact with pictures on strata-q4-lite. `move` is what Control's installed row says; `moveToMain` what Control does for the move (undefined: the default success that rewrites the config to the main route). */
function fixture({ move = OK_MOVE, moveToMain = undefined } = {}) {
  const root = mkdtempSync(join(tmpdir(), 'strata-route-move-'));
  const install = join(root, 'install'), data = join(root, 'host-data'), home = join(root, 'home'), modelsDir = join(home, 'models');
  for (const d of [install, data, modelsDir]) mkdirSync(d, { recursive: true });
  const earlier = process.env.STRATA_INSTALL_DIR;
  process.env.STRATA_INSTALL_DIR = install;
  const folder = join(root, 'Strata-data', 'models', 'qwen4-35b-a3b');
  mkdirSync(folder, { recursive: true });
  const strata = join(folder, 'Qwen4-35B-A3B-Compact.strata'), ple = join(folder, 'Qwen4-35B-A3B-PLE-Q8_0.gguf'), vision = join(folder, 'Qwen4-35B-A3B-Vision.strata');
  for (const p of [strata, ple, vision]) writeFileSync(p, 'x');
  const configPath = join(install, 'strata-qwen4-35b-a3b-compact.json');
  const q4liteConfig = { exe: 'component:strata-q4-lite/strata-q4-lite', arch: 'qwen4exp_q4_lite', model_name: 'qwen4-35b-a3b-compact', port: 8080, backend: 'cuda', ui_vision_enabled: true,
    args: ['--model', strata, '--ple-gguf', ple, '--max-ctx', '131072', '--kv', 'int8', '--vision', vision] };
  writeFileSync(configPath, JSON.stringify(q4liteConfig));
  writeFileSync(process.env.STRATA_SETTINGS_FILE, JSON.stringify({ data_dir: join(root, 'host-owned', 'Strata-data'), data_dir_at: 1700000000 }));
  const calls = [], saved = [], rpc = [], state = { move };
  const mainConfig = () => {
    const main = join(folder, 'main', 'compact');
    mkdirSync(join(main, 'pack'), { recursive: true }); mkdirSync(join(main, 'vision'), { recursive: true });                 // the files the conversion made
    for (const p of [join(main, 'Compact.gguf'), join(main, 'vision', 'mmproj.gguf'), join(root, 'engine', 'strata-vision')]) { mkdirSync(join(p, '..'), { recursive: true }); writeFileSync(p, 'x'); }
    return { ...q4liteConfig, exe: 'component:strata-q4-lite', args: ['--pack', join(main, 'pack'), '--native', join(main, 'Compact.gguf'), '--native-dense-gguf', join(main, 'Compact.gguf'), '--ple-gguf', ple, '--kv-grow', '--max-context', '131072', '--vision'],
      vision: { exe: join(root, 'engine', 'strata-vision'), mmproj: join(main, 'vision', 'mmproj.gguf'), model: join(main, 'Compact.gguf'), gpu: true, max_tokens: 1024 } };
  };
  const control = {
    control: { dir: join(root, 'control'), python: join(root, 'control', 'python', 'python') }, version: '0.2.32',
    async installedModels() { return { install_dir: install, models: [{ id: 'qwen4-35b-a3b-compact', name: 'qwen4-35b-a3b-compact', source_config: configPath, context_tokens: 131072, backend: 'cuda', component_status: 'present', missing: [] }] }; },
    async engine() { return { usable: true, backend: 'cuda', components_dir: join(root, 'c'), engine: { version: '0.1.80', platform: 'windows-x86_64', backend: 'cuda', exe: join(root, 'engine', 'strata'), root: join(root, 'engine') } }; },
    async saveProfile(name, path) { calls.push(['saveProfile', name]); saved.push(JSON.parse(readFileSync(path, 'utf8'))); return {}; },
    async start() { calls.push(['start', JSON.parse(readFileSync(configPath, 'utf8')).exe]); return { ok: true }; },
    async stop() { calls.push(['stop']); return { ok: true }; },
    async picturesFetch() { calls.push(['picturesFetch']); throw new Error('a download'); },
    async modelUpdate() { calls.push(['modelUpdate']); throw new Error('a download'); },
    async draftingFetch() { calls.push(['draftingFetch']); throw new Error('a download'); },
  };
  if (moveToMain !== null) {
    control.moveToMain = async options => {
      calls.push(['moveToMain', options.configPath, !!options.signal]);
      if (moveToMain) return moveToMain(options, { calls, state, native: () => native, writeMain: () => writeFileSync(configPath, JSON.stringify(mainConfig())) });
      options.onEvent?.({ event: 'line', text: WORDS(3) });
      options.onEvent?.({ event: 'line', text: '  Converting the model for the main engine (about 30 seconds, one time) ...' });
      const job = native.state().jobs.at(-1);
      calls.push(['panel', job.kind, job.summary, job.details, job.result?.install?.label, job.result?.install?.running]);
      writeFileSync(configPath, JSON.stringify(mainConfig()));
      state.move = null;
      return { ok: true, event: 'result', moved: true, needed: true, failed: false, reason: null, note: '', minutes: 3, seconds: 150 };
    };
  }
  const catalog = { families: [{ family: 'qwen4-35b-a3b', title: 'Qwen4-35B-A3B', about: 'x', images: true, experimental: false, sizes: [
    { id: 'qwen4-35b-a3b-compact', model: 'Compact', download_gb: 28, ram_needed_gb: 40, about: 'x', on_this_pc: 'fits', installed: true, images: true, experimental: false, qwen4: { backend: 'cuda' } }] }],
    contexts: [32768, 131072], recommendation: { family: 'qwen4-35b-a3b', model: 'Compact', context: 131072 }, context_note: '' };
  const hardware = { ram_gb: 64, cpu: { name: 'cpu', cores: 16 }, engine_vendor: 'nvidia', gpus: [{ index: 0, name: 'NVIDIA GeForce RTX 5070', vendor: 'nvidia', vram_gb: 12, arch: 120, usable: true }] };
  const spawnProcess = (command, argv) => {
    if (!String(argv[0]).endsWith('strata_mcp.py')) throw new Error('no process but the installer may be started in packaged mode: ' + command + ' ' + argv.join(' '));
    const child = new EventEmitter(); child.stdout = new EventEmitter(); child.stderr = new EventEmitter(); child.exitCode = null;
    child.kill = () => { child.exitCode = 0; queueMicrotask(() => child.emit('exit', 0)); return true; };
    child.stdin = { write(line) {
      const message = JSON.parse(line); if (!message.id) return;
      if (message.method === 'tools/call') rpc.push(message.params);
      let result;
      if (message.method === 'initialize') result = { protocolVersion: '2024-11-05' };
      else if (message.method === 'tools/list') result = { tools: ['strata_models', 'strata_status', 'strata_install', 'strata_remove'].map(name => ({ name })) };
      else if (message.params.name === 'strata_models') result = { structuredContent: catalog };
      else if (message.params.name === 'strata_status') result = { structuredContent: { hardware, recommendation: catalog.recommendation, install: null, running: [], summary: 'x',
        installed: { models: [{ model: 'qwen4-35b-a3b-compact', config: 'strata-qwen4-35b-a3b-compact.json', model_name: 'qwen4-35b-a3b-compact', disk_gb: 24, ready: true, ...(state.move ? { move: state.move } : {}) }] } } };
      else result = { structuredContent: { summary: 'Install finished', install: { running: false, exit_code: 0 } } };
      queueMicrotask(() => child.stdout.emit('data', Buffer.from(JSON.stringify({ jsonrpc: '2.0', id: message.id, result }) + String.fromCharCode(10))));
    } };
    return child;
  };
  const native = createNativeControl({ control, directory: data, spawnProcess, fetcher: async () => Response.json({ status: 'ok' }), requests: () => [], modelsDirectory: () => modelsDir, hardwareProbe: () => [{ index: 0, vram_gb: 12 }] });
  return { native, calls, saved, rpc, state, root, configPath, control, config: () => JSON.parse(readFileSync(configPath, 'utf8')),
    installs: () => rpc.filter(p => p.name === 'strata_install'),
    cleanup: () => { if (earlier === undefined) delete process.env.STRATA_INSTALL_DIR; else process.env.STRATA_INSTALL_DIR = earlier; rmSync(root, { recursive: true, force: true }); } };
}
const rowOf = native => native.state().installed.models.find(m => m.model === 'qwen4-35b-a3b-compact');
const moveInstall = (f, extra = {}) => f.native.operation('install', { family: 'qwen4-35b-a3b', model: 'Compact', moveOnly: true, moveModel: 'qwen4-35b-a3b-compact', context: 131072, vision: 'yes', loadVision: 'yes', loadAfter: true, resourceProfile: 'work', ...extra });

test('the installed row carries Control\'s move: needs it, how long it takes, and whether the disk allows it', async () => {
  const f = fixture();
  try {
    await f.native.refresh(true);
    assert.deepEqual(rowOf(f.native).move, OK_MOVE);
  } finally { await f.native.close(); f.cleanup(); }
  const g = fixture({ move: SHORT_MOVE });
  try {
    await g.native.refresh(true);
    assert.equal(rowOf(g.native).move.ok, false);
    assert.match(rowOf(g.native).move.note, /free some space, then press Load again/);
  } finally { await g.native.close(); g.cleanup(); }
});

const bundle = async entry => {
  const out = await build({ stdin: { contents: `export * from '${entry}';`, resolveDir: root0, loader: 'ts' }, bundle: true, write: false, format: 'esm', platform: 'node', loader: { '.json': 'json' }, logLevel: 'silent' });
  return import(`data:text/javascript;base64,${Buffer.from(out.outputFiles[0].text).toString('base64')}`);
};

test('a strata-q4-lite config that names its picture file (--vision <Vision.strata>) has a picture setting: its row says images yes, so the page decides install only because of the move, with the move\'s own job', async () => {
  const { loadsAsIs, movesOnly } = await bundle('./src/lib/load-decision');
  const f = fixture();
  try {
    await f.native.refresh(true);
    const row = rowOf(f.native);
    assert.equal(row.images, 'yes');
    assert.equal(row.visionPrepared, true);
    const choices = { context: row.context, vision: 'yes', kv: row.kv ?? 'int8', lowRam: row.lowRamMode ?? 'auto', lingMtp: 'auto', q4Loop: 'off', imagesOffered: true, picturesByLoad: true, isLingSelected: false, isQ4Selected: true, q4Own: true };
    assert.equal(loadsAsIs(row, choices), false, 'the first Load: install');
    assert.equal(movesOnly(row, choices), true, 'because of the move alone: the move job, not the whole setup');
    assert.equal(row.readiness.action, 'prepare');
    assert.equal(loadsAsIs({ ...row, move: undefined }, choices), false, 'a stale page hint cannot override the host preparation requirement');
    assert.equal(loadsAsIs({ ...row, move: undefined, readiness: undefined }, choices), true, 'older hosts without the move or a readiness decision can load the prepared picture file');
  } finally { await f.native.close(); f.cleanup(); }
  const g = fixture({ move: null });
  try {
    await g.native.refresh(true);
    const row = rowOf(g.native);
    assert.equal(row.images, 'yes');
    assert.equal(loadsAsIs(row, { context: row.context, vision: 'yes', kv: row.kv ?? 'int8', lowRam: row.lowRamMode ?? 'auto', lingMtp: 'auto', q4Loop: 'off', imagesOffered: true, picturesByLoad: true, isLingSelected: false, isQ4Selected: true, q4Own: true }), true, 'a q4-lite model with pictures just loads');
  } finally { await g.native.close(); g.cleanup(); }
});

test('the first Load is ONE install job with the move\'s own words and progress, nothing is downloaded, no setup runs, and the model then loads on the main engine', async () => {
  const f = fixture();
  try {
    await f.native.refresh(true);
    const job = await finish(f.native, moveInstall(f).id);
    assert.equal(job.state, 'done', job.error);
    assert.equal(job.kind, 'install');
    assert.deepEqual(f.calls.find(c => c[0] === 'moveToMain').slice(0, 2), ['moveToMain', f.configPath], 'Control is asked to move this run config');
    const panel = f.calls.find(c => c[0] === 'panel');
    assert.deepEqual(panel.slice(1), ['install', WORDS(3), '  Converting the model for the main engine (about 30 seconds, one time) ...'.trim(), WORDS(3), true], 'while it runs the page reads: the plain sentence with the minutes, the converter step as its detail');
    assert.equal(f.installs().length, 0, 'no setup run: the installer was never started');
    assert.deepEqual(f.calls.filter(c => ['picturesFetch', 'modelUpdate', 'draftingFetch'].includes(c[0])), [], 'nothing is downloaded');
    const order = f.calls.map(c => c[0]);
    assert.ok(order.indexOf('moveToMain') < order.indexOf('start'), 'the model starts after the move: ' + order.join(','));
    assert.equal(f.calls.find(c => c[0] === 'start')[1], 'component:strata-q4-lite', 'it starts from the run config the move wrote (the main route)');
    assert.ok(f.saved[0].args.includes('--native') && f.saved[0].args.includes('--pack'), 'the start carries the main route\'s arguments: ' + JSON.stringify(f.saved[0].args));
    assert.ok(f.saved[0].args.includes('--vision'), 'pictures stay on');
    assert.equal(f.native.state().instances[0].status, 'ready');
    assert.equal(rowOf(f.native).move, undefined, 'the move is gone from the row');
  } finally { await f.native.close(); f.cleanup(); }
});

test('the Load after the move is a plain load: no move is offered and nothing converts', async () => {
  const f = fixture();
  try {
    await f.native.refresh(true);
    assert.equal((await finish(f.native, moveInstall(f).id)).state, 'done');
    await f.native.unload(f.native.state().instances[0].id);
    f.calls.length = 0;
    const row = (await f.native.refresh(true)).installed.models[0];
    assert.equal(row.move, undefined);
    const job = await finish(f.native, f.native.operation('load', { model: 'qwen4-35b-a3b-compact', vision: 'yes' }).id);
    assert.equal(job.state, 'done', job.error);
    assert.deepEqual(f.calls.filter(c => c[0] === 'moveToMain'), []);
    assert.equal(f.installs().length, 0);
  } finally { await f.native.close(); f.cleanup(); }
});

test('a short disk: the move does not start, no conversion is asked of Control, the run config is as it was and the job says why in Control\'s own sentence', async () => {
  const f = fixture({ move: SHORT_MOVE });
  try {
    await f.native.refresh(true);
    const before = readFileSync(f.configPath, 'utf8');
    const job = await finish(f.native, moveInstall(f).id);
    assert.equal(job.state, 'error');
    assert.equal(job.error, SHORT_MOVE.note);
    assert.deepEqual(f.calls.filter(c => c[0] === 'moveToMain' || c[0] === 'start'), []);
    assert.equal(readFileSync(f.configPath, 'utf8'), before);
  } finally { await f.native.close(); f.cleanup(); }
});

test('a move that did not happen (Control says moved false) ends the job with its sentence, the model is not started on a half state and the run config is as it was', async () => {
  const f = fixture({ moveToMain: async () => ({ ok: true, event: 'result', moved: false, needed: true, failed: true, reason: 'convert', note: 'The model could not be prepared for the faster engine (disk full). Nothing was changed, and the next Load tries again.' }) });
  try {
    await f.native.refresh(true);
    const before = readFileSync(f.configPath, 'utf8');
    const job = await finish(f.native, moveInstall(f).id);
    assert.equal(job.state, 'error');
    assert.match(job.error, /could not be prepared for the faster engine.*next Load tries again/);
    assert.equal(f.calls.filter(c => c[0] === 'start').length, 0);
    assert.equal(readFileSync(f.configPath, 'utf8'), before);
    assert.equal(rowOf(f.native).move.ok, true, 'the next Load offers the move again');
  } finally { await f.native.close(); f.cleanup(); }
});

test('Stop during the move ends Control\'s program, the job is stopped, nothing loads and the config is as it was', async () => {
  let release;
  const gate = new Promise(r => { release = r; });
  const f = fixture({ moveToMain: async options => { options.signal.addEventListener('abort', () => release(), { once: true }); await gate; throw Object.assign(new Error('stopped'), { code: 'move_failed' }); } });
  try {
    await f.native.refresh(true);
    const before = readFileSync(f.configPath, 'utf8');
    const id = moveInstall(f).id;
    await until(() => f.calls.some(c => c[0] === 'moveToMain'), 'the move started');
    await f.native.cancel(id);
    const job = await finish(f.native, id);
    assert.equal(job.state, 'cancelled');
    await new Promise(r => setTimeout(r, 30));
    assert.equal(f.calls.filter(c => c[0] === 'start').length, 0);
    assert.equal(f.installs().length, 0, 'the installer was not asked to cancel anything');
    assert.equal(readFileSync(f.configPath, 'utf8'), before);
  } finally { await f.native.close(); f.cleanup(); }
});

test('the move is refused for a model the row does not say moves, and for a Control without the command', async () => {
  const f = fixture({ move: null });
  try {
    await f.native.refresh(true);
    const job = await finish(f.native, moveInstall(f).id);
    assert.equal(job.state, 'error');
    assert.match(job.error, /needs no move/);
  } finally { await f.native.close(); f.cleanup(); }
  const g = fixture({ moveToMain: null });
  try {
    await g.native.refresh(true);
    const job = await finish(g.native, moveInstall(g).id);
    assert.equal(job.state, 'error');
    assert.match(job.error, /installed Strata app/);
  } finally { await g.native.close(); g.cleanup(); }
});

test('without moveOnly the install is the setup run as before (a changed choice prepares again), and the move job has no other way in', async () => {
  const f = fixture();
  try {
    await f.native.refresh(true);
    const job = await finish(f.native, f.native.operation('install', { family: 'qwen4-35b-a3b', model: 'Compact', context: 65536, vision: 'yes', loadAfter: false }).id);
    assert.equal(job.state, 'done', job.error);
    assert.deepEqual(f.calls.filter(c => c[0] === 'moveToMain'), [], 'a plain install never runs the move');
    assert.ok(f.installs().length >= 1, 'the setup run is the installer');
  } finally { await f.native.close(); f.cleanup(); }
});

test('Control\'s move has its own time limit, not the 300 s of an engine start, and is asked through `strata models move-to-main` with no network allowed', async () => {
  assert.ok(MOVE_TIMEOUT_MS >= 30 * 60_000 && MOVE_TIMEOUT_MS <= 3 * 3600_000, 'a conversion of the biggest tier on a slow disk, but not for ever');
  assert.notEqual(MOVE_TIMEOUT_MS, 300_000);
  const seen = [];
  const run = async (args, options) => { seen.push({ args, options }); return { code: 0, json: { ok: true, event: 'result', moved: true }, text: '', stderr: '' }; };
  const control = createControl({ control: { dir: '/c', python: '/c/python', cli: '/c/strata.py' }, run });
  const got = await control.moveToMain({ configPath: '/i/strata-x.json', onEvent: () => {}, signal: new AbortController().signal });
  assert.equal(got.moved, true);
  assert.deepEqual(seen[0].args, ['models', 'move-to-main', '--config', '/i/strata-x.json', '--output', 'jsonl']);
  assert.equal(seen[0].options.timeoutMs, MOVE_TIMEOUT_MS);
  assert.notEqual(seen[0].options.acquire, true, 'the move never lets Control acquire: it makes files from the ones that are here');
  const failing = createControl({ control: { dir: '/c', python: '/c/python', cli: '/c/strata.py' }, run: async () => ({ code: 1, json: null, text: '', stderr: 'boom' }) });
  await assert.rejects(() => failing.moveToMain({ configPath: '/x' }), e => e.code === 'move_failed' && /boom/.test(e.message));
});

test('the page: the decision is the load-decision module, the first Load of a moving model sends install with moveOnly, and the short-disk line is shown from Control\'s row', () => {
  const page = readFileSync(join(root0, 'src/components/NativeModels.tsx'), 'utf8');
  assert.match(page, /import \{ loadsAsIs, moveNote, movesOnly \} from '\.\.\/lib\/load-decision';/);
  assert.match(page, /const convert = movesOnly\(installed, choices\) [\s\S]*?else if \(installed && convert\) \{[\s\S]{0,700}kind: 'install', args: \{ \.\.\.downloadValues, \.\.\.preflight, moveOnly: true, moveModel: installed\.model \}/);
  assert.match(page, /\{!active && installed && moveNote\(installed\) \? <p className="small muted native-move-note" role="status">\{tr\(moveNote\(installed\)!\)\}<\/p> : null\}/);
  const server = readFileSync(join(root0, 'server/native-control.mjs'), 'utf8');
  assert.match(server, /if\(args\.moveOnly===true\)return moveToMain\(job,args\);\s*\n\s*args=await controlDrafter\(chatDownloadArgs\(args\)\)/, 'the move comes before any draft-layer download of the install');
  assert.match(server, /if\(job\.kind==='install'&&job\.abort\)\{job\.abort\.abort\(\)/);
});

test('the words the page shows (the minutes sentence and Control\'s short-disk and no-reader sentences) are in the English catalog and in all nine languages, and match what Control and the host say', async () => {
  const { readFileSync: rf } = await import('node:fs');
  const py = rf(join(root0, '../../terminal/strata_control/qwen4_move.py'), 'utf8');
  assert.ok(py.includes('PREPARING = "Preparing the model for the faster engine (one time, about {n} min)"'));
  const en = JSON.parse(rf(join(root0, 'src/locales/upd-en.json'), 'utf8'));
  const sentences = ['Preparing the model for the faster engine (one time, about {0} min)',
    'The faster engine needs {0} GB of free disk space once, and {1} GB is free on {2}. Nothing was changed; free some space, then press Load again.',
    'The faster engine needs the picture reader and the picture file, and one of them is not here. Nothing was changed; update the engine in Settings, then press Load again.'];
  for (const text of sentences) {
    const key = Object.keys(en).find(k => en[k] === text);
    assert.ok(key, `"${text}" has a key`);
    for (const lang of ['de', 'es', 'fr', 'he', 'ja', 'ko', 'pt', 'ru', 'zh']) {
      const cat = JSON.parse(rf(join(root0, `src/locales/upd-${lang}.json`), 'utf8'));
      assert.ok(cat[key] && cat[key] !== text, `${lang}: ${key}`);
      for (const slot of text.match(/\{\d\}/g) ?? []) assert.ok(cat[key].includes(slot), `${lang} keeps ${slot}`);
    }
  }
  // Control's own text (python) is the English sentence with its numbers in the slots
  assert.ok(py.includes('The faster engine needs {need / 1e9:.0f} GB of free disk space once, and {(free_bytes or 0) / 1e9:.0f} GB is free on {_drive(folder)}. '));
  assert.ok(py.includes('"Nothing was changed; free some space, then press Load again."'));
  assert.ok(py.includes('The faster engine needs the picture reader and the picture file, and one of them is not here. Nothing was changed; update the engine in Settings, then press Load again.'));
});
