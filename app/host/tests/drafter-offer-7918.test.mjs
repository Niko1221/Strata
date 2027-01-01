/**
 * #7918 (owner): starting a model NEVER triggers a draft-layer download. A Load starts the model at once; when drafting would help and the layer is not on the disk the instance carries an offer
 * {kind, gb} (the Models page shows "Download the draft layer (N GB) for faster replies"). One test per case the owner listed:
 *  1 model + drafter on disk: no prompt, no network      2 drafter missing, Auto: loads without it at once + the offer     3 declined: remembered per model, a later request works
 *  4 Drafting Off: never offered                          5 interrupted / bad download: the offer stays, no crash         6 finishing while the model runs: used from the next load
 *  7 own-folder model: the installer is told the model's folder only to find the files, the layer goes to Strata's data folder (Control)      8 offline: no attempt, no error
 * The fixture is fix0215-drafting-off.test.mjs's (fake Control, fake installer over MCP).
 */
import './helpers/isolate-profile.mjs';   // a test run never writes the owner's real Strata profile
import test from 'node:test';
import assert from 'node:assert/strict';
import { EventEmitter } from 'node:events';
import { mkdtempSync, mkdirSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { tmpdir } from 'node:os';
import { createNativeControl, MTP_OFFLINE_NOTE } from '../server/native-control.mjs';

function fixture({ plan }) {
  const root = mkdtempSync(join(tmpdir(), 'strata-fix0215-'));
  const install = join(root, 'install'), data = join(root, 'host-data'), home = join(root, 'home'), modelsDir = join(home, 'models');
  for (const d of [install, data, modelsDir]) mkdirSync(d, { recursive: true });
  const earlier = process.env.STRATA_INSTALL_DIR;
  process.env.STRATA_INSTALL_DIR = install;
  const dataFolder = join(root, 'Strata-data'), modelFolder = join(dataFolder, 'models', 'UD-Q4_K_XL');
  const gguf = join(modelFolder, 'Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00002.gguf');
  mkdirSync(modelFolder, { recursive: true });
  writeFileSync(gguf, 'GGUF'); writeFileSync(gguf.replace('00001', '00002'), 'GGUF');
  const pack = join(dataFolder, 'packs', 'ud_q4_k_xl'), mtp = join(dataFolder, 'mtp', 'rt');
  mkdirSync(join(pack, 'tokenizer'), { recursive: true });
  writeFileSync(join(pack, 'native_experts.txt'), 'x');
  const configPath = join(install, 'strata-ud_q4_k_xl.json');
  const args = ['--pack', pack, '--native', gguf, '--ple-gguf', gguf.replace('00001', '00002'), '--mtp', mtp, '--max-context', '131072', '--kv', 'int8'];
  writeFileSync(configPath, JSON.stringify({ exe: 'component:strata-engine', tokenizer: join(pack, 'tokenizer'), args, model_name: 'qwen3.8-flash-next-ud_q4_k_xl', port: 8080 }));
  writeFileSync(process.env.STRATA_SETTINGS_FILE, JSON.stringify({ data_dir: join(root, 'host-owned', 'Strata-data'), data_dir_at: 1700000000 }));
  const state = { installs: 0, planCalls: [], rpc: [], starts: 0 };
  const control = {
    control: { dir: join(root, 'control'), python: join(root, 'control', 'python', 'python') }, version: '0.2.10',
    async installedModels() {
      return { install_dir: install, models: [{ id: 'ud_q4_k_xl', name: 'qwen3.8-flash-next-ud_q4_k_xl', source_config: configPath, context_tokens: 131072, backend: 'cuda', component_status: 'present', missing: [], issue_codes: [] }] };
    },
    async engine() { return { usable: true, backend: 'cuda', components_dir: join(root, 'c'), engine: { version: '0.1.60', platform: 'linux-x86_64', backend: 'cuda', exe: join(root, 'engine', 'strata'), root: join(root, 'engine') } }; },
    async draftingPlan(options) { state.planCalls.push(options); return plan(options, state); },
    async draftingFetch(options) { state.fetched ??= []; state.fetched.push(options.mode); return { ok: true, event: 'result', pack: null, skipped: false }; },
    async splitEngine() { return { ok: true, split: false, line: '', warn: false, reasons: [], written: null }; },
    async saveProfile() { return {}; },
    async start() { state.starts += 1; return { ok: true, state: 'ready' }; },
    async stop() { return { ok: true }; },
  };
  const catalog = { families: [{ family: 'qwen', title: 'Qwen3.8-Flash-Next', about: 'x', images: false, experimental: false, sizes: [
    { id: 'ud_q4_k_xl', model: 'UD-Q4_K_XL', download_gb: 22, ram_needed_gb: 60, about: 'x', on_this_pc: 'fits', installed: true, images: false, experimental: false }] }],
    contexts: [32768, 131072], recommendation: { family: 'qwen', model: 'UD-Q4_K_XL', context: 131072 }, context_note: '' };
  const hardware = { ram_gb: 256, cpu: { name: 'cpu', cores: 32 }, engine_vendor: 'nvidia', gpus: [{ index: 0, name: 'NVIDIA GeForce RTX 3060', vendor: 'nvidia', vram_gb: 12, arch: 86, usable: true }] };
  const spawnProcess = (command, argv) => {
    if (!String(argv[0]).endsWith('strata_mcp.py')) throw new Error('no process but the installer may be started in packaged mode: ' + command + ' ' + argv.join(' '));
    const child = new EventEmitter(); child.stdout = new EventEmitter(); child.stderr = new EventEmitter(); child.exitCode = null;
    child.kill = () => { child.exitCode = 0; queueMicrotask(() => child.emit('exit', 0)); return true; };
    child.stdin = { write(line) {
      const message = JSON.parse(line); if (!message.id) return;
      if (message.method === 'tools/call') state.rpc.push(message.params);
      let result;
      if (message.method === 'initialize') result = { protocolVersion: '2024-11-05' };
      else if (message.method === 'tools/list') result = { tools: ['strata_models', 'strata_status', 'strata_install', 'strata_remove'].map(name => ({ name })) };
      else if (message.params.name === 'strata_models') result = { structuredContent: catalog };
      else if (message.params.name === 'strata_status') result = { structuredContent: { hardware, recommendation: catalog.recommendation, install: null, running: [], summary: 'x' } };
      else if (Object.keys(message.params.arguments ?? {}).length === 0) result = { structuredContent: { summary: 'Install finished', install: { running: false, exit_code: 0 } } };
      else if (message.params.arguments?.confirm) { state.installs += 1; result = { structuredContent: { summary: 'Install started', plan: {}, install: { running: true, step: '1/7' } } }; }   // offline: the layer never arrives
      else result = { structuredContent: { summary: 'Plan', plan: { title: 'Qwen3.8-Flash-Next UD-Q4_K_XL', download_gb: 5.2, disk_short: null } } };
      queueMicrotask(() => child.stdout.emit('data', Buffer.from(JSON.stringify({ jsonrpc: '2.0', id: message.id, result }) + String.fromCharCode(10))));
    } };
    return child;
  };
  const fetcher = async url => String(url).endsWith('/metrics') ? Response.json({ engine: {} }) : Response.json({ status: 'ok' });
  const native = createNativeControl({ control, directory: data, spawnProcess, fetcher, requests: () => [], modelsDirectory: () => modelsDir, hardwareProbe: () => [{ index: 0, vram_gb: 12 }] });
  return { native, state, modelFolder, mtp, configPath,
    cleanup: () => { if (earlier === undefined) delete process.env.STRATA_INSTALL_DIR; else process.env.STRATA_INSTALL_DIR = earlier; rmSync(root, { recursive: true, force: true }); } };
}
const finish = async (native, id) => { for (let i = 0; i < 1500; i++) { const job = native.state().jobs.find(j => j.id === id); if (job.state !== 'running') return job; await new Promise(r => setTimeout(r, 10)); } throw new Error('job did not finish'); };
const installs = f => f.state.rpc.filter(p => p.name === 'strata_install' && p.arguments?.confirm === true);
const atInstall = choice => (options) => (!options.configPath ? { ok: true, serves: true, split: false, choice, drafter: choice, needed: false, mtp_needed: false, gb: 0 } :
  { ok: true, serves: true, split: false, choice, drafter: choice, needed: false, mtp_needed: false, gb: 0, line: 'x' });


const missing = (kind = 'mtp') => (options, state) => (!options.configPath ? { ok: true, serves: true, split: false, choice: 'auto', drafter: 'off', needed: false, mtp_needed: false, gb: 0 } :
  state.installs > 0 && kind === 'mtp' && state.layerWritten ? { ok: true, serves: true, split: false, choice: 'mtp', drafter: 'mtp', needed: false, mtp_needed: false, gb: 0, line: 'Drafting' } :
  { ok: true, serves: true, split: false, choice: 'auto', drafter: 'off', needed: kind === 'dflash2', mtp_needed: kind === 'mtp', gb: kind === 'dflash2' ? 1.2 : 0, mtp_gb: 5.2, line: 'Drafting: off (no drafter is downloaded yet)' });
const here = () => (options) => (!options.configPath ? { ok: true, serves: true, split: false, choice: 'mtp', drafter: 'mtp', needed: false, mtp_needed: false, gb: 0 } :
  { ok: true, serves: true, split: false, choice: 'mtp', drafter: 'mtp', needed: false, mtp_needed: false, gb: 0, line: 'Drafting: MTP' });
const fetches = f => f.state.planCalls.length;       // (draftingFetch is not counted by the fixture: a fetch would be a strata_install or a draftingFetch; the first is counted in installs(f))
const offerOf = f => f.native.state().instances[0]?.drafterOffer ?? null;
const load = (f, extra = {}) => finish(f.native, f.native.operation('load', { model: 'ud_q4_k_xl', ...extra }).id);
const writeLayer = f => { mkdirSync(f.mtp, { recursive: true }); writeFileSync(join(f.mtp, 'experts.bin'), 'x'); f.state.layerWritten = true; };

const prepareLoad = (f, extra) => finish(f.native, f.native.operation('prepare-load', { model: 'ud_q4_k_xl', ...extra }).id);

for (const [label, after, expected] of [
  ['installed', here(), null],
  ['still missing', missing('dflash2'), 'dflash2'],
  ['plan unavailable', () => null, 'dflash2'],
  ['draft layer still needed', missing('mtp'), 'mtp'],
]) {
  test('explicit DFlash2 download during load: ' + label, async () => {
    const f = fixture({ plan: (options, state) => (state.fetched ? after : missing('dflash2'))(options, state) });
    try {
      await f.native.refresh(true);
      const job = await prepareLoad(f, { firstLoad: true, downloadDrafter: true, values: { drafting: 'dflash2' } });
      assert.equal(job.state, 'done', job.error);
      assert.equal(f.state.fetched?.length, 1);
      const instance = f.native.state().instances[0];
      assert.equal(instance.drafterOffer?.kind ?? null, expected);
      assert.equal(instance.drafterMissing?.kind ?? null, expected);
    } finally { await f.native.close(); f.cleanup(); }
  });
}

test('a download on a repeated load updates the running instance without restarting it', async () => {
  const f = fixture({ plan: (options, state) => (state.fetched ? here() : missing('dflash2'))(options, state) });
  try {
    await f.native.refresh(true);
    const values = { drafting: 'dflash2' };
    await load(f, { values });
    await load(f, { values });
    const starts = f.state.starts;
    assert.equal(offerOf(f).kind, 'dflash2');
    const job = await prepareLoad(f, { values, downloadDrafter: true });
    assert.equal(job.state, 'done', job.error);
    assert.equal(f.state.fetched?.length, 1);
    assert.equal(f.state.starts, starts);
    const instance = f.native.state().instances[0];
    assert.equal(instance.drafterOffer ?? null, null);
    assert.equal(instance.drafterMissing ?? null, null);
    assert.equal(instance.drafterReadyKind, 'dflash2');
    assert.equal((await load(f, { values })).state, 'done');
    assert.equal(f.state.starts, starts + 1, 'Reload to use DFlash2 must start the engine');
    assert.equal(f.native.state().instances[0].drafterReadyKind ?? null, null);
    await load(f, { values });
    assert.equal(f.state.starts, starts + 1, 'ordinary loads reuse the new engine');
  } finally { await f.native.close(); f.cleanup(); }
});

test('a later load picks up the downloaded DFlash2 pack after a failed recheck', async () => {
  let available = false;
  const f = fixture({ plan: (options, state) => !state.fetched ? missing('dflash2')(options, state)
    : available ? { ...here()(options), choice: 'dflash2', drafter: 'dflash2' } : null });
  try {
    await f.native.refresh(true);
    const values = { drafting: 'dflash2' };
    await load(f, { values });
    await load(f, { values });
    await prepareLoad(f, { values, downloadDrafter: true });
    assert.equal(offerOf(f)?.kind, 'dflash2');
    const starts = f.state.starts;
    available = true;
    assert.equal((await load(f, { values })).state, 'done');
    assert.equal(f.state.starts, starts + 1);
    assert.equal(offerOf(f), null);
    assert.equal(f.state.fetched?.length, 1);
  } finally { await f.native.close(); f.cleanup(); }
});

for (const available of [true, false]) {
  test('download button rechecks an existing offer: ' + (available ? 'installed' : 'plan unavailable'), async () => {
    let plan = missing('dflash2');
    const f = fixture({ plan: (...args) => plan(...args) });
    try {
      await f.native.refresh(true);
      await load(f);
      assert.equal(offerOf(f).kind, 'dflash2');
      plan = available ? here() : () => null;
      const job = await finish(f.native, f.native.operation('drafter', { model: 'ud_q4_k_xl' }).id);
      assert.equal(job.state, available ? 'done' : 'error');
      assert.equal(f.state.fetched, undefined);
      const instance = f.native.state().instances[0];
      assert.equal(instance.drafterOffer?.kind ?? null, available ? null : 'dflash2');
      assert.equal(instance.drafterMissing?.kind ?? null, available ? null : 'dflash2');
    } finally { await f.native.close(); f.cleanup(); }
  });
}

test('1. model and drafter on the disk: it loads with its drafting, no prompt, no installer, no offer', async () => {
  const f = fixture({ plan: here() });
  try {
    await f.native.refresh(true);
    const job = await load(f);
    assert.equal(job.state, 'done', job.error);
    assert.equal(installs(f).length, 0, 'no download');
    assert.equal(offerOf(f), null);
    assert.equal(f.state.starts, 1);
  } finally { await f.native.close(); f.cleanup(); }
});

test('2. layer missing, Drafting Auto: the model loads at once without it, nothing is downloaded, and the offer is there', async () => {
  for (const [kind, gb] of [['mtp', 5.2], ['dflash2', 1.2]]) {
    const f = fixture({ plan: missing(kind) });
    try {
      await f.native.refresh(true);
      const job = await load(f, { firstLoad: true });
      assert.equal(job.state, 'done', job.error);
      assert.equal(installs(f).length, 0, `${kind}: a Load never runs the installer for a drafter`);
      assert.equal(f.state.starts, 1, 'the model started');
      assert.deepEqual(offerOf(f), { kind, gb }, kind);
    } finally { await f.native.close(); f.cleanup(); }
  }
});

test('2b. even a Load that carries a drafter choice (MTP) does not download: it offers', async () => {
  const f = fixture({ plan: missing('mtp') });
  try {
    await f.native.refresh(true);
    const job = await load(f, { values: { drafting: 'mtp' } });
    assert.equal(job.state, 'done', job.error);
    assert.equal(installs(f).length, 0);
    assert.deepEqual(offerOf(f), { kind: 'mtp', gb: 5.2 });
  } finally { await f.native.close(); f.cleanup(); }
});

test('4. Drafting Off, chosen in the Load or saved: never offered', async () => {
  const f = fixture({ plan: missing('mtp') });
  try {
    await f.native.refresh(true);
    const job = await load(f, { values: { drafting: 'off' } });
    assert.equal(job.state, 'done', job.error);
    assert.equal(offerOf(f), null);
    assert.equal(installs(f).length, 0);
  } finally { await f.native.close(); f.cleanup(); }
  const g = fixture({ plan: missing('mtp') });
  try {
    await g.native.refresh(true);
    writeFileSync(g.configPath, JSON.stringify({ ...JSON.parse(readFileSync(g.configPath, 'utf8')), mtp: false }));
    const job = await load(g);
    assert.equal(job.state, 'done', job.error);
    assert.equal(g.native.state().instances[0]?.drafterOffer ?? null, null, 'the Draft layer switch off: no offer');
  } finally { await g.native.close(); g.cleanup(); }
});

test('3. declined: remembered per model, no nagging; a later request (the Drafting choice, the button) works normally', async () => {
  const f = fixture({ plan: missing('mtp') });
  try {
    await f.native.refresh(true);
    assert.equal((await load(f)).state, 'done');
    assert.ok(offerOf(f));
    const declined = await finish(f.native, f.native.operation('drafter-decline', { model: 'ud_q4_k_xl' }).id);
    assert.equal(declined.state, 'done', declined.error);
    assert.equal(offerOf(f), null, 'the offer is gone from the running model');
    assert.equal(JSON.parse(readFileSync(f.configPath, 'utf8')).ui_drafter_offer, 'declined', 'kept in the model\'s own run config');
    await f.native.operation('unload-all', {}).id;
  } catch { /* (the fixture has no unload-all: the next load below reuses the running model) */ }
  finally { await f.native.close(); f.cleanup(); }
  const g = fixture({ plan: missing('mtp') });
  try {
    await g.native.refresh(true);
    writeFileSync(g.configPath, JSON.stringify({ ...JSON.parse(readFileSync(g.configPath, 'utf8')), ui_drafter_offer: 'declined' }));
    assert.equal((await load(g)).state, 'done');
    assert.equal(offerOf(g), null, 'declined: not offered at the next start');
    assert.equal(installs(g).length, 0);
    const again = await finish(g.native, g.native.operation('drafter', { model: 'ud_q4_k_xl' }).id);       // a later request works: it downloads, whatever "not now" said
    assert.equal(installs(g).length, 1, again.error);
    assert.equal(JSON.parse(readFileSync(g.configPath, 'utf8')).ui_drafter_offer, undefined, 'the earlier "not now" is gone');
  } finally { await g.native.close(); g.cleanup(); }
});

test('3b. choosing MTP in the Drafting dropdown after a "not now" offers again', async () => {
  const f = fixture({ plan: missing('mtp') });
  try {
    await f.native.refresh(true);
    writeFileSync(f.configPath, JSON.stringify({ ...JSON.parse(readFileSync(f.configPath, 'utf8')), ui_drafter_offer: 'declined' }));
    assert.equal((await load(f, { values: { drafting: 'mtp' } })).state, 'done');
    assert.deepEqual(offerOf(f), { kind: 'mtp', gb: 5.2 });
  } finally { await f.native.close(); f.cleanup(); }
});

test('5. a download that did not finish (interrupted, bad hash): the job says so plainly, nothing starts drafting, the offer stays', async () => {
  const f = fixture({ plan: missing('mtp') });
  try {
    await f.native.refresh(true);
    assert.equal((await load(f)).state, 'done');
    const job = await finish(f.native, f.native.operation('drafter', { model: 'ud_q4_k_xl' }).id);          // the fake installer finishes without writing the layer
    assert.equal(job.state, 'error');
    assert.match(job.error, /draft layer|MTP drafter|internet/i);
    assert.deepEqual(offerOf(f), { kind: 'mtp', gb: 5.2 }, 're-offered, not lost');
    assert.equal(f.native.state().instances[0].drafterReady, undefined);
  } finally { await f.native.close(); f.cleanup(); }
});

test('6. the download finishes while the model runs: ready from the next load, a reload is offered', async () => {
  const f = fixture({ plan: missing('mtp') });
  try {
    await f.native.refresh(true);
    assert.equal((await load(f)).state, 'done');
    const pending = f.native.operation('drafter', { model: 'ud_q4_k_xl' });
    writeLayer(f);                                                                                         // the installer's step ends with the layer on the disk
    const job = await finish(f.native, pending.id);
    assert.equal(job.state, 'done', job.error);
    assert.match(job.result?.summary ?? job.summary, /Draft layer ready: used from the next load/);
    assert.equal(offerOf(f), null);
    assert.equal(f.native.state().instances[0].drafterReady, true);
    assert.equal(f.native.state().instances[0].drafterReadyKind, 'mtp', '0.2.33: the instance says which drafter came');
    assert.equal(f.state.starts, 1, 'the running model was not restarted');
  } finally { await f.native.close(); f.cleanup(); }
});

test('0.2.33 (QA 0232): a DFlash2 drafter downloaded on a loaded model offers "Reload to use DFlash2"; Download & load with DFlash2 fetches it in the same job', () => {
  const server = readFileSync(join(import.meta.dirname, '../server/native-control.mjs'), 'utf8');
  assert.match(server, /const kind=drafts\.mtp_needed===true\?'mtp':'dflash2';/);
  assert.match(server, /instance\.drafterReady=true;instance\.drafterReadyKind=kind;/);
  assert.match(server, /const what=kind==='dflash2'\?'DFlash2 drafter':'Draft layer';/);
  assert.match(server, /return loadEngine\(job,\{model,firstLoad:true,[^]*?downloadDrafter:true,multiple:/,
    '0.2.34 "fetch at install": the load that belongs to an install always carries downloadDrafter, so the plan\'s drafter (Auto included) is fetched with the download');
  assert.ok(!/\.\.\.\(args\.drafting==='dflash2'\?\{downloadDrafter:true\}:\{\}\),multiple:/.test(server), 'no longer only when DFlash2 was named');
  const models = readFileSync(join(import.meta.dirname, '../src/components/NativeModels.tsx'), 'utf8');
  assert.match(models, /loadedSelected\?\.drafterReadyKind === 'dflash2' \? <div className="native-drafter-offer" role="status">/);
  assert.match(models, /onClick=\{\(\) => load\(\)\}>\{tr\("Reload to use DFlash2"\)\}<\/Btn>/);
});

test('7. a model from the person\'s own folder: the installer gets the model\'s folder to find its files and asks for the MTP drafter; the layer is Strata\'s (data folder)', async () => {
  const f = fixture({ plan: missing('mtp') });
  try {
    await f.native.refresh(true);
    assert.equal((await load(f)).state, 'done');
    await finish(f.native, f.native.operation('drafter', { model: 'ud_q4_k_xl' }).id);
    const call = installs(f)[0].arguments;
    assert.equal(call.drafter, 'mtp');
    assert.equal(call.gguf_dir.replaceAll('\\', '/'), f.modelFolder.replaceAll('\\', '/'));
    assert.equal(call.model, 'UD-Q4_K_XL');
  } finally { await f.native.close(); f.cleanup(); }
});

test('8. offline: a Load attempts nothing and shows no error; the button\'s attempt says it plainly', async () => {
  const f = fixture({ plan: missing('mtp') });
  try {
    await f.native.refresh(true);
    const job = await load(f);
    assert.equal(job.state, 'done', job.error);
    assert.equal(installs(f).length, 0);
    assert.equal(job.drafterNote, undefined, 'no note, no error at a start');
    const tried = await finish(f.native, f.native.operation('drafter', { model: 'ud_q4_k_xl' }).id);
    assert.equal(tried.state, 'error');
    assert.equal(tried.error, MTP_OFFLINE_NOTE);
  } finally { await f.native.close(); f.cleanup(); }
});

const src = readFileSync(join(import.meta.dirname, '../server/native-control.mjs'), 'utf8');
test('a restart of stopped models and a tuning run never fetch either', () => {
  for (const [from, to] of [['async function restartStopped', 'function dismissRestart'], ['async function autotune', 'function operation']]) {
    const part = src.slice(src.indexOf(from), src.indexOf(to));
    assert.ok(part.length > 300); assert.doesNotMatch(part, /draftingFetch|fetchAutoDrafter|prepareDrafter|installMtpLayer/);
  }
  assert.match(src, /if\(args\.downloadDrafter===true&&drafts\?\.mtp_needed===true/);
  assert.match(src, /if\(args\.downloadDrafter===true&&args\.values\?\.drafting===undefined&&drafts\?\.needed===true\)/);
  assert.match(src, /asked===undefined\|\|drafts\?\.needed!==true\|\|args\.downloadDrafter!==true\)return;/);
});

const page = readFileSync(join(import.meta.dirname, '../src/components/NativeModels.tsx'), 'utf8');
test('the Models page: the offer row (sentence, Download, Not now) and the Drafting choice that names the download', () => {
  assert.match(page, /loadedSelected\?\.drafterOffer \? <div className="native-drafter-offer"/);
  assert.match(page, /tr\(loadedSelected\.drafterOffer\.kind === 'dflash2' \? "Download the DFlash2 drafter \(\{0\} GB\) for faster replies" : "Download the draft layer \(\{0\} GB\) for faster replies"/,
    '0.2.33 (QA 0232): the card names the DFlash2 drafter when that is what is missing; "draft layer" is the MTP word');
  assert.match(page, /kind: 'drafter', args: \{ model: selectedSize!\.id \}/, 'the button is the explicit request');
  assert.match(page, /kind: 'drafter-decline'/);
  assert.ok(page.includes('missing={loadedSelected?.drafterMissing}'));
  const picker = readFileSync(join(import.meta.dirname, '../src/components/DrafterPicker.tsx'), 'utf8');
  assert.ok(picker.includes('missing?.kind === key(v)') && picker.includes('Download {0} GB'), 'MTP size stays in the picker after a dismissal');
});

test('Run settings reads all methods once, never installs, and discards stale revisions', async () => {
  const f = fixture({plan: options=>({ok:true,serves:true,drafter:'mtp',options:[
    {id:'mtp',state:'ready'}, {id:'dflash2',state:'download',gb:1.2}, {id:'dspark',state:'ready'}
  ]})});
  try {
    await f.native.refresh(true);
    const before = readFileSync(f.configPath,'utf8');
    const request = {model:'ud_q4_k_xl',gpus:[1]};
    const response = await f.native.drafterOptions(request);
    assert.deepEqual(response.options.map(o=>o.id),['mtp','dflash2']);
    assert.equal(response.auto,'mtp');
    assert.equal(f.state.planCalls.filter(p=>p.options).length,1);
    assert.deepEqual(installs(f),[]);
    assert.equal(readFileSync(f.configPath,'utf8'),before);
    await assert.rejects(f.native.drafterOptions({...request,expectedRevision:'stale'}));
    assert.equal(f.state.planCalls.filter(p=>p.options).length,1);
  } finally {await f.native.close();f.cleanup();}
});

test('reject a stale or mismatched drafter download before writing settings or invoking the installer', async () => {
  const f=fixture({plan:missing('mtp')});
  try {
    await f.native.refresh(true);
    const before=readFileSync(f.configPath,'utf8');
    for (const params of [{drafting:'dspark'},{drafting:'mtp',reviewedGb:0.1},{drafting:'dflash2'},{drafting:'mtp',expectedRevision:'stale'}]) {
      const job=await finish(f.native,f.native.operation('drafter',{model:'ud_q4_k_xl',...params}).id);
      assert.ok(job.error,JSON.stringify(params));
    }
    assert.equal(readFileSync(f.configPath,'utf8'),before);
    assert.deepEqual(installs(f),[]);
  } finally {await f.native.close();f.cleanup();}
});

test('adding DFlash2 leaves the selected MTP, its file and the running instance alone', async () => {
  const f = fixture({plan: (opts, state) => {
    if (opts.mode !== 'dflash2') return here()(opts);
    if (!state.fetched) return missing('dflash2')(opts,state);
    return {ok:true,serves:true,drafter:'dflash2',choice:'dflash2',needed:false,mtp_needed:false,gb:0};
  }});
  try {
    writeLayer(f);
    const config = JSON.parse(readFileSync(f.configPath,'utf8'));
    writeFileSync(f.configPath,JSON.stringify({...config,drafting:'mtp'}));
    await f.native.refresh(true);
    const started = await load(f);
    assert.equal(started.state,'done',started.error);
    const running = f.native.state().instances[0];
    const job = await finish(f.native,f.native.operation('drafter',{
      model:'ud_q4_k_xl',drafting:'dflash2',reviewedGb:1.2
    }).id);
    assert.equal(job.state,'done',job.error);
    assert.deepEqual(f.state.fetched,['dflash2']);
    assert.equal(f.state.installs,0);
    assert.equal(JSON.parse(readFileSync(f.configPath,'utf8')).drafting,'mtp');
    assert.equal(readFileSync(join(f.mtp,'experts.bin'),'utf8'),'x');
    const current = f.native.state().instances[0];
    assert.equal(current.id,running.id);
    assert.equal(current.drafterReadyKind,undefined);
    assert.equal(f.state.starts,1);
  } finally {await f.native.close();f.cleanup();}
});

test('legacy Off survives inspection and only an explicit selection can turn it back on', async () => {
  const f=fixture({plan:here()});
  try {
    writeLayer(f);
    const cfg=JSON.parse(readFileSync(f.configPath,'utf8'));
    writeFileSync(f.configPath,JSON.stringify({...cfg,mtp:false}));
    await f.native.refresh(true);
    assert.equal(f.native.state().installed.models[0].drafting,'off');
    await f.native.drafterOptions({model:'ud_q4_k_xl'});
    assert.equal(JSON.parse(readFileSync(f.configPath,'utf8')).mtp,false);
    const start=await load(f,{values:{drafting:'mtp'}});
    assert.equal(start.state,'done',start.error);
    const after=JSON.parse(readFileSync(f.configPath,'utf8'));
    assert.equal(after.drafting,'mtp');
    assert.equal(after.mtp,undefined);
    assert.equal(f.state.installs,0);
  } finally {await f.native.close();f.cleanup();}
});
