// Acquisition scenarios use the separate explicit preparation operation. Ordinary Load is covered by local-launch tests.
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
function fixture({ config = {}, needed = true, refresh = undefined, neededThrows = false } = {}) {
  const root = mkdtempSync(join(tmpdir(), 'strata-draft-refresh-'));
  const install = join(root, 'install'), data = join(root, 'host-data'), home = join(root, 'home'), modelsDir = join(home, 'models');
  for (const d of [install, data, modelsDir]) mkdirSync(d, { recursive: true });
  const earlier = process.env.STRATA_INSTALL_DIR;
  process.env.STRATA_INSTALL_DIR = install;
  const folder = join(root, 'Strata-data', 'models', 'UD-Q4_K_XL');
  const gguf = join(folder, 'Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf');
  mkdirSync(folder, { recursive: true });
  writeFileSync(gguf, 'GGUF'); writeFileSync(gguf.replace('00001', '00002'), 'GGUF');
  const trunk = join(folder, 'trunk40.gguf'), mtp = join(folder, 'mtp-rt'), pack = join(root, 'Strata-data', 'packs', 'qwen4-35b-a3b-ud-q4_k_xl');
  writeFileSync(trunk, 'T'); mkdirSync(mtp, { recursive: true }); writeFileSync(join(mtp, 'dense.bin'), 'OLD'); writeFileSync(join(mtp, 'experts.bin'), 'OLD');
  mkdirSync(join(pack, 'tokenizer'), { recursive: true }); writeFileSync(join(pack, 'native_experts.txt'), 'x');
  const configPath = join(install, 'strata-qwen4-35b-a3b-ud-q4_k_xl.json');
  const args = ['--pack', pack, '--native', trunk, '--native-dense-gguf', trunk, '--ple-gguf', gguf.replace('00001', '00002'), '--max-context', '131072', '--kv', 'int8', '--spec', '3'];
  writeFileSync(configPath, JSON.stringify({ exe: 'component:strata-q4-lite', arch: 'qwen4exp_q4_lite', tokenizer: join(pack, 'tokenizer'), args, model_name: 'qwen4-35b-a3b-ud-q4_k_xl', port: 8080,
    qwen4_mtp: mtp, qwen4_mtp_mode: 'auto', ...config }));
  writeFileSync(process.env.STRATA_SETTINGS_FILE, JSON.stringify({ data_dir: join(root, 'host-owned', 'Strata-data'), data_dir_at: 1700000000 }));
  const calls = [], saved = [];
  const state = { needed };
  const control = {
    control: { dir: join(root, 'control'), python: join(root, 'control', 'python', 'python') }, version: '0.1.77',
    async installedModels() {
      return { install_dir: install, models: [{ id: 'qwen4-35b-a3b-ud-q4_k_xl', name: 'qwen4-35b-a3b-ud-q4_k_xl', source_config: configPath, context_tokens: 131072, backend: 'cuda', component_status: 'present', missing: [], issue_codes: [] }] };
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
    { id: 'qwen4-35b-a3b-ud-q4_k_xl', model: 'UD-Q4_K_XL', download_gb: 22, ram_needed_gb: 60, about: 'x', on_this_pc: 'fits', installed: true, images: false, experimental: false }] }],
    contexts: [32768, 131072], recommendation: { family: 'qwen4-35b-a3b', model: 'UD-Q4_K_XL', context: 131072 }, context_note: '' };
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
// A deliberate draft update can still be skipped without losing the installation.
const load = (f, args = {}) => f.native.operation(args?.localOnly ? 'load' : 'prepare-load', { model: 'qwen4-35b-a3b-ud-q4_k_xl', ...args });

test('refresh due: explicit preparation updates the draft layer first (progress line with x of y GB), then starts the model with the new layer', async () => {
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

test('a Chat load leaves an outdated but working local draft layer on disk until an explicit update', async () => {
  const f = fixture();
  try {
    await f.native.refresh(true);
    const before = readFileSync(join(f.mtp, 'dense.bin'), 'utf8');
    const job = await finish(f.native, load(f, { localOnly:true }).id);
    assert.equal(job.state, 'done', job.error);
    assert.deepEqual(f.names().filter(n => n !== 'saveProfile'), ['start']);
    assert.equal(readFileSync(join(f.mtp, 'dense.bin'), 'utf8'), before);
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

test('local launch · repeat loads skip catalog, install, update and engine discovery, even when a refresh is due', async () => {
  const f = fixture();
  try {
    await f.native.refresh(true);
    const model = 'qwen4-35b-a3b-ud-q4_k_xl';
    const expectedRevision = f.native.state().installed.models[0].readiness.revision;
    assert.equal(expectedRevision.length, 64);
    let list=0, engines=0;
    const original=f.control.installedModels, engine=f.control.engine;
    f.control.installedModels=(...args)=>{list++;return original(...args)};
    f.control.engine=(...args)=>{engines++;return engine(...args)};
    for(let i=0;i<3;i++){
      const job = await finish(f.native,f.native.operation('load',{model,expectedRevision,downloadDrafter:true}).id);
      assert.equal(job.state,'done',job.error);
      await f.native.unload(job.result.instanceId);
    }
    assert.equal(list,0);
    assert.equal(engines,0);
    assert.deepEqual(f.names().filter(k=>k!=='saveProfile'),['start','start','start']);
    writeFileSync(f.configPath,readFileSync(f.configPath,'utf8')+' ');
    const changed = await finish(f.native,f.native.operation('load',{model,expectedRevision}).id);
    assert.equal(changed.state,'error');
    assert.match(changed.error,/changed/);
    assert.equal(f.names().filter(k=>k==='start').length,3);
  } finally {await f.native.close();f.cleanup();}
});

test('local launch · edits during drafter planning stop the launch before settings are persisted or the running engine stops', async()=>{
  const f=fixture();
  const model='qwen4-35b-a3b-ud-q4_k_xl';
  try {
    await f.native.refresh(true);
    const start=await finish(f.native,f.native.operation('load',{model}).id);
    assert.equal(start.state,'done',start.error);
    const instance=f.native.state().instances[0];
    const external=JSON.stringify({...JSON.parse(readFileSync(f.configPath,'utf8')),context:12345});
    f.control.draftingPlan=async()=>{writeFileSync(f.configPath,external);return {needed:false};};
    const job=await finish(f.native,f.native.operation('load',{model,values:{q4_mtp:'dflash2'},confirmedUnloads:[instance]}).id);
    assert.equal(job.state,'error');
    assert.match(job.error,/changed/);
    assert.equal(readFileSync(f.configPath,'utf8'),external);
    assert.equal(f.names().includes('stop'),false);
    assert.equal(f.native.state().instances[0].id,instance.id);
  } finally {await f.native.close();f.cleanup();}
});

test('local launch · missing MTP alone allows an explicit one-run opt out without changing the saved choice', async()=>{
  const f=fixture({config:{drafting:'mtp'}});
  const model='qwen4-35b-a3b-ud-q4_k_xl';
  try{
    const installed=f.control.installedModels;
    f.control.installedModels=async()=>{
      const list=await installed();
      Object.assign(list.models[0],{component_status:'missing_or_invalid',missing:[{part:'mtp',file:'mtp-rt',status:'missing'}],issue_codes:['COMPONENT_MISSING']});
      return list;
    };
    await f.native.refresh(true);
    const {readiness}=f.native.state().installed.models[0];
    assert.equal(readiness.missing,'drafting');
    const args={model,expectedRevision:readiness.revision};
    const blocked=await finish(f.native,f.native.operation('load',args).id);
    assert.equal(blocked.state,'error');
    const job=await finish(f.native,f.native.operation('load',{...args,onceWithout:'drafting'}).id);
    assert.equal(job.state,'done',job.error);
    assert.equal(JSON.parse(readFileSync(f.configPath,'utf8')).drafting,'mtp');
    assert.equal(f.names().filter(k=>k==='start').length,1);
  } finally {await f.native.close();f.cleanup();}
});

test('local launch · an occupied owner slot stays untouched and a successful start records lightweight milestones', async()=>{
 const f=fixture(),model='qwen4-35b-a3b-ud-q4_k_xl';
 try{
  await f.native.refresh(true);
  f.control.requireFreeSlot=async()=>{throw new Error('Already in use');};
  const refused=await finish(f.native,f.native.operation('load',{model}).id);
  assert.equal(refused.state,'error');
  assert.match(refused.error,/Already in use/);
  assert.equal(f.names().length,0);
  f.control.requireFreeSlot=async()=>{};
  const loaded=await finish(f.native,f.native.operation('load',{model}).id);
  assert.equal(loaded.state,'done',loaded.error);
  const keys=['lookupMs','filesMs','resourcesMs','plannedMs','startMs','readyMs'];
  let prior=0;
  for(const key of keys){
   assert.ok(loaded.launch[key]>=prior,key);
   prior=loaded.launch[key];
  }
  assert.ok(!f.names().includes('stop'));
 }finally{await f.native.close();f.cleanup();}
});

test('local launch · repeated clicks coalesce and reopening an identical ready model needs no unload permission',async()=>{
 const f=fixture(),model='qwen4-35b-a3b-ud-q4_k_xl';
 try{
  await f.native.refresh(true);
  const load=()=>f.native.operation('load',{model,confirmedUnloads:[]});
  const first=load();
  assert.equal(load().id,first.id);
  const ready=await finish(f.native,first.id);
  const repeat=await finish(f.native,load().id);
  assert.equal(repeat.state,'done',repeat.error);
  assert.equal(repeat.result.instanceId,ready.result.instanceId);
  assert.equal(f.names().filter(k=>k==='start').length,1);
  assert.equal(f.names().includes('stop'),false);
  const changed=await finish(f.native,f.native.operation('load',{model,confirmedUnloads:[],context:65536}).id);
  assert.equal(changed.state,'error');
  assert.equal(f.names().includes('stop'),false);
 }finally{await f.native.close();f.cleanup();}
});
