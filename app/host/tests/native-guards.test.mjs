// The local models: what a load may not lose, how long a stop may take, and what no operation does to a model that works or to a server of somebody else.
import './helpers/isolate-profile.mjs';
import test from 'node:test';
import assert from 'node:assert/strict';
import fs, { chmodSync, mkdirSync, mkdtempSync, readFileSync, readdirSync, rmSync, writeFileSync } from 'node:fs';
import { syncBuiltinESMExports } from 'node:module';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { createNativeControl } from '../server/native-control.mjs';
import { LING32_DRAIN_S } from '../server/ling32.mjs';
import { NEMOCHONK_DRAIN_S } from '../server/nemochonk.mjs';
import { QWEN4_DRAIN_S } from '../server/qwen4.mjs';
import { nativeFixture } from './helpers/native-fixture.mjs';
import { statusClientWith } from './helpers/host-with-model.mjs';

const EXE = { big: 'strata-engine', ling: 'strata-ling32', nemo: 'strata-nemochonk', q4: 'strata-q4-lite' };
/** The packaged app with a model of each kind; Control and the model server are stand-ins. */
async function app(t, more = {}, on = {}) {
  const root = mkdtempSync(join(tmpdir(), 'strata-guards-')), install = join(root, 'install'), starts = [], profiles = new Map(), requests = [];
  mkdirSync(install); process.env.STRATA_INSTALL_DIR = install;
  const at = id => join(install, `strata-${id}.json`);
  for (const [id, exe] of Object.entries(EXE)) writeFileSync(at(id), JSON.stringify({ exe: 'component:' + exe, tokenizer: join(install, 'tok'), args: ['--max-context', '32768'], model_name: id, ...more }));
  const control = {
    control: { dir: join(root, 'control') }, version: '0.1.45',
    installedModels: async () => ({ install_dir: install, models: Object.keys(EXE).map(id => ({ id, name: id, source_config: at(id), component_status: 'present', context_tokens: 32768, backend: 'cuda' })) }),
    engine: async () => ({ usable: true, backend: 'cuda', components_dir: join(root, 'c'), previous: null, engine: { version: '0.1.45', platform: 'linux-x86_64', backend: 'cuda', exe: 'e', root: 'r' } }),
    async saveProfile(profile, path) { profiles.set(profile, JSON.parse(readFileSync(path, 'utf8'))); return {}; },
    draftingPlan: async ({ configPath }) => { if (configPath) on.plan?.(); if (on.drafts) return on.drafts; throw Error('no plan'); },
    async start(profile, options) { on.start?.(); const run = profiles.get(profile); starts.push({ model: run.model_name, run, drain: options.drainSeconds }); return { ok: true, state: 'ready' }; },
    stop: async () => ({ ok: true }), status: async () => ({ ok: true, state: 'ready' }), modelUpdate: async () => assert.fail('nothing is updated'),
  };
  const native = createNativeControl({ control, directory: join(root, 'data'), spawnProcess: statusClientWith({ installed: { models: [{ model: 'big', update: { from: 'v2', to: 'v3' } }] } }), requests: () => requests, fetcher: async url => on.fetch?.(String(url)) ?? Response.json(String(url).includes('/metrics') ? { engine: { max_context: 32768 }, live: { state: 'idle' }, requests: [], totals: { requests: 0 } } : {}) });
  t.after(async () => { await native.close(); rmSync(root, { recursive: true, force: true, maxRetries: 5, retryDelay: 100 }); });
  await native.refresh(true);
  return { native, install, at, starts, requests, op: (kind, args) => done(native, kind, args) };
}
/** Another program holds this file: for `ms` from the first try on (`after` tries go through before it), or for good with `code`. Windows is the system where that is waited for, so for the one who asks this is Windows. */
function hold(t, path, { ms = 0, code = 'EPERM', reads = true, after = 0 } = {}) {
  const real = { ...fs }, platform = Object.getOwnPropertyDescriptor(process, 'platform'); let end, tries = 0;
  const held = at => { if (at !== path || after-- > 0 || (ms && Date.now() >= (end ??= Date.now() + ms))) return; tries++;
    if (ms) { Object.defineProperty(process, 'platform', { ...platform, value: 'win32' }); queueMicrotask(() => Object.defineProperty(process, 'platform', platform)); }
    throw Object.assign(Error('held'), { code }); };
  const free = () => { Object.assign(fs, { readFileSync: real.readFileSync, copyFileSync: real.copyFileSync, renameSync: real.renameSync }); syncBuiltinESMExports(); };
  Object.assign(fs, { renameSync: (from, to) => { held(to); real.renameSync(from, to); }, ...(reads && { readFileSync: (at, ...rest) => { held(at); return real.readFileSync(at, ...rest); }, copyFileSync: (at, ...rest) => { held(at); real.copyFileSync(at, ...rest); } }) });
  syncBuiltinESMExports(); t.after(free); return { free, tries: () => tries };
}
async function done(native, kind, args) {
  const { id } = await native.operation(kind, args), job = () => native.state().jobs.find(j => j.id === id);
  for (const end = Date.now() + 8000; job().state === 'running' && Date.now() < end;) await new Promise(r => setTimeout(r, 10));
  return job();
}

test('the run config cannot be written when the engine is ready: the model stays, the job ends, and the person hears that his choices are not saved', { timeout: 60_000 }, async t => {
  const h = await app(t); mkdirSync(h.at('big') + '.bak'); const before = readFileSync(h.at('big'), 'utf8');   // the copy that is made first has no place
  const job = await h.op('load', { model: 'big', vision: 'no' }), [instance] = h.native.state().instances;
  assert.deepEqual([job.state, instance.status], ['done', 'ready']);
  assert.match(job.summary, /^big is ready\..* Your choices for this model could not be saved\./);
  assert.match(JSON.stringify(h.native.logs()), /could not be saved.{20,}/, 'the reason stands in the log');
  const words = ['en', 'de', 'es', 'fr', 'pt', 'ru', 'zh', 'ja', 'ko', 'he'].map(l => JSON.parse(readFileSync(new URL(`../src/locales/words-${l}.json`, import.meta.url), 'utf8')).choiceskept1);
  assert.equal(instance.unsavedNote, words[0]); assert.equal(new Set(words.filter(Boolean)).size, 10, 'in every language');
  assert.equal(readFileSync(h.at('big'), 'utf8'), before); assert.deepEqual(readdirSync(h.install).filter(n => /tmp|new$/.test(n)), [], 'and nothing is left beside it');
  const load = async () => (await h.op('load', { model: 'big', vision: 'no' })).summary;
  assert.equal(await load(), 'big is already ready. ' + words[0], 'once more, and it still cannot be written');
  rmSync(h.at('big') + '.bak', { recursive: true }); assert.equal(await load(), 'big is already ready.'); assert.equal(h.starts.length, 1, 'the model works on: only the choices are written');
  assert.equal(h.native.state().instances[0].unsavedNote, undefined); assert.equal(JSON.parse(readFileSync(h.at('big'), 'utf8')).ui_vision_chosen, true, 'this time the choice is in the file');
});

test('the choice of a drafter that cannot be written is told too, and is written by the next load when that works', { timeout: 60_000 }, async t => {
  const h = await app(t), file = id => JSON.parse(readFileSync(h.at(id), 'utf8')), note = () => h.native.state().instances[0].unsavedNote;
  for (const [model, values, saved] of [['big', { drafting: 'off' }, c => c.drafting === 'off'], ['q4', { q4_mtp: 'off' }, c => c.mtp === false], ['ling', { ling_skip: 'medium' }, c => JSON.stringify(c.args).includes('--skip-tau')]]) {
    const held = hold(t, h.at(model), { code: 'EROFS', reads: false }), before = readFileSync(h.at(model), 'utf8'), job = await h.op('load', { model, values }); held.free();
    assert.equal(job.state, 'done', job.error); assert.match(job.summary, /could not be saved/, model); assert.match(note(), /could not be saved/, model); assert.equal(readFileSync(h.at(model), 'utf8'), before);
    const again = await h.op('load', { model, values }); assert.doesNotMatch(again.summary, /saved/); assert.equal(note(), undefined); assert.ok(saved(file(model)), `${model}: ${JSON.stringify(file(model))}`);
  }
});

test('a settings file that another program holds for a moment is waited for: the choices are saved and nothing in it is lost', { timeout: 60_000 }, async t => {
  for (const reads of [true, false]) for (const when of ['plan', 'start']) {   // plan: before the choice of the drafter is written; start: before the rest is
    const on = {}, h = await app(t, {}, on), before = JSON.parse(readFileSync(h.at('big'), 'utf8')); let held; on[when] = () => { held ??= hold(t, h.at('big'), { ms: 250, reads }); };
    const job = await h.op('load', { model: 'big', vision: 'no', values: { drafting: 'off' } }); held.free(); assert.ok(held.tries() > 1);
    assert.equal(job.state, 'done', job.error); assert.doesNotMatch(job.summary, /saved/, `${when} ${reads}`); const now = JSON.parse(readFileSync(h.at('big'), 'utf8'));
    assert.deepEqual([now.drafting, now.ui_vision_chosen, now.exe, now.tokenizer], ['off', true, before.exe, before.tokenizer], `${when} ${reads}`);
  }
});

const MINE = { args: ['--max-context', '32768', '--threads', '6'], user_args: ['--threads', '6'] }, json = path => JSON.parse(readFileSync(path, 'utf8'));
for (const [what, change, wants] of [
  ['the settings panel', h => h.native.save('big', { values: { drafting: 'off' } }), { drafting: 'off' }],
  ['tuning', h => h.op('tune', { model: 'big', profile: 'work', calibrate: false }), { ui_resource_profile: 'work' }],
  ['a load', async h => { const job = await h.op('load', { model: 'big', vision: 'no', values: { drafting: 'off' } }); assert.equal(job.state, 'done', job.error); assert.doesNotMatch(job.summary, /saved/); }, { drafting: 'off', ui_vision_chosen: true }],
]) test(`whenever another program takes the settings file for a moment, ${what} changes its own values and loses nothing`, { timeout: 60_000 }, async t => {
  for (let after = 0, held; !held || held.tries(); after++) {   // at the first touch of the file, at the second, ... until no touch is left
    const h = await app(t, MINE), before = json(h.at('big')); held = hold(t, h.at('big'), { ms: 60, code: 'EBUSY', after });
    try { await change(h); } finally { held.free(); } const now = json(h.at('big'));
    for (const key of ['exe', 'tokenizer', 'model_name', 'user_args']) assert.deepEqual(now[key], before[key], `${key}, touch ${after}`); assert.match(now.args.join(' '), /--threads 6/);
    for (const [key, value] of Object.entries(wants)) assert.equal(now[key], value, `${key}, touch ${after}`); assert.ok(after || held.tries(), 'it was held');
  }
});

test('an option that the person writes into the file while the model loads stays, also when the file is held at that moment', { timeout: 60_000 }, async t => {
  for (let after = 0, held; !held || held.tries(); after++) {
    const on = {}, h = await app(t, MINE, on), path = h.at('big'); on.start = () => { const now = json(path); writeFileSync(path, JSON.stringify({ ...now, args: [...now.args, '--batch', '8'], user_args: [...now.user_args, '--batch', '8'] })); held = hold(t, path, { ms: 60, code: 'EBUSY', after }); };
    const job = await h.op('load', { model: 'big', vision: 'no' }); held.free(); assert.doesNotMatch(job.summary, /saved/); const now = json(path), said = now.user_args.join(' '); assert.equal(now.ui_vision_chosen, true);
    for (const option of ['--threads 6', '--batch 8']) assert.ok(said.includes(option), `touch ${after}: ${said}`); assert.equal(now.user_args.length, 4);
  }
});

test('a settings file that stays held, or cannot be read as one, is not replaced by the value from the panel; a wrong value in it can be mended there', { timeout: 60_000 }, async t => {
  const h = await app(t), path = h.at('big'), good = readFileSync(path, 'utf8'), save = values => h.native.save('big', { values }), held = hold(t, path, { code: 'EBUSY' });
  assert.throws(() => save({ drafting: 'off' }), /^Error: Another program is using a file that Strata must write\. Wait a moment/);
  assert.match((await h.op('load', { model: 'big' })).error, /^Another program is using a file/, 'a load says it in words too'); held.free(); assert.equal(readFileSync(path, 'utf8'), good);
  for (const text of [good.replace('"args"', 'args'), '[]', '']) { writeFileSync(path, text); assert.throws(() => save({ drafting: 'off' }), /has a mistake, so nothing was changed\. .{20}/); assert.equal(readFileSync(path, 'utf8'), text); }
  writeFileSync(path, JSON.stringify({ ...JSON.parse(good), drafting: 'dflash' })); save({ drafting: 'off' }); assert.deepEqual(json(path), { ...JSON.parse(good), drafting: 'off' });
});

test('Expert skip and Loop: what cannot be written when the load begins is written when the model is ready', { timeout: 60_000 }, async t => {
  const on = {}, h = await app(t, {}, on), look = (model, key) => h.native.settings(model).values[key];
  for (const f of ['Qwen4-35B-A3B-Loop.safetensors', 'Qwen4-35B-A3B-Compact.strata']) writeFileSync(join(h.install, f), 'x');
  writeFileSync(h.at('q4'), JSON.stringify({ ...json(h.at('q4')), args: ['--model', 'Qwen4-35B-A3B-Compact.strata', '--max-context', '32768'] }));
  for (const [model, key, ...steps] of [['ling', 'ling_skip', 'medium', 'off'], ['q4', 'q4_loop', 'on', 'off']]) for (const want of steps) {
    assert.notEqual(look(model, key), want); const held = hold(t, h.at(model), { reads: false }); on.start = held.free;   // free again when the engine starts
    const job = await h.op('load', { model, values: { [key]: want } }); assert.equal(job.state, 'done', job.error); assert.ok(held.tries());
    assert.equal(look(model, key), want, `${key} ${want}`); assert.doesNotMatch(job.summary, /saved/); await h.native.unload(h.native.state().instances[0].id);
  }
});

test('the choice of a drafter stands in the file before the engine starts; another draft choice of Qwen4 switches a saved DFlash2 off', { timeout: 60_000 }, async t => {
  const on = {}, h = await app(t, { drafting: 'dflash2' }, on), seen = []; let model; on.start = () => seen.push(json(h.at(model)).drafting);
  model = 'big'; await h.op('load', { model, values: { drafting: 'off' } }); model = 'q4'; await h.op('load', { model, values: { q4_mtp: 'on' } }); assert.deepEqual(seen, ['off', 'off']);
});

test('the answer to the offer of a drafter ends well, also when it cannot be written down', { timeout: 60_000 }, async t => {
  const h = await app(t, { ui_drafter_offer: 'later' }, { drafts: { needed: false } });   // it is here already
  for (const [kind, more] of [['drafter', {}], ['drafter-decline', { drafting: 'dflash2' }]]) { const held = hold(t, h.at('big'), { code: 'EROFS', reads: false }), job = await h.op(kind, { model: 'big', ...more }); held.free(); assert.ok(held.tries(), kind); assert.equal(job.state, 'done', job.error); }
});

test('a read-only settings file is no lock: nobody waits for it', { skip: process.platform !== 'win32' && 'elsewhere nothing is waited for', timeout: 60_000 }, async t => {
  const h = await app(t), { wait } = Atomics; let waits = 0; Atomics.wait = (...a) => { waits++; return wait(...a); }; t.after(() => { Atomics.wait = wait; });
  chmodSync(h.at('big'), 0o444); const job = await h.op('load', { model: 'big', vision: 'no', values: { drafting: 'off' } }); chmodSync(h.at('big'), 0o666);
  assert.match(job.summary, /could not be saved/); assert.equal(waits, 0, 'all chats would stand still');
});

test('a model that never answers: after five minutes the load says so, and it no longer stands in the list as loading', { timeout: 60_000 }, async t => {
  const { now } = Date; let late = 0; Date.now = () => now() + late; t.after(() => { Date.now = now; });
  const h = await app(t, {}, { fetch: url => { if (url.endsWith('/health')) { late = 301_000; return new Response('', { status: 503 }); } } });
  const { id } = await h.native.operation('load', { model: 'big' }), job = () => h.native.state().jobs.find(j => j.id === id); for (let i = 0; job().state === 'running' && i < 800; i++) await new Promise(r => setTimeout(r, 10));
  const why = 'Loading took more than five minutes. Check the engine log and free memory.'; assert.equal(job().error, why); assert.deepEqual(h.native.state().instances, []);
});

test('the families that give back much memory get their longer time to stop, the others the usual one', { timeout: 60_000 }, async t => {
  const h = await app(t);
  for (const model of Object.keys(EXE)) assert.equal((await h.op('load', { model })).state, 'done', model);
  assert.deepEqual(h.starts.map(s => [s.model, s.drain]), [['big', undefined], ['ling', LING32_DRAIN_S], ['nemo', NEMOCHONK_DRAIN_S], ['q4', QWEN4_DRAIN_S]]);
});

test('a key of the run config that only the app knows does not reach the engine', { timeout: 60_000 }, async t => {
  const h = await app(t, { batchMtp: false, parallel: 1 });
  assert.equal((await h.op('load', { model: 'big' })).state, 'done'); assert.equal(h.starts[0].run.parallel, 1); assert.ok(!('batchMtp' in h.starts[0].run));
});

test('a model that answers is not reset, updated or deleted; it works on', { timeout: 60_000 }, async t => {
  const h = await app(t); await h.op('load', { model: 'big' }); h.requests.push({ instanceId: h.native.state().instances[0].id, state: 'generating' });
  for (const [kind, what] of [['reset', 'resetting'], ['update-model', 'updating'], ['remove', 'deleting']]) assert.equal((await h.op(kind, { model: 'big', install: {} })).error, `Finish or cancel requests before ${what} this model.`);
  assert.deepEqual(h.native.state().instances.map(i => i.status), ['ready']);
});

test('while a server runs that was started elsewhere, no operation changes the files under it; a source checkout has no restart of its own', { timeout: 60_000 }, async t => {
  const f = nativeFixture(); t.after(f.cleanup); f.setExternal([{ port: 9999, model: 'iq2_xs' }]); await f.control.refresh(true);
  for (const [kind, what] of [['reset', 'resetting a model'], ['remove', 'deleting a model'], ['calibrate', 'changing engine files'], ['autotune', 'tuning']]) assert.equal((await done(f.control, kind, { model: 'iq2_xs', install: {} })).error, `Stop the native server running outside this UI before ${what}.`);
  assert.ok(!f.rpcCalls.some(c => /reset|remove/.test(c.name)));
  await assert.rejects(async () => f.control.operation('restart-models', {}), /Choose a supported native operation\./);
});
