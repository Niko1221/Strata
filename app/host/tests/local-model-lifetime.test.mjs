// A local model while other things happen to it: its server died and waits for its restart, an engine update or an unload comes while the agent
// works on it, or its server refuses to start a crashing engine again. The host's native control and the agent bridge are real; Strata Control,
// the model server and the Harness are stand-ins (no model, no GPU).
import './helpers/isolate-profile.mjs';
import test from 'node:test';
import assert from 'node:assert/strict';
import http from 'node:http';
import { spawn } from 'node:child_process';
import { once } from 'node:events';
import { existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { createNativeControl } from '../server/native-control.mjs';
import { createAgentBridge } from '../server/agent/agent-bridge.mjs';
import { createAgentTaskRunner } from '../server/agent/task-run.mjs';
import { createLlmProxy } from '../server/agent/llm-shape.mjs';
import { buildProfile } from '../server/agent/profile.mjs';
import { engineProgressMark } from '../server/agent/engine-progress.mjs';
import { nativeGateway } from '../server/native-gateway.mjs';
import * as serving from '../server/serving.mjs';
import { proxyCompletion } from '../server/inference.mjs';
import { noModelNotice } from '../src/lib/no-model.ts';
import { REFUSAL, statusClient } from './helpers/host-with-model.mjs';
import { ROOMY_HOST } from './helpers/hardware.mjs';

const sleep = ms => new Promise(r => setTimeout(r, ms));
const until = async (check, ms) => { for (const end = Date.now() + ms; ;) { const v = await check(); if (v || Date.now() > end) return v; await sleep(20); } };

/** The packaged app with two models: "big" runs, "small" never fits. */
async function host(t, { from = null, ...options } = {}) {      // from: the folder of a host before, which was closed. Nothing is loaded then
  const root = from ?? mkdtempSync(join(tmpdir(), 'strata-model-life-')), install = join(root, 'install'), directory = join(root, 'data');
  mkdirSync(install, { recursive: true });
  process.env.STRATA_INSTALL_DIR = install;
  const configOf = id => join(install, `strata-${id}.json`);
  for (const id of ['big', 'small']) writeFileSync(configOf(id), JSON.stringify({ exe: 'component:strata-engine', tokenizer: join(install, 'tok'), args: ['--max-context', '32768'], model_name: id }));
  const starts = [], stops = [], asked = [], profiles = new Map(), dead = new Set(), live = { state: 'idle', silent: null }, more = { failing: 0, download: null };   // failing: so many starts of "big" fail; download: the update waits for it before it stops the model
  const updated = { ok: true, results: [{ component: 'engine', status: 'updated' }] };
  const control = {
    control: { dir: join(root, 'control') }, version: '0.1.45',
    async installedModels() { return { install_dir: install, models: ['big', 'small'].map(id => ({ id, name: id, source_config: configOf(id), component_status: 'present', context_tokens: 32768, backend: 'cuda' })) }; },
    async engine() { return { usable: true, backend: 'cuda', components_dir: join(root, 'c'), previous: null, engine: { version: '0.1.45', platform: 'windows-x86_64', backend: 'cuda', exe: 'e', root: 'r' } }; },
    async saveProfile(profile, path) { profiles.set(profile, JSON.parse(readFileSync(path, 'utf8')).model_name); return {}; },
    async start(profile) {
      starts.push(profiles.get(profile));
      if (profiles.get(profile) === 'small') throw new Error('server_exited: strata: not enough memory');
      if (more.failing > 0) { more.failing--; throw new Error('server_exited'); }
      if (dead.has(profile)) await sleep(options.startMs ?? 0);
      dead.delete(profile); live.silent = null;
      return { ok: true, state: 'ready' };
    },
    async stop(profile) { stops.push(profile); return { ok: true }; },
    async status(profile) { asked.push(profile); return dead.has(profile) ? { ok: false, state: 'failed', error: 'server_exited', ...options.died } : { ok: true, state: 'ready' }; },
    async update(o) {
      if (o.stopModel) for (const phase of ['consent', 'stopping', 'stopped']) { if (phase === 'stopping') await more.download; o.onEvent?.({ event: 'models', phase, models: [{ profile: 'app-1', name: 'big', port: 1, kind: 'profile', state: 'ready' }] }); await sleep(20); }
      return updated;
    },
  };
  const fetcher = async url => {
    if (dead.has('app-1') || live.missed || live.silent?.test(url)) throw new TypeError('fetch failed');
    return Response.json(String(url).includes('/metrics') ? { engine: { max_context: live.context ?? 32768 }, live: { ...live }, requests: [], totals: { requests: 0 } } : {});
  };
  const native = createNativeControl({ control, directory, spawnProcess: statusClient, fetcher, requests: () => serving.state().requests, lostRestartMs: [250, 250, 250], ...options });
  t.after(async () => { await native.close(); rmSync(root, { recursive: true, force: true, maxRetries: 5, retryDelay: 100 }); });
  const op = async (kind, args) => { const { id } = await native.operation(kind, args); return until(() => { const job = native.state().jobs.find(j => j.id === id); return job.state !== 'running' && job; }, 20_000); };
  const view = () => native.state().instances.map(i => `${i.model} ${i.status}`);
  await native.refresh(true);
  if (!from) assert.equal((await op('load', { model: 'big' })).state, 'done');
  /** The server process of "big" ends by itself; the host has noticed it. */
  const die = async () => { dead.add('app-1'); await until(async () => { await native.poll(); return view()[0] === 'big error'; }, 10_000); assert.deepEqual(view(), ['big error']); };
  return { root, native, control, more, op, view, die, starts, stops, asked, live, comesBack: () => until(() => view().join() === 'big ready', 10_000) };
}

/** Harness 0.4.0 starts a model server that ended by itself again after 5 s, 30 s and 2 min. This app shows it as stopped; only a goal that waits for it starts it (loadLast). */
const RESTART = 'the automatic restart of an ended model server is not part of this version';
test('a server that ended is started again by itself, with the same name, port and key', { timeout: 60_000, skip: RESTART }, async t => {
  const h = await host(t), who = () => h.native.readyInstances().map(({ id, port, key }) => ({ id, port, key })), before = who();
  await h.die();
  assert.ok(await h.comesBack(), h.view().join());
  assert.deepEqual(who(), before);
  assert.deepEqual(h.starts, ['big', 'big']);
});

/** A goal waits for a model: the app asks at each look. */
const goalWaits = (t, h) => { const i = setInterval(() => h.native.loadLast(), 50), end = () => clearInterval(i); t.after(end); return end; }, resting = h => until(() => h.native.state().jobs.every(j => j.state !== 'running'), 20_000);
test('a server that died too often is started again when half an hour is over, but only when a goal waits for it, also one that was set later, and not after an unload', { timeout: 60_000, skip: RESTART }, async t => {
  const h = await host(t, { lostRestartMs: [20], lostWindowMs: 4000 }), who = () => h.native.readyInstances().map(({ id, port, key }) => ({ id, port, key })), before = who(), over = goalWaits(t, h);
  await h.die(); assert.ok(await h.comesBack()); const at = Date.now(); await h.die(); await sleep(1000); assert.equal(h.starts.length, 2, 'not at once'); assert.ok(await h.comesBack(), h.view().join()); assert.ok(Date.now() - at > 2000); assert.deepEqual(who(), before); assert.match(JSON.stringify(h.native.logs()), /only when a goal waits for it/);
  over(); await sleep(4100); await h.die(); assert.ok(await h.comesBack()); await h.die(); await sleep(4500); assert.equal(h.starts.length, 4, 'nobody needs it');
  assert.equal(h.native.loadLast(), true, 'a goal that comes later gets it at once'); assert.ok(await h.comesBack(), h.view().join()); assert.equal(h.starts.length, 5);
  const g = await host(t, { lostRestartMs: [20], lostWindowMs: 2000 }); goalWaits(t, g); await g.die(); assert.ok(await g.comesBack()); await g.die(); await g.native.unload(g.native.defaultInstanceId()); await sleep(2500); assert.equal(g.starts.length, 2);
});

test('after a restart goals get the model of before, loaded once; one that the person unloaded stays out, also after the next restart, until somebody loads it', { timeout: 60_000 }, async t => {
  const h = await host(t); assert.equal(h.native.loadLast(), false, 'one is loaded'); await h.native.close();
  const g = await host(t, { from: h.root }); assert.deepEqual(g.view(), []); assert.deepEqual([g.native.loadLast(), g.native.loadLast()], [true, false]); assert.ok(await g.comesBack(), g.view().join()); assert.deepEqual(g.starts, ['big']);
  await g.native.unload(g.native.defaultInstanceId()); assert.deepEqual([g.view(), g.native.loadLast()], [[], false], 'the person unloaded it'); await g.native.close();
  const f = await host(t, { from: h.root }); assert.equal(f.native.loadLast(), false, 'he closed the app and opened it again'); assert.equal((await f.op('load', { model: 'big' })).state, 'done'); await f.native.close();
  const e = await host(t, { from: h.root }); assert.equal(e.native.loadLast(), true, 'somebody loaded it again'); assert.ok(await e.comesBack());
});

test('a load after a restart that fails is tried again half an hour later while a goal waits; one that the person stopped is not', { timeout: 60_000 }, async t => {
  const h = await host(t); await h.native.close();
  const g = await host(t, { from: h.root, lostWindowMs: 3000 }); g.more.failing = 2; assert.equal(g.native.loadLast(), true); await resting(g); const n = g.starts.length, over = goalWaits(t, g); await sleep(1000); assert.equal(g.starts.length, n, 'not at once'); assert.ok(await g.comesBack(), g.view().join()); assert.equal(g.starts.length, n + 1); over(); await g.native.close();
  const f = await host(t, { from: h.root, lostWindowMs: 1000 }); f.control.start = async () => { await sleep(500); return { ok: true, state: 'ready' }; }; assert.equal(f.native.loadLast(), true); await f.native.cancel(f.native.state().jobs.find(j => j.state === 'running').id); goalWaits(t, f); await sleep(2500); assert.deepEqual(f.view(), []); assert.equal(f.native.state().jobs.filter(j => j.kind === 'load' && j.state === 'cancelled').length, 1);
});

test('a goal gets the model that the app itself stopped: for an engine update, and when the load of another model failed', { timeout: 60_000 }, async t => {
  const h = await host(t); assert.equal((await h.op('update-engine', { stopModel: true })).state, 'done'); assert.deepEqual([h.view(), h.native.onlyByHand()], [[], false]); assert.ok(h.native.state().stoppedForUpdate);
  assert.equal(h.native.loadLast(), true); assert.ok(await h.comesBack(), h.view().join()); assert.deepEqual(h.starts, ['big', 'big']); assert.equal(h.native.state().stoppedForUpdate, null, 'no second offer for a model that runs');
  const g = await host(t, { lostRestartMs: [] }); await g.die(); assert.equal((await g.op('load', { model: 'small' })).state, 'error'); assert.deepEqual(g.view(), []); assert.equal(g.native.loadLast(), true); assert.ok(await g.comesBack(), g.view().join());
});

test('a model that did not start again behind an engine update gets its next try half an hour later while a goal waits; not after the person stopped that start', { timeout: 60_000 }, async t => {
  const h = await host(t, { lostWindowMs: 2000, lostRestartMs: [20] }); assert.equal((await h.op('update-engine', { stopModel: true })).state, 'done'); h.more.failing = 1; assert.equal((await h.op('restart-models', {})).state, 'error');
  assert.deepEqual([h.view(), h.native.loadLast()], [['big error'], false], 'not at once'); const n = h.starts.length; await sleep(2100); assert.equal(h.starts.length, n, 'nobody needs it'); assert.equal(h.native.loadLast(), true); assert.ok(await h.comesBack(), h.view().join()); assert.equal(h.starts.length, n + 1);
  let on = false; const g = await host(t, { lostWindowMs: 1000, lostRestartMs: [20], requests: () => (on ? [{ instanceId: g.native.defaultInstanceId() ?? id, state: 'generating' }] : []) }), id = g.native.defaultInstanceId(); on = true; g.more.failing = 1;
  assert.match((await g.op('update-engine', { stopModel: true })).error, /did not start again/, 'the app starts it by itself, because work went on'); on = false; goalWaits(t, g); assert.ok(await g.comesBack(), g.view().join());
  const f = await host(t, { lostWindowMs: 500 }); await f.op('update-engine', { stopModel: true }); f.control.start = async () => { await sleep(500); return { ok: true, state: 'ready' }; }; const { id: job } = await f.native.operation('restart-models', {}); await sleep(100); await f.native.cancel(job); await sleep(1500);
  assert.deepEqual([f.view(), f.native.loadLast()], [['big error'], false], 'the person stopped it');
});

test('the clock is set back while a server that died too often, or a load that failed, waits for its next try: it comes at once, and then the half hour counts again', { timeout: 60_000, skip: RESTART }, async t => {
  const h = await host(t, { lostRestartMs: [20], lostWindowMs: 1500 }), real = Date.now, back = () => { Date.now = () => real() - 3 * 3_600_000; }; t.after(() => { Date.now = real; });
  await h.die(); assert.ok(await h.comesBack()); await h.die(); back(); assert.equal(h.native.loadLast(), true); assert.ok(await h.comesBack(), h.view().join()); await h.die(); assert.equal(h.native.loadLast(), false, 'not at each look'); Date.now = real; await h.native.close();
  const g = await host(t, { from: h.root }); g.more.failing = 2; assert.equal(g.native.loadLast(), true); await resting(g); assert.deepEqual([g.view(), g.native.loadLast()], [[], false]); back(); assert.equal(g.native.loadLast(), true); assert.ok(await g.comesBack(), g.view().join());
});

test('two models: when the last one is unloaded, goals get the other one after a restart; an unload of a model that never ran says nothing about the last one', { timeout: 60_000 }, async t => {
  const both = async h => { h.control.start = async () => ({ ok: true, state: 'ready' }); assert.equal((await h.op('load', { model: 'small', multiple: true })).state, 'done'); }, unload = (h, model) => h.native.unload(h.native.state().instances.find(i => i.model === model).id);
  const h = await host(t); await both(h); await unload(h, 'small'); assert.deepEqual(h.view(), ['big ready']); await h.native.close();
  const g = await host(t, { from: h.root }); assert.equal(g.native.loadLast(), true); assert.ok(await g.comesBack(), g.view().join()); await g.native.close();
  const f = await host(t, { from: h.root }); f.control.start = async () => { await sleep(1000); throw new Error('it was stopped'); }; void f.op('load', { model: 'small' }).catch(() => {}); assert.ok(await until(() => f.view().join() === 'small loading', 5000), f.view().join()); await unload(f, 'small'); await resting(f); await f.native.close();
  const e = await host(t, { from: h.root }); assert.equal(e.native.loadLast(), true); assert.ok(await e.comesBack(), 'the last one that ran'); await both(e); await unload(e, 'big'); await unload(e, 'small'); assert.equal(e.native.loadLast(), false, 'both are unloaded'); assert.equal(e.native.onlyByHand(), true);
});

test('only the person can end the wait: never loaded, unloaded, or a load that he stopped; not while a load runs. "Auto-load" loads an unloaded one at the next start all the same', { timeout: 60_000 }, async t => {
  const n = await host(t, { from: mkdtempSync(join(tmpdir(), 'strata-model-life-')) }); assert.deepEqual([n.native.loadLast(), n.native.onlyByHand()], [false, true]);
  const h = await host(t); assert.equal(h.native.onlyByHand(), false, 'it runs'); await h.native.unload(h.native.defaultInstanceId()); assert.equal(h.native.onlyByHand(), true); const start = h.control.start; h.control.start = async () => { await sleep(500); return { ok: true, state: 'ready' }; };
  const load = h.op('load', { model: 'big' }); assert.ok(await until(() => h.native.state().jobs.some(j => j.state === 'running'), 5000)); assert.equal(h.native.onlyByHand(), false, 'one is on its way'); await load; h.control.start = start; await h.native.unload(h.native.defaultInstanceId()); h.native.saveAutoLoad(true); await h.native.close();
  const g = await host(t, { from: h.root }); assert.ok(await g.comesBack(), g.view().join()); assert.deepEqual(g.starts, ['big']); g.native.saveAutoLoad(false); await g.native.close();
  const f = await host(t, { from: h.root }); f.control.start = async () => { await sleep(500); return { ok: true, state: 'ready' }; }; assert.equal(f.native.onlyByHand(), false); assert.equal(f.native.loadLast(), true); await f.native.cancel(f.native.state().jobs.find(j => j.state === 'running').id); await resting(f); assert.ok(await until(() => !f.view().length, 5000)); assert.equal(f.native.onlyByHand(), true, 'he stopped it');
});

test('a server that died too often is not started while another job runs, and not after an unload that Control refused', { timeout: 60_000, skip: RESTART }, async t => {
  const h = await host(t, { lostRestartMs: [20], lostWindowMs: 1500 }), start = h.control.start; await h.die(); assert.ok(await h.comesBack()); await h.die(); await sleep(1600); let free; h.control.start = () => new Promise((_, no) => { free = () => no(new Error('server_exited')); });
  const job = h.op('load', { model: 'small', multiple: true }); assert.ok(await until(() => free, 5000)); assert.equal(h.native.loadLast(), false); h.control.start = start; free(); await job; assert.equal(h.native.loadLast(), true); assert.ok(await h.comesBack(), h.view().join());
  const g = await host(t, { lostRestartMs: [20], lostWindowMs: 500 }), stop = g.control.stop; await g.die(); assert.ok(await g.comesBack()); await g.die(); g.control.stop = async () => { throw new Error('Control is busy'); }; await assert.rejects(g.native.unload(g.native.defaultInstanceId()), /Control is busy/); g.control.stop = stop;
  await sleep(700); assert.deepEqual([g.native.loadLast(), g.view(), g.starts.length], [false, ['big error'], 2]);
});

test('a server that runs but answers nothing is started again; one that is only busy is left alone; Control is asked a few times, not at every look', { timeout: 60_000, skip: RESTART }, async t => {
  const h = await host(t, { hungAfterMisses: 10, lostRestartMs: [20, 20, 20] }), look = async n => { for (; n; n--) { await h.native.poll(); await sleep(0); } };
  await look(1); h.asked.length = 0;
  h.live.silent = /metrics|mcp/; await look(25);
  assert.deepEqual([h.view(), h.starts], [['big ready'], ['big']], 'busy: /health still answers');
  h.live.silent = null; await look(1); h.asked.length = 0;
  h.live.silent = /./; await look(10);
  assert.ok(await until(() => h.starts.length === 2, 5000), 'started again');
  assert.ok(await h.comesBack(), h.view().join());
  assert.ok(h.asked.length <= 3, `Control was asked ${h.asked.length} times`);
});

test('a loaded model whose engine rests is no active work, so the sensors are read at the slow pace', { timeout: 60_000 }, async t => {
  const h = await host(t);
  for (const [state, active] of [['idle', false], ['unloaded', false], ['reading', true], ['generating', true]]) {
    h.live.state = state; await h.native.poll();
    assert.equal(h.native.hasActiveWork(), active, state);
  }
});

test('a model that waits for its restart stays on the list when another load fails beside it', { timeout: 60_000, skip: RESTART }, async t => {
  const h = await host(t); await h.die();
  const job = await h.op('load', { model: 'small', multiple: true });
  assert.equal(job.state, 'error');
  assert.deepEqual(h.view().filter(x => x.startsWith('big')), ['big error'], 'still listed; the failed one is not');
  assert.equal(h.view().length, 1);
  assert.ok(await h.comesBack(), h.view().join());
});

test('it comes back too when the load that failed was meant to take its place', { timeout: 60_000, skip: RESTART }, async t => {
  const h = await host(t); await h.die();
  assert.equal((await h.op('load', { model: 'small' })).state, 'error');
  assert.ok(await h.comesBack(), h.view().join());
});

test('a model server that ends by itself: its log keeps the exit code and the last words, never the key', { timeout: 60_000 }, async t => {
  const died = { engine_exit_code: 3221225477 }, h = await host(t, { died, lostRestartMs: [60_000] }), [{ key }] = h.native.readyInstances(); assert.ok(key);
  died.log_tail = `started with ${key}\nstrata: cannot allocate 68719476736 bytes: out of memory`; await h.die();
  const log = JSON.stringify(h.native.logs()); assert.match(log, /0xC0000005/); assert.match(log, /cannot allocate 68719476736 bytes: out of memory/); assert.ok(!log.includes(key));
});

test('it keeps its other tries when its start on that way back fails too', { timeout: 60_000, skip: RESTART }, async t => {
  const h = await host(t); await h.die();
  h.more.failing = 1;
  assert.equal((await h.op('load', { model: 'small' })).state, 'error');
  assert.ok(await h.comesBack(), h.view().join());
});

test('an unload that Control refuses ends the wait: nothing starts it again and it does not stay for good', { timeout: 60_000 }, async t => {
  const h = await host(t), stop = h.control.stop; await h.die();
  h.control.stop = async () => { await sleep(600); throw new Error('Control is busy'); };
  await assert.rejects(h.native.unload(h.native.defaultInstanceId()), /Control is busy/);
  h.control.stop = stop;
  await sleep(600);
  assert.deepEqual(h.view(), ['big error']);
  assert.deepEqual(h.starts, ['big']);
  await h.op('load', { model: 'small', multiple: true });
  assert.deepEqual(h.view(), [], 'as any other failed model');
});

test('a new Control is used at once although a model waits', { timeout: 60_000 }, async t => {
  const h = await host(t, { lostRestartMs: [60_000] }); await h.die();
  let switched = 0; h.control.reload = () => { switched++; return true; };
  assert.equal((await h.op('update-strata', {})).state, 'done');
  assert.equal(switched, 1);
});

test('it is started again after an engine update, and a server that only hung is stopped before the files change', { timeout: 60_000, skip: RESTART }, async t => {
  const h = await host(t); await h.die();
  const stopped = h.stops.length, started = h.starts.length;
  const job = await h.op('update-engine', {});
  assert.equal(job.state, 'done', job.error);
  assert.equal(h.stops.length, stopped + 1);
  assert.equal(h.starts.length, started, 'not started while the update runs');
  assert.ok(await h.comesBack(), h.view().join());
  assert.equal(h.native.state().stoppedForUpdate, null, 'no second offer for a model that runs');
  assert.match((await h.op('update-engine', {})).error, /Unload native models/, 'it runs again, so it is in use again');
});

test('an update of Strata that restarts the app takes it along; one that ended too often is not kept', { timeout: 60_000, skip: RESTART }, async t => {
  const h = await host(t, { lostRestartMs: [60_000] }); await h.die();
  assert.deepEqual(h.native.writeUpdateResume().instances.map(i => i.model), ['big']);
  const g = await host(t, { lostRestartMs: [] }); await g.die();
  await g.op('load', { model: 'small', multiple: true });
  assert.deepEqual(g.view(), [], 'nothing waits, so a failed model leaves the list as before');
});

test('a restart that the person stops is not tried again', { timeout: 60_000, skip: RESTART }, async t => {
  const h = await host(t, { startMs: 500 }); await h.die();
  const job = await until(() => h.native.state().jobs.find(j => j.kind === 'restart-models' && j.state === 'running' && h.starts.length === 2), 5000);
  await h.native.cancel(job.id);
  await sleep(1500);
  assert.equal(h.starts.length, 2);
  assert.deepEqual(h.view(), ['big error'], 'it stays on the list, for the person to load or unload');
});

/** The stand-in Harness in a folder of its own. The bridge gives the Harness its own environment, so the settings stand in the file. */
function fakeHarness(dir, settings) {
  for (const d of ['lib', 'node_modules']) mkdirSync(join(dir, d), { recursive: true });
  writeFileSync(join(dir, 'package.json'), JSON.stringify({ name: 'fake-harness', version: '0.0.0-test', type: 'module' }));
  writeFileSync(join(dir, 'lib', 'bin.js'), `Object.assign(process.env, ${JSON.stringify(settings)});\n` + readFileSync(new URL('./helpers/fake-harness.mjs', import.meta.url), 'utf8'));
  return dir;
}

/** The agent on that host, wired as index.mjs wires it, with the stand-in Harness. */
function agentOn(t, h, options = {}) {
  const root = mkdtempSync(join(tmpdir(), 'strata-model-life-agent-')), ws = join(root, 'ws'), cancelled = join(root, 'cancelled'), harness = fakeHarness(join(root, 'harness'), { FAKE_HARNESS_SLOW_MS: '150', FAKE_HARNESS_CANCELLED: cancelled });
  mkdirSync(ws, { recursive: true });
  const agent = createAgentBridge({
    dataDir: join(root, 'data'), connections: () => [{ id: 'api', name: 'API', baseUrl: 'http://127.0.0.1:9/v1', protocol: 'openai-chat', apiKey: 'k', models: [{ id: 'm', name: 'm', contextMax: 64_000 }] }],
    localInstances: () => h.native.readyInstances().map(i => ({ id: i.id, label: i.label, baseUrl: `http://127.0.0.1:${i.port}/v1`, modelId: i.apiModelId, context: 32768, key: i.key })),
    defaultLocalId: () => h.native.defaultInstanceId(),
    onServe: ({ instanceId, cancel }) => { const instance = h.native.readyInstances().find(i => i.id === instanceId); return instance ? serving.openTurn({ client: 'Strata chat', instance, cancel }) : null; },
    env: { ...process.env, STRATA_HARNESS_DIR: harness }, startTimeoutMs: 30_000, ...options,
  });
  t.after(async () => { await agent.close(); rmSync(root, { recursive: true, force: true, maxRetries: 5, retryDelay: 100 }); });
  const task = createAgentTaskRunner({ agent, workspace: ws, choice: () => ({ instanceId: h.native.defaultInstanceId() }) });
  const turn = more => agent.runTurn({ chatId: 'c', message: 'SCRIPT:slow', workspacePath: ws, mode: 'bypass', choice: null, onFrame: () => {}, ...more });
  return { agent, ws, task: () => task({ id: 't', title: 'night', prompt: 'SCRIPT:slow', mode: 'bypass' }), turn, cancelled: () => (existsSync(cancelled) ? readFileSync(cancelled, 'utf8') : '') };
}
const working = () => serving.state().requests.filter(r => ['queued', 'generating'].includes(r.state));
const refusesUnload = h => assert.rejects(h.native.unload(h.native.defaultInstanceId()), /Finish or cancel this model/);

test('a scheduled task, a chat whose page left, and a turn the agent starts by itself keep the model loaded until they end', { timeout: 90_000 }, async t => {
  const h = await host(t), a = agentOn(t, h, { onWake: () => { woken = true; } });
  let woken = false;
  const run = a.task();
  assert.equal(working().length, 1, 'from the first moment, also while the Harness still starts');
  await refusesUnload(h);
  assert.match((await run).text, /alpha .*hotel/);
  assert.equal(working().length, 0);

  const page = new AbortController();
  const left = a.turn({ signal: page.signal, onFrame: f => { if (f.type === 'delta') page.abort(); } });
  const result = await left;
  assert.equal(result.detached, true);
  await refusesUnload(h);
  await result.ended;
  assert.ok(await until(() => !working().length, 2000));

  await a.turn({ message: 'SCRIPT:bg' });
  assert.ok(await until(() => woken && working().length === 1, 10_000), 'the turn that the end of a command began');
  await refusesUnload(h);
  assert.ok(await until(() => !working().length, 10_000));
  assert.deepEqual([...new Set(serving.state().requests.map(r => r.state))], ['done']);

  await a.turn({ choice: { connectionId: 'api', modelId: 'm' }, onFrame: f => { if (f.type === 'start') assert.equal(working().length, 0, 'an API model needs no local one'); } });
  await h.native.unload(h.native.defaultInstanceId());
  assert.deepEqual(h.view(), []);
});

test('a summary and a message for a helper of a resting chat count as work on the model too', { timeout: 60_000 }, async t => {
  const h = await host(t), a = agentOn(t, h);
  await a.turn({ message: 'hello' });
  const before = serving.state().requests.length;
  await a.agent.compactCommand({ chatId: 'c', choice: null, onFrame: () => {} });
  assert.equal(serving.state().requests.length, before + 1);
  assert.equal(working().length, 0);
  await a.agent.messageHelper({ chatId: 'c', helperId: 'helper-1', text: 'go on' });
  assert.equal(serving.state().requests.length, before + 2);
  assert.ok(await until(() => !working().length, 5000), 'the stand-in knows no such helper, so its work ends at once');
});

test('a helper on the local model of a chat on an online model is work on it until it ends, and can be stopped there', { timeout: 60_000 }, async t => {
  const h = await host(t), a = agentOn(t, h), online = { connectionId: 'api', modelId: 'm' }, before = serving.state().requests.length;
  let helper;
  const run = a.turn({ choice: online, message: 'SCRIPT:helper strata-local~s0', onFrame: f => { if (f.type === 'agent') helper = f.agent.id; } });
  assert.ok(await until(() => working().length === 1, 30_000), 'the chat itself holds no local model');
  await refusesUnload(h);
  await run;
  assert.equal(working().length, 0);
  assert.equal(serving.state().requests.length, before + 1);

  for (const choice of [online, null]) {
    if (!choice) { await a.turn({ message: 'SCRIPT:helper strata-local~s0', onFrame: f => { if (f.type === 'agent') helper = f.agent.id; } }); assert.equal(serving.state().requests.length, before + 3, 'one entry for a chat and its helper on the same model'); }
    await a.agent.messageHelper({ chatId: 'c', helperId: helper, text: 'go on' });   // the chat rests
    assert.ok(await until(() => working().length === 1, 5000));
    await refusesUnload(h);
    assert.equal(a.cancelled().includes(helper), false);
    serving.cancel(working()[0].id);
    assert.ok(await until(() => !working().length, 2000), 'its task would take longer');
    assert.ok(a.cancelled().includes(helper));
  }
});

test('a turn that failed is no finished request', { timeout: 60_000 }, async t => {
  const h = await host(t), a = agentOn(t, h);
  await a.turn({ message: 'SCRIPT:fail' }).catch(() => {});
  assert.equal(serving.state().requests[0].state, 'error');
});

test('the list of requests can stop such a turn', { timeout: 60_000 }, async t => {
  const h = await host(t), a = agentOn(t, h, { startRuntimeImpl: () => new Promise(() => {}) });
  const run = a.task().then(() => null, e => e);
  serving.cancel(working()[0].id);
  assert.equal((await run)?.code, 'INTERRUPTED');
  assert.equal(working().length, 0);
});

for (const late of [false, true]) test(`an engine update pauses a scheduled task ${late ? 'that began while it downloaded ' : ''}and starts the model again afterwards`, { timeout: 60_000 }, async t => {
  const hooks = [];
  let a, downloaded;
  const h = await host(t, { beforeUpdate: async () => { hooks.push('pause'); await a.agent.stop('task:t'); }, afterUpdate: async () => { hooks.push('resume'); } });
  a = agentOn(t, h);
  h.more.download = new Promise(r => { downloaded = r; });
  const update = () => h.op('update-engine', { stopModel: true });
  const early = late && update();
  if (late) assert.ok(await until(() => h.native.state().jobs.at(-1).step === 'getting-ready', 5000));
  const run = a.task().catch(e => e);
  assert.ok(await until(() => a.agent.isRunning('task:t'), 30_000));
  downloaded();
  const job = await (early || update());
  assert.equal(job.state, 'done', job.error);
  await run;
  assert.deepEqual(hooks, ['pause', 'resume']);
  assert.deepEqual(h.view(), ['big ready']);
  assert.equal(h.native.state().stoppedForUpdate, null);
});

test('an engine update without work on the model pauses nothing and offers to start it again', { timeout: 60_000 }, async t => {
  const hooks = [], h = await host(t, { beforeUpdate: async () => { hooks.push('pause'); }, afterUpdate: async () => { hooks.push('resume'); } });
  assert.equal((await h.op('update-engine', { stopModel: true })).state, 'done');
  assert.deepEqual(hooks, []);
  assert.deepEqual(h.native.state().stoppedForUpdate.models.map(m => m.label), ['big']);
});

/** A server on a free port; with `free` only the number of a port that is free. */
const listen = (t, handler, free) => new Promise(r => { const s = http.createServer(handler); t.after(() => { s.closeAllConnections(); s.close(); }); s.listen(0, '127.0.0.1', () => { const { port } = s.address(); if (free) s.close(() => r(port)); else r(port); }); });

test('an engine its server does not start again is shown as unavailable, with the reason, until it runs again or its time is over', { timeout: 60_000 }, async t => {
  const h = await host(t), [instance] = h.native.readyInstances();
  const shown = async () => { await h.native.poll(); const { phase, error } = h.native.state().instances[0]; return { phase, error }; };
  h.live.state = 'unloaded';
  assert.deepEqual(await shown(), { phase: 'unloaded', error: null });
  h.native.noteRefusal(instance.id, 'the engine stopped unexpectedly (exit code 1); the next request restarts it');
  assert.deepEqual(await shown(), { phase: 'unloaded', error: null }, 'one death is no refusal');
  h.native.noteRefusal(`http://127.0.0.1:${instance.port}/v1`, REFUSAL);
  const now = await shown();
  assert.equal(now.phase, 'unavailable');
  assert.match(now.error, /^The engine stopped 3 times in 10 minutes\. A message starts it again, at the latest from .* on\. CUDA error: out of memory$/);
  assert.equal(noModelNotice(h.native.state()), null, 'the page still sends: the server may take it earlier than the host can know');
  h.live.state = 'idle';
  assert.deepEqual(await shown(), { phase: 'idle', error: null });
  h.live.state = 'unloaded';
  h.native.noteRefusal(instance.id, 'the GPU reported a fatal error 3 times in 10 minutes, so the engine is not started again (the last: fatal GPU error: device lost). Check the graphics driver');
  assert.match((await shown()).error, /device lost$/);
  t.mock.timers.enable({ apis: ['Date'], now: Date.now() + 599_000 });
  assert.equal((await shown()).phase, 'unavailable');
  t.mock.timers.setTime(Date.now() + 2000);
  assert.deepEqual(await shown(), { phase: 'unloaded', error: null });
});

test('a held model that an update stopped is not held any more once it is started again', { timeout: 60_000 }, async t => {
  const h = await host(t); h.live.state = 'unloaded';
  h.native.noteRefusal(h.native.defaultInstanceId(), REFUSAL); await h.native.poll();
  assert.equal(h.native.state().instances[0].held, true);
  assert.equal((await h.op('update-engine', { stopModel: true })).state, 'done');
  assert.equal((await h.op('restart-models', {})).state, 'done');
  await h.native.poll();
  const { phase, held, error } = h.native.state().instances[0];
  assert.deepEqual({ phase, held, error }, { phase: 'unloaded', held: undefined, error: null });
});

test('Load starts a model again whose engine is held, and the reason is the sentence of the server', { timeout: 60_000 }, async t => {
  const h = await host(t), body = JSON.stringify({ error: { message: REFUSAL.replace('CUDA error: out of memory', 'cannot open "C:\\Müller\\experts.bin"'), type: 'server_error' } });
  const said = async text => { h.live.state = 'unloaded'; h.native.noteRefusal(h.native.defaultInstanceId(), text); await h.native.poll(); return h.native.state().instances[0].error; };
  assert.match(await said(body), /on\. cannot open "C:\\Müller\\experts\.bin"$/);
  assert.match((await h.op('load', { model: 'big' })).summary, /is ready/);
  assert.deepEqual(h.starts, ['big', 'big']);
  h.live.state = 'idle'; await h.native.poll();
  assert.equal(h.native.state().instances[0].error, null);
  const port = await listen(t, (req, res) => { req.resume(); res.writeHead(503).end(body); });
  const plain = await proxyCompletion({ baseUrl: `http://127.0.0.1:${port}/v1`, message: 'hi', onFrame() {}, signal: AbortSignal.timeout(5000) }).catch(e => e);
  assert.match(await said(plain.message), /experts\.bin"$/, 'a plain chat tells it too');
});

test('the refusal is read from the answer to a chat of the agent and to another program', { timeout: 30_000 }, async t => {
  const engine = await listen(t, (req, res) => { req.resume(); res.writeHead(503, { 'content-type': 'application/json' }); res.end(JSON.stringify({ error: { message: REFUSAL } })); });
  const heard = [], proxy = createLlmProxy({ targetOf: () => `http://127.0.0.1:${engine}/v1`, samplingNow: () => null, onRefused: (key, text) => heard.push([key, JSON.parse(text).error.message]) });
  const control = { resolveInstance: () => ({ id: 'x', apiModelId: 'x', port: engine, key: 'k', gpus: [0] }), noteRefusal: (id, text) => heard.push([id, JSON.parse(text).error.message]) };
  const front = await listen(t, (req, res) => { req.resume(); if (req.url.startsWith('/gate')) void nativeGateway({ req, res, path: '/v1/chat/completions', body: {}, control, serving }); else proxy(req, res, 'strata-local', '/chat/completions'); });
  for (const path of ['/agent', '/gate']) { const r = await fetch(`http://127.0.0.1:${front}${path}`, { method: 'POST', body: '{}' }); assert.equal(r.status, 503); assert.equal((await r.json()).error.message, REFUSAL, 'passed on unchanged'); }
  assert.deepEqual(heard, [['strata-local', REFUSAL], ['x', REFUSAL]]);
});

test('looks at the engine that get no answer change nothing for the agent: the numbers stay for two of them, slots and window stay for good', { timeout: 30_000 }, async t => {
  const h = await host(t), index = readFileSync(new URL('../server/index.mjs', import.meta.url), 'utf8');
  const wired = new Function('native', 'return ' + /localInstances: \(\) => (native\.readyInstances\(\)\.map\(i => \(\{[\s\S]*?\n  \}\)\)),/.exec(index)[1]);   // what the app gives the agent
  h.live.state = 'reading'; h.live.prompt_read = 4096; h.live.slots = [{}, {}]; h.live.context = 16384; await h.native.poll();
  const [i] = h.native.readyInstances(), local = () => { const [x] = wired(h.native); return { slots: x.slots, context: x.context, profile: buildProfile({ local: [x] }).signature }; }, first = local();
  assert.deepEqual([first.slots, first.context], [2, 16384]); assert.notEqual(i.parallel, 2, 'fewer than were asked for'); const mark = engineProgressMark(i); assert.ok(mark);
  h.live.missed = true;
  for (let n = 1; n <= 4; n++) {
    assert.ok(await until(async () => { await h.native.poll(); return i.phase === 'unavailable'; }, 5000), 'the page says it at once');
    assert.deepEqual(local(), first, `after ${n} looks`); assert.equal(engineProgressMark(i), (i.misses ?? n) < 3 ? mark : null, `after ${n} looks`);
  }
});

/** The app as a process, with the model "big" on its disk. up() starts it, down() kills it; a second up() works on the same data. */
async function wholeHost(t, more = {}) {
  const home = mkdtempSync(join(tmpdir(), 'strata-model-life-host-')), install = join(home, 'install');
  for (const d of [install, join(home, 'data'), join(home, 'work')]) mkdirSync(d);
  writeFileSync(join(install, 'strata-big.json'), JSON.stringify({ exe: 'component:strata-engine', tokenizer: join(install, 'tok'), args: ['--max-context', '32768'], model_name: 'big' }));
  const ports = []; for (let i = 0; i < 3; i++) ports.push(await listen(t, () => {}, true));
  const env = { ...process.env, STRATA_HOME: home, STRATA_INSTALL_DIR: install, STRATA_MODELS_DIR: join(home, 'models'), STRATA_WORKSPACE: join(home, 'work'), STRATA_SETTINGS_FILE: join(home, 'settings.json'), STRATA_COMPONENTS_DIR: join(home, 'components'), STRATA_CONTROL_DIR: join(home, 'no-control'), STRATA_HARNESS_DIR: fakeHarness(join(home, 'harness'), { FAKE_HARNESS_SLOW_MS: '150' }), STRATA_NATIVE_REPO: join(home, 'no-repo'),
    STRATA_PORT: String(ports[0]), STRATA_SHARE_PORT: String(ports[1]), STRATA_TUNNEL_PORT: String(ports[2]), STRATA_BIND: '127.0.0.1', STRATA_REAL_ENGINE: '0', STRATA_TEST_HARDWARE: ROOMY_HOST, STRATA_NO_ACQUIRE: '1', ...more };
  delete env.STRATA_AGENT;
  const base = `http://127.0.0.1:${ports[0]}`, get = async path => (await fetch(base + path)).json(), post = (path, body) => fetch(base + path, { method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify(body) }), model = async () => (await get('/api/native')).instances[0];
  let child, gone, log = ''; const down = async () => { child?.kill('SIGKILL'); await gone; };
  const up = async () => {
    child = spawn(process.execPath, ['--import', './tests/helpers/host-with-model.mjs', 'server/index.mjs'], { cwd: join(import.meta.dirname, '..'), windowsHide: true, stdio: ['ignore', 'pipe', 'pipe'], env }); gone = once(child, 'exit'); for (const s of [child.stdout, child.stderr]) s.on('data', d => { log += d; });
    assert.ok(await until(() => fetch(base + '/api/health').then(r => r.ok, () => false), 60_000), 'the host started\n' + log.slice(-2000));
  };
  t.after(async () => { await down(); rmSync(home, { recursive: true, force: true, maxRetries: 10, retryDelay: 200 }); });
  await up(); await get('/api/native?refresh=1');
  const load = await post('/api/native/operations', { kind: 'load', args: { model: 'big' } });
  assert.equal(load.status, 202, await load.text());
  assert.ok(await until(async () => (await model())?.status === 'ready', 20_000), 'the model is ready\n' + log.slice(-2000));
  return { home, get, post, model, up, down, log: () => log };
}

test('the whole host: after a restart a goal on a local model gets this model again, loaded once; without a goal nothing is loaded', { timeout: 180_000 }, async t => {
  const h = await wholeHost(t, { STRATA_GOAL_ENGINE: '1', STRATA_GOALS_START_MS: '200' }), jobs = async () => (await h.get('/api/native')).jobs.filter(j => j.kind === 'load').length, before = await jobs();
  await h.down(); await h.up(); await sleep(3000); assert.equal(await h.model(), undefined); assert.equal((await h.post('/api/native/operations', { kind: 'load', args: { model: 'big' } })).status, 202); assert.ok(await until(async () => (await h.model())?.status === 'ready', 20_000));
  await (await h.post('/api/chat/stream', { sessionId: 'c1', message: '/goal write a.txt', mode: 'bypass' })).text(); assert.ok(await until(async () => (await h.get('/api/goal?chatId=c1')).goal?.run, 5000), h.log().slice(-1500));
  await h.down(); await h.up(); assert.ok(await until(async () => (await h.model())?.status === 'ready', 40_000), JSON.stringify((await h.get('/api/goal?chatId=c1')).goal) + h.log().slice(-1500)); assert.equal(await jobs(), before + 2, 'one load by hand, one for the goal');
  assert.ok(await until(async () => (await h.post(`/api/native/instances/${(await h.model()).id}/unload`, {})).ok, 30_000), 'unloaded between two steps');
  const why = async () => (await h.get('/api/goal?chatId=c1')).goal?.why; assert.ok(await until(async () => await why() === 'No model is loaded. Load one in Models', 30_000), await why());
});

test('the whole host: a turn of a page is one request of its model, and a refusal of the server is heard from the agent and from a plain chat', { timeout: 120_000 }, async t => {
  const { get, post, model } = await wholeHost(t);

  const running = async () => (await get('/api/serving')).requests.filter(r => r.state === 'generating');
  const turn = await post('/api/chat/stream', { sessionId: 'c1', message: 'SCRIPT:slow', mode: 'bypass' });
  let frames = '', seen = null;
  for await (const part of turn.body) { frames += Buffer.from(part); if (!seen && frames.includes('"delta"')) { seen = await running(); assert.equal((await post(`/api/native/instances/${(await model()).id}/unload`, {})).ok, false); } }
  assert.equal(seen?.length, 1, frames.slice(0, 2000));
  assert.deepEqual([seen[0].client, seen[0].endpoint], ['Strata chat', '/agent']);
  assert.ok(await until(async () => !(await running()).length, 5000));

  const held = value => until(async () => !!(await model()).held === value, 10_000);
  for (const say of [text => post('/api/internal/agent-llm/strata-local~s0/chat/completions', { messages: [{ role: 'user', content: text }] }), text => post('/api/chat/stream', { message: text, agent: false, mode: 'chat' })]) {
    const answer = await (await say('HOLD')).text();
    assert.ok(await held(true), answer);
    assert.match((await model()).error, /out of memory$/);
    await (await say('hello')).text();
    assert.ok(await held(false));
  }
});

