// Long work and the clocks of the app: a PC that sleeps, a model that is silent for minutes, a slow summary, an engine that misses a look, a model that is unloaded
// beside the working one, helpers that are done, a web search that is refused. The real bridge over a made-up Harness; hours pass on a mocked clock, with the real limits.
import test from 'node:test';
import assert from 'node:assert/strict';
import { createServer } from 'node:http';
import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { createAgentBridge } from '../server/agent/agent-bridge.mjs';
import { engineProgressMark } from '../server/agent/engine-progress.mjs';

const MIN = 60_000, later = setTimeout, wait = ms => new Promise(r => later(r, ms)), soon = () => new Promise(setImmediate);
/** Counts looks, not time: the clock may be mocked. */
const until = async (fn, what) => { for (let i = 0; i < 1000; i++) { const v = fn(); if (v) return v; await wait(10); } assert.fail('waited too long: ' + what); };
const local = (id, more = {}) => ({ id, label: id, baseUrl: `http://127.0.0.1:9/${id}/v1`, modelId: `m-${id}`, context: 32768, slots: 2, ...more });
const connection = (id, baseUrl) => ({ id, name: id, baseUrl, protocol: 'openai-chat', apiKey: 'k', models: [{ id: 'm', contextMax: 65536 }] });
const text = t => ({ message: { role: 'assistant', content: [{ type: 'text', text: t }] } });

/** `play(session, prompt)` writes what follows a message; `on[method](args)` answers a call in its own way; `list` is the list of loaded models, which a test may change. */
function rig(t, { play = () => {}, on = {}, clock = false, list = [local('a')], ...options } = {}) {
  if (clock) t.mock.timers.enable({ apis: ['setInterval', 'Date', ...(clock === 'all' ? ['setTimeout'] : [])], now: 1_800_000_000_000 });
  const dir = mkdtempSync(join(tmpdir(), 'clocks-')), ws = join(dir, 'ws'); mkdirSync(ws);
  const sessions = new Map(), calls = [], open = [];
  const session = id => sessions.get(id) ?? sessions.set(id, { id, events: [], follows: new Set(), mode: null,
    emit(type, data = {}) { const event = { seq: this.events.length + 1, type, data, time: Date.now() }; this.events.push(event); for (const f of [...this.follows]) f.onItem({ type: 'event', event }); },
    say(words) { this.emit('assistant/message', text(words)); }, end(kind = 'completed') { this.emit('step/end'); this.emit('turn/end', { reason: { kind } }); } }).get(id);
  const gw = { close() {},
    async rpc(method, args = {}) {
      const r = args.request ?? {}, s = session(r.sessionId ?? args.agentId); calls.push({ method, ...args, ...r });
      const own = await on[method]?.(args); if (own) return own;
      if (method === 'session/create') return { sessionId: r.sessionId };
      if (method === 'session/projections') return { values: { permissions: { currentValue: s.mode }, inbox: {} } };
      if (method === 'commands/execute') { s.mode = /^\/permission (\S+)/.exec(args.line)?.[1] ?? s.mode; return { result: { kind: 'success' } }; }
      if (method === 'session/prompt') { s.emit('turn/start'); s.emit('user/message', { source: { kind: 'user', rpcId: r.requestId }, content: r.content }); s.emit('step/start'); void play(s, r.content[0].text); }
      if (method === 'session/cancel') s.end('aborted');
      return {};
    },
    openStream(endpoint, args, on) {
      if (endpoint !== 'session/follow') { queueMicrotask(() => on.onItem(endpoint === 'job/list' ? { type: 'rows', jobs: [] } : {})); return { close() {} }; }
      const at = args.request.address, s = session(at.childSessionId ?? at.sessionId); if (at.childSessionId) open.push(s.id); s.follows.add(on);
      queueMicrotask(() => on.onItem({ type: 'snapshot', cursor: s.events.length, records: s.events.map(event => ({ type: 'event', event })) }));
      return { close() { if (s.follows.delete(on) && at.childSessionId) open.splice(open.indexOf(s.id), 1); } };
    } };
  const bridge = createAgentBridge({ dataDir: dir, localInstances: () => list, connections: () => [connection('cloud', 'https://api.example.com/v1'), connection('own', 'http://127.0.0.1:9/v1')], env: process.env,
    startRuntimeImpl: async profile => ({ hp: { running: true, pid: 1, stop: async () => {} }, gw, profile, clientId: 'c', events: { close() {} } }), ...options });
  t.after(async () => { await bridge.close(); rmSync(dir, { recursive: true, force: true, maxRetries: 5, retryDelay: 100 }); });
  /** Sends a message and waits until the made-up Harness has it. `ended()`: the last frame, or null while it runs. */
  const send = async (how = 'runTurn', more = {}) => {
    const frames = [], before = calls.filter(c => c.method === 'session/prompt').length; let over = false;
    const done = bridge[how]({ chatId: 'c', message: 'Work.', workspacePath: ws, mode: 'bypass', onFrame: f => frames.push(f), ...more }).catch(e => frames.push({ type: 'thrown', message: e.message })).then(() => { over = true; return frames.at(-1); });
    await until(() => over || calls.filter(c => c.method === 'session/prompt').length > before, 'the message is sent'); await wait(20);
    return { frames, done, ended: () => over ? frames.at(-1) : null, words: () => frames.filter(f => f.type === 'delta').map(f => f.text).join('') };
  };
  /** Minutes in which the PC works: the watchdog looks every 15 seconds. */
  const pass = async (minutes, each = () => {}) => { for (let i = 0; i < minutes * 4; i++) { t.mock.timers.tick(15_000); each(i); await soon(); } await wait(20); };
  const named = method => calls.filter(c => c.method === method);
  return { bridge, list, calls, named, open, session, send, pass, chat: () => session(bridge.sessionOf('c')) };
}
/** The chat starts a helper with a name of its own; `report` is the notice that the chat reads at its end. */
const HELPER = n => `00000000-0000-4000-8000-00000000000${n}`;
function helper(r, n) {
  const chat = r.chat(), id = HELPER(n), s = r.session(id), entry = { childId: id, mode: 'continuable', label: 'Reader ' + n };
  chat.emit('subagent/catalog', entry); s.emit('turn/start'); s.emit('step/start');
  return { s, works: () => { s.emit('tool/call', { callId: 'r' + s.events.length, name: 'read', arguments: '{}' }); s.emit('tool/result', { message: { toolCallId: 'r' + (s.events.length - 1), content: [] } }); }, again: () => { chat.emit('subagent/catalog', entry); s.emit('turn/start'); }, report: () => chat.emit('agent/inbox/spliced', { content: [{ type: 'text', text: `Background subagent ${id} finished: read.` }] }) };
}

test('two hours of sleep end neither the running answer nor a helper with a time limit; a model that is silent afterwards is still ended', { timeout: 30_000 }, async t => {
  const r = rig(t, { clock: true, helperLimitMs: () => 30 * MIN }), x = await r.send(), h = helper(r, 1); h.works(); await r.pass(1);
  t.mock.timers.tick(120 * MIN); await wait(20);   // every look that was due comes at once, after the sleep
  await r.pass(1); assert.equal(x.ended(), null); assert.deepEqual([...r.named('session/cancel'), ...r.named('subagents/interruptByParent')], []);
  h.s.say('Read.'); h.s.end(); h.report(); r.chat().say('The answer.'); r.chat().end();
  assert.equal((await x.done).type, 'done'); assert.match(x.words(), /The answer\./);
  const session = r.chat().id, silent = await r.send(); assert.equal(r.chat().id, session, 'the chat goes on in its session');
  t.mock.timers.tick(120 * MIN); await r.pass(8); assert.match((await silent.done).message, /stopped answering for \d minutes/);
});

test('a helper that begins its work after a sleep, before the clock looks, is stopped at its own limit', { timeout: 30_000 }, async t => {
  const r = rig(t, { clock: true, helperLimitMs: () => 30 * MIN }), stops = () => r.named('subagents/interruptByParent').length; await r.send(); await r.pass(1);
  t.mock.timers.setTime(Date.now() + 120 * MIN); const h = helper(r, 1); h.works(); let n = 0;
  for (; n < 45 && !stops(); n++) { await r.pass(1); h.works(); } assert.equal(stops(), 1); assert.ok(n > 28 && n < 33, n + ' minutes');
});

const waitStep = (s, n, pass) => { const callId = 'w' + n; s.emit('step/start'); s.emit('tool/call', { callId, name: 'job_output', arguments: '{"job_id":"pwsh-1","wait":true,"timeout_ms":60000}' }); return pass().then(() => { s.emit('tool/result', { message: { toolCallId: callId, content: [{ type: 'text', text: '(no new output)\n[status: running]' }] } }); s.emit('step/end'); }); };
for (const who of ['the chat', 'a helper']) test(`two hours of sleep are no waiting: ${who} that waits for a quiet build goes on waiting for it, up to an hour of its own`, { timeout: 30_000 }, async t => {
  const r = rig(t, { clock: true }), x = await r.send(), s = who === 'the chat' ? r.chat() : helper(r, 1).s, ends = () => r.named(who === 'the chat' ? 'session/cancel' : 'subagents/interruptByParent').length; let n = 0;
  const waits = async minutes => { for (let i = 0; i < minutes && !ends(); i++) await waitStep(s, ++n, () => r.pass(1)); };
  await waits(5); t.mock.timers.tick(120 * MIN); await waits(40); assert.equal(ends(), 0, `ended after ${n} minutes`);
  await waits(30); assert.equal(ends(), 1); assert.ok(n > 58 && n < 70, n + ' minutes'); if (who === 'the chat') await x.done;
});

const idle = { failure: { code: 'TIMEOUT', message: 'pi-ai stream idle timeout after 300000ms' } };
test('a model that takes each request and never answers ends the turn after a quarter of an hour, not after thirteen requests; one that answers in between, or an outage, does not', { timeout: 30_000 }, async t => {
  const r = rig(t, { clock: true }), cloud = { choice: { connectionId: 'cloud', modelId: 'm' } }, x = await r.send('runTurn', cloud), s = r.chat(), cancels = () => r.named('session/cancel').length;
  const silent = async n => { for (let i = 0; i < n && !cancels(); i++) { await r.pass(5); s.emit('llm/retry', idle); await wait(20); } };
  await silent(2); s.say('Part one.'); s.emit('step/end'); s.emit('step/start'); await silent(2); assert.equal(cancels(), 0, 'it did answer');
  for (let i = 0; i < 9; i++) { await r.pass(0.5); s.emit('llm/retry', { failure: { code: 'SERVER', message: '503' } }); } assert.equal(cancels(), 0, 'an outage has its own limit');
  await silent(1); assert.equal(cancels(), 1); assert.match((await x.done).message, /stopped answering for 15 minutes, so I ended this turn/);
});
test('a helper whose model never answers is stopped after a quarter of an hour, and its row says why', { timeout: 30_000 }, async t => {
  const r = rig(t, { clock: true }), x = await r.send(), h = helper(r, 1), stops = () => r.named('subagents/interruptByParent').length;
  for (let i = 0; i < 3; i++) { assert.equal(stops(), 0); await r.pass(5); h.s.emit('llm/retry', idle); await wait(20); }
  assert.equal(stops(), 1); h.s.end('aborted'); await wait(20); assert.match(x.frames.findLast(f => f.type === 'agent').agent.description, /took the request but did not answer/); assert.equal(x.ended(), null, 'the chat goes on');
});
for (const who of ['a chat', 'a helper']) test(`an own engine reads the prompt of ${who} for more than an hour: the Harness asks again, nothing is ended while the engine works`, { timeout: 30_000 }, async t => {
  let live = { state: 'reading', prompt_read: 0 };
  const r = rig(t, { clock: true, engineProgress: () => engineProgressMark(live && { metrics: { live } }) }), x = await r.send(), s = who === 'a chat' ? r.chat() : helper(r, 1).s;
  for (let i = 0; i < 2; i++) { await r.pass(60, () => { live.prompt_read += 64; }); s.emit('llm/retry', { failure: { code: 'TIMEOUT', message: 'pi-ai stream idle timeout after 3600000ms' } }); await wait(20); }
  assert.deepEqual([x.ended(), r.named('session/cancel'), r.named('subagents/interruptByParent')], [null, [], []]);
  live = null; await r.pass(9); assert.match((await x.done).message, /stopped answering for \d minutes/, 'the engine is gone');
});
test('a goal gives a silent model half an hour', { timeout: 30_000 }, async t => {
  let goal = null; const r = rig(t, { clock: true, on: { 'goals/get': () => goal, 'goals/pause': () => (goal = { ...goal, phase: 'paused', activation: 'disarmed' }),
    'goals/create': ({ agentId, request }) => { goal = { id: 'g', revision: 1, phase: 'active', activation: 'armed', objective: request.objective, roundsStarted: 1, maxGoalRounds: 256 }; queueMicrotask(() => { const s = r.session(agentId); s.emit('turn/start'); s.emit('step/start'); }); return goal; } } });
  const frames = [], done = r.bridge.goalCommand({ chatId: 'c', line: 'Make the page', workspacePath: '', mode: 'bypass', choice: { connectionId: 'cloud', modelId: 'm' }, onFrame: f => frames.push(f) }); await until(() => goal, 'the goal'); await wait(20);
  let tries = 0; for (; tries < 10 && !r.named('session/cancel').length; tries++) { await r.pass(5); r.chat().emit('llm/retry', idle); await wait(20); }
  await done; assert.equal(tries, 6); assert.match(frames.at(-1).message, /stopped answering for 30 minutes.*Type \/goal resume to go on/);
});

test('a goal waits for a model server that is away: after ten minutes it goes on by itself, after half an hour it is paused', { timeout: 30_000 }, async t => {
  let goal = null, away = true, tries = 0;
  const round = s => { tries++; s.emit('turn/start'); s.emit('step/start');
    if (away) { goal = { ...goal, activation: 'disarmed' }; s.emit('turn/end', { reason: { kind: 'error', error: { code: 'SERVER', message: '503 no server' } } }); }
    else { s.say('The page is made.'); goal = { ...goal, phase: 'complete', activation: 'disarmed' }; s.end(); } };
  const act = state => ({ agentId }) => { goal = { ...goal, ...state }; if (state.activation === 'armed') queueMicrotask(() => round(r.session(agentId))); return goal; };
  const r = rig(t, { clock: 'all', on: { 'goals/get': () => goal, 'goals/resume': act({ activation: 'armed' }), 'goals/pause': act({ phase: 'paused', activation: 'disarmed' }),
    'goals/create': args => { goal = { id: 'g' + Math.random(), revision: 1, phase: 'active', objective: args.request.objective, roundsStarted: 0, maxGoalRounds: 256 }; return act({ activation: 'armed' })(args); } } });
  const say = async chatId => { const frames = []; let end = null; void r.bridge.goalCommand({ chatId, line: 'Make the page', workspacePath: '', mode: 'bypass', onFrame: f => frames.push(f) }).catch(e => frames.push({ type: 'thrown', message: e.message })).then(() => { end = frames.at(-1); }); await until(() => tries || end, 'the first round'); return () => end; };
  const pass = async (minutes, ended) => { let s = 0; for (; s < minutes * 60 && !ended(); s++) { t.mock.timers.tick(1000); await soon(); await (s % 20 ? soon() : wait(1)); } return s / 60; };
  const first = await say('c'); await pass(10, first); t.mock.timers.tick(120 * MIN); await pass(1, first); assert.equal(first(), null, 'it waits, also after a sleep of the PC'); assert.ok(tries > 5 && tries < 22, tries + ' tries in eleven minutes');
  away = false; await pass(2, first); assert.deepEqual([first()?.type, first()?.goalPhase], ['done', 'complete']);
  away = true; tries = 0; goal = null; const second = await say('d'), minutes = await pass(40, second); assert.match(second()?.message, /so I paused the goal.*Type \/goal resume to go on/); assert.equal(goal.phase, 'paused'); assert.ok(minutes > 29 && minutes < 33, minutes + ' minutes');
});

test('a goal whose next round never begins is given up after a quarter of an hour and the time of a silent model; a sleep of the PC does not count', { timeout: 30_000 }, async t => {
  let goal = null; const r = rig(t, { clock: 'all', on: { 'goals/get': () => goal, 'goals/pause': () => (goal = { ...goal, phase: 'paused', activation: 'disarmed' }),
    'goals/create': ({ agentId, request }) => { goal = { id: 'g', revision: 1, phase: 'active', activation: 'armed', objective: request.objective, roundsStarted: 1, maxGoalRounds: 256 }; queueMicrotask(() => { const s = r.session(agentId); s.emit('turn/start'); s.emit('step/start'); s.say('One page is made.'); s.end(); }); return goal; } } });
  const frames = []; void r.bridge.goalCommand({ chatId: 'c', line: 'Make the page', workspacePath: '', mode: 'bypass', onFrame: f => frames.push(f) }).catch(e => frames.push(e)); await until(() => goal, 'the goal'); await wait(20);
  const pass = async minutes => { let s = 0; for (; s < minutes * 60 && goal.phase === 'active'; s++) { t.mock.timers.tick(1000); await soon(); await (s % 20 ? soon() : wait(1)); } return s / 60; };
  await pass(10); t.mock.timers.tick(120 * MIN); assert.equal(await pass(8), 8, 'it was given up after the sleep');
  const more = await pass(20); assert.ok(more > 1 && more < 6, `${18 + more} minutes`); await pass(1); assert.match(JSON.stringify(frames), /stopped answering for \d+ minutes.*Type \/goal resume to go on/);
});

test('a silent stream from the internet is left to the Harness, which asks again after 5 minutes; an own server may read for 19', { timeout: 30_000 }, async t => {
  const r = rig(t, { clock: true }), ask = connectionId => r.send('runTurn', { chatId: connectionId, choice: { connectionId, modelId: 'm' } });
  const cloud = await ask('cloud'), own = await ask('own');
  await r.pass(5.25); assert.equal(cloud.ended(), null); await r.pass(2); assert.match((await cloud.done).message, /stopped answering/);
  await r.pass(11.75); assert.equal(own.ended(), null); await r.pass(2); assert.match((await own.done).message, /stopped answering/);
  // The Harness itself waits as long: its idle limit for this server and the 300 seconds of its fetch.
  const { patch } = r.bridge._debug().rt.profile; assert.match(patch, /strata-fetch-limits/); assert.match(/"api-own": \{[\s\S]*?"models"/.exec(patch)[0], /"streamIdleTimeoutMs": 3600000/);
});
test('bytes that the forwarder passes on count as life', { timeout: 30_000 }, async t => {
  const r = rig(t, { clock: true, proxyBase: 'http://127.0.0.1:9/llm' }), x = await r.send('runTurn', { choice: { connectionId: 'own', modelId: 'm' } });
  const { provider } = r.named('session/selectModel')[0]; assert.ok(r.bridge.llmTarget(provider), 'it goes through the forwarder');
  await r.pass(40, i => i % 4 || r.bridge.noteModelBytes(provider)); assert.equal(x.ended(), null); assert.deepEqual(r.named('session/cancel'), []);   // the end of a turn takes real time, its cancel comes at once
  await r.pass(21); assert.match((await x.done).message, /stopped answering/);
});
test('the fetch of the Harness waits an hour, not 300 seconds', async t => {
  const dir = mkdtempSync(join(tmpdir(), 'fetch-')), undici = join(dir, 'node_modules/undici'), program = process.argv[1], proxy = ['HTTP_PROXY', 'HTTPS_PROXY'].map(k => [k, process.env[k]]);
  t.after(() => { process.argv[1] = program; for (const [k, v] of proxy) if (v !== undefined) process.env[k] = v; rmSync(dir, { recursive: true, force: true }); });
  for (const [k] of proxy) delete process.env[k]; process.argv[1] = join(dir, 'bin.js');   // the plugin takes the undici of the program that loads it
  mkdirSync(undici, { recursive: true }); writeFileSync(join(undici, 'index.js'), 'exports.Agent = class { constructor(o) { this.o = o; } }; exports.setGlobalDispatcher = a => { globalThis.fetchLimits = a.o; };');
  await import('../server/agent/plugins/strata-fetch-limits.mjs');
  assert.deepEqual(globalThis.fetchLimits, { headersTimeout: 65 * MIN, bodyTimeout: 65 * MIN });
});

test('a summary that takes longer than the time for a start is not cut, and the long message is sent after it; Stop ends it', { timeout: 30_000 }, async t => {
  const server = createServer((req, res) => { req.resume(); res.end('{"input_tokens":6000}'); }); await new Promise(ok => server.listen(0, '127.0.0.1', ok)); t.after(() => { server.closeAllConnections(); server.close(); });
  let slow = wait(1500), summaries = 0;
  const on = { 'commands/execute': async ({ line }) => {
    if (line === '/strata-context') return { result: { kind: 'success', text: JSON.stringify({ tokens: 25_000, window: 32_768 }) } };
    if (line === '/compact') { summaries++; await slow; return { result: { kind: 'success', text: 'Compacted 12 messages.' } }; }
  } };
  const r = rig(t, { on, play: s => { s.say('Fine.'); s.end(); }, list: [local('a', { baseUrl: `http://127.0.0.1:${server.address().port}/v1` })], startTimeoutMs: 300, sessionReadyMs: 200, controlRpcMs: 200 });
  assert.equal((await (await r.send()).done).type, 'done');
  const x = await r.send('runTurn', { message: 'PASTED ' + 'a line of the log; '.repeat(400) }), end = await x.done;
  assert.equal(summaries, 1); assert.equal(end.type, 'done', end.message); assert.match(r.named('session/prompt').at(-1).content[0].text, /PASTED/);
  slow = new Promise(() => {}); const sent = r.named('session/prompt').length, stopped = r.bridge.runTurn({ chatId: 'c', message: 'PASTED ' + 'x y '.repeat(1000), workspacePath: '', mode: 'bypass', onFrame: () => {} }).catch(e => e);
  await until(() => summaries === 2, 'the second summary'); await r.bridge.stop('c'); await stopped; assert.equal(r.named('session/prompt').length, sent, 'nothing is sent after Stop');
});

test('one look at the engine that got no answer, or an engine that is loading, does not end a turn; an engine that is gone does', { timeout: 30_000 }, async t => {
  let live = { state: 'reading', prompt_read: 4096 };
  const r = rig(t, { clock: true, engineProgress: () => engineProgressMark(live && { metrics: { live } }, { loadingCounts: true }) }), x = await r.send();
  await r.pass(12); assert.equal(x.ended(), null, 'a slow part of the prompt');
  const seen = live; live = null; await r.pass(0.5); live = seen; await r.pass(2); const lives = why => assert.deepEqual([x.ended(), r.named('session/cancel')], [null, []], why); lives('the engine missed two looks');   // the end of a turn takes real time, its cancel comes at once
  live = null; t.mock.timers.tick(120 * MIN); await r.pass(0.25); live = seen; await r.pass(4); lives('the PC slept, and the engine was not awake at once');
  live = { state: 'unloaded' }; await r.pass(12); lives('the engine loads the model');
  live = null; await r.pass(3); assert.match((await x.done).message, /stopped answering/);
});

test('a model that is unloaded beside the working one: the running Harness still finds its own model', { timeout: 30_000 }, async t => {
  const r = rig(t, { proxyBase: 'http://127.0.0.1:9/llm', list: [local('a'), local('b')] }), x = await r.send('runTurn', { choice: { instanceId: 'b' } });
  const { provider } = r.named('session/selectModel')[0], address = local('b').baseUrl;
  assert.equal(r.bridge.llmTarget(provider), address);
  r.list.shift(); r.bridge.status(); assert.equal(r.bridge.llmTarget(provider), address, 'after a look at the state of the agent');
  r.list.unshift(local('c')); r.bridge.status(); assert.equal(r.bridge.llmTarget(provider), address, 'another model takes the free place');
  r.chat().say('Done.'); r.chat().end(); assert.equal((await x.done).type, 'done');
});

test('the stream of a helper that has reported is closed while the chat goes on, and opened again for its next task', { timeout: 30_000 }, async t => {
  const r = rig(t), x = await r.send(), helpers = [1, 2, 3].map(n => helper(r, n)); await wait(20); assert.equal(r.open.length, 3);
  for (const h of helpers) { h.s.say('Read.'); h.s.end(); } await wait(20);
  for (const h of helpers) h.report(); await wait(20); assert.deepEqual(r.open, []); assert.equal(x.ended(), null);
  helpers[0].again(); await wait(20); assert.deepEqual(r.open, [HELPER(1)]);
  helpers[0].s.end(); helpers[0].report(); await wait(20); assert.deepEqual(r.open, []);
  r.chat().say('All read.'); r.chat().end(); assert.equal((await x.done).type, 'done');
});

test('research whose search is refused after two pages writes its answer from them', { timeout: 30_000 }, async t => {
  let n = 0; const tool = (s, name, args, answer, isError = false) => { const callId = 'c' + ++n; s.emit('tool/call', { callId, name, arguments: JSON.stringify(args) }); s.emit('tool/result', { message: { toolCallId: callId, isError, content: [{ type: 'text', text: answer }] } }); };
  const pages = ['http://a.example/one', 'http://b.example/two'];
  const r = rig(t, { play: async (s, prompt) => {
    if (/Now write the final answer/.test(prompt)) { s.say(`## Summary\nHeat pumps need less power [1].\n## Sources\n1. One - ${pages[0]}\n2. Two - ${pages[1]}`); return s.end(); }
    for (const url of pages) tool(s, 'web_fetch', { url }, `Fetched ${url} (HTTP 200)\n\nHeat pumps need less power than boilers.`);
    for (let i = 0; i < 3; i++) tool(s, 'web_search', { query: 'heat ' + i }, 'Web search is limited right now. Try again in a minute.', true);
  } }), x = await r.send('researchCommand', { line: 'heat pumps' });
  assert.equal((await x.done).type, 'done'); assert.match(x.words(), /Heat pumps need less power \[1\]/);
  assert.deepEqual(x.frames.find(f => f.type === 'research')?.sources.map(s => s.opened !== false), [true, true]);
  assert.match(r.named('session/prompt').at(-1).content[0].text, /Search is limited now: use only the pages you opened/);
});
