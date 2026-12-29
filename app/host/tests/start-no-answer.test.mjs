// A call of the start that gets no answer says nothing about the model. Seen on a busy Linux PC: "The coding assistant could not use S. Pick the
// model again and retry." for a call that was only cut short. A stopped start reads as stopped, a time limit as "did not answer in time",
// a real no of the Harness about the model keeps its sentence. The Harness here is a script that answers late, never or with a no.
import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdirSync, mkdtempSync, readFileSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { createAgentBridge } from '../server/agent/agent-bridge.mjs';
import { GatewayError } from '../server/agent/gateway-client.mjs';

const LATE = 'The assistant did not answer in time. Try again in a moment.', NOT_UP = 'The assistant could not start. Try again in a moment.';
const never = () => new Promise(() => {});

/** The bridge over a scripted Harness. `on[method]` takes the place of the answer to that call. */
function rig(t, on, options = {}) {
  const dir = mkdtempSync(join(tmpdir(), 'strata-no-answer-')), ws = join(dir, 'ws'), logs = [], started = [];
  mkdirSync(ws);
  let mode = null, made = 0;
  const answers = {
    'session/create': () => ({ sessionId: 'sess-' + ++made }),
    'session/projections': () => ({ values: { permissions: { currentValue: mode } } }),
    'commands/execute': ({ line }) => { if (line === '/strata-gate') return { result: { kind: 'success', text: 'strata-gate active' } }; mode = line.split(' ')[1]; return { result: { kind: 'success' } }; },
  };
  const gw = {
    closed: false, close() {}, rpc: async (method, args) => (on[method] ?? answers[method] ?? (() => ({})))(args),
    openStream: (endpoint, args, h) => { if (endpoint === 'session/follow') queueMicrotask(() => h.onItem?.({ type: 'snapshot', cursor: 0, records: [] })); return { close() {} }; },
  };
  const bridge = createAgentBridge({
    dataDir: dir, connections: () => [], env: process.env, controlRpcMs: 150, log: line => logs.push(line), ...options,
    localInstances: () => [{ id: 'i1', label: 'S', baseUrl: 'http://127.0.0.1:9', modelId: 'm', context: 32768, slots: 1 }],
    startRuntimeImpl: async profile => { const hp = { running: true, pid: 1, stop: async () => { hp.running = false; } }; started.push(hp); return { hp, gw: { ...gw, connect: on.connect }, profile, clientId: 'c', events: { close() {} } }; },
  });
  t.after(async () => { await bridge.close(); rmSync(dir, { recursive: true, force: true, maxRetries: 3 }); });
  const frames = [], send = (extra = {}) => bridge.runTurn({ chatId: 'a', message: 'hello', workspacePath: ws, mode: 'bypass', requestId: 'r1', onFrame: f => frames.push(f), ...extra }).catch(e => ({ thrown: e }));
  return { bridge, frames, logs, send, started };
}

for (const [where, method, extra] of [['the session is made', 'session/create'], ['the model is set', 'session/selectModel'], ['the mode is read', 'session/projections'], ['the approval gate is checked', 'commands/execute', { mode: 'manual' }]]) {
  test(`no answer in time while ${where}: said as that, and nobody is sent to pick a model or to reopen the app`, async t => {
    const r = rig(t, { [method]: never }), { thrown } = await r.send(extra);
    assert.equal(thrown?.message, LATE); assert.equal(thrown.code, 'agent-unreachable');
    assert.match(thrown.details, /timeout/); assert.match(r.logs.join('\n'), /did not answer|model was not set/, 'the reason is in the log');
  });

  test(`Stop while ${where} is a stop, not a failure`, async t => {
    let asked; const waiting = new Promise(ok => { asked = ok; });
    const r = rig(t, { [method]: () => { asked(); return never(); } }, { controlRpcMs: 15_000 }), run = r.send(extra);
    await waiting; assert.equal((await r.bridge.stop('a')).ended, 'cancelled-before-start');
    assert.deepEqual(await run, { cancelled: true });
    assert.deepEqual(r.frames.filter(f => ['error', 'done'].includes(f.type)).map(f => [f.type, f.finishReason, f.cancelled]), [['done', 'aborted', true]]);
    assert.doesNotMatch(r.logs.join('\n'), /did not answer|not set/);
  });
}

test('a Harness that lives but does not answer: three calls one after the other, then one question whether it is there; it is ended and the next message gets a new one', async t => {
  const until = (signal, ms = 5000) => new Promise((ok, no) => { signal?.addEventListener('abort', () => no(signal.reason)); setTimeout(no, ms, new Error('late')).unref(); }), run = async (on, n = 3) => { const r = rig(t, on), all = []; for (let i = 0; i < n; i++) all.push((await r.send({ requestId: 'r' + i })).thrown?.message); await new Promise(ok => setTimeout(ok, 400)); return { ...r, all }; };
  let dead = true; const asks = []; const r = await run({ 'session/create': () => (dead ? never() : { sessionId: 's' }), connect: ({ signal }) => { asks.push(1); return until(signal); } }); assert.deepEqual([r.all, asks.length, r.started.map(h => h.running)], [[LATE, LATE, LATE], 1, [false]]); assert.match(r.logs.join('\n'), /does not answer any more/); dead = false; void r.send({ requestId: 'new' }); for (let i = 0; r.started.length < 2; i++) { assert.ok(i < 200, 'a new one starts'); await new Promise(ok => setTimeout(ok, 10)); }
  assert.deepEqual((await run({ 'session/create': never, connect: async () => {} })).started.map(h => h.running), [true], 'it is there: only this call hangs'); assert.deepEqual((await run({ 'session/create': never, connect: async () => { throw new GatewayError('refused'); } })).started.map(h => h.running), [true], 'a no is an answer'); assert.deepEqual((await run({ 'session/create': never, connect: ({ signal }) => until(signal) }, 2)).started.map(h => h.running), [true], 'two are not enough');
  let n = 0; assert.deepEqual((await run({ 'session/create': () => { if (++n === 2) throw new Error('no'); return never(); }, connect: ({ signal }) => until(signal) }, 4)).started.map(h => h.running), [true], 'an answer in between, also a no, starts the count anew');
});

test('only a no about the model sends the person to the model menu', async t => {
  const says = async (message, code) => (await rig(t, { 'session/selectModel': () => { throw code ? new GatewayError('session/selectModel: ' + message, { code }) : Object.assign(new Error(message), { name: 'AbortError' }); } }).send()).thrown.message;
  assert.equal(await says('Select an available model before sending a message.', 'session/model-unavailable'), 'The coding assistant could not use S. Pick the model again and retry.');
  assert.equal(await says('This operation was aborted'), LATE);
  assert.equal(await says('This operation was aborted', 'session/model-unavailable'), LATE, 'cut short inside the Harness');
  assert.equal(await says('resume failed for session "x": AbortError: This operation was aborted', 'gateway/internal'), LATE);
  assert.equal(await says('resume failed for session "x": Error: EIO', 'gateway/internal'), NOT_UP);
});

test('the sentence is there in every language', () => {
  for (const lang of ['en', 'zh', 'ja', 'de', 'es', 'ru', 'pt', 'ko', 'fr', 'he']) {
    const words = JSON.parse(readFileSync(new URL(`../src/locales/${lang}.json`, import.meta.url), 'utf8')); assert.ok(words.s7340b, lang); if (lang === 'en') assert.equal(words.s7340b, LATE);
  }
});
