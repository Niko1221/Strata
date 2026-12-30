// SOAK-APP 11-17 12:39: after a model reload three chats started a turn at once on a route the running Harness did not know; two of them got "Starting..." and
// "Reading your message..." and then no frame for 20 minutes while the Harness did the work. These tests drive the real bridge with a fake gateway (no Harness) and pin
// the safety net: (a) only items that belong to a turn show that it is alive, (b) a turn that never becomes live ends with a plain message, (c) a restart of the Harness
// waits for a chat that already holds the running one, (d) a stream opened on a closed gateway tells its owner.
import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdtempSync, mkdirSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { createAgentBridge } from '../server/agent/agent-bridge.mjs';
import { GatewayClient } from '../server/agent/gateway-client.mjs';
import { apply as originPlugin } from '../server/agent/plugins/strata-tool-origin.mjs';

const sleep = ms => new Promise(r => setTimeout(r, ms));
const instance = id => ({ id, label: 'S', baseUrl: 'http://127.0.0.1:9', modelId: `m-${id}`, context: 32768, slots: 2 });
const deferred = () => { let resolve; const promise = new Promise(r => { resolve = r; }); return { promise, resolve }; };

/** A bridge over fake runtimes: every start of the "Harness" is recorded, every stop too; a gateway that answers what the start of a turn asks. */
function rig(t, { instances, holdStart, hold = null, holdPrompt = null, ...options } = {}) {
  const dir = mkdtempSync(join(tmpdir(), 'strata-race-'));
  const ws = join(dir, 'ws'); mkdirSync(ws, { recursive: true });
  const current = { list: instances ?? [instance('i1')] };
  const starts = [], stops = [], sessions = new Map(), follows = [];
  let made = 0;
  const startRuntimeImpl = async profile => {
    const number = ++made;
    starts.push({ number, routes: profile.routes.map(r => r.modelId) });
    if (holdStart) await holdStart();
    const permissions = new Map();
    const gw = {
      closed: false,
      close() { gw.closed = true; },
      async rpc(method, args = {}) {
        if (method === 'session/create') { const id = `sess-${number}-${sessions.size + 1}`; sessions.set(id, number); return { sessionId: id }; }
        if (method === 'session/selectModel') { if (hold) await hold(args); return {}; }
        if (method === 'session/prompt' && holdPrompt) await holdPrompt(args);
        if (method === 'session/projections') return { values: { permissions: { currentValue: permissions.get(args.request?.sessionId) ?? null } } };
        if (method === 'commands/execute') {
          const m = /^\/permission (\S+)/.exec(args.line ?? '');
          if (m) { permissions.set(args.agentId, m[1]); return { result: { kind: 'success' } }; }
          return { result: { kind: 'error', text: 'unknown command' } };
        }
        return {};
      },
      openStream(endpoint, args, handlers) {
        const entry = { endpoint, args, handlers, closed: false, gw: number };
        if (endpoint === 'session/follow') { follows.push(entry); queueMicrotask(() => handlers.onItem?.({ type: 'snapshot', cursor: 0, records: [] })); }
        return { close: () => { entry.closed = true; } };
      },
    };
    return { hp: { running: true, pid: 1000 + number, stop: async () => { stops.push(number); } }, gw, profile, clientId: 'c', events: { close() {} } };
  };
  const bridge = createAgentBridge({ dataDir: dir, localInstances: () => current.list, connections: () => [], env: process.env, startRuntimeImpl, ...options });
  t.after(async () => { await bridge.close(); try { rmSync(dir, { recursive: true, force: true, maxRetries: 3 }); } catch { /* best effort */ } });
  const turn = (chatId, extra = {}) => {
    const frames = [];
    const done = bridge.runTurn({ chatId, message: 'hello', workspacePath: ws, mode: 'bypass', onFrame: f => frames.push(f), requestId: `req-${chatId}`, ...extra }).catch(e => ({ thrown: e }));
    return { frames, done, ended: () => frames.some(f => f.type === 'done' || f.type === 'error'), error: () => frames.find(f => f.type === 'error') };
  };
  /** An event of the session's own stream, as the Harness sends it (follow items go to the turn that follows the session). */
  const push = (sessionIndex, item) => follows[sessionIndex]?.handlers.onItem?.(item);
  return { bridge, current, starts, stops, follows, turn, push, ws };
}
const untilEnded = async (turn, ms) => { const t0 = Date.now(); while (!turn.ended() && Date.now() - t0 < ms) await sleep(50); return turn.ended(); };

test('(b) a turn whose own message never shows up in the session events ends with a plain message, also while the engine works for other chats', async t => {
  // the engine's progress changes all the time (it serves other chats), so neither the stall limit nor the engine grace may be what ends it
  let ticks = 0;
  const r = rig(t, { liveMs: 700, stallMs: 4000, stallToolMs: 4000, engineGraceMs: 600_000, engineProgress: () => ++ticks });
  const x = r.turn('chat-x');
  await sleep(1000);
  assert.equal(r.follows.length, 1, 'the turn follows its session');
  // events of the session that are not this turn's (an older turn, a replay) arrive while it waits
  for (let i = 1; i <= 5; i++) r.push(0, { type: 'event', event: { seq: i, type: 'step/start', data: {} } });
  assert.equal(await untilEnded(x, 4000), true, 'the turn ended instead of waiting for ever');
  const e = x.error();
  assert.ok(e, JSON.stringify(x.frames.map(f => f.type)));
  assert.match(e.message, /The assistant stopped answering for .*so I ended this turn\. Anything it already finished is kept\. Send your message again to go on\./);
});

test('(a) events that are not this turn\'s do not keep it alive: after the engine grace the stall limit ends it', async t => {
  let ticks = 0;
  const r = rig(t, { liveMs: 3_600_000, stallMs: 1200, stallToolMs: 1200, engineGraceMs: 500, engineProgress: () => ++ticks });
  const x = r.turn('chat-x');
  await sleep(300);
  let seq = 0;
  const noise = setInterval(() => r.push(0, { type: 'event', event: { seq: ++seq, type: 'step/start', data: {} } }), 100);
  t.after(() => clearInterval(noise));
  assert.equal(await untilEnded(x, 6000), true, 'dropped events kept the turn alive');
  clearInterval(noise);
  assert.match(x.error()?.message ?? '', /The assistant stopped answering/);
});

test('a turn that does become live (its own user message arrives) is not ended by the fuse', async t => {
  let ticks = 0;
  const r = rig(t, { liveMs: 600, stallMs: 4000, stallToolMs: 4000, engineGraceMs: 600_000, engineProgress: () => ++ticks });
  const x = r.turn('chat-x');
  await sleep(300);
  r.push(0, { type: 'event', event: { seq: 1, type: 'user/message', data: { source: { rpcId: 'req-chat-x' } } } });
  await sleep(1500);
  assert.equal(x.ended(), false, 'a live turn waits for the model');
  const stop = await r.bridge.stop('chat-x', { waitMs: 100 });
  assert.equal(stop.ended, 'unconfirmed', 'a cancel acknowledgement alone does not confirm the end');
});

test('an own command may be silent as long as the person allows it; another tool that says nothing is ended', async t => {
  const r = rig(t, { stallMs: 800, stallToolMs: 800, tools: () => ({ off: new Set(), search: { provider: 'builtin', key: '' }, servers: {}, hasCommandTools: true, toolFile: 'C:/tools.json' }) });
  const turns = ['mcp__strata-commands__full_suite', 'mcp__other__work'].map((name, i) => {
    const x = r.turn('chat-' + i);
    x.work = (async () => {
      while (!r.follows.some(f => JSON.stringify(f.args).includes(`-${i + 1}"`))) await sleep(20);
      r.push(i, { type: 'event', event: { seq: 1, type: 'user/message', data: { source: { rpcId: 'req-chat-' + i } } } });
      r.push(i, { type: 'event', event: { seq: 2, type: 'tool/call', time: Date.now(), data: { callId: 'c', name, arguments: '{}' } } });
    })();
    return x;
  });
  await Promise.all(turns.map(x => x.work));
  assert.equal(await untilEnded(turns[1], 5000), true); await sleep(600);
  assert.equal(turns[0].ended(), false, 'the own command goes on: ' + turns[0].error()?.message);
  assert.ok(turns[0].frames.some(f => f.type === 'agent-tool' && f.tool.state === 'running'), 'it is known to run');
});

test('(c) a restart of the Harness waits for a chat that already holds the running one, and goes on when that chat\'s turn has ended', async t => {
  const gate = deferred();
  let held = 0;
  const r = rig(t, { liveMs: 600, stallMs: 4000, stallToolMs: 4000, hold: async () => { if (++held === 1) await gate.promise; } });
  const x = r.turn('chat-x');                         // gets the first Harness, then waits in selectModel: it holds it without being a turn yet
  await sleep(300);
  assert.equal(r.starts.length, 1);
  r.current.list = [instance('i2')];                  // the model was reloaded: the route set changed
  const y = r.turn('chat-y');                         // needs a Harness that knows the new route
  await sleep(500);
  assert.deepEqual(r.stops, [], 'the Harness is not stopped under a chat that is starting on it');
  assert.equal(r.starts.length, 1);
  gate.resolve();                                      // x goes on, never becomes live, and ends by the fuse: then the restart may happen
  assert.equal(await untilEnded(x, 4000), true);
  await sleep(500);
  assert.deepEqual(r.stops, [1], 'the first Harness is stopped once nobody works on it');
  assert.equal(r.starts.length, 2, 'the second Harness knows the new route');
  assert.deepEqual(r.starts[1].routes, ['m-i2']);
  assert.equal(await untilEnded(y, 4000), true, 'the other chat\'s turn ran on the new Harness and ended too');
});

test('(d) a stream opened on a closed gateway tells its owner at once, and one closed before it opened does too', async () => {
  const gw = new GatewayClient({ baseUrl: 'http://127.0.0.1:9', token: 'x' });
  const first = [];
  const early = gw.openStream('session/follow', { request: {} }, { onError: e => first.push(e.code), onItem: () => first.push('item') });
  gw.close();                                          // closed while the stream was waiting for its socket
  await sleep(50);
  assert.deepEqual(first, ['gateway/closed'], 'a stream that never opened tells its owner when the client is closed');
  assert.equal(gw.closed, true);
  const second = [];
  gw.openStream('session/follow', { request: {} }, { onError: e => second.push(e.code), onItem: () => second.push('item') });
  await sleep(50);
  assert.deepEqual(second, ['gateway/closed'], 'a stream opened on a closed client tells its owner');
  early.close();
});

const event = (seq, type, data = {}) => ({ type: 'event', event: { seq, type, time: Date.now(), data } });
function live(r, chatId, index) {
  r.push(index, event(1, 'user/message', { source: { rpcId: `req-${chatId}` } }));
  r.push(index, event(2, 'turn/start'));
}

test('Stop frees the chat while model selection is still unanswered', async t => {
  const selecting = deferred();
  const r = rig(t, { hold: () => { selecting.resolve(); return new Promise(() => {}); } });
  const x = r.turn('start-stuck');
  await selecting.promise;
  assert.equal((await r.bridge.stop('start-stuck', { requestId: 'earlier' })).stopped, false);
  assert.equal((await r.bridge.stop('start-stuck')).ended, 'cancelled-before-start');
  assert.equal((await x.done).cancelled, true);
  assert.equal(x.frames.at(-1).type, 'done');
  assert.equal((await r.bridge.stop('start-stuck')).reason, 'no active turn');
});

test('one live writer, exact request attachment and promotion on disconnect', async t => {
  const ready = deferred();
  const r = rig(t, { holdPrompt: () => ready.resolve() });
  const controller = new AbortController();
  const run = r.turn('owner', { signal: controller.signal });
  await ready.promise;
  live(r, 'owner', 0);
  const first = [], second = [];
  const attach = (requestId, frames) => r.bridge.attach({ chatId: 'owner', requestId, onFrame: f => frames.push(f) });
  assert.equal(attach('wrong', first), null);
  assert.equal(r.bridge.turnOf('owner').attached, true);
  const attached = attach('req-owner', first);
  attach('req-owner', second);
  assert.equal(first[0].follower, true);
  assert.equal(second[0].follower, true);
  controller.abort();
  assert.equal((await run.done).detached, true);
  assert.deepEqual(first.at(-1), { type: 'turn-owner', requestId: 'req-owner' });
  assert.ok(!second.some(f => f.type === 'turn-owner'));
  assert.equal((await r.bridge.stop('owner', { requestId: 'wrong' })).stopped, false);
  const stale = { chatId: 'owner', text: 'old message', requestId: 'wrong' };
  await assert.rejects(r.bridge.steerMessage(stale), { code: 'turn-changed' });
  assert.throws(() => r.bridge.queueMessage(stale), { code: 'turn-changed' });
  r.push(0, event(3, 'turn/end', { reason: { kind: 'completed' } }));
  await attached.ended;
  assert.equal(first.at(-1).type, 'done');
  assert.equal(second.at(-1).type, 'done');
});

test('plain Chat interlude only reaches the matching Harness session once', async t => {
  const prompts = [];
  const r = rig(t, { holdPrompt: ({ request }) => { prompts.push(request.content[0].text); } });
  const plain = [{ id: 'm1', role: 'user', content: 'Use fixture ORANGE-42' }, { id: 'm2', role: 'assistant', content: 'Confirmed' }];
  for (let i = 0; i < 3; i++) {
    const requestId = 'step' + i;
    const x = r.turn('history', {
      requestId,
      history: i ? [{ role: 'user', content: 'prior request' }, ...plain] : [],
      historySinceAgent: i ? plain : [],
    });
    for (let n = 0; n < 100 && prompts.length <= i; n++) await sleep(20);
    assert.equal(prompts.length, i + 1);
    const pos = r.follows.length - 1;
    r.push(pos, event(3 * i + 1, 'user/message', { source: { rpcId: requestId } }));
    r.push(pos, event(3 * i + 2, 'assistant/message', { message: { content: [{ type: 'text', text: 'reply' }] } }));
    r.push(pos, event(3 * i + 3, 'turn/end', { reason: { kind: 'completed' } }));
    await x.done;
  }
  assert.match(prompts[1], /ORANGE-42/);
  assert.doesNotMatch(prompts[1], /prior request/);
  assert.equal(prompts[2], 'hello');
});

test('Strata MCP binds parallel tools to the executing agent, call and event sequence', async t => {
  const prompts = [];
  const r = rig(t, { holdPrompt: ({ request }) => { prompts.push(request); } });
  const read = id => [{ role: 'assistant', content: id + ' HTML' }];
  const turns = [];
  for (const id of ['A', 'B']) {
    turns.push(r.turn(id, { workspacePath: join(r.ws, id), history: read(id) }));
    for (let n = 0; n < 100 && prompts.length < turns.length; n++) await sleep(20);
    assert.equal(prompts.length, turns.length);
    live(r, id, turns.length - 1);
  }
  let dispatch;
  originPlugin({ on: (hook, f) => { assert.equal(hook, 'tools/execute'); dispatch = f; } });
  const name = 'mcp__strata-visual-browser__browser_open';
  const callId = 'same';
  const item = event(3, 'tool/call', { name, callId, arguments: '{"url":"current_html"}' });
  const sessionId = r.bridge.sessionOf('A');
  const spoof = { sessionId: r.bridge.sessionOf('B'), callId, seq: 3 };
  const args = { url: 'current_html', __strataOrigin: spoof };
  const exec = { name, callId, arguments: args, agent: { session: { id: sessionId, log: [item.event] } } };
  let stamped;
  await dispatch(exec, async () => { stamped = exec.arguments.__strataOrigin; });
  assert.deepEqual(stamped, { sessionId, callId, seq: 3 });
  assert.equal(exec.arguments, args, 'restores model arguments after dispatch');
  r.push(1, item);
  const early = r.bridge.claimTool(stamped, name);
  r.push(0, item);
  const claimed = await early;
  assert.equal(claimed.sessionId, 'A');
  assert.deepEqual(claimed.history, read('A'));
  assert.equal(claimed.workspacePath, join(r.ws, 'A'));
  assert.equal(await r.bridge.claimTool(stamped, name), null, 'cannot replay');
  assert.equal(await r.bridge.claimTool({ ...spoof, seq: 1 }, name), null, 'previous turn');
  assert.equal(await r.bridge.claimTool(spoof, 'mcp__strata-memory__memory_list'), null, 'wrong tool');
  assert.equal((await r.bridge.claimTool(spoof, name)).sessionId, 'B');
  assert.equal(await r.bridge.claimTool(undefined, name), null);
  for (let i = 0; i < 2; i++) {
    r.push(i, event(4, 'tool/result', { message: { toolCallId: callId, content: [] } }));
    r.push(i, event(5, 'turn/end', { reason: { kind: 'completed' } }));
  }
  await Promise.all(turns.map(x => x.done));
});

test('a prompt with no receipt cannot leave the chat marked busy', async t => {
  const r = rig(t, { holdPrompt: () => new Promise(() => {}), controlRpcMs: 150 });
  const x = r.turn('prompt-stuck');
  assert.ok(await untilEnded(x, 2000));
  assert.match(x.error()?.message, /could not confirm whether it received your message/);
  await x.done;
  assert.equal(r.bridge.sessionOf('prompt-stuck'), null);
  assert.equal((await r.bridge.stop('prompt-stuck')).reason, 'no active turn');
});

test('Stop without turn/end closes the stream and retires the affected session', async t => {
  const r = rig(t);
  const x = r.turn('cancel-stuck');
  await sleep(100);
  live(r, 'cancel-stuck', 0);
  const result = await r.bridge.stop('cancel-stuck', { waitMs: 100 });
  assert.equal(result.ended, 'unconfirmed');
  assert.match(x.error()?.message, /did not confirm/);
  await x.done;
  assert.equal(r.bridge.sessionOf('cancel-stuck'), null);
});

test('helper EOF and an unconfirmed helper Stop both release the waiting parent', async t => {
  const r = rig(t, { helperStopMs: 150, stallMs: 5000 });
  for (const end of ['eof', 'stop']) {
    const parent = r.follows.length, child = parent + 1;
    const x = r.turn(end);
    await sleep(100);
    live(r, end, parent);
    r.push(parent, event(3, 'subagent/catalog', { childId: end + '-helper', label: 'Helper' }));
    r.push(parent, event(4, 'turn/end', { reason: { kind: 'completed' } }));
    await sleep(10);
    const caughtUp = [];
    const page = new AbortController();
    assert.ok(r.bridge.attach({ chatId: end, signal: page.signal, onFrame: frame => caughtUp.push(frame) }));
    assert.equal(caughtUp.find(f => f.type === 'agent')?.agent.status, 'queued');
    page.abort();
    if (end === 'eof') r.follows[child].handlers.onEnd();
    else await assert.rejects(r.bridge.stopHelper({ chatId: end, helperId: end + '-helper' }), { code: 'helper-unconfirmed' });
    assert.ok(await untilEnded(x, 2500));
    await x.done;
    assert.equal(x.frames.filter(f => f.type === 'agent').at(-1)?.agent.status, 'failed');
    assert.equal(x.frames.at(-1).type, 'done');
  }
});

test('an ordinary turn recovers committed text when every live chunk was lost', async t => {
  const r = rig(t);
  const x = r.turn('committed');
  await sleep(100);
  r.push(0, event(1, 'assistant/message', { message: { content: [{ type: 'text', text: 'Old' }] } }));
  r.push(0, event(2, 'user/message', { source: { rpcId: 'req-committed' } }));
  const answer = event(3, 'assistant/message', { message: { content: [{ type: 'text', text: 'Recovered answer.' }] } });
  r.push(0, answer);
  r.push(0, answer);  // A reconnect can replay the same durable event.
  r.push(0, event(4, 'turn/end', { reason: { kind: 'completed' } }));
  assert.ok(await untilEnded(x, 2000));
  await x.done;
  assert.deepEqual(x.frames.filter(f => f.type === 'delta').map(f => f.text), ['Recovered answer.']);
});

test('closing after a cancelled cold start reaps the late Harness process', async t => {
  const started = deferred(), release = deferred();
  const r = rig(t, { holdStart() { started.resolve(); return release.promise; } });
  const first = r.turn('first');
  await started.promise;
  const stopped = await r.bridge.stop('first', { requestId: 'req-first' });
  assert.equal(stopped.stopped, true);
  await first.done;
  const closing = r.bridge.close();
  release.resolve();
  await closing;
  assert.deepEqual(r.stops, [1]);
});

test('a pending vision probe cannot take attachments after Stop or displace another request', async t => {
  const { bridge } = rig(t);
  const pending = bridge.reserveRequest('probe', 'first');
  assert.equal(bridge.turnOf('probe').state, 'reserved');
  assert.throws(() => bridge.reserveRequest('probe', 'second'), { code: 'turn-active' });
  assert.equal((await bridge.stop('probe', { requestId: 'stale' })).stopped, false);
  assert.equal((await bridge.stop('probe', { requestId: 'first' })).stopped, true);
  const second = bridge.reserveRequest('probe', 'second');
  assert.equal(pending.proceed(), false);
  pending.finishCommand('interrupted');
  assert.equal(bridge.requestReceipt('probe', 'first').state, 'cancelled');
  assert.equal(bridge.turnOf('probe').requestId, 'second');
  assert.equal(second.proceed(), true);
  second.finishCommand('completed');
  assert.equal(bridge.isRunning('probe'), false);
});

test('a reload during a cold launch follows the original request, including its terminal receipt', async t => {
  const started = deferred(), release = deferred(), sent = deferred(), prompts = [];
  const r = rig(t, {
    holdStart() { started.resolve(); return release.promise; },
    holdPrompt({ request }) { prompts.push(request.requestId); sent.resolve(); },
  });
  const page = new AbortController();
  const admission = r.bridge.reserveRequest('cold', 'req-cold', page.signal);
  const frames = [];
  const attached = r.bridge.attach({ chatId: 'cold', requestId: 'req-cold', onFrame: f => frames.push(f) });
  assert.ok(attached?.live);
  assert.ok(admission.proceed());
  const x = r.turn('cold', { signal: page.signal, admission });
  await started.promise;
  assert.equal(r.bridge.turnOf('cold').state, 'reserved');
  page.abort();
  assert.equal(r.bridge.attach({ chatId: 'cold', requestId: 'other', onFrame: f => frames.push(f) }), null);
  release.resolve();
  await sent.promise;
  assert.equal(r.bridge.turnOf('cold').state, 'submitted');
  assert.equal((await x.done).detached, true);
  assert.equal(r.bridge.turnOf('cold').state, 'accepted');
  live(r, 'cold', 0);
  assert.equal(r.bridge.turnOf('cold').state, 'running');
  r.push(0, event(3, 'assistant/message', { message: { content: [{ type: 'text', text: 'Once' }] } }));
  r.push(0, event(4, 'turn/end', { reason: { kind: 'completed' } }));
  await attached.ended;
  assert.equal(frames[0].follower, false);
  assert.deepEqual(frames.filter(f => f.type === 'delta').map(f => f.text), ['Once']);
  assert.equal(frames.at(-1).type, 'done');
  assert.equal(r.bridge.requestReceipt('cold', 'req-cold').state, 'completed');
  assert.equal((await r.turn('cold').done).thrown.code, 'request-duplicate');
  assert.deepEqual(prompts, ['req-cold']);
});

test('a helper created outside the initial history page is still followed, including on Stop', async t => {
  const sent = deferred();
  const r = rig(t, { holdPrompt() { sent.resolve(); } });
  const x = r.turn('catalog');
  await sent.promise;
  const catalog = [{ id: 'existing', mode: 'continuable', label: 'Old helper' }];
  r.push(0, { type: 'snapshot', cursor: 0, records: [], projections: { values: { subagentCatalog: catalog } } });
  live(r, 'catalog', 0);
  r.push(0, event(3, 'tool/call', { name: 'send_message', callId: 't', arguments: '{"agent_id":"existing"}' }));
  r.push(0, event(4, 'tool/result', { message: { toolCallId: 't', content: [] } }));
  assert.equal(r.follows[1]?.args.request.address.childSessionId, 'existing');
  const result = r.bridge.stop('catalog', { waitMs: 2000 });
  assert.equal(r.bridge.turnOf('catalog').state, 'stopping');
  r.push(0, event(5, 'turn/end', { reason: { kind: 'aborted' } }));
  r.follows[1].handlers.onEnd();
  assert.equal((await result).ended, 'unconfirmed');
  assert.equal(r.bridge.sessionOf('catalog'), null);
  assert.equal(r.bridge.requestReceipt('catalog', 'req-catalog').state, 'interrupted');
  await x.done;
});
