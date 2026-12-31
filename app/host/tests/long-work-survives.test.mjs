// Long work is not ended, paused or restarted by the app itself, and a goal keeps its words and its chat. The real bridge over a made-up Harness, and the counting parts called directly.
import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdirSync, mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { createAgentBridge } from '../server/agent/agent-bridge.mjs';
import { buildProfile, setCompactionChoice } from '../server/agent/profile.mjs';
import { friendlyFailure } from '../server/agent/events.mjs';
import { ProgressGuard } from '../server/agent/progress-guard.mjs';
import { GoalGuard } from '../server/agent/turn-guard.mjs';
import { workingBrief } from '../server/agent/plugins/strata-working-memory.mjs';
import { carriedFacts } from '../server/agent/plugins/strata-compaction.mjs';

const wait = ms => new Promise(r => setTimeout(r, ms));
const until = async (fn, what, ms = 10_000) => { for (const end = Date.now() + ms; Date.now() < end; await wait(10)) if (fn()) return; assert.fail('waited too long: ' + what); };
const model = id => ({ id, label: id, baseUrl: 'http://127.0.0.1:9', modelId: 'm-' + id, context: 32768, slots: 2 });
const text = t => ({ message: { role: 'assistant', content: [{ type: 'text', text: t }] } });

/** `r.emit(session, type, data)` is an event of the Harness; `r.sent` holds the prompts it was given; `r.starts` counts how often it was started. */
function rig(t, options = {}) {
  const dir = mkdtempSync(join(tmpdir(), 'long-')), ws = join(dir, 'ws'), follows = new Map(), modes = new Map(), seqs = new Map(); mkdirSync(ws);
  const r = { models: [model('one')], calls: [], sent: [], starts: 0, goal: null };
  const gw = {
    close() {},
    openStream(endpoint, args, on) {
      const at = args.request?.address ?? args.request ?? {}, id = at.childSessionId ?? at.sessionId;
      if (endpoint === 'session/follow') follows.set(id, on);
      queueMicrotask(() => on.onItem(endpoint === 'job/list' ? { type: 'rows', jobs: [] } : { type: 'snapshot', cursor: 0, records: [] }));
      return { close() {} };
    },
    async rpc(method, args = {}) {
      const q = args.request ?? {}; r.calls.push(method);
      if (method === 'session/create') return { sessionId: q.sessionId };
      if (method === 'session/projections') return { values: { permissions: { currentValue: modes.get(q.sessionId) ?? null } } };
      if (method === 'commands/execute') { modes.set(args.agentId, /^\/permission (\S+)/.exec(args.line)?.[1] ?? modes.get(args.agentId)); return { result: { kind: 'success' } }; }
      if (method === 'session/prompt') r.sent.push(q);
      if (method === 'goals/create') r.goal = { of: args.agentId, id: 'goal-1', revision: 1, phase: 'active', activation: 'armed', objective: q.objective, roundsStarted: 0, maxGoalRounds: 256 };
      if (method === 'goals/pause') r.goal = { ...r.goal, phase: 'paused', activation: 'disarmed' };
      if (method === 'goals/resume') r.goal = { ...r.goal, phase: 'active', activation: 'armed' };
      if (method === 'goals/complete') r.goal = { ...r.goal, phase: 'complete', activation: 'disarmed' };
      if (method === 'goals/clear') r.goal = null;
      if (method === 'goals/edit') r.goal = { ...r.goal, ...q, revision: r.goal.revision + 1 };
      if (method === 'session/cancel') r.emit(q.sessionId, 'turn/end', { reason: { kind: 'aborted' } });
      return !method.startsWith('goals/') ? {} : r.goal?.of === args.agentId ? r.goal : null;   // a goal belongs to its session
    },
  };
  r.emit = (id, type, data = {}) => { const seq = (seqs.get(id) ?? 0) + 1; seqs.set(id, seq); follows.get(id).onItem({ type: 'event', event: { seq, time: Date.now(), type, data } }); };
  r.follows = id => follows.has(id);
  r.lose = id => follows.get(id).onEnd();   // the Harness is gone
  r.bridge = createAgentBridge({ dataDir: dir, localInstances: () => r.models, connections: () => [], env: process.env, ...options,
    startRuntimeImpl: async profile => { r.starts++; return { hp: { running: true, pid: 1, stop: async () => {} }, gw, profile, clientId: 'c', events: { close() {} } }; } });
  t.after(async () => { await r.bridge.close(); rmSync(dir, { recursive: true, force: true, maxRetries: 3 }); });
  r.ws = ws; const base = chatId => ({ chatId, workspacePath: ws, mode: 'bypass' });
  /** One message; `begin` also records it in the session, as the Harness does when the model gets it. */
  r.say = async (chatId, { begin = true, ...more } = {}) => {
    const n = r.sent.length, frames = [], done = r.bridge.runTurn({ ...base(chatId), message: 'hello', ...more, onFrame: f => frames.push(f) }).then(() => frames.at(-1), e => ({ type: 'thrown', message: e.message }));
    await Promise.race([until(() => r.sent.length > n, 'the prompt'), done]);
    const x = { frames, done, session: r.sent.at(-1)?.sessionId, source: { kind: 'user', rpcId: r.sent.at(-1)?.requestId } };
    if (begin) { r.emit(x.session, 'turn/start'); r.emit(x.session, 'user/message', { source: x.source }); r.emit(x.session, 'step/start'); }
    return x;
  };
  r.goalRun = async (chatId, more = {}) => {
    const frames = [], done = r.bridge.goalCommand({ ...base(chatId), line: 'Make the page', ...more, onFrame: f => frames.push(f) });
    await until(() => r.goal?.phase === 'active', 'the goal starts'); await wait(30); return { frames, done, session: r.bridge.sessionOf(chatId) };
  };
  /** A round of the goal in which the model calls the goal over; its closing words are still to come. */
  r.calledOver = async (x, phase = 'complete') => {
    r.emit(x.session, 'turn/start'); r.emit(x.session, 'user/message', { source: { kind: 'goal', round: 1 } }); await wait(20); r.emit(x.session, 'step/start'); r.emit(x.session, 'tool/call', call('u', 'update_goal', { action: phase }));
    r.goal = { ...r.goal, phase, activation: 'disarmed', ...(phase === 'blocked' && { blockedReason: { message: 'no key' } }) }; r.emit(x.session, 'tool/result', { message: { toolCallId: 'u', content: [{ type: 'text', text: '{}' }] } });
  };
  /** The next goals/get waits until the function that comes back is called, then it gives the answer of the moment it was asked. */
  r.holdGet = () => { const { gw } = r.bridge._debug().rt, { rpc } = gw; let free; const gate = new Promise(ok => { free = ok; }); r.held = false;
    gw.rpc = async (method, args) => { const answer = await rpc(method, args); if (method === 'goals/get' && !r.held) { r.held = true; await gate; } return answer; }; return free; };
  /** The last words and the end of the turn. */
  r.end = async x => { r.emit(x.session, 'step/start'); r.emit(x.session, 'assistant/message', text('All done.')); r.emit(x.session, 'step/end'); r.emit(x.session, 'turn/end', { reason: { kind: 'completed' } }); return x.done; };
  r.lives = (x, why) => { assert.deepEqual(x.frames.filter(f => f.type === 'error' || f.type === 'done').map(f => f.message ?? f.type), [], why); assert.ok(!r.calls.includes('session/cancel'), why); };
  return r;
}
const call = (id, name, args = {}) => ({ callId: id, name, arguments: JSON.stringify(args) });

// -- the clock that ends a silent turn ------------------------------------------------------------------------
test('a short message whose turn begins with a slow summary is answered in the same session', async t => {
  const r = rig(t, { liveMs: 600, stallMs: 2000 }), x = await r.say('a', { begin: false }), message = { source: x.source };
  // The order of dsh-agent-loop: the message waits, the turn opens and takes it, the summary is written, and only then the message is recorded.
  r.emit(x.session, 'agent/inbox/spliced', { target: 'next-turn', start: 0, removedCount: 0, inserted: [message] }); r.emit(x.session, 'turn/start');
  r.emit(x.session, 'agent/inbox/spliced', { target: 'next-turn', start: 0, removedCount: 1, inserted: [] }); r.emit(x.session, 'compaction/start', { compactionId: 'c', turn: 1 });
  await wait(2900); r.lives(x, 'a summary is work');
  r.emit(x.session, 'compaction/end', { compactionId: 'c', turn: 1 }); r.emit(x.session, 'user/message', message);
  assert.equal((await r.end(x)).type, 'done'); assert.equal(r.bridge.sessionOf('a'), x.session);
});

test('a helper runs a silent command for longer than the limit of a silent model: its chat waits', async t => {
  const r = rig(t, { stallMs: 1000, stallToolMs: 60_000 }), x = await r.say('a'), c = x.session;
  r.emit(c, 'tool/call', call('s1', 'subagent', { description: 'Tests', prompt: 'run them' })); r.emit(c, 'subagent/catalog', { childId: 'kid', mode: 'one-shot', label: 'Tests' });
  r.emit(c, 'tool/result', { message: { toolCallId: 's1', content: [{ type: 'text', text: 'started subagent kid' }] } }); r.emit(c, 'step/end'); r.emit(c, 'turn/end', { reason: { kind: 'completed' } });
  await until(() => r.follows('kid'), 'the helper is followed');
  r.emit('kid', 'turn/start'); r.emit('kid', 'step/start'); r.emit('kid', 'tool/call', call('t1', 'pwsh', { command: 'npm test' }));
  await wait(2200); r.lives(x, 'the command of the helper is work');
});

test('a tool server that may take 50 minutes is waited for that long; a call without such a time ends at the limit', async t => {
  const servers = { render: { command: process.execPath, args: ['x.mjs'], timeoutSec: 3000 } };
  const r = rig(t, { stallMs: 800, stallToolMs: 1000, tools: () => ({ off: new Set(), search: { provider: 'builtin', key: '' }, servers, blockedFolders: [] }) });
  const long = await r.say('a'); r.emit(long.session, 'tool/call', call('t', 'mcp__render__film')); await wait(2200); r.lives(long, 'within its own time');
  const other = await r.say('b'); r.emit(other.session, 'tool/call', call('t', 'pwsh', { command: 'x' })); assert.match((await other.done).message, /stopped answering/);
});

test('a finished step that a running command holds open, and a message that waits behind other work of its session, are no silence', async t => {
  const r = rig(t, { liveMs: 600, stallMs: 800, stallToolMs: 60_000 }), x = await r.say('a');
  r.emit(x.session, 'tool/call', call('b1', 'pwsh', { command: 'npm run build', run_in_background: true })); r.emit(x.session, 'job/registered', { jobId: 'pwsh-1', label: 'npm run build', toolCall: { callId: 'b1' } });
  r.emit(x.session, 'tool/result', { message: { toolCallId: 'b1', content: [{ type: 'text', text: 'started job pwsh-1' }] } }); r.emit(x.session, 'step/end');
  const y = await r.say('b', { begin: false }); r.emit(y.session, 'agent/inbox/spliced', { target: 'next-turn', start: 0, removedCount: 0, inserted: [{ source: y.source }] });
  await wait(2200); r.lives(x, 'the command holds the step'); r.lives(y, 'the message waits');
});

test('the PC wakes and an event comes before the look of the clock: a model that is silent from then on is ended at its limit, not after the length of the sleep', async t => {
  const real = Date.now, guard = new ProgressGuard(); let slept = 0; Date.now = () => real() + slept; t.after(() => { Date.now = real; });
  const r = rig(t, { stallMs: 1000, stallToolMs: 60_000 }), x = await r.say('a'); r.emit(x.session, 'assistant/message', text('One.'));
  slept = 7_200_000; r.emit(x.session, 'assistant/message', text('Two.')); const end = await Promise.race([x.done, wait(6000)]); assert.match(end?.message ?? 'still working', /stopped answering/);
  guard.mayWait('job'); guard.slept(slept); assert.ok(guard.waits.get('job').since <= Date.now(), 'the wait for a command');
});

test('a silent model is counted also when its timeout names no time, and is said in plain words', () => {
  const guard = new ProgressGuard(), silent = message => guard.observe({ type: 'llm/retry', data: { failure: { code: 'TIMEOUT', message } } });
  assert.deepEqual(Array.from({ length: 3 }, () => silent('stream idle timeout')), [null, null, 'silent-model']);
  assert.match(friendlyFailure({ code: 'TIMEOUT', message: 'pi-ai stream idle timeout after 300000ms' }), /took the request but did not answer/);
});

// -- the runtime stays when the list of models changes ---------------------------------------------------------
test('a second model is loaded while a chat works: another chat is answered at once by the same Harness', async t => {
  const r = rig(t, { restartWaitMs: 1500 }), a = await r.say('a', { choice: { instanceId: 'one' } });
  r.models = [...r.models, model('two')];
  const b = await r.say('b', { choice: { instanceId: 'one' } }); const end = await r.end(b); assert.equal(end.type, 'done', end.message); assert.equal(r.starts, 1);
  assert.equal((await r.end(a)).type, 'done');
});

test('the Tools settings change while a chat works for long: a task and a step of a Time-skip wait for it, nobody is there to send them again; a message has its own limit', async t => {
  const off = new Set(), r = rig(t, { restartWaitMs: 500, startTimeoutMs: 400, sessionReadyMs: 400, controlRpcMs: 400, tools: () => ({ off, search: { provider: 'builtin', key: '' }, servers: {}, blockedFolders: [] }) }), a = await r.say('a');
  off.add('fetch'); const ends = [], say = id => r.say(id, { begin: false }).then(x => x.done).then(f => { ends.push([id, f?.message]); return f.message; }); for (const id of ['task:1', 'ts:1:A']) void say(id);
  const t0 = Date.now(); assert.match(await say('b'), /new Tools settings are not in use yet/); assert.ok(Date.now() - t0 < 1100, 'after ' + (Date.now() - t0));
  await wait(1500); assert.deepEqual([ends.length, r.sent.length, r.starts], [1, 1, 1], ends.join()); await r.end(a);
  await until(() => r.sent.length === 3, 'both begin'); assert.equal(r.starts, 2, 'with one new Harness');
});

test('models that come and go do not change what decides about a restart; the setting for summaries does', t => {
  const connection = (...models) => [{ id: 'c', name: 'c', protocol: 'openai-chat', baseUrl: 'http://127.0.0.1:9/v1', kind: 'custom', models }], x1 = { id: 'x1', contextMax: 65536 };
  const of = (local, models) => buildProfile({ local, connections: connection(...models) }).toolsSignature, now = of([model('one')], [x1]);
  assert.equal(of([model('one'), model('two')], [x1]), now, 'a second local model');
  assert.equal(of([model('one')], [x1, { id: 'x2', contextMax: 200_000 }]), now, 'a model more on the connection');
  assert.equal(of([model('one')], [{ ...x1, contextMax: 32768 }]), now, 'a window that was learned');
  t.after(() => setCompactionChoice({})); setCompactionChoice({ thresholdRatio: 0.6 });
  assert.notEqual(of([model('one')], [x1]), now, 'the setting reaches the next message');
});

test('a model server that is away for three minutes, or refuses for a minute, does not end the turn: every route asks that long', () => {
  const profile = buildProfile({ local: [model('one')], proxyBase: 'http://127.0.0.1:9/shape', connections: ['openai-chat', 'openai-responses', 'anthropic'].map(protocol => ({ id: protocol, name: protocol, protocol, baseUrl: 'http://127.0.0.1:9/v1', models: [{ id: 'x', contextMax: 65536 }] })) });
  const policies = []; JSON.parse(profile.patch.replace(/^#.*\n/, '').replace(/!!js [\w.]+/g, '""'), (key, value) => { if (key === 'providers') for (const p of Object.values(value)) if (p?.models) policies.push(p.retryPolicy); return value; });
  assert.ok(policies.length >= 4, policies.length + ' routes');
  for (const p of policies) {
    // What dsh-llm (resolveRetryPolicy) and dsh-llm-retry (localDelay) make of it.
    const { initialDelayMs = 500, maxDelayMs = 10_000 } = p.backoff ?? {}, pauses = Array.from({ length: p.maxRetries ?? 5 }, (_, i) => Math.min(initialDelayMs * 2 ** i, maxDelayMs));
    assert.ok(pauses.reduce((a, b) => a + b) >= 180_000, pauses.join(' ')); assert.ok(pauses[0] <= 1000 && Math.max(...pauses) <= 60_000, 'soon after a short one, and never long silent');
    for (const code of ['SERVER', 'RATE_LIMIT', 'TRANSPORT', 'TIMEOUT']) assert.ok(p.retryableCodes.includes(code), code);
  }
});

// -- what counts as a loop --------------------------------------------------------------------------------------
test('a goal whose work is done but not marked is paused after four rounds that only talk', async t => {
  const r = rig(t), x = await r.goalRun('a'); let rounds = 0;
  for (; rounds < 20 && !r.calls.includes('goals/pause'); rounds++) { r.emit(x.session, 'turn/start'); r.emit(x.session, 'step/start'); r.emit(x.session, 'assistant/message', text('Everything is finished.')); r.emit(x.session, 'step/end'); r.emit(x.session, 'turn/end', { reason: { kind: 'completed' } }); await wait(20); }
  assert.equal(rounds, 4); assert.equal((await x.done, await r.bridge.goalState('a')).phase, 'paused');
});

const LIMITED = 'Web search is limited right now. Try again in a minute, or add a search key (Exa, Perplexity or DeepSeek) in Settings → Tools → Web search.';
test('twenty searches that the services refuse do not pause a goal; forty do, and so do twelve other failures', () => {
  const run = (guard, progress, name, result, n) => {
    for (let i = 1; i <= n; i++) {
      const args = { query: 'q' + i % 3 }, callId = 'c' + i;
      progress.observe({ type: 'tool/call', data: { callId, name, arguments: args } }); progress.observe({ type: 'tool/result', data: { message: { toolCallId: callId, isError: true, content: [{ type: 'text', text: result }] } } });
      if (guard.card({ id: callId, name, args, state: 'error', result }) || progress.observe({ type: 'step/end' })) return i;
    }
    return null;
  };
  assert.equal(run(new GoalGuard(), new ProgressGuard(), 'web_search', LIMITED, 20), null);
  assert.equal(run(new GoalGuard(), new ProgressGuard(), 'web_search', LIMITED, 60), 40, 'a cap stays');
  assert.ok(run(new GoalGuard(), new ProgressGuard(), 'web_fetch', 'no such page', 60) <= 12);
});

test('an answer that is one line again and again is stopped early; a long table and the words of the person are not', () => {
  /** How many characters were written when the guard stopped it. */
  const stopped = (whole, guard = new ProgressGuard()) => { for (let i = 0; i < whole.length; i += 35) if (guard.observeStream({ type: 'chunk', attemptId: 'a', chunk: { type: 'text-delta', text: whole.slice(i, i + 35) } })) return i; return null; };
  const line = 'I will now write the file for you.\n', at = stopped(line.repeat(1500)); assert.ok(at > 4000 && at < 25_000, 'stopped at ' + at);
  assert.equal(stopped(Array.from({ length: 1500 }, (_, i) => `| row ${i} | value | 0 |\n`).join('')), null);
  assert.equal(stopped('-'.repeat(30_000)), null, 'a drawn line says nothing');
  assert.equal(stopped(line.repeat(900), Object.assign(new ProgressGuard(), { asked: line.repeat(900) })), null, 'the person asked for this text');
});

test('behind a summary stand the requests of the person, not the prompts of the app, and the working brief has none of both', () => {
  const said = (seq, rpcId, t) => ({ type: 'user/message', seq, time: seq, data: { role: 'user', source: { kind: 'user', rpcId }, content: [{ type: 'text', text: t }] } });
  const work = [{ type: 'tool/call', seq: 2, time: 2, data: { callId: 'r', name: 'read', arguments: '{"file_path":"report.md"}' } }, { type: 'tool/result', seq: 3, time: 3, data: { message: { toolCallId: 'r', isError: false } } }, { type: 'todo/write', seq: 8, time: 8, data: { todos: [{ content: 'Write the end', status: 'pending' }] } }];
  const log = [said(1, 'req-1', 'Write the report. Never touch budget.xlsx.'), ...work, ...['cut-1', 'toolfix-1', 'goal-cut-1', 'research-1'].map((id, i) => said(4 + i, id, 'APP PROMPT ' + id))];
  const kept = carriedFacts({ log, header: {}, surface: { nodes: log.map(e => e.seq) }, eventAt: seq => log.find(e => e.seq === seq) }), brief = workingBrief(log);
  assert.match(kept, /Never touch budget\.xlsx/); assert.doesNotMatch(kept, /APP PROMPT/);
  assert.match(brief, /Write the end/); assert.doesNotMatch(brief, /APP PROMPT|budget\.xlsx/, 'the chat still shows them');
});

// -- a goal keeps its words and its chat ------------------------------------------------------------------------
for (const how of ['the guard pauses it', 'the Harness is gone']) for (const next of ['the page that comes back gets it', 'Resume answers it']) test(`a message that waits behind a goal without a page stays there when ${how}; ${next}, once`, async t => {
  const r = rig(t), page = new AbortController(), x = await r.goalRun('a', { signal: page.signal }), waits = () => r.bridge.takeQueue('a').queue.map(m => m.text), { requestId } = r.bridge.turnOf('a');
  r.bridge.queueMessage({ chatId: 'a', text: 'Also write the moon page.' }); page.abort(); await wait(20);
  if (how === 'the Harness is gone') r.lose(x.session);
  else for (let i = 0; i < 6 && r.goal.phase === 'active'; i++) { r.emit(x.session, 'turn/start'); r.emit(x.session, 'step/start'); r.emit(x.session, 'assistant/message', text('Still at it.')); r.emit(x.session, 'step/end'); r.emit(x.session, 'turn/end', { reason: { kind: 'completed' } }); await wait(20); }
  await until(() => !r.bridge.isRunning('a'), 'the goal ends'); assert.deepEqual([waits(), r.sent.length], [['Also write the moon page.'], 0], 'nobody was there to take it');
  if (next.startsWith('the page')) {
    const back = []; await r.bridge.attach({ chatId: 'a', requestId, onFrame: f => back.push(f) }).ended; assert.deepEqual([back.at(-2).type, back.at(-2).messages.map(m => m.text), waits()], ['queued-release', ['Also write the moon page.'], []]); assert.deepEqual(back.at(-2).queue, [], 'the page is told what stays');
    assert.equal(back.at(-1).type, how === 'the Harness is gone' ? 'error' : 'done'); return;
  }
  if (r.goal.phase === 'active') r.goal = { ...r.goal, activation: 'disarmed' };
  const y = await r.goalRun('a', { line: 'resume' }); await until(() => r.goal.activation === 'armed', 'Resume'); await wait(30); y.session = r.bridge.sessionOf('a');
  r.goal = { ...r.goal, phase: 'complete', activation: 'disarmed' }; r.emit(y.session, 'turn/start'); void r.end(y);
  await until(() => r.sent.length, 'the waiting message goes out'); assert.match(r.sent[0].content[0].text, /moon page/); r.emit(y.session, 'turn/start'); r.emit(y.session, 'user/message', { source: { kind: 'user', rpcId: r.sent[0].requestId } });
  await r.end(y); assert.deepEqual([r.sent.length, waits(), y.frames.filter(f => f.type === 'queued-release').length], [1, [], 0]);
});

test('each goal that a reply names is the one of the bar: at once when the model sets one in an ordinary reply, and in the last frames after Stop', async t => {
  const r = rig(t, { goalBar: (chat, g) => g && { ...g, bar: chat } }), goals = x => x.frames.filter(f => f.type === 'goal').map(f => [f.goal?.objective, f.goal?.phase, f.goal?.bar]), x = await r.say('a');
  r.goal = { of: x.session, id: 'goal-1', revision: 1, phase: 'active', activation: 'armed', objective: 'Make the page', roundsStarted: 0, maxGoalRounds: 256 }; r.emit(x.session, 'tool/call', call('c1', 'create_goal', { objective: 'Make the page' })); r.emit(x.session, 'tool/result', { message: { toolCallId: 'c1', isError: false, content: [] } });
  await until(() => goals(x).length, 'the goal is told while the reply runs'); assert.deepEqual(goals(x), [['Make the page', 'active', 'a']]); await r.bridge.stop('a'); await x.done; assert.deepEqual([goals(x).at(-1), goals(x).every(g => g[2] === 'a')], [['Make the page', 'paused', 'a'], true]);
});

for (const action of ['clear', 'complete']) test(`a message that waits behind a goal: a reply that ended without a page does not give it out, and after /goal ${action} it is unsent`, async t => {
  const r = rig(t), page = new AbortController(), x = await r.goalRun('a', { signal: page.signal }), waits = () => r.bridge.takeQueue('a').queue.map(m => [m.text, !!m.held]);
  r.bridge.queueMessage({ chatId: 'a', text: 'Also write the moon page.' }); page.abort(); await wait(20); r.lose(x.session); await until(() => !r.bridge.isRunning('a'), 'the goal ends');
  const away = new AbortController(), y = await r.say('a', { signal: away.signal }), { requestId } = r.bridge.turnOf('a'); away.abort(); await wait(20); void r.end(y); await until(() => !r.bridge.isRunning('a'), 'the reply ends');
  const back = []; await r.bridge.attach({ chatId: 'a', requestId, onFrame: f => back.push(f) }).ended; assert.equal(back.at(-1).type, 'done'); assert.deepEqual([back.some(f => f.type === 'queued-release'), waits()], [false, [['Also write the moon page.', false]]]);
  await r.bridge.goalControl({ chatId: 'a', action }); assert.deepEqual(waits(), [['Also write the moon page.', true]]);
});

test('the person marks a paused goal complete beside a running reply: the message that waited behind the goal goes out with the end of the reply', async t => {
  const r = rig(t), page = new AbortController(), x = await r.goalRun('a', { signal: page.signal });
  r.bridge.queueMessage({ chatId: 'a', text: 'Also write the moon page.' }); page.abort(); await wait(20); r.lose(x.session); await until(() => !r.bridge.isRunning('a'), 'the goal ends');
  const y = await r.say('a'); await r.bridge.goalControl({ chatId: 'a', action: 'complete' }); await r.end(y);
  assert.deepEqual([y.frames.find(f => f.type === 'queued-release')?.messages.map(m => m.text), r.bridge.takeQueue('a').queue], [['Also write the moon page.'], []]);
});

const said = y => y.frames.filter(f => f.type === 'delta').map(f => f.text).join(''), PAUSED = /The goal is paused\. Type \/goal resume to go on\./;
test('the Harness is gone in the middle of a goal: the chat says that the goal is paused and how it goes on, and so does the bar; a message beside a goal that rests, or without one, says nothing of it', async t => {
  const bars = [], r = rig(t, { onGoal: (id, goal) => bars.push(goal?.phase ?? null) }), x = await r.goalRun('a'); r.lose(x.session); await x.done;
  assert.match(x.frames.at(-1).message, /stopped unexpectedly/); assert.match(said(x), PAUSED);
  await until(() => bars.at(-1) === 'paused', 'the bar: ' + bars); assert.equal(r.goal.activation, 'armed', 'the Harness has not read the cancel yet');
  for (const chat of ['a', 'b']) { const y = await r.say(chat); r.lose(y.session); await y.done; assert.match(y.frames.at(-1).message, /stopped unexpectedly/); assert.doesNotMatch(said(y), /goal/); }
});

test('the person removes the goal while the Harness is asked what became of it: the bar stays empty', async t => {
  const bars = [], r = rig(t, { onGoal: (id, goal) => bars.push(goal?.phase ?? null) }), x = await r.goalRun('a'), free = r.holdGet(); r.lose(x.session); await x.done; await until(() => r.held, 'the question');
  await r.bridge.goalControl({ chatId: 'a', action: 'clear' }); free(); await wait(50); assert.equal(bars.at(-1), null, bars.join()); assert.equal(await r.bridge.goalState('a'), null);
});

for (const how of ['its stream', 'the Harness']) test(`${how} breaks while the closing words of a goal are written: the goal is over, not paused; in a list it is only one step`, async t => {
  for (const [line, phase] of [['Make the page', 'complete'], ['1. Make the page\n2. Make the menu', 'paused']]) {
    const bars = [], r = rig(t, { onGoal: (id, goal) => bars.push(goal) }), x = await r.goalRun('a', { line }); await r.calledOver(x); const { rt, chats } = r.bridge._debug();
    if (how === 'its stream') r.lose(x.session); else { const { rpc } = rt.gw; rt.gw.rpc = async (method, args) => { if (method.startsWith('goals/')) throw new Error('gone'); return rpc(method, args); }; void chats.get('a').turn.abortFromRuntime('The agent process stopped.'); }
    await x.done; await wait(30); assert.equal(bars.at(-1)?.phase, phase, line);
    if (phase === 'paused') { assert.match(said(x), PAUSED); continue; }
    assert.doesNotMatch(said(x), /paused|resume/); assert.match(said(x), /The assistant says/); assert.ok(bars.at(-1).why && said(x).includes(bars.at(-1).said[0].text), 'the bar says the same');
  }
});

test('the Harness is gone behind the end of a goal: its end is not told again as a pause, but a goal that the model began since then is paused', async t => {
  const queued = async phase => {   // the answer to a message that waited: it runs in the turn of the goal
    const r = rig(t), x = await r.goalRun('a'); r.bridge.queueMessage({ chatId: 'a', text: 'Also write the moon page.' }); await r.calledOver(x, phase); void r.end(x); await until(() => r.sent.length, 'the waiting message goes out');
    r.emit(x.session, 'turn/start'); r.emit(x.session, 'user/message', { source: { kind: 'user', rpcId: r.sent[0].requestId } }); r.emit(x.session, 'step/start'); return { r, x };
  };
  const { r, x } = await queued('blocked'); assert.match(said(x), /The goal stopped: no key/); r.lose(x.session); await x.done; assert.doesNotMatch(said(x), /paused/);
  const { r: q, x: y } = await queued('complete'); q.emit(y.session, 'tool/call', call('n', 'create_goal', { objective: 'The moon page' })); q.goal = { ...q.goal, id: 'goal-2', phase: 'active', activation: 'armed' }; q.emit(y.session, 'tool/result', { message: { toolCallId: 'n', content: [{ type: 'text', text: '{}' }] } });
  q.emit(y.session, 'step/end'); q.emit(y.session, 'turn/end', { reason: { kind: 'completed' } }); q.emit(y.session, 'turn/start'); q.emit(y.session, 'user/message', { source: { kind: 'goal', round: 1 } }); await until(() => q.bridge._debug().chats.get('a').turn.goalRound === 1, 'its round'); await wait(30);
  q.lose(y.session); await y.done; assert.match(said(y), PAUSED);
});

test('the Harness stops while the end of a paused goal is written: nothing is said twice', async t => {
  const r = rig(t), x = await r.goalRun('a'), { turn } = r.bridge._debug().chats.get('a'); const stopped = r.bridge.stop('a'); await until(() => r.goal.phase === 'paused', 'the pause'); const free = r.holdGet();
  await until(() => turn.finished && r.held, 'the end is written'); const before = said(x); void turn.abortFromRuntime('The agent process stopped.'); free(); await x.done; await stopped; assert.equal(said(x), before);
});

test('the answer to the start of a goal is lost: the goal is paused, so nothing works on unseen', async t => {
  const r = rig(t, { controlRpcMs: 300 }); await r.end(await r.say('a')); const { gw } = r.bridge._debug().rt, { rpc } = gw;
  gw.rpc = async (method, args) => { const made = await rpc(method, args); return method === 'goals/create' ? new Promise(() => {}) : made; };   // the Harness has the goal, its answer never comes
  const x = await r.goalRun('a'); await x.done; assert.equal(x.frames.at(-1).type, 'error');
  assert.equal(r.goal.phase, 'paused'); assert.ok(r.calls.includes('session/cancel'), 'and its round is stopped'); assert.equal((await r.bridge.goalState('a')).phase, 'paused');
});

test('an edit of a long goal keeps its last word', async t => {
  const r = rig(t), x = await r.goalRun('a'), words = 'Check every page of the manual. '.repeat(130) + 'Then write LAST.md'; await r.bridge.stop('a'); await x.done;
  assert.ok(words.length > 4000); const { goal } = await r.bridge.goalControl({ chatId: 'a', action: 'edit', text: words });
  assert.equal(r.goal.objective, words, 'what the model gets'); assert.equal(goal.objective, words, 'what the bar shows');
});

for (const [what, more] of [['another project folder', r => ({ workspacePath: join(r.ws, 'other') })], ['a model that reads pictures', () => ({ choice: { instanceId: 'sees' } })]])
  test(`a paused goal goes on after the change to ${what}`, async t => {
    const r = rig(t); r.models.push({ ...model('sees'), vision: true }); mkdirSync(join(r.ws, 'other'));
    const x = await r.goalRun('a'); await r.bridge.stop('a'); await x.done; assert.equal(r.goal.phase, 'paused');
    const frames = [], done = r.bridge.goalCommand({ chatId: 'a', workspacePath: r.ws, mode: 'bypass', line: 'resume', onFrame: f => frames.push(f), ...more(r) }).catch(e => frames.push({ type: 'thrown', message: e.message }));
    await until(() => r.goal.phase === 'active' || frames.some(f => ['done', 'error', 'thrown'].includes(f.type)), 'Resume');
    assert.deepEqual([r.goal.phase, r.goal.objective, r.goal.of], ['active', 'Make the page', r.bridge.sessionOf('a')], frames.at(-1)?.message ?? frames.map(f => f.text ?? '').join('')); await r.bridge.stop('a'); await done;
  });
