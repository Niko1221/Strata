/** The real bridge over a made-up Harness, so that every moment is exact. */
import assert from 'node:assert/strict';
import { randomUUID } from 'node:crypto';
import { cpSync, existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { createAgentBridge } from '../../server/agent/agent-bridge.mjs';
import { narrower } from '../../server/agent/profile.mjs';

export const sleep = ms => new Promise(r => setTimeout(r, ms));
export const until = async (fn, what, ms = 15_000) => { for (const end = Date.now() + ms; Date.now() < end; await sleep(10)) if (fn()) return; assert.fail('waited too long: ' + what); };
export const instance = id => ({ id, label: id, baseUrl: 'http://127.0.0.1:9', modelId: `m-${id}`, context: 32768, slots: 2 });

/** `play(session, prompt)` writes the events of a turn; `on[method](session, request, args)` runs before the fake answers that call, and may answer it itself; `on.start(n)`: before the start behind n others; `on.opts`: options of the bridge; `crashed`: the rig of an app that died. */
export function rig(t, play, on = {}, crashed = null) {
  const dir = mkdtempSync(join(tmpdir(), 'strata-stop-')), ws = crashed?.ws ?? join(dir, 'ws'); if (crashed) cpSync(crashed.dir, dir, { recursive: true }); else mkdirSync(ws);
  const list = [instance('one')], starts = [], sessions = new Map(), calls = [], prompts = [], wakes = []; let tellHost;
  const session = id => sessions.get(id) ?? sessions.set(id, { id, events: [], follows: new Set(), lists: new Set(), jobs: [], mode: null,
    emit(type, data = {}) { const event = { seq: this.events.length + 1, type, data, time: Date.now() }; this.events.push(event); for (const f of this.follows) f.onItem({ type: 'event', event }); },
    rows() { return { type: 'rows', jobs: this.jobs.map(j => ({ owner: id, ...j })) }; },
    tell() { for (const l of this.lists) l.onItem(this.rows()); } }).get(id);
  const startRuntimeImpl = async (profile, onEvent) => {
    tellHost = onEvent;
    await on.start?.(starts.length);
    starts.push(profile.routes.map(r => r.modelId));
    const hp = { running: true, pid: 1000 + starts.length, stop: async () => { hp.running = false; } };
    const gw = {
      close() {},
      async answerEvent(answer) { calls.push({ method: 'answer', ...answer }); },
      async rpc(method, args = {}) {
        const r = args.request ?? {}, s = session(r.sessionId ?? args.agentId); calls.push({ method, line: args.line, ...r });
        const own = await on[method]?.(s, r, args); if (own || method === 'goals/get') return own ?? null;
        if (method === 'session/create') return { sessionId: r.sessionId };
        if (method === 'session/projections') return { values: { permissions: { currentValue: s.mode }, inbox: {} } };
        if (method === 'commands/execute') { s.mode = /^\/permission (\S+)/.exec(args.line)?.[1] ?? s.mode; return { result: { kind: 'success', text: args.line === '/strata-gate' ? 'strata-gate active' : '' } }; }
        if (method === 'session/prompt') { prompts.push(r.content[0].text); s.emit('turn/start'); s.emit('user/message', { source: { kind: 'user', rpcId: r.requestId }, content: r.content }); s.emit('step/start'); void play?.(s, r.content[0].text); }
        return {};
      },
      openStream(endpoint, args, handlers) {
        const s = session(args.request?.address?.sessionId ?? args.request?.address?.childSessionId ?? args.request?.sessionId), set = endpoint === 'job/list' ? s.lists : s.follows;
        queueMicrotask(async () => { if (endpoint === 'job/list') await on[endpoint]?.(s); handlers.onItem(endpoint === 'job/list' ? s.rows() : { type: 'snapshot', cursor: s.events.length, records: s.events.map(event => ({ type: 'event', event })) }); }); set.add(handlers);
        return { close: () => set.delete(handlers) };
      },
    };
    return { hp, gw, profile, clientId: 'c', events: { close() {} } };
  };
  const bridge = createAgentBridge({ dataDir: dir, localInstances: () => list, connections: () => [], env: process.env, startRuntimeImpl, onWake: (_, id) => wakes.push(id), ...on.opts });
  t.after(async () => { await bridge.close(); rmSync(dir, { recursive: true, force: true, maxRetries: 5, retryDelay: 100 }); });
  /** `said`: the mode of the message with its number, as server/index.mjs says it before the reply begins. */
  const send = (chatId, message, { said, ...more } = {}) => {
    if (said) { more.admission = bridge.reserveRequest(chatId, more.requestId ??= 'r-' + randomUUID()); more.mode = narrower(said.mode, bridge.sayMode(chatId, said)); more.admission.proceed(); }
    const frames = []; const base = { chatId, workspacePath: ws, mode: 'bypass', onFrame: f => frames.push(f), ...more }; return Object.assign((message.startsWith('/goal ') ? bridge.goalCommand({ ...base, line: message.slice(6) }) : bridge.runTurn({ ...base, message })).then(() => frames.at(-1), e => ({ type: 'thrown', message: e.message })), { frames });
  };
  return { hostEvent: value => tellHost(value), dir, ws, bridge, list, starts, calls, prompts, wakes, sessions, session, send, of: chatId => session(bridge.sessionOf(chatId)), killed: () => calls.filter(c => c.method === 'job/kill').map(c => c.jobId) };
}
/** The same with goals. `made(session, n, g)` runs while the n-th goal is made. Stop ends the open round. */
export function goals(t, made = () => {}, on = {}, crashed = null) {
  const g = { goal: null, n: 0 }, set = more => (g.goal = { ...g.goal, revision: g.goal.revision + 1, ...more });
  const r = rig(t, null, {
    'goals/get': () => g.goal, 'goals/pause': () => set({ phase: 'paused', activation: 'disarmed' }), 'goals/complete': () => set({ phase: 'complete', activation: 'disarmed' }), 'goals/clear': () => { g.goal = null; return {}; },
    'goals/create': async (s, { objective }) => { const id = 'goal-' + ++g.n; await made(s, g.n, g); return (g.goal = { id, revision: 1, phase: 'active', activation: 'armed', objective, roundsStarted: 0, maxGoalRounds: 256 }); },
    'session/cancel': s => { if (g.goal) set({ activation: 'disarmed' }); if (s.events.at(-1)?.type !== 'turn/end') end(s, 'aborted'); }, ...on,
  }, crashed);
  const file = join(r.dir, 'agent', 'goals.json'); r.saved = () => (existsSync(file) ? JSON.parse(readFileSync(file, 'utf8')).map(x => x.request) : []);
  return Object.assign(r, { g });
}
export const end = (s, kind = 'completed') => { s.emit('step/end'); s.emit('turn/end', { reason: { kind } }); };
export const say = (s, text) => s.emit('assistant/message', { message: { role: 'assistant', content: [{ type: 'text', text }] } });
/** The Harness's events of a shell call that goes to the background. */
export function startJob(s, id, call = 'call-' + id) {
  s.jobs.push({ id, label: 'build ' + id, status: 'running' });
  s.emit('job/registered', { jobId: id, label: 'build ' + id, toolCall: { callId: call } });
  s.emit('tool/result', { message: { toolCallId: call, content: [{ type: 'text', text: 'started background job ' + id }] } });
}
/** Something that waits until `free()`; `held` says that it was reached. */
export const gate = () => { let free; const open = new Promise(ok => { free = ok; }); return { held: false, free, wait() { this.held = true; return open; } }; };
export const call = (s, id) => s.emit('tool/call', { callId: 'call-' + id, name: 'pwsh', arguments: JSON.stringify({ command: 'build ' + id, run_in_background: true }) });

/** `build it` leaves the command j1 running. */
export const build = (s, text) => { if (text.includes('build it')) { call(s, 'j1'); startJob(s, 'j1'); } say(s, 'fine'); end(s); };
/** The command j1 ends, and the Harness begins a turn by itself with the notice. */
export function jobEnds(s) {
  s.jobs[0].status = 'completed'; s.emit('job/settled', { jobId: 'j1', status: 'completed' }); s.tell();
  s.emit('turn/start'); s.emit('user/message', { source: { kind: 'tool-jobs' }, content: [] }); s.emit('step/start');
}
