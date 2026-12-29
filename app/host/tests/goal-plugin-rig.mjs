// The plugin of a goal session in a small stand-in for the Harness: the same events in the same order (agent loop, round driver, tools), a scripted model, a check that is a value.
// `event` hears what the bridge hears: replies, calls, results. A result that a stop cut is an error with the code ABORTED, as in dsh-tools.
import assert from 'node:assert/strict';
import { mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { apply, TOOLS } from '../server/agent/plugins/strata-goal.mjs';

export const told = [], wire = { host: () => null };                         // the host behind the channel: what it was told; an Error = no
Object.defineProperty(process, 'send', { configurable: true, writable: true, value: (m, cb) => { cb?.(null); if (m?.type !== 'strata/goal') return true; if (m.call !== 'first') told.push([m.call, m.args[0]]);
  Promise.resolve().then(() => wire.host(m.call, m.args[0])).then(value => ({ value: value ?? null }), e => ({ error: { message: e.message, code: 'X' } })).then(x => process.emit('message', { type: 'strata/goal-ready', id: m.id, ...x })); return true; } });
export const RED = n => `TypeError: x is ${n}`, w = (path = 'a.js') => ({ call: 'write', args: { file_path: path } }), sh = command => ({ call: 'pwsh', args: { command } }), fin = (result = 'done', note = 'It works now.') => ({ call: 'finish', args: { result, note } });

export function rig(t, { check = 'node t.js', set = {}, state = 'red', tests = {}, window = null, config } = {}) {
  const cwd = mkdtempSync(join(tmpdir(), 'plugin-')); writeFileSync(join(cwd, 't.js'), ''); writeFileSync(join(cwd, 'old.js'), ''); t.after(() => rmSync(cwd, { recursive: true, force: true })); told.length = 0; wire.host = () => null;
  const on = new Map(), jobs = [], H = { cwd, state, n: 1, ran: [], seen: [], out: [], results: [], goal: { id: 'g', revision: 1, phase: 'active', activation: 'armed', roundsStarted: 0 }, jobs, tools: new Map(), restricted: null, steered: [], command: null, tests };
  const chain = async (name, args, last) => { const list = on.get(name) ?? []; const go = i => (i < list.length ? list[i](...args, () => go(i + 1)) : last()); return go(0); }, emit = async (name, ...a) => { for (const f of on.get(name) ?? []) await f(...a); };
  const agent = H.agent = { id: 'session-goal-1', steer: m => H.steered.push(m), session: { id: 'session-goal-1', log: [], append: (type, m) => { H.seen.push(m.content[0].text); agent.session.log.push({ type, data: m }); }, requestHeader: () => ({ tools: [...TOOLS, 'finish'].map(name => ({ name })) }) },
    ctx: { tools: { restrict: o => { if (o.allow[0] === '-') throw new Error(`unknown tool; known global tools: ${[...TOOLS, 'goal_done'].join(', ')}`); H.restricted = o.allow; }, register: x => H.tools.set(x.name, x) } } };
  apply({ on: (name, f, o) => on.set(name, o?.prepend ? [f, ...(on.get(name) ?? [])] : [...(on.get(name) ?? []), f]), logger: { warn: x => H.out.push(x) }, get: name => (name === 'llm' && window ? { resolveModelInfo: async () => ({ context: { contextWindow: window } }) } : null), commands: { register: c => { H.command = c.handler; } }, sandboxPolicy: { resolve: () => ({ mode: 'danger-full-access' }) }, sandbox: {},
    goals: { get: () => H.goal, complete: (_, r) => { assert.equal(r.revision, H.goal.revision); H.goal.phase = 'complete'; }, block: (_, r, why) => { assert.ok(why.message); Object.assign(H.goal, { phase: 'blocked', blockedReason: why }); }, resume: () => { H.goal.activation = 'armed'; } },
    jobs: { list: () => jobs, kill: id => { jobs.find(j => j.id === id).status = 'killed'; void H.news(); }, wait: async (id, ms) => { const j = jobs.find(x => x.id === id); H.waits = [...(H.waits ?? []), ms]; if (j.ends) j.status = 'done'; await H.news(); return j; } },
    subprocess: { spawn: ({ argv, signal }) => { const old = argv.at(-1) === 'old.js', bad = old ? H.old : H.state === 'red', text = bad ? H.print ?? RED(H.n) : 'ok'; H.ran.push(argv.at(-1)); H.onCheck?.(); return { done: H.hang ? new Promise(r => signal.addEventListener('abort', () => r({ exitCode: null }))) : Promise.resolve({ exitCode: bad ? 1 : 0 }), waitForExit: async () => true, terminate() {}, collected: { stdout: { readFrom: () => ({ text: '', nextOffset: 0 }) }, stderr: { readFrom: () => ({ text: bad ? text : '', nextOffset: 0 }) } } }; } } }, config);
  /** The Harness writes into a session when a command of it begins and ends, before anybody who waits for it goes on. */
  H.news = async () => { for (const j of jobs) { if (!j.told) { j.told = 'begun'; await emit('session/event', { id: j.owner }, { type: 'job/registered', data: { jobId: j.id } }); } if (j.status !== 'running' && j.told === 'begun') { j.told = 'ended'; await emit('session/event', { id: j.owner }, { type: 'job/settled', data: { jobId: j.id } }); } } };
  const say = async line => JSON.parse((await H.command({ agent, rawInput: line })).text ?? 'null'); H.get = () => say('get');
  H.set = (more = {}) => say('set ' + JSON.stringify({ cwd, card: { text: 'Repair a.js', rules: [], before: null }, check, all: true, by: 'person', old: [], max: 40, calls: 0, start: null, ...set, ...more }));
  let ids = 0; const text = m => m.content[0].text;
  /** One turn: one round message, then steps until a reply without a call that nobody answers. `model` gives the next reply. */
  H.turn = async model => {
    const signal = H.signal ?? new AbortController().signal; await H.news(); let inbox = H.goal.phase === 'active' ? [{ id: 'm' + ++ids, role: 'user', source: { kind: 'goal', round: ++H.goal.roundsStarted }, content: [{ type: 'text', text: 'Objective' }] }] : [], step = 0;
    for (;;) {
      const d = await chain('agent/pre-step', [{ agent, signal, step: ++step, messages: inbox }], () => ({ kind: 'enter', messages: inbox })); inbox = [];
      if (d.kind !== 'enter') { H.turns = 'rejected'; break; } d.messages.forEach(m => H.seen.push(text(m))); H.limit = (await chain('agent/request', [{ agent }], () => ({ maxTokens: 32_000 }))).maxTokens;
      const r = model(H); if (r.fail) { const x = await chain('agent/request-error', [{ agent, signal, failure: { code: r.fail } }], () => ({ kind: 'fail' })); assert.ok(x?.kind, 'an answer for the Harness'); if (x.kind === 'retry' && H.goal.phase === 'active') continue; H.turns = 'failed'; break; }
      const calls = r.calls ?? (r.call ? [r] : []), content = [...(r.text ? [{ type: 'text', text: r.text }] : []), ...calls.map(c => ({ type: 'tool-call', id: c.id = 'c' + ++ids, name: c.call }))];
      const e = { type: 'assistant/message', data: { message: { content }, usage: r.usage, stream: r.cut ? [{ chunk: { type: 'finish', reason: { kind: 'max-tokens' } } }] : [] } }; agent.session.log.push(e); await emit('session/event', agent.session, e);
      let over = false; H.event?.(e);
      if (!r.cut) for (const c of calls) {
        const exec = { agent, signal, id: c.id, callId: c.id, name: c.call, arguments: c.args, concludeTurn: () => { over = true; } }, pre = await chain('tools/pre-execute', [exec], () => ({ kind: 'allow' })); let res; H.event?.({ type: 'tool/call', data: { callId: c.id, name: c.call, arguments: JSON.stringify(c.args) } });
        if (pre.kind === 'deny') res = { isError: true, content: [{ type: 'text', text: pre.reason }] };
        else if (c.call === 'finish') { try { res = { content: [{ type: 'text', text: await H.tools.get('finish').execute(c.args, exec) }] }; } catch (x) { res = { isError: true, content: [{ type: 'text', text: x.message }] }; } }
        else { c.does?.(H); await H.news(); res = { isError: !!c.bad, content: [{ type: 'text', text: 'ran' }] }; }
        const post = await chain('tools/post-execute', [exec, res], () => ({ kind: 'accept' })); H.event?.({ type: 'tool/result', data: { message: { toolCallId: c.id, isError: signal.aborted || !!res.isError }, ...(signal.aborted && !res.isError && { error: { name: 'AbortError', code: 'ABORTED' } }) } }); H.results.push((post.content ?? res.content).map(x => x.text).join(''));
      }
      if (over || signal.aborted) break; if (calls.length && !r.cut) { inbox = H.steered.splice(0); continue; }
      await emit('agent/turn-stopping', { agent, signal }); inbox = H.steered.splice(0); if (r.cut) { H.goal.activation = 'off'; break; } if (!inbox.length) break;
    }
    await emit('agent/status', { agent, status: 'idle' }); await new Promise(setImmediate);
  };
  /** Rounds until the goal has ended, as the driver of the Harness does. */
  H.play = async (model, rounds = 60) => { for (let i = 0; i < rounds && H.goal.phase === 'active'; i++) await H.turn(model); return H.get(); };
  H.list = (...replies) => { let i = 0; return () => replies[Math.min(i++, replies.length - 1)]; }; H.emit = emit; H.chain = chain; return H;
}
export const green = c => ({ ...c, does: H => { H.state = 'green'; } }), facts = name => told.filter(x => x[0] === name).map(x => x[1]);
