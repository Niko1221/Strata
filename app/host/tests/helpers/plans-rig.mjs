// For the tests of lists and plans: the real Harness, a model that is a function, and files that cannot be read or written for a while.
import fs from 'node:fs';
import { createServer } from 'node:http';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { createAgentBridge } from '../../server/agent/agent-bridge.mjs';
import { resolveHarness } from '../../server/agent/harness-runtime.mjs';

export const skip = !process.env.STRATA_HARNESS_DIR || !resolveHarness({ env: process.env }).ok ? 'STRATA_HARNESS_DIR is not set to a built Harness' : false;
const textOf = m => typeof m?.content === 'string' ? m.content : (m?.content ?? []).map(p => p.text ?? '').join(' ');
export const words = frames => frames.filter(f => f.type === 'delta').map(f => f.text).join('');
export const until = async check => { for (const end = performance.now() + 40_000; ;) { const v = await check(); if (v) return v; if (performance.now() > end) throw Error('timed out: ' + check); await new Promise(r => setTimeout(r, 20)); } };
export const folder = t => { const dir = fs.mkdtempSync(join(tmpdir(), 'plans-')); t.after(() => { try { fs.rmSync(dir, { recursive: true, force: true, maxRetries: 5, retryDelay: 200 }); } catch { /* best effort */ } }); return dir; };

/** While a folder has the name of the temporary file, nothing can be saved. The answer ends that. */
export function unwritable(file) { fs.mkdirSync(file + '.new', { recursive: true }); return () => fs.rmSync(file + '.new', { recursive: true, force: true }); }
/** While a folder stands in the place of the file, nobody can read it. The answer puts the file back. */
export function unreadable(file) { fs.renameSync(file, file + '.away'); fs.mkdirSync(file); return () => { fs.rmdirSync(file); fs.renameSync(file + '.away', file); }; }

/** A model that is a function: `act({ step, results, later })` (later: what came after the prompt of the step) answers a text, a call [name, args], a promise of one, null to say nothing until it is closed, or { status } for an error of the server. `act.plan({ results })` answers in the turn of /plan; without a word from it the plan comes. */
export async function rig(t, act, options = {}) {
  const seen = [];   // what the tools answered
  const server = createServer(async (req, res) => {
    const json = (code, body) => { res.writeHead(code, { 'content-type': 'application/json' }); res.end(JSON.stringify(body)); };
    if (req.method === 'GET') return json(200, { data: [{ id: 'm' }], ok: true });
    let raw = ''; for await (const c of req) raw += c;
    if (!req.url.endsWith('/chat/completions')) return json(404, {});
    const { messages, tools } = JSON.parse(raw), at = messages.findLastIndex(m => m.role === 'user' && /<goal_round>/.test(textOf(m)));
    const results = messages.slice(at + 1).filter(m => m.role === 'tool').map(textOf); if (results.length) seen.push(results.at(-1));
    const plan = messages.findLastIndex(m => m.role === 'user' && /(?:^|\n\n)Make a plan/.test(textOf(m)));   // a note about stopped work can stand before it
    const answer = !tools?.length ? 'Title' : at < plan ? act.plan?.({ results: messages.slice(plan).filter(m => m.role === 'tool').map(textOf) }) ?? '## Notes\n\n1. First thing\n2. Second thing\n3. Third thing' : await act({ step: Number(/You are on step (\d+) of|Current step (\d+)/.exec(textOf(messages[at]))?.slice(1).find(Boolean)), results, text: textOf(messages[at]), later: messages.slice(at + 1).filter(m => m.role === 'user').map(textOf).join('\n') });
    if (answer === null) return undefined;
    if (answer.status) return json(answer.status, { error: { message: 'no' } });
    res.writeHead(200, { 'content-type': 'text/event-stream' });
    const send = (delta, finish_reason = null) => res.write(`data: ${JSON.stringify({ id: 'c', object: 'chat.completion.chunk', created: 0, model: 'm', choices: [{ index: 0, delta, finish_reason }] })}\n\n`);
    if (typeof answer === 'string') send({ role: 'assistant', content: answer });
    else send({ role: 'assistant', content: '', tool_calls: [{ index: 0, id: 'call_' + Math.random().toString(36).slice(2), type: 'function', function: { name: answer[0], arguments: JSON.stringify(answer[1]) } }] });
    send({}, typeof answer === 'string' ? 'stop' : 'tool_calls'); res.end('data: [DONE]\n\n');
  });
  await new Promise(r => server.listen(0, '127.0.0.1', r));
  const dir = folder(t), ws = join(dir, 'ws'), logs = []; fs.mkdirSync(ws);
  const local = [{ id: 'i', label: 'S', baseUrl: `http://127.0.0.1:${server.address().port}/v1`, modelId: 'm', context: 32768, slots: 2 }];
  const r = { dir, ws, logs, seen, plans: join(dir, 'agent', 'plans.json'), goals: join(dir, 'agent', 'goals.json') };
  r.make = () => createAgentBridge({ dataDir: dir, localInstances: () => local, connections: () => [], env: process.env, startTimeoutMs: 90_000, log: l => logs.push(l), onPlan: (id, event, plan) => r.onPlan?.(id, event, plan), ...options });
  r.bridge = r.make();
  r.say = async (how, more) => { const f = []; await r.bridge[how]({ chatId: 'a', workspacePath: ws, mode: 'bypass', ...more, onFrame: x => { f.push(x); more.onFrame?.(x); } }); return f; };
  r.states = (chat = 'a') => { const p = r.bridge.planState(chat); return p && [p.state, ...p.steps.map(s => s.state)].join(' '); };
  t.after(async () => { await r.bridge.close(); server.closeAllConnections(); server.close(); });
  return r;
}
/** The goal is said to be complete, as a model does it: get_goal, update_goal, closing words. `results`: those since the work was done. */
export function finish(results) {
  const last = results.at(-1) ?? '', goal = results.findLast(x => /"revision"/.test(x));
  if (/"phase"\s*:\s*"complete"/.test(last)) return 'Done.';
  return goal ? ['update_goal', { goal_id: /"id"\s*:\s*"([^"]+)"/.exec(goal)[1], revision: Number(/"revision"\s*:\s*(\d+)/.exec(goal)[1]), action: 'complete' }] : ['get_goal', {}];
}
export const worker = ({ step, results }) => results.length ? finish(results.slice(1)) : ['write', { file_path: `s${step}.txt`, content: 'x\n' }];
export const json = file => JSON.parse(fs.readFileSync(file, 'utf8')), files = r => fs.readdirSync(r.ws).sort(), wait = ms => new Promise(ok => setTimeout(ok, ms));
/** plans.json as a crash leaves it. */
export const damage = r => fs.writeFileSync(r.plans, '[{"chatId":');
export const LINE = 'Night work: 1. write one 2. write two 3. write three', WAITS = /The plan cannot be saved right now/;
/** Press once while a list waits for its file before step `index` (0-based). The answer: the frames, what `press` gave, and a way to free the file. */
export async function inWait(r, index, press) {
  let free = null, did = null;
  const f = await r.say('goalCommand', { line: LINE, onFrame: x => {
    if (x.type === 'plan-step' && x.state === 'running' && x.index === index && !free) free = unwritable(r.plans);
    if (WAITS.test(x.text ?? '')) did ??= press(() => free());
  } });
  return { f, said: await did, free };
}
