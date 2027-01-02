// Rig for the goal/plan claims: the real Harness gateway, the owner's scripted model plus a few badly behaving scripts.
import { mkdtempSync, mkdirSync, readFileSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { createAgentBridge } from '../../server/agent/agent-bridge.mjs';
import { resolveHarness } from '../../server/agent/harness-runtime.mjs';

// SCRIPT:firstslow   first request streams for a long time, every later one behaves like SCRIPT:goalstep
// SCRIPT:slowclose   goalstep, but the closing words of the first run stream for a long time
// SCRIPT:slowend     goalstep, but the closing words after the goal was accepted as complete stream for a long time
// SCRIPT:slowboth    firstslow, and the closing words of the second run take about 5 seconds
// SCRIPT:refuse      the server answers 400
// SCRIPT:hangonce    first request goes silent, later ones behave like goalstep
// SCRIPT:droponce    the connection of the first request breaks in the middle of the answer, later ones behave like goalstep
let text = readFileSync(new URL('./scripted-worker.mjs', import.meta.url), 'utf8');
const put = (find, add) => { if (!text.includes(find)) throw Error('worker changed: ' + find); text = text.replace(find, () => add + find); };
put("    res.writeHead(200, { 'content-type': 'text/event-stream'", `
    const tooled = (body.tools ?? []).length > 0;
    let slowClose = false, goSlow = false, goSilent = false, goDrop = false, closing = 2000;
    if (tooled && ['firstslow', 'slowclose', 'hangonce', 'droponce', 'slowend', 'slowboth'].includes(directive?.[1])) {
      // Counted by the word after the name: the rest of the line changes, a later round does not repeat the whole request.
      const kind = directive[1], key = kind + ' ' + (/[a-z0-9]+/i.exec(directive[2])?.[0] ?? '');
      const n = seen[key] = (seen[key] ?? 0) + 1;
      if (kind === 'firstslow' && n === 1) goSlow = true;
      if (kind === 'hangonce' && n === 1) goSilent = true;
      if (kind === 'droponce' && n === 1) goDrop = true;
      if (kind === 'slowclose' && n === 3) slowClose = true;
      if (kind === 'slowend' && body.messages.at(-1).role === 'tool' && /"phase":"complete"/.test(JSON.stringify(body.messages.at(-1).content).replaceAll('\\\\', ''))) slowClose = true;
      if (kind === 'slowboth') { if (n === 1) goSlow = true; if (n === 4) closing = 100; }
      directive[1] = 'goalstep';
    }
    if (tooled && directive?.[1] === 'refuse') return json(400, { error: { type: 'invalid_request_error', message: 'the model server refused this request' } });
`);
put('    // A model that read "[sandbox: escalation available', `
    if (goSlow || slowClose || closing < 2000) return say(Array.from({ length: closing }, (_, i) => 'w' + i + ' '));
    if (goDrop) { send({ role: 'assistant', content: '' }); send({ content: 'LOST half' }); setTimeout(() => res.socket.destroy(), 150); return; }
    if (goSilent) { send({ role: 'assistant', content: '' }); return; }
`);
text = text.replace('  const requests = [];', '  const requests = [], seen = {};').replace(/^if \(import\.meta\.url[\s\S]*$/m, '');
export const { startScriptedWorker } = await import('data:text/javascript;base64,' + Buffer.from(text).toString('base64'));

export const skip = !process.env.STRATA_HARNESS_DIR || !resolveHarness({ env: process.env }).ok ? 'no Harness' : false;
export const wait = ms => new Promise(r => setTimeout(r, ms));
export const words = frames => frames.filter(f => ['delta', 'error', 'thrown'].includes(f.type)).map(f => f.text ?? f.message).join('');
export async function until(check, what, ms = 30_000) { const end = Date.now() + ms; for (;;) { const v = await check(); if (v) return v; if (Date.now() > end) throw Error('timed out: ' + what); await wait(50); } }

export function openBridge(worker, dir, extra = {}) {
  const ws = join(dir, 'ws'); mkdirSync(ws, { recursive: true });
  const events = { plan: [], queue: [], goal: [] };
  const local = [{ id: 'inst-1', label: 'Scripted', baseUrl: worker.url, modelId: 'scripted-model', context: 32768, slots: 2 }];
  const bridge = createAgentBridge({ dataDir: dir, localInstances: () => local, connections: () => [], env: process.env, startTimeoutMs: 90_000,
    onPlan: (chatId, event, plan) => events.plan.push({ event, plan }), onQueue: (chatId, queue) => events.queue.push(queue), onGoal: (chatId, goal) => events.goal.push(goal), ...extra });
  const r = { bridge, events, ws, dir, worker };
  /** One call of the chat stream, as the page makes it: say(chat, '/goal ...') or say(chat, { plan: id }). */
  r.say = (chatId, line, more = {}) => {
    const out = [];
    const base = { chatId, workspacePath: r.ws, mode: 'bypass', onFrame: f => { out.push(f); more.onFrame?.(f); }, ...(more.signal ? { signal: more.signal } : {}) };
    const b = r.bridge;
    const go = line.plan ? b.planGoal({ ...base, planId: line.plan })
      : line.startsWith('/goal') ? b.goalCommand({ ...base, line: line.slice(5).trim() })
      : line.startsWith('/plan') ? b.planCommand({ ...base, line: line.slice(5).trim() })
      : b.runTurn({ ...base, message: line });
    const done = Promise.resolve(go).catch(e => { out.push({ type: 'thrown', message: e.message }); });
    return { out, done };
  };
  /** A plan with these steps, made through /plan and the Edit button. */
  r.plan = async (chatId, title, steps) => {
    await r.say(chatId, '/plan SCRIPT:planreply').done;
    return r.bridge.planControl({ chatId, planId: r.bridge.planState(chatId).id, action: 'edit', steps, title }).plan;
  };
  r.stop = async chatId => { for (let i = 0; i < 5; i++) { const s = await r.bridge.stop(chatId); if (s.stopped || !r.bridge.isRunning(chatId)) return s; } };
  r.stepRunning = (chatId, i) => until(() => r.bridge.planState(chatId)?.steps[i]?.state === 'running' && asked(r.worker, i + 1), 'step ' + (i + 1) + ' runs');
  r.view = chatId => r.bridge._debug().rt.gw.rpc('goals/get', { agentId: r.bridge.sessionOf(chatId) });
  return r;
}
export async function rig(t, extra = {}) {
  const worker = await startScriptedWorker({});
  const dir = mkdtempSync(join(tmpdir(), 'goals-'));
  const r = openBridge(worker, dir, extra);
  t.after(async () => { try { await r.bridge.close(); } catch { /* closed */ } await worker.close(); try { rmSync(dir, { recursive: true, force: true, maxRetries: 3 }); } catch { /* best effort */ } });
  return r;
}
const textOf = m => typeof m.content === 'string' ? m.content : (m.content ?? []).map(p => p.text ?? '').join(' ');
/** The newest user message of a request that carries a script directive: what the model is asked to do now. */
export function lastPrompt(q) { return textOf(JSON.parse(q.raw).messages.filter(m => m.role === 'user' && /SCRIPT:/.test(textOf(m))).at(-1) ?? { content: '' }); }
export const askedFor = (worker, text) => worker.requests.filter(q => q.toolNames.length && lastPrompt(q).includes(text)).length;
export const asked = (worker, n) => worker.requests.some(q => q.raw.includes(`You are on step ${n} of`));
export const states = plan => plan.state + ' [' + plan.steps.map(s => s.state).join(', ') + ']';
