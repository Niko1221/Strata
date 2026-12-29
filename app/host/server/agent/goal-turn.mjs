/**
 * One session of one goal, through the bridge. The internal chat `goal:<goal>:<try>.<part>` works like `task:<id>` (task-run.mjs); its owner is the
 * person's chat: cards, Stop and the reply reach the page under the owner's name.
 * The same call starts a goal and takes one up again after a crash: what is there already is found, not repeated.
 */
import { relative, resolve } from 'node:path';
import { parseArguments } from './events.mjs';
import { quote } from './goal-texts.mjs';
const SHELL = ['pwsh', 'bash'], ACTS = new Set(['write', 'edit', ...SHELL]);
export const goalChat = g => `goal:${g.id}:${g.tries.length}.${g.part}${g.used ? `r${g.used}` : ''}`;

/** One tiny question to the model of a run. An empty answer is none. local(id): an engine of this computer; stream: a connection. */
export const askModel = ({ stream, local }) => async run => {
  const c = run.opts.choice, signal = AbortSignal.timeout(20_000); if (!c?.connectionId) return askEngine(local(c?.instanceId), signal);
  let heard = false; await stream({ selection: c, message: 'Say OK.', history: [], thinking: 'off', systemPrompt: 'Answer with one word.', signal, onFrame: f => { heard ||= ['delta', 'reasoning'].includes(f.type); } }); return heard;
};
async function askEngine({ port, key, apiModelId }, signal) {
  const r = await fetch(`http://127.0.0.1:${port}/v1/chat/completions`, { method: 'POST', headers: { 'content-type': 'application/json', authorization: `Bearer ${key}` }, signal, body: JSON.stringify({ model: apiModelId, messages: [{ role: 'user', content: 'Say OK.' }], max_tokens: 8, stream: false }) }), x = await r.json().catch(() => null), m = x?.choices?.[0]?.message;
  return r.ok && !!(m?.content || m?.reasoning_content || x?.usage?.completion_tokens);
}

export function createGoalRunner({ agent, log = () => {} }) {
  const clean = text => agent.clean?.(text) ?? text;      // no saved key stands in a row, in the bar or in a request
  const close = (run, goal) => agent.endGoal(goalChat(goal), run.chat);
  async function runGoal({ run, goal, max, card, later = [], built = false, moved = [], look = null, strict = false, old, aside = [], known = [], whose = {}, versions = null, images = [], closing, onStep, onCall }) {
    const chatId = goalChat(goal), files = new Set([...(goal.all_files ?? []), ...goal.files]);
    const row = x => onStep({ ...x, files: [...files].slice(-50) });      // the files stand in each row: one that the disk refused is made good by the next
    let reached = false, failed = '', limit = false;      // did a request leave; what the Harness said of a turn that failed; was it the amount, the credit or the key ('limit'), or did the server send nothing ('empty')
    const fresh = new Map();      // a file call that runs -> its file, when the goal had not written it before. If the call fails, the file is not the goal's work. ABORTED: the call was done, a stop came while the check behind it ran (dsh-tools, cancellationResult)
    const onEvent = e => {      // for the bar and for a session that is taken up again. What decides (start, claim, end) comes by onCall
      const d = e.data ?? {};
      if (/^(?:request|assistant)\//.test(e.type)) reached = true; else if (e.type === 'turn/end') { const x = d.reason?.kind === 'error' ? d.reason.error : null; failed = String(x?.message ?? ''); limit = /RATE_LIMIT|QUOTA|AUTH/.test(x?.code ?? '') ? 'limit' : x?.code === 'EMPTY_RESPONSE' && 'empty'; }
      if (e.type === 'assistant/message' && !d.interrupted) row({ steps: goal.steps + 1, partSteps: (goal.partSteps ?? 0) + 1 });      // an attempt that failed (outage, refusal, a stop in the middle) costs the goal nothing; the plugin counts the same way
      else if (e.type === 'tool/call' && ACTS.has(d.name)) {
        const a = parseArguments(d.arguments) ?? {}, at = a.file_path && relative(run.folder, resolve(run.folder, String(a.file_path))).replaceAll('\\', '/');
        if (at && !/^(?:\.\.|[a-z]:)/i.test(at) && !files.has(at)) { files.add(at); fresh.set(d.callId, at); }
        row({ acted: !!goal.acted || SHELL.includes(d.name), lastCall: clean(`${d.name} ${a.command ?? a.file_path ?? ''}`).slice(0, 600) });
      } else if (e.type === 'tool/result' && d.message?.isError && d.error?.code !== 'ABORTED' && files.delete(fresh.get(d.message.toolCallId))) row({});
    };
    const ended = async (phase, r, seen = { taken: false, requestId: `goal-${goal.id}` }) => { await close(run, goal).catch(e => log(`goals · ${e.message}`)); return { end: 'ended', phase, ...r, ...seen }; };
    if (goal.result?.label || goal.result?.code) return ended(goal.result.label ? 'complete' : 'blocked', goal.result);      // only the row of the end is missing: the bridge may have forgotten the session, and a new one would work again
    let out;
    try {
      out = await agent.runTurn({
        chatId, workspacePath: run.folder, ...run.opts, images, history: [], onFrame: () => {}, signal: AbortSignal.abort(),      // a page joins by /api/chat/attach
        goal: { owner: run.chat, preset: 'goal', objective: quote(goal.text, 1000) || 'Goal', onEvent, onCall, closing,
          set: { cwd: run.folder, card, later, built, moved, look, strict, check: goal.check, all: goal.all, by: goal.by, old, max, manual: run.opts.mode === 'manual', ...(versions && { versions, aside, known, whose, byModel: goal.byModel }), calls: goal.partSteps ?? 0, start: goal.start, level: goal.level ?? null, stand: !!goal.stand, claimed: goal.claimed, files: [...files], acted: !!goal.acted, ...(goal.back ? { back: { why: goal.back, lastCall: goal.lastCall } } : {}) },
          settled: c => c.phase === 'complete' || c.phase === 'blocked' },      // the goal ended, the app did not hear it any more: no model call
      });
      if (out.ended) out = { ...out, ...await out.ended };
    } catch (e) { return { end: 'broken', by: 'engine', reached, why: quote(clean(e.message), 160) }; }
    const seen = { taken: !!out.taken, requestId: out.requestId ?? `goal-${goal.id}` }, broken = (by, why, more) => ({ end: 'broken', by: by === 'engine' && limit || by, reached, why: quote(clean(why), 160), ...more, ...seen }), told = why => (reached || !failed ? why : 'The goal could not be started') + (failed ? `: ${failed}` : '');
    const o = await agent.goalOutcome(chatId).catch(() => null), phase = o?.goal?.phase, blocked = o?.goal?.blockedReason;
    // A Harness that came back in between does not know the words of the end any more: they stand in the row since before.
    const words = goal.result ?? o?.state; if (phase === 'complete' ? words?.label : phase === 'blocked' && words?.code) return ended(phase, words, seen);
    if (agent.status().paused) return broken('app', 'Strata was updated');      // prepareForUpdate stops every turn: that was not the person
    if (out.stalled) return broken('engine', 'The model stopped answering');      // the watchdog of the bridge ended the turn, not the person
    if (out.cancelled || (phase === 'paused' && !out.guarded && out.reason?.kind === 'aborted')) return { end: 'stopped', ...seen };
    if (out.error || out.failure) return broken(o ? 'engine' : 'process', out.failure ?? 'The goal could not be started');
    if (!phase) return broken('process', 'The coding assistant stopped');
    if (phase === 'paused' && out.guarded) return ended('blocked', { ...o.state, progress: false, code: 'loop', why: blocked?.message ?? '' }, seen);
    if (phase === 'paused') return broken('engine', told('The model did not answer'));      // the bridge paused it after a long outage (armSettle)
    if (phase === 'active') return broken('engine', told('A reply was cut off or failed'));
    return broken('engine', blocked?.message ?? 'The end of the goal is not known', { fresh: true });      // closed without a word of the plugin: only a new session goes on
  }
  return { runGoal, clean, ahead: run => agent.goesFirst?.(run.opts?.choice) ?? null, leaveGoal: close, stopGoal: async (run, goal) => { if (goal) await agent.stop(goalChat(goal)); } };
}
