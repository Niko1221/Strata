/** Keeps a turn open while its background commands or helpers still work, holds back repeated looks, and brings the end of helpers and commands to the chat. */
import { createHash, randomUUID } from 'node:crypto';
import { textCall } from '../dead-reply.mjs';
import { friendlyFailure } from '../events.mjs';
import { argumentsOf, onlyLooks, withoutFile } from '../progress-guard.mjs';
import { TASK_LIMIT_MS } from '../../tasks.mjs';
import { PAID_REFUSAL } from './strata-models.mjs';

export const name = 'strata-hold';
export const inject = ['jobs'];
const live = job => job.status === 'running' || job.status === 'stopping';
/** Calls that only look. A turn with nothing else in it has done nothing but wait. */
const LOOKS = new Set(['job_output', 'job_list', 'get_goal', 'update_goal', 'todo_write']);
const SHELL = new Set(['bash', 'pwsh']), REPEATS = new Set(['read', 'grep', 'glob', ...SHELL]);

/** What this turn did last: 'silent' (no call at all), 'waited' (only looked), 'started' (one of these commands), 'worked'.
 *  No list of words can tell a look from work, the repetition does: a shell command, read, grep or glob is work the first time, and a look when a later round makes it again and nothing was changed in between.
 *  `looked`: such a call -> what it showed last. `probed`: the turn made one again. `news`: it showed something else than the last time. */
function lastDeed(log, jobs, looked) {
  const turn = turnOf(log), shown = new Map(turn.flatMap(({ type, data }) => type === 'tool/result' ? [[data?.message?.toolCallId, withoutFile(textOf(data?.message))]] : [])), seen = new Map();
  let deed = 'silent', news = false, probed = false;
  for (const { type, time, data } of turn) {
    if (type !== 'tool/call') continue;
    if (deed === 'silent') deed = 'waited';
    const { name, arguments: given, callId } = data ?? {}, args = argumentsOf(given);
    if (LOOKS.has(name)) continue;
    const repeats = REPEATS.has(name) && !args?.run_in_background, key = JSON.stringify([name, SHELL.has(name) ? args?.command : args]), text = shown.get(callId);
    if (repeats && looked.has(key)) { probed = true; news ||= looked.get(key) !== text; }
    else if (jobs.some(job => job.startedAt >= time)) deed = 'started';
    else if (deed !== 'started' || !repeats) deed = 'worked';   // a first look at the command just started is still its start
    if (repeats) seen.set(key, text); else { looked.clear(); seen.clear(); }
  }
  for (const [key, text] of seen) looked.set(key, text);
  return { deed, news, probed };
}
const turnOf = log => log.slice(log.findLastIndex(e => e.type === 'turn/start') + 1);
const textOf = message => (message?.content ?? []).filter(b => b.type === 'text').map(b => b.text).join('\n').trim();
/** The goal of a step behind the first one, or of one that is tried again (plan.mjs and plan-brief.mjs write it). */
const LATER_STEP = /^Overall aim: [^]*?\b(?:(?:You are on|Current) step (?!1 )\d+ of \d+|The last try of this step was not accepted): /;
/** Since when this run of goal rounds goes on: after the last message of the person that was neither in a round nor in the turn in which the model made the goal. The goals of the steps
 *  of a list are one run, also over a turn between them that only a notice opened. Any other goal made between two turns is a new one of the person. */
function runSince(log) {
  let since = Infinity, round = false, person = false, open = true;
  for (let i = log.length - 1; i >= 0; i--) {
    const { type, data } = log[i], kind = type === 'user/message' && data?.source?.kind, made = type === 'goal/change' && data?.operation === 'create';
    if (made && !open && !LATER_STEP.test(data.goal?.objective)) break;
    if (type === 'turn/end') { round = person = false; open = true; }
    else if (kind === 'goal' || made) round = true;
    else if (kind === 'user') person = true;
    if (type !== 'turn/start') continue;
    open = false;
    if (round) since = log[i].time; else if (person) break;
    round = person = false;
  }
  return since;
}
const written = jobs => jobs.map(job => job.output?.total ?? 0).join();
/** The words of a text; a tick or a cross says as much as a word. */
const wordsOf = text => new Set(text.toLowerCase().match(/[\p{L}\p{N}]+|[\p{So}√×]/gu));
const lastReply = agent => agent.session.log?.findLast(e => e.type === 'assistant/message');
/** The tool that a text calls instead of answering, or null. */
const calls = (agent, text) => textCall(text, (agent.session.requestHeader?.()?.tools ?? []).map(t => t.name));
/** The helpers of a chat that started and never told it their end. Only the end of the Harness leaves no notice, Stop leaves one. */
function unheard({ log = [], inheritedEventCount = 0 }) {
  const open = new Set();
  for (const { type, data } of log.slice(inheritedEventCount)) {   // a branch of another chat begins with the log of that chat
    if (type === 'tool/result') { const id = /^(?:started subagent|message delivered to agent) ([0-9a-f-]{36})/.exec(textOf(data.message))?.[1]; if (id) open.add(id); }
    for (const { source } of type === 'agent/inbox/spliced' ? data.inserted : type === 'user/message' ? [data] : []) for (const id of source?.kind === 'subagent-settled' ? [source.senderSessionId] : source?.helpers ?? []) open.delete(id);
  }
  return [...open];
}
/**
 * What waits for a chat or a helper when the app is closed is read when it goes on. Windows ends the Harness from outside, and all of it stays in the log. Linux and macOS end it with a
 * signal: it then would cancel its inbox for good (dsh-agent-loop, cancel). Stop takes messages out one by one (agent-bridge.mjs, dropWaiting): they do not come back.
 */
function keepWaiting(agent) {
  const cancel = agent.cancel;
  agent.cancel = function (cause, options) { if (cause?.kind === 'disposed') this.inbox.clear = () => {}; return cancel.call(this, cause, options); };   // cancel itself forgets that a message wanted to wake the chat
}
const named = job => JSON.stringify(String(job.label ?? '').replace(/\s+/g, ' ').slice(0, 120));

/**
 * How long a turn waits.
 * A goal round that worked goes to the next one at once. One that ended with the start of a command waits `shortMs`, once for each command: most end by then. One that only waited
 * waits 1, 2, 4, 8, then `maxMs`. So a server costs a goal a minute and a long build few requests. A look with news makes these waits grow four times slower. New words of the person, a
 * new goal and Resume begin with a minute again. The bridge ends a goal after four idle rounds in a row: rounds in which its commands wrote nothing for a whole `maxMs`, or beside commands of an earlier message alone every
 * one without news (a build can end meanwhile, and the server of another day holds nobody for long).
 * A helper or a task ends with its turn, and its commands with it: after `shortMs` it is told so, once for each command, while the time limit of a task leaves room for a wait and a report.
 * A command that is ended all the same is named to the chat of the helper (below) and in the report of the task (agent-bridge.mjs, stillRunning).
 */
export function apply(ctx, { shortMs = 60_000, maxMs = 600_000, taskMs = TASK_LIMIT_MS - 120_000 } = {}) {   // taskMs: two minutes stay for the report
  const states = new WeakMap();   // agent -> { run: goal and revision, seen: the commands it has waited for, looked: its looks, waits: rounds in a row that only waited (one with news is a quarter), total: what its commands had written then, tell, idle }
  const running = agent => ctx.jobs.list(agent.id).filter(job => job.owner === agent.id && live(job));
  // What a command left running (an editor, a server) ends with the Harness. The host hears how much still runs, and lets the Harness rest only after that.
  ctx.inject?.(['subprocess'], ({ subprocess }) => {
    const { spawn } = subprocess; let count = 0;
    const tell = more => { count += more; process.send?.({ type: 'strata/programs', count }, () => {}); };
    subprocess.spawn = function (spec) {
      const handle = spawn.call(this, spec); tell(1);
      handle.done.catch(() => {}).then(() => handle.waitForExit()).catch(() => {}).then(() => tell(-1));
      return handle;
    };
    ctx.on('dispose', () => { subprocess.spawn = spawn; });
  });
  ctx.on('agent/created', ({ agent }) => { keepWaiting(agent); });
  ctx.on('agent/turn-stopping', async ({ agent, signal }) => {
    if (String(agent.id).startsWith('session-goal-')) return;                       // plugins/strata-goal.mjs waits there, with its own limits
    const helper = agent.session.header?.origin === 'subagent', ends = helper || String(agent.id).startsWith('session-task-');
    const goal = () => { const g = ctx.get('goals')?.get(agent); return g?.phase === 'active' && g.activation === 'armed' ? g : null; }, begun = ends ? null : goal(), objective = begun?.objective;
    if (!ends && !begun) return;
    const log = agent.session.log ?? [], last = lastReply(agent)?.data;
    if (/"max-tokens"/.test(JSON.stringify(last?.stream?.slice(-4) ?? ''))) return;   // a reply that was cut is corrected first
    const said = textOf(last?.message);
    if (!ends && said && calls(agent, said)) return;   // a call written as text again: the next round asks for it at once
    const nothingNew = () => !signal.aborted && !agent.inbox.nextStep.length && !agent.inbox.nextTurn.length, pause = (ms = 200) => new Promise(r => setTimeout(r, ms));
    if (begun) {   // the goal cannot be called complete in a turn that the report of a helper opens
      let over = false;
      const work = Promise.resolve(ctx.get('subagents')?.waitForChildren(agent)).then(had => had && pause(500)).catch(() => {}).then(() => { over = true; });   // the report comes just after the end
      do await Promise.race([work, pause()]); while (!over && nothingNew() && goal()?.objective === objective);
      if (!nothingNew()) return;
    }
    let jobs = running(agent), earlier = false;
    if (jobs.some(job => job.startedAt < begun?.createdAt)) {
      const since = Math.min(begun.createdAt, runSince(log)), own = jobs.filter(job => job.startedAt >= since);
      if (own.length) jobs = own; else earlier = true;
    }
    const run = begun?.id + '/' + begun?.revision, before = states.get(agent), state = before?.run === run ? before : { run, seen: new Set(), looked: new Map(), waits: 0, spared: 0 };
    states.set(agent, state);
    const { deed, news, probed } = ends ? { deed: 'ends' } : lastDeed(log, jobs, state.looked), waited = deed === 'waited' || deed === 'silent';
    if (!waited) { state.waits = 0; jobs = deed === 'worked' ? [] : jobs.filter(job => !state.seen.has(job.id)); }
    if (!ends && turnOf(log).some(e => e.type === 'user/message' && e.data?.source?.kind === 'user')) { state.waits = 0; if (waited) return; }   // what the model promised the person comes next
    if (!jobs.length) return;
    const root = helper ? ctx.get('agents')?.get(agent.session.header.parentSession) : agent;   // a helper has no helpers of its own
    const left = String(root?.id).startsWith('session-task-') ? (root.session.log.find(e => e.type === 'turn/start')?.time ?? Date.now()) + taskMs - Date.now() : Infinity;   // a task has a time limit, and its helpers have the same
    const ms = Math.min(maxMs, left, waited ? shortMs * 2 ** state.waits : shortMs), until = Date.now() + ms;
    const output = () => written(running(agent).filter(job => jobs.some(j => j.id === job.id)));
    // Not jobs.wait: a waited end sends no notice, and the model was told to expect it.
    const still = () => { const now = new Set(running(agent).map(job => job.id)); return jobs.every(job => now.has(job.id)) && (ends || goal()?.objective === objective); };   // the person may end or change the goal meanwhile
    let begin = state.total;   // a server logs the request with which the model looks at it, perhaps a moment later: that is no news
    while (Date.now() < until && nothingNew() && still()) { await pause(); if (probed && Date.now() <= until - ms * 0.9) begin = output(); }
    if (signal.aborted || Date.now() < until || !still()) return;
    for (const job of jobs) state.seen.add(job.id);
    if (ends) {
      const each = Math.floor(Math.min(maxMs, (left - ms) / jobs.length)), [first, ...more] = jobs.map(job => JSON.stringify(job.id));
      if (each < shortMs) return;   // too little time is left for a wait and a report
      return agent.steer({ id: randomUUID(), role: 'user', source: { kind: name }, content: [{ type: 'text', text: `Still running in the background: ${jobs.map(job => `${named(job)} (job ${job.id})`).join(', ')}. ${more.length ? 'They are' : 'It is'} stopped as soon as you finish. If ${more.length ? 'their' : 'its'} result is needed, wait for it now: job_output with job_id ${first}, wait true, timeout_ms ${each}${more.map(id => `, then the same with job_id ${id}`).join('')}. If not, ${helper || !said ? 'write your whole report again' : 'what you have written stays in the report: add only what is missing'}. Do not start ${more.length ? 'them' : 'it'} again.` }] });
    }
    if (waited) {   // such a round is none of those that the goal may take
      state.waits += news ? 0.25 : 1; state.spared++; const g = goal();
      if (g?.roundsStarted >= g?.maxGoalRounds) try { const { id, revision } = ctx.get('goals').edit(agent, { id: g.id, revision: g.revision }, { maxGoalRounds: g.maxGoalRounds + state.spared }); state.run = id + '/' + revision; state.spared = 0; } catch { /* it ends at its limit */ }
    }
    const total = output(), quiet = !news && total === begin;
    state.total = total; state.tell = true; state.idle = earlier ? deed === 'silent' || quiet : ms === maxMs && quiet;
  });
  // The same calls again and again in one round, also by turns, beside a command of the goal: when the last three answers were the same, each waits first, 2, 4, 8 seconds up to a
  // minute, or until a command ends. A call that brings news is never held back. Behind one that is no look all count from the beginning (a key that is pressed and the page behind it).
  const made = new WeakMap();   // agent -> its calls of this round: how often with the same answer (times), and that answer (shown)
  const looks = exec => LOOKS.has(exec.name) || (SHELL.has(exec.name) ? onlyLooks({ name: exec.name, args: exec.arguments }) : REPEATS.has(exec.name)), keyOf = exec => JSON.stringify([exec.name, SHELL.has(exec.name) ? exec.arguments?.command : exec.arguments]);
  ctx.on('tools/pre-execute', async (exec, next) => {
    const { agent, signal } = exec; if (!agent || ctx.get('goals')?.get(agent)?.activation !== 'armed') return next();
    if (exec.name === 'update_goal') return next();
    const key = keyOf(exec), did = made.get(agent) ?? { times: new Map(), shown: new Map() }, { times } = did, n = (times.get(key) ?? 0) + 1;
    made.set(agent, did);
    if (!times.has(key) && !looks(exec)) for (const k of times.keys()) times.set(k, 0);
    times.set(key, n);
    const jobs = n > 3 ? running(agent).length : 0, until = Date.now() + Math.min(shortMs, 1000 * 2 ** (n - 3));
    while (jobs && !signal?.aborted && Date.now() < until && !agent.inbox.nextStep.length && running(agent).length >= jobs) await new Promise(r => setTimeout(r, 200));
    return next();
  });
  ctx.on('tools/post-execute', (exec, result, next) => {
    const did = made.get(exec.agent), key = did && keyOf(exec);
    if (!did?.times.has(key)) return next();
    const text = createHash('sha1').update(JSON.stringify((result.content ?? []).map(b => (typeof b?.text === 'string' ? withoutFile(b.text) : b)))).digest('hex');
    const news = did.shown.has(key) && did.shown.get(key) !== text;
    did.shown.set(key, text);
    if (news) { if (!looks(exec)) for (const k of did.times.keys()) did.times.set(k, 0); did.times.set(key, 1); }
    return next();
  });
  // The chat gets only the last message of a helper: often one short sentence, when the turn went on behind the report. So what it wrote before that stands in the notice too,
  // and which of its commands were ended together with it: the sentence may promise their result.
  const ended = new Map(), words = new Map(), opened = new WeakMap();   // helper -> names of its commands, helper -> its texts, agent -> its last reply from before
  ctx.jobs.events.subscribe({ owners: 'all' }, ({ type, cause, job }) => { if (type === 'settled' && cause === 'teardown' && job.owner) ended.set(job.owner, [...ended.get(job.owner) ?? [], named(job)]); });
  // Why a helper failed: the notice of the Harness only says that it did, and its session is closed by then. strata-models.mjs tells its own refusal itself.
  const failed = new Map();   // helper -> the failure its last turn ended with
  ctx.on('session/event', (session, { type, data }) => {
    if (type !== 'turn/end' || session.header?.origin !== 'subagent') return;
    if (data.reason?.kind === 'error' && !PAID_REFUSAL.test(data.reason.error?.message ?? '')) failed.set(session.id, data.reason.error); else failed.delete(session.id);
  }, { global: true });
  // Put into the notice while it waits in the inbox: it is on the disk then, and the same helper may get its next task before the chat reads it.
  ctx.on('agent/inbox/inserted', ({ agent, message }) => {
    const id = message.source?.kind === 'subagent-settled' && message.source.senderSessionId, names = ended.get(id), later = [wordsOf(textOf(message))];
    const lines = [...words.get(id) ?? []].reverse().filter(text => { const own = wordsOf(text), again = later.some(all => own.isSubsetOf(all)); later.push(own); return !again; }).reverse().map(text => `Earlier it had written:\n${text}`);   // not what it has written again
    if (names) lines.push(`Its background command ${names.join(', ')} still ran when it finished, so it was stopped before its end. No result of it will come.`);
    if (failed.has(id)) lines.push(`The reason: ${friendlyFailure(failed.get(id))}`);
    ended.delete(id); words.delete(id); failed.delete(id);
    if (lines.length) agent.inbox.replace(message.id, { ...message, content: [...message.content, ...lines.map(text => ({ type: 'text', text: `\n${text}` }))] });
  });
  ctx.on('agent/pre-step', async ({ agent, step }, next) => {
    if (step === 1) made.delete(agent);
    const helper = agent.session.header?.origin === 'subagent', last = lastReply(agent), message = last?.data.message, said = textOf(message), first = !opened.has(agent);
    if (first) { opened.set(agent, last); ended.delete(agent.id); words.delete(agent.id); }   // a helper that is opened again: its last end brought no notice
    else if (helper && said && last !== opened.get(agent) && !message.content.some(b => b.type === 'tool-call') && !calls(agent, said)) words.set(agent.id, (words.get(agent.id) ?? new Set()).add(said));
    const decision = await next();
    if (!first || helper || decision.kind !== 'enter') return decision;
    const helpers = unheard(agent.session).filter(id => !ctx.get('agents')?.get(id));
    if (!helpers.length) return decision;
    const text = `The assistant was closed or restarted before helper ${helpers.join(', ')} finished: no report will come from there, and background commands of that helper have ended. If the work is still needed, continue it with send_message to that agent_id.`;
    return { ...decision, messages: [{ id: randomUUID(), role: 'user', source: { kind: name, helpers }, content: [{ type: 'text', text }] }, ...decision.messages] };
  });
  // After Stop the end of a command or a helper wakes nobody. The host says so with /strata-rest {may: commands that wake it all the same, over: the message that was stopped}, and with null that the rest is
  // over. A turn with nothing else in it ends before its first request. The next message of the person or a round of a goal ends the rest; the host tells the model then what ended.
  const resting = new Map(), NOTICES = new Set(['tool-jobs', 'subagent-settled']);
  ctx.inject?.(['commands'], ({ commands }) => {
    commands.register({ definitionId: 'strata-rest', name: 'strata-rest', description: 'Nothing wakes the chat until the next message', recordInput: false, input: { hint: 'commands' },
      handler: ({ agent, rawInput }) => { const rest = JSON.parse(rawInput); if (rest) resting.set(agent.id, rest); else resting.delete(agent.id); return { kind: 'success', text: 'ok' }; } });
  });
  ctx.on('agent/pre-step', async ({ agent, messages, step }, next) => {
    const rest = step === 1 && resting.get(agent.id);
    if (rest && messages.every(m => NOTICES.has(m.source?.kind) ? !rest.may.some(id => textOf(m).includes(id)) : rest.over && m.source?.rpcId === rest.over)) return { kind: 'reject' };
    if (rest) resting.delete(agent.id);
    return next();
  }, { prepend: true });
  // The round after such a wait reads in one line what still runs.
  ctx.on('agent/pre-step', async ({ agent, step, signal }, next) => {
    const decision = await next(), state = states.get(agent);
    if (!state?.tell || step !== 1 || signal.aborted || decision.kind !== 'enter' || !decision.messages.some(m => m.source?.kind === 'goal')) return decision;
    state.tell = false;
    const lines = running(agent).slice(-3).map(job => `${named(job)} (job ${job.id}, for ${Math.max(1, Math.round((Date.now() - job.startedAt) / 60_000))} min)`);
    if (!lines.length) return decision;
    const text = `Still running in the background: ${lines.join(', ')}. Do not start it again. Do other work now, or look at it with job_output. You are told when it ends. If it is meant to go on running, such as a server, and the work is done, mark the goal complete.`;
    return { ...decision, messages: [{ id: randomUUID(), role: 'user', source: { kind: name, idle: state.idle }, content: [{ type: 'text', text }] }, ...decision.messages] };
  });
}
