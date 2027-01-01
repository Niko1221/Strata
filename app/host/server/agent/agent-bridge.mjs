/**
 * The agent bridge: Strata chats as Harness sessions.
 *
 * It owns the pinned Harness process (one, started when it is needed, restarted only when a route it needs changed), the saved map of
 * chats to sessions, one `session/follow` stream for each live turn (projected into the NDJSON frames of the page), the approvals, and
 * Stop: `session/cancel` for one session, resolved only once the turn has really ended.
 *
 * It never falls back to another model (a missing route is a typed error), never stops a chat by killing the Harness (that would end
 * every other chat), and holds no secret outside the environment of the agent process it starts.
 */
import { existsSync, mkdirSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { openSessionOwnership } from './session-ownership.mjs';
import { join, resolve } from 'node:path';
import { homedir, tmpdir } from 'node:os';
import { setTimeout as sleep } from 'node:timers/promises';
import { fileURLToPath } from 'node:url';
import { createHash, randomUUID } from 'node:crypto';
import { jsonFile, readJsonOrSetAside, replaceFile } from '../atomic-file.mjs';
import { removeOldCheckpoints, saveCheckpoint, workspaceState } from './update-checkpoint.mjs';
import { conversationHandoff } from './handoff.mjs';
import { approvalVersion } from './approval-version.mjs';
import { setArchived } from './strata-runtime.mjs';
import { GatewayClient } from './gateway-client.mjs';
import { keysIn } from './check-runner.mjs';
import { serveGoals } from './goal-link.mjs';
import { HarnessProcess, resolveHarness, redact, removeRecordFile, stopStaleAgent, settleStaleAgent, confirmedOffline } from './harness-runtime.mjs';
import { StatusReporter } from './status.mjs';
import { McpTaskManager } from './mcp-tasks.mjs';
import { shippedCatalog } from './shipped-models.mjs';
import { checkRuleFiles } from './rule-files.mjs';
import { buildProfile, routeFor, MODE_PRESETS, modeOf, narrower, effortOf, localOutputBudget, compactionThreshold, mcpSkippedNotices } from './profile.mjs';
import { JOB_LOST, TurnProjector, jobEnd, parseArguments as parseArgs, serverWords } from './events.mjs';
import { followSession } from './session-follow.mjs';
import { requestReceipts } from './request-receipts.mjs';
import { ChildProjector } from './children.mjs';
import { nearestBudget } from './llm-shape.mjs';
import { DeliverableTracker, ActivityGroups, FolderClaims, isWithin } from './deliverables.mjs';
import { SkillsUsed, skillInfoFrom } from './skills-used.mjs';
import { turnEngineSpeed } from './engine-speed.mjs';
import { engineKeepsTurnAlive } from './engine-progress.mjs';
import { TurnGuard, GoalGuard, guardNote, GUARD_NOTES, BACKGROUND_JOB_NOTE, CONTINUATION_PROMPTS, BackgroundJobTracker, endsWithAnnouncementColon, formatTurnGuardLog, cutCall, searchLimited } from './turn-guard.mjs';
import { ProgressGuard } from './progress-guard.mjs';
import { requirementOf, StepEvidence } from './plan-brief.mjs';
import { cutNotice, cutNudge } from './reply-cut.mjs';
import { chatRest } from './chat-rest.mjs';
import { line as keyed, linesOf, says } from './say.mjs';
import { MarkerStore, MAX_TOOL_FIXES, FIXING_STATUS, correctionText, endNote } from './tool-fix.mjs';
import { textCall } from './dead-reply.mjs';
import { BOX_NOTE, GoalProof, isCheck, jobNoticed } from './goal-proof.mjs';
import { namesIn } from './plugins/strata-results.mjs';
import { fitRules } from './plugins/strata-rules.mjs';
import { watchForWake } from './wake-watch.mjs';

/**
 * Which provider a turn talks to. A route the app can forward (a local model, an OpenAI-style server on this computer or network) goes
 * through the host's forwarding endpoint, which reads whether a tool call could not run and adds the person's Response settings.
 * `STRATA_AGENT_FORWARD=0` forwards only while a setting differs. A cloud route is never forwarded.
 */
export function agentProvider(route, { budget = 0, sampling = null, forwardAlways = true } = {}) {
  return route.shaped && (forwardAlways || budget || sampling) ? route.shaped[budget] ?? route.route : route.route;
}

/** How often one turn asks the agent to carry on after a reply that the length limit cut. */
export const MAX_RECOVERY_PROMPTS = 2;
/** Replies the agent started by itself that ended while no page was attached: so many are kept per chat until a page takes them. */
export const WOKEN_KEPT = 8;
import { buildAnswer, parseQuestions, skippedAnswer } from './user-questions.mjs';
import { BASE_TOKENS, COUNT_ABOVE_CHARS, FIT_TEXT, countTokens, decideFit, fill, grouped } from './context-fit.mjs';
import { countTokens as aboutTokens, cutMiddle } from './context-budget.mjs';
import { PlanStore, planPrompt, parsePlan, parsePoints, stepIn, stepObjective, stepLine, firstSentence, stepSummary, planAsPrompt, editedSteps, planView, researchPrompt, researchWritePrompt, RESEARCH_NUDGE, parseSources } from './plan.mjs';

/** A failure the person can read: `message` is a plain sentence with the next step, `details` the technical text without secrets. */
export class AgentUnavailable extends Error {
  constructor(message, code = 'agent-unavailable', details = null) { super(message); this.name = 'AgentUnavailable'; this.code = code; this.details = details; }
}

/** The plain sentence for a raw agent failure text, whatever produced it. */
export function plainAgentFailure(raw) {
  const text = String(raw ?? '');
  if (/did not print its address|exited during start|could not start|ECONNREFUSED.*127\.0\.0\.1|refused the launch token|socket/i.test(text)) return 'The coding assistant could not start. Try again. If it keeps happening, close and reopen Strata.';
  if (/process stopped|lost the session stream|stream did not open|session stream/i.test(text)) return 'The coding assistant stopped unexpectedly. The answer is incomplete. Check your workspace before repeating an action.';
  if (/did not accept the message/i.test(text)) return 'The coding assistant did not take this message. Send it again in a moment.';
  return text;
}

/**
 * A failure thrown while a turn starts, as `{ message, details, code }` for the chat's error card. The agent's own errors read like
 * `session/create: tool-bash (...): waiting for shell ...`: they are shown only behind Details.
 */
export function plainTurnFailure(err) {
  const raw = String(err?.message ?? err ?? '');
  const details = typeof err?.details === 'string' && err.details ? err.details : raw;
  if (err instanceof AgentUnavailable) return { message: err.message, details, code: err.code ?? 'AGENT_ERROR' };
  if (err?.code === 'agent-preset/invalid' || /waiting for (shell|subprocess|ptcRuntime|workflowEngine|sandbox)|failed to import|did not activate/i.test(raw)) {
    return { message: 'The coding assistant is missing a part it needs, so it cannot work on files yet. Close and reopen Strata. If it keeps happening, reinstall Strata. Chatting without tools still works.', details, code: 'AGENT_INCOMPLETE' };
  }
  if (/^[a-z][a-z-]*\/[a-z][a-z-]*: /i.test(raw) || /^(gateway|rpc)/i.test(raw)) {
    return { message: 'The coding assistant could not start this message. Try again. If it keeps happening, close and reopen Strata.', details, code: err?.code ?? 'AGENT_ERROR' };
  }
  return { message: plainAgentFailure(raw), details, code: err?.code ?? 'AGENT_ERROR' };
}

/** What session/create answers until all plugins of the Harness are up; "never started" comes on a busy PC. */
const STARTING_UP = /waiting for (shell|subprocess|ptcRuntime|workflowEngine|sandbox)|: never started/i;

/** A call that a time limit or a stop ended before its answer, here or inside the Harness (which sends only the text of it). */
const cutShort = e => e?.name === 'AbortError' || e?.name === 'TimeoutError' || /\boperation was aborted\b/i.test(String(e?.message ?? ''));
/** A call to the agent's gateway that never got an answer, as opposed to an answer that said no. */
export function agentUnreachable(e) {
  const code = e?.cause?.code ?? e?.code;
  return (e instanceof TypeError && /fetch failed/i.test(String(e.message))) || cutShort(e)
    || ['ECONNREFUSED', 'ECONNRESET', 'EPIPE', 'UND_ERR_SOCKET', 'UND_ERR_CONNECT_TIMEOUT', 'gateway/not-connected'].includes(code);
}

/**
 * Create a Harness session. The first message after a start can arrive before the plugins are up: that is asked again every `retryMs` for
 * up to `readyMs`, any other error is thrown at once. Returns null when `cancelled()` turns true while waiting.
 */
export async function createSessionWhenReady(create, { readyMs = 60_000, retryMs = 1_500, onWait = () => {}, cancelled = () => false, now = Date.now } = {}) {
  const until = now() + readyMs;
  for (;;) {
    try { return await create(); } catch (e) {
      const text = String(e?.message ?? e ?? '');
      if (!STARTING_UP.test(text)) throw e;
      if (now() >= until) throw new AgentUnavailable('The assistant could not start. Try again in a moment.', 'AGENT_NOT_READY', text);
      onWait();
      await new Promise(r => setTimeout(r, retryMs));
      if (cancelled()) return null;
    }
  }
}

/** Attached pictures (data addresses) as the Harness's image prompt parts. */
export function imageParts(images) {
  return (Array.isArray(images) ? images : []).map(i => {
    const m = /^data:(image\/(?:png|jpeg|webp));base64,(.+)$/.exec(String(i?.url ?? ''));
    return m ? { type: 'image', mediaType: m[1], data: m[2], name: String(i.name ?? 'Picture').slice(0, 120) } : null;
  }).filter(Boolean);
}

/**
 * How long one turn watchdog timer waits, in ms, from the app's environment (#3886): `STRATA_STALL_MINUTES`
 * for model silence, `STRATA_STALL_TOOL_MINUTES` for a running tool, `STRATA_STALL_LIVE_MINUTES` for the
 * turn never reaching the page. The value is plain minutes; 0 or negative never ends the turn, unset and
 * garbage keep the shipped default. A bridge argument, when given, outranks the environment.
 * @param {NodeJS.ProcessEnv} env
 * @param {string} name
 * @param {number} defaultMin
 * @returns {number} the limit in ms; Infinity means the watchdog never cuts this way
 */
export function envStallMs(env, name, defaultMin) {
  const raw = env?.[name];
  if (raw === undefined || String(raw).trim() === '') return defaultMin * 60_000;
  const min = Number(raw);
  if (!Number.isFinite(min)) return defaultMin * 60_000;
  return min <= 0 ? Infinity : min * 60_000;
}

/** A timer that never keeps the process alive by itself. */
const after = (ms, fn) => { const t = setTimeout(fn, ms); t.unref?.(); return t; };
function beforeAbort(work, signal) {
  signal.throwIfAborted();
  return new Promise((resolve, reject) => {
    const abort = () => reject(signal.reason);
    signal.addEventListener('abort', abort, { once: true });
    Promise.resolve().then(() => {
      signal.throwIfAborted();
      return work();
    }).then(resolve, reject).finally(() => signal.removeEventListener('abort', abort));
  });
}
/** Small files that the Harness writes for itself, and what a whole one looks like. The second holds the secret of its own page, no keys of models. */
const HARNESS_FILES = [['storages/workspace.json'], ['.credentials.yaml', { parse: text => !text || /^(?:[^\0]*\n)?\w+:[^\0]*\n$/.test(text), valid: Boolean }],
  ['profiles/web/package.json', { valid: v => Array.isArray(v?.dsh?.profile?.bundles) }]];
/** The app's own host folder: files of an answer are never there. */
const HOST_DIR = fileURLToPath(new URL('../..', import.meta.url));

/**
 * What the words after "/goal" ask for: '' (show it), a command, or 'new' (a goal in the person's words).
 * A command counts only on its own ("/goal stop!", "/goal complete it now"). With other words it begins a goal.
 */
export function goalVerb(text) {
  const [, first, after] = /^([a-z]*)([\s\S]*)$/i.exec(text), word = first.toLowerCase(), alone = /^(?:(?:the\s+)?goal|it|now|please|[\s.!])*$/i.test(after);
  if (word === 'stop' && alone) return 'pause';
  return !text || (word === 'edit' && !/^\S/.test(after)) || (['clear', 'pause', 'complete', 'status', 'resume'].includes(word) && alone) ? word : 'new';
}

/** Local models whose thinking level is not Medium when the person picked none: [name, architecture, level]. Hy4-Flash knows only Off, High and Max. */
const LOCAL_LEVELS = [[/^hy4\.1-flash/i, 'hy4-flash', 'High'], [/^hy4-flash/i, 'hy4flash', 'High'], [/^(?:muse-glimmer|glimmer-)/i, 'muse-glimmer', 'X-High'], [/^deepseek(?:-v4\.1-flash|41)/i, 'deepseek', 'High'],
   [/^nemochonk/i, 'nemochonk', 'High'], [/^qwen4-35b-a3b/i, 'qwen4exp_q4_lite', 'High'],
  [/^inkling-2-mini/i, 'inkling2_loop', 'Low'], [/^ling-3\.2-air/i, 'ling32', 'Off']];
const deferred = () => { let resolve; const promise = new Promise(r => { resolve = r; }); return { promise, resolve }; };

/**
 * @param {object} options
 * @param {string} options.dataDir          agent state lives in `<dataDir>/agent`
 * @param {() => Array} options.connections  saved API connections WITH their keys (host-internal)
 * @param {() => (string|null)} [options.defaultLocalId]  the local instance the chat runs on: its tool servers are the agent's
 * @param {(work: {chatId:string, instanceId:string, cancel:()=>void}) => (((tokensOut?:number|null, error?:string) => void)|null)} [options.onServe]  work on a local model begins; the function it gives ends it
 */
export function createAgentBridge({ dataDir, lifecycle = () => null, componentsDir = null, bundledDir = null, gate = true, localInstances, connections, tools = () => undefined, defaultLocalId = () => null, skillsDir = () => null,
  onGoal = () => {}, goalNews = () => null, goalOpen = () => false, goalBar = (chatId, goal) => goal, goalFiles = () => null, goalEngine = false,
  onPlan = () => {}, onQueue = () => {}, onWake = () => {}, onMode = () => {}, onCard = () => {}, onHelper = () => {}, onServe = () => null,
  proxyBase = null, searchMock = null, holdMs = null, visualBrowser = () => null, cognitiveMemory = () => null, expertSampling = () => null, engineProgress = () => null, engineGraceMs = 2 * 60 * 60_000, helperLimitMs = () => 0, contextOptimizer = () => null,
  stallMs = undefined, stallToolMs = undefined, env = process.env, log = () => {}, liveMs = undefined, idleMs = undefined, startRuntimeImpl = null,
  startTimeoutMs = 120_000, sessionReadyMs = 60_000, restartWaitMs = 120_000, controlRpcMs = 15_000, helperStopMs = 10_000, jobSettleGraceMs = 1_500 }) {
  // The person can lift the watchdog from the app's environment (#3886); an explicit argument still wins.
  // Defaults match the app's own (stallMs 6 min, stallToolMs 20 min, liveMs 1.5 min) so behavior is unchanged when the env is unset.
  stallMs = stallMs ?? envStallMs(env, 'STRATA_STALL_MINUTES', 6);
  stallToolMs = stallToolMs ?? envStallMs(env, 'STRATA_STALL_TOOL_MINUTES', 20);
  liveMs = liveMs ?? envStallMs(env, 'STRATA_STALL_LIVE_MINUTES', 1.5);
  const boundedRpc = (runtime, method, args, signal = null) => {
    const deadline = AbortSignal.timeout(controlRpcMs), began = performance.now();
    const bounded = signal ? AbortSignal.any([signal, deadline]) : deadline;
    const call = beforeAbort(() => runtime.gw.rpc(method, args, { signal: bounded }), bounded);
    call.then(() => { runtime.silent = null; }, e => { if (e === deadline.reason) void unanswered(runtime, began); else if (!agentUnreachable(e)) runtime.silent = null; });
    return call;
  };
  const cancelWork = (runtime, sessionId, signal) => boundedRpc(runtime, 'session/cancel', { request: { sessionId } }, signal);
  const askLine = (runtime, sessionId, line, signal, submittedAttachments = []) => boundedRpc(runtime, 'commands/execute', { agentId: sessionId, line, submittedAttachments }, signal);
  /** The Harness lives and does not answer: three calls one after the other, then the question whether it is there. It ends as after a crash, and the next call gets a new one. */
  async function unanswered(runtime, began) {
    const s = runtime.silent ??= { n: 0, at: 0 }; if (began < s.at) return; s.at = performance.now(); if (++s.n !== 3) return;
    try { await runtime.gw.connect({ signal: AbortSignal.timeout(controlRpcMs) }); s.n = 0; }
    catch (e) { if (runtime.silent !== s || !runtime.hp.running) return; if (!cutShort(e)) { s.n = 0; return; } log('agent · the Harness does not answer any more: it is ended'); await runtime.hp.stop(); }
  }
  const root = join(dataDir, 'agent');
  const receipts = requestReceipts(root, log);
  const home = join(root, 'home');
  const checkpointDir = join(root, 'update-checkpoints', randomUUID());
  const pauseMarker = join(checkpointDir, 'paused');
  let updatePaused = false, closing = false;   // closing: the app ends
  let preparation;
  let maintenance = null;
  function allowWork(chatId, sessions = true) {
    if (chatId && lifecycle()?.block(chatId)) throw new AgentUnavailable('Restore this conversation before continuing.', 'chat-inactive');
    if (sessions) ownership.ready();
    if (closing) throw new AgentUnavailable('The assistant could not start. Try again in a moment.', 'agent-start-failed');
    if (updatePaused) throw new AgentUnavailable('Agent work is paused for a Strata update. If no update is running, choose Resume agents in the sidebar, or restart Strata.', 'update-paused');
  }
  mkdirSync(root, { recursive: true, mode: 0o700 });
  /** Which chat's file tools wrote which file, for chats that share a folder (#5008). */
  const folderClaims = new FolderClaims();

  /** Where the turn's file tracker must never look (deliverables.mjs). `forbid` folders also switch tracking off when the chat's folder is one of them or inside one. */
  function trackerFolders() {
    const user = env.USERPROFILE ?? env.HOME ?? homedir();
    const forbid = [HOST_DIR, componentsDir, bundledDir].filter(Boolean);
    const exclude = [dataDir, tmpdir(), env.LOCALAPPDATA, env.APPDATA, env.ProgramData, env.ProgramFiles, env['ProgramFiles(x86)'], env.TEMP, env.TMP,
      join(user, 'AppData'), join(user, '.cache'), join(user, '.config'), join(user, '.local'), join(user, 'Library')].filter(Boolean);
    return { forbid, exclude };
  }

  const ownership = openSessionOwnership(root, log, id => {
    const runtime = rt;
    if (runtime?.hp.running) void setArchived((name, args) => boundedRpc(runtime, name, args), id, true).catch(e => log(`agent · could not end the given-up session ${id}: ${e.message}`));
  });
  const sessionMap = ownership.active;

  /** @type {{hp:HarnessProcess, gw:GatewayClient, profile:object, clientId:string|null, generation:number, events:object}|null} */
  let rt = null;
  let generation = 0;
  let lastError = null;
  let starting = null;
  const chats = new Map();         // chatId -> { turn, route, routeGeneration }
  // G-21 (#9656): Ephemeral session-scoped "Allow edits in this chat" grants (never persisted across restarts).
  const chatGrantsPath = join(root, 'chat-grants.json');
  const chatEditGrants = new Map(); // harnessSessionId -> grantedAtMs
  // G-39 (#12470): MCP 2.0 Tasks & live progress manager (heartbeats keep long-running MCP tool turns alive).
  const mcpTasks = new McpTaskManager({
    onHeartbeat: ({ callId }) => {
      for (const c of chats.values()) {
        if (c.turn && !c.turn.finished && (!callId || c.turn.projector?.tools?.has?.(callId))) {
          c.turn.lastActivity = c.turn.heard = Date.now();
        }
      }
    },
  });
  function syncChatGrants() {
    try {
      mkdirSync(root, { recursive: true });
      writeFileSync(chatGrantsPath, JSON.stringify({ grants: Object.fromEntries(chatEditGrants) }), { mode: 0o600 });
    } catch { /* best effort */ }
  }
  function revokeChatEditGrant(chatId) {
    const sid = sessionMap[chatId]?.sessionId;
    if (sid && chatEditGrants.delete(sid)) syncChatGrants();
  }
  syncChatGrants();
  const plans = new PlanStore(join(root, 'plans.json'), { log });
  /** The last known goal of each chat. The Harness answers only while it runs; the bar and Resume need it always. */
  const goals = new PlanStore(join(root, 'goals.json'), { onRead() {
    for (const [chatId, goal] of lateGoals) keepGoal(chatId, goal);
    lateGoals.clear();
    // An open page asked before and heard of none. A goal that changed while the Harness was asked is told already.
    for (const chatId of goals.plans.keys()) { const was = savedGoal(chatId); void goalState(chatId).then(goal => { if (savedGoal(chatId) === was) tellGoal(chatId, goal); }, () => {}); }
  } });
  /** While another program holds goals.json: what became of a goal meanwhile (null: it is over). Saved as soon as the file is read. */
  const lateGoals = new Map();
  const goalsHeld = () => { try { goals.saved.get(); return false; } catch { return true; } };
  const heldGoals = () => new AgentUnavailable('Another program is using the file with your goals. Wait a moment, then try again.', 'file-held');
  const NO_GOAL = 'There is no goal to continue. Start one with /goal followed by what you want done.', noGoal = why => goalsHeld() ? heldGoals() : new AgentUnavailable(why, 'goal-none');
  /** What the proof of a goal must still know after a restart (GoalProof.saved), for each chat. */
  const proofs = jsonFile(join(root, 'goal-proofs.json'), { empty: () => ({}), held: 'goal-proofs.json is held', valid: v => v !== null && typeof v === 'object' && !Array.isArray(v), onRead() {
    for (const [chatId, saved] of lateProofs) { const proof = chats.get(chatId)?.proof; if (proof?.unread) { proof.unread = false; proof.recall(proofs.known()[chatId]); } keepProof(chatId, proof ? proof.saved : saved); }
    lateProofs.clear();
  } });
  /** What these chats did while the file was held. `unread`: a goal that went on without what the file knows of it. */
  const lateProofs = new Map();
  function keepProof(chatId, saved) {
    try {
      const { [chatId]: before = null, ...others } = proofs.get();
      if (JSON.stringify(before) !== JSON.stringify(saved)) proofs.set(saved ? { ...others, [chatId]: saved } : others);
    } catch { lateProofs.set(chatId, saved); }
  }
  function knownProof(chatId, folder) {
    const proof = new GoalProof(folder);
    try { proof.recall(proofs.get()[chatId]); } catch { proof.unread = true; lateProofs.set(chatId, null); }   // onRead gives it the rest
    return proof;
  }
  /** The sentences at the end of a goal stay with it: the bar and "/goal" say the same as the last line of the chat. The chat may have worked on since then, so they say of which moment it is. */
  function ended(chatId, id, said) { const proof = chats.get(chatId)?.proof ?? knownProof(chatId); proof.end = { id, said }; keepProof(chatId, proof.saved); return said; }
  function endOf(chatId, id) { let end = chats.get(chatId)?.proof?.end; try { end ??= proofs.get()[chatId]?.end; } catch { /* held */ } if (end?.id !== id) return {}; const [first, fact, ...more] = end.said, said = fact ? [first, keyed('When the goal ended: {0}', fact), ...more] : end.said; return { why: said.map(l => l.text).join(' '), said }; }
  /** A background command ended while no turn was live: after Pause a red test is still red. */
  function endedBetween(c, data) { endCard(c, data.jobId, jobEnd(data)); c.proof?.observe({ type: 'job/settled', data }); if (c.proof) keepProof(c.id, c.proof.saved); }
  const savedGoal = chatId => goalsHeld() && lateGoals.has(chatId) ? lateGoals.get(chatId) : goals.get(chatId)?.request ?? null;
  function keepGoal(chatId, goal) {
    const saved = goals.get(chatId)?.request;
    if (!goal) { if (saved) goals.clear(chatId, true); }
    else if (JSON.stringify(saved) !== JSON.stringify(goal)) goals.create(chatId, { title: '', steps: [], request: goal }, true);
  }
  const saveGoal = (chatId, goal) => { if (goalsHeld()) lateGoals.set(chatId, goal); else keepGoal(chatId, goal); };
  function tellGoal(chatId, goal) {
    if (chatId.startsWith('goal:')) return;   // goals of the engine have their own rows (goal-chain.mjs)
    saveGoal(chatId, !goal || goal.phase === 'complete' ? null : marked(chatId, goal));
    onGoal(chatId, goal); return goalBar(shown(chatId), goal);   // behind the end of this goal the bar may show a finished list again
  }
  /** `refused`: the step was called complete and the host does not accept it. The Harness says "complete" from then on, and the app may end before the second try begins. */
  const marked = (chatId, { refused, ...goal }) => (chats.get(chatId)?.turn?.unaccepted?.() ? { ...goal, refused: true } : goal);
  /** The person's own rules are longer than this model reads (plugins/strata-rules.mjs): said once for each text and size, also after a restart. */
  const toldRules = new Set();
  function rulesNote(window) {
    let all; try { all = readFileSync(join(home, 'person-rules.md'), 'utf8').replace(/^\uFEFF/, '').trim(); } catch { return null; }
    const { text, cut } = fitRules(all, window);
    return cut ? rulesCut(RULES_CUT, `${text.length}/${short(all)}`, text.length, all.length) : null;
  }
  /**
   * The same for AGENTS.md and CLAUDE.md of the project. The Harness says at the head of what it gives the model what did not fit, in bytes.
   * Said once for each file and size of the window: the assistant may add a line to it in every step.
   */
  function projectRulesNote(text, folder) {
    const [, budget, left] = /^(?:<system-reminder>\s*)?Workspace instruction budget (\d+) bytes: (.*)/.exec(text) ?? []; if (!left) return null;
    let top = folder; while (!existsSync(join(top, '.git'))) { const up = resolve(top, '..'); if (up === top) { top = folder; break; } top = up; }
    const [, cut, all = 0, read = 0] = /(?:^|; )truncated (.*) from (\d+) to (\d+) bytes/.exec(left) ?? [], out = /^omitted (.*?)(?:; truncated |$)/.exec(left)?.[1].split(', ') ?? [];
    const letters = n => Math.round(n * text.length / Buffer.byteLength(text)), names = [...out, ...(cut ? [cut] : [])];
    const whole = out.reduce((n, f) => { try { return n + readFileSync(join(top, f), 'utf8').length; } catch { return n; } }, letters(all));
    return whole > letters(read) ? rulesCut(PROJECT_RULES_CUT, `${budget}/${short(JSON.stringify([top, out, cut]))}`, names.join(', '), letters(read), whole) : null;
  }
  const short = words => createHash('sha256').update(words).digest('hex').slice(0, 16);
  function rulesCut(sentence, key, ...said) {
    const file = join(root, 'rules-told.json');
    let told = []; try { told = JSON.parse(readFileSync(file, 'utf8')); } catch { /* nothing told yet */ }
    if (toldRules.has(key) || (Array.isArray(told) && told.includes(key))) return null;
    toldRules.add(key);
    try { replaceFile(file, JSON.stringify([...(Array.isArray(told) ? told : []).slice(-19), key])); } catch { /* told again after a restart */ }
    const values = said.map(v => (typeof v === 'number' ? grouped(v) : v));
    return { type: 'delta', own: true, text: fill(sentence, values) + '\n\n', key: sentence, values, noteReason: 'rules-cut' };
  }
  /** chatId -> messages typed while a goal ran: [{ id, text, at, deliverAt, held }]. held: Stop, Pause or Remove came first, so they wait for the person. They belong to the chat (shown), also when a session of the engine works for it. */
  const queues = new Map();
  const queueView = chatId => (queues.get(shown(chatId)) ?? []).map(({ id, text, at, deliverAt, held, mode }) => ({ id, text, at, deliverAt, ...(held && { held }), ...(mode && { mode }) }));
  /** The page sends these now. */
  function releaseQueue(chat) { const all = queueView(chat), go = all.filter(m => !m.held), stay = all.filter(m => m.held); if (go.length) { if (stay.length) queues.set(shown(chat), stay); else queues.delete(shown(chat)); onQueue(chat, stay); } return go.map(({ id, text }) => ({ id, text })); }
  const goesOut = chat => queues.get(chat)?.find(m => !m.held);
  function holdQueue(chat) { const all = queues.get(chat) ?? []; if (!all.some(m => !m.held)) return; for (const m of all) m.held = true; onQueue(chat, queueView(chat)); }
  /** Words queued in a narrower mode than the one picked now, or in an unknown one, wait for the person (as after Stop). */
  function holdNarrow(chat, pick) { const waits = pick ? (queues.get(chat) ?? []).filter(m => !m.held && narrower(m.mode, rights(pick)) !== rights(pick)) : []; for (const m of waits) m.held = true; return waits.length > 0; }
  const pending = new Map();   // `${sessionId}:${callId}` -> an approval that waits
  const questions = new Map();   // `${chatId}:${callId}` -> the agent's own question that waits
  const chatOfSession = ownership.currentOwner;
  // A goal of the chain runs in an internal chat of its own (goal-turn.mjs) and goes by the name of the chat it works for (shown).
  // The request id says which of the two is meant (at); without one the chat's own turn comes first.
  const shown = id => chats.get(id)?.owner ?? id;
  const goalChats = id => [...chats.values()].filter(c => c.owner === id);
  const at = (id, requestId) => (requestId === undefined ? !chats.get(id)?.turn && !chats.get(id)?.starting : ![chats.get(id)?.turn?.requestId, chats.get(id)?.startRequestId].includes(requestId))
    ? goalChats(id).find(c => (requestId === undefined ? c.turn || c.starting : [c.turn?.requestId, c.startRequestId].includes(requestId)))?.id ?? id : id;
  const via = fn => (options, ...rest) => fn({ ...options, chatId: at(options.chatId, options.requestId ?? undefined) }, ...rest);
  { const [goalOut, queueOut, wakeOut, cardOut] = [onGoal, onQueue, onWake, onCard]; onCard = (id, x) => cardOut(shown(id), x); onGoal = (id, x) => goalOut(shown(id), x); onQueue = (id, x) => queueOut(shown(id), x); onWake = (id, x) => wakeOut(shown(id), x); }
  /** Where a session stands: between two steps, or with a request under way at the model. */
  const steps = (x, type) => { if (['step/start', 'assistant/message', 'step/end', 'turn/end'].includes(type)) x.asking = type === 'step/start'; if (['step/start', 'step/end', 'turn/end'].includes(type)) x.betweenSteps = type === 'step/end'; };
  /** Without the saved keys: for what a goal writes into its rows. */
  const keysOf = new WeakMap(), clean = text => { const p = rt?.profile; if (p && !keysOf.has(p)) keysOf.set(p, keysIn(p.env ?? {}, namesIn(p.patch ?? ''))); return redact(text, keysOf.get(p) ?? []); };
  /** The same for what a goal session tells. Not in its check and its files: later goals run and compare them. */
  const cleanFact = data => (typeof data === 'string' ? clean(data) : { ...JSON.parse(JSON.stringify(data), (_, v) => (typeof v === 'string' ? clean(v) : v)), check: data.check, files: data.files });
  /** The attempt is over: its session belongs to the chat now. */
  async function endGoal(chatId, owner) {
    const id = sessionMap[chatId]?.sessionId;
    if (id && rt?.hp.running) await setArchived((name, args) => boundedRpc(rt, name, args), id, true).catch(e => log(`agent · a finished goal session was not closed: ${e.message}`));
    ownership.give(chatId, owner); receipts.purge(chatId); detachChat(chatId);
  }
  const idleWaiters = new Set();
  const MAX_RETAINED_LAST = 4;
  const lastLru = new Set();
  function evictLastPayload(last) {
    if (!last || last.evicted || (last.wake && !last.taken)) return;   // nobody has read it yet
    Object.assign(last, { content: '', reasoning: '', evicted: true });
    for (const list of ['cards', 'files', 'followUps', 'boundaries', 'closingNotes', 'contextNotes', 'away']) last[list] = [];
  }
  function noteRetainedLast(chatId) {
    lastLru.delete(chatId); lastLru.add(chatId);
    if (lastLru.size <= MAX_RETAINED_LAST) return;
    const [oldest] = lastLru, c = chats.get(oldest);
    lastLru.delete(oldest);
    if (c && !c.turn) evictLastPayload(c.last);
  }
  const idleAsked = idleMs ?? env.STRATA_AGENT_IDLE_MS;
  const restAfterMs = [undefined, ''].includes(idleAsked) ? 15 * 60_000 : Math.max(0, Number(idleAsked) || 0);
  let idleReapTimer = null;
  const clearIdleReap = () => { if (idleReapTimer) { clearTimeout(idleReapTimer); idleReapTimer = null; } };
  const hasActiveWakeWatches = () => [...chats.values()].some(c => c.wake && c.wake.active !== false && c.wake.jobs !== 0);
  const activeIdleHelpers = c => [...(c?.idleHelpers?.values() ?? [])].filter(h => !h.done);
  const busy = c => c.turn || c.holding || c.helperAdmissions?.size || activeIdleHelpers(c).length;

  const chat = id => { let c = chats.get(id); if (!c) { c = { id, turn: null, route: null, routeGeneration: -1, pick: ownership.picks.get(id), openJobs: new BackgroundJobTracker() }; chats.set(id, c); } return c; };
  /** The session that works for a chat. While the file that knows it cannot be used (a full disk): that of the reply that runs or ran last, a mode must reach it all the same. */
  const sessionHere = c => { const { ok } = ownership.health(); return sessionMap[c.id]?.sessionId ?? (ok ? null : (c.turn ?? c.last)?.sessionId); };
  // A cancel with no confirmation may leave work running on the old session: its history is kept, and the next request starts from the visible chat.
  function retireSession(c, sessionId) {
    if (sessionMap[c.id]?.sessionId !== sessionId) return;
    c.route = null;
    try { ownership.retire(c.id, sessionId); } catch (e) { log(`agent · could not save the retired session mapping: ${e.message}`); }
  }
  /** Asked once more when it was refused, while `still` holds. Only for calls that may come twice (cancel, interrupt). */
  const twice = async (ask, still = () => true) => { try { await ask(); } catch { await new Promise(r => setTimeout(r, 100)); if (still()) await ask(); } };
  const interruptChild = (runtime, parentSessionId, childSessionId) =>
    boundedRpc(runtime, 'subagents/interruptByParent', { childSessionId, parentSessionId, mode: 'continuable' });
  const activeTurns = () => [...chats.values()].filter(c => c.turn).length;
  // A restart of the Harness waits for these: a turn, and a chat that holds the running Harness (c.holding) but has no turn yet.
  const busyChats = () => [...chats.values()].filter(busy).length;
  function canReapRuntime() {
    return !!rt && !starting && !preparation
      && busyChats() === 0
      && [...chats.values()].every(c => !c.starting)
      && pending.size === 0
      && questions.size === 0
      && !rt.hp.programs   // an editor that the person asked for, with unsaved text in it
      && !hasActiveWakeWatches();
  }
  function scheduleIdleReap() {
    clearIdleReap();
    if (!restAfterMs || !rt) return;
    idleReapTimer = after(restAfterMs, () => {
      idleReapTimer = null;
      if (!canReapRuntime()) return scheduleIdleReap();
      const old = rt;
      rt = null;
      log('agent · stopping idle Harness runtime to free memory');
      old.events?.close();
      old.gw?.close();
      void Promise.resolve(old.hp?.stop?.()).catch(() => {});
    });
  }
  const notifyIdle = () => {
    if (busyChats() === 0) {
      for (const w of idleWaiters) w();
      idleWaiters.clear();
      scheduleIdleReap();
    }
  };
  /** What the person is told when the Harness cannot restart because another chat is working. */
  const BUSY_WORDS = {
    tools: 'Another chat is still working, so your new Tools settings are not in use yet. Send your message again when that chat has finished.',
    optimizer: 'Another chat is still working, so the new Context Optimizer settings are not in use yet. Try again when it finishes.',
    models: 'Another chat is still working and the list of models changed. Try again when it finishes.',
  };
  const waitIdle = (signal, ms, why) => new Promise((resolve, reject) => {
    if (busyChats() === 0) return resolve();
    let asked = false; const late = () => {
      const at = [...chats.values()].filter(busy); if (!asked && at.every(c => c.goalCall)) { asked = true; timer = setTimeout(late, 30_000); for (const c of at) c.goalCall('first'); return; }   // only a long step of a goal is in the way: it is cut, and the goal takes it again behind this chat
      idleWaiters.delete(done); reject(new AgentUnavailable(BUSY_WORDS[why], 'agent-busy'));
    };
    let timer = setTimeout(late, ms);
    const done = () => { clearTimeout(timer); resolve(); };
    idleWaiters.add(done);
    signal?.addEventListener('abort', () => { clearTimeout(timer); idleWaiters.delete(done); reject(signal.reason ?? new Error('aborted')); }, { once: true });
  });

  /** c.cards: job -> its end, null while it runs. Only commands that a card was handed over to: every other command is a job of the Harness too. The open pages hear of an end (onCard), a page that was away asks (cardEnds). */
  /**
   * c.leftFiles: the look at the folder for the commands that a turn left running (jobs: id -> the time it was left). When one ends while no turn
   * runs, its files are looked for at once: what the person does later is not its work. The next turn of the chat lists them (finishTurn).
   */
  const commandOver = (left, id) => { const at = left?.jobs.get(id); if (at) { left.jobs.delete(id); left.tracker.ran(at); } };
  function lookLeft(c) {
    const left = c.leftFiles;
    if (!left?.folder || !left.tracker.runs || (c.turn && !c.turn.finished) || folderClaims.busy(left.folder, c.id)) return;   // the end of that turn looks
    try { left.tracker.sweep(); left.tracker.runs = null; } catch { /* the next turn looks */ }
  }
  const commandsOver = (c, over) => { for (const id of c.leftFiles?.jobs.keys() ?? []) if (over(id)) commandOver(c.leftFiles, id); lookLeft(c); };
  function endCard(c, job, end) {
    if (c.cards?.get(job) !== null) return;
    c.cards.set(job, end); onCard(c.id, { job, ...end });
  }
  const cardEnds = chatId => ({ jobs: Object.fromEntries(chats.get(chatId)?.cards ?? []), lost: JOB_LOST });

  /** The commands of one session that run now. Null when the Harness does not say. */
  const sessionJobs = (runtime, sessionId) => new Promise(resolve => {
    if (typeof runtime.gw.openStream !== 'function') return resolve(null);
    let stream; const done = jobs => { clearTimeout(timer); stream?.close(); resolve(jobs && jobs.filter(j => ['running', 'stopping'].includes(j.status))); };
    const timer = setTimeout(() => done(null), 3000);
    stream = runtime.gw.openStream('job/list', { request: { sessionId } }, { onItem: v => done(v.jobs ?? []), onError: () => done(null) });
  });
  /**
   * The names of the commands that run, of the lost ones the model was not told of yet, and of those that ended while the chat was paused, stand with
   * the session on disk: after a crash or a restart of the app the running ones are lost.
   */
  function saveCommands(chatId, sessionId, jobs) {
    const row = sessionMap[chatId], c = chats.get(chatId), commands = [...c?.lostCommands ?? [], ...[...jobs].map(j => String(j.label ?? '').replace(/\s+/g, ' ').trim().slice(0, 120))], ended = [...c?.endedCommands ?? []];
    if (row?.sessionId !== sessionId || JSON.stringify([row.commands ?? [], row.ended ?? []]) === JSON.stringify([commands, ended])) return;
    noteRow(chatId, { commands, ended });
  }
  const noteRow = (chatId, row) => { try { ownership.update(chatId, row); } catch { /* ownership pauses new work until recovery */ } };
  /** Told like a command that ended: otherwise the model finishes the stopped work with the next message, whatever that asks. */
  const STOPPED_WORK = 'your work above (the person pressed Stop before it was done; do not go on with it unless the person asks for that now)', STOPPED_GOAL = STOPPED_WORK.replace('above', 'on the goal above');
  function cutOff(c, turn) {
    const word = turn.goalRun ? STOPPED_GOAL : STOPPED_WORK;
    if (!turn.live || turn.finished || turn.guard || turn.stallNote || updatePaused || c.endedCommands?.slice(Math.max(turn.news ?? 0, 0)).includes(word)) return;
    (c.endedCommands ??= []).push(word);
    // A goal is paused first: its round is over before its commands end, so no notice of theirs reaches the model.
    if (turn.goalRun) for (const j of turn.jobs.values()) if (j.left) c.endedCommands.push(`${String(j.label ?? '').replace(/\s+/g, ' ').slice(0, 200)} (job ${j.id}: stopped by the person)`);
    saveCommands(c.id, turn.sessionId, turn.jobs.values());
  }
  /** The commands of this chat that run on this Harness. Null when none was seen on it yet: those named on disk ended with an earlier Harness. */
  function knownJobs(c, runtime) {
    if (c.running?.runtime === runtime && c.running.sessionId === sessionHere(c)) return c.running.jobs;
    const row = sessionMap[c.id]; if (!row) return null;
    if (row.commands?.length) c.lostCommands = row.commands;
    if (row.ended?.length) c.endedCommands = [...row.ended];
    c.outputGone = !!c.endedCommands?.length;
    return null;
  }
  /** Background commands of idle chats: asked before a restart that would kill them. */
  async function runningJobs(runtime) {
    const found = await Promise.all([...chats.values()].filter(c => c.routeGeneration === runtime.generation && sessionMap[c.id]?.sessionId).map(async c => (await sessionJobs(runtime, sessionMap[c.id].sessionId) ?? []).map(j => ({ chatId: c.id, label: j.label }))));
    return found.flat();
  }
  let jobsSince = 0;   // since when a restart waits for them
  async function waitJobs(runtime, signal, ms) {
    for (const end = Date.now() + ms; ;) {
      const jobs = runtime.hp.running ? await runningJobs(runtime) : [];
      if (!jobs.length || Date.now() >= end) return jobs;
      jobsSince ||= Date.now();
      await sleep(Math.min(1000, ms));
      signal?.throwIfAborted();
    }
  }

  /** The agent's profile now, and where its shaped routes really lead (read by the forwarding endpoint). */
  let shapeTargets = {};
  let shapeTargetMeta = {};
  function buildProfileNow() {
    const toolSettings = tools();
    const optimizer = contextOptimizer();
    const candidate = harnessInfo();
    const workspaceHook = !startRuntimeImpl && candidate.strata?.capabilities.includes('workspace-ipc') && env.STRATA_AGENT_LAZY_TRACKING !== '0'
      ? join(candidate.dir, 'strata', 'workspace.mjs') : null;
    const profile = buildProfile({
      catalog: shippedCatalog(candidate.ok ? candidate.dir : null),
      efficiencyHook: !startRuntimeImpl && candidate.strata?.capabilities.includes('local-efficiency') && env.STRATA_AGENT_EFFICIENCY !== '0'
        ? join(candidate.dir, 'strata', 'efficiency.mjs') : null,
      workspaceHook,
      guardLocal: forwardAlways, local: localInstances(), connections: connections(), goalEngine, gate, tools: toolSettings, skillsDir: skillsDir(),
      proxyBase, searchMock, holdMs, defaultLocalId: defaultLocalId(), workingMemory: env.STRATA_AGENT_WORKING_MEMORY !== '0', contextOptimizer: optimizer,
      visualBrowser: visualBrowser(), cognitiveMemory: cognitiveMemory(),
    });
    profile.lazyTracking = !!workspaceHook;
    profile.optimizerKey = optimizer?.enabled ? JSON.stringify(optimizer) : null;
    shapeTargets = profile.shapeTargets ?? {};
    shapeTargetMeta = profile.shapeTargetMeta ?? {};
    // Tells whether the Tools settings or the list of models is why a restart waits: the tools signature moves with a change of model too. Compared, never shown.
    profile.toolsKey = createHash('sha256').update(JSON.stringify(toolSettings ?? null, (key, value) => value instanceof Set ? [...value].sort() : value)).digest('hex').slice(0, 16);
    return profile;
  }
  const llmTarget = key => {
    // A status read builds a prospective profile. Only the running profile identifies the worker an in-flight call or helper was created for.
    // A connection that the person removed gets nothing more.
    const profile = rt?.profile;
    const base = !/^strata-local(?:-|~|$)/.test(key) ? shapeTargets[key] ?? null : profile ? activeLocalTarget(profile, key, localInstances()) : null;
    if (!base) return null;
    // Hy4.1 keeps its own thinking levels ('low', the two-level template) through the forwarding endpoint.
    const meta = (profile?.shapeTargetMeta ?? shapeTargetMeta)[key];
    return meta ? { baseUrl: base, ...meta } : base;
  };
  /** Replies whose tool call could not run, as the forwarding endpoint read them, until a turn takes one (tool-fix.mjs). */
  const toolMarkers = new MarkerStore();
  const forwardAlways = env.STRATA_AGENT_FORWARD !== '0';
  const planBrief = env.STRATA_AGENT_PLAN_BRIEF === '1';
  /** When the model server behind a forwarded route last sent anything, comments included. */
  const modelBytes = new Map();
  const noteModelBytes = key => modelBytes.set(key.replace(/~s\d+$/, ''), Date.now());
  const noteToolMarker = marker => toolMarkers.add(marker);

  function harnessInfo() { return resolveHarness({ env, componentsDir, bundledDir }); }
  /** Where the agent component is (the browser tool server lives inside it), or null. */
  const harnessDir = () => { const h = harnessInfo(); return h.ok ? h.dir : null; };

  function status() {
    const sessionHealth = ownership.health();
    if (!sessionHealth.ok) return { state: 'error', sessionHealth, code: sessionHealth.code, reason: sessionHealth.message, paused: updatePaused };
    const h = harnessInfo();
    if (!h.ok) return { state: 'unavailable', sessionHealth, reason: 'The coding assistant isn’t installed on this computer yet. Chat works without it.', detail: h.reason, code: 'component-missing', paused: updatePaused };
    const profile = buildProfileNow();
    return {
      state: rt?.hp.running ? 'ready' : starting ? 'starting' : lastError ? 'error' : 'idle',
      reason: lastError ? plainAgentFailure(lastError) === lastError ? 'The coding assistant could not start. Try again.' : plainAgentFailure(lastError) : null,
      detail: lastError ?? null,
      harness: { version: h.version, ...(h.strata && { name: 'Strata Harness', release: h.strata.version, protocol: h.strata.protocol }) }, sessionHealth,
      runtime: rt?.hp.running ? { pid: rt.hp.pid, generation: rt.generation } : null,
      routes: profile.routes.map(({ route, kind, modelId, name, contextWindow }) => ({ route, kind, modelId, name, contextWindow })),
      // tool servers that could not be wired: the chat says so
      skippedServers: profile.mcpSkipped ?? [],
      activeTurns: activeTurns(),
      pendingApprovals: pending.size,
      // the toolbar offers Resume while it holds
      paused: updatePaused,
    };
  }

  /** The tool servers that the running Harness cannot reach, with the reason. None after a change in Settings: it counts from the next message. */
  const toolServerFaults = () => rt?.hp.running && rt.profile.toolsKey === buildProfileNow().toolsKey && rt.hp.toolServerFaults?.() || new Map();

  async function startRuntime(profile) {
    const h = harnessInfo();
    if (!h.ok) throw new AgentUnavailable('The coding assistant isn’t installed on this computer yet. Chat works without it.', 'component-missing', h.reason);
    mkdirSync(home, { recursive: true });
    const stale = stopStaleAgent(join(root, 'harness.pid'));
    if (stale) log(`agent · stopped a leftover Harness process (pid ${stale}) from an earlier run`);
    const patchFile = join(root, `profile-${profile.signature}.patch.yml`);
    writeFileSync(patchFile, profile.patch);
    const workdir = join(root, 'run');
    // The Harness does not start, or without its session service, when one of these files is damaged. It makes a new one when there is none.
    for (const [file, how] of HARNESS_FILES) try { readJsonOrSetAside(join(home, file), log, how); } catch (e) { log('agent · ' + e.message); }
    const hp = new HarnessProcess({
      beforeTool: !profile.lazyTracking ? null : id => {
        if (rt?.hp !== hp) return;
        const turn = chats.get(chatOfSession(id))?.turn ?? [...chats.values()].find(c => c.turn?.children.has(id))?.turn;
        if (turn?.runtime.hp === hp && !turn.finished) turn.trackFiles();
      },
      goalLink: !goalEngine ? null : serveGoals({ log, find: id => { const chat = chatOfSession(id, true); return goalFiles(chat, sessionMap[chat]?.cwd); }, tell: (id, what, data) => {
        const turn = chats.get(chatOfSession(id))?.turn; if (!turn?.goalCall || turn.runtime.hp !== hp) throw new Error('This goal is not running.');
        turn.lastActivity = Date.now(); if (what === 'gate') turn.gate = !!data; return turn.goalCall(what, ['claim', 'end'].includes(what) && data ? cleanFact(data) : data);
      } }),
      harness: h, home, patchFile, cwd: workdir, env: { ...profile.env, STRATA_UPDATE_PAUSE_FILE: pauseMarker }, logFile: join(root, 'harness.log'), pidFile: join(root, 'harness.pid'),
      onExit: exit => {
        log(`agent · the Harness process exited (code ${exit.code})`);
        // A client left open tries the dead address twice a second for ever. It closes after the turns below have ended with this exit as the reason.
        if (rt?.hp === hp) { const dead = rt; lastError = 'The agent process stopped.'; rt = null; queueMicrotask(() => { dead.events?.close(); dead.gw.close(); }); }
        for (const c of chats.values()) {
          if (c.turn?.runtime.hp === hp) c.turn.abortFromRuntime('The agent process stopped before this turn finished.');
          for (const h of activeIdleHelpers(c)) if (h.hp === hp) h.close();
          for (const job of c.cards?.keys() ?? []) endCard(c, job, JOB_LOST);
          if (c.leftFiles?.hp === hp) commandsOver(c, () => true);
        }
      },
    });
    const info = await hp.start({ timeoutMs: startTimeoutMs });
    const gw = new GatewayClient({ baseUrl: info.baseUrl, token: info.token, log });
    try { await gw.connect({ signal: AbortSignal.timeout(controlRpcMs) }); }
    catch (e) { gw.close(); await hp.stop(); throw e; }
    const next = { hp, gw, profile, clientId: null, generation: ++generation, events: null };
    next.events = gw.openStream('$events', {}, {
      onItem: value => onHostEvent(next, value),
      onError: e => log(`agent · event stream: ${redact(e.message, Object.values(profile.env))}`),
    });
    try { await lifecycle()?.connected((method, args) => boundedRpc(next, method, args)); }
    catch (e) { next.events.close(); gw.close(); await hp.stop(); throw e; }
    rt = next;
    lastError = null;
    scheduleIdleReap();
    log(`agent · Harness ${h.version ?? ''} ready (pid ${hp.pid}, ${profile.routes.length} route(s))`);
    return next;
  }

  /** The local engine's own speed for this turn. Null when it cannot be read: the stream's estimate stays. */
  async function engineSpeedOf(route, projector) {
    const inst = localInstances().find(i => i.id === route.instanceId);
    if (!inst) return null;
    return turnEngineSpeed({ baseUrl: inst.baseUrl, key: inst.key, since: projector.startedAt, attempts: projector.streams.size,
      expectedTokens: projector.usageSeen ? projector.tokensOut : undefined, timeoutMs: 800 });
  }

  /** The route of a running profile that is this model on this server. Its name can differ: the first local model is always strata-local. */
  const sameRoute = (profile, route) => profile.routes.find(r => r.kind === route.kind && r.instanceId === route.instanceId && r.connectionId === route.connectionId && r.modelId === route.modelId && r.fp === route.fp);
  /** A runtime that knows the route this turn needs. `any`: every running one will do (a goal can be changed with no model loaded). `waitMs`: how long this chat waits for the others. */
  async function ensureRuntime(choice, signal, hold = () => {}, any = false, waitMs = restartWaitMs) {
    const until = Date.now() + waitMs, left = () => Math.max(0, until - Date.now());
    for (;;) {
      allowWork();
      if (maintenance) { await maintenance.catch(() => {}); continue; }
      signal?.throwIfAborted();
      if (starting && !rt?.hp.running) { await starting.catch(() => {}); continue; }
      const profile = buildProfileNow();
      const route = routeFor(profile, choice);
      if (!route && !any) {
        throw new AgentUnavailable(choice?.connectionId
          ? 'This API model is no longer available. Choose another model in the chat picker.'
          : 'No local model is ready for the agent. Load a model in Models, or choose an API model.', 'model-unavailable');
      }
      const same = route && rt?.hp.running && rt.profile.toolsSignature === profile.toolsSignature && sameRoute(rt.profile, route);
      if (same || any && rt?.hp.running) { hold(); return { rt, route: same || route }; }   // in the same tick, so a restart that waits cannot close it
      if (starting) { await starting.catch(() => {}); continue; }
      const old = rt?.hp.running ? rt : null;
      if (old && busyChats()) { await waitIdle(signal, left(), old.profile.optimizerKey !== profile.optimizerKey ? 'optimizer' : old.profile.toolsKey !== profile.toolsKey ? 'tools' : 'models'); continue; }
      starting = (async () => {
        if (old) {
          const jobs = await waitJobs(old, signal, Math.min(left(), restartWaitMs));
          if (busyChats()) return;   // a chat joined it while the last commands were waited for
          signal?.throwIfAborted(); allowWork();
          for (const job of jobs) log(`agent · the restart of the assistant stops a background command of ${job.chatId}: ${job.label}`);
          rt = null;
          old.events?.close(); old.gw.close(); await old.hp.stop();
        }
        try {
          if (!startRuntimeImpl) return await startRuntime(profile);
          // tests: a runtime made by the caller
          const made = await startRuntimeImpl(profile, value => onHostEvent(made, value));
          made.generation ??= ++generation; rt = made; lastError = null;
          scheduleIdleReap();
          return made;
        } catch (e) {
          lastError = redact(String(e.message ?? e), Object.values(profile.env));
          throw e instanceof AgentUnavailable ? e : new AgentUnavailable(plainAgentFailure(lastError) === lastError ? 'The coding assistant could not start. Try again. If it keeps happening, close and reopen Strata.' : plainAgentFailure(lastError), 'agent-start-failed', lastError);
        }
      })();
      try { await starting; } finally { starting = null; jobsSince = 0; }
    }
  }

  function answerProposal(runtime, entry, outcome = 'rejected') {
    return runtime.gw.answerEvent({ clientId: entry.clientId, eventId: entry.eventId, outcome },
      { signal: AbortSignal.timeout(controlRpcMs) });
  }

  const chatWith = id => chatOfSession(id) ?? [...chats.values()].find(c => c.turn?.children.has(id))?.id;
  function onHostEvent(runtime, value) {
    // The stream opens before a waiting archive is applied and before rt is set: the client id must not be dropped.
    if (value.type === 'ready') { runtime.clientId = value.clientId; return; }
    if (runtime !== rt) return;
    if (value.type === 'waterfall' && value.event === 'approval/request') {
      const r = value.request ?? {};
      if (!r.callId || !r.toolName) {
        void answerProposal(runtime, { eventId: value.eventId, clientId: runtime.clientId }).catch(() => {});
        return;
      }
      const key = `${value.agentId}:${r.callId}`;
      const previous = pending.get(key);
      if (previous && previous.eventId === value.eventId && previous.generation === runtime.generation) {
        // After a reconnect the gateway delivers a waiting event again, under a new client.
        previous.clientId = runtime.clientId;
        return;
      }
      const chatId = chatWith(value.agentId);
      const turn = chats.get(chatId)?.turn;
      const entry = { eventId: value.eventId, sessionId: value.agentId, callId: r.callId, tool: r.toolName,
        reason: r.reason ?? null, at: Date.now(), clientId: runtime.clientId, generation: runtime.generation, requestId: turn?.requestId };
      // A helper may ask before its parent announces it: that is bound to its card when the person answers.
      const cardId = turn?.sessionId === value.agentId ? r.callId : key;
      const evidence = turn?.approvals.get(cardId);
      const idleHelper = !turn && [...chats.values()].some(c => activeIdleHelpers(c).some(h => h.id === value.agentId));
      if (previous || idleHelper || (evidence?.eventId && evidence.eventId !== value.eventId)
        || (chatId && (!turn || turn.stopping || turn.finished || turn.mode === 'plan'))) {
        void answerProposal(runtime, entry, idleHelper ? 'next' : undefined).catch(() => {});   // nobody was asked, so nobody said no
        return;
      }
      if (evidence) evidence.eventId = value.eventId;
      pending.set(key, entry);
    } else if (value.type === 'waterfall' && value.event === 'user-questions/request') {
      const r = value.request ?? {};
      const chatId = chatWith(value.agentId);
      const turn = chatId ? chats.get(chatId)?.turn : null;
      const helper = turn?.children.get(r.strataHelperId ?? value.agentId);
      const items = parseQuestions(r.questions);
      // Nobody is there to answer in a plan step or a task.
      if (!turn || turn.finished || turn.stopping || turn.plan || chatId.startsWith('task:') || !items.length) {
        void runtime.gw.answerEvent({ clientId: runtime.clientId, eventId: value.eventId, outcome: 'next' }).catch(() => {});
      } else {
        const id = String(r.wait?.callId ?? value.eventId);
        const callId = helper ? `${helper.id}:${id}` : id;
        const agentName = helper?.cp.name;
        questions.set(`${chatId}:${callId}`, { chatId, eventId: value.eventId, sessionId: helper?.id ?? value.agentId, callId, items, agentName, at: Date.now(), clientId: runtime.clientId });
        turn.announce({ type: 'agent-question', callId, questions: items, agentName });   // in a goal it ends by itself (plugins/strata-questions.mjs)
      }
    } else if (value.type === 'cancel') {
      for (const [k, v] of questions) if (v.eventId === value.eventId) { questions.delete(k); chats.get(v.chatId)?.turn?.announce({ type: 'agent-question-end', callId: v.callId }); }
      for (const [k, v] of pending) if (v.eventId === value.eventId) pending.delete(k);
      if (pending.size === 0 && questions.size === 0) scheduleIdleReap();
    }
  }

  async function sessionFor(c, cwd, runtime, { vision, preset = null, onWait = () => {}, signal } = {}) {
    ownership.ready();
    // After a force-quit a scheduled run must not get the context or the approvals of the one before.
    if (c.id.startsWith('task:') && sessionMap[c.id]) ownership.retire(c.id);
    let known = sessionMap[c.id];
    // The folder and the sandbox of a session are fixed when it starts. The earlier conversation goes along with the first message of the new one.
    if (known && cwd && (!known.cwd || resolve(known.cwd) !== resolve(cwd))) { ownership.retire(c.id); known = null; }
    if (known) {
      if (typeof vision === 'boolean' && known.vision !== vision) ownership.update(c.id, { vision });
      return { sessionId: known.sessionId, fresh: known.blank === true };   // its first message never arrived
    }
    c.route = null;
    const reservation = ownership.reserve(c.id, cwd, vision);
    const created = await createSessionWhenReady(() => boundedRpc(runtime, 'session/create', { request: { cwd, sessionId: reservation.sessionId, ...(preset ? { agentPreset: preset } : {}) } }, signal), { readyMs: sessionReadyMs, onWait, cancelled: () => signal?.aborted });
    signal?.throwIfAborted();
    ownership.activate(c.id, reservation, created.sessionId);
    return { sessionId: created.sessionId, fresh: true };
  }

  /** A call of the start got no answer: neither the model nor the mode is to blame. A start that Stop ended stays a stop. */
  function noAnswer(e, what, signal) {
    if (signal?.aborted && e?.name === 'AbortError') return e;
    const why = [e?.message, e?.cause?.code ?? e?.code].filter(Boolean).join(' / ');
    log(`agent · ${what} (${why}); nothing ran`);
    return new AgentUnavailable(cutShort(e) ? 'The assistant did not answer in time. Try again in a moment.' : 'The assistant could not start. Try again in a moment.', 'agent-unreachable', why);
  }

  /**
   * Put the session into the preset of the chat's mode with the Harness's own `/permission` command, and check that it took. When that cannot be
   * confirmed the turn fails closed: it never runs with unknown permissions.
   */
  async function applyMode(runtime, sessionId, mode, signal, changing = work => work) {
    const want = MODE_PRESETS[mode].key;
    await verifyManualGate(runtime, sessionId, mode, signal);
    const read = async () => {
      const r = await boundedRpc(runtime, 'session/projections', { request: { sessionId, keys: ['permissions'] } }, signal);
      return r?.values?.permissions?.currentValue ?? null;
    };
    try {
      if (await read() !== want) {
        const done = await changing(askLine(runtime, sessionId, '/permission ' + want, signal));
        if (done?.result?.kind !== 'success') throw new Error(done?.result?.text ?? 'the agent did not recognise the command');
        const now = await read();
        if (now !== want) throw new Error(`the session reports "${now}" instead of "${want}"`);
      }
    } catch (e) {
      // No answer at all is not a mode that the agent refused.
      if (agentUnreachable(e)) throw noAnswer(e, `session ${sessionId}: the agent did not answer while the chat's mode was set`, signal);
      throw new AgentUnavailable(`Strata could not set this chat to ${MODE_PRESETS[mode].name} mode, so nothing ran. Try again.`, 'mode-unavailable', e.message);
    }
  }

  // Before /permission can open the sandbox, also on a running turn.
  async function verifyManualGate(runtime, sessionId, mode, signal) {
    if (mode !== 'bypass' && !runtime.rulesChecked) {
      const { changed, unread } = await checkRuleFiles();
      if (changed.length) throw new AgentUnavailable('Files of Strata that hold the permission rules were changed after Strata was built, so this mode is not available. Close and reopen Strata. If this comes again, install Strata again.', 'mode-unavailable', changed.join(', '));
      if (unread.length) throw new AgentUnavailable('Strata could not read the files that hold the permission rules, so this mode is not available yet. Another program may be using them. Try again in a moment.', 'mode-unavailable', unread.join(', '));
      runtime.rulesChecked = true;
    }
    if (mode === 'manual' && !runtime.gateChecked) {
      try {
        const probe = await askLine(runtime, sessionId, '/strata-gate', signal);
        if (probe?.result?.kind !== 'success' || !String(probe.result.text ?? '').includes('strata-gate active')) throw new Error('the approval gate is not loaded');
        runtime.gateChecked = true;
      } catch (e) {
        if (agentUnreachable(e)) throw noAnswer(e, `session ${sessionId}: the agent did not answer while the approval gate was checked`, signal);
        throw new AgentUnavailable('Strata could not make sure the coding assistant asks before changing anything, so nothing ran. Close and reopen Strata, then try again.', 'mode-unavailable', e.message);
      }
    }
  }

  const stillWorking = () => new AgentUnavailable('This chat is still working. Stop it or wait for it to finish.', 'turn-active');
  const duplicateRequest = () => new AgentUnavailable('This message was already submitted. Reopen this chat to check the result before sending a new message.', 'request-duplicate');
  /** `forGoal`: "/goal pause" may end it. */
  function reserveRequest(chatId, requestId, signal, forGoal = false) {
    allowWork(chatId);
    const c = chat(chatId);
    if (c.turn || c.starting || c.admission) throw stillWorking();
    let admission;
    try { admission = receipts.reserve(chatId, requestId); }
    catch (e) { throw e.code === 'file-held' ? new AgentUnavailable(e.message, e.code) : new AgentUnavailable('Could not save this request. Check local storage before trying again.', 'request-storage', e.message); }
    if (!admission) throw duplicateRequest();
    c.asked = requestId;
    // The look at a remote model comes before runTurn: another request must not take the place of this one meanwhile.
    const ready = deferred();
    const pending = c.admission = {
      requestId, ready, signal, forGoal, probing: true, pick: c.pick,
      proceed() {
        if (c.admission !== pending || updatePaused || c.turn || c.starting) return false;
        pending.probing = false;
        return true;
      },
      take(id, request) {
        if (c.admission !== pending) return null;
        const receipt = admission.take(id, request);
        if (receipt) { c.admission = null; ready.resolve(true); }
        return receipt;
      },
      finishCommand(state) {
        if (c.admission !== pending) return;
        c.admission = null; pending.over = state;
        admission.finishCommand(state);
        ready.resolve(false);
        usePick(c);
      },
    };
    return pending;
  }

  /** What works on a local model is an open request of it until it ends, whoever began it: unload, load and the engine update look at those. */
  const serve = (c, choice, cancel = () => void stop(c.id).catch(() => {})) => (choice?.connectionId ? null : onServe({ chatId: c.id, instanceId: choice?.instanceId ?? defaultLocalId(), cancel })) ?? (() => {});
  async function serveTurn(c, options) {
    const end = serve(c, options.choice), over = r => end(r.tokensOut, r.failure || r.error || r.reason?.kind === 'error' ? 'The agent turn failed.' : undefined);
    try {
      const result = await runTurnInner(c, options);
      if (result.detached) void result.ended.then(over); else over(result);
      return result;
    } catch (e) { end(null, c.startAbort?.signal.aborted ? undefined : plainTurnFailure(e).message); throw e; }
  }
  /** A helper can work on another model than its chat: an open request of that model too. `route`: the name of its route, `own`: the instance the chat holds itself. */
  const serveHelper = (c, runtime, route, own, cancel) => {
    const instanceId = runtime.profile?.routes.find(r => r.kind === 'local' && r.route === route)?.instanceId;
    return instanceId && instanceId !== own ? serve(c, { instanceId }, cancel) : null;
  };

  /** Run one turn and stream it as frames. `signal`: the client went away. The turn goes on, that is not Stop. */
  async function runTurn(options) {
    allowWork(options.chatId);
    const c = chat(options.chatId);
    if (options.goal?.owner) { allowWork(options.goal.owner); c.owner = options.goal.owner; c.goalCall = options.goal.onCall; }
    if (c.turn || c.starting) throw stillWorking();
    // From here until the Harness has the prompt, Stop has no session to cancel: it cancels the start.
    const requestId = options.requestId ?? `req-${randomUUID()}`;
    const admission = options.admission ?? reserveRequest(c.id, requestId);
    const receipt = admission.take(c.id, requestId);
    const stopped = () => { options.onFrame({ type: 'done', finishReason: 'aborted', cancelled: true, usageSource: 'unavailable' }); return { cancelled: true }; };
    if (admission.over === 'cancelled') { await c.resting; return stopped(); }   // Stop came while the host still looked whether it may begin
    if (!receipt) throw duplicateRequest();
    clearIdleReap();
    c.starting = true; c.startRequestId = requestId; c.startAbort = Object.assign(new AbortController(), { forGoal: !!options.goal, plan: !!options.planTask }); c.startFinished = deferred();
    c.attachReady = deferred();
    if (!options.admission || !c.pick) sayMode(c.id, { mode: modeOf(options.mode), n: modeNumber(c.id) });   // a message of the page said its mode in index.mjs
    c.startAttached = () => !options.signal?.aborted;
    // This turn follows the session itself. The idle watch arms again when it ends; after a refused message it goes on where it was.
    c.watched = c.wake ? { sessionId: sessionMap[c.id]?.sessionId, seq: c.wake.cursor } : null;
    c.wake?.close(); c.wake = null;
    if (c.last) { evictLastPayload(c.last); lastLru.delete(c.id); }
    try { const r = await serveTurn(c, { ...options, mode: modeOf(options.mode), pickBefore: admission.pick, requestId, receipt }); if (c.turn?.finished) await c.turn.ended.promise; return r; }   // its last frames are still on the way
    catch (e) {
      if (!c.startAbort.signal.aborted) throw (c.settled === null || c.holding) && agentUnreachable(e) ? noAnswer(e, `chat ${c.id}: the agent did not answer while a message was started`) : e;
      await c.resting;
      return stopped();
    } finally {
      if (c.turn?.requestId !== requestId) receipt.finish(c.startAbort.signal.aborted ? 'cancelled' : 'interrupted');
      c.attachReady.resolve(null);
      c.attachReady = null;
      c.startAttached = null;
      c.startRequestId = undefined;
      c.settled = null;
      startOver(c, rt, c.watched);
      if (!c.turn) usePick(c);
      c.startFinished.resolve();
    }
  }

  /** A turn the Harness started by itself (a background command ended, a helper reported late). It is taken over like any turn, with nothing to send: the page is told (`onWake`) and attaches to it, or reads it when it ends. */
  async function startWakeTurn(c, seq, runtime) {
    if (runtime !== rt || !runtime.hp.running) return;
    if (updatePaused || c.turn || c.starting || !c.wakeOptions) return;
    clearIdleReap();
    c.starting = true; c.startAbort = new AbortController(); c.startFinished = deferred();
    try { await serveTurn(c, { ...c.wakeOptions, chatId: c.id, message: '', onFrame: () => {}, requestId: `wake-${randomUUID()}`, adopt: { seq, runtime } }); }
    catch (e) { log(`agent · a turn the agent started by itself could not be followed: ${e?.message ?? e}`); }
    finally {
      startOver(c, runtime);
      c.startFinished.resolve();
    }
  }
  function startOver(c, runtime, watched = null) {
    c.starting = false; c.startAbort = null;
    if (c.holding) { c.holding = false; notifyIdle(); } else scheduleIdleReap();
    const id = sessionHere(c);
    if (!c.turn && !c.wake && rt === runtime && runtime?.hp.running && id) armWake(c, runtime, id, watched?.sessionId === id ? watched.seq : undefined);
  }
  const { hush, settle } = chatRest({ runtime: () => rt, session: sessionHere, rpc: boundedRpc });
  /**
   * The end of these commands starts nothing: after Stop, for a paused goal, while a plan waits for a yes (but for a command that a later message
   * started), in an unknown mode, while the mode changes (the reply began in the old one), and on the way to the trash.
   */
  const staysQuiet = (c, ids) => c.mode === null || !!c.modeChanging || !!lifecycle()?.block(c.id) || ((c.quietWake || plans.get(c.id)?.state === 'proposed') && !ids.some(id => c.ownJobs?.has(id)));
  /** A background command ended while the chat was idle, and the Harness did not begin a turn for it by itself (#10992): the assistant is asked to go on. Never where the end of a command starts nothing (staysQuiet). */
  async function startSettledJobTurn(c, event, runtime, hushed = false) {
    c.openJobs?.observe(event);
    if (runtime !== rt || !runtime?.hp.running || updatePaused || c.turn || c.starting || !c.wakeOptions) return;
    if (c.openJobs?.hasOpen || hushed || staysQuiet(c, [event?.data?.jobId])) { const id = sessionHere(c); if (id && !c.wake) armWake(c, runtime, id, event?.seq); return; }
    clearIdleReap();
    c.starting = true; c.startAbort = new AbortController(); c.startFinished = deferred();
    try { await serveTurn(c, { ...c.wakeOptions, chatId: c.id, message: CONTINUATION_PROMPTS['job-settled'], mode: modeOf(c.mode), onFrame: () => {}, requestId: `wake-${randomUUID()}`, wakeOrigin: true }); }
    catch (e) { log(`agent · background-job resume could not start: ${e?.message ?? e}`); }
    finally {
      startOver(c, runtime);
      c.startFinished.resolve();
    }
  }
  /** `after`: the last event our turn saw, so a turn that began before the first snapshot of the watch still wakes the chat. `again`: the turn that began last was cancelled, what it still says is no new one. */
  function armWake(c, runtime, sessionId, after, again = false) {
    c.wake?.close();
    if (updatePaused) return;
    // hushed: commands that ended while their end starts nothing. The reply comes a moment later (settleGraceMs), when an Undo may have brought the chat back.
    let list = null; const ended = [], hushed = new Set();
    const watch = watchForWake({ gw: runtime.gw, sessionId, after, keep: () => watch.jobs > 0, settleGraceMs: jobSettleGraceMs, onJobEvent: event => { c.openJobs?.observe(event); }, hasOpenJobs: () => Boolean(c.openJobs?.hasOpen),
      onJobSettled: event => { c.wake = null; void startSettledJobTurn(c, event, runtime, hushed.has(event?.data?.jobId)); },
      onJob: d => { ended.push(d.jobId); if (staysQuiet(c, [d.jobId])) hushed.add(d.jobId); endedBetween(c, d); commandsOver(c, id => id === d.jobId); }, onWake: (seq, type) => {
      c.wake = null;
      if (!staysQuiet(c, ended) && !(again && type !== 'turn/start')) return void startWakeTurn(c, seq, runtime);
      // The next message waits for this.
      const quiet = c.resting = cancelWork(runtime, sessionId, AbortSignal.timeout(2000)).catch(() => {})
        .finally(() => { if (c.resting === quiet) c.resting = null; if (!c.turn && !c.starting && !c.wake && rt === runtime && sessionHere(c) === sessionId) armWake(c, runtime, sessionId, seq, true); });
    }, onClose: () => { list?.close(); if (c.wake === watch) { c.wake = null; scheduleIdleReap(); } } });
    c.wake = watch;
    // Until the Harness says how many commands of this session still run, the watch holds the Harness.
    watch.jobs = null;
    try {
      if (typeof runtime.gw.openStream === 'function') list = runtime.gw.openStream('job/list', { request: { sessionId } }, {
        onItem: item => {
          if (item?.type !== 'rows') return;
          const live = j => j.status === 'running' || j.status === 'stopping', own = item.jobs.filter(j => j.owner === sessionId);
          const jobs = own.filter(live).map(j => ({ id: j.id, label: j.label }));
          // An end that starts nothing is told with the next message or at Resume.
          const known = knownJobs(c, runtime);
          for (const j of own) if (!live(j) && staysQuiet(c, [j.id]) && known?.some(x => x.id === j.id)) (c.endedCommands ??= []).push(`${String(j.label ?? '').replace(/\s+/g, ' ').slice(0, 200)} (job ${j.id}: ${j.status}${j.detail ? ', ' + j.detail : ''})`);
          watch.jobs = jobs.length; c.running = { sessionId, runtime, jobs };   // for the next turn (turn.jobs)
          saveCommands(c.id, sessionId, jobs);
          commandsOver(c, id => !jobs.some(j => j.id === id));
          if (!jobs.length) scheduleIdleReap();
        },
        onEnd: () => {}, onError: () => {},
      });
    } catch { /* an older gateway: the watch alone holds the Harness */ }
  }

  async function runTurnInner(c, { chatId, message, workspacePath, choice = null, history = [], historySinceAgent = [], historyOmitted, interludeOmitted, onFrame, onDetachedFrame, requestId, receipt, signal, goal = null, thinking = null, thinkingBudget = 0, images = [], planTask = null, planRun = null, researchTopic = null, adopt = null, recallNote = null, mode, pickBefore, admission = null, wakeOrigin = false }) {
    // Every page that follows this turn gets every frame from the moment it joined. The first one owns the checkpoints of the chat; when it leaves
    // exactly one other takes that over. A turn the agent started by itself (adopt), or that a settled command started, begins with nobody.
    const isWakeTurn = Boolean(adopt || wakeOrigin);
    const subscribers = new Set(); if (!isWakeTurn && !signal?.aborted) subscribers.add(onFrame);
    // A page whose event stream broke may come back (chat-channel.mjs). Until then it is no reader: a page that is there owns the turn.
    const here = page => !page.away?.(), isAttached = () => [...subscribers].some(here);
    function handOver() {
      const pages = [...subscribers], [owner] = pages, next = pages.find(here);
      if (!next || next === owner) return;
      subscribers.clear();
      for (const page of [next, ...pages]) subscribers.add(page);
      owner.taken?.(); toPage(next, { type: 'turn-owner', requestId });
    }
    function detach(page) {
      const owner = subscribers.values().next().value;
      if (!subscribers.delete(page) || owner !== page) return;
      for (const next of subscribers) {
        try { next({ type: 'turn-owner', requestId }); break; }
        catch { subscribers.delete(next); }
      }
    }
    // What the assistant writes while a research run gathers is notes, not the answer.
    let hideDeltas = !!researchTopic;
    signal?.addEventListener('abort', () => detach(onFrame), { once: true });
    // `all`, `step`: what the assistant itself wrote, a plan and the summary of a step are read from it. `shown`: all the text the page got, our own
    // lines too; every catch-up of a page is made from it. `said`: the app's own sentences in it, with their keys.
    // `replaced`: an answer began anew after a broken connection, so a saved chat may still hold the lost half.
    // `back`: where the text stood before a half that broke off, and what came after it (`since`), until the reply is said again. `broken`: the same after the end of its round.
    const written = { all: '', step: '', reasoning: '', shown: '', said: [], replaced: undefined, back: null, broken: null };
    const progress = new ProgressGuard(); progress.asked = String(message ?? '');
    const openJobs = c.openJobs ??= new BackgroundJobTracker();
    let finalAnswer = false;
    let announcementColonStop = false, lastAssistantBlocks = [], lastAssistantText = '';
    // Of a marker (tool-fix.mjs): the texts this turn sent the assistant (a marker whose request carries one is ours), the time of its newest own event (an older marker is not about the last reply), and the corrections in a row.
    const fix = { texts: new Set(), since: Date.now(), count: 0, waiting: false, ended: null };
    const sentText = text => { fix.texts.add(text); fix.since = Date.now(); };
    let recoveryPrompts = 0;
    let continuationCount = 0, thinkingLoopRecoveries = 0, serverLoopDeferred = false;
    // The frame that closed the turn, for a page that comes back after it (attach).
    let terminal = null;
    // turn-guard.mjs, set up once the route is known.
    let guard = null;
    const toPage = (page, frame) => { try { page(frame); } catch { detach(page); } };
    const boundaries = [];
    const textSoFar = () => ({ type: 'resync', replace: written.replaced, deliverables: [...tracker.outputs.values()], content: written.shown, said: [...written.said], reasoning: written.reasoning, ...(boundaries.length ? { followUps: boundaries.map(b => ({ ...b })) } : {}) });
    const raw = frame => {
      if (frame.type === 'done' || frame.type === 'error') { terminal = frame; handOver(); }
      if (frame.type === 'delta') { written.shown += frame.completedStepFor ? '\n\n' : frame.text ?? ''; written.said.push(...linesOf(frame)); }
      if (frame.type === 'agent-follow-up' || (frame.type === 'queued-message' && frame.state === 'delivered')) {
        boundaries.push({ ...frame.message, offset: written.shown.length, reasoningOffset: written.reasoning.length });
      }
      if (!subscribers.has(onFrame)) onDetachedFrame?.(frame);
      for (const page of [...subscribers]) toPage(page, frame);
    };
    const newTracker = () => new DeliverableTracker(workspacePath, { ...trackerFolders(), claims: folderClaims, owner: chatId });
    const tracker = newTracker();
    let toolsRan = false;   // a turn that ran no tool wrote nothing
    let tracked = false;
    const saidYes = new Map();   // when it got its yes: the wait is no work
    function trackFiles() {
      if (tracked) return;
      try { tracker.snapshot(); tracked = true; } catch { /* no access: no files to show */ }
    }
    function toolOutput(tool) {
      if (!tracked || !['done', 'error'].includes(tool?.state)) return null;
      if (['read', 'read_image', 'glob', 'grep', 'web_fetch', 'web_search', 'read_batch', 'find_tools', 'result_range'].includes(tool.name)) return null;
      toolsRan = true;
      if (['write', 'edit', 'present', 'todo_write'].includes(tool.name)) tracker.runs ??= []; else tracker.ran(saidYes.get(tool.id) ?? Date.now() - (tool.durationMs ?? 0));
      if (tool.state !== 'done' || !['write', 'edit'].includes(tool.name)) return null;
      try { return tracker.check(tool.args?.file_path ?? tool.args?.path, { explicit: true }); }
      catch { return null; }
    }
    const groups = new ActivityGroups({ emit: raw, root: workspacePath });
    const skills = new SkillsUsed({ emit: raw, info: skillInfoFrom(skillsDir()) });
    const emit = frame => {
      if (frame.type === 'reasoning' && frame.text && written.reasoning.length < 2_000_000) written.reasoning += frame.text;
      if (frame.type === 'delta') (written.back ?? written.broken)?.since.push(frame);
      if (frame.type === 'delta' && !frame.own) { written.all += frame.text; written.step += frame.text; if (guard) trip(guard.text(frame.text)); if (hideDeltas) return; }
      if (frame.own) { const { own, ...rest } = frame; frame = rest; }
      if (frame.type === 'delta' && frame.text) groups.text();
      if (frame.type === 'agent-tool' && frame.tool) {
        if (frame.tool.state === 'proposed') {
          const key = randomUUID();
          frame.tool.approvalKey = key;
          const tool = frame.tool;
          if (turn.goalCall) { tool.folder = workspacePath; const call = { name: tool.name, args: tool.args }; tool.right = turn.goalCall('offer', call) ?? undefined; tool.note = turn.goalCall('note', call) ?? undefined; }   // the right that would cover it from now on (goal-rights.mjs), and why it asks again
          const source = approvalSource(turn, tool.id);
          if (source?.record.card === tool) {
            const eventId = pending.get(`${source.sessionId}:${source.callId}`)?.eventId;
            turn.approvals.set(tool.id, { key, tool, source, eventId, revision: turn.policyRevision,
              version: approvalVersion(workspacePath, tool), signature: approvalSignature(tool) });
          }
        } else turn.approvals.delete(frame.tool.id);
        // An earlier reply's marker is no longer this turn's last word, and a call that runs starts the count of corrections again.
        fix.since = Date.now();
        if (['running', 'done', 'error'].includes(frame.tool.state)) fix.count = 0;
        if (frame.tool.approved && frame.tool.state === 'running' && !saidYes.has(frame.tool.id)) { saidYes.set(frame.tool.id, Date.now()); try { if (tracked) tracker.noteGone(); } catch { /* best effort */ } }
        const made = toolOutput(frame.tool);
        raw(frame);
        if (frame.tool.name === 'present' && frame.tool.state === 'done') for (const f of frame.tool.args?.files ?? []) { const d = tracker.shown(f?.path); if (d) raw(d); }
        if (made) raw(made);
        if (tracked && ['pwsh', 'bash'].includes(frame.tool.name) && ['done', 'error'].includes(frame.tool.state)) { for (const gone of tracker.withdrawn()) raw(gone); if (!tracker.truncated) for (const d of tracker.sweep()) { raw(d); groups.addFile(d); } }   // a folder too big for one look is searched at the end only
        if (guard && !(frame.tool.state === 'error' && progress.sleeps(frame.tool))) trip(guard.card(frame.tool));   // "sleep 60; grep DONE build.log" fails until the build is over: the progress guard limits such waits
        groups.card(frame.tool, made);
        skills.card(frame.tool);
        return;
      }
      raw(frame);
    };
    const reporter = new StatusReporter({ emit });
    const retrying = text => reporter.set({ phase: 'waiting', code: 'retrying', text, urgent: true });

    const queuedAt = Date.now();
    c.settled = null;
    emit({ type: 'queued', requestId });
    reporter.set({ phase: 'starting', code: 'starting', text: 'Starting…' });
    // Nobody is there to send a task or a step of a Time-skip again: they wait for the other chats until their own limit ends them.
    const alone = /^(?:task|ts):/.test(chatId), setupSignal = alone ? c.startAbort.signal : AbortSignal.any([c.startAbort.signal, AbortSignal.timeout(startTimeoutMs + sessionReadyMs + controlRpcMs)]);
    // Only Stop or the deadline ends the start: a window can reload during a cold launch.
    if (c.resting) await beforeAbort(() => c.resting, setupSignal);
    const waits = adopt ? null : setInterval(() => { if (jobsSince && Date.now() - jobsSince >= 3000) reporter.set({ phase: 'starting', code: 'waiting-command', text: JOB_WAIT }); }, 500);
    const { rt: runtime, route } = adopt ? { rt: adopt.runtime, route: routeFor(adopt.runtime.profile, choice) } : await beforeAbort(() => ensureRuntime(choice, setupSignal, () => { c.holding = true; }, false, alone ? 2 ** 31 - 1 : restartWaitMs), setupSignal).finally(() => clearInterval(waits));
    if (!route) throw new AgentUnavailable('This model is no longer available.', 'model-unavailable');
    setupSignal.throwIfAborted();
    if (!runtime.profile.lazyTracking) trackFiles();
    knownJobs(c, runtime);   // before the chat can get a new session
    c.holding = true;   // cleared when its turn exists or the start ends (runTurn)
    const { sessionId, fresh } = await beforeAbort(() => sessionFor(c, workspacePath, runtime, {
      vision: route.vision, preset: goal?.preset ?? null,
      signal: setupSignal,
      onWait: () => reporter.set({ phase: 'starting', code: 'assistant-starting', text: 'Starting the assistant…' }),
    }), setupSignal);
    // Plain Chat bypasses the agent: just that gap is carried into the session. Ids tell two equal replies apart.
    const through = sessionMap[chatId]?.plainThrough;
    const offset = through ? historySinceAgent.findIndex(m => m?.id === through) + 1 : 0;
    const carried = fresh ? history : historySinceAgent.slice(offset);
    // Pictures and files of the plain talk are named, not sent again: the person attaches them anew when they are needed (handoff.mjs).
    const omitted = fresh ? historyOmitted : offset ? 0 : interludeOmitted;
    let handoff = conversationHandoff(carried, message, omitted, false, route.contextWindow);
    const contextNotes = [], blind = route.kind === 'local' ? !route.vision : route.textOnly;
    const recalled = fresh && !adopt && recallNote ? recallNote() : null, memoryNote = recalled?.block ?? '';

    // Sent to the Harness when the model or the thinking level changed. A level the route does not have is dropped and the model's own default stands: never an error for the person.
    const own = route.kind === 'local' ? LOCAL_LEVELS.find(([name, arch]) => name.test(String(route.modelId ?? '')) || route.arch === arch || (arch === 'deepseek' && /^deepseek/i.test(String(route.arch ?? '')))) : null;
    const asked = thinking === 'Default' || thinking === 'Provider default'
      ? null
      : effortOf(thinking ?? own?.[2] ?? 'Medium');
    const level = own?.[1] === 'hy4-flash' && route.hy41TwoLevel === true ? (asked === 'off' ? 'off' : 'high')
      : (own?.[1] === 'hy4flash' && asked === 'low') || (/^hy4-?flash$/.test(own?.[1] ?? '') && ['medium', 'minimal'].includes(asked)) ? 'high' : asked;
    // The thinking budget and the Expert sampling go through the forwarding endpoint, on a copy of the route: the Harness cannot send them.
    const budget = level === 'off' ? 0 : nearestBudget(thinkingBudget);
    const sampling = proxyBase && route.shaped ? expertSampling() : null;
    const provider = agentProvider(route, { budget, sampling, forwardAlways });
    const wanted = `${provider}/${route.modelId}/${level ?? ''}/${route.vision ? 'v' : ''}`;
    // Stop does not wait for these: a change that lands later must not meet the next message, so the session is given up then.
    const changing = work => { c.changing = true; return work.finally(() => { c.changing = false; }); };
    // The Harness cannot read the log of this session, now or later: a broken line, or a number that is no count (strata-stream-repair.mjs, isCount) from an older version.
    const UNREADABLE = /stored session .* is corrupt|Session projection read failed/s;
    const damaged = why => {
      log(`agent · the saved session ${sessionId} is damaged and was set aside: ${why}`);
      ownership.retire(c.id, sessionId);
      return new AgentUnavailable('The saved working notes of this chat are damaged. Send your message again: the assistant goes on from the messages you see here.', 'session-damaged', why);
    };
    if (c.route !== wanted || c.routeGeneration !== runtime.generation || c.vision !== !!route.vision) {
      const select = effort => changing(boundedRpc(runtime, 'session/selectModel', { request: { sessionId, provider, model: route.modelId, ...(effort ? { reasoningEffort: effort } : {}) } }, setupSignal));
      try {
        try { await select(level); } catch (e) { if (!level || e.code === 'session/not-found' || agentUnreachable(e)) throw e; try { if (level !== 'off' || route.kind === 'local') throw e; await select('low'); } catch { await select(null); } }
      } catch (e) {
        if (e.code === 'session/not-found') ownership.retire(c.id, sessionId);
        if (UNREADABLE.test(e.message)) throw damaged(e.message);
        if (e.code !== 'session/model-unavailable' || agentUnreachable(e)) throw noAnswer(e, `session ${sessionId}: the model was not set`, setupSignal);
        throw new AgentUnavailable(`The coding assistant could not use ${route.name}. Pick the model again and retry.`, 'model-unavailable', e.message);
      }
      c.route = wanted; c.routeGeneration = runtime.generation; c.vision = !!route.vision;
    }

    // The mode of the chat, read as late as possible, but no wider one than the message was sent in (`mode`). Later changes go through setMode.
    let ready = setupSignal;
    const modeNow = () => planTask ? 'plan' : narrower(mode, rights(c.pick));
    /** The page puts the words back into the box (store.ts). */
    const notSent = (e, want) => (!admission || e.code !== 'mode-unavailable' ? e : new AgentUnavailable(`${MODE_PRESETS[want].name} could not be set, so your message was not sent.${/^Strata could not set/.test(e.message) ? '' : ' ' + e.message}`, e.code, e.details));
    const inMode = () => beforeAbort(() => changeMode(c, async () => { ready.throwIfAborted(); const want = modeNow(); c.mode = undefined; try { await applyMode(runtime, sessionId, want, ready, changing); } catch (e) { throw UNREADABLE.test(e.details) ? damaged(e.details) : notSent(e, want); } c.mode = want; }), ready);
    if (!adopt) await inMode();
    if (goal?.set) {
      // The plugin takes the goal and says what the check says now. No answer: nothing starts.
      const contract = await goalPlugin(runtime, sessionId, 'set ' + JSON.stringify(goal.set), c.startAbort.signal, 6 * 60_000);
      if (goal.settled(contract, sessionId)) return { sessionId, requestId };   // decided without a model call
    } else if (!goal && !adopt) {
      const news = goalNews(chatId);
      if (news) await goalPlugin(runtime, sessionId, 'note ' + news.text, setupSignal).then(news.told, e => log(`agent · ${chatId}: the note about goals did not arrive: ${e.message}`));
    }
    setupSignal.throwIfAborted();
    c.settled = sessionId;

    // Does the message fit the window? By the model server's own count (context-fit.mjs), before anything is sent. What cannot be counted goes through: the Harness recovers from a refusal by itself.
    if (!goal && !adopt && route.kind === 'local') {
      const fit = await beforeAbort(() => fitCheck({ runtime, route, sessionId, fresh, carried: handoff.prompt, message }).catch(() => null), setupSignal);
      if (fit?.dropHistory) handoff = conversationHandoff(carried, message, omitted, true);
      if (fit?.action === 'too-large') {
        reporter.clear();
        const values = [grouped(fit.tokens), grouped(fit.window)];
        const text = fill(FIT_TEXT.tooLarge, values);
        emit({ type: 'error', message: text, key: FIT_TEXT.tooLarge, values, code: 'CONTEXT_MESSAGE_TOO_LARGE', tokens: fit.tokens, window: fit.window });
        return { error: text };
      }
      if (fit?.action === 'summarize') {
        reporter.set({ phase: 'compacting', code: 'compacting', text: FIT_TEXT.summarizing });
        ready = c.startAbort.signal; c.summary = true; c.watched = null;   // a summary may take longer than the start: only Stop ends it
        const done = await beforeAbort(() => compactChat(runtime, sessionId, ready), ready).finally(() => { c.summary = false; });
        reporter.set({ phase: 'waiting', code: 'reading-prompt', text: 'Reading your message…' });
        if (done.ok) emit(summarizedNote(done.before, done.after, fit.window));
      }
    }

    while (c.modeChanging || (!adopt && c.mode !== modeNow())) await (adopt ? c.modeChanging.promise : inMode());
    if (adopt && (!c.mode || narrower(c.mode, rights(c.pick)) !== c.mode)) { await cancelWork(runtime, sessionId).catch(() => {}); throw new Error('this chat is not in the mode that the person picked'); }
    const appliedMode = c.mode, pickHere = () => chats.get(shown(chatId))?.pick;   // of the chat that the person sees
    ready.throwIfAborted();
    allowWork(chatId);
    const projector = new TurnProjector({ policy: MODE_PRESETS[appliedMode].approval, window: route.contextWindow, catchUp: true });
    projector.queuedAt = queuedAt;
    // the limits for searches and rewrites in one turn would stop a long goal
    guard = goal ? new GoalGuard() : new TurnGuard({ plan: !!planTask });
    projector.onStatus = update => { if (!turn.parentOpen && update.phase === 'waiting' && working()) return; reporter.set(update); };
    const running = knownJobs(c, runtime);
    const turn = {
      sessionId, projector, route, runtime, requestId, workspacePath, history, isAttached, trackFiles,
      live: !!adopt, lastSeq: adopt ? adopt.seq - 1 : -1,
      ended: deferred(), follow: null, snapshot: deferred(), finished: false, prompted: false, stopBeforePrompt: false,
      abortFromRuntime: reason => { sayGoalRests(); return finishTurn(reason); }, finish: failure => finishTurn(failure),
      // Helpers that the Harness started for this chat.
      children: new Map(), subagentCalls: new Map(),
      // `left`: this turn left them running. The ones of earlier turns are never ended by Stop.
      jobs: new Map((running ?? []).map(j => [j.id, { ...j, call: 'earlier', left: false }])),
      parentOpen: false, stopping: false, adopted: !!adopt, settleTimer: null, mode: appliedMode,
      approvals: new Map(), policyRevision: 0, planning: !!planTask, publishControl: raw, announce: emit,
      pendingSteers: new Map(), steerAdmissions: new Set(), followUps: [],
      plan: null, advancing: false, forGoal: !!goal, goalRun: false, step: { results: 0, open: null, complete: false }, callNames: new Map(), hiccups: 0, downSince: 0, badReads: 0, roundText: null, lastActivity: Date.now(), heard: Date.now(), engineMark: null, watchdog: null,
      research: researchTopic ? { phase: 'gather', nudged: false, waitingStart: false } : null, wake: isWakeTurn || !!goal?.set, goalCall: goal?.onCall ?? null, unanswered: 0, gate: false, fix,
    };
    turn.newWords = () => { progress.newInstruction(); turn.idleRounds = 0; turn.told = true; };   // the person said something: what went on before counts no more, nor does this round
    c.turn = turn; c.holding = false; progress.commandRuns = () => turn.goalRun && turn.jobs.size > 0;
    // Commands of earlier turns that worked on, with what the folder held then.
    const earlier = c.leftFiles?.folder === workspacePath ? c.leftFiles : null;
    for (const id of earlier?.jobs.keys() ?? []) if (!turn.jobs.has(id)) commandOver(earlier, id);
    const jobOver = id => { commandOver(earlier, id); turn.jobs.delete(id); };
    if (!adopt) c.wakeOptions = { workspacePath, choice, thinking, thinkingBudget };
    if (goal) c.proof ??= knownProof(chatId, workspacePath);
    const saveJobs = () => saveCommands(chatId, sessionId, turn.jobs.values());
    const prompt = (text, { id = requestId, mode = 'queue', pictures = [] } = {}) => boundedRpc(runtime, 'session/prompt', { request: { requestId: id, sessionId, mode, content: [{ type: 'text', text }, ...pictures] } });
    const children = () => [...turn.children.values()], working = () => children().some(h => !h.done);
    turn.updateSnapshot = () => ({
      sessionId, requestId, mode: turn.mode, finished: turn.finished, stopping: turn.stopping,
      text: written.all, reasoning: written.reasoning,
      followUps: turn.followUps, helpers: children().map(child => child.cp.agent())
    });
    function showFollowUp(entry) {
      if (entry.shown) return;
      entry.shown = true;
      entry.message.at = new Date().toISOString();
      turn.newWords();
      turn.followUps.push(entry.message);
      emit({ type: 'agent-follow-up', message: entry.message });
    }
    if (adopt) { log(`agent · ${chatId}: the agent started a turn by itself (a background job finished); following it as ${requestId}`); onWake(chatId, requestId); }
    else if (wakeOrigin) { log(`agent · ${chatId}: resuming after a background command settled as ${requestId}`); onWake(chatId, requestId); }
    if (goal?.set) onWake(chatId, requestId);
    if (workspacePath) folderClaims.begin(workspacePath, chatId, inShared => { if (tracked) tracker.rebase(inShared); });
    /**
     * A page that comes back or joins gets one catch-up: the start, the text so far (a `resync`), every tool card and question as it is now. Then it
     * gets the live frames like the others, which keep the turn.
     */
    const startFrame = late => ({ type: 'start', model: route.name, contextMax: route.contextWindow, demo: false, remoteModel: route.kind === 'api', agent: true, mode: turn.mode, pick: pickHere(), sessionId, requestId, skills: [], ...late, ...(planTask ? { planning: true } : {}) });
    turn.reattach = ({ onFrame, signal: again }) => {
      let alive = true;   // a page whose connection fails during the catch-up never joins
      const newcomer = frame => { if (!alive) return; try { onFrame(frame); } catch { alive = false; } };
      newcomer(startFrame({ resumed: true, follower: isAttached() }));
      newcomer(textSoFar());
      for (const frame of contextNotes) newcomer(frame);
      for (const message of turn.followUps) newcomer({ type: 'agent-follow-up', message });
      for (const t of projector.tools.values()) if (t.card) newcomer({ type: 'agent-tool', tool: t.card });
      for (const child of turn.children.values()) {
        newcomer(rowFrame(child));
        for (const entry of child.cp.tools.values()) if (entry.asked) newcomer({ type: 'agent-tool', tool: entry.card });
      }
      for (const f of skills.frames()) newcomer(f);
      for (const q of questions.values()) if (q.chatId === chatId) newcomer({ type: 'agent-question', callId: q.callId, questions: q.items, agentName: q.agentName });
      if (!alive || again?.aborted) return;
      subscribers.add(onFrame); handOver();
      again?.addEventListener('abort', () => detach(onFrame), { once: true });
    };
    c.attachReady?.resolve(turn);
    /**
     * A turn must always end: when nothing comes for a while (a tool that never returns, a quiet model server, a lost event) it is stopped with a plain
     * message. A running tool gets longer than a quiet model (a build can be silent for minutes).
     */
    const endStalled = sinceMs => {
      const mins = Math.max(1, Math.round(sinceMs / 60_000));
      turn.stallNote = `The assistant stopped answering for ${mins > 1 ? mins + ' minutes' : 'a minute'}, so I ended this turn. Anything it already finished is kept. ${turn.goalCall ? 'The goal goes on by itself.' : turn.goalRun ? 'Type /goal resume to go on.' : 'Send your message again to go on.'}`;
      void stop(chatId, { waitMs: Math.min(20_000, stallMs / 2) }).catch(() => {});
    };
    const tickMs = Math.min(15_000, Math.max(200, Math.floor(stallMs / 4)));
    let lastTick = Date.now();
    turn.watchdog = setInterval(() => {
      // The PC slept: that time says nothing about the model or about the work of a helper.
      const late = Date.now() - lastTick - tickMs; lastTick = Date.now();
      if (late > tickMs) {
        const moved = at => Math.min(Date.now(), at + late);   // an event may have come before this look
        for (const k of ['lastActivity', 'heard', 'heardAny', 'engineMarkAt', 'engineSeenAt', 'promptedAt', 'downSince', 'idleSince']) if (turn[k]) turn[k] = moved(turn[k]);
        for (const h of turn.children.values()) { if (h.cp.workStartedAt) h.cp.workStartedAt = moved(h.cp.workStartedAt); h.guard.slept(late); }
        progress.slept(late);
      }
      if (turn.finished || turn.stopping) return;
      // Longer than the person's limit: only that helper is stopped, and the chat gets its report.
      const helperLimit = Number(helperLimitMs()) || 0;
      if (helperLimit > 0) {
        for (const h of turn.children.values()) {
          if (h.done || h.limitHit || h.cp.status !== 'working' || !h.cp.workStartedAt || Date.now() - h.cp.workStartedAt < helperLimit) continue;
          h.limitHit = true; h.cp.limitReached = true;
          void turn.stopChild(h).catch(e => log(`agent · helper limit: ${e.message}`));
        }
      }
      // What waits for the person is no stall. An approval whose event was lost is not counted, so it still ends.
      const waitingForUser = [...questions.values()].some(q => q.chatId === chatId)
        || [...turn.approvals.values()].some(a => pending.has(`${a.source.sessionId}:${a.source.callId}`));
      if (waitingForUser) {
        turn.lastActivity = Date.now();
        // After a while the chain keeps the question and sets the goal aside. 'nobody': the work is done and only its check waits.
        const [id, asked] = turn.goalCall ? [...turn.approvals].find(([, a]) => pending.has(`${a.source.sessionId}:${a.source.callId}`)) ?? [] : [];
        if (asked && turn.goalCall('unanswered', { ms: turn.unanswered += tickMs, name: asked.tool.name, args: asked.tool.args }) === 'nobody') void approve({ chatId, callId: id, approvalKey: asked.key, decision: 'nobody' }).catch(() => {});
        return;
      }
      const helpers = children().filter(h => !h.done);
      const cards = [...projector.tools.values(), ...helpers.flatMap(h => [...h.cp.tools.values()])].map(x => x.card);
      // A tool, a summary, or a command that keeps a finished step open (plugins/strata-hold.mjs), in the chat or in a helper.
      const toolRunning = turn.compacting || turn.gate || cards.some(x => x?.state === 'running' || x?.state === 'proposed')
        || turn.betweenSteps && turn.jobs.size > 0 || helpers.some(h => h.betweenSteps && h.jobs.size > 0);
      // A tool server that the person allowed longer calls gets that long, plus a minute.
      const allowed = Math.max(0, ...cards.filter(x => x?.state === 'running').map(x => Object.entries(runtime.profile?.toolLimits ?? {}).find(([prefix]) => x.name?.startsWith(prefix))?.[1] ?? 0));
      const limit = toolRunning || route.ownServer ? Math.max(stallToolMs, allowed && allowed + 60_000) : stallMs;
      // Our prompt still waits behind something else in this session.
      const waiting = !turn.live && turn.box?.some(m => m?.source?.rpcId === requestId);
      if (waiting && Date.now() - Math.max(turn.heardAny ?? 0, turn.promptedAt ?? 0) < stallToolMs) { turn.lastActivity = Date.now(); return; }
      // The message never showed up in the events of the session within liveMs: this turn cannot reach the page, whatever the engine does for other chats.
      if (!turn.live && turn.promptedAt && Date.now() - turn.promptedAt >= liveMs) {
        log(`agent · ${chatId}: this turn never became live ${Math.round((Date.now() - turn.promptedAt) / 1000)} s after the prompt was accepted (session ${sessionId}); ending it`);
        endStalled(Date.now() - turn.promptedAt);
        return;
      }
      // A local engine that reads a long prompt sends nothing for minutes. Its /metrics progress counts as activity, for at most engineGraceMs after the
      // Harness last spoke: progress for another chat cannot keep a lost turn alive for ever. A busy engine whose mark has not moved yet (one slow
      // prompt chunk) keeps the turn for ENGINE_QUIET_MS.
      const engines = new Set(turn.route?.kind === 'local' ? [turn.route.instanceId] : []);
      for (const h of helpers) { const r = runtime.profile.routes.find(x => x.kind === 'local' && x.route === h.provider); if (r) engines.add(r.instanceId); }
      if (engines.size) {
        let mark = null;
        try { mark = [...engines].map(id => engineProgress(id)).filter(Boolean).join('+') || null; } catch { /* no progress known */ }
        if (engineKeepsTurnAlive(turn, mark, { graceMs: engineGraceMs, gapMs: Math.min(60_000, stallMs) })) return;
      }
      if (turn.route?.kind !== 'local') {
        const bytes = modelBytes.get(turn.route?.route);
        if (bytes && Date.now() - bytes < limit && Date.now() - turn.heard < engineGraceMs) return;
      }
      if (Date.now() - turn.lastActivity < limit) return;
      endStalled(Date.now() - turn.lastActivity);
    }, tickMs);
    turn.watchdog.unref?.();
    /** The pages this turn really opened (HTTP 2xx with some text): the address asked for and the one that answered. A helper of an earlier turn brings its old cards along, they do not count. */
    function openedPages() {
      const all = [...projector.tools.values(), ...children().flatMap(h => [...h.cp.tools.values()].filter(x => x.calledAt >= projector.startedAt))];
      const shown = all.filter(x => /browser_(?:open|navigate)$/.test(x.card?.name ?? '') && x.card.state === 'done' && /^https?:/.test(x.card.args?.url ?? '') && !/chrome-error:/.test(x.card.result ?? '')).map(x => [x.card.args.url]);
      const pages = [...shown, ...all.filter(x => x.card?.name === 'web_fetch' && x.card.state === 'done').map(x => [x.card.args?.url, /^Fetched (\S+) \(HTTP 2\d\d\)\s+(?!External web[^\n]*\s*$)\S/.exec(String(x.card.result ?? ''))?.[1], x.card.result]).filter(p => p[1] && !/This page shows almost no text without JavaScript/.test(p[2])).map(p => p.slice(0, 2))];
      return { count: pages.length, has: url => pages.flat().some(p => pageKey(p) === pageKey(url)) };
    }
    /** The model server refused or is down: a research run starts no next phase. */
    const brokeOff = () => projector.ended?.kind === 'error' && projector.ended.error?.code !== 'EMPTY_RESPONSE';
    async function finishTurn(failure, details = null) {
      if (turn.finished) return;
      turn.finished = true;
      // The gateway acknowledges a cancel before any work stops. Only the last events of a session confirm that it ended.
      if (turn.stopping && !failure && turn.prompted &&
          (!turn.atRest() || children().some(child => !child.confirmedEnd))) {
        retireSession(c, sessionId);
        failure = 'The assistant or a helper did not confirm that it stopped. Check the workspace before repeating an action.';
      }
      if (turn.stallNote) failure = turn.stallNote;
      turn.snapshot.resolve();
      for (const [k, v] of questions) if (v.chatId === chatId) { questions.delete(k); emit({ type: 'agent-question-end', callId: v.callId }); }
      for (const [k, v] of pending) if (v.sessionId === sessionId || turn.children.has(v.sessionId)) pending.delete(k);
      clearTimeout(turn.settleTimer);
      clearTimeout(turn.stopDeadline);
      clearTimeout(turn.loopCancelTimer);
      clearInterval(turn.watchdog);
      turn.follow?.close();
      for (const child of turn.children.values()) {
        child.follow?.close();
        clearTimeout(child.flush);
        clearTimeout(child.stopDeadline);
        if (!child.done) finishChild(child, { kind: 'interrupted' });
      }
      if (turn.stopping && !failure) projector.ended = turn.guard ? { kind: 'completed' } : { kind: 'aborted', reason: { kind: 'user' } };
      reporter.clear();
      const extra = [];
      for (const since of [...[...turn.jobs.values()].map(j => j.since), ...children().flatMap(h => [...h.jobs.values()])]) if (since) tracker.ran(since);
      for (const gone of tracker.withdrawn()) emit(gone);
      try {
        if (toolsRan && tracked) for (const d of tracker.sweep()) { emit(d); groups.addFile(d); }
        if (earlier) {
          earlier.tracker.learn(tracker);   // this turn's own files are no files of the earlier command
          earlier.tracker.withdrawn();
          if (earlier.tracker.runs) earlier.tracker.sweep();
          for (const d of earlier.tracker.outputs.values()) if (!tracker.outputs.has(d.path)) { tracker.outputs.set(d.path, d); emit(d); groups.addFile(d); }
        }
        c.leftFiles = null;
        const stays = earlier?.jobs.size > 0, busy = !!workspacePath && folderClaims.busy(workspacePath, chatId);
        if (turn.jobs.size && (stays || tracked)) {
          const next = newTracker(); next.snapshot(stays ? earlier.tracker : tracker);
          if (busy) next.rebase(rel => folderClaims.overlapped(workspacePath, chatId, rel));
          c.leftFiles = { tracker: next, folder: workspacePath, hp: runtime.hp, jobs: new Map([...turn.jobs.keys()].map(id => [id, earlier?.jobs.get(id) ?? Date.now()])) };
        }
        // Nor of a command that another chat left running here. While a third turn works too, nobody can tell: all is taken as known.
        if (workspacePath) for (const { leftFiles: left } of chats.values()) if (left?.folder && left !== c.leftFiles && (isWithin(workspacePath, left.folder) || isWithin(left.folder, workspacePath))) {
          if (busy) left.tracker.rebase(rel => isWithin(workspacePath, join(left.folder, rel))); else left.tracker.learn(tracker);
        }
      } catch { /* never blocks the end of a turn */ }
      if (workspacePath) { folderClaims.end(workspacePath, chatId); for (const other of chats.values()) lookLeft(other); }
      groups.end();
      if (researchTopic && !failure && !turn.stopping && !brokeOff()) { const pages = openedPages(); const sources = parseSources(written.all).map(s => (pages.has(s.url) ? s : { ...s, opened: false })); if (sources.length) extra.push({ type: 'research', topic: researchTopic, sources });
        const not = sources.filter(s => s.opened === false).map(s => s.url);
        if (!turn.research.told && (!pages.count || not.length)) extra.push(ownWords([pages.count ? keyed('Listed above but not opened by me: {0}', not.join(', ')) : keyed('I did not open any page for this answer, so nothing in it is confirmed.')])); }
      try { extra.push(...settlePlan(failure)); } catch (e) { if (e.unsaved) extra.push({ type: 'delta', own: true, text: `\n\n${e.message}\n`, key: e.message }); else log(`agent · ${chatId}: ${e?.message}`); }   // it must never break the end of a turn
      // A turn the app stopped, or one that ended with no words, ends with one plain message (a plan card carries it itself).
      let noteReason = turn.guard ?? null;
      if (fix.ended && !noteReason && !failure) {
        noteReason = fix.ended;
        if (noteReason === 'tool-calls') extra.push(endNote());
      }
      // The saved goal follows the Harness: the person may have ended it in an ordinary message, or by Stop after its end. The last frame of this stream may still say "active".
      const was = savedGoal(chatId), goalNow = !failure && !goal?.set && (turn.goalRun || was) ? goalObject(await goalGet(turn.stopping && !turn.goalRun ? AbortSignal.timeout(2000) : null), chatId) : null, goalEnd = turn.goalRun ? goalNow?.phase : undefined;
      // Stopped behind its end: the goal is over all the same, and the bar has its facts.
      const over = goalEnd === 'complete' && (noteReason?.startsWith('goal-') || (!turn.goalOver && turn.held !== 'complete')) ? ended(chatId, goalNow.id, goalClaim(c.proof, turn.step)) : null; if (over) Object.assign(goalNow, endOf(chatId, goalNow.id));
      if (goalNow && was && savedGoal(chatId) === was && (turn.stopping || was.phase !== goalNow.phase)) { extra.push({ type: 'goal', goal: tellGoal(chatId, goalNow) }); }
      const closing = goal?.closing?.(failure ? null : turn.guard);   // how a goal of the engine ended. Null after Stop, Pause and Remove, but for a goal that had ended before
      // The refusal is not why it ends: only the closing words of a complete goal are missing, or the person paused while it was waited out, or the goal is over.
      if (['error', 'blocked'].includes(projector.ended?.kind ?? 'error') && (closing ? true : goalEnd === 'complete' ? !recoveryPrompts : goalEnd === 'paused' && !turn.gaveUp)) projector.ended = { kind: 'completed' };
      // A reply that the length limit cut says so, and what was lost.
      const cutEnd = !failure && !turn.stopping && projector.ended?.kind === 'max-tokens';
      if (cutEnd && !noteReason && (!turn.goalRun || goalEnd === 'complete')) {   // a goal that stops says why in its own line (goalEnding)
        const note = cutNotice(projector.cut());
        extra.push({ type: 'delta', own: true, text: `\n\n${note.text}`, key: note.key, values: note.values, noteReason: 'cut' });
      }
      const emptyCompletion = projector.ended?.kind === 'error' && projector.ended.error?.code === 'EMPTY_RESPONSE';
      if (turn.backgroundJobOpen && !noteReason && !failure && !turn.stopping) {
        noteReason = 'background-job';
        extra.push({ type: 'delta', own: true, text: `\n\n${BACKGROUND_JOB_NOTE}`, noteReason: 'background-job' });
      }
      if (!noteReason && !cutEnd && guard && !failure && !turn.stopping && !turn.goalRun && !turn.research?.told && !emptyCompletion) {
        noteReason = guard.silent({ ended: projector.ended, wrote: finalAnswer, acted: projector.tools.size > 0 });
      }
      if (over && noteReason?.startsWith('goal-')) { noteReason = null; extra.push(ownWords(over, { mark: '*' })); }   // nothing is paused
      if (closing) { noteReason = null; extra.push(ownWords([closing.line], { mark: '*' })); }
      if (noteReason && !extra.some(f => f.type === 'plan' && f.event === 'proposed')) { const note = guardNote(noteReason); if (note) extra.push(note); }
      if (noteReason && noteReason !== turn.guard) logTurnGuard(noteReason, `ended=${projector.ended?.kind ?? 'none'}`);
      for (const f of extra) emit(f);
      // The engine's own speed (tokens over decode time), as the Monitor shows it.
      const engine = !failure && route.kind === 'local' ? await engineSpeedOf(route, projector) : null;
      // Not awaited: nobody waits for finishTurn. What the person removed or changed meanwhile holds. "active" is the answer of a Harness that has not read the cancel yet, no answer that of one that is gone: the goal rests.
      if (failure && turn.goalRun && was) void goalGet().then(view => { const now = view === undefined ? { ...was } : goalObject(view, chatId); if (now?.phase === 'active') Object.assign(now, goalDone() ? { phase: 'complete', ...endOf(chatId, was.id) } : { phase: 'paused' }); if (now && savedGoal(chatId) === was) tellGoal(chatId, now); });
      const frames = failure ? [{ type: 'error', message: plainAgentFailure(failure), details: details ?? failure, code: 'AGENT_STOPPED', ...(turn.stopping && !turn.guard && !turn.stallNote ? { stopAsked: true } : {}) }] : projector.finish({ model: route.name, contextMax: route.contextWindow, engine });
      Object.assign(frames.at(-1), projector.accounting({ children: turn.children.values(), recoveryPrompts }));
      if (turn.goalRun) { if (!failure && !turn.stopping && goalEnd !== 'complete') Object.assign(frames.at(-1), goalRefusal(projector.ended)); }
      else if (!failure && emptyCompletion && !turn.stopping) {
        const key = GUARD_NOTES[projector.tools.size > 0 ? 'work-only' : 'empty'];
        Object.assign(frames.at(-1), { message: key, key, details: projector.ended.error.message });
      }
      if (noteReason && frames.at(-1)?.type === 'done') frames.at(-1).noteReason = noteReason;
      if ((goalEnd || closing?.missed) && frames.at(-1)?.type === 'done') frames.at(-1).goalPhase = goalEnd ?? 'missed';
      if (chatId.startsWith('task:') && turn.jobs.size) frames.at(-1).stillRunning = [...turn.jobs.values()].map(j => j.label);   // they end with the session of the task
      for (const f of frames.slice(0, -1)) emit(f);
      // Messages that were not delivered between steps go back to the page, to be sent as ordinary ones. Without a page they wait for the one that comes
      // back (attach) or for Resume; behind a goal of the engine until it is over (it may go on in a new session, or have ended beside an ordinary reply).
      const messages = isAttached() && (goal?.set ? closing : turn.goalRun || !goalOpen(chatId)) ? releaseQueue(chatId) : [];
      if (messages.length) emit({ type: 'queued-release', messages, queue: queueView(chatId) });
      if (turn.stopping) await c.resting;   // Stop may have come just now
      if (turn.stopping && !turn.guard && frames.at(-1).type === 'done') Object.assign(frames.at(-1), { finishReason: 'aborted', cancelled: true });
      receipt?.finish(failure || frames.at(-1)?.type === 'error' ? 'interrupted' : turn.stopping ? 'cancelled' : 'completed', turn.lastSeq);
      for (const f of frames.slice(-1)) emit(f);
      c.turn = null;
      // What a page that was away needs to show the end of this turn (attach).
      c.last = { wake: isWakeTurn, goal: turn.goalRun && !goal?.set, taken: isAttached(), away: [...subscribers].filter(page => !here(page)), replayed: false, evicted: false, requestId, sessionId,
        mode: turn.mode, model: route.name, contextMax: route.contextWindow, remoteModel: route.kind === 'api',
        replace: written.replaced, content: written.shown.slice(0, 4_000_000), said: written.said, reasoning: written.reasoning, files: [...tracker.outputs.values()], cards: [...projector.tools.values()].filter(t => t.card).map(t => t.card), agents: children().map(child => child.cp.agent()),
        followUps: turn.followUps, boundaries, contextNotes, closingNotes: skills.frames(), terminal, own: [...turn.jobs.values()].filter(j => j.call !== 'earlier').map(j => j.id) };
      // two background commands that end while the app is closed both reach the chat
      if (c.last.wake && !c.last.taken && !goal?.set) c.woken = [...(c.woken ?? []).filter(w => !w.taken), c.last].slice(-WOKEN_KEPT);
      noteRetainedLast(chatId);
      turn.ended.resolve({ reason: projector.ended, failure: failure ?? null, taken: isAttached(), mode: turn.mode, requestId, guarded: !!turn.guard, stalled: !!turn.stallNote });
      endOwnCommands();
      c.running = { sessionId, runtime, jobs: [...turn.jobs.values()].map(({ id, label }) => ({ id, label })) };
      // After Stop, a guard and for a paused goal the chat rests until the next message or Resume. A message to a chat with a paused goal does not change that: only a command that it started itself wakes the chat.
      const stopped = turn.stopping && !turn.stallNote;
      c.quietWake = stopped || (savedGoal(chatId)?.phase === 'paused' && (turn.goalRun || !!c.quietWake));
      c.ownJobs = new Set(stopped || turn.goalRun || planTask ? [] : [...(c.ownJobs ?? []), ...c.last.own]);
      settle(c);
      if (rt === runtime && sessionHere(c) === sessionId) armWake(c, runtime, sessionId, turn.lastSeq);
      usePick(c);
      notifyIdle();
    }

    emit(startFrame());
    const cutRules = adopt ? null : rulesNote(route.contextWindow);
    if (cutRules) emit(cutRules);
    if (!adopt) for (const notice of mcpSkippedNotices([...runtime.hp.toolServerFaults?.().keys() ?? []].map(name => ({ name: name.replace(/^custom-/, ''), why: 'lost' })))) emit({ type: 'notice', ...notice });

    // A resumed helper keeps its id: its creation is in the history of the parent, and the Harness tells of it no second time.
    const knownChildren = new Map();
    turn.follow = followSession(runtime.gw, { address: { kind: 'session', sessionId }, assistantStream: true }, {
      onItem: item => {
        if (item.type === 'snapshot') {
          if (turn.lastSeq < 0) openJobs.reconcileFromRecords(item.records);
          // The projection covers helpers made hundreds of messages ago without opening old pages.
          const catalog = item.projections?.values?.subagentCatalog;
          if (Array.isArray(catalog)) for (const entry of catalog) {
            if (typeof entry?.id === 'string') knownChildren.set(entry.id, { ...entry, childId: entry.id });
          }
          // A fork can hold inherited catalog events: only the projection proves which sessions this parent owns.
          if (!Array.isArray(catalog)) for (const record of item.records ?? []) {
            if (record.type === 'event' && record.event.type === 'subagent/catalog') {
              const entry = record.event.data;
              knownChildren.set(entry.childId, entry);
            }
          }
          const local = Array.isArray(catalog)
            ? catalog.filter(entry => entry?.mode === 'continuable' || entry?.mode === 'one-shot').map(entry => entry.id) : [];
          try { ownership.children(chatId, sessionId, local); }
          catch (e) { loseSessionStream(e.message); return; }
          for (const r of item.records ?? []) if (r.type === 'event' && r.event.type === 'job/settled') endedBetween(c, r.event.data);   // between the watch and this turn
          if (!turn.observedSnapshot && !adopt) turn.lastSeq = item.cursor;
          else for (const r of item.records ?? []) if (r.type === 'event' && r.event.seq > turn.lastSeq) handle({ type: 'event', event: r.event });
          if (!turn.observedSnapshot) turn.box = [...(item.projections?.values?.inbox?.['next-turn'] ?? [])];
          turn.observedSnapshot = true;
          turn.snapshot.resolve();
          return;
        }
        handle(item);
      },
      onEnd: () => loseSessionStream('stream closed'),
      onError: e => loseSessionStream(e.message),
    }, adopt ? adopt.seq - 1 : undefined);

    function loseSessionStream(message) {
      if (turn.finished) return;
      if (turn.prompted) {
        retireSession(c, sessionId);
        void cancelWork(runtime, sessionId).catch(() => {});
        for (const child of turn.children.values()) if (!child.done) void interruptChild(runtime, sessionId, child.id).catch(() => {});
      }
      sayGoalRests();
      void finishTurn(`The agent lost the session stream: ${message}`);
    }
    /** The model has called the goal complete, only its closing words are missing. The end of one step is not the end of a list. */
    function goalDone() { return turn.step.complete && !turn.plan; }
    /** The Harness, or its stream, is gone in the middle of a goal. One of the engine goes on by itself. */
    function sayGoalRests() {
      const saved = savedGoal(chatId); if (turn.finished || !turn.goalRun || !['active', 'paused'].includes(saved?.phase)) return;
      emit(ownWords(goalDone() ? ended(chatId, saved.id, goalClaim(c.proof, turn.step)) : goalEnding({ phase: 'paused' }), { mark: '*' }));
    }

    function logTurnGuard(reason, extra = '') {
      log(formatTurnGuardLog({ reason, model: route?.name ?? route?.modelId ?? 'unknown', drafter: route?.drafter ?? 'unknown', lastBlocks: lastAssistantBlocks, openCommands: openJobs.count, extra }));
    }

    /** Research that cannot search any more ends the gathering, not the run: what was read becomes the answer. */
    function endGathering(reason) {
      if (turn.research?.phase !== 'gather' || !/^searches/.test(reason)) return false;
      turn.research.limited = true; guard = new TurnGuard();
      void cancelWork(runtime, sessionId).catch(() => {});
      return true;
    }

    /** The model began a goal in an ordinary message, or its rounds go on in this turn: from here on it is a goal run. */
    function goalBegan() {
      if (turn.goalRun) return;
      turn.goalRun = true; turn.roundCalls = 1; guard = new GoalGuard();
    }
    /** The guard says stop: the turn ends like after Stop, but as a normal end with a plain message (finishTurn). */
    function trip(reason) {
      if (!reason || turn.guard || turn.finished || turn.stopping || endGathering(reason)) return;
      if (turn.goalRun && /^(repeated-|no-progress)/.test(reason)) reason = 'goal-stalled';
      turn.guard = reason;
      logTurnGuard(reason, `searches=${guard?.searches ?? 0}, failedInARow=${guard?.failedInARow ?? 0}, planRewrites=${guard?.rewrites ?? 0}`);
      void stop(chatId).catch(() => {});
      clearTimeout(turn.settleTimer);   // at the end of a round it is due already: it would end the run before the goal is paused, and the goal would go on
    }

    /** #7979/#9225: stop a looping reasoning stream and send 1 recovery nudge (defer first loop when server-side reasoning_loop_recovery is enabled; end on 2nd loop). */
    function handleRepeatedThinking() {
      if (turn.guard || turn.finished || turn.stopping || turn.loopRecovering || turn.loopRecoveryWaiting) return;
      if (thinkingLoopRecoveries === 0 && route?.reasoningLoopRecovery === true && !serverLoopDeferred) {
        serverLoopDeferred = true;
        progress.resetThinking();
        logTurnGuard('repeated-thinking-deferred', 'serverRecovery=on');
        return;
      }
      if (!turn.goalRun && !turn.research && !planTask && thinkingLoopRecoveries < 1 && recoveryPrompts < MAX_RECOVERY_PROMPTS) {
        thinkingLoopRecoveries += 1;
        recoveryPrompts += 1;
        turn.loopRecovering = true;
        turn.loopRecoveryWaiting = true;
        progress.resetThinking();
        logTurnGuard('repeated-thinking-recover', `attempt=${thinkingLoopRecoveries}`);
        emit({ type: 'delta', own: true, text: '\n\nThe reasoning repeated itself; asking the assistant to move to the next step.\n\n', noteReason: 'repeated-thinking-recover' });
        reporter.set({ phase: 'waiting', code: 'recovering-loop', text: 'Asking the assistant to move to the next step…', urgent: true });
        void cancelWork(runtime, sessionId).catch(() => {});
        clearTimeout(turn.loopCancelTimer);
        turn.loopCancelTimer = after(4_000, () => {
          if (!turn.finished && turn.loopRecovering) { turn.parentOpen = false; armSettle(); }
        });
        return;
      }
      trip('repeated-thinking');
    }

    /** The session has the message: from now on only what is new goes along, also of commands that ended. */
    function begun() {
      if (turn.news >= 0) { c.lostCommands = null; c.endedCommands = c.endedCommands?.slice(turn.news); turn.news = -1; c.outputGone = false; saveJobs(); }
      if (turn.stopping) cutOff(c, turn);   // Stop came before that
      if (!turn.untold && sessionMap[chatId]?.sessionId === sessionId && sessionMap[chatId].blank) noteRow(chatId, { blank: undefined });
    }
    function markThrough() {
      const last = historySinceAgent.at(-1)?.id;
      if (typeof last === 'string' && last.length <= 160 && last !== through && sessionMap[chatId]?.sessionId === sessionId) noteRow(chatId, { plainThrough: last });
    }
    function seeProof(event, helper) { c.proof?.observe(event, helper); if (turn.goalRun && c.proof) keepProof(chatId, c.proof.saved); }
    function handle(item) {
      if (turn.finished) return;
      if (item.type === 'event') {
        const e = item.event;
        if (e.seq <= turn.lastSeq) return;
        turn.lastSeq = e.seq;
        if (e.type === 'job/registered' || e.type === 'job/settled') openJobs.observe(e);
        if (e.type === 'user/message' && e.data?.source?.kind === 'agent-instructions') {
          const note = projectRulesNote(e.data.content?.[0]?.text ?? '', workspacePath);
          if (note) emit(/(^|\n\n)$/.test(written.shown) ? note : { ...note, text: '\n\n' + note.text });
        }
        steps(turn, e.type);
        // The turn is ours from the user message with our request id. Until then an older one on this session may still be ending.
        if (!turn.live) {
          turn.heardAny = Date.now();
          if (e.type === 'job/settled') { jobOver(e.data?.jobId); endedBetween(c, e.data); }
          if (e.type === 'turn/start') turn.openedBy = item;
          if (e.type === 'agent/inbox/spliced' && e.data?.target === 'next-turn') {
            const box = turn.box ??= []; const gone = box.splice(e.data.start, e.data.removedCount ?? 0, ...(e.data.inserted ?? []));
            if (e.data.outcome !== 'canceled' && gone.some(m => m?.source?.rpcId === requestId)) {
              turn.live = turn.claimed = true; turn.lastActivity = turn.heard = Date.now();
              if (turn.openedBy) { for (const f of projector.consume(turn.openedBy)) emit(f); watchParent(turn.openedBy.event); }
            }
          } else if (e.type === 'user/message' && e.data?.source?.rpcId === requestId) {
            turn.live = true; turn.lastActivity = turn.heard = Date.now();
            begun(); markThrough();
          }
          return;
        }
        if (turn.claimed && e.type === 'user/message' && e.data?.source?.rpcId === requestId) { turn.claimed = false; markThrough(); }
        if (e.type === 'user/message' && ['user', 'goal'].includes(e.data?.source?.kind)) begun();
        if (e.type === 'compaction/start') turn.compacting = true;
        else if (e.type === 'compaction/end' || e.type === 'turn/end') turn.compacting = false;
      } else if (!turn.live) return;
      // Only an item of this turn shows that it is alive: events of an older one never refresh the clock of the watchdog.
      turn.lastActivity = Date.now();
      turn.heard = turn.lastActivity;
      if (item.type === 'event' && item.event.type === 'llm/retry') {
        const n = projector.dropAttempt();
        if (n) written.back ??= { all: written.all.length - n, step: written.step.length - n, shown: written.shown.length - (hideDeltas ? 0 : n), said: written.said.length, since: [] };
        const text = /^(?:SERVER|RATE_LIMIT)$/.test(item.event.data?.failure?.code) ? 'The model server gave an error. Trying again…' : 'The model server did not answer. Trying again…';
        retrying(text);
      } else if (written.back) {
        const chunk = item.type === 'assistant-stream' ? item.frame?.chunk : null, said = item.event?.type === 'assistant/message' ? item.event.data?.message?.content ?? [] : [];
        if ((chunk?.type === 'text-delta' && chunk.text) || chunk?.type === 'tool-call-delta' || item.event?.type === 'tool/call' || said.some(b => b.type === 'tool-call' || (b.type === 'text' && b.text?.trim()))) replaceLost();
        else if (item.event?.type === 'turn/end') { written.broken = written.back; written.back = null; }   // no new attempt: the half stays, unless a goal says it in its next round
      }
      for (const f of projector.consume(item)) emit(f);
      if (item.type === 'event') {
        const event = item.event;
        goal?.onEvent?.(event);
        if (event.type === 'assistant/message') {
          const blocks = event.data?.message?.content ?? [];
          if (!event.data?.interrupted && blocks.some(b => b.type === 'text' && b.text?.trim())) { turn.unheard = false; if (!blocks.some(b => b.type === 'tool-call')) turn.asked = false; }
          turn.lastText = blocks.some(block => block.type === 'tool-call') ? '' : blocks.filter(b => b.type === 'text').map(b => b.text).join('\n').trim();
          lastAssistantBlocks = blocks.map(block => String(block?.type ?? 'unknown'));
          lastAssistantText = blocks.filter(block => block?.type === 'text' && typeof block.text === 'string').map(block => block.text).join('');
          const hasToolCall = blocks.some(block => block.type === 'tool-call');
          finalAnswer = !hideDeltas && !hasToolCall && !!lastAssistantText.trim();
          announcementColonStop = !hideDeltas && !hasToolCall && endsWithAnnouncementColon(lastAssistantText);
        } else if (event.type === 'turn/start') { finalAnswer = announcementColonStop = false; lastAssistantBlocks = []; lastAssistantText = ''; turn.asked = turn.askedAgain = false; written.broken = null; }
        else if (event.type === 'agent/inbox/spliced' && (event.data?.inserted ?? []).some(m => m?.source?.kind === 'strata-dead-reply')) turn.askedAgain = true;
        turn.plan?.evidence?.observe(event);
        seeProof(event);
        skills.event(event);
        if (event.type === 'tool/call') turn.callNames.set(event.data?.callId, event.data);
        if (event.type === 'tool/result') {
          const m = event.data?.message; const call = turn.callNames.get(m?.toolCallId); turn.callNames.delete(m?.toolCallId);
          const text = (m?.content ?? []).map(p => p.text ?? '').join('\n').trim();
          if (!(m?.isError && cutCall(text))) turn.unheard = false;   // the message is being carried out, with words or without
          if (call?.name === 'update_goal') { if (!m.isError && parseArgs(call.arguments)?.action === 'complete') turn.step.complete = true; }
          else if (call?.name === 'create_goal') { if (!m.isError) { c.proof = new GoalProof(workspacePath); turn.step.complete = false; goalBegan(); void announceGoal(); } }
          else if (call && m.isError && searchLimited(call.name, (m.content ?? []).map(p => p.text ?? '').join(' '))) turn.step.limited = true;   // a refused search is no failed call
          else if (call && call.name !== 'get_goal') {
            const bad = /\[(?:exit code: (?!0\])-?\d+|timed out[^\]]*|a program in this command was stopped before its end[^\]\n]*)\]$/.exec(text)?.[0];
            turn.step.results += 1; if (!m.isError) { turn.hiccups = 0; turn.downSince = 0; turn.waits = -1; }
            // A check that the closed box did not let start (strata-gate.mjs) is one that nobody made, not a failed one.
            const unrun = text.startsWith(BOX_NOTE);
            if (unrun || (!bad && (isCheck(parseArgs(call.arguments)?.command) || (call.name === 'job_output' && c.proof?.checked)))) turn.step.unrun = unrun;
            // A call that Pause or Stop cut off is no failed one: a point that was already called complete stays done. A check that turned red by itself counts.
            if (!(m.isError && (turn.held || turn.stopping) && cutCall(text))) {
              turn.step.open = !unrun && (m.isError || bad) ? `the last ${call.name} call failed${bad ? ' ' + bad : ''}` : null;
              turn.step.why = turn.step.open && keyed('The last {0} call failed{1}.', call.name, bad ? ' ' + bad : '');
            }
          }
        }
        if (event.type === 'tool/result' && turn.plan && turn.step.complete) { const goal = savedGoal(chatId); if (goal) saveGoal(chatId, marked(chatId, goal)); }   // now: while a helper works nobody looks at the step
        if (event.type === 'turn/end' && event.data?.reason?.kind === 'completed') { turn.hiccups = 0; turn.downSince = 0; turn.waits = -1; }
        if (['step/end', 'turn/end'].includes(event.type) && turn.goalRun && !goal?.set && !turn.stopping) correctInGoal(event.type === 'step/end');   // at once, also when a command keeps the round open
        watchParent(event);
        let stuck = null;
        if (turn.goalRun) {
          // A round without a call is idle. While a command runs, plugins/strata-hold.mjs judges it: its line in the next round says whether it waited in vain. Without that line nothing was waited for.
          const judge = vain => { turn.idleRounds = vain ? (turn.idleRounds ?? 0) + 1 : 0; turn.unjudged = null; }, by = event.type === 'user/message' && event.data?.source;
          if (event.type === 'turn/start') { turn.idleSince = 0; turn.roundCalls = 0; turn.told = false; }
          else if (event.type === 'tool/call') turn.roundCalls = (turn.roundCalls ?? 0) + 1;
          else if (event.type === 'step/end') {
            turn.stepJobs = turn.jobs.size;
            if (turn.jobs.size) { if (!turn.roundCalls) progress.waited = true; }
            else if (turn.roundCalls) turn.idleRounds = 0;
            else if (!turn.advancing) turn.idleRounds = (turn.idleRounds ?? 0) + 1;   // an answer to the person is no idle round
          } else if (event.type === 'turn/end' && event.data?.reason?.kind === 'error') {   // the model server refused: said as such
            if (turn.idleRounds) turn.idleRounds -= 1;
            if (progress.withoutProgress) progress.withoutProgress -= 1;
          } else if (event.type === 'turn/end') {
            turn.unjudged = turn.roundCalls ? 'called' : turn.jobs.size && turn.jobs.size === turn.stepJobs && !turn.advancing && !turn.told ? 'silent' : null;   // not when the end of a command or the person ended the wait
          } else if (by?.kind === 'strata-hold') { judge(by.idle); guard.waited(); }
          else if (by?.kind === 'goal' && turn.unjudged) judge(turn.unjudged === 'silent');
          if ((event.type === 'turn/end' || by?.kind === 'strata-hold' || by?.kind === 'goal') && turn.idleRounds >= 4) stuck = 'no-progress';   // a refused round is taken off by then
        }
        if (event.type === 'step/end' && turn.jobs.size) { clearTimeout(turn.waitTimer); turn.waitTimer = after(1000, () => { if (turn.betweenSteps) tellWaiting(); }); }
        const stalled = progress.observe(event) ?? stuck;
        // Waiting for a helper is work. The helper has a guard of its own.
        if (stalled && !working()) {
          if (stalled !== 'silent-model') trip(stalled);
          else if (!turn.stopping && (!turn.goalRun || progress.silentMs >= 30 * 60_000)) endStalled(progress.silentMs);   // a goal waits as long as for a server that is away
        }
      } else if (item.type === 'assistant-stream' && !working()) {
        const streamReason = progress.observeStream(item.frame);
        if (streamReason === 'repeated-thinking') handleRepeatedThinking();
        else if (streamReason) trip(streamReason);
      }
    }

    /**
     * The reply that broke off is being said again: the page takes the text without the lost half, then what came after it (a line of the app, the gap
     * before the next round). Until then it keeps what the person has read.
     */
    function replaceLost() {
      const { all, step, shown, said, since } = written.back, lost = written.shown.length - shown;
      written.back = null;
      written.all = written.all.slice(0, all); written.step = written.step.slice(0, step); written.shown = written.shown.slice(0, shown); written.said.length = said;
      for (const b of boundaries) b.offset = Math.min(b.offset, shown);
      written.replaced = true;
      raw({ ...textSoFar(), lost });
      for (const f of since) if (f.text.trim() || !/(^|\n\n)$/.test(written.shown)) emit(f);   // one gap is enough, and none at the start
    }
    /** Say which command the goal waits for, not "Writing the answer". */
    function tellWaiting() {
      const label = [...turn.jobs.values()].findLast(j => j.label)?.label;
      if (label && !turn.finished && !turn.stopping) reporter.set({ phase: 'waiting', code: 'waiting-command', text: 'Waiting for: ' + label, key: 'Waiting for: {0}', values: [label] });
    }

    const takeMarker = () => toolMarkers.take(fix, [...chats.values()].map(x => x.turn).filter(t => t && t !== turn && !t.finished).map(t => t.fix));
    /** A round of a goal ended with a call that could not run: tell the model, for its next round. */
    function correctInGoal(open) {
      const got = takeMarker();
      if (!got?.marker || fix.count >= MAX_TOOL_FIXES) return;
      // A whole call of a real tool, written as text: dead-reply.mjs asks for it inside this round, once. After that the end of the round comes here again.
      if (open && !turn.askedAgain && turn.lastText && textCall(turn.lastText, got.marker.declared ?? [])) { toolMarkers.add(got.marker); return; }
      fix.count += 1; const text = correctionText(got.marker); sentText(text);
      log(`agent · ${chatId}: tool call could not run in a goal; correction ${fix.count} of ${MAX_TOOL_FIXES}`);
      void prompt(text, { id: `toolfix-${randomUUID()}`, mode: 'steer' }).catch(() => {});
    }

    // -- helper agents ---------------------------------------------------------------------------------------

    const rowFrame = child => ({ type: 'agent', agent: child.cp.agent() });
    const emitRow = (child, force = false) => {
      const now = Date.now();
      if (!force && now - child.lastRow < 400) { child.rowPending = true; return; }
      child.lastRow = now; child.rowPending = false;
      emit(rowFrame(child));
      const busy = children().filter(h => !h.done).length;
      const asking = children().flatMap(h => [...h.cp.tools.values()]).find(x => x.card.state === 'proposed');
      if (asking) reporter.set({ phase: 'approval', code: 'waiting-approval', text: 'Waiting for your answer…', args: { tool: asking.card.name } });
      else if (busy && !turn.parentOpen) reporter.set({ phase: 'helpers', code: 'helpers', text: `Helpers are working (${busy})…`, key: 'Helpers are working ({0})…', values: [busy], args: { n: busy } });
    };

    function finishChild(child, reason) {
      if (child.done) return;
      if (reason) for (const frame of child.cp.consume({ type: 'event', event: { type: 'turn/end', data: { reason } } }).frames) emit(frame);
      child.done = true;
      if ((turn.stopping || updatePaused) && child.cp.status !== 'completed') {   // Stop drops its notice, and a pause for an update ends the Harness that has it
        (c.endedCommands ??= []).push(`helper "${child.cp.name}" (agent ${child.id}: stopped before it was done, it does not work any more; do not start it or its work again unless the person asks for that)`);
        saveJobs();
      }
      child.free?.(); child.free = null;
      child.ended.resolve(child.confirmedEnd === true);
      child.endedAt = Date.now();
      child.stopTask = null;
      clearTimeout(child.stopDeadline);
      for (const [key, entry] of pending) if (entry.sessionId === child.id) pending.delete(key);
      for (const [key, entry] of questions) if (entry.sessionId === child.id) {
        questions.delete(key);
        emit({ type: 'agent-question-end', callId: entry.callId });
      }
      emitRow(child, true);
      queueMicrotask(() => releaseChild(child));
      if (!turn.finished) armSettle();
    }

    function releaseChild(child) {
      if (!child.done || !child.noticed || !child.follow) return;
      child.follow.close(); child.follow = null;
      clearTimeout(child.flush);
    }

    function loseChild(child, message) {
      child.follow?.close();
      child.follow = null;
      if (turn.finished || child.done) return;
      child.noticed = true;   // its report cannot come any more
      if (!child.stopTask) void interruptChild(runtime, sessionId, child.id).catch(() => {});
      finishChild(child, { kind: 'error', error: { message } });
    }

    turn.stopChild = child => {
      if (child.done) return Promise.resolve();
      if (child.stopTask) return child.stopTask;
      child.stopDeadline = after(helperStopMs, () => loseChild(child, 'The helper did not confirm that it stopped.'));
      child.stopTask = interruptChild(runtime, sessionId, child.id).catch(e => {
        if (child.done) return;
        clearTimeout(child.stopDeadline);
        child.stopTask = null;
        if (child.limitHit) loseChild(child, 'The helper did not confirm that it stopped.');
        throw e;
      });
      return child.stopTask;
    };

    /** A helper that shows up or works again while Stop or Pause holds is stopped too. halted: Pause stopped it, so its report starts no work. */
    function began(child) {
      child.halted = !!turn.rests;
      if (turn.stopping || turn.rests) void turn.stopChild(child).catch(e => loseChild(child, e.message));
    }

    function openChild(d) {
      const id = d.childId;
      if (!id || d.mode === 'external') return;   // no local session
      try { if (d.mode === 'continuable' || d.mode === 'one-shot') ownership.children(chatId, sessionId, [id]); }
      catch (e) { loseSessionStream(e.message); return; }
      const existing = turn.children.get(id);
      if (existing) {
        if ((d.mode ?? existing.mode) === 'continuable' && existing.done) {
          waitsAgain(existing);
          began(existing);
        }
        return;
      }
      const mode = d.mode ?? 'unknown';
      const cp = new ChildProjector({ id, name: d.label || 'Helper', since: projector.startedAt });
      const child = { id, mode, cp, jobs: new Map(), guard: new ProgressGuard(), follow: null, noticed: false, done: false, ended: deferred(), lastRow: 0, rowPending: false, endedAt: 0, lastSeq: -1, emitRow: null, reattach: null };
      turn.children.set(id, child);
      emitRow(child, true);
      const helperWorks = () => { if (!child.done && child.provider) child.free ??= serveHelper(c, runtime, child.provider, turn.route?.instanceId, () => void turn.stopChild(child).catch(() => {})); };
      const fold = (item, replay = false) => {
        if (turn.finished) return;
        if (item.type === 'event' && Number.isInteger(item.event.seq)) {
          if (item.event.seq <= child.lastSeq) return;
          child.lastSeq = item.event.seq;
        }
        turn.lastActivity = turn.heard = Date.now();
        if (item.type === 'event') {
          const job = item.event.data?.jobId;
          if (item.event.type === 'job/registered') child.jobs.set(job, Date.now()); else if (item.event.type === 'job/settled' && child.jobs.has(job)) { tracker.ran(child.jobs.get(job)); child.jobs.delete(job); }
          if (item.event.type === 'request/header') child.provider = String(item.event.data?.header?.config?.provider ?? '').split('~')[0];
          steps(child, item.event.type);
        }
        // A helper that ends before its held-back "working" row went out would never show it.
        if (item.type === 'event' && item.event.type === 'turn/end' && child.rowPending) emitRow(child, true);
        // Helpers show cards only for approvals. Their other writes are read from the results of this turn.
        const e = item.type === 'event' ? item.event : null;
        if (e && e.time >= projector.startedAt) seeProof(e, id);
        if (tracked && e?.type === 'tool/result' && e.time >= projector.startedAt) {
          const message = e.data?.message;
          const entry = cp.tools.get(message?.toolCallId);
          if (entry && !entry.asked && entry.calledAt >= projector.startedAt &&
              (!e.sourceEventSeqs?.length || e.sourceEventSeqs[0] === entry.seq)) {
            const made = toolOutput({ ...entry.card, durationMs: e.time - entry.calledAt, state: message.isError || e.data.error ? 'error' : 'done' });
            if (made) { raw(made); groups.addFile(made); }
          }
        }
        const { frames, row } = cp.consume(item);
        for (const f of frames) emit(f);
        if (item.type === 'event' && /^approval\/|^job\/settled$/.test(item.event.type)) emitRow(child, true);
        if (item.type === 'event' && item.event.type === 'turn/end') { child.confirmedEnd = true; finishChild(child); return; }
        if (child.done && !cp.finished) {
          child.confirmedEnd = false;
          child.done = false;
          child.ended = deferred();
          child.noticed = false;
          child.limitHit = false;
          child.guard = new ProgressGuard();
          clearTimeout(turn.settleTimer);
          began(child);
        }
        if (!replay && item.type === 'event') helperWorks();
        if (!replay && !child.done && !child.stopTask && !turn.stopping) {
          const reason = item.type === 'event' ? child.guard.observe(item.event)
            : item.type === 'assistant-stream' ? child.guard.observeStream(item.frame) : null;
          if (reason) {
            cp.progressStop = GUARD_NOTES[reason];
            log(`agent · helper guard: ${reason}`);
            void turn.stopChild(child).catch(e => loseChild(child, e.message));
          }
        }
        if (row) emitRow(child);
      };
      const attachFollow = () => {
        child.follow?.close();
        clearTimeout(child.flush);
        child.flush = after(500, function tick() { if (turn.finished) return; if (child.rowPending) emitRow(child, true); child.flush = after(500, tick); });
        child.follow = followSession(runtime.gw, {
          address: { kind: 'subagent', parentSessionId: sessionId, childSessionId: id, mode: child.mode }, assistantStream: true,
        }, {
          onItem: item => {
            if (item.type === 'snapshot') { for (const r of item.records ?? []) if (r.type === 'event') fold({ type: 'event', event: r.event }, true); helperWorks(); return; }
            fold(item);
          },
          onEnd: () => loseChild(child, 'Lost contact with this helper.'),
          onError: e => { log(`agent · helper stream ended: ${e.message}`); loseChild(child, 'Lost contact with this helper.'); },
        }, child.lastSeq >= 0 ? child.lastSeq : undefined);
      };
      child.emitRow = () => emitRow(child, true);
      child.reattach = attachFollow;
      attachFollow();
      began(child);
    }

    /** Stop came while a command was just starting: endCommands could not see it yet. The commands of earlier turns go on. */
    function endOwnCommands() {
      if (!turn.stopping || turn.guard || turn.stallNote || updatePaused) return;
      for (const j of turn.jobs.values()) if (j.call !== 'earlier' && !j.ending) { j.ending = true; void killJob(runtime, sessionId, j.id).catch(() => { j.ending = false; }); }
    }
    /** After Pause the report of a helper or a command starts no work: its round ends, unless it answers the person. */
    function endReport() {
      const open = () => !turn.finished && turn.parentOpen && !turn.asked;
      if (open()) void twice(() => cancelWork(runtime, sessionId), open).catch(() => {});
    }
    function watchParent(e) {
      const d = e.data ?? {};
      switch (e.type) {
        case 'turn/start':
          turn.endObserved = false;
          turn.parentOpen = true;
          turn.turnInbox = 0;
          if (turn.research) turn.research.waitingStart = false;
          turn.cutWaiting = false;
          turn.continuationWaiting = false;
          turn.loopRecoveryWaiting = false;
          fix.waiting = false;
          clearTimeout(turn.settleTimer);
          break;
        case 'turn/end':
          turn.endObserved = true;
          turn.parentOpen = false;
          endOwnCommands();
          armSettle();
          break;
        // The turn may have started before this stream attached (no turn/start seen): any step proves that the parent works.
        case 'step/start':
          if (!turn.parentOpen) { turn.endObserved = false; turn.parentOpen = true; clearTimeout(turn.settleTimer); }
          break;
        case 'tool/call':
          if (d.name === 'subagent' || d.name === 'subagent_fork' || d.name === 'send_message') turn.subagentCalls.set(d.callId, parseArgs(d.arguments));
          break;
        case 'plugin:strata/mcp-progress':
        case 'mcp/progress':
        case 'plugin:strata/mcp-task':
        case 'mcp/task':
          // G-39 (#12470): Live MCP progress & task status updates serve as watchdog heartbeats.
          turn.lastActivity = turn.heard = Date.now();
          turn.idleSince = 0;
          break;
        case 'job/registered': if (!turn.rests) turn.ownJobs?.add(d.jobId); turn.jobs.set(d.jobId, { id: d.jobId, call: d.toolCall?.callId ?? null, left: false, since: Date.now(), asked: turn.advancing, label: String(d.label ?? '').replace(/\s+/g, ' ').trim().slice(0, 120) }); saveJobs(); break;
        case 'job/settled': { endCard(c, d.jobId, jobEnd(d)); const since = turn.jobs.get(d.jobId)?.since; if (since) tracker.ran(since); jobOver(d.jobId); if (d.cause !== 'teardown') saveJobs(); break; }
        case 'subagent/catalog':
          knownChildren.set(d.childId, d);
          openChild(d);
          break;
        case 'tool/result': {
          const runs = projector.tools.get(d.message?.toolCallId)?.card.background;   // not one that has ended already: its card says so
          if (runs) (c.cards ??= new Map()).set(runs, null);
          for (const j of turn.jobs.values()) if (!j.call || j.call === d.message?.toolCallId) j.left = true;
          const call = turn.subagentCalls.get(d.message?.toolCallId);
          const text = (d.message?.content ?? []).map(p => p.text ?? '').join(' ');
          if (call?.agent_id && !d.message?.isError) {
            const target = knownChildren.get(call.agent_id);
            if (target?.mode === 'continuable') { openChild(target); const again = turn.children.get(target.childId); if (again) again.reports = true; }
          }
          const started = /started subagent ([0-9a-f-]{36})/i.exec(text);
          const child = started ? turn.children.get(started[1]) : null;
          if (child) child.reports = true;
          if (call && child) { child.cp.task = String(call.prompt ?? call.description ?? '').replace(/\s+/g, ' ').trim().slice(0, 140); emitRow(child, true); }
          break;
        }
        case 'user/message': {
          const id = d.source?.rpcId;
          // It may arrive before the prompt call resolves.
          if (id && turn.queueAdmission?.id === id) turn.queueAdmission.confirm();
          const followUp = turn.pendingSteers.get(id);
          // After Pause the report of a stopped helper, or the end of a command while a message is answered, wakes the chat. It is in the conversation now, for
          // Resume: the round it began ends. A message of the person that stands right behind it comes in the same moment or not at all.
          if (turn.turnInbox > 0) turn.turnInbox--;
          if (d.source?.kind === 'user') turn.asked = true;
          else if ((turn.rests && turn.children.size) || (turn.ownJobs && jobNoticed(d) && !turn.ownJobs.has(jobNoticed(d))) || children().some(h => h.halted && JSON.stringify(d).includes(h.id))) { if (turn.turnInbox > 0 && (turn.pendingSteers.size || turn.advancing)) after(10, endReport); else endReport(); }
          if (followUp) {
            turn.pendingSteers.delete(id); turn.rests = false; turn.unheard = true;
            sentText(followUp.message.text);
            if (turn.plan?.evidence) {
              const evidence = turn.plan.evidence;
              const changedCheck = evidence.correct(followUp.message.text);
              const plan = plans.get(chatId);
              const at = plan && stepAt(plan);
              if (plan?.id === turn.plan.id && at >= 0) notePlan(p => {
                const step = p.steps[at];
                step.correction = followUp.message.text.slice(0, 600);
                if (changedCheck) step.verificationDirection = step.correction;
                step.verification = evidence.requirement;
              });
            }
            showFollowUp(followUp);
            if (!turn.parentOpen) armSettle();
          }
          if (d.source?.kind === 'goal' && d.source.round > 0) {
            // Without its last tag: the request may carry one more line before it (plugins/strata-context.mjs).
            const said = ((d.content ?? d.message?.content ?? []).map?.(p => p.text ?? '').join('') ?? '').replace(/\s*<\/goal_round>\s*$/, '');
            if (said) { if (turn.roundText) fix.texts.delete(turn.roundText); turn.roundText = said; sentText(said); }
          }
          if (d.source?.kind === 'goal' && Number.isInteger(d.source.round)) { turn.goalRound = d.source.round; goalBegan(); void announceGoal(); }
        }
        // falls through
        case 'agent/inbox/spliced': {
          // a marker from before a notice (a helper's report) is not about the parent's next reply
          if (e.type === 'agent/inbox/spliced') {
            fix.since = Date.now();
            if (d.removedCount > 0 && !d.outcome) turn.turnInbox = (turn.turnInbox ?? 0) + d.removedCount;
          }
          const hit = JSON.stringify(d);
          if (!/Background subagent/.test(hit)) break;
          for (const child of turn.children.values()) if (hit.includes(child.id)) { child.noticed = true; releaseChild(child); }
          break;
        }
        default:
          break;
      }
    }

    // -- plans and goal steps ---

    const planFrame = (event, plan, extra = {}) => ({ type: 'plan', event, plan: planView(plan), ...extra });
    const publishPlan = (event, plan) => { onPlan(chatId, event, planView(plan)); return planFrame(event, plan); };
    const stepFrame = (plan, index) => {
      const st = plan.steps[index];
      return { type: 'plan-step', planId: plan.id, stepId: st.id, index: index + 1, total: plan.steps.length, state: st.state, text: st.text, summary: st.summary ?? null, line: stepLine(index, plan.steps.length, st.text, st.state === 'running' ? 'started' : st.state) };
    };
    /** Something that has happened: true also while the file is locked, and saved again then (plan.mjs). */
    const notePlan = fn => plans.update(chatId, fn, { keep: true });

    /** The sentence for a step that is reported done with nothing that shows it, or null. */
    const unproven = () => (turn.step.unrun ? UNRUN : turn.step.results ? null : turn.step.limited ? UNSEARCHED : UNCHECKED);

    /** The step was called complete behind a failed call, or without the check that the person asked for: advancePlan refuses it. */
    turn.unaccepted = () => !!turn.plan && turn.step.complete && !turn.plan.evidence?.receipt && !!(turn.step.open || turn.plan.evidence?.requirement);

    /** What the end of the turn means for the plan: a plan turn makes one, a step run records where it stopped. */
    function settlePlan(failure) {
      if (planTask) {
        if (failure || (turn.stopping && !turn.guard)) return [];
        const parsed = parsePlan(written.all, planTask, planBrief);
        if (!parsed) return [];
        // The unfinished goal of a stopped plan holds the chat's only place for a goal until this plan or another goal starts (dropReplaced).
        const old = plans.get(chatId), replaced = old?.steps.map(x => x.goalId).filter(Boolean).at(-1) ?? old?.replaced;
        const plan = plans.create(chatId, { title: parsed.title, steps: parsed.steps, request: planTask, replaced, ...(turn.guard ? { caution: GUARD_NOTES[turn.guard] } : parsed.left ? { caution: leftOut(parsed) } : {}) });
        if (replaced && savedGoal(chatId)?.id === replaced) tellGoal(chatId, null);
        return [publishPlan('proposed', plan)];
      }
      const run = turn.plan;
      if (!run) return [];
      const plan = plans.get(chatId);
      if (!plan || plan.id !== run.id) return [];
      if (plan.state === 'approved' && !plan.goalStarted && plan.source !== 'goal') {   // it never started (another goal is open): the card offers Start again
        notePlan(p => { p.state = 'proposed'; });
        return [publishPlan('paused', plans.get(chatId))];
      }
      if (plan.state !== 'running') return [];
      const out = [];
      const at = stepAt(plan);
      notePlan(p => {
        if (at < 0) { p.state = 'done'; return; }
        // The step that was running goes back to waiting: Resume runs it again.
        const kept = turn.step.complete && !turn.step.open && !turn.plan.evidence?.requirement;   // its goal was already complete
        p.steps[at].state = kept ? 'done' : 'pending';
        if (kept) { const said = []; p.steps[at].summary = unproven() ? tell(said, keyed(unproven())) : firstSentence(written.step); if (said.length) p.steps[at].said = said; }
        p.state = kept && p.steps.every(x => x.state === 'done' || x.state === 'skipped') ? 'done' : 'paused';
      });
      const updated = plans.get(chatId);
      if (at >= 0) out.push(stepFrame(updated, at));
      out.push(publishPlan(updated.state === 'done' ? 'done' : 'paused', updated));
      return out;
    }

    const watchStep = step => { if (planBrief) turn.plan.evidence = new StepEvidence(workspacePath, requirementOf(step)); };
    const restStep = () => { for (const frame of settlePlan(null)) emit(frame); };
    /** A goal has no place for pictures: they go into its first round as a note (/strata-note), or, where a note takes none, ahead of it as a message. */
    async function sendAhead() {
      if (!(goal?.set ? fresh : goal?.action === 'create') || turn.sentAhead || !imageParts(images).length) return;
      turn.sentAhead = true;
      const unseen = goal.set && blind;   // another model was chosen since
      const text = unseen ? 'The person sent pictures with the goal that starts next, but this model cannot read pictures. If the goal cannot be done without them, call finish with "stuck" and say so.' : 'The person sent these pictures with the goal that starts next, or in the talk before it.';
      const told = await askLine(runtime, sessionId, '/strata-note ' + JSON.stringify(text), null, unseen ? [] : imageParts(images)).catch(() => null);
      if (goal.set && told?.result?.kind !== 'success') throw new AgentUnavailable('The pictures of this goal could not be handed over.');   // the chain tries again
      if (told?.result?.kind !== 'success') await prompt(text + ' Look at them now and answer in one sentence. Do not begin the work yet.', { pictures: imageParts(images) });
    }
    /** The goal of a stopped plan that a new one replaced holds the chat's only place for a goal, and the person sees it nowhere. */
    async function dropReplaced(plan) {
      const stale = plan?.replaced ? await goalGet() : null;
      if (stale && stale.id === plan.replaced && stale.phase !== 'complete') await goalRpc(runtime, sessionId, 'clear', { ref: refOf(stale) });
    }
    async function startStep(plan, index, forMs) {
      if (updatePaused) { turn.stepWaits = index; return; }   // it starts when the pause is lifted (armSettle)
      turn.step = { results: 0, open: null, complete: false }; progress.newInstruction();
      watchStep(plan.steps[index]);
      const objective = stepObjective(plan, index, planBrief), before = structuredClone(plan);
      // The plan says first what begins now: not saved, nothing has started; when the host dies after it, the goal is known by these words (ownsGoal).
      plans.update(chatId, p => { p.state = 'running'; p.goalStarted = true; Object.assign(p.steps[index], { state: 'running', objective }); delete p.steps[index].goalId; }, { forMs });
      let made;
      try {
        await dropReplaced(plan);
        await sendAhead();
        made = await goalRpc(runtime, sessionId, 'create', { request: { objective } });
      } catch (e) {
        // A clear no: the plan is as it was. After a lost answer the goal may be there, and Resume finds it. When Stop gave up meanwhile, the plan stays as the person left it.
        if (!turn.finished && !agentUnreachable(e) && e?.code !== 'gateway/bad-response') notePlan(p => { p.state = before.state; p.goalStarted = before.goalStarted; p.steps[index] = before.steps[index]; });
        throw e;
      }
      const goalId = made?.id ?? made?.ref?.id ?? (await goalGet())?.id;
      notePlan(p => { p.steps[index].goalId = goalId; delete p.replaced; });
      if (turn.finished || turn.stopping) return;
      const now = plans.get(chatId);
      written.step = ''; written.stepAt = Date.now();
      emit(stepFrame(now, index));
      emit(publishPlan('step', now));
      const st = now.steps[index];
      reporter.set({ phase: 'goal', code: 'goal-step', text: stepLine(index, now.steps.length, st.text, 'started'), key: '{0}', values: [st.text], args: { step: index + 1, steps: now.steps.length } });
    }

    /** After Stop: the end of the last round was seen, or the goal rests before its first one. */
    turn.atRest = () => turn.endObserved || turn.goalRun && turn.cancelConfirmed;
    /** Pause, or "it is complete", came while a goal was being made or resumed: it holds for this one too. A refusal (it began its next round just then) or a failed read is tried again; a goal that works on after that is stopped. */
    async function endHeld() {
      for (let tries = 0; turn.held && !turn.finished; tries++) {
        try {
          const now = await goalRpc(runtime, sessionId, 'get');
          if (now?.phase !== 'active') return;
          if (tries < 3) await goalRpc(runtime, sessionId, turn.held, { ref: refOf(now) });
        } catch { await new Promise(r => setTimeout(r, 100)); }
        if (tries === 3) { void stop(chatId).catch(() => {}); return; }
      }
    }

    /** The next step of a list. A backup or a virus scanner that holds the file with the plans does not end the list: the save is tried for a minute. */
    async function nextStep(index) {
      for (let end = Date.now() + 60_000, forMs; ; forMs = 0) {
        if (turn.stopping || turn.finished) return;
        if (turn.held) { restStep(); return; }
        const starts = turn.goalStarts = deferred();   // Stop waits for it
        try {
          await startStep(plans.get(chatId), index, forMs);
          turn.goalStarts = false; await endHeld();
          return;
        }
        catch (e) { if (!e.unsaved || Date.now() >= end) throw e; }
        finally { turn.goalStarts = false; starts.resolve(); }
        retrying(PLAN_WAITS);
        await new Promise(r => setTimeout(r, 1000));
      }
    }

    /** The answer to goals/create or goals/resume was lost: the goal may work already. */
    async function stopLostGoal(e) {
      if (!agentUnreachable(e) && e?.code !== 'gateway/bad-response') return;
      await pauseGoal(runtime, sessionId, turn.finished ? null : chatId);
      await cancelWork(runtime, sessionId).catch(() => {});
    }

    /** One goal step finished: say so, hand over queued messages, and begin the next step (or end the plan). True: the turn goes on. */
    async function advancePlan() {
      if (updatePaused) return false;
      const run = turn.plan;
      const plan = plans.get(chatId);
      if (!run || !plan || plan.id !== run.id || plan.state !== 'running') return false;
      const at = stepAt(plan);
      if (at < 0) return false;
      const step = plan.steps[at];
      const evidence = run.evidence;
      if (evidence?.requirement && !evidence.receipt) {
        const message = evidence.requirement.invalid
          ? 'This plan step does not say clearly which line of which file must be read again.'
          : typeof evidence.requirement.line === 'string'
            ? 'The plan step is paused until the assistant has read the required line in the file again. Type /goal resume to go on.'
            : 'The plan step is paused until the assistant has read the corrected file again. Type /goal resume to go on.';
        emit({ type: 'delta', own: true, text: '\n\n' + message + '\n', key: message });
        restStep();
        return false;
      }
      if (!evidence?.receipt && turn.step.open) {
        const held = !!turn.held, again = !held && !plan.steps[at].retry; const reason = turn.step.open;   // held: nothing is tried now, so no try is used up
        notePlan(p => { if (again) p.steps[at].retry = reason; else if (!held) delete p.steps[at].retry; });
        emit(ownWords([keyed('{0}: not accepted.', plan.steps[at].text), turn.step.why, ...(held ? [] : [keyed(again ? 'Trying once more.' : 'The plan is paused. Type /goal resume to go on.')])], { after: '\n' }));
        if (again) { await nextStep(at); return true; }
        restStep();
        return false;
      }
      const cards = [...projector.tools.values()].filter(x => x.calledAt >= (written.stepAt ?? 0) - 50 && x.card?.state === 'done').map(x => x.card);
      const said = [];   // the app's sentences in the summary
      const summary = evidence?.receipt
        ? tell(said, evidence.receipt.line === undefined ? keyed('Checked {0} by reading it again.', evidence.receipt.path) : keyed('Verified {0} at line {1}.', evidence.receipt.path, evidence.receipt.line))
        : unproven() ? tell(said, keyed(unproven())) : stepSummary(cards, written.step.split(/\n\s*\n/).filter(Boolean).at(-1) ?? written.step, said);
      notePlan(p => {
        const step = p.steps[at];
        step.state = 'done';
        step.summary = summary; delete step.said; if (said.length) step.said = said;
        if (evidence?.receipt) step.evidence = evidence.receipt;
      });
      turn.step.complete = false;   // said of this step only: a Stop before the next one begins must not tick that one off (settlePlan)
      let now = plans.get(chatId);
      emit(stepFrame(now, at));
      emit({ type: 'delta', own: true, completedStepFor: now.id, text: `\n\n${stepLine(at, now.steps.length, now.steps[at].text, 'done')}\n`, key: '{0} — done', values: [stepLine(at, now.steps.length, now.steps[at].text, 'done').slice(0, -' — done'.length)] });
      const next = stepAt(now);
      emit(publishPlan(next < 0 ? 'done' : 'step', next < 0 ? notePlan(p => { p.state = 'done'; }) : now));
      await deliverQueued(at + 1);
      if (turn.stopping || turn.finished) return true;
      if (next < 0) return false;
      // One step per turn (Time-skip): the next one starts in a session of its own, so the conversation never grows across steps.
      if (run.once) { notePlan(p => { p.state = 'approved'; }); emit(publishPlan('step', plans.get(chatId))); return false; }
      await nextStep(next);
      void announceGoal();
      return true;
    }

    /**
     * Pause ended the round before it read a message that was sent into it: the Harness keeps the message, and nothing wakes for it. It is taken out and
     * goes first into the queue. One that is not there may be on its way into the conversation: when it does not come within a second it is sent
     * again, with the id it had, since the Harness takes no message twice. When Pause cut the answer before its first words or call, the chat says so.
     */
    async function takeBack() {
      const unanswered = () => emit(ownWords([keyed('Your queued message was not answered.')], { after: '\n' }));
      if (turn.unheard) { turn.unheard = false; unanswered(); }
      if (!turn.pendingSteers.size) return;
      const gone = await dropWaiting(runtime, turn, id => turn.pendingSteers.has(id));
      const back = [...turn.pendingSteers].filter(([id, entry]) => gone.has(id) || Date.now() - (entry.soughtSince ??= Date.now()) > 1000);
      for (const [id] of back) turn.pendingSteers.delete(id);
      if (!back.length) await new Promise(r => setTimeout(r, 300));
      else if (goal?.set) unanswered();
      else queues.set(chatId, [...back.map(([rpcId, entry]) => ({ ...entry.message, rpcId, deliverAt: 'end', shown: entry.shown, mode: turn.mode })), ...(queues.get(chatId) ?? [])]);
    }

    /** The person's queued messages go to the assistant one at a time, each answered before the next. */
    async function deliverQueued(afterStep) {
      while (goesOut(chatId) && !updatePaused && !turn.stopping && !turn.finished && !turn.queueUncertain) {
        const item = goesOut(chatId), list = queues.get(chatId); list.splice(list.indexOf(item), 1);
        if (!list.length) queues.delete(chatId);
        onQueue(chatId, queueView(chatId));
        const id = item.rpcId ?? `queued-${item.id}`;
        let confirmed = false;
        const confirm = () => {
          if (confirmed || turn.finished) return;
          confirmed = true;
          sentText(item.text);
          turn.newWords();
          if (!item.shown) emit({ type: 'queued-message', state: 'delivered', message: { id: item.id, text: item.text, at: item.at, deliverAt: item.deliverAt }, afterStep, queue: queueView(chatId) });
        };
        turn.queueAdmission = { id, confirm }; turn.rests = false;   // the answer may use helpers, also after Pause
        try {
          await prompt(item.text, { id });
          confirm();
        } catch {
          if (!confirmed) {
            // It may have run all the same: never sent again.
            turn.queueUncertain = true;
            emit({ type: 'queued-release', uncertain: true, messages: [{ id: item.id, text: item.text }], queue: queueView(chatId) });
            return;
          }
        } finally {
          // a late user/message may still confirm it
          if (confirmed) turn.queueAdmission = null;
        }
        const t0 = Date.now();
        while (!turn.parentOpen && Date.now() - t0 < 4000 && !turn.finished) await new Promise(r => setTimeout(r, 50));
        while (turn.parentOpen && !turn.finished && !turn.stopping) await new Promise(r => setTimeout(r, 100));
        const how = projector.ended?.kind;
        if (!turn.stopping && !turn.finished && (how === 'error' || how === 'max-tokens')) {
          const words = how === 'error' && serverWords(projector.ended.error);
          emit(ownWords(how === 'error' ? [keyed('Your queued message was not answered.'), keyed(words ? `“${words}”` : plainAgentFailure(String(projector.ended.error?.message ?? 'The model gave an error.')))] : [keyed('Your queued message was not answered: the reply was cut off.')], { after: '\n' }));
          if (how === 'error') emit({ type: 'queued-release', messages: [{ id: item.id, text: item.text }], queue: queueView(chatId) });
          projector.ended = { kind: 'completed' };   // told: the last frame does not say it again
        }
      }
    }

    function tellCut(cut) {
      const note = cutNotice({ ...cut, retrying: true });
      emit({ type: 'delta', own: true, text: `\n\n${note.text}\n\n`, key: note.key, values: note.values, noteReason: 'cut' });
      for (const f of projector.clearCut()) emit(f);
    }
    /** The app itself asks behind the reply that ended. Without a deadline: a prompt that arrived must not be taken for lost. */
    function askNext(why, text) {
      sentText(text);
      return runtime.gw.rpc('session/prompt', { request: { requestId: `${why}-${randomUUID()}`, sessionId, mode: 'queue', content: [{ type: 'text', text }] } });
    }
    const settleIn = ms => { turn.settleTimer = after(ms, armSettle); };
    /**
     * The run is over when the parent is idle and every helper has finished and reported back. The report wakes the parent a moment after the helper
     * ends, so that is waited for (some seconds at most, and not after Stop).
     */
    function armSettle() {
      if (updatePaused && !turn.stopping) return;
      clearTimeout(turn.settleTimer);
      if (turn.finished) return;
      // Until the goal is on its way it still reads as paused or missing: the end of another turn (a command that ended just now) must not end this one.
      if (turn.goalStarts && !turn.stopping) { settleIn(300); return; }
      turn.settleTimer = after(turn.stopping ? 300 : turn.children.size ? 600 : 0, async () => {
        if (turn.finished || turn.parentOpen || turn.advancing || (updatePaused && !turn.stopping)) return;
        if (turn.goalRun && turn.held && !turn.stopping && (turn.unheard || turn.pendingSteers.size) && !turn.steerAdmissions.size) await takeBack();
        if (turn.steerAdmissions.size || turn.pendingSteers.size || c.helperAdmissions?.size) { armSettle(); return; }
        if (turn.stepWaits !== undefined && !turn.stopping) {
          const at = turn.stepWaits; delete turn.stepWaits;
          turn.advancing = true;
          try { await nextStep(at); void announceGoal(); settleIn(700); } catch (e) { finishTurn(plainGoalError(e), e.details); } finally { turn.advancing = false; }
          return;
        }
        if (working()) return;
        if (!turn.stopping) {
          if (children().some(h => h.reports && !h.noticed && Date.now() - h.endedAt < 8000)) { armSettle(); return; }
          // An armed goal starts its next round as soon as the agent is idle: the run is not over until the goal stops.
          let failed = null;
          const look = turn.look = (turn.look ?? 0) + 1;
          const current = await goalRpc(runtime, sessionId, 'get').catch(e => { failed = e; });
          if (look !== turn.look) return;   // a newer look began: only that one goes on, or one refusal counts as two tries
          if (failed && turn.goalRun && !turn.finished && !turn.parentOpen) {
            if (++turn.badReads <= 5) { settleIn(1000); return; }
            turn.stallNote = turn.goalCall ? 'The goal could not be read. It goes on by itself.' : 'The goal could not be read, so I paused it. Type /goal resume to go on.';
            const seen = savedGoal(chatId);
            if (seen) { const goal = { ...seen, phase: 'paused' }; emit({ type: 'goal', goal: tellGoal(chatId, goal) }); }
            void stop(chatId).catch(() => {}); return;   // pauses the goal and cancels
          }
          turn.badReads = 0;
          if (turn.finished || turn.parentOpen || turn.advancing || working()) return;   // advancing: another pass hands over a message or starts a step
          if (turn.pendingSteers.size || c.helperAdmissions?.size) { armSettle(); return; }
          if (current && current.phase === 'active' && current.activation === 'armed') { turn.idleSince ||= Date.now(); if (Date.now() - turn.idleSince < 15 * 60_000) turn.lastActivity = Date.now(); if (Date.now() - turn.idleSince > 1000) tellWaiting(); settleIn(700); return; }
          if (turn.goalRun && current?.phase === 'active' && current.activation !== 'armed') {
            const code = projector.ended?.kind === 'error' ? projector.ended.error?.code : null;
            const outage = ['SERVER', 'TRANSPORT', 'TIMEOUT', 'RATE_LIMIT'].includes(code), hopeless = /AUTH|QUOTA|CONTEXT_WINDOW/.test(code ?? '') || !!goal?.set && code === 'EMPTY_RESPONSE';   // a goal of the engine asked three times already (strata-goal.mjs)
            if (!outage) turn.downSince = 0; else turn.downSince ||= Date.now();
            const spent = current.roundsStarted >= current.maxGoalRounds && (turn.roundCalls > 0 || projector.ended?.kind !== 'error');   // only the person gives more rounds. One that the server refused before any work is given back
            const go = hopeless || spent ? false : outage ? !goal?.set && Date.now() - turn.downSince < 30 * 60_000 : turn.hiccups < 2;
            log(`agent · ${chatId}: the goal lost its next round (${projector.ended?.kind}, ${projector.ended?.error?.code ?? ''}); ${go ? 'resuming' : 'pausing'}`);
            if (!go) {
              if (projector.ended?.kind === 'max-tokens') turn.pausedWhy = cutWhy(projector.cut());
              turn.gaveUp = true; await pauseGoal(runtime, sessionId, chatId); settleIn(100); return;
            }
            written.back = written.broken;
            const pauseMs = outage ? Math.min(60_000, 5000 * 2 ** Math.min(4, turn.waits = (turn.waits ?? -1) + 1))
              : projector.ended?.kind === 'error' && code !== 'EMPTY_RESPONSE' ? [5000, 15_000][turn.hiccups] : 200;   // a refusal may pass: the server still loads its model
            if (pauseMs > 200 && !outage) retrying(RULES_HELD.test(projector.ended.error?.message) ? 'Another program is using the file with your rules. Trying again…' : 'The model server gave an error. Trying again…');
            // The next round is told to work in smaller pieces.
            const cut = !goal?.set && projector.ended?.kind === 'max-tokens' ? projector.cut() : null;
            if (cut) tellCut(cut);
            turn.settleTimer = after(pauseMs, async () => {
              if (turn.finished || turn.stopping) return;
              if (!outage) turn.hiccups += 1;   // counted when it is tried: a helper that ends during the wait takes no try away
              turn.lastActivity = Date.now();
              try {
                const now = await goalRpc(runtime, sessionId, 'get');
                if (now?.phase === 'active' && now.activation === 'disarmed') { if (cut) await tellNext(cutNudge(cut)); await startGoal(runtime, sessionId, { action: 'resume' }, now); }   // of this revision only: a Pause since then holds
              } catch (e) { log(`agent · ${chatId}: ${e.message}`); }
              settleIn(700);
            });
            return;
          }
          // The reply that ended the turn carried a tool call that could not run (an undeclared name, or markup cut off). The model may retry within the recovery budget; a guessed call is never run.
          if (fix.waiting) { settleIn(300); return; }
          if (!turn.goalRun && !turn.stopping && projector.ended?.kind === 'completed') {
            const got = takeMarker();
            if (got?.ambiguous) log(`agent · ${chatId}: a tool-call marker fits more than one running chat; acted on by none (${got.ambiguous.key})`);
            else if (got?.marker) {
              const m = got.marker;
              const what = [...(m.rejected ?? []).map(r => `rejected ${String(r?.name ?? '?').slice(0, 40)}`), ...(m.unread ? [`unread ${m.unread.reason ?? '?'}`] : [])].join(', ');
              if (fix.count >= MAX_TOOL_FIXES || recoveryPrompts >= MAX_RECOVERY_PROMPTS) {
                fix.ended = fix.count >= MAX_TOOL_FIXES && !projector.tools.size ? 'tool-calls' : 'recovery-limit';
                log(`agent · ${chatId}: tool call could not run (${what}); recovery limit reached, ending the turn`);
                finishTurn(null);
                return;
              }
              fix.count += 1; recoveryPrompts += 1;
              log(`agent · ${chatId}: tool call could not run (${what}); correction ${fix.count} of ${MAX_TOOL_FIXES}`);
              reporter.set({ phase: 'waiting', code: 'fixing-tool-call', text: FIXING_STATUS, urgent: true });
              fix.waiting = true;
              try { await askNext('toolfix', correctionText(m)); }
              catch { fix.waiting = false; finishTurn(null); return; }
              settleIn(500);
              return;
            }
          }
          // Thinking-loop recovery (#7979/#9225): the looping generation was cancelled; one nudge, now that the agent is idle.
          if (turn.loopRecovering) {
            clearTimeout(turn.loopCancelTimer);
            turn.loopRecovering = false;
            turn.loopRecoverySentAt = Date.now();
            try { await askNext('loop', CONTINUATION_PROMPTS['repeated-thinking']); }
            catch { turn.loopRecoveryWaiting = false; turn.guard = 'repeated-thinking'; finishTurn(null); return; }
            settleIn(500);
            return;
          }
          if (turn.loopRecoveryWaiting) {
            if (Date.now() - (turn.loopRecoverySentAt ?? 0) < 15_000) { settleIn(300); return; }
            turn.loopRecoveryWaiting = false;
            if (!turn.guard && projector.ended?.kind !== 'completed') turn.guard = 'repeated-thinking';
          }
          // A reply that the length limit cut: the agent lost what it was writing. The chat says so, and the agent is asked to carry on in smaller pieces.
          if (turn.cutWaiting) { settleIn(300); return; }
          // An answer after the end of a goal is an ordinary one. With nothing to carry on from, the goal ends below, with its closing line.
          const over = turn.goalRun && current?.phase === 'complete' && !turn.plan && (finalAnswer || projector.cut().calls.length);
          if (projector.ended?.kind === 'max-tokens' && (!turn.goalRun || over) && !turn.stopping && recoveryPrompts < MAX_RECOVERY_PROMPTS) {
            const cut = projector.cut();
            // After a reply of thoughts alone there is nothing to carry on: asking again at the same effort wastes another decode.
            if (!cut.calls.length && !finalAnswer) { finishTurn(null); return; }
            recoveryPrompts += 1;
            tellCut(cut);
            turn.cutWaiting = true;
            try { await askNext('cut', cutNudge(cut)); }
            catch { turn.cutWaiting = false; if (over) armSettle(); else finishTurn(null); return; }
            settleIn(500);
            return;
          }
          const plain = !turn.goalRun && !turn.research && !planTask && !turn.stopping && !turn.guard && projector.ended?.kind === 'completed' && (!finalAnswer || announcementColonStop);
          // While a background command runs, a reply without a final answer is no fault (#10992): it is neither nudged nor reported as one.
          if (plain && openJobs.hasOpen) {
            turn.backgroundJobOpen = true;
            finishTurn(null);
            return;
          }
          // A reply that stopped too early (#10356, #7979, #9225, #7761): no final answer, or an announcement with a colon at its end and no call. One nudge, inside
          // MAX_RECOVERY_PROMPTS. A reply without any answer that the agent was already asked about inside the turn (dead-reply.mjs) is not asked about twice.
          if (turn.continuationWaiting) {
            if (Date.now() - (turn.continuationSentAt ?? 0) < 15_000) { settleIn(300); return; }
            turn.continuationWaiting = false;
          }
          const hadInterruptedHelper = children().some(h => h.cp.status === 'failed' || h.cp.status === 'cancelled');
          if (plain && !hadInterruptedHelper && (announcementColonStop || !turn.askedAgain) && continuationCount < 1 && recoveryPrompts < MAX_RECOVERY_PROMPTS) {
            continuationCount += 1;
            recoveryPrompts += 1;
            logTurnGuard(`continue-${announcementColonStop ? 'announcement-colon' : projector.tools.size > 0 ? 'work-only' : 'empty'}`);
            emit({ type: 'delta', own: true, text: '\n\nAsking the assistant to finish…\n\n', noteReason: 'continue' });
            reporter.set({ phase: 'waiting', code: 'continuing-turn', text: 'Asking the assistant to finish…', urgent: true });
            turn.continuationWaiting = true;
            turn.continuationSentAt = Date.now();
            try { await askNext('cont', announcementColonStop ? CONTINUATION_PROMPTS.announcement : CONTINUATION_PROMPTS.silent); }
            catch { turn.continuationWaiting = false; finishTurn(null); return; }
            settleIn(500);
            return;
          }
          // Research: gather, then write the answer in the fixed shape. A gathering that did not open pages is sent back once.
          if (turn.research && !turn.stopping && !brokeOff()) {
            const r = turn.research;
            if (r.waitingStart) { settleIn(300); return; }
            const opened = openedPages().count;
            if (r.limited && r.phase === 'gather' && !opened) {
              r.told = true; projector.ended = { kind: 'completed' };
              emit(ownWords([keyed('Web search is limited right now and no page was opened, so there is no answer to this research yet. Try again in a few minutes, or add a search key in Settings → Tools → Web search.')], { before: '' }));
              finishTurn(null); return;
            }
            const prompt = r.phase === 'write' ? null : (opened < 2 && !r.nudged && !r.limited) ? RESEARCH_NUDGE : researchWritePrompt(researchTopic) + (r.limited ? '\nSearch is limited now: use only the pages you opened, and say what is missing.' : '');
            if (prompt) {
              if (prompt !== RESEARCH_NUDGE) { r.phase = 'write'; hideDeltas = false; written.all = ''; reporter.set({ phase: 'waiting', code: 'research-writing', text: 'Writing the answer…', args: {} }); } else r.nudged = true;
              r.waitingStart = true;
              try { await askNext('research', prompt); }
              catch { r.waitingStart = false; hideDeltas = false; finishTurn(null); return; }
              settleIn(500);
              return;
            }
          }
          // The person is just saying that the whole goal is complete: the step that ran is not ticked off, goalControl ends the list.
          if (turn.plan && turn.held === 'complete' && plans.get(chatId)?.state === 'running') { settleIn(100); return; }
          if (turn.plan && current && current.phase === 'complete' && !turn.goalOver) {
            turn.advancing = true;
            let more = false;
            try { more = await advancePlan(); } catch (e) {
              await stopLostGoal(e); if (turn.finished) return;   // Stop gave up waiting: nothing is told of its goal any more
              const why = plainGoalError(e);
              emit(e.unsaved ? { type: 'delta', own: true, text: `\n\n${PLAN_STOPPED}\n`, key: PLAN_STOPPED } : ownWords([keyed('The plan stopped.'), keyed(why), ...(why.includes('/goal') ? [] : [keyed('Type /goal resume to go on.')])], { after: '\n' }));
              restStep();   // before the goal is announced: the bar must not say that a paused plan is done
            }
            turn.advancing = false;
            if (more) { if (turn.stopping) armSettle(); else settleIn(700); return; }
          }

          if (turn.goalRun && !goal?.set && current && !turn.goalOver && (!turn.plan?.evidence?.requirement || turn.plan.evidence.receipt || current.phase !== 'complete') && !(turn.plan && current.phase === 'complete' && ['paused', 'running'].includes(plans.get(chatId)?.state))) {   // a plan that stopped at a step is not complete
            const steps = turn.plan && current.phase === 'complete' ? plans.get(chatId)?.steps ?? [] : [], unchecked = turn.held === 'complete' ? 0 : steps.filter(x => [UNCHECKED, UNRUN, UNSEARCHED].includes(x.summary)).length;
            const refused = turn.gaveUp && current.phase === 'paused' ? goalRefusal(projector.ended) : null;   // the last frame says it (finishTurn), unless queued messages are answered first
            const end = unchecked ? [keyed('The assistant says every step is done. {0} of {1} were not checked.', unchecked, steps.length), ...(c.proof?.flaws ?? [])]
              : current.phase === 'complete' && turn.held !== 'complete' ? goalClaim(c.proof, turn.step)
              : refused ? (goesOut(chatId) ? [{ text: refused.message, key: refused.key, values: refused.values }] : [])
              : goalEnding(current, turn.pausedWhy);
            if (current.phase === 'complete') ended(chatId, current.id, end);
            if (end.length) emit({ type: 'delta', ...says(end, { mark: '*' }) });
          } else if (turn.plan && turn.held === 'pause' && !turn.goalOver) emit({ type: 'delta', ...says(goalEnding({ phase: 'paused' }), { mark: '*' }) });   // between two steps
          turn.goalOver = true;
          if (turn.goalRun) await announceGoal(true);
          if (turn.advancing || turn.parentOpen) return;   // the other pass, or the end of the round that has just begun, ends the turn
          if (turn.pendingSteers.size) { armSettle(); return; }   // sent while the end was told: its round begins in a moment
          // What the person queued is answered now, with a page or without one.
          if (turn.goalRun && !goal?.set && goesOut(chatId) && !turn.queueUncertain) {
            turn.advancing = true;
            try { await deliverQueued(null); } finally { turn.advancing = false; }
            if (!turn.finished) { if (turn.stopping) armSettle(); else settleIn(300); return; }
          }
        }
        if (turn.stopping && turn.goalRun && !turn.atRest()) return;   // Stop came during this look, and it ends the turn itself
        finishTurn(null);
      });
    }
    /** Hand the goal's next round a text without starting a turn (plugins/strata-context.mjs). */
    async function tellNext(text) {
      const told = await askLine(runtime, sessionId, '/strata-note ' + JSON.stringify(text)).catch(() => null);
      const ok = told?.result?.kind === 'success'; if (!ok) log(`agent · ${chatId}: a note could not be handed to the goal`);
      return ok;
    }
    const goalGet = signal => goalRpc(runtime, sessionId, 'get', {}, signal).catch(() => undefined);
    /** The goal's state to the page: a `goal` frame, the event for the bar, and the status line while a round runs. */
    async function announceGoal(final = false) {
      let lost = false; const was = savedGoal(chatId);
      const view = await goalRpc(runtime, sessionId, 'get').catch(() => { lost = true; });
      if (lost || (turn.finished && !final)) return;
      if (savedGoal(chatId) !== was) return announceGoal(final);   // new words, or a pause, came while it was read
      const goal = goalObject(view, chatId);
      const bar = tellGoal(chatId, goal); if (!turn.goalCall) emit({ type: 'goal', goal: bar });   // a goal of the engine: the page hears of the run, not of one session
      if (!final && goal && goal.phase === 'active' && turn.goalRound) reporter.set({ phase: 'goal', code: 'goal-step', text: 'Working on the goal…', args: { round: turn.goalRound, max: goal.maxRounds } });
    }
    turn.rearm = armSettle;
    turn.steer = async text => {
      const id = `steer-${randomUUID()}`;
      const entry = { message: { id, text, at: new Date().toISOString() }, shown: false };
      turn.pendingSteers.set(id, entry);
      const admission = prompt(text, { id, mode: 'steer' });
      turn.steerAdmissions.add(admission);
      try {
        await admission;
        showFollowUp(entry);
      } catch (error) {
        // The event of the session confirmed it, only the answer to the call was lost.
        if (!turn.pendingSteers.delete(id)) return { ok: true, message: entry.message };
        throw error;
      } finally {
        turn.steerAdmissions.delete(admission);
        if (!turn.parentOpen) armSettle();
      }
      return { ok: true, message: entry.message };
    };

    const late = after(20_000, () => { finishTurn('the session stream did not open'); });   // it opens the way below too
    await turn.snapshot.promise; clearTimeout(late);
    if (turn.finished) return { error: true };
    if (turn.stopBeforePrompt) { projector.ended = { kind: 'aborted', reason: { kind: 'user' } }; finishTurn(null); return { cancelled: true }; }

    // A command of an earlier turn may have ended while this one started.
    const now = turn.jobs.size ? await sessionJobs(runtime, sessionId) : null;
    if (now) for (const id of turn.jobs.keys()) if (!now.some(j => j.id === id)) jobOver(id);
    if (fresh || planRun || goal?.action === 'resume') c.endedCommands = c.endedCommands?.filter(x => x !== STOPPED_GOAL && !(fresh && x === STOPPED_WORK));   // a new session has no work above, and Resume asks for the goal
    // The Harness may still hold its own notice of an end that this message tells.
    if (!adopt && c.endedCommands?.length) await dropWaiting(runtime, turn, id => c.endedCommands.some(x => x.includes(`(job ${id}:`)), jobNoticed);
    if (turn.finished) return { error: true };

    if (updatePaused) { await finishTurn(null); return { cancelled: true }; }
    try { receipt?.dispatch(sessionId, turn.lastSeq); }
    catch (e) {
      await finishTurn(e.code === 'file-held' ? e.message : 'Could not save this request. Check local storage before trying again.');
      return { error: true };
    }
    turn.prompted = true;
    const over = [...new Set(c.endedCommands)].map(x => (goal && x === STOPPED_WORK ? x.replace('above', 'on the last message above') : x));   // a goal must not take it for its own work
    const lost = adopt ? '' : [c.lostCommands?.length ? `[A restart of the assistant cut off these background commands. No notice of their end will come, and one that says it finished proves nothing. Look first whether one still runs or has done its work, and run it again only if it is still needed: ${c.lostCommands.join(' | ')}]` : '',
      over.length ? `[These ended while you were paused: ${over.join(' | ')}.${!over.some(x => x.includes('(job ')) ? '' : c.outputGone ? ' Their output can no longer be read.' : ' Read their output with job_output if you need it.'}]` : ''].filter(Boolean).join('\n\n');
    turn.news = lost ? c.endedCommands?.length ?? 0 : -1;   // so many are forgotten when the session has them (begun)
    if (goal) {
      const starts = turn.goalStarts = deferred();   // Stop waits for it: what is not there yet cannot be paused
      const note = [lost, carried.length ? withEarlierConversation(carried, '', route.contextWindow).replace(/\n\nCurrent message:\n$/, '') : '', memoryNote].filter(Boolean).join('\n\n');
      if (note && !await tellNext(note)) { turn.news = -1; turn.untold = carried.length > 0; }   // the next message carries it (begun)
      // A goal run has no prompt of its own: the Harness's goal driver starts the rounds. Everything from now on is ours.
      turn.live = turn.goalRun = true;
      const { proof } = c; if (goal.action === 'create') c.proof = new GoalProof(workspacePath);
      try {
        const open = goal.action === 'resume' ? await goalRpc(runtime, sessionId, 'get') : null, mine = plans.get(chatId);
        // "/goal resume" with a plain goal beside a paused plan means that goal, also when only this host still knows it (a new session).
        if (planRun && goal.action === 'resume' && !goal.forPlan && mine && (open ? open.phase !== 'complete' && !ownsGoal(mine, open) : goal.objective)) planRun = null;
        if (planRun) {
          const plan = plans.get(chatId);
          if (!plan || plan.id !== planRun.planId) throw new AgentUnavailable('That plan is no longer there. Ask for a new one with /plan.', 'plan-gone');
          turn.plan = { id: plan.id, once: !!planRun.once };
          const at = stepAt(plan);
          if (at < 0) throw new AgentUnavailable('Every step of this plan is already done.', 'plan-done');
          const held = open && open.phase !== 'complete' && plan.goalStarted, other = held && plan.steps.some((x, i) => i !== at && x.goalId === open.id);   // a part of the session's log was lost: the goal of an earlier step holds the chat's only place
          if (held && !other && ownsGoal(plan, open)) {
            watchStep(plan.steps[at]);
            plans.update(chatId, p => { p.state = 'running'; Object.assign(p.steps[at], { state: 'running', goalId: open.id }); delete p.replaced; });
            await startGoal(runtime, sessionId, goal);
            emit(publishPlan('step', plans.get(chatId)));
          } else await startStep(other ? plans.update(chatId, p => { p.replaced = open.id; }) : plan, at);
        } else {
          if (open && goalObject(open, chatId)?.step) throw new AgentUnavailable(LIST_GONE, 'plan-gone');   // goalCommand could not know it: the saved goal is lost too
          if (goal.action === 'create') await dropReplaced(mine); else if (open && open.id === mine?.replaced) throw noGoal(NO_GOAL);
          await sendAhead();
          await startGoal(runtime, sessionId, goal);
        }
        turn.goalStarts = false; starts.resolve(); await endHeld();
      } catch (e) {
        if (!agentUnreachable(e) && e?.code !== 'gateway/bad-response') { c.proof = proof; keepProof(chatId, proof.saved); }   // refused: the goal that is there goes on, with what is known of its checks
        turn.goalStarts = false; starts.resolve(); await stopLostGoal(e); finishTurn(e instanceof AgentUnavailable ? e.message : plainGoalError(e), e.details); return { error: true };
      }
      void announceGoal();
    } else if (adopt) {
      // Nothing to send: the Harness started this turn, its events are replayed.
    } else {
      let text = handoff.prompt;
      if (memoryNote && recalled.memories?.length) contextNotes.push({ type: 'memories-used', requestId, memories: recalled.memories });
      if (handoff.limits) contextNotes.push({ type: 'history-omitted', requestId, limits: handoff.limits });
      for (const frame of contextNotes) emit(frame);
      if (memoryNote) text += '\n\n' + memoryNote;
      if (lost) text = `${lost}\n\n${text}`;
      sentText(text);
      try {
        await Promise.race([
          prompt(text, { pictures: imageParts(images) }),
          turn.ended.promise,
        ]);
      } catch (e) {
        if (!turn.live && !turn.finished) {
          if (agentUnreachable(e) || e.code === 'gateway/bad-response') {
            retireSession(c, sessionId);
            void cancelWork(runtime, sessionId).catch(() => {});
            await finishTurn('The assistant could not confirm whether it received your message. Check the workspace before repeating an action.');
            return { error: true };
          }
          await finishTurn(`The agent did not accept the message: ${e.message}`);
          return { error: true };
        }
      }
    }
    if (!adopt) reporter.set({ phase: 'waiting', code: 'reading-prompt', text: 'Reading your message…' });
    turn.promptedAt = Date.now();
    if (!adopt && c.pick !== pickBefore) usePick(c);   // a wider mode picked while it was starting: from now on

    // Leaving does not stop the turn.
    const gone = signal?.aborted ? Promise.resolve('detached') : new Promise(r => signal?.addEventListener('abort', () => r('detached'), { once: true }));
    const outcome = await Promise.race([turn.ended.promise, gone]);
    if (outcome === 'detached') return { detached: true, sessionId, ended: turn.ended.promise.then(r => ({ ...r, tokensOut: projector.tokensOut })) };
    return { sessionId, reason: outcome.reason, error: !!outcome.failure, tokensIn: projector.tokensIn, tokensOut: projector.tokensOut };
  }

  // -- /goal

  /** One command line in a session. -> { result: { kind, text } } */
  const runLine = (runtime, sessionId, line, options) => runtime.gw.rpc('commands/execute', { agentId: sessionId, line, submittedAttachments: [] }, options);
  /** One word with plugins/strata-goal.mjs. It may run the goal's check, so it has its own time limit. */
  async function goalPlugin(runtime, sessionId, line, signal = null, ms = controlRpcMs) {
    const limit = AbortSignal.timeout(ms);
    const r = await runLine(runtime, sessionId, '/strata-goal ' + line, { signal: signal ? AbortSignal.any([signal, limit]) : limit });
    if (r?.result?.kind !== 'success') throw new AgentUnavailable('The part that checks goals did not answer, so nothing ran. Close and reopen Strata.', 'goal-plugin', r?.result?.text ?? null);
    return JSON.parse(r.result.text);
  }
  /** One call of the Harness's goals for a session. */
  const goalRpc = (runtime, sessionId, method, args = {}, signal = null) => boundedRpc(runtime, 'goals/' + method, { agentId: sessionId, ...args }, signal);
  const refOf = goal => ({ id: goal.id, revision: goal.revision });
  /** How a goal of the chain stands after its turn: the Harness's word and the plugin's evidence. Null: the agent is not running. */
  async function goalOutcome(chatId) {
    const id = sessionMap[chatId]?.sessionId;
    if (!id || !rt?.hp.running) return null;
    return { goal: await goalRpc(rt, id, 'get'), state: await goalPlugin(rt, id, 'get') };
  }

  /** Create or resume the chat's goal; the Harness then runs the rounds by itself. `seen`: the app resumes the goal as it saw it, after a lost round. */
  async function startGoal(runtime, sessionId, goal, seen = null) {
    const current = goal.action === 'create' ? null : seen ?? await goalRpc(runtime, sessionId, 'get');
    if (!current) {
      if (goal.action !== 'create' && !goal.objective) throw noGoal(NO_GOAL);
      // Also Resume in a new session of the chat: the goal goes with the chat.
      await goalRpc(runtime, sessionId, 'create', { request: { objective: goal.objective, ...(goal.maxRounds ? { maxGoalRounds: goal.maxRounds } : {}) } });
      return;
    }
    if (current.phase === 'complete') throw new AgentUnavailable(GOAL_COMPLETE, 'goal-complete');
    let ref = refOf(current);
    if (current.roundsStarted >= current.maxGoalRounds) ref = { ...ref, revision: (await goalRpc(runtime, sessionId, 'edit', { ref, request: { maxGoalRounds: current.roundsStarted + (seen ? 1 : Math.min(256, current.maxGoalRounds)) } })).revision };
    await goalRpc(runtime, sessionId, 'resume', { ref });
  }

  async function pauseGoal(runtime, sessionId, chatId, signal) {
    try {
      const get = () => goalRpc(runtime, sessionId, 'get', {}, signal), current = await get();
      if (current?.phase !== 'active') return;
      await goalRpc(runtime, sessionId, 'pause', { ref: refOf(current) }, signal);
      if (chatId) tellGoal(chatId, goalObject(await get().catch(() => ({ ...current, phase: 'paused' })), chatId));
    } catch { /* no goal service, or nothing to pause */ }
  }

  /** The first step that is still to do (-1: none). */
  const stepAt = plan => plan.steps.findIndex(x => x.state !== 'done' && x.state !== 'skipped');
  const atWork = plan => ['running', 'paused'].includes(plan?.state);
  /** Is this goal one of the plan's steps? Without its id the words of the open step decide: all of them when the host died while the step began, its aim and number when 0.2.x saved the plan (it wrote other words behind them). */
  function ownsGoal(plan, view) {
    if (plan.steps.some(x => x.goalId === view.id)) return true;
    const at = stepAt(plan), step = plan.steps[at];
    if (!step || step.goalId) return false;
    const start = words => words.split(`step ${at + 1} of ${plan.steps.length}: `, 1)[0];
    return step.objective ? view.objective === step.objective : start(view.objective) === start(stepObjective(plan, at, planBrief));
  }

  /** The step a plan is at, for the goal bar. */
  function openStep(plan) {
    const at = stepAt(plan);
    return at < 0 ? null : { index: at + 1, total: plan.steps.length, text: plan.steps[at].text };
  }

  /** The goal as the page and the goal bar see it, or null. */
  function goalObject(view, chatId) {
    if (!view) return null;
    const plan = plans.get(chatId), turn = chats.get(chatId)?.turn, driven = turn?.goalRun && !turn.goalOver && !turn.finished;
    if (plan?.replaced && plan.replaced === view.id) return null;
    let phase = ['active', 'paused', 'complete', 'blocked'].includes(view.phase) ? view.phase : 'blocked';
    // Nothing drives it (a restart, a fault): paused for the person, unless the turn that runs it is bringing it back.
    if (phase === 'active' && view.activation === 'disarmed' && !driven) phase = 'paused';
    // The goal of a list shows the title of the list and the step it is on.
    const owner = plan?.goalStarted && ownsGoal(plan, view) ? plan : null, running = owner && atWork(owner);
    // The list is lost, or its file is held: the saved goal still says that this is one step of it. Without that Resume would run the step as the whole goal.
    const own = owner ? null : stepIn(view.objective), saved = owner ? null : savedGoal(chatId);
    // goals.json may be lost too: then the words of a goal that is not over say it. The list of one that is over may have been ended by the person.
    const lost = saved?.step && saved.id === view.id ? saved : phase === 'complete' ? null : own;
    const step = running ? openStep(owner) : lost?.step;
    if (step && phase === 'complete') {   // the goal of one step is over, the plan is not
      if (running ? owner.state === 'paused' : own?.step.index !== step.total || saved.phase === 'paused' || saved.refused) phase = 'paused';   // without the list: complete only when this was the last step itself, and the host did not refuse it
      else if (running && driven && (step.index < step.total || owner.steps[step.index - 1].goalId !== view.id || turn.step.open)) phase = turn.held ? 'paused' : 'active';
    }
    const stopped = phase === 'blocked' ? blocker(view.blockedReason) : null;
    return { id: view.id, objective: owner ? owner.title : lost?.objective ?? view.objective, ...(step ? { step } : {}), phase, round: view.roundsStarted ?? 0, maxRounds: view.maxGoalRounds ?? null,
      ...(phase === 'complete' ? endOf(chatId, view.id) : {}), ...(stopped ? { blocked: stopped.text, ...(stopped.key ? { blockedKey: stopped.key } : {}) } : {}) };
  }

  const readGoal = id => goalRpc(rt, id, 'get').catch(e => { if (agentUnreachable(e)) throw new AgentUnavailable('The assistant does not answer right now. Try again in a moment.', 'goal-unreachable'); return undefined; });
  /** The goal of a chat now, from the Harness (null: none, or the agent is not running). */
  async function goalState(chatId) {
    const known = sessionMap[chatId]?.sessionId, saved = savedGoal(chatId), plan = plans.get(chatId);
    let resting = saved?.phase === 'active' && !chats.get(chatId)?.turn ? { ...saved, phase: 'paused' } : saved;
    // The app may have been closed between two steps: the plan knows better which one is next.
    if (resting?.step && plan && ownsGoal(plan, resting)) { const step = openStep(plan); resting = step && { ...resting, step }; }
    if (!known || !rt?.hp.running) return resting;
    return goalObject(await readGoal(known), chatId) ?? resting;
  }

  /** Pause, edit or remove the goal from the goal bar. Instant; resume runs rounds and goes through the chat stream. */
  async function goalControl(options) {
    // held: from now on this turn starts no next point. Noted before the goal is read, else the next one begins between the two.
    const turn = chats.get(options.chatId)?.turn, before = turn?.held;
    if (turn && ['pause', 'complete'].includes(options.action)) turn.held = before === 'complete' ? before : options.action;
    try { return await changeGoal(options); } catch (e) { if (turn) turn.held = before; throw e; }
  }
  async function changeGoal({ chatId, action, text, goalId }) {
    allowWork(chatId);
    let known = sessionMap[chatId]?.sessionId;
    if (['clear', 'complete'].includes(action) && goalsHeld()) throw heldGoals();   // it still stands in the file, so "gone" would be a promise
    const saved = savedGoal(chatId);
    if (saved?.step) plans.read(chatId);   // Remove stops its list and new words go into it: the list must be known
    // Each step of a list has a goal of its own: a dialog that was opened a step ago still means this list.
    if (goalId && saved?.id && saved.id !== goalId && !(saved.step && plans.get(chatId)?.steps.some(x => x.goalId === goalId))) throw new AgentUnavailable('This goal was replaced in another window. Look at the new goal and try again.', 'goal-changed');
    if (known && saved && !rt?.hp.running) await ensureRuntime(null, undefined, undefined, true);
    // Also while the goal is still being started: nothing of it may run after the answer. A turn that knows of a Pause (held) ends by itself.
    const c = chats.get(chatId);
    if (action !== 'edit' && (c?.turn?.goalRun || c?.startAbort?.forGoal) && (action === 'clear' || !c.turn?.held)) { await stop(chatId); known = sessionMap[chatId]?.sessionId; }   // a stop that was not confirmed gives the session up
    const current = known && rt?.hp.running ? await readGoal(known) : undefined;
    if (!current && !saved && action === 'pause' && c?.turn?.goalStarts) { c.turn.rearm?.(); return { goal: null }; }   // it is just being made: held pauses it then (endHeld), and the turn ends
    if (!current && !saved) throw noGoal('There is no goal in this chat yet.');
    let words = saved?.objective, whole = action === 'complete';   // whole: what the person says is for the goal, whatever became of its list
    const turn = chats.get(chatId)?.turn;
    /** The goal is paused or completed also when its next try begins at this moment: it has a new revision then and is read again. */
    const end = async () => {
      for (let now = current; now && now.phase !== 'complete' && (action !== 'pause' || now.phase === 'active');) {
        const refused = await goalRpc(rt, known, action, { ref: refOf(now) }).then(() => null, e => e);
        if (!refused) return;
        const next = await readGoal(known);
        if (!next || (next.id === now.id && next.revision === now.revision)) throw refused;
        now = next;
      }
    };
    try {
      if (action === 'pause') {
        // Marked before the goal is paused: a helper or a command may end meanwhile. Taken back when nothing was paused. ownJobs: the commands that the answer to a message starts, only their end is read.
        const run = turn?.goalRun ? turn : null, before = run && { rests: run.rests, ownJobs: run.ownJobs }; let paused = false;
        if (run) { run.ownJobs = new Set([...run.jobs.values()].filter(j => run.advancing && j.asked).map(j => j.id)); if (!run.advancing) run.rests = true; }
        try {
          await end();
          // What still works for the goal ends too, but not the answer to a queued message (advancing): the round of a point that was called complete (the Harness has no goal left to pause), then the helpers. A cancel after them could swallow their report.
          const now = run ? await readGoal(known) : null;
          paused = !!now && goalObject(now, chatId).phase === 'paused';
          if (paused && !run.advancing) {
            for (const h of run.children.values()) h.halted = true;
            if (now.phase === 'complete') await twice(() => boundedRpc(rt, 'session/cancel', { request: { sessionId: known } }), () => run.parentOpen && !run.advancing);
            await Promise.all([...run.children.values()].filter(h => !h.done).map(h => twice(() => run.stopChild(h))));
          }
        } finally { if (run && !paused) Object.assign(run, before); }
      }
      else if (action === 'complete' && current && goalObject(current, chatId).phase === 'complete') throw new AgentUnavailable(GOAL_COMPLETE, 'goal-complete');
      else if (action === 'complete') await end();
      else if (action === 'clear') { if (current) await goalRpc(rt, known, action, { ref: refOf(current) }); }
      else if (action === 'edit') {
        const objective = String(text ?? '').trim();
        if (!objective) throw new AgentUnavailable('A goal needs a few words about what you want done.', 'goal-text');
        // While a plan runs the bar shows its aim: new words change the aim, and the running step is told them. Its own instruction stays.
        const plan = plans.get(chatId), at = plan?.goalStarted && atWork(plan) && (current ? ownsGoal(plan, current) : saved.step) ? stepAt(plan) : -1;
        if (at < 0 && current?.phase === 'complete') throw goalObject(current, chatId)?.step ? new AgentUnavailable(LIST_GONE, 'plan-gone') : new AgentUnavailable(GOAL_COMPLETE, 'goal-complete');
        if (at >= 0) changePlan(chatId, 'edited', p => { p.title = p.amended = objective; if (p.steps[at].objective) p.steps[at].objective = stepObjective(p, at, planBrief); });
        whole = at < 0; turn?.newWords();   // before the edit: it ends the wait of the round, and the next one must read the words
        if (current && current.phase !== 'complete') await goalRpc(rt, known, action, { ref: refOf(current), request: { objective: at >= 0 ? stepObjective(plans.get(chatId), at, planBrief) : objective } });
        words = objective;
      } else throw new AgentUnavailable('That goal action is not known.', 'goal-action');
    } catch (e) { throw e instanceof AgentUnavailable ? e : new AgentUnavailable(plainGoalError(e), 'goal-failed', e.message); }
    if (['clear', 'complete'].includes(action) && atWork(plans.get(chatId))) restPlan(chatId, 'stopped');
    if (action === 'complete' && current) ended(chatId, current.id, goalEnding({ phase: 'complete' }));
    const goal = action === 'clear' ? null : current ? goalObject(await readGoal(known), chatId) : action === 'complete' ? null : { ...saved, objective: words, phase: 'paused' };
    if (action === 'pause' && goal?.phase === 'active') goal.phase = 'paused';   // the goal of the next point has just been made: endHeld pauses it
    if (goal && whole) { goal.objective = words ?? goal.objective; delete goal.step; if (action === 'complete') goal.phase = 'complete'; }
    const bar = tellGoal(chatId, goal);
    if (action === 'clear' || (action === 'complete' && !chats.get(chatId)?.turn)) holdQueue(chatId);   // what waits behind this goal is not sent by its end, or by that of a reply beside it
    if (['pause', 'complete'].includes(action) && turn && !turn.parentOpen) turn.rearm?.();   // it may be in a long wait before the next try: it ends now
    return { goal: bar };
  }

  /** What is typed behind "/goal" while a round runs is for the app, never for the model: the same as the button, or the state in words. */
  const typedGoalVerb = (chatId, text) => {
    const c = chats.get(chatId), verb = /^\/goal(?:\s|$)/i.test(text) ? goalVerb(text.slice(6).trim()) || 'status' : null;
    return (c?.turn?.goalRun ? ['pause', 'clear', 'complete', 'status'] : goalBegins(c) ? ['pause'] : []).includes(verb) ? verb : null;
  };
  const goalBegins = c => !c?.turn?.goalRun && !!(c?.turn ?? c?.startAbort ?? c?.admission)?.forGoal;
  async function typedGoalAct(chatId, verb) {
    if (verb === 'status') { const said = [describeGoal(await goalState(chatId))].flat(); return { ok: true, command: verb, text: said.map(l => l.text).join(' '), said }; }
    if (goalBegins(chats.get(chatId))) await stop(chatId); else await goalControl({ chatId, action: verb });   // nothing of it stands yet that could be paused
    return { ok: true, command: verb };
  }
  /** The goal's state in plain words. */
  function describeGoal(goal) {
    if (!goal) return keyed('No goal is set. Start one with /goal followed by what you want done.');
    if (goal.phase === 'active') return keyed('Working on the goal "{0}".', goal.objective);
    if (goal.phase === 'paused') return keyed('The goal "{0}" is paused. Type /goal resume to go on.', goal.objective);
    if (goal.phase === 'complete') return goal.said ?? keyed('The assistant says the goal is done.');
    return keyed('The goal "{0}" stopped: {1}', goal.objective, goal.blockedKey ? keyed(goal.blockedKey) : goal.blocked);
  }

  /** A "/goal ..." line: nothing = show the goal, clear, pause, resume, edit <text>, any other text = a new goal. Starting or resuming streams like a chat turn; the rest answers at once. */
  async function goalCommand(options) {
    const { chatId } = options, text = String(options.line ?? '').trim();
    const verb = goalVerb(options.words ?? text), rest = text.slice(verb.length).trim();   // words: without the files beside them. rest: only read for "edit"
    const say = reply => tellOnce(options, 'goal', says([typeof reply === 'string' ? keyed(reply) : reply].flat(), { before: '' }));
    if (tools()?.off?.has('goals')) return say('Goals are turned off. You can turn them back on in Settings, Tools.');
    if (verb !== 'resume' && verb !== 'new') {
      try {
        const current = await goalState(chatId), show = verb === '' || verb === 'status';
        if (!current && (!show || goalsHeld())) throw noGoal('There is no goal in this chat yet.');
        if (show) return say(describeGoal(current));
        if (verb === 'edit' && !rest) return say('Type /goal edit followed by the new wording of the goal.');
        const { goal } = await goalControl({ chatId, action: verb, text: rest });
        return say(verb === 'clear' ? 'The goal is cleared.' : verb === 'pause' ? describeGoal(goal) : verb === 'complete' ? 'The goal is marked complete.' : keyed('The goal now reads: "{0}".', rest));
      } catch (e) { return say(e instanceof AgentUnavailable ? e.message : plainGoalError(e)); }
    }
    if (verb === 'resume') {
      pauseIdlePlan(chatId);
      let plan = plans.get(chatId); const saved = savedGoal(chatId);
      // A goal with a step belongs to a list. Without its list only that one step would run, and then be called the whole goal.
      if (!plan?.goalStarted && (!saved || saved.step)) {
        try { plan = plans.read(chatId); } catch (e) { return say(e.message); }
        if (!plan?.goalStarted && saved) return say(LIST_GONE);
        if (!plan?.goalStarted && goalsHeld()) return say(heldGoals().message);
      }
      const known = !plan?.goalStarted && !saved && rt?.hp.running ? sessionMap[chatId]?.sessionId : null;
      if (known && (await goalRpc(rt, known, 'get').catch(() => null))?.phase === 'complete') return say('This goal has finished. Start a new goal.');
      return runTurn({ ...options, goal: { action: 'resume', forPlan: options.forPlan === true, ...(saved && !saved.step ? { objective: saved.objective, maxRounds: saved.maxRounds } : {}) }, ...(plan?.goalStarted && plan.state === 'paused' ? { planRun: { planId: plan.id } } : {}) });
    }
    if (await openList(chatId)) return say(plainGoalError(Error('already')));
    const points = parsePoints(options.words ?? text, planBrief);   // "1. ... 2. ... 3. ..." runs point by point, each one reported. The lines of a file are no points
    if (points) {
      const before = structuredClone(plans.get(chatId));
      const plan = plans.create(chatId, { title: points.title, steps: points.steps, request: text, source: 'goal', state: 'approved', replaced: before?.replaced });
      onPlan(chatId, 'approved', planView(plan));
      try { return await runTurn({ ...options, goal: { action: 'create', objective: text }, planRun: { planId: plan.id } }); }
      finally {
        // It never started (another goal is open, the model is gone): the plan that was here before comes back.
        const now = plans.get(chatId);
        if (now?.id === plan.id && !now.goalStarted && !chats.get(chatId)?.turn) {
          try { if (before) plans.restore(before); else plans.clear(chatId, true); } catch (e) { log(`agent · the plan of ${chatId} could not be put back (${e?.code ?? e?.message})`); }
          onPlan(chatId, before?.state ?? 'stopped', planView(before));
        }
      }
    }
    return runTurn({ ...options, goal: { action: 'create', objective: text } });
  }

  /** A list that is not done holds the chat's only place for a list and a goal, also between two steps, when the Harness has no open goal. */
  const openList = async chatId => { const goal = await goalState(chatId); return !!goal?.step && ['paused', 'blocked'].includes(goal.phase); };

  // -- /plan

  const sayOnce = (options, reply) => tellOnce(options, 'plan', { text: reply, key: reply });
  /** A short answer in the chat (no model): the same frames a turn sends. `said`: the words of its delta frame. */
  function tellOnce({ onFrame, requestId, mode }, kind, said, compacted = false) {
    onFrame({ type: 'queued', requestId: requestId ?? `${kind}-${randomUUID()}` });
    onFrame({ type: 'start', model: '', contextMax: 0, demo: false, remoteModel: false, agent: true, mode: modeOf(mode), skills: [] });
    onFrame({ type: 'delta', ...said });
    onFrame({ type: 'done', finishReason: 'stop', compacted, tokensIn: null, tokensOut: null, usageSource: 'unavailable', durationMs: 0 });
    return { [kind]: true };
  }

  /** "/plan <what you want>": the assistant looks around in Plan mode, whatever the mode of the chat is, and its plan goes out as a `plan` frame. Nothing runs until the person approves it. */
  async function planCommand(options) {
    const task = String(options.line ?? '').trim();
    if (!task) {
      const open = plans.get(options.chatId);
      return sayOnce(options, open && ['proposed', 'approved'].includes(open.state)
        ? 'A plan is waiting for you above. Approve it, edit it or reject it, or type /plan followed by something else to make a new one.'
        : 'Type /plan followed by what you want done, for example: /plan build a small pagoda page. I will look around and write a plan; nothing changes until you approve it.');
    }
    if (await openList(options.chatId)) return sayOnce(options, plainGoalError(Error('already')));   // its steps would be gone with the new plan, also when that one is rejected
    return runTurn({ ...options, message: planPrompt(task, planBrief), planTask: task });
  }

  /** "/research <topic>": the assistant searches, reads pages and answers in a fixed shape (Summary, Key findings, Sources). The sources go out as a `research` frame too. */
  async function researchCommand(options) {
    const topic = String(options.line ?? '').trim();
    if (!topic) return sayOnce(options, 'Type /research followed by what you want to know, for example: /research how do heat pumps compare with gas boilers. I will search the web, read the pages and answer with sources.');
    if (tools()?.off?.has('search')) return sayOnce(options, 'Research needs web search, which is turned off. Turn it on in Settings, Tools (DuckDuckGo needs no key), then try again.');
    return runTurn({ ...options, message: researchPrompt(topic), researchTopic: topic });
  }

  function planOf(chatId, planId) {
    const plan = plans.read(chatId);
    if (!plan || (planId && plan.id !== planId)) throw new AgentUnavailable('There is no plan waiting in this chat. Ask for one with /plan followed by what you want done.', 'plan-gone');
    return plan;
  }
  const mustBeOpen = plan => { if (plan.state !== 'proposed' && plan.state !== 'approved') throw new AgentUnavailable('This plan has already been used. Ask for a new one with /plan.', 'plan-used'); };

  /** A short note added to every step of the chat's plan (the Time-skip B path: where its work comes from). */
  function setPlanBriefing(chatId, text, whole) { plans.update(chatId, p => { p.briefing = text; if (whole) p.whole = whole; }); }

  /** Change the plan and tell the pages. -> the plan as they see it. */
  function changePlan(chatId, event, change, how) {
    plans.update(chatId, change, how);
    const view = planView(plans.get(chatId)); onPlan(chatId, event, view); return view;
  }
  /** Nothing of the plan runs now: true also while its file is held. */
  const restPlan = (chatId, state) => changePlan(chatId, state, p => { p.state = state; for (const s of p.steps) if (s.state === 'running') s.state = 'pending'; }, { keep: true });

  /** The plan of a chat, or null. */
  const planState = chatId => { pauseIdlePlan(chatId); return planView(plans.get(chatId)); };

  const PLAN_ACTS = new Map([['edit', 'proposed'], ['approve', 'approved'], ['reject', 'rejected'], ['handed', 'handed']]);   // handed: its points are goals of the engine now
  /** The answer to Approve also has the message that carries the plan out as an ordinary turn. */
  function planControl({ chatId, planId, action, steps, title }) {
    allowWork(chatId);
    const plan = planOf(chatId, planId), state = PLAN_ACTS.get(action);
    if (!state) throw new AgentUnavailable('That plan action is not known.', 'plan-action');
    mustBeOpen(plan);
    const edits = action === 'edit' ? { steps: editedSteps(steps, plan.steps, planBrief) } : {}, name = String(title ?? '').replace(/\s+/g, ' ').trim().slice(0, 80);
    if (action === 'edit' && name) edits.title = name;
    const view = changePlan(chatId, action === 'edit' ? 'edited' : state, p => { Object.assign(p, edits, { state }); });
    return { plan: view, ...(action === 'approve' ? { prompt: planAsPrompt(plans.get(chatId)) } : {}) };
  }

  /** A plan that says running while no turn runs (its last save failed) waits, so it can be resumed. */
  function pauseIdlePlan(chatId) {
    const c = chats.get(chatId);
    if (plans.get(chatId)?.state === 'running' && !c?.turn && !c?.starting) restPlan(chatId, 'paused');
  }

  /** "Start as goal": the steps of the plan run one after another, each as a goal, and are reported. Streams like a chat turn. */
  async function planGoal(options) {
    const { chatId, planId } = options; let plan;
    pauseIdlePlan(chatId);
    try { plan = planOf(chatId, planId); } catch (e) { return sayOnce(options, e.message); }
    if (modeOf(options.mode) === 'plan') return sayOnce(options, 'Read only mode only looks, so it cannot carry out a plan. Switch this chat to Ask first or Auto, then start it again.');
    if (plan.state === 'paused' && plan.goalStarted) return goalCommand({ ...options, line: 'resume', forPlan: true });
    try { mustBeOpen(plan); } catch (e) { return sayOnce(options, e.message); }
    if (tools()?.off?.has('goals')) return sayOnce(options, 'Goals are turned off. You can turn them back on in Settings, Tools.');
    changePlan(chatId, 'approved', p => { p.state = 'approved'; });
    return runTurn({ ...options, goal: { action: 'create', objective: plan.title }, planRun: { planId: plan.id, once: options.once === true } });
  }

  /** A paused plan becomes open again: a step that did not finish is tried again in a new session. */
  function reopenPlan(chatId) { if (plans.get(chatId)?.state === 'paused') changePlan(chatId, 'approved', p => { p.state = 'approved'; }); }

  /** Give up on one step (a check that cannot be done here), so that the rest of the plan can go on. */
  function skipStep(chatId, index, note) {
    changePlan(chatId, 'step', p => {
      if (p.steps[index]) Object.assign(p.steps[index], { state: 'skipped', summary: note.slice(0, 140) });
      if (p.state === 'paused') p.state = 'approved';
    });
  }

  /** The next turn of the chat gets a new session in the same folder. Its plan stays. */
  function resetSession(chatId) {
    allowWork(chatId);
    const c = chats.get(chatId);
    if (c?.turn || c?.starting) throw new AgentUnavailable('This chat is still working.', 'turn-active');
    c?.wake?.close(); if (c) { c.wake = null; c.openJobs?.clear(); }
    ownership.retire(chatId);
    if (c) c.route = null;
  }

  // -- the agent's own questions

  /** The person's answer to a question of the agent, or a skip: the result of the waiting `user-questions/request`. The model reads a skip as one. */
  async function answerQuestion({ chatId, callId, answers, skip = false, requestId }) {
    allowWork(chatId);
    const key = `${chatId}:${callId}`, entry = questions.get(key), turn = chats.get(chatId)?.turn;
    if (!entry || entry.chatId !== chatId || !rt?.hp.running || (requestId !== undefined && requestId !== turn?.requestId)) throw new AgentUnavailable('That question was already answered, or the assistant has gone on.', 'question-gone');
    const outcome = skip ? skippedAnswer(entry.items) : buildAnswer(entry.items, answers);
    await rt.gw.answerEvent({ clientId: entry.clientId ?? rt.clientId, eventId: entry.eventId, outcome });
    if (questions.get(key) === entry) {
      questions.delete(key);
      if (pending.size === 0 && questions.size === 0) scheduleIdleReap();
      if (chats.get(chatId)?.turn === turn) turn?.announce({ type: 'agent-question-end', callId });
    }
    return { ok: true, skipped: !!skip };
  }

  // -- a message for a helper

  /**
   * The person's own words for one helper. "steer" reaches a working helper at its next step; "queue" gives one that has finished (or is
   * between steps) a new turn. The Harness refuses a helper that takes no messages (a one-shot one), and one whose parent is not live.
   */
  async function messageHelper({ chatId, helperId, text, delivery = 'queue' }) {
    allowWork(chatId);
    const clean = String(text ?? '').trim().slice(0, 8000), id = String(helperId ?? '');
    if (!clean) throw new AgentUnavailable('Type a few words for the helper.', 'helper-empty');
    if (!/^[\w.:@-]{1,160}$/.test(id)) throw new AgentUnavailable('That helper is not known.', 'helper-unknown');
    const parent = sessionMap[chatId]?.sessionId;
    if (!parent || !rt?.hp.running) throw new AgentUnavailable('The assistant is not running in this chat, so it cannot pass a message on. Send a message in the chat first.', 'helper-idle');
    const c = chat(chatId);
    if (c.turn?.stopping) throw new AgentUnavailable('This chat is stopping. Wait for it to finish.', 'turn-active');
    // The Harness and the parent session stay until the message is taken and somebody follows the helper.
    const runtime = rt, admitted = deferred(), way = delivery === 'steer' ? 'steer' : 'queue';
    (c.helperAdmissions ??= new Set()).add(admitted.promise);
    try {
      const receipt = await boundedRpc(runtime, 'subagents/prompt', { request: { requestId: `helper-${randomUUID()}`, parentSessionId: parent, childSessionId: id, mode: 'continuable', delivery: way, content: [{ type: 'text', text: clean }] } });
      if (runtime !== rt || !runtime.hp.running) throw new Error('The coding assistant restarted in the meantime. Look at the helper before you send your message again.');
      const child = c.turn?.children.get(id);
      if (!child) watchIdleHelper(c, rt, parent, id, receipt?.messageId);
      else if (child.done) waitsAgain(child);
      else child.guard.newInstruction();
      return { ok: true, messageId: receipt?.messageId ?? null, delivery: way };
    } catch (e) {
      log(`agent · message for a helper refused: ${String(e?.message ?? e).slice(0, 200)}`);
      throw new AgentUnavailable(/continuable|one-shot|not.*(found|live|open)|unavailable|closed|ended/i.test(String(e?.message ?? '')) ? 'This helper cannot take a message any more. Ask the assistant in the chat to start a new one.' : 'The message could not be delivered right now. Try again in a moment.', 'helper-refused');
    } finally {
      c.helperAdmissions.delete(admitted.promise);
      admitted.resolve();
      notifyIdle();
    }
  }

  /** A helper of a reply had finished and gets new work. */
  function waitsAgain(child) {
    Object.assign(child, { done: false, ended: deferred(), confirmedEnd: false });
    Object.assign(child.cp, { status: 'queued', endedAt: null });
    child.guard.newInstruction();
    child.emitRow();
    if (!child.follow) child.reattach();
  }

  /** Follow a helper that got a message while no reply of its chat runs. */
  function watchIdleHelper(c, runtime, parentSessionId, helperId, messageId) {
    ownership.children(c.id, parentSessionId, [helperId]);
    c.idleHelpers ??= new Map();
    const existing = c.idleHelpers.get(helperId);
    if (existing && !existing.done) { if (messageId) existing.pending.add(messageId); return; }
    const prev = c.last?.agents.find(a => a.id === helperId), cp = new ChildProjector({ id: helperId, name: prev?.name, task: prev?.description });
    cp.steps = [...prev?.steps ?? []]; cp.replies = [...prev?.replies ?? []];
    const entry = { id: helperId, parentSessionId, hp: runtime.hp, cp, done: false, close: null, ended: deferred(), pending: new Set(messageId ? [messageId] : []) };
    c.idleHelpers.set(helperId, entry);
    const choice = c.wakeOptions?.choice, halt = () => void interruptChild(runtime, parentSessionId, helperId).catch(() => {});
    const end = c.wakeOptions && serve(c, choice, halt);
    let free = null, told = 0;
    const syncLast = (now = true) => {
      const snap = cp.agent();
      if (now || Date.now() - told > 1000) { told = Date.now(); onHelper(c.id, snap); }   // no reply runs that would tell the page
      if (c.last) c.last.agents = c.last.agents.some(a => a.id === helperId) ? c.last.agents.map(a => (a.id === helperId ? snap : a)) : [...c.last.agents, snap];
    };
    syncLast();
    let stream, cursor = -1, heard = false;
    entry.close = (confirmed = false) => {
      if (entry.done) return;
      entry.done = true;
      entry.hp = null;
      entry.confirmedEnd = confirmed;
      end?.(); free?.();
      if (!confirmed) {
        cp.consume({ type: 'event', event: { type: 'turn/end', data: { reason: { kind: 'interrupted' } } } });
        syncLast();
      }
      entry.ended.resolve(confirmed);
      stream?.close();
      notifyIdle();
    };
    const onItem = (item, replay = false) => {
      if (entry.done) return;
      if (item.type === 'snapshot') {
        for (const r of item.records ?? []) if (r.type === 'event') onItem({ type: 'event', event: r.event }, true);
        return;
      }
      const event = item.type === 'event' ? item.event : null;
      if (Number.isSafeInteger(event?.seq)) {
        if (event.seq <= cursor) return;
        cursor = event.seq;
      }
      if (event?.type === 'request/header') free ??= serveHelper(c, runtime, String(event.data?.header?.config?.provider ?? '').split('~')[0], choice?.connectionId ? null : choice?.instanceId ?? defaultLocalId(), halt);
      // The follow may open after a quick reply has already finished: what stands before our message belongs to the task before it.
      if (event?.type === 'user/message' && entry.pending.delete(event.data?.id) || !messageId && !replay) heard = true;
      if (!heard) return;
      cp.consume(item);
      syncLast(!!event);
      if (event?.type === 'turn/end' && !entry.pending.size) entry.close(true);
    };
    stream = followSession(runtime.gw, { address: { kind: 'subagent', parentSessionId, childSessionId: helperId, mode: 'continuable' }, assistantStream: true },
      { onItem, onEnd: () => entry.close(), onError: () => entry.close() });
  }

  async function stopHelper({ chatId, helperId }) {
    const c = chats.get(chatId);
    const id = String(helperId ?? ''), child = c?.turn?.children.get(id), idle = c?.idleHelpers?.get(id), helper = [child, idle].find(h => h && !h.done);
    if (!helper || !rt?.hp.running) throw new AgentUnavailable('This helper has already finished or is no longer running.', 'helper-gone');
    const end = helper.ended.promise;
    if (helper === child) await c.turn.stopChild(child); else await interruptChild(rt, idle.parentSessionId, id);
    await dropWaiting(rt, { sessionId: id });
    if (!await beforeAbort(() => end, AbortSignal.timeout(helperStopMs)).catch(() => false)) throw new AgentUnavailable('The helper did not confirm that it stopped.', 'helper-unconfirmed');
    return { ok: true };
  }

  // -- messages typed while a goal runs

  /** The turn of a chat, which must be the one that the page means. */
  function turnFor(chatId, requestId) {
    allowWork(chatId);
    const turn = chats.get(chatId)?.turn;
    if (turn && requestId !== undefined && requestId !== turn.requestId) throw new AgentUnavailable('A different reply is running. Please review your message and send it again.', 'turn-changed');
    return turn;
  }
  /** Add input to the parent at its next step while the current chat and helpers keep running. */
  async function steerMessage({ chatId, text, requestId }) {
    const turn = turnFor(chatId, requestId);
    const clean = typeof text === 'string' ? text.trim() : '', verb = typedGoalVerb(chatId, clean);
    if (!turn?.live || turn.finished || turn.stopping || (turn.advancing && !verb) || !turn.steer) throw new AgentUnavailable('No running assistant can take this message right now.', 'steer-idle');
    if (!clean) throw new AgentUnavailable('Enter a message first.', 'steer-empty');
    if (verb) return typedGoalAct(chatId, verb);
    return turn.steer(clean);
  }

  /** The pages hear what became of a message that waits. */
  function tellQueue(chatId, state, { id, text, at, deliverAt }) {
    const message = { id, text, at, deliverAt }, queue = queueView(chatId);
    onQueue(chatId, queue);
    chats.get(chatId)?.turn?.announce({ type: 'queued-message', state, message, queue });
    return { message, queue };
  }
  /** Queue a message for the running goal. It is delivered between steps, or handed back to the page when the goal ends or pauses. */
  function queueMessage({ chatId, text, requestId }) {
    const turn = turnFor(chatId, requestId), clean = String(text ?? '').trim(), verb = typedGoalVerb(chatId, clean);
    const act = () => typedGoalAct(chatId, verb).then(did => ({ ...did, queue: queueView(chatId) }));
    if (verb && goalBegins(chats.get(chatId))) return act();
    if (!turn?.goalRun || turn.stopping || turn.finished) throw new AgentUnavailable('No goal is running in this chat, so there is nothing to queue behind. Send the message as usual.', 'queue-idle');
    if (clean.length > 8000) throw new AgentUnavailable('A queued message can contain up to 8,000 characters.', 'queue-length');
    if (!clean) throw new AgentUnavailable('Type a few words to queue.', 'queue-empty');
    if (verb) return act();
    const list = queues.get(shown(chatId)) ?? [];
    if (list.length >= 20) throw new AgentUnavailable('Twenty messages are already waiting. Wait for some to be delivered.', 'queue-full');
    const item = { id: randomUUID(), text: clean, at: new Date().toISOString(), deliverAt: turn.plan ? 'step' : 'end', mode: rights(ownership.picks.get(shown(chatId)) ?? turn) };
    list.push(item); queues.set(shown(chatId), list);
    return tellQueue(chatId, 'queued', item);
  }

  /** Take a queued message back (the x on it). A message already being delivered cannot be taken back. */
  function cancelQueued({ chatId, id }) {
    const list = queues.get(shown(chatId)) ?? [], at = list.findIndex(m => m.id === id);
    if (at < 0) throw new AgentUnavailable('That message was already sent or removed.', 'queue-gone');
    const [item] = list.splice(at, 1);
    if (!list.length) queues.delete(shown(chatId));
    return { queue: tellQueue(chatId, 'cancelled', item).queue };
  }

  /** Messages waiting for a chat, and (after a goal ended while the page was away) the ones it should now send. */
  function takeQueue(chatId, { release = false } = {}) {
    const released = release && !chats.get(chatId)?.turn ? releaseQueue(chatId) : [];
    return { queue: queueView(chatId), released };
  }

  // The key on a card stands for one version of one request. The ids of calls can hold colons too: an id that fits two calls is refused.
  function approvalSource(turn, id) {
    const parent = turn.projector.tools.get(id);
    const colon = id.indexOf(':'), child = colon > 0 && turn.children.get(id.slice(0, colon)), localId = id.slice(colon + 1);
    const helper = child && !child.done && child.cp.tools.get(localId);
    if (parent && helper) return null;
    if (parent) return { sessionId: turn.sessionId, callId: id, record: parent };
    return helper ? { sessionId: child.id, callId: localId, record: helper } : null;
  }
  const approvalSignature = tool => createHash('sha256').update(JSON.stringify([tool.id, tool.name, tool.args])).digest('hex');
  const notWaiting = () => new AgentUnavailable('That question is no longer waiting for an answer.', 'approval-gone');

  /** The number of a pick or a message that brings none: newer than all that was said about this chat. */
  const modeNumber = chatId => Math.max(Date.now(), (chats.get(chatId)?.pick?.n ?? 0) + 1);
  /** "Chat only" is Plan for the agent. */
  const rights = pick => pick.mode === 'chat' ? 'plan' : pick.mode;
  /** A message is starting. It takes the mode of the chat last of all, so a pick need not wait for it. */
  const starts = c => !!c.startRequestId && !c.turn;
  /** The newest word about the mode of a chat: every page hears it before anything of it is in force. */
  function takePick(c, pick) {
    c.pick = pick;
    if (c.id.includes(':')) return;   // tasks, trials and sessions of goals have no page
    if (holdNarrow(c.id, pick)) onQueue(c.id, queueView(c.id));
    try { ownership.keep(c.id, pick); } catch { /* it is written when the file can be used again */ }   // after a restart an older word of a window that slept does not count
    onMode(c.id, pick);
  }
  /** A message says a mode as a pick does: the newest word holds. -> the mode that the chat has now. */
  function sayMode(chatId, said) {
    const c = chat(chatId);
    if (!(c.pick?.n >= said.n)) takePick(c, said);
    else if (c.pick.why && said.n === c.pick.n - 1) takePick(c, { mode: said.mode, n: c.pick.n + 1 });   // its page does not know yet that this pick was given back: the message begins in the picked mode or not at all
    return rights(c.pick);
  }
  /** The mode a chat has in the Harness (c.mode; undefined: a start that was cut may have changed it; null: a pick failed, nobody knows) is changed by one start or pick at a time. */
  async function changeMode(c, work) {
    while (c.modeChanging) await c.modeChanging.promise;
    const over = c.modeChanging = deferred();
    try { return await work(); } finally { c.modeChanging = null; over.resolve(); }
  }
  /** A plan was written, no reply began, or a start had no session yet: from now on the mode of the chat counts. */
  function usePick(c) {
    const other = () => c.pick && c.mode !== null && rights(c.pick) !== c.mode;
    if (c.modeChanging || other()) void changeMode(c, () => other() && putInForce(c, c.pick)).catch(e => log(`agent · ${c.id}: the picked mode was not set: ${e.message}`));
  }
  /**
   * The person picks a mode for a chat, also before the host knows the chat or its message. A chat has one: c.pick, the word with the greatest
   * number (`n`, the time of the pick), of all pages and messages. It holds for all that begins from now on, and for the reply that runs as soon
   * as the Harness has it. The answer says what the chat has. (A goal of the engine hears it from the chain: onMode.)
   */
  async function setMode(chatId, mode, n = modeNumber(chatId)) {
    allowWork(chatId, false);   // also when the file with the sessions cannot be used: the reply that runs has one (sessionHere)
    const c = chat(chatId), has = more => ({ applied: true, settled: 0, ...more, ...(c.answered = c.pick) });
    if (c.pick?.n >= n) { while (c.modeChanging && !starts(c)) await c.modeChanging.promise; return has(); }
    const before = c.pick?.mode, pick = { mode: mode === 'chat' ? mode : modeOf(mode), n };
    if (pick.mode === 'plan') revokeChatEditGrant(chatId);
    takePick(c, pick);
    const set = changeMode(c, () => putInForce(c, pick).catch(e => {
      // It holds all the same when a call was told so already, or while a message is on its way: that begins in it, or not at all and says why.
      if (c.pick !== pick || c.answered === pick || starts(c) || c.admission) return;
      // The chat goes back to the mode it had, and that is the newest word now, before anybody who waits for the change goes on. `why`: for a page that does not get this answer.
      if (before) takePick(c, { mode: before, n: n + 1, why: e.message });
      throw Object.assign(e, { pick: c.pick });
    }));
    return has(starts(c) ? undefined : await set);   // a start sets it itself; the session gets it at once all the same: a command that ends now begins a turn there
  }
  /** Apply a pick to the turn that runs, or to the idle session. A wider mode answers no question that waits: its card gets a new key, and
   * keeps the fingerprints of its file and arguments. */
  async function putInForce(c, pick) {
    const { turn } = c, runtime = rt, sessionId = sessionHere(c), want = rights(pick);
    // A newer one is there, or it has to wait: there is no session yet, or a plan is being written, which is read-only. What begins next takes it.
    if (c.pick !== pick || !runtime?.hp.running || !sessionId || (starts(c) && c.startAbort.plan) || turn?.planning) return;
    if (turn?.mode === want && c.mode === want) return;
    try {
      await applyMode(runtime, sessionId, want);
      c.mode = want;
      if (turn) turn.mode = want;
      if (!turn || turn.finished || turn.stopping) return;
      turn.projector.policy = MODE_PRESETS[want].approval;
      turn.policyRevision++;
      turn.publishControl({ type: 'agent-mode', mode: want, requestId: turn.requestId });
      let settled = 0;
      if (want === 'plan') {
        turn.approvals.clear();
        const refused = [];
        for (const [key, entry] of pending) {
          if (entry.sessionId !== sessionId && !turn.children.has(entry.sessionId)) continue;
          pending.delete(key);
          refused.push(answerProposal(runtime, entry));
        }
        settled = (await Promise.allSettled(refused)).filter(r => r.status === 'fulfilled').length;
        if (settled !== refused.length) throw new AgentUnavailable('Could not confirm cancellation of the pending action.', 'mode-unavailable');
      } else {
        for (const evidence of turn.approvals.values()) {
          if (evidence.source.record.card !== evidence.tool) continue;
          evidence.revision = turn.policyRevision;
          evidence.key = randomUUID();
          evidence.source.record.card = evidence.tool = { ...evidence.tool, approvalKey: evidence.key };
          turn.publishControl({ type: 'agent-tool', tool: evidence.tool });
        }
      }
      return { settled, waiting: turn.approvals.size };
    } catch (error) {
      // The chat has another Harness or session by now: its next message sets the mode.
      if (runtime !== rt || sessionHere(c) !== sessionId) return;
      // The Harness may have taken the change all the same. Until one works, or the next message, no ended command starts the chat, and no turn goes on in a mode that nobody knows.
      c.mode = null;
      if (turn && c.turn === turn && !turn.finished && !turn.stopping) await stop(c.id, { requestId: turn.requestId });
      throw error;
    }
  }

  /** Answer one pending approval. `decision`: `approve`, `deny`, or `nobody` where no person can answer (task-run.mjs). `forGoals`: the yes is also the right that the card of a goal offered. `allowInChat`: allow file writes/edits in this chat's folder for the rest of this host session (#9656). */
  async function approve({ chatId, callId, decision, requestedAt, requestId, approvalKey, forGoals = false, allowInChat = false }) {
    allowWork(chatId);
    const c = chats.get(chatId), turn = c?.turn, sessionId = sessionMap[chatId]?.sessionId, evidence = turn?.approvals.get(callId);
    if (!evidence || turn.sessionId !== sessionId || (requestId !== undefined && requestId !== turn.requestId)) throw notWaiting();
    if (approvalKey !== evidence.key) throw new AgentUnavailable('This request changed. Review the latest question.', 'approval-gone');
    const { source } = evidence, key = `${source.sessionId}:${source.callId}`;
    // What makes the card ask and what makes it answerable travel on different streams: a fast click can beat the second one.
    // The board (requestedAt) has seen one request, and waits for no other one with the same id.
    let entry = pending.get(key);
    for (let i = 0; requestedAt === undefined && !entry && !turn.finished && !turn.stopping && i < 40; i++) {
      await new Promise(r => setTimeout(r, 50));
      entry = pending.get(key);
    }
    allowWork(chatId);
    if (!entry || c.modeChanging || turn.mode === 'plan' || turn.finished || turn.stopping || chats.get(chatId)?.turn !== turn
      || rt !== turn.runtime || !rt.hp.running || entry.generation !== rt.generation || entry.clientId !== rt.clientId
      || (entry.requestId && entry.requestId !== turn.requestId) || sessionMap[chatId]?.sessionId !== sessionId
      || turn.approvals.get(callId) !== evidence || evidence.eventId !== entry.eventId
      || evidence.revision !== turn.policyRevision || approvalKey !== evidence.key
      || approvalSource(turn, callId)?.record !== source.record || source.record.card !== evidence.tool
      || entry.sessionId !== source.sessionId || entry.callId !== source.callId || entry.tool !== evidence.tool.name
      || (requestedAt !== undefined && requestedAt !== entry.at)) throw notWaiting();
    const changed = decision === 'approve' && (!evidence.version || evidence.signature !== approvalSignature(evidence.tool)
      || evidence.version !== approvalVersion(turn.workspacePath, evidence.tool));
    if (forGoals && decision === 'approve') {
      const { right, name, args } = evidence.tool;
      if (!turn.goalCall || !right) throw notWaiting();
      if (!changed) turn.goalCall('give', { right, name, args });   // in the row before the call is let go
    } else if (allowInChat && decision === 'approve' && !changed && (evidence.tool.name === 'write' || evidence.tool.name === 'edit')) {
      chatEditGrants.set(sessionId, Date.now());
      syncChatGrants();
    } else if (decision !== 'nobody') turn.goalCall?.('here');
    turn.unanswered = 0;
    turn.approvals.delete(callId);
    pending.delete(key);
    if (pending.size === 0 && questions.size === 0) scheduleIdleReap();
    try {
      await answerProposal(rt, entry, changed ? 'cancelled' : decision === 'approve' ? 'allowed-once' : decision === 'nobody' ? 'next' : 'rejected');
    } catch (e) {
      // The answer may have arrived all the same: it is not sent twice, and no tool waits for ever.
      if (c.turn === turn && !turn.finished && !turn.stopping) await stop(chatId, { requestId: turn.requestId });
      throw new AgentUnavailable('Could not confirm your answer. Check the workspace before retrying.', 'approval-gone', e.message);
    }
    if (changed) throw new AgentUnavailable('The file or folder changed. Ask for a fresh edit to review.', 'approval-gone');
    return { ok: true };
  }

  /** What the chat holds now and the model's window, as the context plugin measures them (null when it cannot be read). */
  async function contextOf(runtime, sessionId) {
    try {
      const r = await runLine(runtime, sessionId, '/strata-context');
      if (r?.result?.kind !== 'success') return null;
      const v = JSON.parse(String(r.result.text));
      return Number.isFinite(v.tokens) ? { tokens: Math.round(v.tokens), window: Number(v.window) > 0 ? Math.round(v.window) : 0 } : null;
    } catch { return null; }
  }

  /** The decision of context-fit.mjs for the message that is sent next, or null when the model server cannot count it. */
  async function fitCheck({ runtime, route, sessionId, fresh, carried, message }) {
    const inst = localInstances().find(i => i.id === route.instanceId);
    if (!inst || !(route.contextWindow > 0)) return null;
    if (carried.length < COUNT_ABOVE_CHARS) return null;
    const count = text => countTokens({ baseUrl: inst.baseUrl, key: inst.key, model: inst.modelId, text });
    let tokens = await count(carried);
    if (tokens == null) return null;
    const now = fresh ? null : await contextOf(runtime, sessionId), window = now?.window || route.contextWindow, pressure = now?.tokens ?? 0;
    // Where the Harness starts summarising by itself on this window (profile.mjs: the reply keeps its room, then the headroom).
    const threshold = compactionThreshold(window, localOutputBudget(window));
    let verdict = decideFit({ window, pressure, messageTokens: tokens, threshold });
    // The earlier conversation carried into a fresh session is what pushed it over: send the message alone instead.
    if (verdict.action === 'too-large' && carried !== message) {
      const alone = await count(message);
      if (alone != null) return { ...decideFit({ window, pressure, messageTokens: alone, threshold }), tokens: alone, window, pressure, dropHistory: true };
    }
    return { ...verdict, tokens, window };
  }

  /**
   * Summarise the older part of a chat with the Harness's /compact. Never throws. ok: true with the figures before and after;
   * ok: false with the reason (nothing, busy, failed).
   */
  async function compactChat(runtime, sessionId, signal) {
    const before = await contextOf(runtime, sessionId), not = reason => ({ ok: false, reason, before });
    let result;
    try { signal.throwIfAborted(); result = (await runLine(runtime, sessionId, '/compact', { signal }))?.result; }
    catch (e) { return not(/not.found|no such/i.test(String(e.message)) ? 'nothing' : 'failed'); }
    const text = String(result?.text ?? '');
    log('agent · compact: ' + (result?.kind ?? 'none') + ' ' + text.slice(0, 140));
    if (result?.kind === 'success') return /^Compacted/i.test(text) ? { ok: true, before, after: await contextOf(runtime, sessionId) } : not('nothing');
    if (/active compaction|not idle/i.test(text)) return not('busy');
    // A chat with little beyond its first prompt cannot get smaller: that is nothing to summarise, not a failure.
    const little = before?.window > 0 && before.tokens - BASE_TOKENS < before.window * 0.25;
    return not(little && /useful summary|not smaller/i.test(text) ? 'nothing' : 'failed');
  }

  /** The line in the chat that says why the context meter fell. */
  function summarizedNote(before, after, window = 0) {
    const w = after?.window || before?.window || window, pct = v => Math.max(0, Math.min(100, Math.round(100 * v.tokens / w)));
    const [template, values] = w > 0 && before && after ? [FIT_TEXT.summarized, [pct(before), pct(after)]] : [FIT_TEXT.summarizedShort, []];
    return { type: 'delta', own: true, text: '\n\n' + fill(template, values) + '\n\n', key: template, values, noteReason: 'compacted' };
  }

  /** "/compact": summarise the older messages of this chat now, and say in plain words what happened. */
  async function compactCommand(options) {
    const { chatId, choice, signal } = options;
    allowWork(chatId);
    const c = chat(chatId);
    const say = (template, values = [], compacted = false) => tellOnce(options, 'compact', { text: fill(template, values), key: template, values }, compacted);
    if (c.turn || c.starting) return say(FIT_TEXT.compactBusy);
    const known = sessionMap[chatId]?.sessionId;
    if (!known) return say(FIT_TEXT.noChatYet);
    const serves = serve(c, choice), over = c.compact = Object.assign(deferred(), { requestId: options.requestId, abort: new AbortController() }), stopped = AbortSignal.any([over.abort.signal, ...(signal ? [signal] : [])]);
    const end = () => { serves(); c.compact = null; over.resolve(); };
    let runtime, done;
    try { ({ rt: runtime } = await ensureRuntime(choice, stopped)); } catch { end(); return say(FIT_TEXT.compactFailed); }
    // The Harness runs /compact as turn events. The watch for a turn that the agent begins by itself would follow them: it is closed until they are over.
    const watched = !!c.wake;
    c.wake?.close(); c.wake = null;
    c.holding = true;   // a restart of the Harness waits until the summary is done (busyChats)
    try { done = await compactChat(runtime, known, stopped); }
    finally { end(); c.holding = false; notifyIdle(); if (watched && !c.turn && !c.starting && rt === runtime && !c.wake) armWake(c, runtime, known); }
    if (done.ok) { const { key, values } = summarizedNote(done.before, done.after); return say(key, values, true); }
    if (done.reason !== 'nothing') return say(done.reason === 'busy' ? FIT_TEXT.compactBusy : FIT_TEXT.compactFailed);
    const { tokens, window } = done.before ?? {}, pct = window > 0 ? Math.round(100 * tokens / window) : 0;
    return pct >= 60 ? say(FIT_TEXT.nothingFull, [pct]) : say(FIT_TEXT.nothingToSummarize);
  }

  /** Take the person's messages that still wait out of the Harness's inbox: a cancel keeps them, and they would run later. -> the request ids of those that are out. `idOf`: other messages than the person's. */
  async function dropWaiting(runtime, turn, wanted = () => true, idOf = m => (m?.source?.kind === 'user' ? m.source.rpcId : null)) {
    const gone = new Set();
    try {
      const box = (await boundedRpc(runtime, 'session/projections', { request: { sessionId: turn.sessionId, keys: ['inbox'] } }))?.values?.inbox ?? {};
      for (const m of [...(box['next-step'] ?? []), ...(box['next-turn'] ?? [])]) {
        const id = idOf(m); if (!id || !wanted(id)) continue;
        await boundedRpc(runtime, 'session/updateQueue', { request: { sessionId: turn.sessionId, itemId: m.id, action: { kind: 'remove' } } }).then(() => gone.add(id), () => {});
      }
    } catch (e) { log(`agent · waiting messages: ${e.message}`); }
    return gone;
  }
  /** The same for the helpers of a chat: one that is continued later would read them. */
  const dropHelpers = (runtime, c) => Promise.all([...(c.turn?.children.values() ?? []), ...activeIdleHelpers(c)].map(h => dropWaiting(runtime, { sessionId: h.id })));

  const killJob = (runtime, sessionId, jobId) => boundedRpc(runtime, 'job/kill', { request: { sessionId, jobId } });
  /** End what this turn left running, and wait a moment for that. */
  async function endCommands(runtime, turn) {
    const left = () => [...turn.jobs.values()].filter(j => j.left);
    for (const j of left()) void killJob(runtime, turn.sessionId, j.id).catch(() => { turn.jobs.delete(j.id); });
    for (let i = 0; i < 100 && left().length && !turn.finished; i++) await new Promise(r => setTimeout(r, 50));
  }

  /** Stop one chat's turn. Resolves only once the turn has ended (or the wait is over): the Harness acknowledges a cancel as admitted, not as done. */
  async function stop(chatId, { waitMs = 20_000, requestId } = {}) {
    const c = chats.get(chatId), turn = c?.turn, t0 = Date.now(), before = { stopped: true, ended: 'cancelled-before-start', ms: 0 };
    if (!turn && c?.admission && !c.compact && (requestId === undefined || requestId === c.admission.requestId)) {
      c.admission.finishCommand('cancelled'); await hush(c, true);
      return before;
    }
    if (requestId !== undefined && requestId !== (turn?.requestId ?? c?.startRequestId ?? c?.compact?.requestId)) {
      // Stop came before its message (the host still asks whether the model reads pictures): the id is used up, so the message is refused.
      const over = c?.last?.requestId === requestId && c.last;
      let holds = !!over || c?.asked === requestId;
      if (!holds) try { const first = receipts.reserve(chatId, requestId); holds = !!first; first?.finishCommand('cancelled'); } catch { holds = true; /* no message is accepted either */ }
      // Else it is a late call for an older reply: what the person has sent since goes on.
      if (c && holds) {
        if (turn ? turn.adopted : c.starting && !c.startRequestId) await stop(chatId, { waitMs });   // what the agent has just begun by itself ends too
        else if (!turn && !c.starting) await hush(c, true);
        if (rt && over) await Promise.allSettled(over.own.map(id => killJob(rt, over.sessionId, id)));
      }
      return { stopped: false, reason: 'turn changed' };
    }
    if (!turn && c?.starting) {
      const over = [c.startFinished.promise, hush(c, true)];
      if (c.changing && sessionMap[chatId]?.sessionId) retireSession(c, sessionMap[chatId].sessionId);
      c.startAbort.abort();
      await Promise.all(over);
      return before;
    }
    if (!turn && c?.compact) {
      const { promise, abort } = c.compact; abort.abort();
      await Promise.all([promise, hush(c, true)]);
      return { stopped: true, ended: 'aborted', ms: Date.now() - t0 };
    }
    if (!turn || !rt) return { stopped: false, reason: 'no active turn' };
    turn.stopping = true;   // also while its end is still put together
    const early = !turn.prompted && !turn.adopted && !turn.finished;
    if (!turn.stallNote) hush(c, early);
    cutOff(c, turn);
    if (!turn.stopDeadline && !turn.finished) {
      if (early) {
        turn.stopBeforePrompt = true;
        await turn.finish(null);
      } else {
        const runtime = rt;
        const cancel = () => boundedRpc(runtime, 'session/cancel', { request: { sessionId: turn.sessionId } })
          .then(() => { turn.cancelConfirmed = true; turn.pendingSteers.clear(); }).catch(() => {});
        turn.stopDeadline = after(waitMs, () => {
          retireSession(c, turn.sessionId);
          void cancel();
          void turn.finish('The assistant did not confirm that it stopped. Your partial answer is kept. You can send another message.');
        });
        void (async () => {
          await turn.goalStarts?.promise;
          const pauseSignal = AbortSignal.timeout(Math.min(waitMs, controlRpcMs, 3000));
          await beforeAbort(() => pauseGoal(runtime, turn.sessionId, turn.finished ? null : chatId, pauseSignal), pauseSignal).catch(() => {});
          if (turn.finished) return;
          await Promise.all(c.helperAdmissions ?? []);
          const helpers = () => [...turn.children.values()].filter(h => !h.done);
          await Promise.allSettled([...helpers().map(h => twice(() => turn.stopChild(h))),
            ...activeIdleHelpers(c).map(h => twice(() => interruptChild(runtime, h.parentSessionId, h.id)))]);
          await dropHelpers(runtime, c);
          // A simultaneous send must reach the inbox before Stop clears it.
          await Promise.allSettled(turn.steerAdmissions);
          if (turn.finished) return;
          const own = (await dropWaiting(runtime, turn)).has(turn.requestId);   // this turn's own prompt never ran
          // Only the person's Stop ends them: a guard or a silent model must not kill a training run.
          if (!turn.guard && !turn.stallNote && !updatePaused) await endCommands(runtime, turn);
          if (turn.finished) return;
          await cancel();
          if (own && !turn.live && !turn.finished) { turn.endObserved = true; void turn.finish(null); return; }
          if (!turn.finished && !turn.parentOpen && !turn.pendingSteers.size && turn.live && turn.atRest() && !helpers().length) {
            clearTimeout(turn.settleTimer);
            // A helper that shows up in this moment ends first. A round that does takes this timer away (watchParent).
            turn.settleTimer = after(300, () => { if (!helpers().length) void turn.finish(null); });
          }
        })().catch(e => log(`agent · stop: ${e.message}`));
      }
    }
    const started = c.startFinished?.promise, result = await turn.ended.promise;
    await started;
    if (result.failure) return { stopped: false, ended: 'unconfirmed', reason: result.failure, ms: Date.now() - t0 };
    return { stopped: true, ended: result.reason?.kind ?? 'unknown', ms: Date.now() - t0 };
  }

  /** The turn running for a chat now, for a page that has just loaded; null when none. */
  function turnOf(chatId) {
    const c = chats.get(chatId), t = c?.turn;
    if (!t && c?.admission?.probing) {
      return { chatId, requestId: c.admission.requestId, attached: !c.admission.signal?.aborted, starting: true, stopping: false, state: 'reserved', pending: [] };
    }
    if (!t && c?.starting && c.startRequestId && c.attachReady) {
      const stopping = c.startAbort.signal.aborted;
      return { chatId, requestId: c.startRequestId, attached: c.startAttached(), starting: true, stopping, state: stopping ? 'stopping' : 'reserved', pending: [] };
    }
    if (!t || t.finished) return null;
    const pending = pendingFor(chatId), state = t.stopping ? 'stopping' : pending.length ? 'awaiting-approval'
      : t.live ? 'running' : t.promptedAt ? 'accepted' : t.prompted ? 'submitted' : 'reserved';
    return { chatId, sessionId: t.sessionId, requestId: t.requestId, attached: t.isAttached(), mode: t.mode, stopping: !!t.stopping, wake: t.wake, state, pending };
  }
  /** Replies that the agent began by itself and that ended with no page there, or only one that has not come back: [{ chatId, requestId }]. */
  const wokenTurns = () => [...chats.values()].filter(c => !c.turn).flatMap(c => (c.woken ?? []).filter(w => !(w.taken ||= w.away.some(page => !page.away()))).map(w => ({ chatId: c.id, requestId: w.requestId })));
  /** Every chat with a turn running. */
  const runningTurns = () => [...chats.keys()].map(turnOf).filter(Boolean).map(t => ({ ...t, chatId: shown(t.chatId) }));

  /**
   * The call of a tool server can be faster than its event: wait a moment for that. Another chat or a later turn can have the same id: session and
   * sequence must fit too.
   */
  async function claimTool(origin, name) {
    const { sessionId, callId, seq } = origin ?? {};
    if (!sessionId || !callId || !Number.isSafeInteger(seq)) return null;
    for (let attempt = 0; attempt < 40; attempt++) {
      for (const [chatId, { turn }] of chats) {
        if (!turn || turn.stopping || turn.finished) continue;
        const child = turn.children.get(sessionId), projector = turn.sessionId === sessionId ? turn.projector : child && !child.done ? child.cp : null;
        if (!projector) continue;
        const entry = projector.tools.get(callId);
        if (!entry || entry.seq < seq || entry.card.state === 'proposed') break;
        if (entry.seq !== seq || entry.claimed || entry.card.name !== name || entry.card.state !== 'running') return null;
        // Consume only the arguments of the exact tool event, never a second copy supplied by the MCP transport.
        // Manual mode requires explicit card approval; Auto (bypass) mode permits workspace memory mutations (#12384, #12749).
        const mutatesMemory = name === 'mcp__strata-memory__memory_remember' || name === 'mcp__strata-memory__memory_forget';
        if (mutatesMemory && !entry.card.approved && turn.mode !== 'bypass') break;
        entry.claimed = true;
        return {
          ...(mutatesMemory ? { memoryArgs: entry.card.args ?? {} } : {}),
          sessionId: chatId, agentSession: sessionId, main: turn.sessionId === sessionId, workspacePath: turn.workspacePath, mode: turn.mode, history: turn.history,
          vision: turn.route.kind === 'local' && !!turn.route.vision,
        };
      }
      await new Promise(resolve => setTimeout(resolve, 25));
    }
    return null;
  }
  /**
   * A page takes a turn over. A running one: the catch-up, then the live frames until it ends or the page leaves. One that ended with no page
   * there (`requestId` names it): its text, cards and closing frame, once. null: there is nothing to take over.
   */
  function attach({ chatId, requestId = null, onFrame, signal }) {
    const c = chats.get(chatId), turn = c?.turn, onceMore = () => (signal?.aborted ? undefined : attach({ chatId, requestId, onFrame, signal })?.ended);
    const startup = c?.admission?.requestId === requestId ? c.admission.ready : c?.startRequestId === requestId ? c.attachReady : null;
    if (!turn && requestId && startup) {
      // A page that loads again while the assistant starts can come before the session is there.
      const ended = startup.promise.then(ready => {
        if (ready || signal?.aborted) return onceMore();
        onFrame(receipts.receipt(chatId, requestId)?.state === 'cancelled' ? { type: 'done', requestId, finishReason: 'aborted', cancelled: true, usageSource: 'unavailable' }
          : { type: 'error', requestId, code: 'agent-start-interrupted', message: 'The assistant stopped before it could start this request.' });
      });
      return { live: true, ended };
    }
    if (turn?.finished && turn.requestId === requestId) return { live: true, ended: turn.ended.promise.then(onceMore) };   // its last frame can be some hundred ms away
    if (turn && !turn.finished && turn.reattach) {
      if (requestId && turn.requestId !== requestId) return null;
      turn.reattach({ onFrame, signal });
      return { ended: turn.ended.promise.then(() => undefined), live: true };
    }
    const last = requestId ? [c?.last, ...(c?.woken ?? [])].find(l => l && l.requestId === requestId && !l.evicted && !l.replayed) : null;
    if (!last) return null;
    last.taken = true;
    last.replayed = true;
    for (const page of last.away) page.taken();
    if (c.woken) c.woken = c.woken.filter(w => !w.taken);
    onFrame({ type: 'start', model: last.model, contextMax: last.contextMax, demo: false, remoteModel: last.remoteModel, agent: true, mode: last.mode, sessionId: last.sessionId, requestId: last.requestId, skills: [], resumed: true });
    onFrame({ type: 'resync', replace: last.replace, deliverables: last.files, content: last.content, said: last.said, reasoning: last.reasoning, ...(last.boundaries.length ? { followUps: last.boundaries } : {}) });
    for (const frame of last.contextNotes) onFrame(frame);
    for (const message of last.followUps) onFrame({ type: 'agent-follow-up', message });
    for (const card of last.cards) onFrame({ type: 'agent-tool', tool: card });
    for (const agent of last.agents) onFrame({ type: 'agent', agent });
    for (const frame of last.closingNotes) onFrame(frame);
    const messages = last.goal && !turn ? releaseQueue(chatId) : [];   // behind a goal of the engine: index.mjs
    if (messages.length) onFrame({ type: 'queued-release', messages, queue: queueView(chatId) });
    if (last.terminal) onFrame(last.terminal);
    if (!c.turn) { evictLastPayload(last); lastLru.delete(chatId); }
    return { ended: Promise.resolve(), live: false };
  }
  /**
   * Does a goal have to stand back now? 'stop': a chat needs another Harness (its settings changed), which begins only when nothing runs. 'wait': the model
   * has one slot, and a request of a chat is under way or comes soon. A chat that waits for the person, or for a long command, holds no goal up.
   */
  function goesFirst(choice) {
    if (idleWaiters.size) return 'stop';
    const id = choice?.connectionId ? null : choice?.instanceId ?? defaultLocalId(); if (!id || localInstances().find(i => i.id === id)?.slots > 1) return null;
    const helper = h => !h.done && h.asking && rt?.profile.routes.find(r => r.kind === 'local' && r.route === h.provider)?.instanceId === id;
    const talks = ({ id: chatId, turn: t, starting }) => (!t ? starting : !t.finished && ([...t.children.values()].some(helper) || t.route?.instanceId === id
      && (t.asking || t.compacting || Date.now() - t.lastActivity < 60_000 && !pendingFor(chatId).length && ![...questions.values()].some(q => q.chatId === chatId))));
    return [...chats.values()].some(c => !c.id.includes(':') && talks(c)) ? 'wait' : null;
  }
  function pendingFor(chatId) {
    const sessionId = sessionMap[chatId]?.sessionId, turn = chats.get(chatId)?.turn;
    return [...pending.values()].filter(p => p.sessionId === sessionId || turn?.children.has(p.sessionId))
      .map(p => {
        const callId = p.sessionId === sessionId ? p.callId : `${p.sessionId}:${p.callId}`;
        return { callId, tool: p.tool, reason: p.reason, at: p.at, approvalKey: turn?.approvals.get(callId)?.key };
      });
  }

  /** For the task board: every chat with an approval waiting, its folder and what waits. */
  function pendingAll() {
    if (!pending.size) return [];
    return Object.keys(sessionMap).map(chatId => ({ chatId: shown(chatId), folder: sessionMap[chatId]?.cwd ?? null, pending: pendingFor(chatId) })).filter(c => c.pending.length);
  }

  // One preparation in the life of a host: the windows and the installer share its result, also that of a stop that was not confirmed.
  function prepareForUpdate() {
    if (preparation) return preparation.then(report => {
      if (!existsSync(report.checkpoint)) throw new Error('The saved update checkpoint is missing.');
      return report;
    });
    updatePaused = true;
    preparation = checkpointAndStop();
    return preparation;
  }

  /**
   * The update installed no new app (only Control, or it failed): the agent works again. Undoes the pause, the cached preparation and the marker by
   * which the Harness refuses its tools. The checkpoint stays, stopped chats stay stopped. Never call it after the installer took over.
   */
  async function resumeAfterUpdate() {
    if (!updatePaused && !preparation) return { resumed: false };
    // A preparation still stopping helpers settles first, so it cannot set the marker again after this clears it.
    try { await preparation; } catch { /* a stop that was never confirmed ends here too */ }
    updatePaused = false;
    preparation = undefined;
    try { removeRecordFile(pauseMarker); } catch (e) { log(`agent · the update pause marker could not be removed: ${e?.message ?? e}`); }
    // A turn that ended in the pause settles now (armSettle did nothing then).
    for (const c of chats.values()) if (c.turn && !c.turn.finished && !c.turn.parentOpen) c.turn.rearm?.();
    log('agent · work resumed: the update did not restart Strata');
    return { resumed: true };
  }

  async function checkpointAndStop() {
    mkdirSync(checkpointDir, { recursive: true, mode: 0o700 });
    writeFileSync(pauseMarker, '', { mode: 0o600 });
    const targets = [...chats.values()];
    for (const c of targets) if (c.admission?.probing) c.admission.finishCommand('cancelled');
    for (const c of targets) if (c.compact) await stop(c.id);
    // Nothing new comes in (updatePaused). What is on its way to a helper arrives first, so that the checkpoint knows it.
    await Promise.all(targets.flatMap(c => [...(c.helperAdmissions ?? [])]));
    const turns = targets.map(c => ({ c, turn: c.turn, starting: c.starting, idle: activeIdleHelpers(c) }));
    const snapshot = () => turns.map(({ c, turn }) => ({
      chatId: c.id, sessionId: sessionMap[c.id]?.sessionId, cwd: c.wakeOptions?.workspacePath ?? sessionMap[c.id]?.cwd,
      plan: plans.get(c.id), queue: queueView(c.id), parent: turn?.updateSnapshot() ?? c.last ?? null
    }));
    const before = structuredClone(snapshot());
    const folders = [...new Set(before.map(s => s.cwd).filter(Boolean))];
    const receipts = [], gitState = () => Promise.all(folders.map(workspaceState));
    /** Everything is tried; what failed is said together. */
    const all = async work => { const failed = (await Promise.allSettled(work)).filter(r => r.status === 'rejected'); if (failed.length) throw new Error(failed.map(r => r.reason.message).join(', ')); };
    const until = async (check, ms, reason) => {
      const end = Date.now() + ms;
      while (!check()) {
        if (Date.now() >= end) throw new Error(reason);
        await new Promise(resolve => setTimeout(resolve, 25));
      }
    };
    try {
      await saveCheckpoint(checkpointDir, 'before', { at: new Date().toISOString(), chats: before, workspaces: await gitState() });
      // Helpers that ended meanwhile stand in the receipt too, with their own end.
      const acknowledged = new Set();
      for (;;) {
        const helpers = turns.flatMap(({ c, turn, idle }) => [
          ...[...(turn?.children.values() ?? [])].map(child => ({ c, turn, child })),
          ...idle.map(child => ({ c, child })),
        ]).filter(({ child }) => !acknowledged.has(child));
        if (!helpers.length) break;
        await all(helpers.map(async ({ c, turn, child }) => {
          const receipt = { chatId: c.id, helperId: child.id, confirmed: false };
          receipts.push(receipt);
          if (!child.done) await beforeAbort(() => turn ? turn.stopChild(child) : interruptChild(rt, child.parentSessionId, child.id), AbortSignal.timeout(helperStopMs));
          await until(() => child.confirmedEnd, helperStopMs, 'Helper did not confirm its stop: ' + child.id);
          receipt.confirmed = true;
          acknowledged.add(child);
        }));
      }
      await all(turns.map(async ({ c, turn, starting: wasStarting }) => {
        if (!turn && !wasStarting) return;
        const receipt = { chatId: c.id, confirmed: false };
        receipts.push(receipt);
        if (c.turn || c.starting) {
          const result = await beforeAbort(() => stop(c.id), AbortSignal.timeout(25_000));
          if (!result.stopped) throw new Error(result.reason ?? 'Parent did not confirm its stop: ' + c.id);
          if (turn?.prompted && !turn.cancelConfirmed && !turn.endObserved) throw new Error('Parent did not acknowledge cancellation: ' + c.id);
          receipt.ended = result.ended;
        }
        receipt.confirmed = true;
      }));
      if (starting) await beforeAbort(() => starting.catch(() => {}), AbortSignal.timeout(startTimeoutMs));   // a start that was stopped above is no fault
      await until(() => targets.every(c => !c.starting && !busy(c)), controlRpcMs, 'An agent session is still busy.');
      for (const { turn } of turns) {
        if (turn && [...turn.children.values()].some(child => !acknowledged.has(child) || !child.confirmedEnd)) throw new Error('A helper has no confirmed end event.');
      }
      const harness = rt?.hp;
      await closeRuntime();
      // The record of an app that was killed is cleared, as the next start would do it: only a Harness of ours that is really still there refuses the update.
      const stale = harness?.running ? { live: true } : await settleStaleAgent(join(root, 'harness.pid'));
      if (stale.live || existsSync(join(root, 'harness.pid'))) throw new Error('The Harness process has no confirmed exit.');
      if (stale.pid) log(`agent · stopped a leftover Harness process (pid ${stale.pid}) before the update`);
      const checkpoint = await saveCheckpoint(checkpointDir, 'ready', { at: new Date().toISOString(), chats: snapshot(), workspaces: await gitState(), receipts });
      await removeOldCheckpoints(root, checkpointDir);
      return { checkpoint, receipts };
    } catch (error) {
      const report = await saveCheckpoint(checkpointDir, 'incomplete', { receipts, error: error.message, chats: snapshot() });
      throw new Error(error.message + ' · ' + report);
    }
  }

  async function archiveSession(chatId, paused, rpc) {
    ownership.ready();
    const id = sessionMap[chatId]?.sessionId;
    if (!id) return true;
    // `rpc`: the Harness is just starting for a request that waits in ensureRuntime. No turn runs on it yet.
    if (!rpc && (isRunning(chatId) || pendingFor(chatId).length)) throw new AgentUnavailable('Stop this chat first.', 'turn-active');
    if (!rpc && !rt?.hp.running) return false;
    const runtime = rt, c = chats.get(chatId);
    await setArchived(rpc ?? ((name, args) => boundedRpc(runtime, name, args)), id, paused);
    if (paused && c) {
      // An Undo at once must not meet the end of a command, which would start a reply. A command has 3 seconds to end.
      for (const end = Date.now() + 5000; Date.now() < end && (c.wake && c.wake.jobs !== 0 || c.resting);) await sleep(50);
      for (const job of c.cards?.keys() ?? []) endCard(c, job, jobEnd({ status: 'killed' }));   // for a watch that was lost: the archive ended them
    }
    return true;
  }

  /** Work on the files of the Harness while none runs; new starts wait until it is done. No chat is stopped for it. `stop` false: an idle Harness is left running too. */
  async function whenOffline(work, stop = true) {
    if (maintenance || starting || preparation || (rt && !(stop && canReapRuntime()))) return false;
    maintenance = (async () => {
      const runtime = rt;
      if (runtime) {
        await closeRuntime();
        if (runtime.hp.running) return false;
      }
      if (!confirmedOffline(join(root, 'harness.pid'))) return false;
      await work();
      return true;
    })();
    try { return await maintenance; } finally { maintenance = null; }
  }

  /** `last`: the app ends, so no waiting chat may start a new Harness after this. */
  async function closeRuntime(last = false) {
    closing ||= last;
    // A start that Stop cancelled may still be under way: its process must not live longer than this bridge.
    if (!rt && starting) await starting.catch(() => {});
    clearIdleReap();
    for (const c of chats.values()) { c.wake?.close(); c.wake = null; }
    // Stop was pressed just before: what it takes away would be read after the next start.
    const taken = last && rt ? [...chats.values()].filter(({ turn: t }) => t?.stopDeadline && !t.finished && !t.cancelConfirmed) : [];
    const takeAway = async c => { await Promise.allSettled([...c.turn.steerAdmissions, ...(c.helperAdmissions ?? [])]); await Promise.all([dropWaiting(rt, c.turn), dropHelpers(rt, c)]); };
    if (taken.length) await beforeAbort(() => Promise.all(taken.map(takeAway)), AbortSignal.timeout(2000)).catch(() => {});
    const r = rt; rt = null;
    if (r) { r.events?.close(); r.gw.close(); await r.hp.stop(); }
  }

  async function close() {
    chatEditGrants.clear();
    try { rmSync(chatGrantsPath, { force: true }); } catch { /* best effort */ }
    try { await closeRuntime(true); } finally { ownership.close(); receipts.close(); }
  }

  function isRunning(chatId) {
    const c = chats.get(chatId);
    return !!(c && (c.admission || c.starting || busy(c)));
  }
  /** The mode of every chat, for a page that was away. */
  const chatModes = () => [...ownership.picks].map(([chatId, pick]) => ({ chatId, ...pick }));
  function detachChat(chatId) {
    const c = chats.get(chatId);
    if (c) {
      c.wakeOptions = null;
      c.wake?.close();
      for (const helper of c.idleHelpers?.values() ?? []) helper.close();
      for (const payload of [c.last, ...(c.woken ?? [])]) evictLastPayload(payload);
    }
    lastLru.delete(chatId);
    queues.delete(chatId);
    chats.delete(chatId);
    scheduleIdleReap();
  }

  /** Detach only. Scheduled tasks and trials have no reusable conversation. */
  function forget(chatId) {
    if (isRunning(chatId) || !ownership.health().ok) return false;
    // The logs keep their owner until the clean-up has removed them (chat-lifecycle.mjs, sweepRuns).
    // A file that cannot be written now never takes the result of a finished run away: the next start, or the end of its next run, cleans up.
    const run = /^(task|timeskip|ts):/.test(chatId);
    try { ownership.retire(chatId); if (run) receipts.purge(chatId); } catch (e) { log(`agent · could not clean up after ${chatId}: ${e.message}`); }
    if (run) lifecycle()?.runEnded?.();
    detachChat(chatId);
    return true;
  }

  /** Only the purge worker may release an exact, inactive ownership set. */
  function releaseSessions(chatId, ids, part = false) {
    if (isRunning(chatId) || pendingFor(chatId).length) return false;
    const owned = ownership.owned(chatId);
    if (ids.some(id => !owned.includes(id))) return false;
    if (part || ids.length < owned.length) return ownership.release(chatId, ids, part);   // the other logs of a run wait: its plan goes with the last one
    plans.clear(chatId); tellGoal(chatId, null); keepProof(chatId, null);
    if (!ownership.release(chatId, ids)) return false;
    detachChat(chatId);
    return true;
  }

  function helperState(chatId, helperId) {
    const c = chats.get(chatId);
    return c?.turn?.children.get(helperId)?.cp.agent()
      ?? c?.idleHelpers?.get(helperId)?.cp.agent()
      ?? c?.last?.agents.find(a => a.id === helperId)
      ?? null;
  }

  async function cancelMcpTask({ chatId, callId, taskId }) {
    if (taskId) {
      const res = await mcpTasks.cancelTask(taskId);
      if (res.ok) return res;
    }
    const c = chats.get(chatId);
    const turn = c?.turn;
    if (turn && !turn.finished && rt?.hp.running && turn.sessionId) {
      // Fall back to signalling cancellation on the active tool/session if the task lives inside the Harness MCP client.
      try {
        await boundedRpc(rt, 'session/cancel', { sessionId: turn.sessionId, ...(callId ? { callId } : {}), ...(taskId ? { taskId } : {}) });
        return { ok: true, taskId: taskId ?? null, callId: callId ?? null };
      } catch { /* fall through */ }
    }
    return { ok: false, reason: 'not-found' };
  }

  return {
    whenOffline, archiveSession, closeRuntime, releaseSessions, ownedSessions: ownership.owned, sessionOwner: ownership.owner, sessionInventory: ownership.inventory, sessionHealth: ownership.health,
    reserveRequest, purgeReceipts: receipts.purge, requestReceipt: receipts.receipt, prepareForUpdate, resumeAfterUpdate, compactCommand, messageHelper, stopHelper, helperState, answerQuestion: via(answerQuestion), goalState, goalControl, goalOutcome, endGoal, goesFirst, clean, oldGoals: () => [...goals.plans.keys()].map(chat => ({ chat, folder: sessionMap[chat]?.cwd ?? null })), harnessDir, toolServerFaults, status, turnOf, runningTurns, wokenTurns, attach: via(attach), cardEnds, runTurn, goalCommand, planCommand, researchCommand, llmTarget, noteToolMarker, noteModelBytes, setPlanBriefing, resetSession, reopenPlan, skipStep, planGoal, planControl, planState, steerMessage: via(steerMessage), queueMessage: via(queueMessage), cancelQueued: via(cancelQueued), takeQueue: (id, o) => takeQueue(at(id), o), keepQueue: (id, list) => { const had = queues.get(id) ?? []; queues.set(id, [...list.filter(m => !had.some(x => x.id === m.id)), ...had]); holdNarrow(id, ownership.picks.get(id)); onQueue(id, queueView(id)); }, holdQueue, forget, approve: via(approve), cancelMcpTask, mcpTasks, setMode, sayMode, modeNumber, chatModes, stop: (id, o = {}) => { const to = at(id, o.requestId), c = chats.get(to); if (c?.turn || c?.starting) c.goalCall?.('stop'); return stop(to, o); }, pendingFor: id => [id, ...goalChats(id).map(c => c.id)].flatMap(pendingFor), pendingAll, claimTool, close, sessionOf: chatId => sessionMap[chatId]?.sessionId ?? null, chatIdOfSession: chatOfSession, workingFolder: chatId => sessionMap[chatId]?.cwd ?? null, goalFolder: (id, requestId) => { const t = chats.get(at(id, requestId))?.turn; return t?.goalCall ? t.workspacePath : null; }, isRunning: id => isRunning(id) || goalChats(id).some(c => isRunning(c.id)), isTalking: isRunning, _debug: () => ({ rt, sessionMap, chats }),
  };
}

/** Sentences of the app in the chat, never taken for words of the assistant. */
const ownWords = (lines, how) => ({ type: 'delta', own: true, ...says(lines, how) });
const pageKey = url => { try { const u = new URL(url); for (const name of [...u.searchParams.keys()]) if (/^utm_|clid$/.test(name)) u.searchParams.delete(name); return u.host.replace(/^www\./, '') + u.pathname.replace(/\/$/, '') + u.search; } catch { return url; } };

const leftOut = p => `Only the first ${p.steps.length} of ${p.steps.length + p.left} points are in this plan. Start the others as a goal of their own.`;
const UNCHECKED = 'Reported done. No tool ran, so nothing was checked.';
const UNRUN = 'Reported done. The check could not run in this mode, so nothing was checked.';
const UNSEARCHED = 'Reported done. The web search was refused, so nothing was checked.';
const LIST_GONE = 'The list of this goal is no longer there, so I cannot tell which steps are left. Type /goal clear, then /goal followed by what is still to do.';
const PLAN_WAITS = 'The plan cannot be saved right now. Trying again…';
const PLAN_STOPPED = 'The plan stopped, because it could not be saved. Another program may be using its file, or the disk is full. Type /goal resume to go on.';
const GOAL_COMPLETE = 'This goal is over. Start a new one with /goal and what you want done.';
const RULES_CUT = 'Your own rules are too long for this model. It reads the first {0} of {1} characters and is told where the rest stands.';
const PROJECT_RULES_CUT = 'The rules in {0} are too long for this model. It reads the first {1} of {2} characters and is told where the rest stands.';
const JOB_WAIT = 'Waiting until a background command has ended (at most 2 minutes)';
/** Why a goal paused after its replies were cut again and again. */
const cutWhy = ({ calls }) => { const file = String(calls.find(x => x.target)?.target ?? '').split(/[\\/]/).filter(Boolean).at(-1); return file ? keyed('its replies kept reaching the length limit while writing {0}, so that write did not happen', file) : keyed('its replies kept reaching the length limit'); };
/** The round ended before any request: the file with the person's rules could not be read (plugins/strata-rules.mjs). */
const RULES_HELD = /Another program is using the file with your rules/;
/** A goal that paused because the model server gave nothing but errors: one sentence, and the server's raw text as a detail. Null when the failure has a sentence of its own. */
export function goalRefusal(ended) {
  const error = ended?.kind === 'error' ? ended.error : null, said = error && serverWords(error);
  if (!said) return null;
  const [key, ...values] = /^(?:ENOSPC|EDQUOT|EFBIG): /.test(error.message) ? ['The disk is full, so I paused the goal. Make some room. Type /goal resume to go on.']
    : RULES_HELD.test(said) ? ['Another program is using the file with your rules, so I paused the goal. Type /goal resume to go on.']
    : error.code === 'EMPTY_RESPONSE' ? ['The model sent empty replies, so I paused the goal. Type /goal resume to go on.']
    : ['The model server gave an error, so I paused the goal. It said: “{0}”. Type /goal resume to go on.', said];
  return { message: fill(key, values), key, values, details: String(error.message ?? '') };
}
/** The end of a goal that the model calls complete: what the app saw of it, and why nothing was checked. */
function goalClaim(proof, step) {
  const why = proof?.tried ? null : step.open ? step.why : step.unrun ? keyed('The check could not run in this mode.') : null;
  return [...(proof ?? new GoalProof()).said, ...(why ? [why] : [])];
}
/** Keep the sentence with its key, and give its words. */
const tell = (said, l) => { said.push(l); return l.text; };
/** A goal that stopped by itself, in words: a sentence of the app, or what the model or the Harness gave as the reason. */
function blocker(reason) {
  if (reason?.code === 'round-limit') return keyed('it worked for the most steps it was allowed. Type /goal resume to go on.');
  return reason?.message ? { text: String(reason.message) } : keyed('it could not go on.');
}

/** What a goal run says when it ends: sentences with their keys. */
export function goalEnding(view, why = null) {
  if (view.phase === 'complete') return [keyed('The goal is marked complete.')];   // by the person
  if (view.phase === 'blocked') return [keyed('The goal stopped: {0}', blocker(view.blockedReason))];
  if (view.phase === 'paused' || (view.phase === 'active' && view.activation === 'disarmed')) return [why ? keyed('The goal is paused: {0}. Type /goal resume to go on.', why) : keyed('The goal is paused. Type /goal resume to go on.')];
  return [];
}

/** A goal request the Harness refused, as a sentence. */
export function plainGoalError(e) {
  const message = String(e?.message ?? e);
  if (e?.unsaved || e?.code === 'file-held') return message;
  if (/already|unfinished|current goal/i.test(message)) return 'This chat already has a goal that is not finished. Type /goal edit to change it, /goal clear to remove it, or /goal to see it.';
  if (/GOAL_NONE|no goal/i.test(message) || e?.code === 'goal-none') return 'There is no goal to continue. Start one with /goal followed by what you want done.';
  if (/objective/i.test(message)) return 'A goal needs a few words about what you want done, for example: /goal make every test pass.';
  return 'The goal could not be changed right now. Try again in a moment.';
}

/** The Harness session of a chat that existed before the agent did (or moved folders) knows nothing: what was said and done goes along, in a sixth of the window. */
export function withEarlierConversation(history, message, window = 0) {
  return conversationHandoff(history, message, 0, false, window).prompt;
}

/** Local routes precede network providers in the profile and its key table. */
export function activeLocalTarget(profile, key, instances) {
  const localRoutes = profile.routes.filter(r => r.kind === 'local');
  const index = localRoutes.findIndex(r =>
    r.route === key || Object.values(r.shaped ?? {}).includes(key));
  if (index < 0) return null;
  const route = localRoutes[index];
  const base = profile.shapeTargets[key] ?? profile.shapeTargets[route.shaped?.[0]];
  if (!base) return null;
  const live = instances.find(i => i.id === route.instanceId);
  return live && live.modelId === route.modelId && live.baseUrl === base &&
    (live.key || 'strata-local') === profile.env['STRATA_LOCAL_KEY_' + index] ? base : null;
}
