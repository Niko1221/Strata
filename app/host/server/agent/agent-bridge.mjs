/**
 * The agent bridge: Strata chats as Harness sessions.
 *
 * What it owns
 *   - the pinned Harness process (one, lazily started, restarted only when a route it needs changed);
 *   - the stable Strata-chat -> Harness-session map, persisted next to the host's other state;
 *   - one `session/follow` stream per live turn, projected into the NDJSON frames the chat UI renders;
 *   - approvals: the Harness `approval/request` waterfall in, the user's Approve/Deny back out;
 *   - Stop: `session/cancel` for exactly one session, resolved only once the turn has really ended.
 *
 * What it deliberately does not do
 *   - it never falls back to another model: a chat picks a route (local instance or saved API
 *     connection) and a missing route is a typed error;
 *   - it never implements Stop by killing the Harness (that would cancel every other chat);
 *   - it never holds a secret outside the environment of the agent process it starts.
 */
import { existsSync, mkdirSync, rmSync, writeFileSync } from 'node:fs';
import { openSessionOwnership } from './session-ownership.mjs';
import { join, resolve } from 'node:path';
import { homedir, tmpdir } from 'node:os';
import { fileURLToPath } from 'node:url';
import { createHash, randomUUID } from 'node:crypto';
import { saveCheckpoint, workspaceState } from './update-checkpoint.mjs';
import { conversationHandoff } from './handoff.mjs';
import { approvalVersion } from './approval-version.mjs';
import { setArchived } from './strata-runtime.mjs';
import { GatewayClient } from './gateway-client.mjs';
import { HarnessProcess, resolveHarness, redact, stopStaleAgent, settleStaleAgent, confirmedOffline } from './harness-runtime.mjs';
import { StatusReporter } from './status.mjs';
import { buildProfile, routeFor, MODE_PRESETS, modeOf, effortOf, localOutputBudget, compactionThreshold } from './profile.mjs';
import { TurnProjector, parseArguments as parseArgs } from './events.mjs';
import { followSession } from './session-follow.mjs';
import { requestReceipts } from './request-receipts.mjs';
import { ChildProjector } from './children.mjs';
import { nearestBudget } from './llm-shape.mjs';
import { DeliverableTracker, ActivityGroups, FolderClaims } from './deliverables.mjs';
import { SkillsUsed, skillInfoFrom } from './skills-used.mjs';
import { turnEngineSpeed } from './engine-speed.mjs';
import { engineKeepsTurnAlive } from './engine-progress.mjs';
import { TurnGuard, GoalGuard, guardNote, GUARD_NOTES, BACKGROUND_JOB_NOTE, CONTINUATION_PROMPTS, BackgroundJobTracker, endsWithAnnouncementColon, formatTurnGuardLog } from './turn-guard.mjs';
import { ProgressGuard } from './progress-guard.mjs';
import { requirementOf, StepEvidence } from './plan-brief.mjs';
import { cutNotice, cutNudge } from './reply-cut.mjs';
import { MarkerStore, MAX_TOOL_FIXES, FIXING_STATUS, correctionText, endNote } from './tool-fix.mjs';
import { watchForWake } from './wake-watch.mjs';

/**
 * Which provider a turn talks to. A route the app can forward (a local model, or an OpenAI-style server on this computer or network) goes
 * through the host's forwarding endpoint: always, so the endpoint can read whether a tool call could not run (TOOLCALL-B), and so the person's
 * Response settings can be added. `STRATA_AGENT_FORWARD=0` (a rollback; nobody needs it) goes back to forwarding only while a setting differs.
 * A cloud route is never forwarded.
 */
export function agentProvider(route, { budget = 0, sampling = null, forwardAlways = true } = {}) {
  return route.shaped && (forwardAlways || budget || sampling) ? route.shaped[budget] ?? route.route : route.route;
}

/** How often one turn asks the agent to carry on after a reply the length limit cut (each time in smaller pieces). */
export const MAX_RECOVERY_PROMPTS = 2;
/** Replies the agent started by itself (a background command finished) that ended while no page was attached, kept per chat until a page takes them (#6070 review). */
export const WOKEN_KEPT = 8;
import { buildAnswer, parseQuestions } from './user-questions.mjs';
import { BASE_TOKENS, COUNT_ABOVE_CHARS, FIT_TEXT, countTokens, decideFit, fill, grouped } from './context-fit.mjs';
import { PlanStore, planPrompt, parsePlan, parsePoints, stepObjective, stepLine, firstSentence, stepSummary, planAsPrompt, editedSteps, planView, researchPrompt, researchWritePrompt, RESEARCH_NUDGE, parseSources } from './plan.mjs';

/**
 * A failure the person can read. `message` is a plain sentence with the next step; `details` keeps the technical
 * text for the Details disclosure (experts), already free of secrets.
 */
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
 * `session/create: tool-bash (...): waiting for shell ...` (a plugin chain that never started): never shown raw. The plain sentence
 * goes in `message`; the technical text goes in `details`, which the app shows only behind Details.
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

/** The Harness's plugins start one after another: until they are all up, session/create answers "<plugin>: waiting for <service>". */
const STARTING_UP = /waiting for (shell|subprocess|ptcRuntime|workflowEngine|sandbox)/i;

/**
 * Create a Harness session, waiting for its plugins to finish starting. Right after the app opens (or the Harness restarts) the first
 * message can arrive before they are up: that is retried every `retryMs` for up to `readyMs` (`onWait` tells the page "Starting the assistant…")
 * instead of failing the first chat. Any other error is thrown at once; a start that never finishes is a plain AGENT_NOT_READY error
 * with the Harness's text kept for Details. Returns null when `cancelled()` turns true while waiting.
 */
/** A call to the agent's gateway that never got an answer (no connection, refused, dropped, timed out), as opposed to an answer that said no. */
export function agentUnreachable(e) {
  const code = e?.cause?.code ?? e?.code;
  return (e instanceof TypeError && /fetch failed/i.test(String(e.message))) || e?.name === 'AbortError' || e?.name === 'TimeoutError'
    || ['ECONNREFUSED', 'ECONNRESET', 'EPIPE', 'UND_ERR_SOCKET', 'UND_ERR_CONNECT_TIMEOUT', 'gateway/not-connected'].includes(code);
}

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
/** The app's own host folder: never a place an answer's files can be (this file lives in <host>/server/agent). */
const HOST_DIR = fileURLToPath(new URL('../..', import.meta.url));

const deferred = () => { let resolve; const promise = new Promise(r => { resolve = r; }); return { promise, resolve }; };

/**
 * @param {object} options
 * @param {string} options.dataDir                      the host's data directory (agent state lives in `<dataDir>/agent`)
 * @param {string|null} [options.componentsDir]         where installed components live
 * @param {() => Array} options.localInstances          ready local instances (see profile.mjs)
 * @param {() => Array} options.connections             saved API connections WITH their keys (host-internal)
 * @param {() => (string|null)} [options.defaultLocalId]  the local instance the chat runs on: its tool servers are the agent's (T5)
 * @param {NodeJS.ProcessEnv} [options.env]
 * @param {string} [options.nodePath]                   the Node runtime that runs the Harness
 * @param {(line:string)=>void} [options.log]
 */
export function createAgentBridge({ dataDir, lifecycle = () => null, componentsDir = null, bundledDir = null, gate = true, localInstances, connections, tools = () => undefined, defaultLocalId = () => null, skillsDir = () => null, onGoal = () => {}, onPlan = () => {}, onQueue = () => {}, onWake = () => {}, proxyBase = null, searchMock = null, visualBrowser = null, cognitiveMemory = null, expertSampling = () => null, engineProgress = () => null, engineGraceMs = 2 * 60 * 60_000, helperLimitMs = () => 0, contextOptimizer = () => null, stallMs = 4 * 60_000, stallToolMs = 20 * 60_000, env = process.env, nodePath = process.execPath, log = () => {}, liveMs = 90_000, idleMs = undefined, startRuntimeImpl = null, startTimeoutMs = 120_000, sessionReadyMs = 60_000, sessionRetryMs = 1_500, restartWaitMs = 120_000, controlRpcMs = 15_000, helperStopMs = 10_000, jobSettleGraceMs = 1_500 }) {
  const boundedRpc = (runtime, method, args, signal = null) => {
    const deadline = AbortSignal.timeout(controlRpcMs);
    const bounded = signal ? AbortSignal.any([signal, deadline]) : deadline;
    return beforeAbort(() => runtime.gw.rpc(method, args, { signal: bounded }), bounded);
  };
  const root = join(dataDir, 'agent');
  const receipts = requestReceipts(root, log);
  const home = join(root, 'home');
  const checkpointDir = join(root, 'update-checkpoints', randomUUID());
  const pauseMarker = join(checkpointDir, 'paused');
  let updatePaused = false;
  let preparation;
  let maintenance = null;
  function allowWork(chatId) {
    if (chatId && lifecycle()?.block(chatId)) throw new AgentUnavailable('Restore this conversation before continuing.', 'chat-inactive');
    ownership.ready();
    if (updatePaused) throw new AgentUnavailable('Agent work is paused for a Strata update. If no update is running, choose Resume agents in the chat toolbar, or restart Strata.', 'update-paused');
  }
  mkdirSync(root, { recursive: true, mode: 0o700 });
  /** Which chat's file tools wrote which file, for chats that share a folder (#5008). */
  const folderClaims = new FolderClaims();

  /**
   * Where the turn's file tracker must never look (deliverables.mjs): the app, the engine and its components, Strata's own data, AppData
   * and temp. `forbid` ones also switch tracking off when the chat's folder is one of them or inside one.
   */
  function trackerFolders() {
    const user = env.USERPROFILE ?? env.HOME ?? homedir();
    const forbid = [HOST_DIR, componentsDir, bundledDir].filter(Boolean);
    const exclude = [dataDir, tmpdir(), env.LOCALAPPDATA, env.APPDATA, env.ProgramData, env.ProgramFiles, env['ProgramFiles(x86)'], env.TEMP, env.TMP,
      join(user, 'AppData'), join(user, '.cache'), join(user, '.config'), join(user, '.local'), join(user, 'Library')].filter(Boolean);
    return { forbid, exclude };
  }

  const ownership = openSessionOwnership(root, log);
  const sessionMap = ownership.active;

  /** @type {{hp:HarnessProcess, gw:GatewayClient, profile:object, clientId:string|null, generation:number, events:object}|null} */
  let rt = null;
  let generation = 0;
  let lastError = null;
  let starting = null;
  const chats = new Map();         // chatId -> { turn, route, routeGeneration }
  const plans = new PlanStore(join(root, 'plans.json'));
  /** chatId -> messages the person typed while a goal ran: [{ id, text, at, deliverAt }]; delivered between steps or when the goal ends */
  const queues = new Map();
  const queueView = chatId => (queues.get(chatId) ?? []).map(({ id, text, at, deliverAt }) => ({ id, text, at, deliverAt }));
  const pending = new Map();       // `${sessionId}:${callId}` -> { eventId, sessionId, callId, at }
  const questions = new Map();     // `${sessionId}:${callId}` -> the agent's own question waiting for the person: { eventId, sessionId, callId, items, at, clientId } (#4244)
  const chatOfSession = ownership.currentOwner;
  const idleWaiters = new Set();
  const MAX_RETAINED_LAST = 4;
  const lastLru = [];
  function evictLastPayload(last) {
    if (!last || last.evicted) return;
    last.content = '';
    last.reasoning = '';
    last.cards = [];
    last.files = [];
    last.followUps = [];
    last.boundaries = [];
    last.closingNotes = [];
    last.contextNotes = [];
    last.evicted = true;
  }
  function noteRetainedLast(chatId) {
    const existing = lastLru.indexOf(chatId);
    if (existing >= 0) lastLru.splice(existing, 1);
    lastLru.push(chatId);
    while (lastLru.length > MAX_RETAINED_LAST) {
      const oldestId = lastLru.shift();
      const oldestChat = chats.get(oldestId);
      if (oldestChat && !oldestChat.turn) evictLastPayload(oldestChat.last);
    }
  }
  const resolvedIdleMs = idleMs !== undefined
    ? Math.max(0, Number(idleMs) || 0)
    : env.STRATA_AGENT_IDLE_MS !== undefined && env.STRATA_AGENT_IDLE_MS !== ''
      ? Math.max(0, Number(env.STRATA_AGENT_IDLE_MS) || 0)
      : 15 * 60_000;
  let idleReapTimer = null;
  const clearIdleReap = () => { if (idleReapTimer) { clearTimeout(idleReapTimer); idleReapTimer = null; } };
  const hasActiveWakeWatches = () => [...chats.values()].some(c => c.wake && c.wake.active !== false);
  const activeIdleHelpers = c => [...(c?.idleHelpers?.values() ?? [])].filter(h => !h.done);
  const busy = c => c.turn || c.holding || c.helperAdmissions?.size || activeIdleHelpers(c).length;

  const chat = id => { let c = chats.get(id); if (!c) { c = { id, turn: null, route: null, routeGeneration: -1, openJobs: new BackgroundJobTracker() }; chats.set(id, c); } return c; };
  // A cancel with no confirmation may leave work running on the old session.
  // Keep its durable history and seed the next request from the visible chat.
  function retireSession(c, sessionId) {
    if (sessionMap[c.id]?.sessionId !== sessionId) return;
    c.route = null;
    try { ownership.retire(c.id, sessionId); } catch (e) { log(`agent · could not save the retired session mapping: ${e.message}`); }
  }
  const interruptChild = (runtime, parentSessionId, childSessionId) =>
    boundedRpc(runtime, 'subagents/interruptByParent', { childSessionId, parentSessionId, mode: 'continuable' });
  const activeTurns = () => [...chats.values()].filter(c => c.turn).length;
  // A restart of the Harness waits for every chat that works on the running one: a turn, and also a chat that already holds the running Harness
  // (c.holding: from the moment ensureRuntime handed it over until the chat's turn exists) but is not a turn yet, which a restart would close under it.
  const busyChats = () => [...chats.values()].filter(busy).length;
  function canReapRuntime() {
    return !!rt && !starting && !preparation
      && busyChats() === 0
      && [...chats.values()].every(c => !c.starting)
      && pending.size === 0
      && questions.size === 0
      && !hasActiveWakeWatches();
  }
  function scheduleIdleReap() {
    clearIdleReap();
    if (!(resolvedIdleMs > 0) || !rt) return;
    idleReapTimer = after(resolvedIdleMs, () => {
      idleReapTimer = null;
      if (!canReapRuntime()) {
        if (rt) scheduleIdleReap();
        return;
      }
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
  /** FIX-APP A5: what the person is told when the restart of the Harness cannot start because another chat is working. A change in Settings -> Tools is not "the list of models". */
  const BUSY_WORDS = {
    tools: 'Another chat is still working, so your new Tools settings are not in use yet. Send your message again when that chat has finished.',
    optimizer: 'Another chat is still working, so the new Context Optimizer settings are not in use yet. Try again when it finishes.',
    models: 'Another chat is still working and the list of models changed. Try again when it finishes.',
  };
  const waitIdle = (signal, ms, why = 'models') => new Promise((resolve, reject) => {
    if (busyChats() === 0) return resolve();
    const timer = setTimeout(() => { idleWaiters.delete(done); reject(new AgentUnavailable(BUSY_WORDS[why] ?? BUSY_WORDS.models, 'agent-busy')); }, ms);
    const done = () => { clearTimeout(timer); resolve(); };
    idleWaiters.add(done);
    signal?.addEventListener('abort', () => { clearTimeout(timer); idleWaiters.delete(done); reject(signal.reason ?? new Error('aborted')); }, { once: true });
  });

  /** The agent's profile now, plus where its shaped routes really lead (read by the forwarding endpoint). */
  let shapeTargets = {};
  let shapeTargetMeta = {};
  function buildProfileNow() {
    const toolSettings = tools();
    const optimizer = contextOptimizer();
    const candidate = harnessInfo();
    const workspaceHook = !startRuntimeImpl && candidate.strata?.capabilities.includes('workspace-ipc') && env.STRATA_AGENT_LAZY_TRACKING !== '0'
      ? join(candidate.dir, 'strata', 'workspace.mjs') : null;
    const profile = buildProfile({
      efficiencyHook: !startRuntimeImpl && candidate.strata?.capabilities.includes('local-efficiency') && env.STRATA_AGENT_EFFICIENCY !== '0'
        ? join(candidate.dir, 'strata', 'efficiency.mjs') : null,
      workspaceHook,
      guardLocal: forwardAlways, local: localInstances(), connections: connections(), gate, tools: toolSettings, skillsDir: skillsDir(),
      proxyBase, searchMock, defaultLocalId: defaultLocalId(), workingMemory: env.STRATA_AGENT_WORKING_MEMORY !== '0', contextOptimizer: optimizer,
      visualBrowser: typeof visualBrowser === 'function' ? visualBrowser() : visualBrowser,
      cognitiveMemory: typeof cognitiveMemory === 'function' ? cognitiveMemory() : cognitiveMemory,
    });
    profile.lazyTracking = !!workspaceHook;
    profile.optimizerKey = optimizer?.enabled ? JSON.stringify(optimizer) : null;
    shapeTargets = profile.shapeTargets ?? {};
    shapeTargetMeta = profile.shapeTargetMeta ?? {};
    // FIX-APP A5: which Settings -> Tools values this profile was made from (compared, never shown or logged), so a restart that waits for other chats can say whether the Tools
    // settings or the model list is why (the tools signature moves with a model change too).
    profile.toolsKey = createHash('sha256').update(JSON.stringify(toolSettings ?? null, (key, value) => value instanceof Set ? [...value].sort() : value)).digest('hex').slice(0, 16);
    return profile;
  }
  const llmTarget = key => {
    // A status read builds a prospective profile. Only the running profile identifies the worker an in-flight call or helper was created for.
    const profile = rt?.profile;
    const base = !/^strata-local(?:-|~|$)/.test(key) ? (profile?.shapeTargets ?? shapeTargets)[key] ?? null
      : profile ? activeLocalTarget(profile, key, localInstances()) : null;
    if (!base) return null;
    // Hy4.1 keeps its own thinking levels ('low', the two-level template) through the forwarding endpoint.
    const meta = (profile?.shapeTargetMeta ?? shapeTargetMeta)[key];
    return meta ? { baseUrl: base, ...meta } : base;
  };
  /** TOOLCALL-B: replies whose tool call could not run, as the forwarding endpoint read them, until a turn takes one (tool-fix.mjs). */
  const toolMarkers = new MarkerStore();
  const forwardAlways = env.STRATA_AGENT_FORWARD !== '0';
  const planBrief = env.STRATA_AGENT_PLAN_BRIEF === '1';
  const noteToolMarker = marker => toolMarkers.add(marker);

  function harnessInfo() { return resolveHarness({ env, componentsDir, bundledDir }); }
  /** Where the agent component is (the browser tool server lives inside it), or null. */
  const harnessDir = () => { const h = harnessInfo(); return h.ok ? h.dir : null; };

  /** The capability state the app shows. Never carries a token or a key. */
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
      // tool servers that could not be wired (a name the rule does not allow, no program or address): the chat says so
      skippedServers: profile.mcpSkipped ?? [],
      activeTurns: activeTurns(),
      pendingApprovals: pending.size,
      // the host-wide update pause (prepareForUpdate): the toolbar offers Resume while it holds (#7099)
      paused: updatePaused,
    };
  }

  async function startRuntime(profile) {
    const h = harnessInfo();
    if (!h.ok) throw new AgentUnavailable('The coding assistant isn’t installed on this computer yet. Chat works without it.', 'component-missing', h.reason);
    mkdirSync(home, { recursive: true });
    const stale = stopStaleAgent(join(root, 'harness.pid'));
    if (stale) log(`agent · stopped a leftover Harness process (pid ${stale}) from an earlier run`);
    const patchFile = join(root, `profile-${profile.signature}.patch.yml`);
    writeFileSync(patchFile, profile.patch);
    const workdir = join(root, 'run');
    const hp = new HarnessProcess({
      beforeTool: !profile.lazyTracking ? null : id => {
        if (rt?.hp !== hp) return;
        const turn = chats.get(chatOfSession(id))?.turn ?? [...chats.values()].find(c => c.turn?.children.has(id))?.turn;
        if (turn?.runtime.hp === hp && !turn.finished) turn.trackFiles();
      },
      harness: h, home, patchFile, cwd: workdir, env: { ...profile.env, STRATA_UPDATE_PAUSE_FILE: pauseMarker }, nodePath, logFile: join(root, 'harness.log'), pidFile: join(root, 'harness.pid'),
      onExit: exit => {
        log(`agent · the Harness process exited (code ${exit.code})`);
        if (rt?.hp === hp) { lastError = 'The agent process stopped.'; rt = null; }
        for (const c of chats.values()) {
          if (c.turn?.runtime.hp === hp) c.turn.abortFromRuntime('The agent process stopped before this turn finished.');
          for (const h of activeIdleHelpers(c)) if (h.hp === hp) h.close();
        }
      },
    });
    const info = await hp.start({ timeoutMs: startTimeoutMs });
    const gw = new GatewayClient({ baseUrl: info.baseUrl, token: info.token });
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

  /** The local engine's own speed for this turn's requests (null when it cannot be read: the stream's estimate stays). */
  async function engineSpeedOf(route, projector) {
    const inst = localInstances().find(i => i.id === route.instanceId);
    if (!inst) return null;
    return turnEngineSpeed({ baseUrl: inst.baseUrl, key: inst.key, since: projector.startedAt, attempts: projector.streams.size,
      expectedTokens: projector.usageSeen ? projector.tokensOut : undefined, timeoutMs: 800 });
  }

  /** Make sure a runtime exists that knows the route this turn needs. */
  async function ensureRuntime(choice, signal) {
    for (;;) {
      allowWork();
      if (maintenance) { await maintenance.catch(() => {}); continue; }
      signal?.throwIfAborted();
      if (starting) { await starting.catch(() => {}); continue; }
      const profile = buildProfileNow();
      const route = routeFor(profile, choice);
      if (!route) {
        throw new AgentUnavailable(choice?.connectionId
          ? 'This API model is no longer available. Choose another model in the chat picker.'
          : 'No local model is ready for the agent. Load a model in Models, or choose an API model.', 'model-unavailable');
      }
      const known = rt?.hp.running && rt.profile.toolsSignature === profile.toolsSignature && rt.profile.routes.some(r => r.route === route.route && r.modelId === route.modelId && r.fp === route.fp);
      if (known) return { rt, route };
      starting = (async () => {
        if (rt?.hp.running) {
          const why = rt.profile.optimizerKey !== profile.optimizerKey ? 'optimizer' : rt.profile.toolsKey !== profile.toolsKey ? 'tools' : 'models';
          await waitIdle(signal, restartWaitMs, why);
          const old = rt; rt = null;
          old.events?.close(); old.gw.close(); await old.hp.stop();
        }
        try {
          if (!startRuntimeImpl) return await startRuntime(profile);
          // (tests) a runtime made by the caller, installed the way startRuntime installs its own
          const made = await startRuntimeImpl(profile);
          made.generation ??= ++generation; rt = made; lastError = null;
          scheduleIdleReap();
          return made;
        } catch (e) {
          lastError = redact(String(e.message ?? e), Object.values(profile.env));
          throw e instanceof AgentUnavailable ? e : new AgentUnavailable(plainAgentFailure(lastError) === lastError ? 'The coding assistant could not start. Try again. If it keeps happening, close and reopen Strata.' : plainAgentFailure(lastError), 'agent-start-failed', lastError);
        }
      })();
      try { await starting; } finally { starting = null; }
    }
  }

  function answerProposal(runtime, entry, outcome = 'rejected') {
    return runtime.gw.answerEvent({ clientId: entry.clientId, eventId: entry.eventId, outcome },
      { signal: AbortSignal.timeout(controlRpcMs) });
  }

  function onHostEvent(runtime, value) {
    if (runtime !== rt) return;
    if (value.type === 'ready') { runtime.clientId = value.clientId; return; }
    if (value.type === 'waterfall' && value.event === 'approval/request') {
      const r = value.request ?? {};
      if (!r.callId || !r.toolName) {
        void answerProposal(runtime, { eventId: value.eventId, clientId: runtime.clientId }).catch(() => {});
        return;
      }
      const key = `${value.agentId}:${r.callId}`;
      const previous = pending.get(key);
      if (previous && previous.eventId === value.eventId && previous.generation === runtime.generation) {
        // The gateway re-delivers a waiting event under a new client after
        // reconnect. Keep the original question, timestamp and file stamp.
        previous.clientId = runtime.clientId;
        return;
      }
      const chatId = chatOfSession(value.agentId) ?? [...chats.values()].find(c => c.turn?.children.has(value.agentId))?.id;
      const turn = chats.get(chatId)?.turn;
      const entry = { eventId: value.eventId, sessionId: value.agentId, callId: r.callId, tool: r.toolName,
        reason: r.reason ?? null, at: Date.now(), clientId: runtime.clientId, generation: runtime.generation, requestId: turn?.requestId };
      // The helper's waterfall can arrive before its parent announces it. Bind
      // that case to the live child projector when the person answers.
      const cardId = turn?.sessionId === value.agentId ? r.callId : key;
      const evidence = turn?.approvals.get(cardId);
      if (previous || (evidence?.eventId && evidence.eventId !== value.eventId)
        || (chatId && (!turn || turn.stopping || turn.finished || turn.mode === 'plan'))) {
        void answerProposal(runtime, entry).catch(() => {});
        return;
      }
      if (evidence) evidence.eventId = value.eventId;
      pending.set(key, entry);
    } else if (value.type === 'waterfall' && value.event === 'user-questions/request') {
      // An interactive chat can answer both its own questions and its helpers' questions.
      const r = value.request ?? {};
      const chatId = chatOfSession(value.agentId) ?? [...chats.values()].find(c => c.turn?.children.has(value.agentId))?.id;
      const turn = chatId ? chats.get(chatId)?.turn : null;
      const helper = turn?.children.get(r.strataHelperId ?? value.agentId);
      const items = parseQuestions(r.questions);
      // An unattended plan step cannot answer a UI question; interactive chats and /goal runs route questions to the user (#7265).
      if (!turn || turn.finished || turn.stopping || turn.plan || !turn.announceQuestion || !items.length) {
        void runtime.gw.answerEvent({ clientId: runtime.clientId, eventId: value.eventId, outcome: 'next' }).catch(() => {});
      } else {
        const id = String(r.wait?.callId ?? value.eventId);
        const callId = helper ? `${helper.id}:${id}` : id;
        const agentName = helper?.cp.name;
        questions.set(`${chatId}:${callId}`, { chatId, eventId: value.eventId, sessionId: helper?.id ?? value.agentId, callId, items, agentName, at: Date.now(), clientId: runtime.clientId });
        turn.announceQuestion({ type: 'agent-question', callId, questions: items, agentName });
      }
    } else if (value.type === 'cancel') {
      for (const [k, v] of questions) if (v.eventId === value.eventId) { questions.delete(k); chats.get(v.chatId)?.turn?.announceQuestion?.({ type: 'agent-question-end', callId: v.callId }); }
      for (const [k, v] of pending) if (v.eventId === value.eventId) pending.delete(k);
      if (pending.size === 0 && questions.size === 0) scheduleIdleReap();
    }
  }

  async function sessionFor(c, cwd, runtime, { vision, onWait = () => {}, signal } = {}) {
    ownership.ready();
    // A force-quit can skip a scheduled run's final detach. Never pass its
    // previous day's agent context or approvals into the next invocation.
    if (c.id.startsWith('task:') && sessionMap[c.id]) ownership.release(c.id, ownership.owned(c.id));
    let known = sessionMap[c.id];
    // The chat's folder changed: the agent's working folder and sandbox are fixed when its session starts, so the chat gets a new session
    // in the new folder (the earlier conversation is carried into its first message, as for any fresh session).
    if (known && cwd && (!known.cwd || resolve(known.cwd) !== resolve(cwd))) { ownership.retire(c.id); known = null; }
    // The model gained picture reading since this session was created: start a fresh Harness session so read_image sees the new image capability
    // (the earlier conversation is carried into its first message, as for any fresh session).
    if (known && known.vision === false && vision === true) { ownership.retire(c.id); known = null; }
    if (known) {
      if (typeof vision === 'boolean' && known.vision !== vision) ownership.update(c.id, { vision });
      return { sessionId: known.sessionId, fresh: false };
    }
    c.route = null;
    const reservation = ownership.reserve(c.id, cwd, vision);
    const created = await createSessionWhenReady(() => boundedRpc(runtime, 'session/create', { request: { cwd, sessionId: reservation.sessionId } }, signal), { readyMs: sessionReadyMs, retryMs: sessionRetryMs, onWait, cancelled: () => signal?.aborted });
    signal?.throwIfAborted();
    if (!created) return null;
    ownership.activate(c.id, reservation, created.sessionId);
    return { sessionId: created.sessionId, fresh: true };
  }

  /**
   * Put the session into the preset of the chat's mode, through the Harness's own `/permission` command, and
   * check that it took. A turn never starts in a mode other than the one asked for: if the switch cannot be
   * confirmed the turn fails closed with a typed error instead of running with unknown permissions.
   */
  async function applyMode(runtime, sessionId, mode, signal) {
    const want = MODE_PRESETS[mode].key;
    await verifyManualGate(runtime, sessionId, mode, signal);
    const read = async () => {
      const r = await boundedRpc(runtime, 'session/projections', { request: { sessionId, keys: ['permissions'] } }, signal);
      return r?.values?.permissions?.currentValue ?? null;
    };
    try {
      if (await read() !== want) {
        const done = await boundedRpc(runtime, 'commands/execute', { agentId: sessionId, line: '/permission ' + want, submittedAttachments: [] }, signal);
        if (done?.result?.kind !== 'success') throw new Error(done?.result?.text ?? 'the agent did not recognise the command');
        const now = await read();
        if (now !== want) throw new Error(`the session reports "${now}" instead of "${want}"`);
      }
    } catch (e) {
      // #5070: the agent did not answer at all ("fetch failed", a refused or dropped connection): that is not a mode the agent refused, and the
      // cause goes to the host log, which had nothing about it.
      if (agentUnreachable(e)) {
        const why = [e?.message, e?.cause?.code ?? e?.code].filter(Boolean).join(' / ');
        log(`agent · session ${sessionId}: the agent did not answer while the chat's mode was set (${why}); nothing ran`);
        throw new AgentUnavailable('The assistant could not start. Try again in a moment.', 'agent-unreachable', why);
      }
      throw new AgentUnavailable(`Strata could not set this chat to ${MODE_PRESETS[mode].name} mode, so nothing ran. Try again.`, 'mode-unavailable', e.message);
    }
  }

  // Verify before /permission can open the sandbox, including on a running turn.
  async function verifyManualGate(runtime, sessionId, mode, signal) {
    if (mode === 'manual' && !runtime.gateChecked) {
      try {
        const probe = await boundedRpc(runtime, 'commands/execute', { agentId: sessionId, line: '/strata-gate', submittedAttachments: [] }, signal);
        if (probe?.result?.kind !== 'success' || !String(probe.result.text ?? '').includes('strata-gate active')) throw new Error('the approval gate is not loaded');
        runtime.gateChecked = true;
      } catch (e) {
        throw new AgentUnavailable('Strata could not make sure the coding assistant asks before changing anything, so nothing ran. Close and reopen Strata, then try again.', 'mode-unavailable', e.message);
      }
    }
  }

  const duplicateRequest = () => new AgentUnavailable('This message was already submitted. Reopen this chat to check the result before sending a new message.', 'request-duplicate');
  function reserveRequest(chatId, requestId, signal) {
    allowWork(chatId);
    const c = chat(chatId);
    if (c.turn || c.starting || c.modeChanging || c.admission) throw new AgentUnavailable('This chat is still working. Stop it or wait for it to finish.', 'turn-active');
    let admission;
    try { admission = receipts.reserve(chatId, requestId); }
    catch (e) { throw new AgentUnavailable('Could not save this request. Check local storage before trying again.', 'request-storage', e.message); }
    if (!admission) throw duplicateRequest();
    // A remote capability probe can yield before runTurn. Another request
    // must not take its attachments or replace its recovery journal then.
    const ready = deferred();
    const pending = c.admission = {
      requestId, ready, signal, probing: true,
      proceed() {
        if (c.admission !== pending || updatePaused || c.turn || c.starting || c.modeChanging) return false;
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
        c.admission = null;
        admission.finishCommand(state);
        ready.resolve(false);
      },
    };
    return pending;
  }

  /**
   * Run one agent turn for a Strata chat and stream it as frames.
   * `signal` means the client went away: the turn keeps running (that is not Stop).
   */
  async function runTurn(options) {
    allowWork(options.chatId);
    const c = chat(options.chatId);
    if (c.turn || c.starting || c.modeChanging) throw new AgentUnavailable('This chat is still working. Stop it or wait for it to finish.', 'turn-active');
    // From here until the Harness has the prompt, Stop has no session to cancel; it cancels the start.
    const requestId = options.requestId ?? `req-${randomUUID()}`;
    const admission = options.admission ?? reserveRequest(c.id, requestId);
    const receipt = admission.take(c.id, requestId);
    if (!receipt) throw duplicateRequest();
    clearIdleReap();
    c.starting = true; c.startRequestId = requestId; c.startAbort = new AbortController(); c.startFinished = deferred();
    c.attachReady = deferred();
    c.startAttached = () => !options.signal?.aborted;
    // Our own turn follows the session from here: the idle watch for a turn the Harness starts by itself ends, and arms again when this one ends.
    c.wake?.close(); c.wake = null;
    if (c.last) { evictLastPayload(c.last); const li = lastLru.indexOf(c.id); if (li >= 0) lastLru.splice(li, 1); }
    c.wakeOptions = { workspacePath: options.workspacePath, choice: options.choice ?? null, mode: options.mode ?? null, thinking: options.thinking ?? null, thinkingBudget: options.thinkingBudget ?? 0 };
    try { return await runTurnInner(c, { ...options, requestId, receipt }); }
    catch (e) {
      if (!c.startAbort.signal.aborted) throw e;
      options.onFrame({ type: 'done', finishReason: 'aborted', cancelled: true, usageSource: 'unavailable' });
      return { cancelled: true };
    } finally {
      if (c.turn?.requestId !== requestId) receipt.finish(c.startAbort.signal.aborted ? 'cancelled' : 'interrupted');
      c.attachReady.resolve(null);
      c.attachReady = null;
      c.startAttached = null;
      c.starting = false;
      c.startRequestId = undefined;
      c.startAbort = null;
      if (c.holding) { c.holding = false; notifyIdle(); } else scheduleIdleReap();
      c.startFinished.resolve();
    }
  }

  /**
   * A turn the Harness started by itself after ours ended (a background command finished, a helper reported late; the Harness's job plugin wakes the idle agent with
   * a completion notice that carries no request id of ours). It is taken over like any turn, with nothing to send: the page is told (`onWake`) and attaches to it, or reads it when it ends.
   */
  async function startWakeTurn(c, seq) {
    if (updatePaused || lifecycle()?.block(c.id) || c.turn || c.starting || !c.wakeOptions) return;
    clearIdleReap();
    c.starting = true; c.startAbort = new AbortController(); c.startFinished = deferred();
    try { await runTurnInner(c, { ...c.wakeOptions, chatId: c.id, message: '', onFrame: () => {}, requestId: `wake-${randomUUID()}`, adopt: { seq } }); }
    catch (e) { log(`agent · a turn the agent started by itself could not be followed: ${e?.message ?? e}`); }
    finally {
      c.starting = false;
      c.startAbort = null;
      if (c.holding) { c.holding = false; notifyIdle(); } else scheduleIdleReap();
      c.startFinished.resolve();
    }
  }
  /** Fallback resume when `job/settled` arrives for an idle chat and Harness did not auto-start a follow-up turn (#10992). */
  async function startSettledJobTurn(c, event) {
    c.openJobs?.observe(event);
    if (updatePaused || c.turn || c.starting || !c.wakeOptions) return;
    if (c.openJobs?.hasOpen) {
      const sid = sessionMap[c.id]?.sessionId;
      if (rt && sid) armWake(c, rt, sid, event?.seq);
      return;
    }
    clearIdleReap();
    c.starting = true; c.startAbort = new AbortController(); c.startFinished = deferred();
    const requestId = `wake-${randomUUID()}`;
    try { await runTurnInner(c, { ...c.wakeOptions, chatId: c.id, message: CONTINUATION_PROMPTS['job-settled'], onFrame: () => {}, requestId, wakeOrigin: true }); }
    catch (e) { log(`agent · background-job resume could not start: ${e?.message ?? e}`); }
    finally {
      c.starting = false;
      c.startAbort = null;
      if (c.holding) { c.holding = false; notifyIdle(); } else scheduleIdleReap();
      c.startFinished.resolve();
    }
  }
  function armWake(c, runtime, sessionId, after) {
    c.wake?.close();
    if (updatePaused || lifecycle()?.block(c.id)) return;
    // `after`: the last event our turn saw, so a turn that began before the watch's first snapshot still wakes the chat (#6070 review)
    const watch = watchForWake({ gw: runtime.gw, sessionId, after, settleGraceMs: jobSettleGraceMs, onJobEvent: event => { c.openJobs?.observe(event); }, hasOpenJobs: () => Boolean(c.openJobs?.hasOpen), onWake: seq => { c.wake = null; void startWakeTurn(c, seq); }, onJobSettled: event => { c.wake = null; void startSettledJobTurn(c, event); }, onClose: () => { if (c.wake === watch) { c.wake = null; scheduleIdleReap(); } } });
    c.wake = watch;
  }

  async function runTurnInner(c, { chatId, message, workspacePath, choice = null, mode = null, history = [], historySinceAgent = [], memoriesUsed, historyOmitted, interludeOmitted, onFrame, onDetachedFrame, requestId, receipt, signal, goal = null, thinking = null, thinkingBudget = 0, images = [], planTask = null, planRun = null, researchTopic = null, adopt = null, wakeOrigin = false }) {
    // FIX-APP A6: every page that follows this turn is a subscriber: the one that started it and each one that takes it over (a second window on the same chat, a page that reloaded).
    // They all get every frame from the moment they joined; a page that leaves (its connection closed) drops out alone. Before, a page that took the turn over replaced the one
    // that had it, so the other window got nothing but the heartbeat until the turn ended (soak 11-18: the "stuck chats" whose frames had gone to the driver's page check).
    // A turn the agent started by itself (adopt or settled-job wake) has nobody to begin with.
    // The first subscriber owns checkpointing. Promote exactly one follower when it leaves.
    const isWakeTurn = Boolean(adopt || wakeOrigin);
    const subscribers = new Set(); if (!isWakeTurn && !signal?.aborted) subscribers.add(onFrame);
    const isAttached = () => subscribers.size > 0;
    function detach(page) {
      const owner = subscribers.values().next().value;
      if (!subscribers.delete(page) || owner !== page) return;
      for (const next of subscribers) {
        try { next({ type: 'turn-owner', requestId }); break; }
        catch { subscribers.delete(next); }
      }
    }
    // A research run gathers first; what the assistant writes while gathering is notes, not the answer, so it is not shown.
    let hideDeltas = !!researchTopic;
    signal?.addEventListener('abort', () => detach(onFrame), { once: true });
    // What the assistant itself wrote in this run (not our own step lines): a plan turn reads its plan from it, a step reads its summary.
    const written = { all: '', step: '', reasoning: '' };
    const progress = new ProgressGuard();
    const openJobs = c.openJobs ?? (c.openJobs = new BackgroundJobTracker());
    let finalAnswer = false;
    let announcementColonStop = false;
    let lastAssistantBlocks = [];
    let lastAssistantText = '';
    // TOOLCALL-B: the texts this turn sent the assistant (a marker whose request carries one is this turn's), the time of its newest own event
    // (a marker from before it is not about the reply that just ended), and the corrections asked for in a row.
    const fix = { texts: new Set(), since: Date.now(), count: 0, waiting: false, ended: null };
    let recoveryPrompts = 0;
    let continuationCount = 0;
    let thinkingLoopRecoveries = 0;
    let serverLoopDeferred = false;
    // The frame that closed the turn, kept with the turn's text for a page that comes back after it ended (attach).
    let terminal = null;
    // The turn guard (turn-guard.mjs): counts failing searches, searches, plan rewrites and a nearly full context. Set up once the route is known.
    let guard = null;
    const toPage = (page, frame) => { try { page(frame); } catch { detach(page); } };
    const boundaries = [];
    const raw = frame => {
      if (frame.type === 'done' || frame.type === 'error') terminal = frame;
      if (frame.type === 'agent-follow-up' || (frame.type === 'queued-message' && frame.state === 'delivered')) {
        boundaries.push({ ...frame.message, offset: written.all.length, reasoningOffset: written.reasoning.length });
      }
      if (!subscribers.has(onFrame)) onDetachedFrame?.(frame);
      for (const page of [...subscribers]) toPage(page, frame);
    };
    // What the turn made (files) and compact activity lines (notes-split-agent8.md): derived from the cards the turn already sends.
    const tracker = new DeliverableTracker(workspacePath, { ...trackerFolders(), claims: folderClaims, owner: chatId });
    let toolsRan = false;   // a turn that ran no tool wrote nothing, so there is nothing to look for at its end
    let tracked = false;
    function trackFiles() {
      if (tracked) return;
      try { tracker.snapshot(); tracked = true; } catch { /* an inaccessible workspace has no deliverables */ }
    }
    function toolOutput(tool) {
      if (!tracked || !['done', 'error'].includes(tool?.state)) return null;
      if (['read', 'read_image', 'glob', 'grep', 'web_fetch', 'web_search', 'read_batch', 'find_tools', 'result_range'].includes(tool.name)) return null;
      toolsRan = true;
      if (tool.state !== 'done' || !['write', 'edit'].includes(tool.name)) return null;
      try { return tracker.check(tool.args?.file_path ?? tool.args?.path, { explicit: true }); }
      catch { return null; }
    }
    const groups = new ActivityGroups({ emit: raw });
    const skills = new SkillsUsed({ emit: raw, info: skillInfoFrom(skillsDir()) });
    const emit = frame => {
      if (frame.type === 'reasoning' && frame.text && written.reasoning.length < 2_000_000) written.reasoning += frame.text;
      if (frame.type === 'delta' && !frame.own) { written.all += frame.text; written.step += frame.text; if (guard) trip(guard.text(frame.text)); if (hideDeltas) return; }
      if (frame.own) { const { own, ...rest } = frame; frame = rest; }
      if (frame.type === 'delta' && frame.text) groups.text();
      if (frame.type === 'agent-tool' && frame.tool) {
        if (frame.tool.state === 'proposed') {
          const key = randomUUID();
          frame.tool.approvalKey = key;
          const tool = frame.tool;
          const source = approvalSource(turn, tool.id);
          if (source?.record.card === tool) {
            const eventId = pending.get(`${source.sessionId}:${source.callId}`)?.eventId;
            turn.approvals.set(tool.id, { key, tool, source, eventId, revision: turn.policyRevision,
              version: approvalVersion(workspacePath, tool), signature: approvalSignature(tool) });
          }
        } else turn.approvals.delete(frame.tool.id);
        // A tool card: an earlier reply's marker is no longer this turn's last word, and a call that runs starts the correction count again.
        fix.since = Date.now();
        if (['running', 'done', 'error'].includes(frame.tool.state)) fix.count = 0;
        const made = toolOutput(frame.tool);
        raw(frame);
        if (made) raw(made);
        if (guard) trip(guard.card(frame.tool));
        groups.card(frame.tool, made);
        skills.card(frame.tool);
        return;
      }
      raw(frame);
    };
    // What the assistant is doing right now, one small frame (status.mjs). Cleared before the final frame of the turn.
    const reporter = new StatusReporter({ emit });

    const queuedAt = Date.now();
    emit({ type: 'queued', requestId });
    reporter.set({ phase: 'starting', code: 'starting', text: 'Starting…' });
    const setupSignal = AbortSignal.any([c.startAbort.signal, AbortSignal.timeout(startTimeoutMs + sessionReadyMs + controlRpcMs)]);
    // A window can reload during a cold launch. Only Stop or the deadline
    // cancels setup. The original socket's signal just removes its subscriber.
    const { rt: runtime, route } = await beforeAbort(() => ensureRuntime(choice, setupSignal), setupSignal);
    setupSignal.throwIfAborted();
    if (!runtime.profile.lazyTracking || adopt) trackFiles();
    c.holding = true;   // this chat now works on `runtime`: a restart of the Harness waits for it (busyChats); cleared when its turn exists or the start ends (runTurn)
    const made = await beforeAbort(() => sessionFor(c, workspacePath, runtime, {
      vision: route.vision,
      signal: setupSignal,
      onWait: () => reporter.set({ phase: 'starting', code: 'assistant-starting', text: 'Starting the assistant…' }),
    }), setupSignal);
    const { sessionId, fresh } = made ?? {};
    // Plain Chat bypasses the agent. Carry just that gap when returning to an existing
    // Harness session. IDs, rather than matching prose, distinguish identical replies.
    const through = sessionMap[chatId]?.plainThrough;
    const offset = through ? historySinceAgent.findIndex(m => m?.id === through) + 1 : 0;
    const carried = fresh ? history : historySinceAgent.slice(offset);
    const omitted = fresh ? historyOmitted : offset ? 0 : interludeOmitted;
    let handoff = conversationHandoff(carried, message, omitted);
    const contextNotes = [];
    const cancelled = () => { reporter.clear(); emit({ type: 'done', finishReason: 'aborted', cancelled: true, tokensIn: null, tokensOut: null, usageSource: 'unavailable', durationMs: 0, model: route.name, contextMax: route.contextWindow }); return { cancelled: true }; };
    if (!made) return cancelled();

    // The model and the chat's thinking level (the Reasoning menu) are sent to the Harness when either changed. A level the route does
    // not have (an API model with its own vocabulary) is dropped and the model's own default stands: never an error for the person.
    const isHy4Route = route.kind === 'local' && /^hy4-flash/i.test(String(route.modelId ?? '')) || (route.kind === 'local' && (route.arch === 'hy4flash' || route.arch === 'hy4-flash' || /^hy4\.1-flash/i.test(String(route.modelId ?? ''))));
    const isHy41Route = route.kind === 'local' && (route.arch === 'hy4-flash' || /^hy4\.1-flash/i.test(String(route.modelId ?? '')));
    const isHy41TwoLevelRoute = isHy41Route && route.hy41TwoLevel === true;
    const isInklingRoute = route.kind === 'local' && (/^inkling-2-mini/i.test(String(route.modelId ?? '')) || route.arch === 'inkling2_loop');
    const isLingRoute = route.kind === 'local' && (/^ling-3\.2-air/i.test(String(route.modelId ?? '')) || route.arch === 'ling32');   // Ling-3.2-Air thinks only when asked: its default level is Off
    const isQwen4Route = route.kind === 'local' && (/^qwen4-35b-a3b/i.test(String(route.modelId ?? '')) || route.arch === 'qwen4exp_q4_lite');   // Qwen4-35B-A3B: four levels (profile.mjs QWEN4_LOCAL_EFFORTS), High is its own default
    const isNemoRoute = route.kind === 'local' && (/^nemochonk/i.test(String(route.modelId ?? '')) || route.arch === 'nemochonk');   // NemoChonk-Nano-95B-A7B: three levels (profile.mjs NEMOCHONK_LOCAL_EFFORTS), High is its own default
    const isGlimmerRoute = route.kind === 'local' && (/^(?:muse-glimmer|glimmer-)/i.test(String(route.modelId ?? '')) || route.arch === 'muse-glimmer');   // Meta Muse-Glimmer 1.5: four levels (low/medium/high/xhigh), X-High is its own default
    const isDsv41Route = route.kind === 'local' && (/^deepseek(?:-v4\.1-flash|41)/i.test(String(route.modelId ?? '')) || /^deepseek/i.test(String(route.arch ?? '')));   // DeepSeek-V4.1-Flash-1214: High is its own default (thinking ON)
    const rawLevel = effortOf(thinking ?? (isGlimmerRoute ? 'X-High' : isDsv41Route || isNemoRoute || isQwen4Route ? 'High' : isHy4Route ? 'High' : isInklingRoute ? 'Low' : isLingRoute ? 'Off' : 'Medium'));   // Inkling's default level is Low (0.2.21)
    const level = (isHy41TwoLevelRoute ? (rawLevel === 'off' ? 'off' : 'high') : isHy41Route ? (rawLevel === 'medium' || rawLevel === 'minimal' ? 'high' : rawLevel) : isHy4Route && (rawLevel === 'low' || rawLevel === 'medium' || rawLevel === 'minimal') ? 'high' : rawLevel);
    // Response settings the Harness cannot send itself (the thinking budget, the Expert sampling) go through this host's forwarding
    // endpoint, on a copy of the route; with every setting at its default the route is used directly, as before.
    const budget = level === 'off' ? 0 : nearestBudget(thinkingBudget);
    const sampling = proxyBase && route.shaped ? expertSampling() : null;
    const provider = agentProvider(route, { budget, sampling, forwardAlways });
    const wanted = `${provider}/${route.modelId}/${level ?? ''}/${route.vision ? 'v' : ''}`;
    if (c.route !== wanted || c.routeGeneration !== runtime.generation || c.vision !== !!route.vision) {
      const select = effort => boundedRpc(runtime, 'session/selectModel', { request: { sessionId, provider, model: route.modelId, ...(effort ? { reasoningEffort: effort } : {}) } }, setupSignal);
      try {
        try { await select(level); } catch (e) { if (!level || e.code === 'session/not-found' || agentUnreachable(e)) throw e; await select(null); }
      } catch (e) {
        if (e.code === 'session/not-found') ownership.retire(c.id, sessionId);
        throw new AgentUnavailable(`The coding assistant could not use ${route.name}. Pick the model again and retry.`, 'model-unavailable', e.message);
      }
      c.route = wanted; c.routeGeneration = runtime.generation; c.vision = !!route.vision;
    }

    // Start in the requested mode. Later changes must go through setMode,
    // including the policy revision and the pending question checks.
    const appliedMode = planTask ? 'plan' : modeOf(mode);
    if (!adopt) await applyMode(runtime, sessionId, appliedMode, setupSignal);
    setupSignal.throwIfAborted();

    // Does the message fit the model's window? Asked before anything is sent, with the model server's own count (context-fit.mjs). A message
    // that fits once the older messages are a summary is sent after a summary; one that can never fit is not sent, and the person is told
    // plainly and offered the two ways out. Whatever cannot be counted goes through: the Harness recovers from a refusal by itself.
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
        reporter.set({ phase: 'compacting', code: 'compacting', text: FIT_TEXT.summarizing, key: FIT_TEXT.summarizing, values: [] });
        const done = await beforeAbort(() => compactChat(runtime, sessionId, setupSignal), setupSignal);
        reporter.clear();
        if (done.ok) emit(summarizedNote(done.before, done.after, fit.window));
      }
    }

    setupSignal.throwIfAborted();
    allowWork(chatId);
    const projector = new TurnProjector({ policy: MODE_PRESETS[appliedMode].approval, window: route.contextWindow, catchUp: true });
    projector.queuedAt = queuedAt;
    // #4981: a goal gets its own guard (failing calls pause it); the per-turn search and rewrite limits would stop a long goal
    guard = goal ? new GoalGuard() : new TurnGuard({ plan: !!planTask });
    projector.onStatus = update => { if (!turn?.parentOpen && turn?.children.size && [...turn.children.values()].some(h => !h.done) && update.phase === 'waiting') return; reporter.set(update); };
    const turn = {
      sessionId, projector, route, runtime, requestId, workspacePath, history, isAttached, trackFiles,
      live: !!adopt, lastSeq: adopt ? adopt.seq - 1 : -1,
      ended: deferred(), follow: null, snapshot: deferred(), finished: false, prompted: false, stopBeforePrompt: false,
      abortFromRuntime: reason => finishTurn(reason), finish: failure => finishTurn(failure),
      // Helper agents (subagents) the Harness started for this chat, and the state of the run around them.
      children: new Map(), subagentCalls: new Map(), parentOpen: false, stopping: false, settleTimer: null, mode: appliedMode,
      approvals: new Map(), policyRevision: 0, planning: !!planTask, publishControl: raw,
      pendingSteers: new Map(), steerAdmissions: new Set(), followUps: [],
      plan: null, advancing: false, goalRun: false, lastActivity: Date.now(), heard: Date.now(), engineMark: null, watchdog: null,
      research: researchTopic ? { phase: 'gather', nudged: false, waitingStart: false } : null, wake: isWakeTurn, fix,
    };
    c.turn = turn; c.holding = false;
    turn.updateSnapshot = () => ({
      sessionId, requestId, mode: turn.mode, finished: turn.finished, stopping: turn.stopping,
      text: written.all, reasoning: written.reasoning,
      followUps: turn.followUps, helpers: [...turn.children.values()].map(child => child.cp.agent())
    });
    function showFollowUp(entry) {
      if (entry.shown) return;
      entry.shown = true;
      entry.message.at = new Date().toISOString();
      progress.newInstruction();
      turn.followUps.push(entry.message);
      emit({ type: 'agent-follow-up', message: entry.message });
    }
    if (adopt) { log(`agent · ${chatId}: the agent started a turn by itself (a background job finished); following it as ${requestId}`); onWake(chatId, requestId); }
    else if (wakeOrigin) { log(`agent · ${chatId}: resuming after a background command settled as ${requestId}`); onWake(chatId, requestId); }
    if (workspacePath) folderClaims.begin(workspacePath, chatId);
    /**
     * A page that comes back (a reload, a new window) takes the running turn over again. Everything that was said while no page was there is
     * sent as one catch-up: the start, the text and thinking so far (a `resync`), every tool card as it is now (the ones waiting for a yes
     * included) and the questions waiting for an answer. After that the turn's frames flow to the new page as they did to the old one.
     */
    turn.reattach = ({ onFrame, signal: again }) => {
      // FIX-APP A6: the newcomer is one more subscriber (the page that has the turn keeps it); the catch-up goes to the newcomer only, then it gets the live frames with the others.
      let alive = true;   // a page whose connection fails during the catch-up never joins
      const newcomer = frame => { if (!alive) return; try { onFrame(frame); } catch { alive = false; } };
      newcomer({ type: 'start', model: route.name, contextMax: route.contextWindow, demo: false, remoteModel: route.kind === 'api', agent: true, mode: turn.mode, sessionId, requestId, skills: [], resumed: true, follower: isAttached(), ...(planTask ? { planning: true } : {}) });
      newcomer({ type: 'resync', deliverables: [...tracker.outputs.values()], content: hideDeltas ? '' : written.all, reasoning: written.reasoning, ...(boundaries.length ? { followUps: boundaries } : {}) });
      for (const frame of contextNotes) newcomer(frame);
      for (const message of turn.followUps) newcomer({ type: 'agent-follow-up', message });
      for (const t of projector.tools.values()) if (t.card) newcomer({ type: 'agent-tool', tool: t.card });
      for (const child of turn.children.values()) {
        newcomer(rowFrame(child));
        for (const entry of child.cp.tools.values()) if (entry.asked) newcomer({ type: 'agent-tool', tool: entry.card });
      }
      for (const q of questions.values()) if (q.chatId === chatId) newcomer({ type: 'agent-question', callId: q.callId, questions: q.items, agentName: q.agentName });
      if (!alive || again?.aborted) return;
      subscribers.add(onFrame);
      again?.addEventListener('abort', () => detach(onFrame), { once: true });
    };
    c.attachReady?.resolve(turn);
    /**
     * A turn must always end. If the Harness sends nothing at all for a while (a tool that never returns, a model server that went
     * quiet, a lost event) the turn is stopped and ended with a plain message instead of showing "thinking" forever. A running tool gets
     * a longer allowance than a quiet model (a build can be silent for minutes). Whatever the assistant finished is kept.
     */
    turn.watchdog = setInterval(() => {
      if (turn.finished || turn.stopping) return;
      // #5996: a helper that has worked longer than the person's time limit is stopped (that helper only; the chat goes on and gets its report).
      const helperLimit = Number(helperLimitMs()) || 0;
      if (helperLimit > 0) {
        for (const h of turn.children.values()) {
          if (h.done || h.limitHit || h.cp.status !== 'working' || !h.cp.workStartedAt || Date.now() - h.cp.workStartedAt < helperLimit) continue;
          h.limitHit = true; h.cp.limitReached = true;
          void turn.stopChild(h).catch(e => log(`agent · helper limit: ${e.message}`));
        }
      }
      const waitingForUser = [...questions.values()].some(q => q.chatId === chatId);
      if (waitingForUser) { turn.lastActivity = Date.now(); return; }
      const toolRunning = [...projector.tools.values()].some(x => x.card?.state === 'running' || x.card?.state === 'proposed') || pending.size > 0 && pendingFor(chatId).length > 0;
      const limit = toolRunning ? stallToolMs : stallMs;
      const endStalled = sinceMs => {
        turn.stalledFor = Math.round(sinceMs / 1000);
        turn.stopping = true;
        void boundedRpc(runtime, 'session/cancel', { request: { sessionId } }).catch(() => {});
        for (const h of turn.children.values()) if (!h.done) void interruptChild(runtime, sessionId, h.id).catch(() => {});
        retireSession(c, sessionId);
        const mins = Math.max(1, Math.round(turn.stalledFor / 60));
        turn.finish(`The assistant stopped answering for ${mins > 1 ? mins + ' minutes' : 'a minute'}, so I ended this turn. Anything it already finished is kept. Send your message again to go on.`);
      };
      // A turn whose own message never showed up in the session's events (it never became "live") within liveMs of the Harness accepting it cannot reach the page,
      // whatever the engine does for other chats: it ends with the plain message instead of waiting, and the engine's progress does not count here.
      if (!turn.live && turn.promptedAt && Date.now() - turn.promptedAt >= liveMs) {
        log(`agent · ${chatId}: this turn never became live ${Math.round((Date.now() - turn.promptedAt) / 1000)} s after the prompt was accepted (session ${sessionId}); ending it`);
        endStalled(Date.now() - turn.promptedAt);
        return;
      }
      // A local engine reading a long prompt sends the Harness nothing for minutes (#3623). Its /metrics progress counts as activity,
      // for at most engineGraceMs after the Harness last spoke: progress for another chat cannot keep a lost turn alive forever.
      // The mark counts every sampled token, a thinking model's hidden ones too, and a busy engine whose mark has not moved yet (one slow prompt chunk) keeps the turn alive for ENGINE_QUIET_MS (#6794).
      if (turn.route?.kind === 'local') {
        let mark = null;
        try { mark = engineProgress(turn.route.instanceId); } catch { /* no progress known: the Harness alone decides */ }
        if (engineKeepsTurnAlive(turn, mark, { graceMs: engineGraceMs })) return;
      }
      if (Date.now() - turn.lastActivity < limit) return;
      endStalled(Date.now() - turn.lastActivity);
    },Math.min(15_000, Math.max(200, Math.floor(stallMs / 4))));
    turn.watchdog.unref?.();
    async function finishTurn(failure) {
      if (turn.finished) return;
      turn.finished = true;
      // The pinned gateway acknowledges receipt of cancel before any work
      // stops. Only durable terminal events confirm that each writer ended.
      if (turn.stopping && !failure && turn.prompted &&
          (!turn.endObserved || [...turn.children.values()].some(child => !child.confirmedEnd))) {
        retireSession(c, sessionId);
        failure = 'The assistant or a helper did not confirm that it stopped. Check the workspace before repeating an action.';
      }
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
      for (const gone of tracker.withdrawn()) emit(gone);
      try { if (toolsRan && tracked) for (const d of tracker.sweep()) { emit(d); groups.addFile(d); } } catch { /* never blocks the end of a turn */ }
      if (workspacePath) folderClaims.end(workspacePath, chatId);
      groups.end();
      if (researchTopic && !failure && !turn.stopping) { const sources = parseSources(written.all); if (sources.length) extra.push({ type: 'research', topic: researchTopic, sources }); }
      try { extra.push(...settlePlan(failure)); } catch { /* a plan frame must never break the end of a turn */ }
      // The turn guard: a turn the app stopped, or one that ended with no words, always ends with one plain message (a plan card carries it itself).
      let noteReason = turn.guard ?? null;
      // TOOLCALL-B: the model wrote calls that could not run after two corrections in a row: one plain sentence, nothing else added.
      if (fix.ended && !noteReason && !failure) {
        noteReason = fix.ended;
        if (noteReason === 'tool-calls') extra.push(endNote());
      }
      // A reply the length limit cut ends with a sentence that says so (and what was lost), never with silence (AGENT-LOST).
      const cutEnd = !failure && !turn.stopping && projector.ended?.kind === 'max-tokens';
      if (cutEnd && !noteReason) {
        const note = cutNotice({ ...projector.cut(), retrying: false });
        extra.push({ type: 'delta', own: true, text: `

${note.text}`, key: note.key, values: note.values, noteReason: 'cut' });
      }
      const emptyCompletion = projector.ended?.kind === 'error' && projector.ended.error?.code === 'EMPTY_RESPONSE';
      if (turn.backgroundJobOpen && !noteReason && !failure && !turn.stopping) {
        noteReason = 'background-job';
        extra.push({ type: 'delta', own: true, text: `\n\n${BACKGROUND_JOB_NOTE}`, noteReason: 'background-job' });
      }
      if (!noteReason && !cutEnd && guard && !failure && !turn.stopping && !turn.goalRun && !emptyCompletion) {
        noteReason = guard.silent({ ended: projector.ended, wrote: finalAnswer, acted: projector.tools.size > 0 });
      }
      if (noteReason && !extra.some(f => f.type === 'plan' && f.event === 'proposed')) { const note = guardNote(noteReason); if (note) extra.push(note); }
      if (noteReason && noteReason !== turn.guard) logTurnGuard(noteReason, `ended=${projector.ended?.kind ?? 'none'}`);
      for (const f of extra) emit(f);
      // The answer speed of a turn on this computer is the engine's own (tokens it produced over its decode time, as the Monitor shows it).
      const engine = !failure && route.kind === 'local' ? await engineSpeedOf(route, projector) : null;
      const frames = failure ? [{ type: 'error', message: plainAgentFailure(failure), details: failure, code: 'AGENT_STOPPED' }] : projector.finish({ model: route.name, contextMax: route.contextWindow, engine });
      Object.assign(frames.at(-1), projector.accounting({ children: turn.children.values(), recoveryPrompts }));
      if (!failure && emptyCompletion && !turn.stopping) {
        const key = GUARD_NOTES[projector.tools.size > 0 ? 'work-only' : 'empty'];
        Object.assign(frames.at(-1), { message: key, key, details: projector.ended.error.message });
      }
      if (noteReason && frames.at(-1)?.type === 'done') frames.at(-1).noteReason = noteReason;
      for (const f of frames.slice(0, -1)) emit(f);
      // Messages typed while the goal ran and not delivered between steps go back to the page now, to be sent as ordinary messages.
      if (turn.goalRun) {
        const left = queueView(chatId);
        if (left.length) { queues.delete(chatId); onQueue(chatId, []); emit({ type: 'queued-release', messages: left.map(({ id, text }) => ({ id, text })) }); }
      }
      receipt?.finish(failure || frames.at(-1)?.type === 'error' ? 'interrupted' : turn.stopping ? 'cancelled' : 'completed', turn.lastSeq);
      for (const f of frames.slice(-1)) emit(f);
      c.turn = null;
      // What a page that was away needs to show the end of this turn (attach, below).
      c.last = { wake: isWakeTurn, taken: isAttached(), replayed: false, evicted: false, requestId, sessionId, mode: turn.mode, model: route.name, contextMax: route.contextWindow, remoteModel: route.kind === 'api', content: hideDeltas ? '' : written.all.slice(0, 4_000_000), reasoning: written.reasoning, files: [...tracker.outputs.values()], cards: [...projector.tools.values()].filter(t => t.card).map(t => t.card), agents: [...turn.children.values()].map(child => child.cp.agent()), followUps: turn.followUps, boundaries, contextNotes, closingNotes: extra.filter(f => f.type === 'delta' && f.own).map(({ own, ...frame }) => frame), terminal };
      // every reply the agent started by itself that no page took is kept, not only the last one: two background commands that finish while the app is closed both reach the chat
      if (c.last.wake && !c.last.taken) c.woken = [...(c.woken ?? []).filter(w => !w.taken), c.last].slice(-WOKEN_KEPT);
      noteRetainedLast(chatId);
      turn.ended.resolve({ reason: projector.ended, failure: failure ?? null });
      if (!failure && !turn.stopping && !goal && !planTask && !researchTopic && rt === runtime) armWake(c, runtime, sessionId, turn.lastSeq);
      notifyIdle();
      // The Harness recovers from actual context refusal, and the next prompt
      // checks fit before it is sent. Avoid a second, unsolicited summary here.
      if (noteReason === 'searches' || noteReason === 'searches-failed' || noteReason === 'rewrites') void compactSession(runtime, sessionId);
    }

    emit({ type: 'start', model: route.name, contextMax: route.contextWindow, demo: false, remoteModel: route.kind === 'api', agent: true, mode: appliedMode, sessionId, requestId, skills: [], ...(planTask ? { planning: true } : {}) });

    // A resumed child keeps its ID. Its creation is in the parent's history,
    // and the Harness emits no second catalog event when accepting a message.
    const knownChildren = new Map();
    turn.follow = followSession(runtime.gw, { address: { kind: 'session', sessionId }, assistantStream: true }, {
      onItem: item => {
        if (item.type === 'snapshot') {
          if (turn.lastSeq < 0) openJobs.reconcileFromRecords(item.records);
          // A continuable helper may have been created hundreds of messages
          // ago. The projection covers that history without opening old pages.
          const catalog = item.projections?.values?.subagentCatalog;
          if (Array.isArray(catalog)) for (const entry of catalog) {
            if (typeof entry?.id === 'string') knownChildren.set(entry.id, { ...entry, childId: entry.id });
          }
          // A fork can contain inherited catalog events. Only the projection
          // proves which historic sessions this parent actually owns.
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
          if (!turn.observedSnapshot && !adopt) turn.lastSeq = item.cursor;
          else for (const r of item.records ?? []) if (r.type === 'event' && r.event.seq > turn.lastSeq) handle({ type: 'event', event: r.event });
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
        void boundedRpc(runtime, 'session/cancel', { request: { sessionId } }).catch(() => {});
        for (const child of turn.children.values()) if (!child.done) void interruptChild(runtime, sessionId, child.id).catch(() => {});
      }
      void finishTurn(`The agent lost the session stream: ${message}`);
    }

    function logTurnGuard(reason, extra = '') {
      log(formatTurnGuardLog({
        reason,
        model: route?.name ?? route?.modelId ?? 'unknown',
        drafter: route?.drafter ?? 'unknown',
        lastBlocks: lastAssistantBlocks,
        openCommands: openJobs.count,
        extra,
      }));
    }

    /** The guard says stop: end the turn the way Stop does, but as a normal end with a plain message (finishTurn). */
    function trip(reason) {
      if (!reason || turn.guard || turn.finished || turn.stopping) return;
      turn.guard = reason;
      logTurnGuard(reason, `searches=${guard?.searches ?? 0}, failedInARow=${guard?.failedInARow ?? 0}, planRewrites=${guard?.rewrites ?? 0}`);
      void stop(chatId).catch(() => {});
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
        void boundedRpc(runtime, 'session/cancel', { request: { sessionId } }).catch(() => {});
        clearTimeout(turn.loopCancelTimer);
        turn.loopCancelTimer = after(4_000, () => {
          if (!turn.finished && turn.loopRecovering) { turn.parentOpen = false; armSettle(); }
        });
        return;
      }
      trip('repeated-thinking');
    }

    function handle(item) {
      if (turn.finished) return;
      if (item.type === 'event') {
        const e = item.event;
        if (e.seq <= turn.lastSeq) return;
        turn.lastSeq = e.seq;
        if (e.type === 'job/registered' || e.type === 'job/settled') openJobs.observe(e);
        // The turn is ours from the user message that carries our request id. Until then an older,
        // detached turn on the same session may still be finishing; its events are not ours.
        if (!turn.live) {
          if (e.type === 'user/message' && e.data?.source?.rpcId === requestId) {
            turn.live = true; turn.lastActivity = turn.heard = Date.now();
            const last = historySinceAgent.at(-1)?.id;
            if (typeof last === 'string' && last.length <= 160 && last !== through && sessionMap[chatId]?.sessionId === sessionId) {
              try { ownership.update(chatId, { plainThrough: last }); } catch { /* ownership pauses new work until recovery */ }
            }
          }
          return;
        }
      } else if (!turn.live) return;
      // Only an item that belongs to this turn shows that it is alive: events of an older turn, replays and anything dropped above never refresh the
      // watchdog's clock (a turn that never became ours used to look alive for as long as the session was busy with something else).
      turn.lastActivity = Date.now();
      turn.heard = turn.lastActivity;
      for (const f of projector.consume(item)) emit(f);
      if (item.type === 'event') {
        const event = item.event;
        if (event.type === 'assistant/message') {
          const blocks = event.data?.message?.content ?? [];
          lastAssistantBlocks = blocks.map(block => String(block?.type ?? 'unknown'));
          lastAssistantText = blocks.filter(block => block?.type === 'text' && typeof block.text === 'string').map(block => block.text).join('');
          const hasToolCall = blocks.some(block => block.type === 'tool-call');
          finalAnswer = !hideDeltas && !hasToolCall && !!lastAssistantText.trim();
          announcementColonStop = !hideDeltas && !hasToolCall && endsWithAnnouncementColon(lastAssistantText);
        } else if (event.type === 'turn/start') {
          finalAnswer = false;
          announcementColonStop = false;
          lastAssistantBlocks = [];
          lastAssistantText = '';
        }
        turn.plan?.evidence?.observe(event);
        watchParent(event);
        const stalled = progress.observe(event);
        // Waiting for a helper to report is legitimate work. Its own guard is independent.
        if (stalled && ![...turn.children.values()].some(child => !child.done)) trip(stalled);
      } else if (item.type === 'assistant-stream' && ![...turn.children.values()].some(child => !child.done)) {
        const streamReason = progress.observeStream(item.frame);
        if (streamReason === 'repeated-thinking') handleRepeatedThinking();
        else if (streamReason) trip(streamReason);
      }
    }

    // -- helper agents ---------------------------------------------------------------------------------------

    const rowFrame = child => ({ type: 'agent', agent: child.cp.agent() });
    const emitRow = (child, force = false) => {
      const now = Date.now();
      if (!force && now - child.lastRow < 400) { child.rowPending = true; return; }
      child.lastRow = now; child.rowPending = false;
      emit(rowFrame(child));
      const working = [...turn.children.values()].filter(h => !h.done).length;
      if (working && !turn.parentOpen) reporter.set({ phase: 'helpers', code: 'helpers', text: `Helpers are working (${working})…`, key: 'Helpers are working ({0})…', values: [working], args: { n: working } });
    };

    function finishChild(child, reason) {
      if (child.done) return;
      if (reason) for (const frame of child.cp.consume({ type: 'event', event: { type: 'turn/end', data: { reason } } }).frames) emit(frame);
      child.done = true;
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
      if (!turn.finished) armSettle();
    }

    function loseChild(child, message) {
      child.follow?.close();
      child.follow = null;
      if (turn.finished || child.done) return;
      child.noticed = true; // The lost stream can no longer confirm a report.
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

    function openChild(d) {
      const id = d.childId;
      if (!id || d.mode === 'external') return; // external providers have no local child session
      try { if (d.mode === 'continuable' || d.mode === 'one-shot') ownership.children(chatId, sessionId, [id]); }
      catch (e) { loseSessionStream(e.message); return; }
      const existing = turn.children.get(id);
      if (existing) {
        if ((d.mode ?? existing.mode) === 'continuable' && existing.done) {
          existing.done = false;
          existing.ended = deferred();
          existing.confirmedEnd = false;
          existing.cp.status = 'queued';
          existing.cp.endedAt = null;
          existing.guard.newInstruction();
          emitRow(existing, true);
          if (!existing.follow) existing.reattach?.();
          if (turn.stopping) void turn.stopChild(existing).catch(e => loseChild(existing, e.message));
        }
        return;
      }
      const mode = d.mode ?? 'unknown';
      const cp = new ChildProjector({ id, name: d.label || 'Helper', since: projector.startedAt });
      const child = { id, mode, cp, guard: new ProgressGuard(), follow: null, noticed: false, done: false, ended: deferred(), lastRow: 0, rowPending: false, endedAt: 0, lastSeq: -1, emitRow: null, reattach: null };
      turn.children.set(id, child);
      emitRow(child, true);
      const fold = (item, replay = false) => {
        if (turn.finished) return;
        if (item.type === 'event' && Number.isInteger(item.event.seq)) {
          if (item.event.seq <= child.lastSeq) return;
          child.lastSeq = item.event.seq;
        }
        turn.lastActivity = turn.heard = Date.now();
        // A helper that finishes before its throttled "working" row went out would show queued -> completed and never "working": send the held row first.
        if (item.type === 'event' && item.event.type === 'turn/end' && child.rowPending) emitRow(child, true);
        // Helpers only emit visible tool cards for approvals. Attribute their
        // other writes from the current turn's own matched tool receipt.
        const e = item.type === 'event' ? item.event : null;
        if (tracked && e?.type === 'tool/result' && e.time >= projector.startedAt) {
          const message = e.data?.message;
          const entry = cp.tools.get(message?.toolCallId);
          if (entry && !entry.asked && entry.calledAt >= projector.startedAt &&
              (!e.sourceEventSeqs?.length || e.sourceEventSeqs[0] === entry.seq)) {
            const made = toolOutput({ ...entry.card, state: message.isError || e.data.error ? 'error' : 'done' });
            if (made) { raw(made); groups.addFile(made); }
          }
        }
        const { frames, row } = cp.consume(item);
        for (const f of frames) emit(f);
        if (item.type === 'event' && item.event.type === 'turn/end') { child.confirmedEnd = true; finishChild(child); return; }
        if (child.done && !cp.finished) {
          child.confirmedEnd = false;
          child.done = false;
          child.ended = deferred();
          child.noticed = false;
          child.limitHit = false;
          child.guard = new ProgressGuard();
          clearTimeout(turn.settleTimer);
          if (turn.stopping) void turn.stopChild(child).catch(e => loseChild(child, e.message));
        }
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
        child.follow = followSession(runtime.gw, {
          address: { kind: 'subagent', parentSessionId: sessionId, childSessionId: id, mode: child.mode }, assistantStream: true,
        }, {
          onItem: item => {
            if (item.type === 'snapshot') { for (const r of item.records ?? []) if (r.type === 'event') fold({ type: 'event', event: r.event }, true); return; }
            fold(item);
          },
          onEnd: () => loseChild(child, 'Lost contact with this helper.'),
          onError: e => { log(`agent · helper stream ended: ${e.message}`); loseChild(child, 'Lost contact with this helper.'); },
        }, child.lastSeq >= 0 ? child.lastSeq : undefined);
      };
      child.emitRow = (force = false) => emitRow(child, force);
      child.reattach = attachFollow;
      attachFollow();
      // The parent can report another helper after Stop took its first snapshot.
      if (turn.stopping) void turn.stopChild(child).catch(e => loseChild(child, e.message));
      // A late reader still gets the final row: flush any row held back by the throttle.
      child.flush = after(500, function tick() { if (turn.finished) return; if (child.rowPending) emitRow(child, true); child.flush = after(500, tick); });
    }

    function watchParent(e) {
      const d = e.data ?? {};
      switch (e.type) {
        case 'turn/start':
          turn.endObserved = false;
          turn.parentOpen = true;
          if (turn.research) turn.research.waitingStart = false;
          turn.cutWaiting = false;
          turn.continuationWaiting = false;
          turn.loopRecoveryWaiting = false;
          fix.waiting = false;
          clearTimeout(turn.settleTimer);
          // After Stop, a helper's report would start a new turn that nobody asked for.
          if (turn.stopping) void boundedRpc(runtime, 'session/cancel', { request: { sessionId } }).catch(() => {});
          break;
        case 'turn/end':
          turn.endObserved = true;
          turn.parentOpen = false;
          armSettle();
          break;
        // The first turn of a prompt may have started before this follow stream attached (no turn/start seen): any step of the parent is proof that it is
        // still working. Without this a helper that finished while the parent was still answering ended the run early ("The agent turn was interrupted").
        case 'step/start':
          if (!turn.parentOpen) { turn.endObserved = false; turn.parentOpen = true; clearTimeout(turn.settleTimer); }
          break;
        case 'tool/call':
          if (d.name === 'subagent' || d.name === 'subagent_fork' || d.name === 'send_message') turn.subagentCalls.set(d.callId, parseArgs(d.arguments));
          break;
        case 'subagent/catalog':
          knownChildren.set(d.childId, d);
          openChild(d);
          break;
        case 'tool/result': {
          const call = turn.subagentCalls.get(d.message?.toolCallId);
          const text = (d.message?.content ?? []).map(p => p.text ?? '').join(' ');
          if (call?.agent_id && !d.message?.isError) {
            const target = knownChildren.get(call.agent_id);
            if (target?.mode === 'continuable') openChild(target);
          }
          const started = /started subagent ([0-9a-f-]{36})/i.exec(text);
          const child = started ? turn.children.get(started[1]) : null;
          if (call && child) { child.cp.task = String(call.prompt ?? call.description ?? '').replace(/\s+/g, ' ').trim().slice(0, 140); emitRow(child, true); }
          break;
        }
        case 'user/message': {
          const id = d.source?.rpcId;
          // A real user/message may arrive before the prompt RPC resolves.
          if (id && turn.queueAdmission?.id === id) turn.queueAdmission.confirm();
          const followUp = turn.pendingSteers.get(id);
          if (followUp) {
            turn.pendingSteers.delete(id);
            fix.texts.add(followUp.message.text);
            fix.since = Date.now();
            if (turn.plan?.evidence) {
              const evidence = turn.plan.evidence;
              const changedCheck = evidence.correct(followUp.message.text);
              const plan = plans.get(chatId);
              const at = plan && currentStep(plan);
              if (plan?.id === turn.plan.id && at >= 0) plans.update(chatId, p => {
                const step = p.steps[at];
                step.correction = followUp.message.text.slice(0, 600);
                if (changedCheck) step.verificationDirection = step.correction;
                step.verification = evidence.requirement;
              });
            }
            showFollowUp(followUp);
            if (!turn.parentOpen) armSettle();
          }
          if (d.source?.kind === 'goal' && Number.isInteger(d.source.round)) { turn.goalRound = d.source.round; void announceGoal(); }
        }
        // falls through
        case 'agent/inbox/spliced': {
          // a notice the Harness put into the conversation (a helper's report): a marker from before it is not about the parent's next reply
          if (e.type === 'agent/inbox/spliced') fix.since = Date.now();
          const hit = JSON.stringify(d);
          if (!/Background subagent/.test(hit)) break;
          for (const child of turn.children.values()) if (hit.includes(child.id)) child.noticed = true;
          break;
        }
        default:
          break;
      }
    }

    // -- plans and goal steps ----------------------------------------------------------------------------------

    const planFrame = (event, plan, extra = {}) => ({ type: 'plan', event, plan: planView(plan), ...extra });
    const publishPlan = (event, plan) => { onPlan(chatId, event, planView(plan)); return planFrame(event, plan); };
    const stepFrame = (plan, index) => {
      const st = plan.steps[index];
      return { type: 'plan-step', planId: plan.id, stepId: st.id, index: index + 1, total: plan.steps.length, state: st.state, text: st.text, summary: st.summary ?? null, line: stepLine(index, plan.steps.length, st.text, st.state === 'running' ? 'started' : st.state) };
    };
    const currentStep = plan => plan.steps.findIndex(x => x.state !== 'done' && x.state !== 'skipped');

    /** What the end of the turn means for the plan: a plan turn makes one; a step run records where it stopped. */
    function settlePlan(failure) {
      if (planTask) {
        if (failure || (turn.stopping && !turn.guard)) return [];
        const parsed = parsePlan(written.all, planTask, planBrief);
        if (!parsed) return [];
        const plan = plans.create(chatId, { title: parsed.title, steps: parsed.steps, request: planTask, ...(turn.guard ? { caution: GUARD_NOTES[turn.guard] } : {}) });
        return [publishPlan('proposed', plan)];
      }
      const run = turn.plan;
      if (!run) return [];
      const plan = plans.get(chatId);
      if (!plan || plan.id !== run.id) return [];
      if (plan.state !== 'running') return [];
      const out = [];
      const at = currentStep(plan);
      plans.update(chatId, p => {
        if (at < 0) { p.state = 'done'; return; }
        // The step that was running goes back to waiting, so Resume runs it again.
        p.steps[at].state = 'pending';
        p.state = 'paused';
      });
      const updated = plans.get(chatId);
      if (at >= 0) out.push(stepFrame(updated, at));
      out.push(publishPlan(updated.state === 'done' ? 'done' : 'paused', updated));
      return out;
    }

    /** The goal the Harness runs for the plan's next waiting step, and the frames that say so. */
    async function startStep(plan, index) {
      if (updatePaused) return;
      plans.update(chatId, p => { p.state = 'running'; p.goalStarted = true; p.steps[index].state = 'running'; });
      const now = plans.get(chatId);
      if (planBrief) turn.plan.evidence = new StepEvidence(workspacePath, requirementOf(now.steps[index]));
      const objective = stepObjective(now, index, planBrief);
      await boundedRpc(runtime, 'goals/create', { agentId: sessionId, request: { objective } });
      if (turn.finished || turn.stopping) return;
      written.step = ''; written.stepAt = Date.now();
      emit(stepFrame(now, index));
      emit(publishPlan('step', now));
      const st = now.steps[index];
      reporter.set({ phase: 'goal', code: 'goal-step', text: stepLine(index, now.steps.length, st.text, 'started'), key: '{0}', values: [st.text], args: { step: index + 1, steps: now.steps.length } });
    }

    /** One goal step finished: say so, hand over queued messages, and begin the next step (or end the plan). */
    async function advancePlan() {
      if (updatePaused) return false;
      const run = turn.plan;
      const plan = plans.get(chatId);
      if (!run || !plan || plan.id !== run.id) return false;
      const at = currentStep(plan);
      if (at < 0) return false;
      const step = plan.steps[at];
      const evidence = run.evidence;
      if (evidence?.requirement && !evidence.receipt) {
        const message = evidence.requirement.invalid
          ? 'This plan step still needs a valid read verification rule.'
          : typeof evidence.requirement.line === 'string'
            ? 'The plan step is paused until the required line is verified with Read.'
            : 'The plan step is paused until the corrected file is verified with Read.';
        emit({ type: 'delta', own: true, text: '\n\n' + message + '\n', key: message });
        for (const frame of settlePlan(null)) emit(frame);
        return false;
      }
      const cards = [...projector.tools.values()].filter(x => x.calledAt >= (written.stepAt ?? 0) - 50 && x.card?.state === 'done').map(x => x.card);
      const summary = evidence?.receipt
        ? 'Verified ' + evidence.receipt.path + (evidence.receipt.line === undefined ? ' with Read.' : ' at line ' + evidence.receipt.line + '.')
        : stepSummary(cards, written.step.split(/\n\s*\n/).filter(Boolean).at(-1) ?? written.step);
      plans.update(chatId, p => {
        const step = p.steps[at];
        step.state = 'done';
        step.summary = summary;
        if (evidence?.receipt) step.evidence = evidence.receipt;
      });
      let now = plans.get(chatId);
      emit(stepFrame(now, at));
      emit({ type: 'delta', own: true, completedStepFor: now.id, text: `\n\n${stepLine(at, now.steps.length, now.steps[at].text, 'done')}\n` });
      const next = currentStep(now);
      emit(publishPlan(next < 0 ? 'done' : 'step', next < 0 ? (plans.update(chatId, p => { p.state = 'done'; }), plans.get(chatId)) : now));
      await deliverQueued(at + 1);
      if (turn.stopping || turn.finished) return true;
      if (next < 0) return false;
      // One step per turn (Time-skip): the plan stays open for the next step, which starts in a session of its own so the conversation never grows across steps.
      if (run.once) { plans.update(chatId, p => { p.state = 'approved'; }); emit(publishPlan('step', plans.get(chatId))); return false; }
      await startStep(plans.get(chatId), next);
      void announceGoal();
      return true;
    }

    /** Hand the person's queued messages to the assistant, one at a time, each answered before the next. */
    async function deliverQueued(afterStep) {
      const list = queues.get(chatId) ?? [];
      while (list.length && !updatePaused && !turn.stopping && !turn.finished && !turn.queueUncertain && isAttached()) {
        const item = list.shift();
        if (!list.length) queues.delete(chatId);
        onQueue(chatId, queueView(chatId));
        const id = `queued-${item.id}`;
        let confirmed = false;
        const confirm = () => {
          if (confirmed || turn.finished) return;
          confirmed = true;
          fix.texts.add(item.text); fix.since = Date.now();
          emit({ type: 'queued-message', state: 'delivered', message: { id: item.id, text: item.text, at: item.at, deliverAt: item.deliverAt }, afterStep, queue: queueView(chatId) });
        };
        turn.queueAdmission = { id, confirm };
        try {
          await boundedRpc(runtime, 'session/prompt', { request: { requestId: id, sessionId, mode: 'queue', content: [{ type: 'text', text: item.text }] } });
          confirm();
        } catch {
          if (!confirmed) {
            // A failed acknowledgement may still have run the prompt. Never replay it.
            turn.queueUncertain = true;
            emit({ type: 'queued-release', uncertain: true, messages: [{ id: item.id, text: item.text }] });
            return;
          }
        } finally {
          // A delayed user/message may still resolve the receipt before the turn ends.
          if (confirmed) turn.queueAdmission = null;
        }
        // Wait for the answer: the parent opens a turn for it and closes it again.
        const t0 = Date.now();
        while (!turn.parentOpen && Date.now() - t0 < 4000 && !turn.finished) await new Promise(r => setTimeout(r, 50));
        while (turn.parentOpen && !turn.finished && !turn.stopping) await new Promise(r => setTimeout(r, 100));
      }
    }

    /**
     * The run is over when the parent is idle and every helper has finished and reported back. A helper's report
     * wakes the parent a moment after the helper ends, so a helper that ended but has not reported yet keeps the run
     * open (for a few seconds at most); after Stop nobody waits for reports.
     */
    function armSettle() {
      if (updatePaused && !turn.stopping) return;
      clearTimeout(turn.settleTimer);
      if (turn.finished) return;
      turn.settleTimer = after(turn.stopping ? 1200 : turn.children.size ? 600 : 0, async () => {
        if (turn.finished || turn.parentOpen || turn.advancing || (updatePaused && !turn.stopping)) return;
        if (turn.steerAdmissions.size || turn.pendingSteers.size || c.helperAdmissions?.size) { armSettle(); return; }
        const open = [...turn.children.values()];
        if (open.some(c => !c.done)) return;
        if (!turn.stopping) {
          if (open.some(c => !c.noticed && Date.now() - c.endedAt < 8000)) { armSettle(); return; }
          // An armed goal starts its next round as soon as the agent is idle: the run is not over until the goal stops.
          const current = await goalGet();
          if (turn.finished || turn.parentOpen || [...turn.children.values()].some(c => !c.done)) return;
          if (turn.pendingSteers.size || c.helperAdmissions?.size) { armSettle(); return; }
          if (current && current.phase === 'active' && current.activation === 'armed') { turn.settleTimer = after(700, armSettle); return; }
          // TOOLCALL-B: the reply that ended the turn carried a tool call that could not run (an undeclared name, or markup cut off). The model
          // can retry within the turn's shared recovery budget. The bridge never runs a guessed tool call.
          if (fix.waiting) { turn.settleTimer = after(300, armSettle); return; }
          if (!turn.goalRun && !turn.stopping && projector.ended?.kind === 'completed') {
            const others = [...chats.values()].map(x => x.turn).filter(t => t && t !== turn && !t.finished && t.fix).map(t => ({ texts: t.fix.texts, since: t.fix.since }));
            const got = toolMarkers.take({ texts: fix.texts, since: fix.since }, others);
            if (got?.ambiguous) log(`agent · ${chatId}: a tool-call marker fits more than one running chat; acted on by none (${got.ambiguous.key})`);
            else if (got?.marker) {
              const m = got.marker;
              const what = [...(m.rejected ?? []).map(r => `rejected ${String(r?.name ?? '?').slice(0, 40)}`), ...(m.unread ? [`unread ${m.unread.reason ?? '?'}`] : [])].join(', ');
              if (fix.count >= MAX_TOOL_FIXES || recoveryPrompts >= MAX_RECOVERY_PROMPTS) {
                fix.ended = fix.count >= MAX_TOOL_FIXES && !projector.tools.size ? 'tool-calls' : 'recovery-limit';
                log(`agent · ${chatId}: tool call could not run (${what}); recovery limit reached, ending the turn`);
                finishTurn(null);
                return;
              } else {
                fix.count += 1; recoveryPrompts += 1;
                const text = correctionText(m);
                log(`agent · ${chatId}: tool call could not run (${what}); correction ${fix.count} of ${MAX_TOOL_FIXES}`);
                reporter.set({ phase: 'waiting', code: 'fixing-tool-call', text: FIXING_STATUS, key: FIXING_STATUS, values: [], urgent: true });
                fix.texts.add(text); fix.since = Date.now(); fix.waiting = true;
                try { await runtime.gw.rpc('session/prompt', { request: { requestId: `toolfix-${randomUUID()}`, sessionId, mode: 'queue', content: [{ type: 'text', text }] } }); }
                catch { fix.waiting = false; finishTurn(null); return; }
                turn.settleTimer = after(500, armSettle);
                return;
              }
            }
          }
          // Thinking-loop recovery (#7979/#9225): the looping generation was cancelled; send 1 recovery nudge now that the parent is idle.
          if (turn.loopRecovering) {
            clearTimeout(turn.loopCancelTimer);
            turn.loopRecovering = false;
            const nudge = CONTINUATION_PROMPTS['repeated-thinking'];
            fix.texts.add(nudge); fix.since = Date.now();
            turn.loopRecoverySentAt = Date.now();
            try { await runtime.gw.rpc('session/prompt', { request: { requestId: `loop-${randomUUID()}`, sessionId, mode: 'queue', content: [{ type: 'text', text: nudge }] } }); }
            catch { turn.loopRecoveryWaiting = false; turn.guard = 'repeated-thinking'; finishTurn(null); return; }
            turn.settleTimer = after(500, armSettle);
            return;
          }
          if (turn.loopRecoveryWaiting) {
            if (Date.now() - (turn.loopRecoverySentAt ?? 0) < 15_000) { turn.settleTimer = after(300, armSettle); return; }
            turn.loopRecoveryWaiting = false;
            if (!turn.guard && projector.ended?.kind !== 'completed') turn.guard = 'repeated-thinking';
          }
          // A reply the length limit cut (AGENT-LOST): the agent lost what it was writing. Say so in the chat and ask it to carry on in smaller pieces, twice at most.
          if (turn.cutWaiting) { turn.settleTimer = after(300, armSettle); return; }
          if (projector.ended?.kind === 'max-tokens' && !turn.goalRun && !turn.stopping && recoveryPrompts < MAX_RECOVERY_PROMPTS) {
            const cut = projector.cut();
            // A continuation can preserve an incomplete tool draft or visible answer.
            // A reasoning-only cutoff has neither; resending at the same effort wastes another decode.
            if (!cut.calls.length && !finalAnswer) { finishTurn(null); return; }
            recoveryPrompts += 1;
            const note = cutNotice({ ...cut, retrying: true });
            emit({ type: 'delta', own: true, text: `

${note.text}

`, key: note.key, values: note.values, noteReason: 'cut' });
            for (const f of projector.clearCut()) emit(f);
            turn.cutWaiting = true;
            const nudge = cutNudge(cut);
            fix.texts.add(nudge); fix.since = Date.now();
            try { await runtime.gw.rpc('session/prompt', { request: { requestId: `cut-${randomUUID()}`, sessionId, mode: 'queue', content: [{ type: 'text', text: nudge }] } }); }
            catch { turn.cutWaiting = false; finishTurn(null); return; }
            turn.settleTimer = after(500, armSettle);
            return;
          }
          // Background command awareness (#10992): while any background command is open, never nudge or report "stopped without a final answer".
          if (!turn.goalRun && !turn.research && !planTask && !turn.stopping && !turn.guard && projector.ended?.kind === 'completed' && openJobs.hasOpen && (!finalAnswer || announcementColonStop)) {
            turn.backgroundJobOpen = true;
            finishTurn(null);
            return;
          }
          // Premature stop auto-continuation (#10356, #7979, #9225, #7761): 3rd recovery case inside MAX_RECOVERY_PROMPTS.
          // When a normal turn ends with no final answer OR ends on an announcement with a trailing colon (:) and no tool call, send 1 concise nudge.
          if (turn.continuationWaiting) {
            if (Date.now() - (turn.continuationSentAt ?? 0) < 15_000) { turn.settleTimer = after(300, armSettle); return; }
            turn.continuationWaiting = false;
          }
          const hadInterruptedHelper = open.some(h => h.cp.status === 'failed' || h.cp.status === 'cancelled');
          if (!turn.goalRun && !turn.research && !planTask && !turn.stopping && !turn.guard && !hadInterruptedHelper && projector.ended?.kind === 'completed' && !openJobs.hasOpen && (!finalAnswer || announcementColonStop) && continuationCount < 1 && recoveryPrompts < MAX_RECOVERY_PROMPTS) {
            const why = announcementColonStop ? 'announcement-colon' : (projector.tools.size > 0 ? 'work-only' : 'empty');
            continuationCount += 1;
            recoveryPrompts += 1;
            logTurnGuard(`continue-${why}`);
            emit({ type: 'delta', own: true, text: '\n\nAsking the assistant to finish…\n\n', noteReason: 'continue' });
            reporter.set({ phase: 'waiting', code: 'continuing-turn', text: 'Asking the assistant to finish…', urgent: true });
            const nudge = announcementColonStop ? CONTINUATION_PROMPTS.announcement : CONTINUATION_PROMPTS.silent;
            turn.continuationWaiting = true;
            turn.continuationSentAt = Date.now();
            fix.texts.add(nudge); fix.since = Date.now();
            try { await runtime.gw.rpc('session/prompt', { request: { requestId: `cont-${randomUUID()}`, sessionId, mode: 'queue', content: [{ type: 'text', text: nudge }] } }); }
            catch { turn.continuationWaiting = false; finishTurn(null); return; }
            turn.settleTimer = after(500, armSettle);
            return;
          }
          // Research: gather (search and read pages), then write the answer in the fixed shape. A step that did not open pages is sent back once.
          if (turn.research && !turn.stopping) {
            const r = turn.research;
            if (r.waitingStart) { turn.settleTimer = after(300, armSettle); return; }
            const opened = [...projector.tools.values()].filter(x => x.card?.name === 'web_fetch' && x.card.state === 'done').length;
            const prompt = r.phase === 'write' ? null : (opened < 2 && !r.nudged) ? RESEARCH_NUDGE : researchWritePrompt(researchTopic);
            if (prompt) {
              if (prompt !== RESEARCH_NUDGE) { r.phase = 'write'; hideDeltas = false; written.all = ''; reporter.set({ phase: 'waiting', code: 'research-writing', text: 'Writing the answer…', key: 'Writing the answer…', values: [], args: {} }); } else r.nudged = true;
              r.waitingStart = true;
              fix.texts.add(prompt); fix.since = Date.now();
              try { await runtime.gw.rpc('session/prompt', { request: { requestId: `research-${randomUUID()}`, sessionId, mode: 'queue', content: [{ type: 'text', text: prompt }] } }); }
              catch { r.waitingStart = false; hideDeltas = false; finishTurn(null); return; }
              turn.settleTimer = after(500, armSettle);
              return;
            }
          }
          // A plan step's goal is complete: record it, deliver queued messages, start the next step.
          if (turn.plan && current && current.phase === 'complete' && !turn.advancing) {
            turn.advancing = true;
            let more = false;
            try { more = await advancePlan(); } catch (e) { emit({ type: 'delta', own: true, text: `\n\nThe plan stopped: ${plainGoalError(e)}\n` }); }
            turn.advancing = false;
            if (more && !turn.finished && !turn.stopping) { turn.settleTimer = after(700, armSettle); return; }
          }

          if (turn.goalRun && current && (!turn.plan?.evidence?.requirement || turn.plan.evidence.receipt || current.phase !== 'complete')) {
            const line = goalEnding(current); if (line) emit({ type: 'delta', text: line });
          }
          if (turn.goalRun) await announceGoal(true);
        }
        finishTurn(null);
      });
    }
    const goalGet = () => boundedRpc(runtime, 'goals/get', { agentId: sessionId }).catch(() => undefined);
    /** The goal's state to the page: a `goal` frame, the SSE event for the bar, and (while a round runs) the status line. */
    async function announceGoal(final = false) {
      const view = await goalGet();
      if (turn.finished && !final) return;
      const goal = goalObject(view, chatId);
      emit({ type: 'goal', goal });
      onGoal(chatId, goal);
      if (!final && goal && goal.phase === 'active' && turn.goalRound) reporter.set({ phase: 'goal', code: 'goal-step', text: 'Working on the goal…', args: { round: turn.goalRound, max: goal.maxRounds } });
    }
    turn.announceGoal = announceGoal;
    turn.announceQueue = frame => emit(frame);
    turn.announceQuestion = frame => emit(frame);
    turn.steer = async text => {
      const id = `steer-${randomUUID()}`;
      const entry = { message: { id, text, at: new Date().toISOString() }, shown: false };
      turn.pendingSteers.set(id, entry);
      const admission = boundedRpc(runtime, 'session/prompt', {
        request: { requestId: id, sessionId, mode: 'steer', content: [{ type: 'text', text }] },
      });
      turn.steerAdmissions.add(admission);
      try {
        await admission;
        showFollowUp(entry);
      } catch (error) {
        // The session event can confirm delivery even if the HTTP acknowledgement was lost.
        if (!turn.pendingSteers.delete(id)) return { ok: true, message: entry.message };
        throw error;
      } finally {
        turn.steerAdmissions.delete(admission);
        if (!turn.parentOpen) armSettle();
      }
      return { ok: true, message: entry.message };
    };

    const snapshotTimer = {};
    await Promise.race([turn.snapshot.promise, new Promise((_, rej) => { snapshotTimer.t = after(20_000, () => rej(new Error('the session stream did not open'))); })])
      .catch(e => { finishTurn(e.message); })
      .finally(() => clearTimeout(snapshotTimer.t));
    if (turn.finished) return { error: true };
    if (turn.stopBeforePrompt) { projector.ended = { kind: 'aborted', reason: { kind: 'user' } }; finishTurn(null); return { cancelled: true }; }

    if (updatePaused) { await finishTurn(null); return { cancelled: true }; }
    try { receipt?.dispatch(sessionId, turn.lastSeq); }
    catch {
      await finishTurn('Could not save this request. Check local storage before trying again.');
      return { error: true };
    }
    turn.prompted = true;
    if (goal) {
      // A goal run has no prompt of its own: the Harness's goal driver starts the rounds. Everything from now on is ours.
      turn.live = true; turn.goalRun = true;
      try {
        if (planRun) {
          const plan = plans.get(chatId);
          if (!plan || plan.id !== planRun.planId) throw new AgentUnavailable('That plan is no longer there. Ask for a new one with /plan.', 'plan-gone');
          turn.plan = { id: plan.id, once: !!planRun.once };
          const at = currentStep(plan);
          if (at < 0) throw new AgentUnavailable('Every step of this plan is already done.', 'plan-done');
          const recheck = goal.action === 'resume' && (await goalGet())?.phase === 'complete';
          if (goal.action === 'resume' && plan.goalStarted && !recheck) {
            if (planBrief) turn.plan.evidence = new StepEvidence(workspacePath, requirementOf(plan.steps[at]));
            plans.update(chatId, p => { p.state = 'running'; p.steps[at].state = 'running'; });
            await startGoal(runtime, sessionId, goal);
            emit(publishPlan('step', plans.get(chatId)));
          } else await startStep(plan, at);
        } else {
          await startGoal(runtime, sessionId, goal);
        }
      } catch (e) { finishTurn(e instanceof AgentUnavailable ? e.message : plainGoalError(e)); return { error: true }; }
      reporter.set({ phase: 'waiting', code: 'reading-prompt', text: 'Reading your message…' });
      void announceGoal();
    } else if (adopt) {
      // Nothing to send: the Harness already started this turn, and its events are replayed from the one that opened it.
    } else {
      const prompt = handoff.prompt;
      if (memoriesUsed?.length) contextNotes.push({ type: 'memories-used', requestId, memories: memoriesUsed });
      if (handoff.limits) contextNotes.push({ type: 'history-omitted', requestId, limits: handoff.limits });
      for (const frame of contextNotes) emit(frame);
      fix.texts.add(prompt); fix.since = Date.now();
      try {
        await Promise.race([
          boundedRpc(runtime, 'session/prompt', { request: { requestId, sessionId, mode: 'queue', content: [{ type: 'text', text: prompt }, ...imageParts(images)] } }),
          turn.ended.promise,
        ]);
      } catch (e) {
        if (!turn.live && !turn.finished) {
          if (agentUnreachable(e) || e.code === 'gateway/bad-response') {
            retireSession(c, sessionId);
            void boundedRpc(runtime, 'session/cancel', { request: { sessionId } }).catch(() => {});
            await finishTurn('The assistant could not confirm whether it received your message. Check the workspace before repeating an action.');
            return { error: true };
          }
          await finishTurn(`The agent did not accept the message: ${e.message}`);
          return { error: true };
        }
      }
    }
    if (!goal && !adopt) reporter.set({ phase: 'waiting', code: 'reading-prompt', text: 'Reading your message…' });
    turn.promptedAt = Date.now();

    // Wait for the turn, or for the client to leave. Leaving does not stop the turn.
    const gone = signal?.aborted ? Promise.resolve('detached') : new Promise(r => signal?.addEventListener('abort', () => r('detached'), { once: true }));
    const outcome = await Promise.race([turn.ended.promise, gone]);
    if (outcome === 'detached') return { detached: true, sessionId, ended: turn.ended.promise.then(r => ({ ...r, tokensOut: projector.tokensOut })) };
    return { sessionId, reason: outcome.reason, error: !!outcome.failure, tokensIn: projector.tokensIn, tokensOut: projector.tokensOut };
  }

  // -- /goal -----------------------------------------------------------------------------------------------

  /** Create or resume the chat's goal; the Harness's goal driver then runs the rounds by itself. */
  async function startGoal(runtime, sessionId, goal) {
    if (goal.action === 'create') {
      const request = { objective: goal.objective, ...(goal.maxRounds ? { maxGoalRounds: goal.maxRounds } : {}) };
      await boundedRpc(runtime, 'goals/create', { agentId: sessionId, request });
      return;
    }
    const current = await boundedRpc(runtime, 'goals/get', { agentId: sessionId });
    if (!current) throw new AgentUnavailable('There is no goal to continue. Start one with /goal followed by what you want done.', 'goal-none');
    await boundedRpc(runtime, 'goals/resume', { agentId: sessionId, ref: { id: current.id, revision: current.revision } });
  }

  async function pauseGoal(runtime, sessionId, chatId = null, signal = null) {
    try {
      const current = await boundedRpc(runtime, 'goals/get', { agentId: sessionId }, signal);
      if (current && current.phase === 'active') {
        await boundedRpc(runtime, 'goals/pause', { agentId: sessionId, ref: { id: current.id, revision: current.revision } }, signal);
        if (chatId) onGoal(chatId, goalObject(await boundedRpc(runtime, 'goals/get', { agentId: sessionId }, signal).catch(() => undefined)));
      }
    } catch { /* no goal service, or nothing to pause */ }
  }

  /** The goal as the page and the goal bar see it (notes-split-agent3.md), or null. */
  function goalObject(view, chatId = null) {
    if (!view) return null;
    let phase = ['active', 'paused', 'complete', 'blocked'].includes(view.phase) ? view.phase : 'blocked';
    // A goal that is running a plan (or the points of a goal) shows the plan's title and which step it is on.
    const plan = chatId ? plans.get(chatId) : null;
    const running = plan && plan.goalStarted && ['running', 'paused'].includes(plan.state) ? plan : null;
    const at = running ? running.steps.findIndex(x => x.state !== 'done' && x.state !== 'skipped') : -1;
    const step = running && at >= 0 ? { index: at + 1, total: running.steps.length, text: running.steps[at].text } : null;
    if (running?.state === 'paused' && at >= 0 && phase === 'complete' && planBrief && requirementOf(running.steps[at])) phase = 'paused';
    return { objective: step ? running.title : String(view.objective ?? ''), ...(step ? { step } : {}), phase, round: view.roundsStarted ?? 0, maxRounds: view.maxGoalRounds ?? null, ...(phase === 'blocked' ? { blocked: plainBlocker(view.blockedReason) } : {}) };
  }

  /** The goal of a chat now, from the Harness (null: none, or the agent is not running). */
  async function goalState(chatId) {
    const known = sessionMap[chatId]?.sessionId;
    if (!known || !rt?.hp.running) return null;
    return goalObject(await rt.gw.rpc('goals/get', { agentId: known }).catch(() => undefined), chatId);
  }

  /** Pause, edit or remove the goal from the goal bar. Instant; resume runs rounds and goes through the chat stream. */
  async function goalControl({ chatId, action, text }) {
    allowWork(chatId);
    const known = sessionMap[chatId]?.sessionId;
    if (!known || !rt?.hp.running) throw new AgentUnavailable('There is no goal in this chat yet.', 'goal-none');
    const current = await rt.gw.rpc('goals/get', { agentId: known }).catch(() => undefined);
    if (!current) throw new AgentUnavailable('There is no goal in this chat yet.', 'goal-none');
    const ref = { id: current.id, revision: current.revision };
    try {
      if (action === 'pause') { if (current.phase === 'active') await rt.gw.rpc('goals/pause', { agentId: known, ref }); }
      else if (action === 'clear') await rt.gw.rpc('goals/clear', { agentId: known, ref });
      else if (action === 'edit') {
        const objective = String(text ?? '').trim().slice(0, 4000);
        if (!objective) throw new AgentUnavailable('A goal needs a few words about what you want done.', 'goal-text');
        await rt.gw.rpc('goals/edit', { agentId: known, ref, request: { objective } });
      } else throw new AgentUnavailable('That goal action is not known.', 'goal-action');
    } catch (e) { throw e instanceof AgentUnavailable ? e : new AgentUnavailable(plainGoalError(e), 'goal-failed', e.message); }
    if (action === 'clear') { const plan = plans.get(chatId); if (plan && ['running', 'paused'].includes(plan.state)) { plans.update(chatId, p => { p.state = 'stopped'; for (const st of p.steps) if (st.state === 'running') st.state = 'pending'; }); onPlan(chatId, 'stopped', planView(plans.get(chatId))); } }
    const goal = action === 'clear' ? null : goalObject(await rt.gw.rpc('goals/get', { agentId: known }).catch(() => undefined), chatId);
    onGoal(chatId, goal);
    return { goal };
  }

  /** The goal's state in plain words. */
  function describeGoal(view) {
    if (!view) return 'No goal is set. Start one with /goal followed by what you want done.';
    const what = `"${view.objective}"`;
    if (view.phase === 'active') return `Working on the goal ${what}.`;
    if (view.phase === 'paused') return `The goal ${what} is paused. Type /goal resume to go on.`;
    if (view.phase === 'complete') return `The goal ${what} is complete.`;
    return `The goal ${what} stopped: ${plainBlocker(view.blockedReason)}`;
  }

  /**
   * Handle a "/goal ..." line for a chat, as the Harness's own /goal command reads it: nothing = show the goal,
   * clear, pause, resume, edit <text>, or any other text = a new goal. Starting or resuming runs the rounds and
   * streams them like a chat turn (Stop pauses the goal); every other verb answers at once.
   */
  async function goalCommand(options) {
    const { chatId, line, onFrame } = options;
    const text = String(line ?? '').trim();
    const verb = text.split(/\s+/)[0]?.toLowerCase() ?? '';
    const rest = text.slice(verb.length).trim();
    const say = reply => {
      onFrame({ type: 'queued', requestId: options.requestId ?? `goal-${randomUUID()}` });
      onFrame({ type: 'start', model: '', contextMax: 0, demo: false, remoteModel: false, agent: true, mode: modeOf(options.mode), skills: [] });
      onFrame({ type: 'delta', text: reply });
      onFrame({ type: 'done', finishReason: 'stop', tokensIn: null, tokensOut: null, usageSource: 'unavailable', durationMs: 0 });
      return { goal: true };
    };
    if (tools()?.off?.has('goals')) return say('Goals are turned off. You can turn them back on in Settings, Tools.');
    const known = sessionMap[chatId]?.sessionId;
    const quick = ['', 'clear', 'pause', 'edit', 'complete'].includes(verb) || (verb === 'status');
    let runtime = rt;
    if (quick) {
      if (!known || !runtime?.hp.running) return say(verb === '' || verb === 'status' ? describeGoal(null) : 'There is no goal in this chat yet.');
      const current = await runtime.gw.rpc('goals/get', { agentId: known }).catch(() => undefined);
      const ref = current ? { id: current.id, revision: current.revision } : null;
      try {
        if (verb === '' || verb === 'status') return say(describeGoal(current));
        if (!ref) return say('There is no goal in this chat yet.');
        if (verb === 'clear') { await runtime.gw.rpc('goals/clear', { agentId: known, ref }); return say('The goal is cleared.'); }
        if (verb === 'pause') {
          if (current.phase === 'active') await runtime.gw.rpc('goals/pause', { agentId: known, ref });
          return say(describeGoal(await runtime.gw.rpc('goals/get', { agentId: known })));
        }
        if (verb === 'complete') { await runtime.gw.rpc('goals/complete', { agentId: known, ref }); return say('The goal is marked complete.'); }
        if (verb === 'edit') {
          if (!rest) return say('Type /goal edit followed by the new wording of the goal.');
          await runtime.gw.rpc('goals/edit', { agentId: known, ref, request: { objective: rest } });
          return say(`The goal now reads: "${rest}".`);
        }
      } catch (e) { return say(plainGoalError(e)); }
    }
    if (verb === 'resume') {
      const plan = plans.get(chatId);
      const goalPlan = plan && plan.goalStarted && plan.state === 'paused' ? { planId: plan.id } : null;
      if (!goalPlan && known && runtime?.hp.running) {
        const previous = await runtime.gw.rpc('goals/get', { agentId: known }).catch(() => undefined);
        if (previous?.phase === 'complete') return say('This goal has finished. Start a new goal.');
      }
      return runTurn({ ...options, goal: { action: 'resume' }, ...(goalPlan ? { planRun: goalPlan } : {}) });
    }
    // A goal whose own words hold numbered points ("1. ... 2. ... 3. ...") runs point by point, each one reported.
    const points = parsePoints(text, planBrief);
    if (points) {
      const plan = plans.create(chatId, { title: points.title, steps: points.steps, request: text, source: 'goal', state: 'approved' });
      onPlan(chatId, 'approved', planView(plan));
      return runTurn({ ...options, goal: { action: 'create', objective: text }, planRun: { planId: plan.id } });
    }
    // Any other text is a new goal. One unfinished goal at a time (the Harness's rule): say so in plain words.
    return runTurn({ ...options, goal: { action: 'create', objective: text } });
  }

  // -- /plan -----------------------------------------------------------------------------------------------

  /** A short answer in the chat that the page translates (the sentence is in the interface catalog, "values" fill its slots). */
  function sayKey(options, template, values = [], compacted = false) {
    const { onFrame } = options;
    onFrame({ type: 'queued', requestId: options.requestId ?? 'compact-' + randomUUID() });
    onFrame({ type: 'start', model: '', contextMax: 0, demo: false, remoteModel: false, agent: true, mode: modeOf(options.mode), skills: [] });
    onFrame({ type: 'delta', text: fill(template, values), key: template, values });
    onFrame({ type: 'done', finishReason: 'stop', compacted, tokensIn: null, tokensOut: null, usageSource: 'unavailable', durationMs: 0 });
    return { compact: true };
  }

  /** A short answer in the chat (no model): the same frames a turn sends. */
  function sayOnce(options, reply) {
    const { onFrame } = options;
    onFrame({ type: 'queued', requestId: options.requestId ?? `plan-${randomUUID()}` });
    onFrame({ type: 'start', model: '', contextMax: 0, demo: false, remoteModel: false, agent: true, mode: modeOf(options.mode), skills: [] });
    onFrame({ type: 'delta', text: reply });
    onFrame({ type: 'done', finishReason: 'stop', tokensIn: null, tokensOut: null, usageSource: 'unavailable', durationMs: 0 });
    return { plan: true };
  }

  /**
   * "/plan <what you want>": the assistant looks around (the chat is put in Plan mode for this turn, so nothing can change), writes the
   * plan, and the host sends it as a `plan` frame. Nothing runs until the person approves it.
   */
  async function planCommand(options) {
    const task = String(options.line ?? '').trim();
    if (!task) {
      const open = plans.get(options.chatId);
      return sayOnce(options, open && ['proposed', 'approved'].includes(open.state)
        ? 'A plan is waiting for you above. Approve it, edit it or reject it, or type /plan followed by something else to make a new one.'
        : 'Type /plan followed by what you want done, for example: /plan build a small pagoda page. I will look around and write a plan; nothing changes until you approve it.');
    }
    return runTurn({ ...options, message: planPrompt(task, planBrief), planTask: task, mode: 'plan' });
  }

  /**
   * "/research <topic>": the assistant searches the web, opens and reads pages, and writes a short structured answer (Summary, Key findings,
   * Sources). The host also sends the sources as a `research` frame before the end of the turn. Needs web search turned on.
   */
  async function researchCommand(options) {
    const topic = String(options.line ?? '').trim();
    if (!topic) return sayOnce(options, 'Type /research followed by what you want to know, for example: /research how do heat pumps compare with gas boilers. I will search the web, read the pages and answer with sources.');
    if (tools()?.off?.has('search')) return sayOnce(options, 'Research needs web search, which is turned off. Turn it on in Settings, Tools (DuckDuckGo needs no key), then try again.');
    return runTurn({ ...options, message: researchPrompt(topic), researchTopic: topic });
  }

  const planGone = () => new AgentUnavailable('There is no plan waiting in this chat. Ask for one with /plan followed by what you want done.', 'plan-gone');
  function planOf(chatId, planId) {
    const plan = plans.get(chatId);
    if (!plan || (planId && plan.id !== planId)) throw planGone();
    return plan;
  }
  const mustBeOpen = plan => { if (plan.state !== 'proposed' && plan.state !== 'approved') throw new AgentUnavailable('This plan has already been used. Ask for a new one with /plan.', 'plan-used'); };

  /** A short note added to every step of the chat's plan (the Time-skip B path: where its work comes from). */
  function setPlanBriefing(chatId, text) { plans.update(chatId, p => { p.briefing = String(text ?? '').slice(0, 600); }); }

  /** The plan of a chat, or null. */
  const planState = chatId => planView(plans.get(chatId));

  /** Approve, edit or reject the plan; instant. Approve also returns the message that carries the plan out as an ordinary turn. */
  function planControl({ chatId, planId, action, steps, title }) {
    allowWork(chatId);
    const plan = planOf(chatId, planId);
    if (action === 'edit') {
      mustBeOpen(plan);
      const next = editedSteps(steps, plan.steps, planBrief);
      const t = String(title ?? '').replace(/\s+/g, ' ').trim().slice(0, 80);
      plans.update(chatId, p => { p.steps = next; if (t) p.title = t; p.state = 'proposed'; });
      onPlan(chatId, 'edited', planView(plans.get(chatId)));
      return { plan: planView(plans.get(chatId)) };
    }
    if (action === 'approve') {
      mustBeOpen(plan);
      plans.update(chatId, p => { p.state = 'approved'; });
      const approved = plans.get(chatId);
      onPlan(chatId, 'approved', planView(approved));
      return { plan: planView(approved), prompt: planAsPrompt(approved) };
    }
    if (action === 'reject') {
      mustBeOpen(plan);
      plans.update(chatId, p => { p.state = 'rejected'; });
      onPlan(chatId, 'rejected', planView(plans.get(chatId)));
      return { plan: planView(plans.get(chatId)) };
    }
    throw new AgentUnavailable('That plan action is not known.', 'plan-action');
  }

  /** "Start as goal": each step of the plan becomes a goal step, run one after another and reported. Streams like a chat turn. */
  async function planGoal(options) {
    const { chatId, planId } = options;
    let plan;
    try { plan = planOf(chatId, planId); } catch (e) { return sayOnce(options, e.message); }
    if (modeOf(options.mode) === 'plan') return sayOnce(options, 'Plan mode only looks, so it cannot carry out a plan. Switch this chat to Manual or Bypass, then start it again.');
    if (plan.state === 'paused' && plan.goalStarted) return goalCommand({ ...options, line: 'resume' });
    try { mustBeOpen(plan); } catch (e) { return sayOnce(options, e.message); }
    if (tools()?.off?.has('goals')) return sayOnce(options, 'Goals are turned off. You can turn them back on in Settings, Tools.');
    plans.update(chatId, p => { p.state = 'approved'; });
    onPlan(chatId, 'approved', planView(plans.get(chatId)));
    return runTurn({ ...options, goal: { action: 'create', objective: plan.title }, planRun: { planId: plan.id, once: options.once === true } });
  }

  /** A paused plan becomes open again (a step that did not finish is tried again in a fresh session). */
  function reopenPlan(chatId) { const p = plans.get(chatId); if (p && p.state === 'paused') { plans.update(chatId, x => { x.state = 'approved'; }); onPlan(chatId, 'approved', planView(plans.get(chatId))); } }

  /** Give up on one step with a plain note (a check that cannot be done here) so the rest of the plan can go on. */
  function skipStep(chatId, index, note) { plans.update(chatId, p => { const st = p.steps[index]; if (st) { st.state = 'skipped'; st.summary = String(note ?? 'Skipped.').slice(0, 140); } if (p.state === 'paused') p.state = 'approved'; }); onPlan(chatId, 'step', planView(plans.get(chatId))); }

  /** Forget the chat's agent session (not its plan): the next turn starts a fresh one in the same folder. */
  function resetSession(chatId) {
    allowWork(chatId);
    if (chats.get(chatId)?.turn || chats.get(chatId)?.starting) throw new AgentUnavailable('This chat is still working.', 'turn-active');
    const c = chats.get(chatId); c?.wake?.close(); if (c) { c.wake = null; c.openJobs?.clear(); }
    ownership.retire(chatId);
    if (c) c.route = null;
  }

  // -- the agent's own questions ------------------------------------------------------------------------------

  /**
   * The person's answer to a question the agent asked (#4244), or a skip. The answer is checked against the questions that were asked, then sent
   * to the Harness as the result of the waiting `user-questions/request`; a skip declares the question unanswerable, as before, and the model
   * carries on.
   */
  async function answerQuestion({ chatId, callId, answers, skip = false, requestId }) {
    allowWork(chatId);
    const key = `${chatId}:${callId}`;
    const entry = questions.get(key);
    const turn = chats.get(chatId)?.turn;
    if (!entry || entry.chatId !== chatId || !rt?.hp.running || (requestId !== undefined && requestId !== turn?.requestId)) throw new AgentUnavailable('That question was already answered, or the assistant has gone on.', 'question-gone');
    const outcome = skip ? 'next' : buildAnswer(entry.items, answers);
    await rt.gw.answerEvent({ clientId: entry.clientId ?? rt.clientId, eventId: entry.eventId, outcome });
    if (questions.get(key) === entry) {
      questions.delete(key);
      if (pending.size === 0 && questions.size === 0) scheduleIdleReap();
      if (turn && chats.get(chatId)?.turn === turn) turn.announceQuestion?.({ type: 'agent-question-end', callId });
    }
    return { ok: true, skipped: !!skip };
  }

  // -- a message for a helper ---------------------------------------------------------------------------------

  /**
   * The person's own words for one helper (#4749), through the Harness's `subagents/prompt`: it delivers one browser-authored message to a
   * continuable child through its live parent. "steer" reaches a working helper at its next step; "queue" gives a helper that has finished
   * (or is between steps) a new turn. The Harness refuses a helper that cannot take messages (a one-shot one) and a parent that is not live;
   * either comes back as a plain sentence.
   */
  /** Follow a continuable helper that received a follow-up while its parent chat is idle (#6516). */
  function watchIdleHelper(c, runtime, parentSessionId, helperId, messageId) {
    ownership.children(c.id, parentSessionId, [helperId]);
    c.idleHelpers ??= new Map();
    const existing = c.idleHelpers.get(helperId);
    if (existing && !existing.done) {
      if (messageId) existing.pending.add(messageId);
      return existing;
    }
    const prev = c.last?.agents?.find(a => a.id === helperId);
    const cp = new ChildProjector({ id: helperId, name: prev?.name ?? 'Helper', task: prev?.description ?? '' });
    if (Array.isArray(prev?.steps)) cp.steps = prev.steps.slice(-20);
    if (Array.isArray(prev?.replies)) cp.replies = prev.replies.slice(-50);
    cp.status = 'queued';
    cp.endedAt = null;
    cp.replySeq = Number(cp.replies.at(-1)?.id?.split(':r').at(-1)) || cp.replies.length;
    const entry = { id: helperId, parentSessionId, hp: runtime.hp, cp, done: false, sawLiveEvent: false, close: null,
      ended: deferred(), pending: new Set(messageId ? [messageId] : []) };
    c.idleHelpers.set(helperId, entry);
    const syncLast = () => {
      const snap = cp.agent();
      if (c.last) {
        const list = Array.isArray(c.last.agents) ? c.last.agents : [];
        const at = list.findIndex(a => a.id === helperId);
        c.last.agents = at >= 0 ? list.map((a, i) => i === at ? snap : a) : [...list, snap];
      }
    };
    syncLast();
    let stream, cursor = -1;
    entry.close = (confirmed = false) => {
      if (entry.done) return;
      entry.done = true;
      entry.hp = null;
      entry.confirmedEnd = confirmed;
      if (!confirmed) {
        cp.consume({ type: 'event', event: { type: 'turn/end', data: { reason: { kind: 'interrupted' } } } });
        syncLast();
      }
      entry.ended.resolve(confirmed);
      stream?.close?.();
      notifyIdle();
    };
    const handleItem = (item, replay = false) => {
      if (entry.done) return;
      if (item.type === 'snapshot') {
        for (const r of item.records ?? []) if (r.type === 'event') handleItem({ type: 'event', event: r.event }, true);
        return;
      }
      const event = item.type === 'event' ? item.event : null;
      if (event && Number.isSafeInteger(event.seq)) {
        if (event.seq <= cursor) return;
        cursor = event.seq;
      }
      // The follow may open after a quick reply has already finished. Only
      // project history from the exact inbox receipt, never the previous task.
      if (event?.type === 'user/message' && entry.pending.delete(event.data?.id)) entry.sawLiveEvent = true;
      if (!entry.sawLiveEvent && !messageId && !replay) entry.sawLiveEvent = true;
      if (!entry.sawLiveEvent) return;
      cp.consume(item);
      syncLast();
      if (event?.type === 'turn/end' && !entry.pending.size) entry.close(true);
    };
    stream = typeof runtime.gw.openStream === 'function'
      ? followSession(runtime.gw, {
          address: { kind: 'subagent', parentSessionId, childSessionId: helperId, mode: 'continuable' }, assistantStream: true,
        }, {
          onItem: item => handleItem(item),
          onEnd: () => entry.close(),
          onError: () => entry.close(),
        })
      : runtime.gw.follow?.(helperId, item => handleItem(item), () => entry.close());
    return entry;
  }

  async function messageHelper({ chatId, helperId, text, delivery = 'queue' }) {
    allowWork(chatId);
    const clean = String(text ?? '').trim().slice(0, 8000);
    if (!clean) throw new AgentUnavailable('Type a few words for the helper.', 'helper-empty');
    if (!/^[\w.:@-]{1,160}$/.test(String(helperId ?? ''))) throw new AgentUnavailable('That helper is not known.', 'helper-unknown');
    const parent = sessionMap[chatId]?.sessionId;
    if (!parent || !rt?.hp.running) throw new AgentUnavailable('The assistant is not running in this chat, so it cannot pass a message on. Send a message in the chat first.', 'helper-idle');
    const c = chat(chatId);
    if (c.turn?.stopping) throw new AgentUnavailable('This chat is stopping. Wait for it to finish.', 'turn-active');
    // Keep the process and its parent session stable until the gateway has
    // accepted the instruction and a follower is watching the helper.
    const runtime = rt, admitted = deferred();
    c.helperAdmissions ??= new Set();
    c.helperAdmissions.add(admitted.promise);
    try {
      const receipt = await boundedRpc(runtime, 'subagents/prompt', { request: { requestId: `helper-${randomUUID()}`, parentSessionId: parent, childSessionId: String(helperId), mode: 'continuable', delivery: delivery === 'steer' ? 'steer' : 'queue', content: [{ type: 'text', text: clean }] } });
      if (runtime !== rt || !runtime.hp.running) throw new Error('The previous runtime closed.');
      const liveChild = c.turn?.children.get(String(helperId));
      if (liveChild) {
        liveChild.guard.newInstruction();
        if (liveChild.done) {
          liveChild.done = false;
          liveChild.ended = deferred();
          liveChild.confirmedEnd = false;
          liveChild.cp.status = 'queued';
          liveChild.cp.endedAt = null;
          liveChild.emitRow?.(true);
          if (!liveChild.follow) liveChild.reattach?.();
        }
      } else if (typeof rt.gw.openStream === 'function' || typeof rt.gw.follow === 'function') {
        watchIdleHelper(c, rt, parent, String(helperId), receipt?.messageId);
      }
      return { ok: true, messageId: receipt?.messageId ?? null, delivery: delivery === 'steer' ? 'steer' : 'queue' };
    } catch (e) {
      log(`agent · message for a helper refused: ${String(e?.message ?? e).slice(0, 200)}`);
      throw new AgentUnavailable(/continuable|one-shot|not.*(found|live|open)|unavailable|closed|ended/i.test(String(e?.message ?? '')) ? 'This helper cannot take a message any more. Ask the assistant in the chat to start a new one.' : 'The message could not be delivered right now. Try again in a moment.', 'helper-refused');
    } finally {
      c.helperAdmissions.delete(admitted.promise);
      admitted.resolve();
      notifyIdle();
    }
  }

  async function stopHelper({ chatId, helperId }) {
    const c = chats.get(chatId);
    const id = String(helperId ?? '');
    const turn = c?.turn;
    const child = turn?.children.get(id);
    async function confirm(end) {
      const stopped = await beforeAbort(() => end, AbortSignal.timeout(helperStopMs)).catch(() => false);
      if (!stopped) throw new AgentUnavailable('The helper did not confirm that it stopped.', 'helper-unconfirmed');
      return { ok: true };
    }
    if (turn && child && !child.done && rt?.hp.running) {
      const end = child.ended.promise;
      await turn.stopChild(child);
      return confirm(end);
    }
    const idle = c?.idleHelpers?.get(id);
    if (idle && !idle.done && rt?.hp.running) {
      await interruptChild(rt, idle.parentSessionId, id);
      return confirm(idle.ended.promise);
    }
    throw new AgentUnavailable('This helper has already finished or is no longer running.', 'helper-gone');
  }

  // -- messages typed while a goal runs ----------------------------------------------------------------------

  /** Add input to the parent at its next step while the current chat and helpers keep running. */
  async function steerMessage({ chatId, text, requestId }) {
    allowWork(chatId);
    const turn = chats.get(chatId)?.turn;
    if (turn && requestId !== undefined && requestId !== turn.requestId) throw new AgentUnavailable('A different reply is running. Please review your message and send it again.', 'turn-changed');
    if (!turn?.live || turn.finished || turn.stopping || turn.advancing || typeof turn.steer !== 'function') {
      throw new AgentUnavailable('No running assistant can take this message right now.', 'steer-idle');
    }
    const clean = typeof text === 'string' ? text.trim() : '';
    if (!clean) throw new AgentUnavailable('Enter a message first.', 'steer-empty');
    return turn.steer(clean);
  }

  /** Queue a message for the running goal. It is delivered between steps, or handed back to the page when the goal ends or pauses. */
  function queueMessage({ chatId, text, requestId }) {
    allowWork(chatId);
    const turn = chats.get(chatId)?.turn;
    if (turn && requestId !== undefined && requestId !== turn.requestId) throw new AgentUnavailable('A different reply is running. Please review your message and send it again.', 'turn-changed');
    if (!turn || !turn.goalRun || turn.stopping || turn.finished) throw new AgentUnavailable('No goal is running in this chat, so there is nothing to queue behind. Send the message as usual.', 'queue-idle');
    const clean = String(text ?? '').trim();
    if (clean.length > 8000) throw new AgentUnavailable('A queued message can contain up to 8,000 characters.', 'queue-length');
    if (!clean) throw new AgentUnavailable('Type a few words to queue.', 'queue-empty');
    const list = queues.get(chatId) ?? [];
    if (list.length >= 20) throw new AgentUnavailable('Twenty messages are already waiting. Wait for some to be delivered.', 'queue-full');
    const item = { id: randomUUID(), text: clean, at: new Date().toISOString(), deliverAt: turn.plan ? 'step' : 'end' };
    list.push(item); queues.set(chatId, list);
    const message = { id: item.id, text: item.text, at: item.at, deliverAt: item.deliverAt };
    onQueue(chatId, queueView(chatId));
    turn.announceQueue?.({ type: 'queued-message', state: 'queued', message, queue: queueView(chatId) });
    return { message, queue: queueView(chatId) };
  }

  /** Take a queued message back (the x on it). A message already being delivered cannot be taken back. */
  function cancelQueued({ chatId, id }) {
    const list = queues.get(chatId) ?? [];
    const at = list.findIndex(m => m.id === id);
    if (at < 0) throw new AgentUnavailable('That message was already sent or removed.', 'queue-gone');
    const [item] = list.splice(at, 1);
    if (!list.length) queues.delete(chatId);
    onQueue(chatId, queueView(chatId));
    chats.get(chatId)?.turn?.announceQueue?.({ type: 'queued-message', state: 'cancelled', message: { id: item.id, text: item.text, at: item.at, deliverAt: item.deliverAt }, queue: queueView(chatId) });
    return { queue: queueView(chatId) };
  }

  /** Messages waiting for a chat, and (after a goal ended while the page was away) the ones it should now send. */
  function takeQueue(chatId, { release = false } = {}) {
    const turn = chats.get(chatId)?.turn;
    const list = queueView(chatId);
    if (release && !turn && list.length) { queues.delete(chatId); onQueue(chatId, []); return { queue: [], released: list.map(({ id, text }) => ({ id, text })) }; }
    return { queue: list, released: [] };
  }

  // The key shown on a card authorizes exactly one version of one request.
  // Parent call IDs can contain colons too. Fail closed on an ambiguous ID.
  function approvalSource(turn, id) {
    const parent = turn.projector.tools.get(id);
    const colon = id.indexOf(':');
    const child = colon > 0 && turn.children.get(id.slice(0, colon));
    const localId = id.slice(colon + 1);
    const helper = child && !child.done && child.cp.tools.get(localId);
    if (parent && helper) return null;
    if (parent) return { sessionId: turn.sessionId, callId: id, record: parent };
    return helper ? { sessionId: child.id, callId: localId, record: helper } : null;
  }
  function approvalSignature(tool) {
    return createHash('sha256').update(JSON.stringify([tool.id, tool.name, tool.args])).digest('hex');
  }

  /** Apply a mode only to the intended turn. A broader policy is never an
   * answer to an existing question. Reissue those cards under the new policy
   * without refreshing their original file or argument fingerprints. */
  async function setMode(chatId, mode, requestId) {
    allowWork(chatId);
    const want = modeOf(mode);
    const c = chats.get(chatId);
    const turn = c?.turn;
    const runtime = rt;
    const sessionId = sessionMap[chatId]?.sessionId;
    if ((requestId !== undefined && requestId !== turn?.requestId) || turn?.finished || turn?.stopping || c?.modeChanging) {
      throw new AgentUnavailable('This reply changed. Check its current mode and try again.', 'mode-unavailable');
    }
    if (!runtime || !sessionId) return { applied: false, mode: want, reason: 'no session yet' };
    if (turn?.mode === want) return { applied: true, mode: want, settled: 0 };
    if (turn?.planning) throw new AgentUnavailable('Planning stays read-only. Wait for the plan before changing modes.', 'mode-unavailable');
    if (c) c.modeChanging = true;
    try {
      await applyMode(runtime, sessionId, want);
      if (runtime !== rt || c?.turn !== turn || sessionMap[chatId]?.sessionId !== sessionId || turn?.finished || turn?.stopping) {
        throw new AgentUnavailable('This reply changed. Review the current mode.', 'mode-unavailable');
      }
      if (!turn) return { applied: true, mode: want, settled: 0 };
      turn.mode = want;
      if (c.wakeOptions) c.wakeOptions.mode = want;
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
      return { applied: true, mode: want, settled, waiting: turn.approvals.size };
    } catch (error) {
      // The command can reach the runtime even when its confirmation is lost.
      // Never continue a turn with an unknown effective permission policy.
      if (turn && c.turn === turn && !turn.finished && !turn.stopping) await stop(chatId, { requestId: turn.requestId });
      throw error;
    } finally {
      if (c) c.modeChanging = false;
    }
  }

  /** Answer one pending approval. `decision` is `approve` or `deny`. */
  async function approve({ chatId, callId, decision, requestedAt, requestId, approvalKey }) {
    allowWork(chatId);
    const c = chats.get(chatId);
    const turn = c?.turn;
    const sessionId = sessionMap[chatId]?.sessionId;
    const evidence = turn?.approvals.get(callId);
    if (!evidence || turn.sessionId !== sessionId || (requestId !== undefined && requestId !== turn.requestId))
      throw new AgentUnavailable('That question is no longer waiting for an answer.', 'approval-gone');
    if (approvalKey !== evidence.key)
      throw new AgentUnavailable('This request changed. Review the latest question.', 'approval-gone');
    const { source } = evidence;
    const key = `${source.sessionId}:${source.callId}`;
    // The durable `approval/asked` (which makes the card say "needs approval") and the waterfall frame
    // (which makes it answerable) travel on different streams; a fast click can beat the second one.
    let entry = sessionId ? pending.get(key) : null;
    // The Board has already seen a specific request. Never wait for a replacement with the same ID.
    for (let i = 0; requestedAt === undefined && !entry && !turn.finished && !turn.stopping && i < 40; i++) {
      await new Promise(r => setTimeout(r, 50));
      entry = pending.get(key);
    }
    allowWork(chatId);
    if (!entry || c.modeChanging || turn.mode === 'plan' || turn.finished || turn.stopping || chats.get(chatId)?.turn !== turn
      || rt !== turn.runtime || !rt?.hp.running || entry.generation !== rt.generation || entry.clientId !== rt.clientId
      || (entry.requestId && entry.requestId !== turn.requestId) || sessionMap[chatId]?.sessionId !== sessionId
      || turn.approvals.get(callId) !== evidence || evidence.eventId !== entry.eventId
      || evidence.revision !== turn.policyRevision || approvalKey !== evidence.key
      || approvalSource(turn, callId)?.record !== source.record || source.record.card !== evidence.tool
      || entry.sessionId !== source.sessionId || entry.callId !== source.callId || entry.tool !== evidence.tool.name
      || (requestedAt !== undefined && requestedAt !== entry.at)) throw new AgentUnavailable('That question is no longer waiting for an answer.', 'approval-gone');
    const changed = decision === 'approve' && (!evidence.version || evidence.signature !== approvalSignature(evidence.tool)
      || evidence.version !== approvalVersion(turn.workspacePath, evidence.tool));
    turn.approvals.delete(callId);
    pending.delete(key);
    if (pending.size === 0 && questions.size === 0) scheduleIdleReap();
    try {
      await answerProposal(rt, entry, decision === 'approve' && !changed ? 'allowed-once' : 'rejected');
    } catch (e) {
      // The reply may have been lost after the action was accepted. Do not
      // submit it a second time or leave a tool waiting indefinitely.
      if (c.turn === turn && !turn.finished && !turn.stopping) await stop(chatId, { requestId: turn.requestId });
      throw new AgentUnavailable('Could not confirm your answer. Check the workspace before retrying.', 'approval-gone', e.message);
    }
    if (changed) throw new AgentUnavailable('The file or folder changed. Ask for a fresh edit to review.', 'approval-gone');
    return { ok: true };
  }

  /**
   * Stop one chat's turn. Resolves only once the turn has ended (or the wait times out), because the
   * Harness acknowledges a cancel as admitted, not as done.
   */
  /** What the chat holds now and the model's window, as the context plugin measures them (null when it cannot be read). */
  async function contextOf(runtime, sessionId) {
    try {
      const r = await runtime.gw.rpc('commands/execute', { agentId: sessionId, line: '/strata-context', submittedAttachments: [] });
      if (r?.result?.kind !== 'success') return null;
      const v = JSON.parse(String(r.result.text));
      return Number.isFinite(v.tokens) ? { tokens: Math.round(v.tokens), window: Number(v.window) > 0 ? Math.round(v.window) : 0 } : null;
    } catch { return null; }
  }

  /** The decision of context-fit.mjs for the message about to be sent, or null when the model server cannot count it. */
  async function fitCheck({ runtime, route, sessionId, fresh, carried, message }) {
    const inst = localInstances().find(i => i.id === route.instanceId);
    if (!inst || !(route.contextWindow > 0)) return null;
    if (carried.length < COUNT_ABOVE_CHARS) return null;
    const count = text => countTokens({ baseUrl: inst.baseUrl, key: inst.key, model: inst.modelId, text });
    let tokens = await count(carried);
    if (tokens == null) return null;
    const now = fresh ? null : await contextOf(runtime, sessionId);
    const window = now?.window || route.contextWindow;
    const pressure = now?.tokens ?? 0;
    // Where the Harness starts summarising by itself on this window (profile.mjs: the reply keeps its room, then the headroom;
    // STRATA_COMPACTION_THRESHOLD_RATIO moves the pressure fraction the same way the generated profile tells the Harness to).
    const reply = localOutputBudget(window);
    const threshold = compactionThreshold(window, reply);
    let verdict = decideFit({ window, pressure, messageTokens: tokens, threshold });
    // The earlier conversation carried into a fresh session is what pushed it over: send the message alone instead.
    if (verdict.action === 'too-large' && carried !== message) {
      const alone = await count(message);
      if (alone != null) return { ...decideFit({ window, pressure, messageTokens: alone, threshold }), tokens: alone, window, pressure, dropHistory: true };
    }
    return { ...verdict, tokens, window, pressure };
  }

  /**
   * Summarise the older part of a chat with the Harness's /compact and say what happened. Never throws.
   * ok:true carries the figures before and after; ok:false says why (nothing to summarise, busy, failed).
   */
  async function compactChat(runtime, sessionId, signal) {
    const before = await contextOf(runtime, sessionId);
    let result;
    try { result = (await runtime.gw.rpc('commands/execute', { agentId: sessionId, line: '/compact', submittedAttachments: [] }, { signal }))?.result; }
    catch (e) { return { ok: false, reason: /not.found|no such/i.test(String(e.message)) ? 'nothing' : 'failed', before, text: String(e.message ?? e) }; }
    const text = String(result?.text ?? '');
    log('agent · compact: ' + (result?.kind ?? 'none') + ' ' + text.slice(0, 140));
    if (result?.kind === 'success' && /^Compacted/i.test(text)) return { ok: true, before, after: await contextOf(runtime, sessionId) };
    if (result?.kind === 'success') return { ok: false, reason: 'nothing', before, text };
    if (/active compaction|not idle/i.test(text)) return { ok: false, reason: 'busy', before, text };
    // The Harness cannot make a summary smaller than what is left when the chat holds little beyond its first prompt: that is nothing to summarise, not a failure.
    const little = before && before.window > 0 && before.tokens - BASE_TOKENS < before.window * 0.25;
    return { ok: false, reason: little && /useful summary|not smaller/i.test(text) ? 'nothing' : 'failed', before, text };
  }

  /** The line in the chat that explains why the context meter fell: how full it was and how full it is. */
  function summarizedNote(before, after, window) {
    const w = after?.window || before?.window || window || 0;
    const pct = v => Math.max(0, Math.min(100, Math.round(100 * v.tokens / w)));
    const known = w > 0 && before && after;
    const template = known ? FIT_TEXT.summarized : FIT_TEXT.summarizedShort;
    const values = known ? [pct(before), pct(after)] : [];
    return { type: 'delta', own: true, text: '\n\n' + fill(template, values), key: template, values, noteReason: 'compacted' };
  }

  /** "/compact": summarise the older messages of this chat now, and say in plain words what happened. */
  async function compactCommand(options) {
    const { chatId, choice, signal } = options;
    allowWork(chatId);
    const c = chat(chatId);
    const say = (template, values = []) => sayKey(options, template, values);
    if (c.turn || c.starting) return say(FIT_TEXT.compactBusy);
    const known = sessionMap[chatId]?.sessionId;
    if (!known) return say(FIT_TEXT.noChatYet);
    let runtime;
    try { ({ rt: runtime } = await ensureRuntime(choice, signal)); } catch { return say(FIT_TEXT.compactFailed); }
    // The Harness runs /compact as turn events on this idle session. The watch for a turn the agent starts by itself (#6070) would take them for one,
    // follow it and keep the chat "still working" (the next message refused). It is closed for the summary and set again after it, so the summary's own events are past.
    const watched = !!c.wake;
    c.wake?.close(); c.wake = null;
    let done;
    c.holding = true;   // a restart of the Harness waits until the summary is done (busyChats)
    try { done = await compactChat(runtime, known, signal); }
    finally { c.holding = false; notifyIdle(); if (watched && !c.turn && !c.starting && rt === runtime && !c.wake) armWake(c, runtime, known); }
    if (done.ok) {
      const note = summarizedNote(done.before, done.after, 0);
      return sayKey(options, note.key, note.values, true);
    }
    if (done.reason === 'busy') return say(FIT_TEXT.compactBusy);
    if (done.reason === 'nothing') {
      const w = done.before?.window || 0;
      const pct = w > 0 && done.before ? Math.round(100 * done.before.tokens / w) : 0;
      return say(pct >= 60 ? FIT_TEXT.nothingFull : FIT_TEXT.nothingToSummarize, pct >= 60 ? [pct] : []);
    }
    return say(FIT_TEXT.compactFailed);
  }

  /** Summarise the older part of a session with the Harness's own /compact. Best effort: the next message compacts again by itself when it must. */
  async function compactSession(runtime, sessionId) {
    try {
      const r = await runtime.gw.rpc('commands/execute', { agentId: sessionId, line: '/compact', submittedAttachments: [] });
      log(`agent · compact after a stopped turn: ${r?.result?.kind ?? 'done'} ${String(r?.result?.text ?? '').slice(0, 120)}`);
    } catch (e) { log(`agent · compact after a stopped turn failed: ${e.message}`); }
  }

  async function stop(chatId, { waitMs = 20_000, requestId } = {}) {
    const c = chats.get(chatId);
    const turn = c?.turn;
    if (!turn && c?.admission?.probing && (requestId === undefined || requestId === c.admission.requestId)) {
      c.admission.finishCommand('cancelled');
      return { stopped: true, ended: 'cancelled-before-start', ms: 0 };
    }
    if (requestId !== undefined && requestId !== (turn?.requestId ?? c?.startRequestId)) return { stopped: false, reason: 'turn changed' };
    if (!turn && c?.starting) {
      const finished = c.startFinished.promise;
      if (c.holding && sessionMap[chatId]?.sessionId) retireSession(c, sessionMap[chatId].sessionId);
      c.startAbort.abort();
      await finished;
      return { stopped: true, ended: 'cancelled-before-start', ms: 0 };
    }
    if (!turn || !rt) return { stopped: false, reason: 'no active turn' };
    const t0 = Date.now();
    if (!turn.stopDeadline && !turn.finished) {
      turn.stopping = true;
      if (!turn.prompted) {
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
        const pauseSignal = AbortSignal.timeout(Math.min(waitMs, controlRpcMs, 3000));
        void (async () => {
          await beforeAbort(() => pauseGoal(runtime, turn.sessionId, chatId, pauseSignal), pauseSignal).catch(() => {});
          if (turn.finished) return;
          // Interrupt helpers before cancelling the parent, so their reports do not wake it again.
          await Promise.all(c.helperAdmissions ?? []);
          await Promise.allSettled([...turn.children.values()].filter(h => !h.done).map(h => turn.stopChild(h)));
          // A simultaneous send must reach the inbox before Stop clears it.
          await Promise.allSettled(turn.steerAdmissions);
          if (turn.finished) return;
          await cancel();
          if (!turn.finished && !turn.parentOpen && !turn.pendingSteers.size && turn.live && turn.endObserved && [...turn.children.values()].every(h => h.done)) {
            clearTimeout(turn.settleTimer);
            turn.settleTimer = after(300, () => {
              if (!turn.finished && !turn.parentOpen && [...turn.children.values()].every(h => h.done)) void turn.finish(null);
            });
          }
        })().catch(e => log(`agent · stop: ${e.message}`));
      }
    }
    const result = await turn.ended.promise;
    if (result.failure) return { stopped: false, ended: 'unconfirmed', reason: result.failure, ms: Date.now() - t0 };
    return { stopped: true, ended: result.reason?.kind ?? 'unknown', ms: Date.now() - t0 };
  }

  /** The turn running for a chat now, for a page that has just loaded; null when none. */
  function turnOf(chatId) {
    const c = chats.get(chatId);
    const t = c?.turn;
    if (!t && c?.admission?.probing) {
      return { chatId, requestId: c.admission.requestId, attached: !c.admission.signal?.aborted, starting: true, stopping: false, state: 'reserved', pending: [] };
    }
    if (!t && c?.starting && c.startRequestId && c.attachReady) {
      const stopping = c.startAbort.signal.aborted;
      return { chatId, requestId: c.startRequestId, attached: c.startAttached(), starting: true, stopping, state: stopping ? 'stopping' : 'reserved', pending: [] };
    }
    if (!t || t.finished) return null;
    // Report volatile phases from the actual runtime. A stale approval or
    // "running" state must never survive a host restart as a live request.
    const pending = pendingFor(chatId);
    const state = t.stopping ? 'stopping' : pending.length ? 'awaiting-approval'
      : t.live ? 'running' : t.promptedAt ? 'accepted' : t.prompted ? 'submitted' : 'reserved';
    return { chatId, sessionId: t.sessionId, requestId: t.requestId, attached: t.isAttached(), mode: t.mode, stopping: !!t.stopping, wake: t.wake, state, pending };
  }
  /** Chats whose reply to a turn the agent started by itself ended while no page was attached: [{ chatId, requestId }]. */
  function wokenTurns() { return [...chats.entries()].filter(([, c]) => !c.turn).flatMap(([chatId, c]) => (c.woken ?? []).filter(w => !w.taken).map(w => ({ chatId, requestId: w.requestId }))); }
  /** Every chat with a turn running. */
  function runningTurns() { return [...chats.keys()].map(turnOf).filter(Boolean); }

  /**
   * MCP and the session/follow stream travel independently. Wait briefly for the
   * matching call or approval event to reach its projector. A duplicate call ID
   * in another chat or a later turn cannot match the same session and sequence.
   */
  async function claimTool(origin, name) {
    const { sessionId, callId, seq } = origin ?? {};
    if (!sessionId || !callId || !Number.isSafeInteger(seq)) return null;
    for (let attempt = 0; attempt < 40; attempt++) {
      for (const [chatId, { turn }] of chats) {
        if (!turn || turn.stopping || turn.finished) continue;
        const child = turn.children.get(sessionId);
        const projector = turn.sessionId === sessionId ? turn.projector : child && !child.done ? child.cp : null;
        if (!projector) continue;
        const entry = projector.tools.get(callId);
        if (!entry || entry.seq < seq || entry.card.state === 'proposed') break;
        if (entry.seq !== seq || entry.claimed || entry.card.name !== name || entry.card.state !== 'running') return null;
        // A broad tool policy never grants consent to write durable memory.
        // Consume only the arguments of the exact one-time approval, never
        // a second copy supplied by the MCP transport.
        const mutatesMemory = name === 'mcp__strata-memory__memory_remember' || name === 'mcp__strata-memory__memory_forget';
        if (mutatesMemory && !entry.card.approved) break;
        entry.claimed = true;
        return {
          ...(mutatesMemory ? { memoryArgs: entry.card.args ?? {} } : {}),
          sessionId: chatId, workspacePath: turn.workspacePath, mode: turn.mode, history: turn.history,
          vision: turn.route.kind === 'local' && !!turn.route.vision,
        };
      }
      await new Promise(resolve => setTimeout(resolve, 25));
    }
    return null;
  }
  /**
   * Take a turn over from a new page. A running turn: the catch-up, then the live frames until it ends or the page leaves again. A turn that
   * ended while no page was there (`requestId` names it): its text, tool cards and closing frame once. null when there is nothing to take over.
   */
  function attach({ chatId, requestId = null, onFrame, signal }) {
    const c = chats.get(chatId);
    const turn = c?.turn;
    const startup = c?.admission?.requestId === requestId ? c.admission.ready : c?.startRequestId === requestId ? c.attachReady : null;
    if (!turn && requestId && startup) {
      // A reload during cold startup may arrive before the first session exists.
      const ended = startup.promise.then(ready => {
        if (signal?.aborted) return;
        if (!ready) {
          onFrame({ type: 'error', requestId, code: 'agent-start-interrupted', message: 'The assistant stopped before it could start this request.' });
          return;
        }
        return attach({ chatId, requestId, onFrame, signal })?.ended;
      });
      return { live: true, ended };
    }
    if (turn?.finished && turn.requestId === requestId) {
      // Performance counters can delay the terminal frame by a few hundred ms.
      const ended = turn.ended.promise.then(() => {
        if (!signal?.aborted) return attach({ chatId, requestId, onFrame, signal })?.ended;
      });
      return { live: true, ended };
    }
    if (turn && !turn.finished && typeof turn.reattach === 'function') {
      if (requestId && turn.requestId !== requestId) return null;
      turn.reattach({ onFrame, signal });
      return { ended: turn.ended.promise.then(() => undefined), live: true };
    }
    const last = requestId ? [c?.last, ...(c?.woken ?? [])].find(l => l && l.requestId === requestId && !l.evicted && !l.replayed) : null;
    if (!last) return null;
    last.taken = true;
    last.replayed = true;
    if (c.woken) c.woken = c.woken.filter(w => !w.taken);
    onFrame({ type: 'start', model: last.model, contextMax: last.contextMax, demo: false, remoteModel: last.remoteModel, agent: true, mode: last.mode, sessionId: last.sessionId, requestId: last.requestId, skills: [], resumed: true });
    onFrame({ type: 'resync', deliverables: last.files, content: last.content, reasoning: last.reasoning, ...(last.boundaries?.length ? { followUps: last.boundaries } : {}) });
    for (const frame of last.contextNotes ?? []) onFrame(frame);
    for (const message of last.followUps ?? []) onFrame({ type: 'agent-follow-up', message });
    for (const card of last.cards) onFrame({ type: 'agent-tool', tool: card });
    for (const agent of last.agents ?? []) onFrame({ type: 'agent', agent });
    for (const frame of last.closingNotes ?? []) onFrame(frame);
    if (last.terminal) onFrame(last.terminal);
    if (!c?.turn) {
      evictLastPayload(last);
      const li = lastLru.indexOf(chatId);
      if (li >= 0) lastLru.splice(li, 1);
    }
    return { ended: Promise.resolve(), live: false };
  }
  function pendingFor(chatId) {
    const sessionId = sessionMap[chatId]?.sessionId;
    const turn = chats.get(chatId)?.turn;
    const helpers = turn?.children;
    return [...pending.values()].filter(p => p.sessionId === sessionId || helpers?.has(p.sessionId))
      .map(p => {
        const callId = p.sessionId === sessionId ? p.callId : `${p.sessionId}:${p.callId}`;
        return { callId, tool: p.tool, reason: p.reason, at: p.at, approvalKey: turn?.approvals.get(callId)?.key };
      });
  }

  /** Every chat that has an approval waiting, for the task board: the chat, its working folder and what is waiting (same items as pendingFor). */
  function pendingAll() {
    if (!pending.size) return [];
    return Object.keys(sessionMap).map(chatId => ({ chatId, folder: sessionMap[chatId]?.cwd ?? null, pending: pendingFor(chatId) })).filter(c => c.pending.length);
  }

  // A preparation belongs to this host lifetime. Concurrent windows and the installer
  // share its result, including an unconfirmed stop. A new host starts a new check.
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
   * The update did not end in an app install (a Control-only update, a failed or cancelled one): this host keeps running, so agent work must work again (#7099).
   * Without this the pause held until the next host start and every chat turn failed with "Agent work is paused for the Strata update".
   * It undoes what prepareForUpdate set: the in-memory pause, the cached preparation and the marker file the Harness reads to refuse its tools. The saved
   * checkpoint stays on disk. Chats the preparation had stopped stay stopped; the next turn starts a new Harness. Never call it after the app installer
   * took over: that restart is what the pause is for.
   */
  async function resumeAfterUpdate() {
    if (!updatePaused && !preparation) return { resumed: false };
    // A preparation still stopping helpers settles first, so it cannot set the marker again after this clears it.
    try { await preparation; } catch { /* a stop that was never confirmed ends here too */ }
    updatePaused = false;
    preparation = undefined;
    try { rmSync(pauseMarker, { force: true }); } catch (e) { log(`agent · the update pause marker could not be removed: ${e?.message ?? e}`); }
    log('agent · work resumed: the update did not restart Strata');
    return { resumed: true };
  }

  async function checkpointAndStop() {
    mkdirSync(checkpointDir, { recursive: true, mode: 0o700 });
    writeFileSync(pauseMarker, '', { mode: 0o600 });
    const targets = [...chats.values()];
    for (const c of targets) if (c.admission?.probing) c.admission.finishCommand('cancelled');
    // updatePaused blocks new submissions. Wait for the bounded requests
    // already in flight so their helpers are covered by the same checkpoint.
    await Promise.all(targets.flatMap(c => [...(c.helperAdmissions ?? [])]));
    const turns = targets.map(c => ({ c, turn: c.turn, starting: c.starting, idle: activeIdleHelpers(c) }));
    const snapshot = () => turns.map(({ c, turn }) => ({
      chatId: c.id, sessionId: sessionMap[c.id]?.sessionId, cwd: c.wakeOptions?.workspacePath ?? sessionMap[c.id]?.cwd,
      plan: plans.get(c.id), queue: queueView(c.id), parent: turn?.updateSnapshot() ?? c.last ?? null
    }));
    const before = structuredClone(snapshot());
    const folders = [...new Set(before.map(s => s.cwd).filter(Boolean))];
    const receipts = [];
    const gitState = () => Promise.all(folders.map(workspaceState));

    const until = async (check, ms, reason) => {
      const end = Date.now() + ms;
      while (!check()) {
        if (Date.now() >= end) throw new Error(reason);
        await new Promise(resolve => setTimeout(resolve, 25));
      }
    };
    try {
      await saveCheckpoint(checkpointDir, 'before', { at: new Date().toISOString(), chats: before, workspaces: await gitState() });
      // Some children may already have finished during the Git snapshot. Include
      // their own terminal event in the receipt just as for interrupted children.
      const acknowledged = new Set();
      for (;;) {
        const helpers = turns.flatMap(({ c, turn, idle }) => [
          ...[...(turn?.children.values() ?? [])].map(child => ({ c, turn, child })),
          ...idle.map(child => ({ c, child })),
        ]).filter(({ child }) => !acknowledged.has(child));
        if (!helpers.length) break;
        const results = await Promise.allSettled(helpers.map(async ({ c, turn, child }) => {
          const receipt = { chatId: c.id, helperId: child.id, confirmed: false };
          receipts.push(receipt);
          if (!child.done) await beforeAbort(() => turn ? turn.stopChild(child) : interruptChild(rt, child.parentSessionId, child.id), AbortSignal.timeout(helperStopMs));
          await until(() => child.confirmedEnd, helperStopMs, 'Helper did not confirm its stop: ' + child.id);
          receipt.confirmed = true;
          acknowledged.add(child);
        }));
        const refused = results.filter(result => result.status === 'rejected');
        if (refused.length) throw new Error(refused.map(result => result.reason.message).join(', '));
      }
      const parentStops = await Promise.allSettled(turns.map(async ({ c, turn, starting: wasStarting }) => {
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
      const failedParents = parentStops.filter(result => result.status === 'rejected');
      if (failedParents.length) throw new Error(failedParents.map(result => result.reason.message).join(', '));
      if (starting) await beforeAbort(() => starting, AbortSignal.timeout(startTimeoutMs));
      await until(() => targets.every(c => !c.starting && !busy(c)), controlRpcMs, 'An agent session is still busy.');
      for (const { turn } of turns) {
        if (turn && [...turn.children.values()].some(child => !acknowledged.has(child) || !child.confirmedEnd)) throw new Error('A helper has no confirmed end event.');
      }
      const harness = rt?.hp;
      await closeRuntime();
      // A record left by an app that was killed has no running Harness of this host behind it: it is cleared as the next start would clear it, and only a Harness of ours that is really still there refuses the update.
      const stale = harness?.running ? { live: true } : await settleStaleAgent(join(root, 'harness.pid'));
      if (stale.live || existsSync(join(root, 'harness.pid'))) throw new Error('The Harness process has no confirmed exit.');
      if (stale.pid) log(`agent · stopped a leftover Harness process (pid ${stale.pid}) before the update`);
      const checkpoint = await saveCheckpoint(checkpointDir, 'ready', { at: new Date().toISOString(), chats: snapshot(), workspaces: await gitState(), receipts });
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
    // At gateway boot the restoring request is waiting for us in ensureRuntime.
    // No turn has been admitted on that process yet.
    if (!rpc && (isRunning(chatId) || pendingFor(chatId).length)) throw new AgentUnavailable('Stop this chat first.', 'turn-active');
    if (!rpc && !rt?.hp.running) return false;
    const runtime = rt;
    await setArchived(rpc ?? ((name, args) => boundedRpc(runtime, name, args)), id, paused);
    const c = chats.get(chatId);
    if (paused && c) { c.wake?.close(); c.wake = null; }
    return true;
  }

  // Never stop a different chat to perform deletion. While the process is
  // offline, new launches queue behind the maintenance operation.
  async function whenOffline(work) {
    if (maintenance || starting || preparation || (rt && !canReapRuntime())) return false;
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

  async function closeRuntime() {
    // Stop can cancel a chat while the shared process is still launching. Wait for
    // that launch to settle so the child cannot outlive this bridge.
    if (!rt && starting) await starting.catch(() => {});
    clearIdleReap();
    for (const c of chats.values()) { c.wake?.close(); c.wake = null; }
    const r = rt; rt = null;
    if (r) { r.events?.close(); r.gw.close(); await r.hp.stop(); }
  }

  async function close() {
    try { await closeRuntime(); } finally { ownership.close(); receipts.close(); }
  }

  function isRunning(chatId) {
    const c = chats.get(chatId);
    return !!(c && (c.admission || c.starting || busy(c)));
  }
  function detachChat(chatId) {
    const c = chats.get(chatId);
    if (c) {
      c.wakeOptions = null;
      c.wake?.close();
      for (const helper of c.idleHelpers?.values() ?? []) helper.close?.();
      for (const payload of [c.last, ...(c.woken ?? [])]) evictLastPayload(payload);
    }
    const li = lastLru.indexOf(chatId);
    if (li >= 0) lastLru.splice(li, 1);
    queues.delete(chatId);
    chats.delete(chatId);
    scheduleIdleReap();
  }

  /** Detach only. Scheduled tasks and trials have no reusable conversation. */
  function forget(chatId) {
    if (isRunning(chatId) || !ownership.health().ok) return false;
    if (/^(task|timeskip):/.test(chatId)) {
      if (!ownership.release(chatId, ownership.owned(chatId))) return false;
      receipts.purge(chatId);
    } else ownership.retire(chatId);
    detachChat(chatId);
    return true;
  }

  /** Only the purge worker may release an exact, inactive ownership set. */
  function releaseSessions(chatId, ids) {
    if (isRunning(chatId) || pendingFor(chatId).length) return false;
    const owned = ownership.owned(chatId);
    if (owned.length !== ids.length || owned.some(id => !ids.includes(id))) return false;
    plans.clear(chatId);
    if (!ownership.release(chatId, ids)) return false;
    detachChat(chatId);
    return true;
  }

  function helperState(chatId, helperId) {
    const c = chats.get(chatId);
    return c?.turn?.children.get(helperId)?.cp.agent()
      ?? c?.idleHelpers?.get(helperId)?.cp.agent()
      ?? c?.last?.agents?.find(a => a.id === helperId)
      ?? null;
  }

  return {
    whenOffline, archiveSession, closeRuntime, releaseSessions, ownedSessions: ownership.owned, sessionOwner: ownership.owner, sessionInventory: ownership.inventory, sessionHealth: ownership.health,
    reserveRequest, purgeReceipts: receipts.purge, requestReceipt: receipts.receipt, prepareForUpdate, resumeAfterUpdate, compactCommand, messageHelper, stopHelper, helperState, answerQuestion, goalState, goalControl, harnessDir, status, turnOf, runningTurns, wokenTurns, attach, runTurn, goalCommand, planCommand, researchCommand, llmTarget, noteToolMarker, setPlanBriefing, resetSession, reopenPlan, skipStep, planGoal, planControl, planState, steerMessage, queueMessage, cancelQueued, takeQueue, forget, approve, setMode, stop, pendingFor, pendingAll, claimTool, close, sessionOf: chatId => sessionMap[chatId]?.sessionId ?? null, chatIdOfSession: chatOfSession, workingFolder: chatId => sessionMap[chatId]?.cwd ?? null, isRunning, _debug: () => ({ rt, sessionMap, chats }),
  };
}

/** A goal that stopped by itself, in words. */
export function plainBlocker(reason) {
  if (!reason) return 'it could not go on.';
  if (reason.code === 'round-limit') return 'it worked for the most steps it was allowed. Type /goal clear, then start a new goal to go on.';
  return String(reason.message ?? 'it could not go on.');
}

/** What a goal run says when it ends. */
export function goalEnding(view) {
  if (view.phase === 'complete') return '\n\n*The goal is complete.*';
  if (view.phase === 'blocked') return `\n\n*The goal stopped: ${plainBlocker(view.blockedReason)}*`;
  if (view.phase === 'paused') return '\n\n*The goal is paused. Type /goal resume to go on.*';
  return '';
}

/** A goal request the Harness refused, as a sentence. */
export function plainGoalError(e) {
  const message = String(e?.message ?? e);
  if (/already|unfinished|current goal/i.test(message)) return 'This chat already has a goal that is not finished. Type /goal edit to change it, /goal clear to remove it, or /goal to see it.';
  if (/GOAL_NONE|no goal/i.test(message) || e?.code === 'goal-none') return 'There is no goal to continue. Start one with /goal followed by what you want done.';
  if (/objective/i.test(message)) return 'A goal needs a few words about what you want done, for example: /goal make every test pass.';
  return 'The goal could not be changed right now. Try again in a moment.';
}

/** The Harness session of a chat that existed before the agent did (or moved folders) knows nothing; carry a bounded summary including prior tool actions. */
export function withEarlierConversation(history, message) {
  return conversationHandoff(history, message).prompt;
}


/** Local routes precede network providers in the profile and its key table. */
export function activeLocalTarget(profile, key, instances) {
  const index = profile.routes.findIndex(r => r.kind === 'local' &&
    (r.route === key || Object.values(r.shaped ?? {}).includes(key)));
  if (index < 0) return null;
  const route = profile.routes[index];
  const base = profile.shapeTargets[route.shaped?.[0]];
  if (!base) return null;
  const live = instances.find(i => i.id === route.instanceId);
  return live && live.modelId === route.modelId && live.baseUrl === base &&
    (live.key || 'strata-local') === profile.env['STRATA_LOCAL_KEY_' + index] ? base : null;
}
