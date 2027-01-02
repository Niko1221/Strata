/**
 * What goes to the model, and when a summary comes. Loaded by absolute path from the profile.
 *   1. The Harness prices a chat at 4 characters a token; code, logs and JSON are about twice as dense. The token meter is corrected here by the prompt size that the model server
 *      reports with each answer. Automatic compaction, /compact and the meter in the app all read it.
 *   2. A summary request can be bigger than the window. It goes out in pieces that fit, each one building on the summary before it; a piece that is still refused is halved.
 *   3. The adapter of each route is wrapped once: it sends the history as it is worded here, and allows a longer reply.
 */
import { existsSync } from 'node:fs';
import { randomUUID } from 'node:crypto';
import { createRequire } from 'node:module';
import { dirname, join } from 'node:path';
import { pathToFileURL } from 'node:url';
import { projectResults, storedPreview } from './strata-results.mjs';
import { taskContinuity } from '../task-continuity.mjs';
import { optimizeContext, savedContextOptimizer } from '../context-optimizer.mjs';
import { replyCap } from '../reply-cut.mjs';
import { argumentError } from '../tool-args.mjs';
import { recoverDeadReplies } from '../dead-reply.mjs';
import { withoutLostCalls } from '../written-calls.mjs';
import { guardGoals, refuseUnknownTools } from '../goal-guards.mjs';
import { askForNews, countTokens, densityOf, estimateMessage, estimateTools, isContextOverflow, keptThinking, MAX_DENSITY, pressureNow, promptTokensOf, shortenThinking, splitMessages, summaryBudget, usageOfEvent, WINDOW_SLACK, withSummaryLanguage } from '../context-budget.mjs';
import { HELPER_WORDS } from '../preset.mjs';
import { manyServerTools, openedTools, SMALL_WINDOW, toolList } from '../small-window.mjs';
import { extractMcpServerTools, filterToolsForSession, readDisabledServersForSession, writeMcpToolsCache } from '../mcp-chat-toggles.mjs';
import { olderHalf, PICTURE_LEFT_OUT } from '../../chat-images.mjs';
import { callName, reasonOf, wholeSigns } from './strata-stream-repair.mjs';

export const name = 'strata-context';

/** Routes of models on this computer (profile.mjs): `strata-local`, `strata-local-<id>` and their `~s<budget>` copies. */
const isLocalRoute = provider => typeof provider === 'string' && provider.startsWith('strata-local');
export const inject = ['tokenMeter', 'llm'];

/** A rough price of a picture: 28 x 28 pixels a token, at most 4,096. */
const pictureTokens = attachment => Math.min(4096, Math.ceil((attachment?.width || 1024) / 28) * Math.ceil((attachment?.height || 1024) / 28));

/** The request, copied only when its messages changed. */
const withMessages = (options, messages) => (messages.length === options.messages.length && messages.every((m, i) => m === options.messages[i]) ? options : { ...options, messages });
const has = (tools, name) => tools?.some(t => t.name === name);

/** Session -> { real, estimated, told } of the last measured answer. */
const samples = new WeakMap();
const MAX_TRACKED_SESSIONS = 256;
const setBounded = (map, key, value, max = MAX_TRACKED_SESSIONS) => {
  if (!key) return;
  if (map.has(key)) map.delete(key);
  map.set(key, value);
  while (map.size > max) {
    const oldest = map.keys().next().value;
    if (oldest === undefined) break;
    map.delete(oldest);
  }
};
const wrapped = new WeakSet();

/** An answer as it goes to a model: its thinking only to the provider and model that wrote it, word for word. A stopped reply has no replay state, its thinking would go out as spoken text. */
function answerFor(route, message) {
  const source = message?.source;
  if (message?.role !== 'assistant' || !source?.provider || !source.model || !route?.provider || !route.model
      || (source.provider === route.provider && source.model === route.model && source.replayState !== undefined)) return message;
  const content = message.content.filter(block => block.type !== 'reasoning'), { replayState, ...neutral } = source;
  return content.length === message.content.length && replayState === undefined ? message : { ...message, content, source: neutral };
}
export function projectForeignReasoning(options) {
  if (!Array.isArray(options?.messages)) return options;
  return withMessages(options, options.messages.map(m => answerFor(options, m)).filter((m, i) => m === options.messages[i] || m.content.length));
}

const goalMessage = m => m.role === 'user' && m.source?.kind === 'goal' && m.source.goalId;
/** After a summary the round's own message is gone and the checkpoint carries the goal (strata-compaction.mjs, carriedFacts). */
const goalKept = m => m.source?.kind === 'compact-checkpoint' && m.content?.some(b => /^Goal \(goal_id /m.test(b.text ?? ''));
/** A goal round names its id and revision, so a finished goal is reported without a get_goal call first. */
export function nameGoal(options) {
  if (options?.purpose !== undefined || !options?.messages?.some(goalMessage)) return options;
  return { ...options, messages: options.messages.map(m => !goalMessage(m) ? m : { ...m, content: m.content.map((b, i) => i || b.type !== 'text' ? b
    : { ...b, text: b.text.replace(/<\/goal_round>\s*$/, `For update_goal: goal_id ${m.source.goalId}, revision ${m.source.revision}. No get_goal call is needed.\n</goal_round>`) }) }) };
}
/** Refusals of the Harness that tell a person what to do, said for the model. "Go on without it" alone sent it to the shell with the same write (6 of 6 answers; now 0 of 10). */
const REFUSED = [
  [/ReplaceFileW \w+ \(Win32 3[23]\)|EBUSY: resource busy or locked, \w+/, 'Nothing was changed, because another program holds this file open. Try once more; if it is still held, tell the person which file to close'],
  [/ReplaceFileW \w+ \(Win32 5\)/, 'Nothing was changed, because this file is write-protected. Ask the person before you take that away'],
  [/EINVAL: invalid argument, mkdir '[^]*\.tmpdir'/, 'Nothing was written, because Windows does not allow such a name: no : * ? " < > | and no line break or tab. In a path write / or a doubled back slash.'],
  [/spawn ENAMETOOLONG/, 'Nothing was run, because the command is too long for Windows (32,000 characters). Put the text into a file with write, then run a short command.'],
  [/approval for tool "[^"]*" was cancelled/, 'The person said yes, but the file or folder had changed since the question was shown, so nothing ran. Read it again, then make the call again so that it fits what is there now.'],   // agent-bridge.mjs, approve
  [/tool "[^"]*" requires approval, but no approval channel is available/, 'Nobody is here to allow this, so nothing ran. Do not do it in another way: that needs the same yes. Do the rest of the task, and say in your answer what was not done.'],
  [/sandbox mode "[^"]*" is requested but no sandbox backend is usable[^]*/, 'Commands cannot run here, because this computer has no sandbox for them. Nothing ran. Work with the file tools, and say what you could not check.'],
];
const UNKNOWN_TIMES = /^(?:Browser time zone for this request|Elapsed since the preceding model-visible message): unavailable\..*\n?/gm;   // the line above them names the zone
/** A call that providers refuse: a name from an old log, or half a sign that the model wrote as an escape. Arguments are JSON inside the JSON of the request, so the fetch of strata-stream-repair.mjs does not see it. */
const refusable = b => b.type === 'tool-call' && (callName(b.name) !== b.name || wholeSigns(b.arguments) !== b.arguments);
/**
 * What the Harness says, as this app means it; the log keeps the original. The Harness joins the text parts of a message without a space ("...calls the function openYour parent
 * agent id is"): an empty line parts them. The mode that a chat begins with is no change by the person. A refusable call is put in order.
 */
export function inOurWords(options) {
  if (!Array.isArray(options?.messages)) return options;
  const from = options.messages.findIndex(m => m.role === 'assistant' || m.source?.kind === 'compact-checkpoint');
  const messages = options.messages.filter((m, i) => m.source?.kind !== 'user-approval' || (from >= 0 && i > from)).map(m => {
    if (m.content.some(refusable)) return { ...m, content: m.content.map(b => (refusable(b) ? { ...b, name: callName(b.name), arguments: wholeSigns(b.arguments) } : b)) };
    if (!(m.role === 'user' || (m.role === 'tool' && m.isError))) return m;
    let before = '', changed = false;
    const content = m.content.map(b => {
      let text = b.type === 'text' ? b.text : '';
      if (m.role === 'tool') for (const [words, ours] of REFUSED) text = text.replace(words, ours);
      else if (m.source?.kind === 'time-context') text = text.replace(UNKNOWN_TIMES, '');
      else if (text && before && !/\s$/.test(before) && !/^\s/.test(text)) text = '\n\n' + text;
      if (b.type !== 'text' || b.text) before = text;
      if (b.type !== 'text' || text === b.text) return b;
      changed = true;
      return { ...b, text };
    });
    return changed ? { ...m, content } : m;
  });
  return withMessages(options, messages);
}
/** The paragraph about helpers stands only beside their tools. Where find_tools can bring them in (`hidden`), one line says so. */
function helperWords(next, hidden) {
  const system = next.messages?.[0];
  if (has(next.tools, 'subagent') || system?.role !== 'system') return next;
  const line = hidden && has(next.tools, 'find_tools') ? 'Helpers: find_tools("subagent") gives you the tools to start one, to write to it and to stop it.' : '';
  const change = text => text.replace('\n\n' + HELPER_WORDS, line && '\n\n' + line);
  return { ...next, messages: [{ ...system, content: system.content.map(b => (b.type === 'text' ? { ...b, text: change(b.text) } : b)) }, ...next.messages.slice(1)] };
}

export function apply(ctx, config = {}) {
  const pauseFile = process.env.STRATA_UPDATE_PAUSE_FILE;
  const paused = () => pauseFile && existsSync(pauseFile);
  const pauseReason = 'Agent work is paused for the Strata update.';
  if (pauseFile) ctx.on('tools/pre-execute', (exec, next) => paused() ? { kind: 'deny', reason: pauseReason } : next());
  // The prompt is the persona and what connected tool servers say about themselves; the Harness's own guidance stays out (preset.mjs).
  ctx.on?.('system-prompt/assemble', async (assembly, context, next) => {
    const done = await next();
    if (!done.sections?.some(s => /persona/i.test(s.name) && s.text)) return done;
    return { ...done, sections: done.sections.filter(s => /persona/i.test(s.name) || (/^mcp(?::|-resource-servers$)/.test(s.name) && s.text)).map(s => (s.name.startsWith('mcp:') && s.text.length > 1000 ? { ...s, text: s.text.slice(0, 1000) + '…' } : s)) };
  });
  ctx.on?.('tools/pre-execute', (exec, next) => typeof exec.arguments === 'string'
    ? { kind: 'deny', reason: `The tool arguments are not complete JSON (${argumentError(exec.arguments)}), so nothing was run. Write the whole call again. Long text: write it in smaller parts.` } : next(), { prepend: true });
  recoverDeadReplies(ctx);
  refuseUnknownTools(ctx, session => sentTools.get(String(session?.id ?? '')));
  guardGoals(ctx);
  const meter = ctx.tokenMeter;
  const llm = ctx.llm;
  const optimizer = savedContextOptimizer(config.contextOptimizer);
  const bySessionId = new Map();
  // Raised after an overflow, only for the session that saw it.
  const careful = new Map();
  // Chats that work right now -> whether it is a branch. A branch gets no previews: result_range reads only what the session itself wrote.
  const active = new Map();
  /** Per-session optimizer state so concurrent chats never block or overwrite each other's optimizer telemetry. */
  const optimizingSessions = new Set();
  const lastOptimizationBySession = new Map();
  const log = (level, text) => { try { ctx.logger?.[level]?.(`strata-context: ${text}`); } catch { /* logging never blocks */ } };
  const fromHarness = name => import(pathToFileURL(createRequire(pathToFileURL(process.argv[1])).resolve(name)).href);
  /** A skill as its tool gives it now: the person may have rewritten it. null: it is switched off or gone. */
  const skillText = async (name, agent, signal) => {
    const skills = ctx.get('skills'), at = { cwd: await ctx.get('workingDirectory').ensure(agent, signal), signal, scope: agent }, skill = await skills.get(name, at);
    if (!skill && !(await skills.snapshot(at)).complete) return undefined;   // a folder could not be read
    return skill ? (await fromHarness('@deepseek-ai/dsh-skill')).renderSkillContent(skill) : null;
  };
  const continuity = taskContinuity(skillText);
  ctx.on?.('agent/pre-step', continuity.preStep);
  const sentTools = new Map();   // session -> the tool list of its last chat request
  const mcpToolsCacheFile = config.chatMcpTogglesFile ? join(dirname(config.chatMcpTogglesFile), 'mcp-tools-cache.json') : null;
  let lastMcpToolsSig = '';
  const publishMcpTools = (list, replace = false) => {
    if (!mcpToolsCacheFile || !Array.isArray(list)) return;
    try {
      const grouped = extractMcpServerTools(list);
      if (!replace && !Object.keys(grouped).length) return;
      const sig = JSON.stringify(grouped);
      if (sig === lastMcpToolsSig) return;
      lastMcpToolsSig = sig;
      writeMcpToolsCache(mcpToolsCacheFile, grouped, { replace });
    } catch { /* best-effort telemetry cache */ }
  };
  if (mcpToolsCacheFile) {
    try {
      ctx.inject?.(['tools'], toolCtx => {
        const syncRegistered = () => {
          const collected = [];
          try {
            const globalList = toolCtx.tools?.list?.() ?? [];
            for (const item of globalList) {
              if (typeof item === 'string') {
                const def = toolCtx.tools?.get?.(item);
                collected.push(def ?? { name: item });
              } else if (item) collected.push(item);
            }
          } catch { /* tools.list() may require an agent in some Harness versions */ }
          let agents = [];
          try { agents = ctx.get?.('agents')?.list?.() ?? []; } catch { agents = []; }
          for (const agent of agents) {
            try {
              const schemas = toolCtx.tools?.schemas?.(agent);
              if (Array.isArray(schemas) && schemas.length) { collected.push(...schemas); continue; }
              const list = toolCtx.tools?.list?.(agent) ?? [];
              for (const item of list) {
                if (typeof item === 'string') collected.push(toolCtx.tools?.get?.(item, agent) ?? { name: item });
                else if (item) collected.push(item);
              }
            } catch { /* next tools/change will sync */ }
          }
          if (collected.length) publishMcpTools(collected, false);
        };
        ctx.on?.('tools/change', syncRegistered);
        syncRegistered();
      });
    } catch { /* optional tools service */ }
  }
  const withHelpers = new Set();   // sessions that have helpers: a summary request comes with the short list only
  const heldBack = new Map(), viewKey = Symbol.for('strata.requestView');
  const idOf = options => String(options.sessionId ?? '');
  const sessionOf = id => { try { return ctx.get?.('agents')?.get?.(id)?.session; } catch { return undefined; } };
  /** The request as the view of the route words it, with a short tool list in a small window, and with more tools than most providers take. A larger local window leaves out many tools of tool servers. */
  const viewOf = (options, window, session = sessionOf(options.sessionId)) => {
    if (has(options.tools, 'subagent')) withHelpers.add(idOf(options));
    const shown = llm[viewKey]?.(options) ?? options;
    if (!shown.tools?.length) return shown;
    const small = window > 0 && window <= SMALL_WINDOW || shown.tools.length > 128;
    if (!small && !(isLocalRoute(options.provider) && manyServerTools(shown.tools, window))) return shown;
    // A goal round must be able to report its end: these two count as used.
    const goal = options.messages?.some(m => goalMessage(m) || goalKept(m)) ? [{ names: ['get_goal', 'update_goal'], used: true }] : [];
    return { ...shown, tools: toolList(options.tools, shown.tools, { window, small, opened: [...goal, ...openedTools(session)], helper: session?.header?.origin === 'subagent' }) };
  };
  /** The answers that a summary left in place keep only the beginning of their thinking. */
  const withShortThinking = options => {
    const kept = keptThinking(sessionOf(options.sessionId));
    return kept.size ? { ...options, messages: options.messages.map(m => shortenThinking(m, kept.get(m.id))) } : options;
  };
  /** What the chat's view does not send of the tools of the header, in the price of the Harness. Before the first request of this process the view is asked without a history. */
  const heldOf = (session, header) => {
    const known = heldBack.get(String(session?.id ?? ''));
    if (known !== undefined) return known;
    try {
      const h = header ?? session?.requestHeader?.();
      if (!h?.tools?.length) return 0;
      return Math.max(0, estimateTools(h) - estimateTools(viewOf({ ...h.config, sessionId: session.id, messages: [], tools: h.tools }, session.requestContext?.()?.contextWindow, session)));
    } catch { return 0; }
  };
  const previews = options => (active.get(options.sessionId) ? options : projectResults(options));
  const clearSample = session => {
    samples.delete(session);
    for (const known of [heldBack, withHelpers, sentTools, bySessionId, careful]) known.delete(String(session.id ?? ''));
  };
  ctx.on?.('session/disposed', session => {
    clearSample(session);
    active.delete(session.id);
    for (const known of [unbound, leftOut, faults]) known.delete(String(session.id));
    lastOptimizationBySession.delete(String(session.id));
  });
  ctx.on?.('agent/status', ({ agent, status }) => {
    if (status === 'running') active.set(agent.session.id, agent.session.inheritedEventCount > 0);
    else active.delete(agent.session.id);
  });

  // 1. The measured size of the prompt.
  if (meter && typeof meter.measure === 'function' && !wrapped.has(meter)) {
    wrapped.add(meter);
    const whole = meter.measure;
    /** The Harness prices the log. Here counts what travels: the preview of a result, the beginning of kept thinking, no thinking of a stopped reply or another model, no tool that the view holds back. */
    const original = function (session, requestHeader) {
      const m = whole.call(this, session, requestHeader), header = requestHeader ?? session.requestHeader?.();
      const held = heldOf(session, header), last = m.nodes.findLastIndex(n => session.eventAt?.(n.seq)?.type === 'assistant/message');
      const kept = keptThinking(session), noAnswerSince = kept.has(session.eventAt?.(m.nodes[last]?.seq)?.data?.message?.id);
      let saved = 0, since = 0;
      const nodes = m.nodes.map((n, i) => {
        const event = session.eventAt?.(n.seq), message = event?.data?.message, text = storedPreview(session, event);
        const answer = answerFor(header?.config, message), shown = text ? { ...message, content: [{ type: 'text', text }] } : shortenThinking(answer, kept.get(message?.id));
        if (shown === message) return n;
        const less = Math.max(0, estimateMessage(message) - estimateMessage(shown));
        // The server's count of the last answer holds that answer whole, also what it thought before Stop.
        saved += less; if (i >= last || (noAnswerSince && !text && answer === message)) since += less;
        return { ...n, tokens: Math.max(1, n.tokens - less), heuristicTokens: Math.max(1, n.heuristicTokens - less) };
      });
      if (!saved && !held) return m;
      const surfaceTokens = m.surfaceTokens - saved, priced = surfaceTokens + estimateTools(header) - held;
      // A total that rests on the server's own count of the last prompt never held them; only what came after it did.
      return { ...m, nodes, surfaceTokens, totalTokens: Math.max(0, m.baseline?.kind === 'usage' ? Math.max(priced, m.totalTokens - since) : priced) };
    };
    meter.measure = function measure(session, requestHeader) {
      const m = original.call(this, session, requestHeader);
      const sample = samples.get(session);
      if (!sample) return m;
      const now = m.surfaceTokens + estimateTools(requestHeader ?? session.requestHeader?.()) - heldOf(session, requestHeader);
      const total = pressureNow({ sample, now });
      if (total <= m.totalTokens) return m;
      const density = densityOf(sample.real, sample.estimated);
      return { ...m, totalTokens: total, nodes: m.nodes.map(n => ({ ...n, tokens: Math.ceil(n.tokens * density) })) };
    };
    ctx.on('session/event', (session, event) => {
      if (event.type === 'compaction/end' && !event.data?.error) continuity.refresh(session);
      if (event.type === 'model/selection') {
        // The previous prompt was rendered for a different model or adapter.
        clearSample(session);
        lastOptimizationBySession.delete(String(session.id));
        return;
      }
      if (event.type !== 'assistant/message') return;
      const told = promptTokensOf(usageOfEvent(event));
      if (!(told > 0) && samples.get(session)?.told) return;
      try {
        // That request saw the conversation without this answer.
        const m = original.call(meter, session);
        const heuristic = m.nodes.reduce((n, x) => n + (x.seq === event.seq ? 0 : x.tokens), 0);
        const estimated = heuristic + estimateTools(session.requestHeader?.()) - heldOf(session);
        if (!(estimated > 0)) return;
        // A server that never says how much it read: the density comes from our own count.
        const text = told > 0 ? '' : JSON.stringify(m.nodes.map(n => session.deriveEventMessage(session.eventAt(n.seq))?.content));
        const sample = { told: told > 0, real: told > 0 ? told : estimated * countTokens(text) * 4 / text.length, estimated };
        samples.set(session, sample);
        if (session.id) setBounded(bySessionId, String(session.id), sample);
      } catch (e) { log('warn', `could not record a measurement: ${e.message}`); }
    });
  }

  // 2. A summary request that fits the window.
  if (llm && typeof llm.stream === 'function' && !wrapped.has(llm)) {
    wrapped.add(llm);
    const original = llm.stream;
    llm.stream = function stream(options) {
      if (paused()) throw new Error(pauseReason);
      if (options?.purpose !== 'compaction') return original.call(this, options);
      prepared(options.provider);   // right after a start a summary comes before any other request
      return summaryStream.call(this, options, original);
    };
  }

  // 3. A reply that has room to finish. The output budget of the profile is what compaction sets aside for a reply (it reads it from the request header). As the ceiling of each request it
  // cut a thinking model in the middle of a long file, and the turn ended with no file and no word. So the header stays and the request may produce more (replyCap). The agent loop checks
  // the request against its header, then calls the adapter's `streamWithSnapshot`: the ceiling is raised there. A Harness that renames it leaves the ceiling as it was; the test with the
  // real Harness fails then.
  if (llm && typeof llm.prepareCall === 'function' && !wrapped.has(llm.prepareCall)) {
    const original = llm.prepareCall;
    const prepare = async function prepareCall(config, signal, configure) {
      if (paused()) throw new Error(pauseReason);
      prepared(config?.provider);
      return original.call(this, config, signal, configure);
    };
    wrapped.add(prepare);
    llm.prepareCall = prepare;
  }
  // A request is sent once more when Claude refused the thinking blocks of an edited history, a provider named its own output limit, or a server refused the pictures.
  const raised = new WeakSet();   // the adapters that are prepared
  const blockId = message => JSON.stringify(message.source?.replayState ?? null);
  const ceilings = new Map();   // provider/model -> the most output tokens the provider said it allows
  /** The maximum that a refusal names: OpenAI "supports at most N completion tokens", Anthropic "max_tokens: M > N, which is the maximum allowed number of output tokens". */
  const namedCeiling = (text, asked) => { const n = Number(/max_(?:completion_|output_)?tokens/i.test(text) ? /at most (\d+)|\d+ > (\d+)/i.exec(text)?.slice(1).find(Boolean) : NaN); return n > 0 && !(n >= asked) ? n : null; };
  const unbound = new Map();   // session -> replay states that must not be sent again
  const leftOut = new Map(), faults = new Map();   // session -> the pictures that its server refused; how many errors of the server came in a row
  const pictureId = (options, message, block) => block.type === 'image' && !block.offloaded && [options.provider, options.model, message.id, block.attachment?.attachmentId].join(' ');
  /** Can a picture be the reason? Servers say it in many words, or in none. An error of the server itself may pass: only its words count, or that it came three times.
   * A request that is too long: when pictures are more than half of it. A summary keeps the newest message whole, so four photos would end a chat with a 16K model. */
  function maybePicture(key, failure, options) {
    if (!failure) return false;
    if (isContextOverflow(failure)) {
      const seen = options.messages.flatMap(m => m.content).reduce((n, b) => n + (b.type === 'image' && !b.offloaded ? pictureTokens(b.attachment) : 0), 0);
      return seen > options.messages.reduce((n, m) => n + estimateMessage(m), estimateTools(options));
    }
    if (failure.code !== 'SERVER') return ['INVALID_REQUEST', 'PI_AI_ERROR'].includes(failure.code);
    faults.set(key, (faults.get(key) ?? 0) + 1);
    return faults.get(key) === 3 || /\b(images?|image_url|vision|multimodal|mmproj)\b/i.test(failure.message ?? '');
  }
  /** Leave the older half of the pictures out of the requests of this chat to this model, at last all. False: there is none left. */
  function fewerPictures(options, key) {
    const gone = leftOut.get(key) ?? [], ids = options.messages.flatMap(m => m.content.map(b => pictureId(options, m, b)));
    const shown = [...new Set(ids)].filter(id => id && !gone.includes(id));
    if (shown.length) leftOut.set(key, [...gone, ...olderHalf(shown)]);
    return shown.length > 0;
  }
  /** A record in the log of the session for the person; the model does not see it (events.mjs shows it). */
  async function tellPictures(options) {
    try {
      const { appendPluginRecord } = await fromHarness('@deepseek-ai/dsh-session');
      if (options.purpose === undefined) appendPluginRecord(sessionOf(options.sessionId), 'plugin:strata/pictures-refused', {});
    } catch (e) { log('warn', `could not tell that pictures were left out: ${e.message}`); }
  }
  /** The request within what this provider has refused so far. */
  function allowed(options) {
    const refused = leftOut.get(idOf(options));
    if (refused) options = { ...options, messages: options.messages.map(m => ({ ...m, content: m.content.map(b => (refused.includes(pictureId(options, m, b)) ? { type: 'text', text: PICTURE_LEFT_OUT } : b)) })) };
    const cap = ceilings.get(options.provider + '/' + options.model), gone = unbound.get(idOf(options));
    if (cap && !(options.maxTokens <= cap)) options = { ...options, maxTokens: cap };
    if (!gone?.size) return options;
    return { ...options, messages: options.messages.flatMap(message => {
      if (message.role !== 'assistant' || !gone.has(blockId(message))) return [message];
      const content = message.content.filter(block => block.type !== 'reasoning'), { replayState: _native, ...source } = message.source ?? {};
      return content.length ? [{ ...message, content, source }] : [];
    }) };
  }
  function paidStream(options, send) {
    const first = send(allowed(options));
    return typeof first?.[Symbol.asyncIterator] === 'function' ? corrected(options, send, first) : first;
  }
  async function* corrected(options, send, events) {
    const key = idOf(options), before = leftOut.get(key); let fewer = false;
    for (let attempt = 0; ; attempt++) {
      let again = false, said = false; const held = [];
      for await (const chunk of events) {
        const failure = chunk.type === 'finish' && chunk.reason?.kind === 'error' ? chunk.reason.failure : null;
        if (failure && attempt === 0 && !said && /bound to a different conversation/i.test(failure.message ?? '')) {
          const gone = unbound.get(key) ?? new Set();
          for (const message of options.messages) if (message.role === 'assistant' && message.source?.replayState !== undefined) gone.add(blockId(message));
          unbound.set(key, gone); again = true; break;
        }
        const most = failure && attempt === 0 && !said ? namedCeiling(failure.message ?? '', options.maxTokens ?? Infinity) : null;
        if (most) { ceilings.set(options.provider + '/' + options.model, most); again = true; break; }
        if (failure && !said) {
          if (maybePicture(key, reasonOf(chunk.reason).failure, allowed(options)) && fewerPictures(options, key)) { fewer = again = true; break; }
          if (fewer) { fewer = false; if (before) leftOut.set(key, before); else leftOut.delete(key); }   // the pictures were not the reason
        }
        if (chunk.type === 'usage' && !said) { held.push(chunk); continue; }
        if (fewer) { fewer = false; await tellPictures(options); }
        yield* held.splice(0);
        if (chunk.type !== 'finish') { said = true; faults.delete(key); }
        yield chunk;
      }
      if (!again) { yield* held; return; }
      log('warn', 'the provider refused the request (edited history, output limit or pictures); sent again corrected');
      events = send(allowed(options));
    }
  }
  // The cheaper summary wherever thinking can be switched off.
  const summaryThinks = () => config.compactionReasoning === true || process.env.STRATA_COMPACTION_REASONING === 'on';
  // A server of the own network whose model list says nothing about thinking is asked the way Strata and most local servers read. One that refuses is not asked again.
  const refusedOff = new Set(), stillThinks = new Set(), modelKey = o => String(o.provider).split('~')[0] + '/' + o.model;   // the second one takes the switch and thinks all the same
  const canAskOff = options => !summaryThinks() && !refusedOff.has(modelKey(options)) && (config.ownServers ?? []).includes(String(options.provider).split('~')[0]);
  async function* withoutThinking(adapter, stream, options, snapshot) {
    // "reasoning" lets the field through. The last two keep the messages letter for letter as the chat sent them (no "developer" role): the server still holds that prompt.
    const compat = { thinkingFormat: 'chat-template', chatTemplateKwargs: { enable_thinking: false }, supportsDeveloperRole: false, requiresReasoningContentOnAssistantMessages: false };
    const modelOf = (...args) => { const model = adapter.modelOf(...args); return { ...model, reasoning: true, compat: { ...model.compat, ...compat } }; };
    for await (const chunk of stream.call(Object.create(adapter, { modelOf: { value: modelOf } }), options, snapshot)) {
      const said = chunk.type === 'finish' && chunk.reason?.kind === 'error' ? chunk.reason.failure?.message ?? '' : '';
      if (chunk.type === 'reasoning-delta' && chunk.text?.trim()) stillThinks.add(modelKey(options));
      if (/\b4(?:00|22)\b|chat.template|enable_thinking/.test(said) && !isContextOverflow(chunk.reason.failure)) { refusedOff.add(modelKey(options)); break; }
      yield chunk;
    }
    if (refusedOff.has(modelKey(options))) yield* stream.call(adapter, options, snapshot);
  }
  function prepared(provider) { try { prepareAdapter(provider); } catch (e) { log('warn', `could not prepare the model adapter: ${e.message}`); } }
  function prepareAdapter(provider) {
    const adapter = llm.adapters?.get?.(provider)?.adapter;
    if (!adapter || raised.has(adapter) || typeof adapter.streamWithSnapshot !== 'function' || typeof adapter.modelOf !== 'function') return;
    raised.add(adapter);
    // The measured density corrects what this price gets wrong.
    adapter.imageRequestPricing = () => ({ priceImages: images => images.map(({ attachment, offloaded }) => ({ text: '', visualTokens: offloaded ? 0 : pictureTokens(attachment) })) });
    const stream = adapter.streamWithSnapshot;
    adapter.streamWithSnapshot = function streamWithSnapshot(options, snapshot) {
      if (paused()) throw new Error(pauseReason);
      let next = projectForeignReasoning(options);
      // A summary request replays the chat: in the same shape, so that the engine reuses the prompt it already holds.
      const summary = options?.purpose === 'compaction';
      if (summary) { const { purpose: _purpose, ...plain } = next; next = plain; }
      next = withShortThinking(inOurWords(nameGoal(next)));
      let model;
      try { model = this.modelOf(snapshot, options.provider, options.model); } catch { /* the adapter itself says what is wrong */ }
      const all = next;
      if (all.tools?.length) publishMcpTools(all.tools, false);
      next = viewOf(all, model?.contextWindow);
      // G-19 (#7935, #8924, #11206): opt-in per-chat MCP server filtering (OFF by default; 0 prompt drift when OFF or empty).
      if (config.chatMcpTogglesFile && next.tools?.length && options.sessionId) {
        const disabled = readDisabledServersForSession(config.chatMcpTogglesFile, idOf(options));
        if (disabled?.size) next = { ...next, tools: filterToolsForSession(next.tools, disabled) };
      }
      // The tools stand before the messages: a summary with another list makes a local engine read the whole prompt again, and once more after it.
      if (summary && all.tools?.length) next = { ...next, tools: sentTools.get(idOf(options)) ?? next.tools };
      if (options.purpose === undefined && options.sessionId) {
        sentTools.set(idOf(options), next.tools);
        heldBack.set(idOf(options), Math.max(0, estimateTools(all) - estimateTools(next)));
      }
      next = withoutLostCalls(previews(helperWords(next, withHelpers.has(idOf(options)))));
      if (summary) next = { ...next, purpose: 'compaction' };
      try {
        if (options.purpose === undefined) {
          const asked = options.maxTokens ?? model.maxTokens ?? 0;
          // Only the profile's own agent budget is raised: a caller with a different explicit limit keeps it.
          if (model.contextWindow > 0 && asked === model.maxTokens) {
            let cap = isLocalRoute(options.provider) ? replyCap(model.contextWindow, asked) : config.replies?.[options.provider.split('~')[0]]?.[options.model];
            // An engine of this app fits the reply into the room that is left. Others refuse prompt and reply together: they are asked for what the meter says is free.
            const session = !isLocalRoute(options.provider) && cap > asked && sessionOf(options.sessionId);
            if (session) cap = Math.min(cap, model.contextWindow - 2 * WINDOW_SLACK - meter.measure(session).totalTokens);
            if (cap > asked) next = { ...next, maxTokens: cap };
          }
        }
      } catch { /* keep the history projection even if no ceiling is available */ }
      const off = summary && next.reasoningEffort === undefined && canAskOff(next);
      return paidStream(next, asked => (off ? withoutThinking(this, stream, asked, snapshot) : stream.call(this, asked, snapshot)));
    };
  }

  // The host asks, with /strata-context, how much of the window the chat holds: before a message goes out, and after /compact.
  ctx.inject(['commands'], (commandCtx) => {
    commandCtx.commands.register({
      definitionId: 'strata-context',
      name: 'strata-context',
      description: 'Reports how many tokens the conversation holds now and the size of the model window',
      handler: async (invocation) => {
        try {
          const { session } = invocation.agent, tokens = meter.measure(session).totalTokens, config = session.requestHeader?.()?.config;
          const window = (config && (await llm.resolveModelInfo(config.provider, config.model))?.context?.contextWindow) ?? 0;
          const outcome = lastOptimizationBySession.get(String(session.id)) ?? null;
          return { kind: 'success', text: JSON.stringify({ tokens, window, ...(outcome ? { optimizer: outcome } : {}) }) };
        } catch (e) { return { kind: 'error', text: `strata-context: ${e.message}` }; }
      },
    });
    // The host hands over once what a goal, a plan or a research run must know before its first round. Nothing is woken by it.
    commandCtx.commands.register({
      definitionId: 'strata-note', name: 'strata-note', description: 'Adds earlier context to the next round', recordInput: false,
      input: { hint: 'text', attachments: true },   // without a hint the Harness does not take the command
      handler: async ({ agent, rawInput, attachments = [] }) => {
        try {
          agent.inject({ id: randomUUID(), role: 'user', source: { kind: 'strata-note', form: 'recall' }, content: [{ type: 'text', text: String(JSON.parse(rawInput)) }, ...attachments] });
          return { kind: 'success', text: 'ok' };
        } catch (e) { return { kind: 'error', text: 'strata-note: ' + e.message }; }
      },
    });
  });

  /** Reads a summary to its end. The chunks go to the Harness; of an `intermediate` one only the text counts, and of a block its end before its deltas. */
  async function drain(iterable, intermediate = false) {
    let finish;
    const chunks = [];
    const blocks = intermediate ? new Map() : null;
    for await (const chunk of iterable) {
      if (!intermediate || chunk.type === 'finish') chunks.push(chunk);
      if (chunk.type === 'finish') finish = chunk.reason;
      if (!blocks || (chunk.type !== 'text-delta' && chunk.type !== 'block-end')) continue;
      const index = chunk.index ?? 0;
      const block = blocks.get(index) ?? { text: '' };
      if (block.closed) continue;
      if (chunk.type === 'block-end') {
        if (chunk.block.type === 'image' || chunk.block.type === 'tool-call') {
          throw new Error('Summarization returned a non-text action or image. The conversation was kept.');
        }
        block.text = chunk.block.type === 'text' ? chunk.block.text : '';
        block.closed = true;
      } else block.text += chunk.text ?? '';
      blocks.set(index, block);
    }
    if (!['stop', 'aborted', 'error', 'max-tokens'].includes(finish?.kind)) throw new Error('Summarization ended without a complete answer. The conversation was kept.');
    const text = blocks && Array.from(blocks.values(), b => b.text).join('\n');
    if (blocks && finish.kind === 'stop' && !text.trim()) throw new Error('An intermediate summary was empty. The conversation was kept.');
    return { text, finish, chunks };
  }
  const refusedForSize = finish => finish?.kind === 'error' && isContextOverflow(finish.failure ?? finish);
  /** An account that has used up its minute answers again some seconds later. The Harness waits for a chat, not for a summary. */
  async function drainPatiently(send, signal, intermediate) {
    for (let wait = 5_000; ; wait += 10_000) {
      const reply = await drain(send(), intermediate);
      if (reply.finish.failure?.code !== 'RATE_LIMIT' || wait > 35_000) return reply;
      log('info', `the account has reached its limit; the summary is asked for again in ${wait / 1000} s`);
      await new Promise(done => { const timer = setTimeout(done, wait); signal?.addEventListener('abort', () => { clearTimeout(timer); done(); }, { once: true }); });
      signal?.throwIfAborted();
    }
  }

  async function* summaryStream(options, original) {
    const alive = () => options.signal?.throwIfAborted();
    alive();
    options = projectForeignReasoning(options);   // before it is priced and split: what is not sent takes no room
    const optKey = String(options.sessionId ?? '');
    if (optimizer.enabled && !optimizingSessions.has(optKey)) {
      // Another chat at work may need the same engine: then no model chooses the excerpts.
      const local = optimizingSessions.size > 0 || active.size > Number(active.has(options.sessionId));
      const selector = local ? { ...optimizer, model: 'builtin' } : optimizer;
      const started = performance.now();
      optimizingSessions.add(optKey);
      let result;
      try { result = await optimizeContext(selector, options); }
      catch { result = { reason: 'optimizer-failed' }; }
      finally { optimizingSessions.delete(optKey); }
      if (paused()) throw new Error(pauseReason);
      alive();
      const elapsed = Math.round(performance.now() - started);
      const outcome = result.text
        ? { state: 'selected', sourceBytes: result.sourceBytes, outputBytes: result.outputBytes, durationMs: elapsed, ...(local ? { method: 'builtin-busy' } : {}) }
        : { state: 'fallback', reason: result.reason, durationMs: elapsed };
      if (optKey) setBounded(lastOptimizationBySession, optKey, outcome);
      if (result.text) {
        log('info', `Context Optimizer selected excerpts (${result.sourceBytes} → ${result.outputBytes} bytes, ${elapsed} ms)`);
        yield { type: 'text-delta', index: 0, text: result.text };
        yield { type: 'finish', reason: { kind: 'stop' } };
        return;
      }
      log('info', `Context Optimizer used standard compaction (${result.reason}, ${elapsed} ms)`);
    }
    let model;
    try { model = await llm.resolveModelInfo(options.provider, options.model, options.signal); } catch { /* use the Harness defaults */ }
    alive();
    const window = model?.context?.contextWindow ?? 0;
    // Price what will be sent: the chat's tools, the previews and the short thinking.
    {
      const { purpose, ...plain } = options, shown = withShortThinking(previews(plain));
      options = { ...options, messages: shown.messages, ...(options.tools?.length ? { tools: sentTools.get(idOf(options)) ?? viewOf(plain, window).tools } : {}) };
    }
    const turnReasoningOff = !summaryThinks() && model?.reasoning?.efforts?.some(effort => effort.id === 'off');
    options = { ...options, ...(turnReasoningOff ? { reasoningEffort: 'off' } : {}), messages: withSummaryLanguage(options.messages, window) };
    const messages = options.messages ?? [];
    const key = idOf(options);
    // Room for the summary: at least 4,096 tokens from 32K up. A model that thinks on it keeps the larger share.
    const least = Math.min(4096, Math.floor(window / 8)), thinks = !turnReasoningOff && (!canAskOff(options) || stillThinks.has(modelKey(options))), larger = Math.max(least, options.maxTokens ?? 0);
    const summaryTokens = window > 0 ? Math.min(model.defaultMaxTokens ?? Infinity, thinks ? larger : least) : options.maxTokens ?? 4096;
    options = { ...options, maxTokens: summaryTokens };
    if (!(window > 0) || messages.length < 2) { yield* original.call(this, options); return; }
    const own = bySessionId.get(key);
    let density = Math.max(careful.get(key) ?? 1, densityOf(own?.real, own?.estimated));
    const price = list => list.reduce((n, m) => n + estimateMessage(m), 0) * density;
    const limit = window - summaryTokens - WINDOW_SLACK;
    // The tools keep the prompt that the engine holds. When they alone make it too long, they go: better than a second request.
    const bodyPrice = price(messages);
    const toolsPrice = estimateTools({ tools: options.tools }) * density;
    if (bodyPrice <= limit) {
      if (bodyPrice + toolsPrice > limit) options = { ...options, tools: undefined };
      // What the prompt leaves free, up to 8,192.
      const free = Math.floor(window - WINDOW_SLACK - bodyPrice - (options.tools ? toolsPrice : 0));
      options = { ...options, maxTokens: Math.max(summaryTokens, Math.min(8192, free, model.defaultMaxTokens ?? Infinity)) };
      let first = await drainPatiently(() => original.call(this, options), options.signal);
      alive();
      // It was told not to think and thought until its room was used up: once more with the larger share.
      const more = Math.min(larger, free, model.defaultMaxTokens ?? Infinity);
      if (first.finish.kind === 'max-tokens' && more > options.maxTokens && stillThinks.has(modelKey(options))) {
        first = await drain(original.call(this, { ...options, maxTokens: more }));
        alive();
      }
      if (!refusedForSize(first.finish)) { for (const chunk of first.chunks) yield chunk; return; }
      density = Math.min(MAX_DENSITY, density * 1.6);
      setBounded(careful, key, density);
      log('warn', 'the summary request did not fit the window; asking in pieces');
    }
    // In pieces. The instruction is the last message; the system prompt, when there is one, the first.
    const instruction = messages[messages.length - 1];
    const system = messages[0]?.role === 'system' ? messages[0] : null;
    const body = messages.slice(system ? 1 : 0, -1);
    let tools = options.tools;
    if (tools && (bodyPrice + toolsPrice > limit || estimateTools({ tools }) * density > window / 3)) tools = undefined;
    const fixed = price(system ? [system, instruction] : [instruction]) + estimateTools({ tools }) * density;
    let budget = summaryBudget({ window, summaryTokens: summaryTokens * 2, fixedTokens: fixed });
    // What is summarised stays so when a piece is refused. The rest is split anew from the original messages, never from a copy that was cut.
    let summarised = 0, summary = '';
    for (let attempt = 0; ; attempt++) {
      const remaining = body.slice(summarised);
      const runs = splitMessages(remaining, Math.max(1024, budget), density);
      log('info', `summarising ${remaining.length} messages in ${runs.length} piece(s) for a ${window}-token window (density ${density.toFixed(2)}, about ${Math.round(budget)} tokens a piece)`);
      let failed = null;
      for (let i = 0; i < runs.length && !failed; i++) {
        alive();
        const carried = summary ? [{ role: 'user', content: [{ type: 'text', text: `<compacted-summary>\n${summary}\n</compacted-summary>` }] }] : [];
        const ask = summary ? { ...instruction, content: instruction.content.map(b => (b.type === 'text' ? { ...b, text: askForNews(b.text) } : b)) } : instruction;
        const piece = { ...options, tools, messages: [...(system ? [system] : []), ...carried, ...runs[i], ask] };
        const intermediate = i < runs.length - 1;
        const { text, finish, chunks } = await drainPatiently(() => original.call(this, piece), options.signal, intermediate);
        alive();
        if (refusedForSize(finish)) { failed = finish; break; }
        // A cut intermediate summary goes to the Harness as the failure it is: going on would lose that part of the chat.
        if (!intermediate || finish.kind !== 'stop') { yield* chunks; return; }
        summary = text;
        summarised += runs[i].length;
      }
      if (!failed || attempt >= 3) throw Object.assign(new Error(failed?.failure?.message ?? 'the summary request does not fit the window'), { code: 'CONTEXT_WINDOW_EXCEEDED' });
      density = Math.min(MAX_DENSITY, density * 1.6);
      setBounded(careful, key, density);
      budget = Math.max(1024, budget / 2);
      log('warn', `a piece did not fit; asking again with pieces of about ${Math.round(budget)} tokens`);
    }
  }
}
