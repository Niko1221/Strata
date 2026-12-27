/**
 * Strata's context plugin for the Harness (plain ESM, loaded by absolute path from the profile, like strata-gate and strata-models).
 *
 * What it fixes (2026-10-22 hands-on test, Gyro-S at 64K):
 *   1. Compaction decided from the Harness's own price of the conversation, 4 characters a token. Code, logs and JSON are about twice as
 *      dense, so a chat the engine had read as 59,048 tokens was priced at 31,794 and compaction started far too late. Here the token meter
 *      is calibrated by what the model server reports for each answer (its real prompt size): the measured size is exact, and what was
 *      added since is priced with the density that measurement showed. Automatic compaction and the manual /compact both measure through
 *      the token meter, so both read the same number as the context meter in the app.
 *   2. The summarising request itself could be bigger than the window ("/compact" sent a 66,507-token prompt to a 65,536 window). The
 *      summary is now asked for in pieces that fit: a message bigger than a piece is cut for the request (the conversation keeps it until
 *      the summary replaces it), the pieces are summarised one after the other, each building on the summary before it, and a piece the
 *      server still refuses is halved and tried again.
 *
 * The plugin wraps the token meter and compaction stream once. At adapter preparation it also removes foreign reasoning from the
 * outgoing request, and for local models it sets the request's reply ceiling. The real Harness tests exercise these hooks.
 */
import { existsSync } from 'node:fs';
import { projectResults } from './strata-results.mjs';
import { taskContinuity } from '../task-continuity.mjs';
import { optimizeContext, savedContextOptimizer } from '../context-optimizer.mjs';
import { replyCap } from '../reply-cut.mjs';
import { densityOf, estimateMessage, estimateTools, isContextOverflow, MAX_DENSITY, pressureNow, promptTokensOf, splitMessages, summaryBudget, usageOfEvent, WINDOW_SLACK, withSummaryLanguage } from '../context-budget.mjs';

export const name = 'strata-context';

/** The routes the host writes for models on this computer (profile.mjs): `strata-local`, `strata-local-<id>`, and their `~s<budget>` copies. */
const isLocalRoute = provider => typeof provider === 'string' && provider.startsWith('strata-local');
export const inject = ['tokenMeter', 'llm'];

/** Real prompt measurements per session: { real, estimated } for the last answer the model server reported. */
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

/** Give a new model the visible transcript and tool evidence. Native reasoning
 * remains on disk and is replayed verbatim only to the same provider and model. */
export function projectForeignReasoning(options) {
  if (!options?.provider || !options.model || !Array.isArray(options.messages)) return options;
  let messages;
  for (let i = 0; i < options.messages.length; i++) {
    const message = options.messages[i];
    const source = message.source;
    if (message.role === 'assistant' && source?.provider && source.model
        && (source.provider !== options.provider || source.model !== options.model)) {
      const content = message.content.filter(block => block.type !== 'reasoning');
      if (content.length !== message.content.length || source.replayState !== undefined) {
        messages ??= options.messages.slice(0, i);
        const { replayState: _native, ...neutral } = source;
        if (content.length) messages.push({ ...message, content, source: neutral });
        continue;
      }
    }
    messages?.push(message);
  }
  return messages ? { ...options, messages } : options;
}

export function apply(ctx, config = {}) {
  const pauseFile = process.env.STRATA_UPDATE_PAUSE_FILE;
  const paused = () => pauseFile && existsSync(pauseFile);
  const pauseReason = 'Agent work is paused for the Strata update.';
  if (pauseFile) ctx.on('tools/pre-execute', (exec, next) => paused() ? { kind: 'deny', reason: pauseReason } : next());
  const meter = ctx.tokenMeter;
  const llm = ctx.llm;
  const optimizer = savedContextOptimizer(config.contextOptimizer);
  const bySessionId = new Map();
  // Increase density after overflow only within the session that observed it.
  const careful = new Map();
  // A fork can see inherited messages, but result_range may only read owned events.
  // Keep the original text in forks so we never issue an unusable reference.
  const active = new Map();
  /** Per-session optimizer state so concurrent chats never block or overwrite each other's optimizer telemetry. */
  const optimizingSessions = new Set();
  const lastOptimizationBySession = new Map();
  const log = (level, text) => { try { ctx.logger?.[level]?.(`strata-context: ${text}`); } catch { /* logging never blocks */ } };
  const continuity = taskContinuity();
  ctx.on?.('agent/pre-step', continuity.preStep);
  const clearSample = session => {
    samples.delete(session);
    if (!session.id) return;
    bySessionId.delete(String(session.id));
    careful.delete(String(session.id));
  };
  ctx.on?.('session/disposed', session => {
    clearSample(session);
    active.delete(session.id);
    lastOptimizationBySession.delete(String(session.id));
  });
  ctx.on?.('agent/status', ({ agent, status }) => {
    if (status === 'running') active.set(agent.session.id, agent.session.inheritedEventCount > 0);
    else active.delete(agent.session.id);
  });

  // 1. The measured size of the prompt, from the model server's own report for each answer.
  if (meter && typeof meter.measure === 'function' && !wrapped.has(meter)) {
    wrapped.add(meter);
    const original = meter.measure;
    meter.measure = function measure(session, requestHeader) {
      const m = original.call(this, session, requestHeader);
      const sample = samples.get(session);
      if (!sample) return m;
      const now = m.surfaceTokens + estimateTools(requestHeader ?? session.requestHeader?.());
      const total = Math.max(m.totalTokens, pressureNow({ sample, now }));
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
      const real = promptTokensOf(usageOfEvent(event));
      if (!(real > 0)) return;
      try {
        // The request that was just answered saw the conversation without this answer: its price is the surface before the answer's node.
        const m = original.call(meter, session);
        const heuristic = m.nodes.reduce((n, x) => n + (x.seq === event.seq ? 0 : x.heuristicTokens), 0);
        const estimated = heuristic + estimateTools(session.requestHeader?.());
        if (!(estimated > 0)) return;
        const sample = { real, estimated };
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
      return summaryStream.call(this, options, original);
    };
  }

  // 3. A reply that has room to finish (AGENT-LOST, 11-01). The output budget in the profile is what the Harness's compaction sets aside for a
  // reply (30 percent of the window; it reads it from the request header), and the same number was also the ceiling of every request: a thinking
  // model that wrote a 15K-token file after 9K tokens of thinking was cut inside the tool call at 19,660, the unfinished call was dropped and the
  // turn ended with no file and no word. The header (and so compaction) stays as it is; the request that goes to the model server may produce up
  // to half the window, at most 64K tokens (replyCap), and pi-ai still clamps it to what the window has left after the prompt. The agent loop
  // dispatches through the adapter's `streamWithSnapshot`, after the loop has checked the request against its header, so that is where the ceiling
  // is raised, once per adapter, the first time a local route is prepared. A Harness that renames it leaves the ceiling as it was (the test that
  // runs the real Harness fails).
  if (llm && typeof llm.prepareCall === 'function' && !wrapped.has(llm.prepareCall)) {
    const original = llm.prepareCall;
    const raised = new WeakSet();
    const prepare = async function prepareCall(config, signal, configure) {
      if (paused()) throw new Error(pauseReason);
      try { prepareAdapter(config?.provider, raised); } catch (e) { log('warn', `could not prepare the model adapter: ${e.message}`); }
      return original.call(this, config, signal, configure);
    };
    wrapped.add(prepare);
    llm.prepareCall = prepare;
  }
  function prepareAdapter(provider, raised) {
    const adapter = llm.adapters?.get?.(provider)?.adapter;
    if (!adapter || raised.has(adapter) || typeof adapter.streamWithSnapshot !== 'function' || typeof adapter.modelOf !== 'function') return;
    raised.add(adapter);
    const stream = adapter.streamWithSnapshot;
    adapter.streamWithSnapshot = function streamWithSnapshot(options, snapshot) {
      if (paused()) throw new Error(pauseReason);
      let next = projectForeignReasoning(options);
      if (typeof llm[Symbol.for('strata.requestView')] === 'function') next = llm[Symbol.for('strata.requestView')](next);
      if (options?.purpose === undefined && !active.get(options?.sessionId)) next = projectResults(next);
      try {
        if (isLocalRoute(options?.provider) && options.purpose === undefined) {
          const model = this.modelOf(snapshot, options.provider, options.model);
          const asked = options.maxTokens ?? model.maxTokens ?? 0;
          // Raise the profile's default agent budget. It is capped at 32K, even on windows larger than 128K.
          // Auxiliary requests carry a purpose, and callers with a different explicit limit keep it.
          if (model.contextWindow > 0 && asked === model.maxTokens) {
            const cap = replyCap(model.contextWindow, asked);
            if (cap > asked) next = { ...next, maxTokens: cap };
          }
        }
      } catch { /* keep the history projection even if no ceiling is available */ }
      return stream.call(this, next, snapshot);
    };
  }

  // The host asks, with /strata-context, how much of the window the chat holds right now: the same measured number compaction decides on
  // (JSON in the command's text: { tokens, window }). Before a message goes out, and after /compact, so the person is told true figures.
  ctx.inject(['commands'], (commandCtx) => {
    commandCtx.commands.register({
      definitionId: 'strata-context',
      name: 'strata-context',
      description: 'Reports how many tokens the conversation holds now and the size of the model window',
      handler: async (invocation) => {
        try {
          const session = invocation.agent.session;
          const tokens = meter.measure(session).totalTokens;
          const config = session.requestHeader?.()?.config;
          let window = 0;
          if (config) window = (await llm.resolveModelInfo(config.provider, config.model))?.context?.contextWindow ?? 0;
          const outcome = lastOptimizationBySession.get(String(session.id)) ?? null;
          return { kind: 'success', text: JSON.stringify({ tokens, window, ...(outcome ? { optimizer: outcome } : {}) }) };
        } catch (e) { return { kind: 'error', text: `strata-context: ${e.message}` }; }
      },
    });
  });

  /** Keep original chunks for the final summary. Intermediate summaries only
   * need text, with the first closed block taking precedence over deltas. */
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

  async function* summaryStream(options, original) {
    const optKey = String(options.sessionId ?? '');
    options.signal?.throwIfAborted?.();
    if (optimizer.enabled && !optimizingSessions.has(optKey)) {
      // An active sibling may need the same inference slot. Prefer deterministic
      // excerpt selection under contention. Never enqueue speculative summaries.
      const local = optimizingSessions.size > 0 || active.size > Number(active.has(options.sessionId));
      const selector = local ? { ...optimizer, model: 'builtin' } : optimizer;
      const started = performance.now();
      optimizingSessions.add(optKey);
      let result;
      try { result = await optimizeContext(selector, options); }
      catch { result = { reason: 'optimizer-failed' }; }
      finally { optimizingSessions.delete(optKey); }
      if (paused()) throw new Error(pauseReason);
      options.signal?.throwIfAborted();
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
    options.signal?.throwIfAborted?.();
    // Keep the cheaper summary (#7385) when this exact model supports turning reasoning off.
    const compactionReasoning = config.compactionReasoning === true || process.env.STRATA_COMPACTION_REASONING === 'on';
    const turnReasoningOff = !compactionReasoning && model?.reasoning?.efforts?.some(effort => effort.id === 'off');
    options = { ...options, ...(turnReasoningOff ? { reasoningEffort: 'off' } : {}), messages: withSummaryLanguage(options.messages) };   // #4750: the summary follows the conversation's language
    const window = model?.context?.contextWindow ?? 0;
    const messages = options.messages ?? [];
    const key = String(options.sessionId ?? '');
    const summaryTokens = options.maxTokens ?? 4096;
    if (!(window > 0) || messages.length < 2) { yield* original.call(this, options); return; }
    const own = bySessionId.get(key);
    let density = Math.max(careful.get(key) ?? 1, own ? densityOf(own.real, own.estimated) : 1);
    const price = list => list.reduce((n, m) => n + estimateMessage(m), 0) * density;
    const limit = window - summaryTokens - WINDOW_SLACK;
    // Keep a warm prefix when possible. If the declarations alone force another
    // inference round, omit them from this read-only summary instead of splitting it.
    const bodyPrice = price(messages);
    const toolsPrice = estimateTools({ tools: options.tools }) * density;
    if (bodyPrice <= limit) {
      if (bodyPrice + toolsPrice > limit) options = { ...options, tools: undefined };
      const first = await drain(original.call(this, options));
      options.signal?.throwIfAborted?.();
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
    const fixed = (system ? estimateMessage(system) : 0) * density + estimateTools({ tools }) * density + estimateMessage(instruction) * density;
    let budget = summaryBudget({ window, summaryTokens: summaryTokens * 2, systemTokens: fixed, instructionTokens: 0 });
    // Keep completed work across a size retry. Re-split the original messages
    // after that boundary, so a retry never clips an already clipped copy.
    let summarised = 0, summary = '';
    for (let attempt = 0; ; attempt++) {
      const remaining = body.slice(summarised);
      const runs = splitMessages(remaining, Math.max(1024, budget), density);
      log('info', `summarising ${remaining.length} messages in ${runs.length} piece(s) for a ${window}-token window (density ${density.toFixed(2)}, about ${Math.round(budget)} tokens a piece)`);
      let failed = null;
      for (let i = 0; i < runs.length && !failed; i++) {
        options.signal?.throwIfAborted?.();
        const carried = summary ? [{ role: 'user', content: [{ type: 'text', text: `<compacted-summary>\n${summary}\n</compacted-summary>` }] }] : [];
        const { tools: _drop, ...rest } = options;
        const piece = { ...rest, ...(tools ? { tools } : {}), messages: [...(system ? [system] : []), ...carried, ...runs[i], instruction] };
        const intermediate = i < runs.length - 1;
        const { text, finish, chunks } = await drain(original.call(this, piece), intermediate);
        options.signal?.throwIfAborted?.();
        if (refusedForSize(finish)) { failed = finish; break; }
        // A truncated intermediate summary must reach the Harness as a
        // failure. Continuing would silently replace history with a suffix.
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
