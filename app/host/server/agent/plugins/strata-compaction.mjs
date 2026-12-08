import { AsyncLocalStorage } from 'node:async_hooks';

export const name = 'strata-compaction';
export const inject = ['compaction', 'tokenMeter'];

const wrapped = new WeakSet();

export function apply(ctx, config = {}) {
  // This plugin lives beside the isolated compaction service. Its pre-step
  // listener calls the original Cordis instance, including its internal methods.
  const compaction = ctx.compaction;
  const log = (level, text) => { try { ctx.logger?.[level]?.(text); } catch { /* logging never blocks */ } };
  guardPressureCompaction(compaction[Symbol.for('cordis.original')] ?? compaction, ctx.tokenMeter, log, config?.limits);
}

// A checkpoint includes framing and instructions. Tiny prefixes are cheaper
// to keep verbatim, especially when a summary would displace a cached prompt.
const MIN_PRESSURE_SOURCE_TOKENS = 128;
/** The least a summary leaves in place of the range it replaces (its framing and a few lines). */
const MIN_SUMMARY_TOKENS = 256;
const SKIP_PRESSURE_COMPACTION = Symbol('skip pressure compaction');

/**
 * `limits` maps route, then model, to the token count where pressure compaction starts for that model ({ [route]: { [model]: tokens } }, profile.mjs).
 * The request's fixed part (system prompt and tool list, the measured total less every conversation message) stays whatever a summary replaces. When it
 * alone reaches the limit, compaction cannot get the conversation under it: the next step would start another one, each one a model call that
 * reads the conversation and a rewritten history the engine reads again from the start (a 16K window against the ~10.5K tokens of system prompt
 * and tools: every step was a full re-read). Pressure compaction is left alone then; the request that really overflows still has its own recovery
 * (`context-overflow`), which this guard never touches.
 */
export function guardPressureCompaction(compaction, meter, log, limits = null) {
  if (!compaction || !meter || typeof compaction.compactIfNeeded !== 'function'
      || typeof compaction.compactRegion !== 'function' || wrapped.has(compaction)) return;
  wrapped.add(compaction);
  const compactIfNeeded = compaction.compactIfNeeded;
  const compactRegion = compaction.compactRegion;
  const pressure = new AsyncLocalStorage();
  const failed = new WeakMap();

  compaction.compactIfNeeded = async function (agent, trigger, signal) {
    if (trigger !== 'pressure') return compactIfNeeded.call(this, agent, trigger, signal);
    try {
      return await pressure.run(agent, () => compactIfNeeded.call(this, agent, trigger, signal));
    } catch (error) {
      if (error === SKIP_PRESSURE_COMPACTION) return null;
      throw error;
    }
  };

  compaction.compactRegion = async function (start, end, agent, signal) {
    if (pressure.getStore() !== agent) return compactRegion.call(this, start, end, agent, signal);
    signal?.throwIfAborted();
    const session = agent.session;
    const { nodes, totalTokens } = meter.measure(session);
    const first = nodes.findIndex(node => node.seq === start);
    const last = nodes.findIndex(node => node.seq === end);
    // The Harness still validates stale or unbalanced ranges itself.
    if (first < 0 || last < first) return compactRegion.call(this, start, end, agent, signal);
    const range = nodes.slice(first, last + 1);
    const tokens = range.reduce((total, node) => total + node.tokens, 0);
    const config = session.requestHeader?.()?.config;
    const key = JSON.stringify([config?.provider, config?.model, range.map(node => node.seq)]);
    if (tokens < MIN_PRESSURE_SOURCE_TOKENS || failed.get(session) === key) throw SKIP_PRESSURE_COMPACTION;
    const limit = limits?.[config?.provider]?.[config?.model];
    if (limit > 0 && Number.isFinite(totalTokens)) {
      // What no summary can remove: the request's fixed part (system prompt and tool list), which is what the measured total holds beyond every
      // conversation message. (The tokens outside THIS range are not that: they include the newest messages, a huge one among them, which the
      // meter prices by its characters; a range that looks small beside such a message still has to be summarised to make the room, and the retry
      // after a refusal depends on it.)
      const fixed = totalTokens - nodes.reduce((total, node) => total + (Number(node.tokens) || 0), 0);
      if (fixed > 0 && fixed + MIN_SUMMARY_TOKENS >= limit) {
        log('info', `skipping pressure compaction: the ${Math.round(fixed)} tokens of instructions and tools already reach the ${limit}-token limit, a summary cannot bring the conversation under it`);
        throw SKIP_PRESSURE_COMPACTION;
      }
    }
    try {
      const result = await compactRegion.call(this, start, end, agent, signal);
      failed.delete(session);
      return result;
    } catch (error) {
      // A failed model call may be transient. Remember only a checkpoint that
      // demonstrably did not fit or shrink this exact source range.
      if (signal?.aborted || !(error?.code === 'MAX_TOKENS'
          || /^summary is not smaller than the shadowed content \(/.test(error?.message ?? ''))) throw error;
      failed.set(session, key);
      log('info', 'skipping further pressure compaction of an unchanged source range');
      throw SKIP_PRESSURE_COMPACTION;
    }
  };
}
