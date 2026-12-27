import type { ChatMessage } from './types';

/** A decode-rate observation from this reply's own stream. Time is relative to the request. */
export interface ReplySample {
  ms: number;
  tps: number;
  estimated?: boolean;
  /** A pause in reporting precedes this reading. Leave a break when drawing it. */
  gap?: boolean;
}

const optionalCounts = [
  'reportedTokens', 'firstTextMs', 'readReports', 'cacheReads', 'writeReports', 'cacheWrites', 'freshInput', 'helperRequests',
  'helperReported', 'helperTokens', 'compactions', 'summariesReported', 'summaryTokens', 'retries',
] as const;
export type AgentUsage = { requests: number; reported: number } & Partial<Record<typeof optionalCounts[number], number>>;

/** Keep only bounded numeric readings, never private provider metadata. */
export function readAgentUsage(value: unknown): AgentUsage | undefined {
  if (!value || typeof value !== 'object') return;
  const data = value as Record<string, unknown>;
  const count = (n: unknown): n is number => valid(n) && Number.isSafeInteger(n);
  const { requests, reported } = data;
  if (!count(requests) || !count(reported) || reported > requests) return;
  const out: AgentUsage = { requests, reported };
  for (const key of optionalCounts) {
    const n = data[key];
    if (count(n)) out[key] = n;
  }
  if ((out.readReports ?? 0) > reported || (out.writeReports ?? 0) > reported ||
      (out.helperReported ?? 0) > (out.helperRequests ?? 0)) return;
  if (!out.readReports || out.readReports !== requests) delete out.freshInput;
  if (!out.readReports) delete out.cacheReads;
  if (!out.writeReports) delete out.cacheWrites;
  if (!out.helperReported) delete out.helperTokens;
  if (!out.summariesReported) delete out.summaryTokens;
  return out;
}

const limit = 96;
const valid = (n: unknown): n is number => typeof n === 'number' && Number.isFinite(n) && n >= 0;
const rate = (n: unknown) => valid(n) && n > 0 ? n : null;
const elapsed = (m: ChatMessage, now: number) => {
  const ms = now - Date.parse(m.at);
  return valid(ms) ? ms : null;
};

/** Only a short public version label may be saved or copied, never a local file path or model configuration. */
export function quantLabel(value: unknown): string | undefined {
  return typeof value === 'string' && /^[a-z0-9][a-z0-9_. +()-]{0,39}$/i.test(value) ? value : undefined;
}

function appendSample(previous: ReplySample[], point: ReplySample) {
  const last = previous.at(-1);
  if (last && point.ms - last.ms > 2500) point.gap = true;
  if (previous.length < limit) return [...previous, point];
  // Thin the densest time interval rather than repeatedly throwing away the oldest half of the trace.
  // Keep the first, peak and most recent readings, and preserve real pauses across any removed point.
  const peak = previous.reduce((a, b) => a.tps > b.tps ? a : b);
  let remove = 1, shortest = Infinity;
  for (let i = 1; i < previous.length - 1; i++) {
    const span = previous[i + 1].ms - previous[i - 1].ms;
    if (previous[i] !== peak && span < shortest) {
      shortest = span;
      remove = i;
    }
  }
  const kept = [...previous.slice(0, remove), ...previous.slice(remove + 1), point];
  if (previous[remove].gap) kept[remove] = { ...kept[remove], gap: true };
  return kept;
}

// Keep the array identity stable between samples so text deltas don't redraw the graph.
function observations(input: ReplySample[] | undefined): ReplySample[] {
  if (!Array.isArray(input)) return [];
  const ordered = (s: ReplySample, i: number) => valid(s?.ms) && (!i || s.ms > input[i-1].ms) && rate(s.tps) !== null;
  if (input.length <= limit && input.every(ordered)) return input;
  const samples: ReplySample[] = [];
  for (const s of input.slice(-limit)) {
    if (valid(s?.ms) && s.ms > (samples.at(-1)?.ms ?? -1) && rate(s.tps) !== null) samples.push(s);
  }
  return samples;
}

/** Called only for stats/done frames of the corresponding POST stream. No global history or new polling. */
export function withReplyStats(m: ChatMessage, frame: Record<string, unknown>, now = Date.now()): ChatMessage {
  if (frame.requestId && m.requestId && frame.requestId !== m.requestId) return m;
  const final = frame.type === 'done' || frame.type === 'error';
  const tps = rate(frame.tps);
  const estimated = frame.source === 'stream' || frame.usageSource === 'estimated';
  const ms = valid(frame.elapsedMs) ? Math.round(frame.elapsedMs) : elapsed(m, now);
  const samples = observations(m.performanceSamples);
  const last = samples.at(-1);
  if (!final && last && ms !== null && ms <= last.ms) return m;
  const next = { ...m };
  if (final && frame.agentUsage) next.agentUsage = readAgentUsage(frame.agentUsage);
  if (valid(frame.ttftMs)) next.ttftMs = frame.ttftMs;
  if (valid(frame.tokensOut) && frame.tokensOut > 0) {
    if (!final && frame.tokensOut > (m.tokens ?? 0)) next.progressAt = now;
    next.tokens = frame.tokensOut;
    if (!final && estimated) next.usageSource = 'estimated';
  }
  if (valid(frame.cachedTokens)) next.cachedTokens = frame.cachedTokens;
  if (valid(frame.hitRate) && frame.hitRate <= 1) next.hitRate = frame.hitRate;
  if (valid(frame.promptTps) && frame.promptTps > 0) {
    next.promptTps = frame.promptTps;
    next.promptSpeedAt = now;
  }
  if (tps !== null) {
    next.tps = tps;
    next.speedAt = now;
    next.tpsEstimated = estimated;
    // The final average is over the whole turn. Plot only readings actually received during generation.
    if (!final && ms !== null && (!last || ms - last.ms >= 100)) {
      next.performanceSamples = appendSample(samples, { ms, tps, ...(estimated ? { estimated: true } : {}) });
    }
  }
  return next;
}

export function replyPerformance(m: ChatMessage, now = Date.now()) {
  const samples = observations(m.performanceSamples);
  const elapsedMs = m.streaming ? elapsed(m, now) : valid(m.durationMs) ? m.durationMs : null;
  const speed = m.streaming && m.speedAt != null && now - m.speedAt >= 10000 ? null : rate(m.tps);
  const cachedTokens = valid(m.cachedTokens) && (!valid(m.inputTokens) || m.cachedTokens <= m.inputTokens) ? m.cachedTokens : null;
  return {
    samples,
    peak: samples.length ? samples.reduce((max, s) => Math.max(max, s.tps), 0) : null,
    // These are cumulative decode rates. Averaging the plotted points would over-weight the first tokens.
    average: speed,
    elapsedMs,
    ttftMs: valid(m.ttftMs) ? m.ttftMs : null,
    quant: m.remoteModel ? null : quantLabel(m.quant) ?? null,
    cachedTokens,
    hitRate: cachedTokens !== null && valid(m.inputTokens) && m.inputTokens > 0 ? 100 * cachedTokens / m.inputTokens : null,
    expertHitRate: valid(m.hitRate) && m.hitRate <= 1 ? 100 * m.hitRate : null,
    estimated: m.tpsEstimated ?? m.usageSource === 'estimated',
    speed,
    promptSpeed: m.streaming && m.promptSpeedAt != null && now - m.promptSpeedAt >= 10000 ? null : rate(m.promptTps),
  };
}
