import type { ChatMessage } from './types';

const valid = (value: unknown): value is number =>
  typeof value === 'number' && Number.isFinite(value) && value >= 0;

/** Custom quant labels can contain filenames and private model names. */
function approvedQuant(value?: string) {
  return typeof value === 'string' && /^(?:(?:UD-|GSQ-RCO-)?I?Q[1-8](?:_[0-9K])?(?:_XX?[SL]|_[SML])?|SQ-\d{1,2}|BF16|F16|FP16|NVFP4(?:-NVIDIA|-QAD)?)$/i.test(value)
    ? value : '';
}

function measuredModel(m: ChatMessage) {
  if (m.role !== 'assistant' || m.local || m.timeSkipId || m.streaming || m.stopped || m.error || m.demo || m.example ||
      m.usageSource !== 'reported' || m.tpsEstimated || !valid(m.tps) || !m.tps || typeof m.model !== 'string') return '';
  const label = m.model.trim();
  if (/^(unknown|undefined|null)$/i.test(label)) return '';
  // Some local routes append the quant to the display name. Only remove a suffix
  // that agrees with this turn's own quant, preserving model size and family.
  const quant = !m.remoteModel && approvedQuant(m.quant);
  if (!quant) return label;
  const suffix = label.endsWith(')') ? '(' + quant + ')' : quant;
  if (!label.toUpperCase().endsWith(suffix.toUpperCase())) return label;
  const prefix = label.slice(0, -suffix.length);
  return /[ ·-]$/.test(prefix) ? prefix.replace(/[ ·-]+$/, '') : label;
}

/** Each earlier measured reply has one vote. A historical reply never sees later turns. */
export function replyComparison(messages: readonly ChatMessage[], reply: ChatMessage) {
  const model = measuredModel(reply);
  if (!model) return null;
  const index = messages.findIndex(m => m.id === reply.id);
  if (index <= 0) return null;
  const seen = new Set<string>();
  if (reply.requestId) seen.add(reply.requestId);
  let averageTps = 0, count = 0;
  for (let i = index - 1; i >= 0; i--) {
    const m = messages[i];
    if (!!m.remoteModel !== !!reply.remoteModel || measuredModel(m) !== model) continue;
    if (m.requestId) {
      if (seen.has(m.requestId)) continue;
      seen.add(m.requestId);
    }
    count++;
    averageTps += (m.tps! - averageTps) / count;
  }
  if (!count) return null;
  const changePct = (reply.tps! - averageTps) / averageTps * 100;
  return Number.isFinite(changePct) ? { count, averageTps, changePct } : null;
}

type Phase = { kind: 'reading' | 'thinking' | 'writing' | 'tools'; ms: number };

/** Only the live reply uses the clock. Each phase is a separate measurement.
 * The wait for the first token includes setup, and simultaneous tools may overlap. */
export function replyTimeline(reply: ChatMessage, now = Date.now()) {
  const elapsed = (start: number) => reply.streaming && valid(start) && valid(now - start) ? now - start : null;
  const durationMs = reply.streaming ? elapsed(Date.parse(reply.at)) : valid(reply.durationMs) ? reply.durationMs : null;
  const ttftMs = valid(reply.ttftMs) ? reply.ttftMs : null;
  const active = valid(reply.reasoningStartedAt) ? elapsed(reply.reasoningStartedAt) : null;
  const thinkingMs = valid(reply.reasoningMs) ? reply.reasoningMs + (active ?? 0) : active;
  let toolCount = 0, toolMs: number | null = 0;
  for (const tool of Array.isArray(reply.tools) ? reply.tools : []) {
    if (!tool || !['running', 'done', 'error'].includes(tool.state)) continue;
    toolCount++;
    toolMs = toolMs !== null && tool.state !== 'running' && valid(tool.durationMs) ? toolMs + tool.durationMs : null;
  }
  if (!toolCount || !valid(toolMs)) toolMs = null;
  // A multi-request turn includes pauses, approvals and further prefill. The
  // remaining wall time cannot reliably be labelled as time spent writing.
  const hasThinking = !!reply.reasoning || reply.reasoningStartedAt !== undefined || reply.reasoningMs !== undefined;
  const writing = durationMs !== null && ttftMs !== null && !reply.tools?.length && (reply.agentUsage?.requests ?? 1) <= 1 && reply.content &&
    (!hasThinking || thinkingMs !== null) ? durationMs - ttftMs - (thinkingMs ?? 0) : null;
  const writingMs = valid(writing) ? writing : null;
  const phases: Phase[] = [];
  if (ttftMs !== null) phases.push({ kind: 'reading', ms: ttftMs });
  if (thinkingMs !== null) phases.push({ kind: 'thinking', ms: thinkingMs });
  if (writingMs !== null) phases.push({ kind: 'writing', ms: writingMs });
  if (toolMs !== null) phases.push({ kind: 'tools', ms: toolMs });
  return { durationMs, ttftMs, thinkingMs, writingMs, toolMs, toolCount, phases };
}

interface BenchmarkOptions {
  /** Only a verified, non-custom catalog family. Never use a raw message or provider label. */
  catalogName?: string;
  speed?: number | null;
  promptSpeed?: number | null;
  peakTps?: number | null;
  used?: number | null;
  max?: number | null;
  now?: number;
  tr?: (label: string) => string;
  locale?: string;
}

/** Clipboard allowlist. No raw model names, request IDs, file paths, messages or tool metadata. */
export function benchmarkSummary(reply: ChatMessage, options: BenchmarkOptions = {}) {
  const { catalogName, speed = reply.tps, promptSpeed = reply.promptTps, peakTps, used = reply.contextUsed,
    max = reply.contextMax, tr = label => label, locale = 'en' } = options;
  const name = !reply.remoteModel && catalogName && /^[\p{L}\d][\p{L}\d ._+()-]{0,63}$/u.test(catalogName) &&
    !/\.(gguf|strata|safetensors|bin)\b/i.test(catalogName) ? catalogName : '';
  const sample = reply.demo || reply.example || reply.usageSource === 'demo';
  const parts = (...strings: (string | false)[]) => strings.filter(Boolean).join(' · ');
  const status = reply.stopped ? tr('Stopped') : reply.error ? tr('Error') : reply.streaming ? tr('In progress') : '';
  const lines = [
    parts('Strata', tr('Performance'), sample && tr('Sample data'), status,
      (reply.usageSource === 'estimated' || !!reply.tpsEstimated) && tr('Estimated')),
    parts(name || tr(reply.remoteModel ? 'API model' : 'Local model'), !reply.remoteModel && approvedQuant(reply.quant)),
  ];
  const numeric = new Intl.NumberFormat(locale, { maximumFractionDigits: 2 });
  const metric = (label: string, value: unknown, unit = '') => {
    if (!valid(value) || (unit === 'tok/s' && value === 0)) return;
    const formatted = value > 0 && value < 0.01 ? '<' + numeric.format(0.01) : numeric.format(value);
    lines.push(parts(tr(label), formatted + (unit ? ' ' + unit : '')));
  };
  metric('Decode', speed, 'tok/s');
  metric('Prompt reading', promptSpeed, 'tok/s');
  const estimatedPeak = valid(peakTps) && Array.isArray(reply.performanceSamples) &&
    reply.performanceSamples.some(s => s?.estimated && s.tps === peakTps);
  metric(estimatedPeak ? 'Estimated peak speed' : 'Peak speed', peakTps, 'tok/s');
  const { ttftMs, durationMs } = replyTimeline(reply, options.now);
  metric('First token', ttftMs, 'ms');
  metric('Duration', durationMs, 'ms');
  metric('Input tokens', reply.inputTokens);
  metric('Output tokens', reply.tokens);
  if (valid(reply.cachedTokens) && (!valid(reply.inputTokens) || reply.cachedTokens <= reply.inputTokens)) {
    metric('Cached tokens', reply.cachedTokens);
  }
  const a = reply.agentUsage;
  if (a) {
    metric('Model requests', a.requests);
    if (a.reported !== a.requests) metric('Usage reports', a.reported);
    metric('First text', a.firstTextMs, 'ms');
    metric('Uncached input', a.freshInput);
    if (a.readReports !== a.requests) metric('Cache reports', a.readReports);
    metric('Cache writes', a.cacheWrites);
    metric('Helper requests', a.helperRequests);
    if (a.helperReported === a.helperRequests) metric('Helper tokens', a.helperTokens);
    metric('Retries', a.retries);
    metric('Compactions', a.compactions);
    metric('Summary tokens', a.summaryTokens);
    metric('All reported tokens', a.reportedTokens);
  }
  if (valid(reply.hitRate) && reply.hitRate <= 1) {
    lines.push(parts(tr('Expert cache hit rate'), reply.hitRate.toLocaleString(locale, { style: 'percent', maximumFractionDigits: 2 })));
  }
  if (valid(used) && valid(max) && max > 0) lines.push(parts(tr('Context'), numeric.format(used) + ' / ' + numeric.format(max)));
  return lines.join('\n');
}
