import type { MonitorState, Session } from './types';

export function lastChatReply(session: Session | null) {
  const messages = session?.messages ?? [];
  for (let i = messages.length - 1; i >= 0; i--) {
    const m = messages[i];
    if (m.role === 'assistant' && !m.timeSkipId && !m.local) return m;
  }
}

/** The monitor also receives background requests. Do not mix their counters with the visible reply. */
export function matchesTurn(session: Session | null, monitor: MonitorState | null, now = Date.now()) {
  const reply = lastChatReply(session);
  const context = monitor?.context;
  if (!session || !reply || reply.streaming === false || reply.remoteModel || !context) return false;
  if (monitor.sampledAt && now - monitor.sampledAt >= 10_000) return false;
  // An agent session may differ from its chat. If either side names a request, only an exact match is safe.
  if (context.requestId || reply.requestId) return !!reply.streaming && !!reply.requestId && context.requestId === reply.requestId;
  // Older engines only identify the session.
  return !!session.id && context.sessionId === session.id;
}

export function chatMetrics(session: Session | null, monitor: MonitorState | null, configuredContext?: number, now = Date.now(), details = true) {
  const messages = session?.messages ?? [];
  const last = lastChatReply(session);
  const streaming = !!last?.streaming;
  const active = matchesTurn(session, monitor, now);
  const live = active && (monitor?.queue?.running ?? 0) <= 1 && monitor?.telemetry?.throughput !== 'unavailable'
    && ['generating','reading','thinking'].includes(monitor!.phase);
  const rate = (n?: number | null) => n && n > 0 && Number.isFinite(n) ? n : null;
  const liveSpeed = live && monitor?.phase !== 'reading' ? rate(monitor?.outputTps) : null;
  let latest = last;
  if (streaming && last?.contextUsed === undefined && last?.inputTokens === undefined) {
    for (let i = messages.length - 1; i >= 0; i--) {
      const m = messages[i];
      if (m.role !== 'assistant' || m.timeSkipId || m.local || m === last) continue;
      if (!!m.remoteModel !== !!last?.remoteModel || (last?.model && m.model && last.model !== m.model)) break;
      if (m.inputTokens !== undefined || m.contextUsed !== undefined) { latest = m; break; }
    }
  }
  // Agent usage can sum several prompts. Only its last measured context describes what currently fits.
  const finished = latest?.contextUsed ?? (latest?.inputTokens !== undefined && !latest.agentTurn ? latest.inputTokens + (latest.tokens ?? 0) : null);
  const liveUsed = active ? rate(monitor?.context.usedTokens) : null;
  const used = streaming || live ? ((streaming ? last?.contextUsed : undefined) ?? liveUsed ?? finished) : (finished ?? liveUsed);
  // A saved reply still belongs to the window it ran with, even after another model loads.
  const recordedMax = rate(last?.contextMax);
  const max = last?.remoteModel || (!streaming && recordedMax) ? recordedMax
    : rate(configuredContext) ?? (active ? rate(monitor?.context.maxTokens) : null) ?? recordedMax ?? rate(latest?.contextMax);
  let llmMs = 0, thinkMs = 0, toolMs = 0, ttft = 0, samples = 0, turns = 0, steps = 0, tokens = 0;
  let complete = true, example = !!session?.showcase;
  // Closed header updates need only the last turn. Aggregate the transcript once when opened.
  if (details) for (const m of messages) {
    if (m.role === 'user') turns++;
    steps += m.tools?.length ?? 0;
    if (m.role !== 'assistant' || m.timeSkipId) continue;
    if (m.usageSource === 'demo') example = true;
    if (m.inputTokens === undefined || m.tokens === undefined) complete = false;
    else tokens += m.inputTokens + m.tokens;
    if (m.ttftMs !== undefined) { ttft += m.ttftMs; samples++; }
    llmMs += m.durationMs ?? (m.streaming ? Math.max(0, now - (Date.parse(m.at) || now)) : 0);
    thinkMs += (m.reasoningMs ?? 0) + (m.streaming && m.reasoningStartedAt != null ? Math.max(0, now - m.reasoningStartedAt) : 0);
    for (const tool of m.tools ?? []) toolMs += tool.durationMs ?? 0;
  }
  const hasUsage = session?.statsAvailable === true;
  return {
    streaming, writeMs: Math.max(0,llmMs - thinkMs), estimated: last?.usageSource === 'estimated', hasReplies: !!last, example,
    speed: liveSpeed ?? (streaming && last?.speedAt != null && now - last.speedAt >= 10000 ? null : rate(last?.tps)),
    speedEstimated: liveSpeed === null && (last?.tpsEstimated ?? last?.usageSource === 'estimated'),
    promptSpeed: (streaming && last?.promptSpeedAt != null && now - last.promptSpeedAt >= 10000 ? null : rate(last?.promptTps)) ?? (live ? rate(monitor?.promptTps) : null),
    total: session?.statsAvailable === false ? null : hasUsage ? session.tokensIn + session.tokensOut + (streaming ? (last?.tokens ?? 0) + (last?.inputTokens ?? 0) : 0) : details && complete ? tokens : null,
    input: hasUsage ? session.tokensIn : null, output: hasUsage ? session.tokensOut : null,
    llmMs, thinkMs, toolMs, ttft: samples ? ttft / samples : null,
    used, max, pct: used !== null && max ? Math.min(100, 100 * used / max) : null, turns, steps
  };
}
export const compactTokens=(n:number|null)=>n===null?'—':new Intl.NumberFormat('en',{notation:'compact',maximumFractionDigits:1}).format(n);
export function elapsed(ms:number){if(ms<1000)return `${Math.round(ms)} ms`;const sec=Math.round(ms/1000);return sec<60?`${sec}s`:`${Math.floor(sec/60)}m ${sec%60}s`;}
