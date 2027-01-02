import { memo, useEffect, useLayoutEffect, useMemo, useRef, useState, useSyncExternalStore, type ReactNode } from 'react';
import { Icon } from './ui';
import { Num } from './Num';
import { formatPrompt, formatSpeed, useChatReadout } from './TelemetryPopover';
import { ReplySpeedChart, preciseTime } from './ReplySpeedChart';
import { api } from '../lib/client';
import { roomBeforeSummary, type CompactionModel } from '../lib/compaction-room';
import { localeTag, tr } from '../lib/i18n';
import { go, useStore } from '../lib/store';
import { nativeState, subscribeNative } from '../lib/native';
import { instanceEngineDetails } from '../lib/engine-version';
import { chatInstance, instanceReady } from '../lib/no-model';
import { nativeSensors, withHostSensors } from '../lib/native-monitor';
import { defaultGpuSet, gpuId, gpuMetric, gpuTotalShown, hasReading, shortGpuName } from '../lib/monitor-hardware';
import { engineTime } from '../lib/monitor-activity';
import { isStale, staleMs } from '../lib/monitor-display';
import { replyPerformance } from '../lib/reply-performance';
import { replyComparison, replyTimeline } from '../lib/performance-insights';
import { fetchChatMcpTools, toggleChatMcpServer, usePerChatMcpEnabled, type ChatMcpToolsView } from '../lib/mcp-chat-toggles';
import type { LivePrefillInfo } from '../lib/live-prefill';
import type { ChatMessage, MonitorState, Session } from '../lib/types';
import '../styles/performance.css';

interface Props {
  session: Session | null;
  replyId: string | null;
  inline: boolean;
  pinned: boolean;
  onPin: () => void;
  onLatest: () => void;
  onClose: () => void;
}

const count = (value: number | null | undefined) =>
  hasReading(value) && value >= 0 ? Math.round(value).toLocaleString(localeTag()) : '—';
const percent = (n: number) => `${Number(n.toFixed(1))}%`;
const limited = (n: number) => Math.max(0, Math.min(n, 100));

function Row({ label, children }: { label: string; children: ReactNode }) {
  return <div className="perf-row"><span>{tr(label)}</span><strong dir="auto">{children}</strong></div>;
}

function Details({ label, children }: {label: string; children: ReactNode}) {
  return <details className="perf-details">
    <summary>{tr(label)}<Icon name="chevron" size={16}/></summary>
    {children}
  </details>;
}

function Context({ used, max, parts, pinned, onPin, local }: Pick<Props, 'pinned'|'onPin'> & {
  used: number | null; max: number | null; parts?: MonitorState['context']['parts']; local: boolean;
}) {
  const [compaction, setCompaction] = useState<CompactionModel | null>(null);
  useEffect(() => {
    setCompaction(null);
    if (!local || !max) return;
    const controller = new AbortController();
    api.get<{ model?: CompactionModel | null }>('/api/agent/compaction', controller.signal)
      .then(result => { if (!controller.signal.aborted) setCompaction(result?.model ?? null); }).catch(() => {});
    return () => controller.abort();
  }, [local, max]);
  const room = roomBeforeSummary(used, max, local ? compaction : null);
  const known = used !== null && max !== null && max > 0;
  const pct = known ? limited(used / max * 100) : null;
  const showParts = parts && used && [parts.system,parts.tools,parts.messages].every(n => Number.isSafeInteger(n) && n >= 0)
    && parts.system + parts.tools + parts.messages === used;
  const pin = tr('Show context length in the toolbar');
  return <section className="perf-context" data-tone={pct !== null && pct >= 90 ? 'danger' : pct !== null && pct >= 75 ? 'warn' : undefined}>
    <div className="perf-heading">
      <h3>{tr('Context')}</h3>
      <button type="button" className="st-btn st-btn--icon" title={pin} aria-label={pin} aria-pressed={pinned} onClick={onPin}>
        <Icon name="pin" size={15}/>
      </button>
      {pct !== null && <strong>{percent(pct)}</strong>}
    </div>
    {known && <div className="perf-segments" role="meter" aria-label={tr('Context window used')}
      aria-valuenow={Number(pct!.toFixed(1))} aria-valuemin={0} aria-valuemax={100}>
      <span style={{width: `${pct}%`}}/>
    </div>}
    <div className="perf-context-count">
      <span>{max ? tr('{0} of {1} tokens', [count(used), count(max)]) : used !== null ? tr('{0} tokens',[count(used)]) : tr('Not reported')}</span>
      {known && <span>{tr('{0} left',[count(Math.max(0,max-used))])}</span>}
    </div>
    {room !== null && <Row label="Room left before older messages are summarized">{count(room)}</Row>}
    {showParts && <Details label="Context breakdown">
      <Row label="System">{count(parts.system)}</Row>
      <Row label="Tools">{count(parts.tools)}</Row>
      <Row label="Messages">{count(parts.messages)}</Row>
    </Details>}
  </section>;
}

function Resource({ label, value, capacity }: {label: string; value: number | null; capacity?: number}) {
  const memory = capacity !== undefined;
  const ok = hasReading(value) && value >= 0 && (memory || value <= 100);
  const total = memory ? capacity : 100;
  const pct = ok && total > 0 ? limited(value / total * 100) : null;
  return <div>
    <Row label={label}>{!ok ? <span className="perf-unavailable">{tr('Not reported')}</span> : memory ? <>{Number(value.toFixed(1))}<span>{total > 0 && ` / ${Number(total.toFixed(1))}`} GB</span></> : `${Math.round(value)}%`}</Row>
    {pct !== null && <div className="perf-track" aria-hidden="true"><i style={{width: `${pct}%`}}/></div>}
  </div>;
}

// The same sensor projection as Monitor, without its log, charts or extra timers.
// Recheck at the freshness deadline even if the event stream goes silent.
const Device = memo(function Device() {
  useStore(s => s.language);
  const native = useSyncExternalStore(subscribeNative, nativeState);
  const hardware = useStore(s => s.hardware);
  const config = useStore(s => s.engine?.engine);
  const instance = chatInstance(native);
  const primary = instance && instanceReady(instance) ? instance : undefined;
  const runtime = primary?.metrics?.engine;
  const details = primary && instanceEngineDetails(primary, native?.engine);
  const version = details ? details.version : config?.running ? config.version : null;
  const backend = details ? details.backend ?? hardware?.accelerator?.backend : config?.running ? config.backend : null;
  const offline = useStore(s => s.connection === 'offline');
  const host = useStore(s => s.monitor);
  const sensors = useMemo(() => native && native.instances.length ? nativeSensors(native, hardware) : null, [native, hardware]);
  const at = engineTime(sensors?.reporting.find(i => i.metrics?.hardware)?.metrics?.time);
  const hostAt = host?.sampledAt || host?.history.at(-1)?.t;
  const [, wake] = useState(0);
  const now = Date.now();
  const deadline = Math.min(...[at,hostAt].filter(hasReading).map(n => n + staleMs).filter(n => n > now && n <= now + 2 * staleMs));
  useEffect(() => {
    if (!Number.isFinite(deadline)) return;
    const id = setTimeout(() => wake(v => v + 1), Math.max(1,deadline - Date.now() + 1));
    return () => clearTimeout(id);
  },[deadline]);
  const stale = isStale(at,now);
  const current = offline || isStale(hostAt,now) ? null : host;
  // Project exactly as Monitor does. A demo host must never replace a
  // paused GPU with an apparently current sample from another source.
  const projected = !!sensors?.hasHardware;
  const h: MonitorState['hardware'] | undefined = projected
    ? withHostSensors({ hardware:sensors.sensors }, current, stale).hardware : current?.hardware;
  const illustrative = projected ? native?.instances.some(i => i.metrics?.simulated) :
    Object.values(current?.telemetry ?? {}).includes('demo');
  const paused = offline || (projected ? stale : isStale(hostAt, now));
  const sampled = projected ? at : hostAt;
  const devices = defaultGpuSet(hardware?.gpus ?? []);
  const cards = h?.gpus;
  const single = devices.length < 2;
  const shared = devices.length > 0 && devices.every(d => d.unified);
  const vram = gpuMetric(devices,cards,'memoryUsedGb') ?? (single ? h?.vramUsedGb : null) ?? null;
  const total = devices.length && cards?.some(c=>hasReading(c.memoryUsedGb))
    ? gpuTotalShown(devices,cards,vram) : h?.vramTotalGb;
  const gpu = gpuMetric(devices,cards,'utilizationPct','mean') ?? (single ? h?.gpuLoad : null) ?? null;
  const temp = gpuMetric(devices,cards,'temperatureC','max') ?? (single ? h?.gpuTempC : null);
  const power = gpuMetric(devices,cards,'powerW') ?? (single ? h?.powerW : null);
  const identity = single ? shortGpuName(devices[0]?.name ?? '') : tr('{0} GPUs', [count(devices.length)]);
  const available = h && [gpu,vram,h.cpuLoad,h.ramUsedGb,temp,power].some(hasReading);
  return <section className="perf-device">
    <div className="perf-heading"><h3>{tr(paused ? 'Last readings' : 'System now')}{illustrative && <> · {tr('Illustrative')}</>}</h3>
      {hasReading(power) && <span>{Math.round(power)} W</span>}
    </div>
    {(identity || hasReading(temp)) && <div className="perf-device-id">
      <bdi title={single ? devices[0]?.name : undefined}>{identity || tr('GPU')}</bdi>
      {hasReading(temp) && <span title={tr('GPU temperature')}>
        {!single && tr('Hottest GPU')}<Icon name="thermometer" size={16}/>{Math.round(temp)}°C
      </span>}
    </div>}
    {available ? <div className="perf-resources">
      <Resource label={single ? 'GPU' : 'GPU avg.'} value={gpu}/>
      <Resource label="CPU" value={h.cpuLoad ?? null}/>
      {!shared && <Resource label="VRAM" value={vram} capacity={total ?? 0}/>}
      <Resource label={shared ? 'Shared memory' : 'RAM'} value={h.ramUsedGb} capacity={h.ramTotalGb}/>
    </div> : <p>{tr(stale || offline || isStale(hostAt,now) ? 'Updates paused' : 'Not reported')}</p>}
    {(primary || version || backend) && <Details label="Engine details">
      {hasReading(sampled) && <Row label="Sample time">{new Date(sampled).toLocaleTimeString()}</Row>}
      {primary && <Row label="Current engine">{primary.label}</Row>}
      {version && <Row label="Version">{version}</Row>}
      {backend && <Row label="Backend">{backend}</Row>}
      {hasReading(runtime?.max_context) && <Row label="Context limit">{count(runtime.max_context)}</Row>}
      {hasReading(runtime?.expert_slots) && hasReading(runtime?.experts) && runtime.experts > 0 &&
        <Row label="Expert cache">{count(runtime.expert_slots)} / {count(runtime.experts)}</Row>}
      {hasReading(runtime?.expert_cache_mib) && runtime.expert_cache_mib > 0 &&
        <Row label="Memory">{Number((runtime.expert_cache_mib/1024).toFixed(2))} GB</Row>}
    </Details>}
    {!single && available && <Details label="GPUs">
      {devices.map(device=>{
        const r = cards?.find(c => c.id === gpuId(device));
        return <Row key={gpuId(device)} label={shortGpuName(device.name)}>
          {[hasReading(r?.utilizationPct) && percent(r.utilizationPct),hasReading(r?.memoryUsedGb) && `${r.memoryUsedGb.toFixed(1)} GB`,
            hasReading(r?.temperatureC) && `${Math.round(r.temperatureC)}°C`].filter(Boolean).join(' · ') || '—'}
        </Row>;
      })}
    </Details>}
  </section>;
});

const phaseLabels = { reading: 'First token', thinking: 'Thinking time', writing: 'Writing time', tools: 'Tool time' };

function AgentDetails({ usage: a }: { usage: NonNullable<ChatMessage['agentUsage']> }) {
  // Partial observations can be useful, but they must never read as a whole-turn cache hit rate.
  const coverage = (seen: number | undefined, total: number) => seen !== total ? ` · ${count(seen ?? 0)}/${count(total)}` : '';
  return <>
    <Row label="Model requests">{count(a.requests)}</Row>
    {a.reported !== a.requests && <Row label="Usage reports">{count(a.reported)} / {count(a.requests)}</Row>}
    {a.firstTextMs !== undefined && <Row label="First text">{preciseTime(a.firstTextMs)}</Row>}
    {a.freshInput !== undefined && <Row label="Uncached input">{count(a.freshInput)}</Row>}
    {a.readReports && a.readReports < a.requests ? <Row label="Cached tokens">{count(a.cacheReads)}{coverage(a.readReports, a.requests)}</Row> : null}
    {a.cacheWrites !== undefined && <Row label="Cache writes">{count(a.cacheWrites)}{coverage(a.writeReports, a.requests)}</Row>}
    {a.helperRequests ? <>
      <Row label="Helper requests">{count(a.helperRequests)}</Row>
      <Row label="Helper tokens">{count(a.helperTokens)}{coverage(a.helperReported, a.helperRequests)}</Row>
    </> : null}
    {a.reportedTokens !== undefined && (a.helperRequests || a.compactions || a.requests > 1 || a.requests !== a.reported) ?
      <Row label="All reported tokens">{count(a.reportedTokens)}</Row> : null}
    {a.retries ? <Row label="Retries">{count(a.retries)}</Row> : null}
    {a.compactions ? <Row label="Compactions">{count(a.compactions)}</Row> : null}
    {a.summaryTokens !== undefined && <Row label="Summary tokens">{count(a.summaryTokens)}</Row>}
  </>;
}

function ReplyDetails({reply, info, now, messages}: {
  reply: ChatMessage; info: ReturnType<typeof replyPerformance>; now: number; messages: ChatMessage[];
}) {
  const timeline = replyTimeline(reply, now);
  const comparison = useMemo(() => replyComparison(messages, reply),[messages, reply]);
  const longest = Math.max(1,timeline.durationMs ?? 0,...timeline.phases.map(p => p.ms));
  const estimatedPeak = info.samples.some(s => s.estimated && s.tps === info.peak);
  return <Details label="Reply details">
    {timeline.phases.length > 0 && <div className="perf-phases">
      {timeline.phases.map(p => <div key={p.kind}>
        <span>{tr(phaseLabels[p.kind])}</span>
        <div className="perf-track" aria-hidden="true"><i style={{width: `${100 * p.ms / longest}%`}}/></div>
        <strong>{preciseTime(p.ms)}</strong>
      </div>)}
      {timeline.toolCount > 1 && <small>{tr('Tool time includes parallel calls.')}</small>}
    </div>}
    {reply.agentUsage && <AgentDetails usage={reply.agentUsage}/>}
    {timeline.toolCount > 0 && <Row label="Tool calls">{timeline.toolCount}</Row>}
    {info.quant && <Row label="Quantization">{info.quant}</Row>}
    {reply.contextMax && <Row label="Context limit">{count(reply.contextMax)}</Row>}
    {info.cachedTokens !== null && <Row label="Cached tokens">{count(info.cachedTokens)}{info.hitRate !== null && ` · ${percent(info.hitRate)}`}</Row>}
    {info.expertHitRate !== null && <Row label="Expert cache hit rate">{percent(info.expertHitRate)}</Row>}
    {info.average !== null && <Row label="Average speed">{info.estimated && '≈'}{formatSpeed(info.average)} tok/s</Row>}
    {info.peak !== null && <Row label="Peak speed">{estimatedPeak && '≈'}{formatSpeed(info.peak)} tok/s</Row>}
    {comparison && <div className="perf-compare">
      <Row label="Same model in this chat">{formatSpeed(comparison.averageTps)} tok/s</Row>
      <p>{tr('{0} vs. previous average',
        [`${comparison.changePct > 0 ? '+' : ''}${percent(comparison.changePct)}`])} · n = {count(comparison.count)}</p>
    </div>}
    {!reply.agentUsage && !timeline.phases.length && !timeline.toolCount && !info.quant && !reply.contextMax && info.cachedTokens === null &&
      info.expertHitRate === null && info.average === null && info.peak === null && <p>{tr('Not reported')}</p>}
  </Details>;
}

function activeContext(reply: ChatMessage) {
  const tokens = !reply.agentTurn && hasReading(reply.inputTokens) && hasReading(reply.tokens)
    ? reply.inputTokens + reply.tokens : null;
  return { used: reply.contextUsed ?? tokens, max: reply.contextMax ?? null };
}

export function displayInputTokens(
  reply: Pick<ChatMessage, 'inputTokens' | 'streaming' | 'agentTurn' | 'usageSource' | 'contextUsed'>,
  prefill: Pick<LivePrefillInfo, 'liveContext' | 'promptTokens'> | null | undefined,
  earlier: boolean,
): number | null | undefined {
  if (!earlier && reply.streaming) {
    if (prefill?.liveContext && prefill.promptTokens != null && prefill.promptTokens > 0) {
      return prefill.promptTokens;
    }
    if (reply.agentTurn && reply.usageSource !== 'reported') {
      return prefill?.promptTokens ?? reply.contextUsed ?? null;
    }
    return reply.inputTokens ?? prefill?.promptTokens ?? null;
  }
  return reply.inputTokens;
}

/** G-19 (#7935, #8924, #11206, PR #11207): Opt-in per-chat MCP server toggles + context token cost at bottom of Performance sidebar. */
function PerformanceMcpTools({ session, maxContext }: { session: Session | null; maxContext: number | null }) {
  const featureOn = usePerChatMcpEnabled();
  const [view, setView] = useState<ChatMcpToolsView | null>(null);
  const [busy, setBusy] = useState<string | null>(null);
  const [changedMidChat, setChangedMidChat] = useState(false);

  useEffect(() => {
    setChangedMidChat(false);
    if (!featureOn || !session?.id) {
      setView(null);
      return;
    }
    const controller = new AbortController();
    fetchChatMcpTools(session.id, maxContext, controller.signal)
      .then(res => { if (!controller.signal.aborted) setView(res); })
      .catch(() => { if (!controller.signal.aborted) setView(null); });
    return () => controller.abort();
  }, [featureOn, session?.id, maxContext]);

  if (!featureOn || !session?.id) return null;

  const servers = view?.servers ?? [];
  async function onToggle(serverName: string, nextEnabled: boolean) {
    if (!session?.id || busy) return;
    setBusy(serverName);
    try {
      const updated = await toggleChatMcpServer(session.id, serverName, nextEnabled, maxContext);
      setView(updated);
      if ((session.messages?.length ?? 0) > 0) setChangedMidChat(true);
    } finally {
      setBusy(null);
    }
  }

  return (
    <section className="perf-mcp-tools" aria-label={tr('MCP tools in this chat')}>
      <div className="perf-heading">
        <h3>{tr('MCP tools')}</h3>
        {view && (
          <span>
            {tr('{0} tools', [count(view.activeTools)])} · ~{count(view.activeTokens)} {tr('tok')}
          </span>
        )}
      </div>
      {view?.overQuarterContext && (
        <p className="perf-mcp-warn" role="status">
          <Icon name="warning" size={14} />
          {tr('MCP tools use more than 25% of this model’s context window.')}
        </p>
      )}
      {view && view.savedTokens > 0 && (
        <p className="perf-mcp-saved">
          {tr('Saving ~{0} tokens per prompt in this chat', [count(view.savedTokens)])}
        </p>
      )}
      {servers.length === 0 ? (
        <p>{tr('No connected MCP servers.')}</p>
      ) : (
        <div className="perf-mcp-list">
          {servers.map(s => (
            <div key={s.name} className="perf-mcp-row" data-enabled={s.enabled || undefined}>
              <div className="perf-mcp-info">
                <strong dir="auto">{s.displayName}</strong>
                <small>
                  {tr('{0} tools', [count(s.toolCount)])}
                  {s.tokens > 0 ? ` · ~${count(s.tokens)} ${tr('tok')}` : ''}
                  {s.state !== 'ready' ? ` · ${tr(s.state)}` : ''}
                </small>
              </div>
              <button
                type="button"
                className="st-toggle"
                role="switch"
                aria-checked={s.enabled}
                aria-label={tr('Toggle {0} tools in this chat', [s.displayName])}
                disabled={busy !== null}
                onClick={() => void onToggle(s.name, !s.enabled)}
              />
            </div>
          ))}
        </div>
      )}
      {changedMidChat && (
        <p className="perf-mcp-note" role="status">
          {tr('Changing tools in an active chat makes the model re-read the prompt once.')}
        </p>
      )}
    </section>
  );
}

export function PerformancePanel({session, replyId, inline, pinned, onPin, onLatest, onClose}: Props) {
  const {last, status, m, attributed, remote, ready, now, prefill} = useChatReadout(session);
  const selected = replyId ? session?.messages.find(r => r.id === replyId && r.role === 'assistant') : undefined;
  const reply = selected ?? last;
  const earlier = !!selected && selected !== last;
  const apiModel = reply ? !!reply.remoteModel : remote;
  const close = useRef<HTMLButtonElement>(null);
  const body = useRef<HTMLDivElement>(null);
  useEffect(() => { close.current?.focus({preventScroll:true}); }, [replyId]);
  useLayoutEffect(() => { if (body.current) body.current.scrollTop = 0; }, [reply?.id]);
  const info = reply && replyPerformance(reply,now);
  const speed = earlier ? info?.speed ?? null : m.speed;
  const prompt = earlier ? info?.promptSpeed ?? null : (prefill?.tokPerSec ?? m.promptSpeed);
  const livePrefill = !earlier && reply?.streaming && prefill?.kind === 'reading' ? prefill : null;
  const liveQueued = !earlier && reply?.streaming && prefill?.kind === 'queued';
  const estimate = earlier ? info?.estimated : m.speedEstimated;
  const { used, max } = earlier ? activeContext(selected) : {
    used: last ? m.used : ready && !remote ? 0 : null, max: !last && (remote || !ready) ? null : m.max,
  };
  const residency = !remote && !ready && (status === 'Unloaded · Loads on send' || status === 'Loading model…');
  const phase = earlier ? 'Earlier reply' : !reply || reply.streaming || residency ? status : reply.stopped ? 'Stopped' : reply.error ? 'Error' : 'Last reply';
  const example = reply?.usageSource === 'demo' || reply?.demo || reply?.example;
  const chart = info && info.samples.length >= 2;
  const showEstimates = estimate || info?.samples.some(s => s.estimated);
  const title = tr('Performance');
  return <aside id="chat-performance" className="performance" aria-label={title} data-inline={inline || undefined}>
    <header>
      <Icon name="activity" size={21}/><h2>{title}</h2>
      <button ref={close} data-initial-focus type="button" title={tr('Close')} aria-label={tr('Close')} className="st-btn st-btn--icon" onClick={onClose}>
        <Icon name="x" size={18}/>
      </button>
    </header>
    <div className="perf-body" ref={body}>
      <section className="perf-reply" key={reply?.id}>
        <div className="perf-heading">
          <h3 aria-live="polite">{tr(phase)}</h3>
          {info?.elapsedMs != null && <span>{preciseTime(info.elapsedMs)}</span>}
        </div>
        {earlier && <button className="perf-latest st-btn st-btn--ghost" type="button" onClick={onLatest}>
          <Icon name="arrow-up" size={15}/>{tr('Latest reply')}</button>}
        {info && reply && session ? <>
          {(example || showEstimates || (earlier && (reply.error || reply.stopped))) && <p className="perf-source">
            {[example && tr('Sample data'), showEstimates && tr(estimate ? 'Estimated speed' : 'Estimated chart'), earlier && reply.stopped && tr('Stopped'), earlier && reply.error && tr('Error')].filter(Boolean).join(' · ')}
          </p>}
          <div className="perf-rates">
            <div title={tr('Latest response speed')}>
              <span className={chart ? 'perf-key' : ''}>{tr('Decode')}</span>
              <strong dir="ltr">{estimate && speed !== null && <small>≈</small>}<Num value={speed} format={formatSpeed}/> <small>tok/s</small></strong>
            </div>
            <div title={tr('Prompt reading')}>
              <span>{tr('Prompt reading')}</span>
              <strong dir="ltr"><Num value={prompt} format={formatPrompt}/> <small>ppts</small></strong>
            </div>
          </div>
          {livePrefill && livePrefill.total !== null && livePrefill.total > 0 && <div className="perf-prefill-live">
            <Row label="Reading prompt">
              {livePrefill.pct !== null
                ? tr('{0} / {1} tokens ({2}%)', [count(livePrefill.done ?? 0), count(livePrefill.total), livePrefill.pct])
                : tr('{0} / {1} tokens', [count(livePrefill.done ?? 0), count(livePrefill.total)])}
            </Row>
            <div className="perf-track" role="progressbar" aria-label={tr('Reading prompt')}
              aria-valuemin={0} aria-valuemax={100} aria-valuenow={livePrefill.pct ?? 0}>
              <i style={{ width: `${limited(livePrefill.pct ?? 0)}%` }}/>
            </div>
          </div>}
          {liveQueued && <p className="perf-source">{tr('Queued · waiting for model…')}</p>}
          {chart ? <ReplySpeedChart samples={info.samples} duration={reply.streaming ? null : info.elapsedMs} firstToken={info.ttftMs}/>
            : <div className="perf-no-chart">
                {speed === null && prompt === null && <p>{tr(reply.streaming ? 'Waiting for speed' : 'Speed unavailable')}</p>}
                {info.ttftMs !== null && <Row label="First token">{preciseTime(info.ttftMs)}</Row>}
              </div>}
        </> : <p>{tr(residency || (remote && !ready) ? status : ready ? 'Speed and timing will appear with the first reply.' : 'Load a model to start chatting.')}</p>}
      </section>
      {(reply || ready) && <Context used={used} max={max} pinned={pinned} onPin={onPin} local={!apiModel && !earlier && ready}
        parts={earlier ? undefined : attributed?.context.parts}/>}
      {info && reply && session && <section className="perf-meta">
        {reply.model && <Row label="Model">{reply.model}</Row>}
        <Row label="Input tokens">{count(displayInputTokens(reply, prefill, earlier))}</Row>
        {reply.tokens != null && reply.tokens > 0 && <Row label="Output tokens">{reply.usageSource === 'estimated' || (reply.streaming && estimate) ? '≈' : ''}{count(reply.tokens)}</Row>}
        <ReplyDetails reply={reply} info={info} now={now} messages={session.messages}/>
      </section>}
      {!apiModel && <Device/>}
      <PerformanceMcpTools session={session} maxContext={max}/>
    </div>
    <footer><button type="button" className="menu__item" onClick={() => go('monitor')}><Icon name="gauge" size={19}/>
      {tr('Open Monitor')}<Icon name="chevron" size={15}/>
    </button></footer>
  </aside>;
}
