import '../styles/monitor.css';
import { lazy, Suspense, useEffect, useMemo, useRef, useState, type ReactNode } from 'react';
import { Screen } from '../components/layout';
import { ListLoading } from '../components/ListTools';
import { ModelLogo } from '../components/ModelLogo';
import { Gauge, MonitorHistory, MonitorSpark } from '../components/charts';
import { Bar, Btn, Icon, Seg, Select, type IconName } from '../components/ui';
import { Popover } from '../components/Popover';
import { MonitorCaches, MonitorRequests, MonitorQueue, MonitorApiKeys } from '../components/MonitorDetails';
import { localeTag, tr } from '../lib/i18n';
import { duration, relTime } from '../lib/format';
import { go, pushToast, refreshMonitor, useStore } from '../lib/store';
import { api } from '../lib/client';
import { useChatChoice } from '../lib/use-chat-choice';
import { useMoney } from '../lib/money';
import { useKept } from '../lib/kept-state';
import { useNative, nativeRouting, refreshNative, type NativeInstance } from '../lib/native';
import { instanceReady } from '../lib/no-model';
import { nativeMonitorData, withHostSensors } from '../lib/native-monitor';
import { scopedMonitor, instanceLabel, deviceLabel } from '../lib/runtime-models';
import { sampleRange } from '../lib/monitor-time';
import { defaultGpuSet, gpuId, gpuMetric, gpuReported, gpuTotalShown, hasReading, shortGpuName } from '../lib/monitor-hardware';
import { displayReading, isStale, requestStatus, retainReadings, staleMs } from '../lib/monitor-display';
import { captureSnapshot, type MonitorSnapshot } from '../lib/snapshot';
import type { Hardware, MonitorState, RuntimeModel } from '../lib/types';

const noTimes: number[] = [];
const SnapshotDialog = lazy(() => import('../components/SnapshotDialog').then((m) => ({ default: m.SnapshotDialog })));
const BenchmarkDialog = lazy(() => import('../components/BenchmarkDialog').then((m) => ({ default: m.BenchmarkDialog })));
import type { BenchmarkTarget } from '../components/BenchmarkDialog';
const number = (value: number | null | undefined, digits = 0) =>
  hasReading(value) ? value.toLocaleString(localeTag(), { maximumFractionDigits: digits, minimumFractionDigits: digits }) : '—';
const percent = (used: number | null | undefined, total: number | null | undefined) =>
  hasReading(used) && hasReading(total) && total > 0 ? Math.max(0, Math.min(100, (used / total) * 100)) : null;

function Help({ label, text }: { label: string; text: string }) {
  const [anchor, setAnchor] = useState<HTMLButtonElement | null>(null);
  return (
    <>
      <button
        className="mon-help"
        aria-label={tr('About {0}', [label])}
        aria-expanded={!!anchor}
        aria-haspopup="dialog"
        type="button"
        onClick={(e) => setAnchor(e.currentTarget)}
      >
        <Icon name="info" size={15} />
      </button>
      {anchor && (
        <Popover title={label} width={312} anchor={anchor} onClose={() => setAnchor(null)}>
          <p className="small">{text}</p>
        </Popover>
      )}
    </>
  );
}

function ModelIdentity({ model }: { model: RuntimeModel }) {
  const suffix = instanceLabel(model).slice(model.family.length).replace(/^ · /, '');
  return (
    <span className="mon-identity" title={instanceLabel(model)}>
      <ModelLogo title={model.family} size={24} />
      <b>{model.family}</b>
      {suffix && <span className="muted">{suffix}</span>}
    </span>
  );
}

function OpenChat({ instance, current }: { instance?: NativeInstance; current: boolean }) {
  const { choose, blocked, switching } = useChatChoice(() => go('chat'));
  const remote = useStore((s) => !!s.remoteModel);
  const change = instance && (remote || !current);
  return (
    <Btn icon="chat" disabled={!!change && blocked} onClick={() => (change ? void choose(instance) : go('chat'))}>
      {tr(switching ? 'Working…' : change ? 'Use in Chat' : 'Open Chat')}
    </Btn>
  );
}

function Comparison({
  models,
  data,
  hardware,
  choose,
  staleIds,
  automatic,
}: {
  models: RuntimeModel[];
  data: MonitorState;
  hardware: Hardware | null;
  choose: (id: string) => void;
  staleIds: Set<string>;
  automatic: boolean;
}) {
  const [filter, setFilter] = useState('all');
  // Group activity on arrival only. Incoming samples must not move a row under the pointer.
  const [order] = useState(
    () => new Map([...models].sort((a, b) => (b.active || b.queued || 0) - (a.active || a.queued || 0)).map((m, i) => [m.id, i])),
  );
  const rows = [...models].sort((a, b) => (order.get(a.id) ?? Infinity) - (order.get(b.id) ?? Infinity));
  const counts = new Map<string, number>();
  const phase = (m: RuntimeModel) =>
    staleIds.has(m.id)
      ? 'Updates paused'
      : m.status === 'unloading'
        ? 'Unloading'
        : m.phase === 'idle' && m.queued > 0
          ? 'Queued'
          : m.phase.charAt(0).toUpperCase() + m.phase.slice(1);
  for (const m of models) counts.set(phase(m), (counts.get(phase(m)) ?? 0) + 1);
  const filtered = filter === 'all' ? rows : rows.filter((i) => i.active > 0 || i.queued > 0);
  return (
    <section className="st-card mon-compare">
      <div className="mon-row">
        <h2>
          <Icon name="models" />
          {tr('Model activity')}
        </h2>
        <span className="muted">{[...counts].map(([label, count]) => number(count) + ' ' + tr(label)).join(' · ')}</span>
        {(models.length > 4 || filter !== 'all') && (
          <Select
            value={filter}
            onChange={setFilter}
            ariaLabel={tr('Filter models')}
            options={[
              { value: 'all', label: 'All models' },
              { value: 'active', label: 'Active or queued' },
            ]}
          />
        )}
      </div>
      <div className="mon-model-row muted xs" aria-hidden="true">
        {['Model / device', 'Generation speed', 'Prompt reading', 'State', 'Active / queued'].map((label) => (
          <span key={label}>{tr(label)}</span>
        ))}
      </div>
      {filtered.map((m) => {
        const last = data.latestByModel?.[m.id];
        const writing = m.phase === 'generating' || m.phase === 'thinking',
          reading = m.phase === 'reading';
        const rate = (live: boolean, value: number | null | undefined, label: string, prompt = false) => (
          <span>
            <small className="mon-mobile">{tr(label)}</small>
            <b>{hasReading(value) ? number(value, 1) + ' tok/s' : '—'}</b>
            <small>
              {tr(
                live
                  ? staleIds.has(m.id)
                    ? 'Last reading'
                    : prompt && writing
                      ? 'Prefill this request'
                      : 'Now'
                  : last
                    ? 'Last request'
                    : 'No request yet',
              )}
            </small>
          </span>
        );
        return (
          <button key={m.id} type="button" className="mon-model-row" onClick={() => choose(m.id)}>
            <span>
              <ModelIdentity model={m} />
              <small>{tr(automatic && !m.gpuIds.length ? 'Automatic GPU' : deviceLabel(m.gpuIds, hardware))}</small>
            </span>
            {rate(writing, writing ? m.outputTps : last?.tps, 'Generation speed')}
            {reading && m.prompt.total > 0 ? <span>
              <small className="mon-mobile">{tr('Prompt reading')}</small>
              <b>{hasReading(m.promptTps) ? number(m.promptTps, 0) + ' tok/s' : `${number(m.prompt.pct)}%`}</b>
              <small>{tr('{0} / {1} tokens ({2}%)', [number(m.prompt.done), number(m.prompt.total), Math.round(m.prompt.pct)])}</small>
            </span> : rate(reading || writing, reading || writing ? m.promptTps : last?.promptTps, 'Prompt reading', true)}
            <span className="mon-badge" data-phase={staleIds.has(m.id) ? 'stale' : m.phase}>
              {tr(phase(m))}
            </span>
            <span>
              <small className="mon-mobile">{tr('Active / queued')}</small>
              {number(m.active)} / {number(m.queued)} <Icon name="chevron" size={14} />
            </span>
          </button>
        );
      })}
      {!filtered.length && <p className="muted">{tr('No active requests')}</p>}
      <p className="small muted">{tr('Select a model for its context and speed. GPU readings and system RAM are shared host measurements.')}</p>
    </section>
  );
}

function Performance({
  data,
  stale,
  historyStale,
  at,
  detailed,
  timestamps,
  range,
  onRequests,
  onRetry,
  pending,
  simulated,
  native,
}: {
  data: MonitorState;
  stale: boolean;
  historyStale: boolean;
  at?: number;
  detailed: boolean;
  timestamps: number[];
  range?: string;
  onRequests: () => void;
  onRetry: () => void;
  pending: boolean;
  simulated: boolean;
  native: boolean;
}) {
  const { active, idle, waiting, writing, reading, status, last, recent, rate, secondary } = displayReading(data);
  const done = data.generation?.done,
    limit = data.generation?.total;
  const title = reading ? 'Prompt reading' : idle && last ? 'Last completed reply' : 'Generation speed';
  const showLast = !!last && !idle && !detailed;
  const used = reading && data.prompt.total > 0 ? data.prompt.total : data.context.usedTokens;
  const max = data.context.maxTokens;
  const fill = percent(used, max);
  const showContext = hasReading(used) && used >= 0 && (reading || ['reported', 'estimated', 'demo'].includes(data.telemetry?.context ?? ''));
  const progress = reading ? percent(data.prompt.done, data.prompt.total) : null;
  const hasHistory = data.history.some((s) => hasReading(s.outputTps) || hasReading(s.promptTps));
  const age = at && Date.now() >= at ? tr('{0} ago', [number((Date.now() - at) / 1000) + ' s']) : tr('Last update unknown');
  const previous = recent && recent !== last ? requestStatus(recent) : '';
  const contextTitle = tr(stale ? 'Last known context' : idle ? 'Last reply context' : 'Context window');
  const contextUsage = hasReading(fill) ? tr('{0} of {1} tokens used', [number(used), number(max)]) : tr('{0} tokens used', [number(used)]);
  const compact = !showLast;
  const count = active ? done : idle ? last?.tokensOut : null;
  const stateLabel = stale ? 'Updates paused' : idle && (!recent || status === 'Done') ? 'Idle' : status;
  const description = reading
    ? hasReading(progress)
      ? tr('{0} of {1} tokens read ({2}%)', [number(data.prompt.done), number(data.prompt.total), Math.round(progress)])
      : tr('Reading prompt…')
    : waiting
      ? tr('{0} queued', [number(data.queue.waiting)])
      : hasReading(count)
        ? tr('{0} tokens generated', [number(count)])
        : idle && recent
          ? tr('Latest request') + ' · ' + tr(status)
          : tr(data.phaseLabel);
  return (
    <>
      <section className="st-card mon-hero" data-chart={hasHistory} aria-label={tr('Model performance')}>
        <div className="mon-lead">
          <div className="mon-row">
            <h2>
              <Icon name={reading ? 'bolt' : 'gauge'} />
              {tr(stale ? 'Last reading' : title)}
              <Help
                label={tr(title)}
                text={tr(
                  'Generation speed measures how many tokens the model writes per second (decode). Prompt reading measures how fast it processes the input (prefill).',
                )}
              />
            </h2>
            <span
              role="status"
              className="mon-badge"
              data-phase={stale ? 'stale' : waiting ? 'queued' : idle && status === 'Error' ? 'error' : data.phase}
            >
              {stale ? <Icon name="warning" size={14} /> : null}
              {tr(stateLabel)}
            </span>
          </div>
          {hasReading(rate) ? (
            <div className="mon-speed num">
              <strong>{number(rate, reading ? 0 : 1)}</strong> tok/s
            </div>
          ) : (
            <strong className="mon-missing">
              {tr(waiting ? 'Waiting for a slot' : stale ? 'No reading yet' : active ? 'Waiting for speed' : 'Speed unavailable')}
            </strong>
          )}
          <div className="mon-sub muted">
            {stale ? (
              <>
                {tr(
                  active
                    ? reading
                      ? 'Last seen reading'
                      : writing && data.phase === 'thinking'
                        ? 'Last seen thinking'
                        : 'Last seen generating'
                    : 'Last update',
                )}{' '}
                · {age}
              </>
            ) : (
              <>
                {description}
                {idle && hasReading(last?.durationMs) && ' · ' + duration(last.durationMs)}
                {previous && idle && last ? ' · ' + tr('Latest request') + ' · ' + tr(previous) : null}
              </>
            )}
          </div>
          {!stale && active && data.activeCaller?.label && (
            <div className="mon-client-pill small" title={data.activeCaller.label}>
              <Icon name="activity" size={13} />
              <span>{tr('Active client')}: <strong>{data.activeCaller.label}</strong></span>
            </div>
          )}
          {!stale && hasReading(progress) && <Bar value={progress} label={tr('Reading your message')} tone="info" />}
          {detailed && writing && hasReading(done) && hasReading(limit) && limit > 0 && (
            <div className="mon-output small">
              {tr('Output limit used')} · {number(done)} / {number(limit)}
            </div>
          )}
          {data.telemetry?.throughput === 'estimated' && <span className="small muted">{tr('Estimated')}</span>}
          {detailed && native && !at && !stale && <div className="mon-output small">{tr('Last update unknown')}</div>}
          {active && data.queue.waiting > 0 && <div className="mon-output small">{tr('{0} queued', [number(data.queue.waiting)])}</div>}
          {compact && showContext && (
            <div className="mon-output small">
              {contextTitle} · {contextUsage}
            </div>
          )}
          {hasReading(secondary) && (
            <div className="mon-prefill mon-row">
              <span>
                <Icon name="bolt" size={18} />
                {tr('Prompt reading')}
              </span>
              <b className="num">{number(secondary)} tok/s</b>
            </div>
          )}
          {idle && !detailed && last && (
            <Btn size="sm" variant="ghost" icon="clock" onClick={onRequests}>
              {tr('View requests')}
            </Btn>
          )}
          {stale && (
            <Btn size="sm" icon="refresh" onClick={onRetry} disabled={pending}>
              {tr(pending ? 'Retrying…' : 'Retry connection')}
            </Btn>
          )}
        </div>
        {hasHistory && <MonitorHistory history={data.history} timestamps={timestamps} range={range} detailed={detailed} stale={historyStale} />}
      </section>
      {showLast && (
        <div className="mon-pair">
          {showContext && (
            <section className="st-card mon-context">
              {hasReading(fill) && <Gauge value={fill} label={number(fill) + '%'} />}
              <div>
                <h2>{contextTitle}</h2>
                <p>{contextUsage}</p>
                {hasReading(fill) && (
                  <p className="small muted">
                    {tr(native || simulated || data.telemetry?.context === 'estimated' ? 'About {0} tokens left' : '{0} tokens remaining', [
                      number(Math.max(0, max - used)),
                    ])}
                  </p>
                )}
              </div>
            </section>
          )}
          <section className="st-card mon-last">
            <div className="mon-row">
              <h2>
                <Icon name="clock" />
                {tr('Last completed reply across chats')}
              </h2>
              <Btn size="sm" variant="ghost" iconRight="chevron" onClick={onRequests}>
                {tr('View requests')}
              </Btn>
            </div>
            {stale && Number.isFinite(Date.parse(last.at)) && <time className="small muted" dateTime={last.at}>{relTime(last.at)}</time>}
            <dl>
              {[
                [number(last.tokensOut), 'Output tokens'],
                [hasReading(last.durationMs) ? duration(last.durationMs) : '—', 'Duration'],
                [hasReading(last.tps) ? number(last.tps, 1) + ' tok/s' : '—', 'Avg. generation'],
              ].map(([value, label]) => (
                <div key={label}>
                  <dt>{tr(label)}</dt>
                  <dd className="num">
                    {value.split(' ')[0]} <small>{value.split(' ').slice(1).join(' ')}</small>
                  </dd>
                </div>
              ))}
            </dl>
          </section>
        </div>
      )}
    </>
  );
}

function MonitorMetric({
  label,
  icon,
  value,
  unit,
  sub,
  chart,
  hint,
}: {
  label: string;
  icon: IconName;
  value: number | null | undefined;
  unit: string;
  sub: ReactNode;
  chart?: ReactNode;
  hint?: string;
}) {
  return (
    <section className="st-card monitor-metric" aria-label={label}>
      <div className="st-metric__label" title={hint}>
        <Icon name={icon} size={19} />
        {label}
        {hint && <Help label={label} text={hint} />}
      </div>
      <div className="mon-reading num">
        <b>{number(value, icon === 'memory' ? 1 : 0)}</b>
        {hasReading(value) && <span>{unit}</span>}
      </div>
      <div className="small muted">{hasReading(value) ? sub : tr('Not reported')}</div>
      {chart}
    </section>
  );
}

/** The host streams automatically. Renew just the sensor watch while visible. */
function useWatch() {
  const [failed, setFailed] = useState(false);
  const [pending, setPending] = useState(false);
  const poll = useRef<AbortController | null>(null);
  const retrying = useRef(false);
  useEffect(() => {
    const watch = () => {
      if (document.visibilityState === 'hidden' || retrying.current || poll.current) return;
      const controller = new AbortController();
      poll.current = controller;
      const timeout = setTimeout(() => controller.abort(), 9500);
      const finish = (error: boolean) => {
        clearTimeout(timeout);
        if (poll.current !== controller) return;
        poll.current = null;
        setFailed(error);
      };
      void api.get('/api/monitor?drives=1&watch=1', controller.signal).then(() => finish(false), () => finish(true));
    };
    // No timer at all while the window is hidden (#6928); coming back asks at once.
    let timer: ReturnType<typeof setInterval> | null = null;
    const follow = () => {
      if (timer !== null) { clearInterval(timer); timer = null; }
      if (document.visibilityState === 'hidden') return;
      watch();
      timer = setInterval(watch, 10000);
    };
    follow();
    document.addEventListener('visibilitychange', follow);
    return () => {
      poll.current?.abort();
      poll.current = null;
      if (timer !== null) clearInterval(timer);
      document.removeEventListener('visibilitychange', follow);
    };
  }, []);
  const retry = async () => {
    if (retrying.current) return;
    // A previous watch request must never overwrite a successful retry.
    retrying.current = true;
    poll.current?.abort();
    poll.current = null;
    setPending(true);
    try {
      await Promise.all([
        refreshNative(true),
        refreshMonitor(() => api.get<MonitorState>('/api/monitor?drives=1', AbortSignal.timeout(10000))),
      ]);
      setFailed(false);
    } catch {
      setFailed(true);
    } finally {
      retrying.current = false;
      setPending(false);
    }
  };
  return { failed, pending, retry };
}

/** Expire readings even when the stream still has heartbeats but no new measurements. */
function useSampleClock(next: number) {
  const [, wake] = useState(0);
  useEffect(() => {
    if (!Number.isFinite(next)) return;
    const timer = setTimeout(() => wake((n) => n + 1), Math.max(1, next - Date.now() + 1));
    return () => clearTimeout(timer);
  }, [next]);
}

export function MonitorScreen({ popout = false }: { popout?: boolean } = {}) {
  const { failed, pending, retry } = useWatch();
  const current = useNative(),
    offline = useStore((s) => s.connection === 'offline');
  const storedLive = useStore((s) => s.monitor),
    hardware = useStore((s) => s.hardware);
  const storedRuntime = useStore((s) => s.runtime),
    serving = useStore((s) => s.serving);
  const electricityPrice = useStore((s) => s.electricityPrice),
    money = useMoney();
  const [instanceSelection, setInstanceSelection] = useState('all');
  const [gpuSelection, setGpuSelection] = useKept<string | null>('monitor.gpu', null);
  const [cpuSelection, setCpuSelection] = useState('all');
  const [view, setView] = useKept<'overview' | 'detailed'>('monitor.view', 'overview');
  const [wide, setWide] = useKept<boolean>('monitor.wide', false);
  const [snapshot, setSnapshot] = useState<MonitorSnapshot | null>(null);
  const [benchmarkTarget, setBenchmarkTarget] = useState<BenchmarkTarget | null>(null);
  const [timeout, setTimedOut] = useState(false);
  const requestsRef = useRef<HTMLElement>(null);
  const lastGood = useRef<NativeInstance[]>([]);
  const retained = useMemo(() => (current?.instances.length ? retainReadings(current, lastGood.current) : null), [current]);
  const native = retained?.native ?? null;
  useEffect(() => {
    lastGood.current = native?.instances ?? [];
  }, [native]);
  const runtime = useMemo(() => (native ? nativeRouting(native, hardware, true) : storedRuntime), [native, hardware, storedRuntime]);
  const models = runtime?.instances ?? [];
  const selectedInstance = models.find((i) => i.id === instanceSelection) ?? (models.length === 1 ? models[0] : undefined);
  const selection = selectedInstance?.id ?? 'all',
    multipleScope = !selectedInstance && models.length > 1;
  const chooseInstance = (id: string) => {
    setInstanceSelection(id);
    setGpuSelection(null);
  };
  const lostSelection = instanceSelection !== 'all' && instanceSelection !== selection;
  useEffect(() => {
    if (!lostSelection) return;
    chooseInstance('all');
    pushToast('info', tr('The selected model was unloaded.'));
  }, [lostSelection]);
  // The host can tick more often than the model. Project large native logs only on native changes.
  const nativeProjection = useMemo(() => native && nativeMonitorData(native, hardware, selection), [native, hardware, selection]);
  const projected = nativeProjection ?? scopedMonitor(storedLive, runtime, selection, serving?.requests ?? []);
  const history = projected?.history;
  const indexed = !!native || projected?.telemetry?.thermals === 'engine';
  const times = useMemo(() => (!indexed && history ? history.map((s) => s.t) : []), [indexed, history]);
  const locale = localeTag();
  const range = useMemo(() => sampleRange(times, locale), [times, locale]);
  const sourceTime = projected?.sampledAt;
  const now = Date.now();
  const deadlines = [sourceTime, range?.last, ...models.map((m) => m.sampledAt)]
    .filter(hasReading)
    .map((at) => at + staleMs)
    .filter((t) => t > now && t <= now + 2 * staleMs);
  useSampleClock(Math.min(...deadlines));
  const staleIds = new Set(
    models
      .filter((m) => m.status === 'ready' && (!instanceReady(m) || retained?.interrupted.has(m.id) || isStale(m.sampledAt, now) || (offline && !native)))
      .map((m) => m.id),
  );
  const stale = native ? (multipleScope ? staleIds.size > 0 : staleIds.has(selection)) : offline || isStale(sourceTime, now);
  const historyStale = stale || isStale(range?.last, now);
  const baseData = projected && native ? withHostSensors(projected, storedLive, stale) : projected;
  const gatewayActive = (serving?.requests ?? [])
    .filter((r) => (r.state === 'generating' || r.state === 'queued') && (selection === 'all' || !r.instanceId || r.instanceId === selection))
    .reverse();
  const mergedQueue = (() => {
    const engineRows = baseData?.queueEntries ?? [];
    if (engineRows.length) return engineRows;
    return gatewayActive.map((r) => ({
      id: r.id,
      client: r.client || 'API client',
      model: r.model,
      endpoint: r.endpoint,
      waitMs: Date.parse(r.at) ? Math.max(0, Date.now() - Date.parse(r.at)) : null,
      state: r.state === 'generating' ? 'generating' as const : 'queued' as const,
      threadId: null,
    }));
  })();
  const mergedActiveCaller = baseData?.activeCaller
    ?? (gatewayActive.find((r) => r.state === 'generating')?.client
      ? { label: gatewayActive.find((r) => r.state === 'generating')!.client }
      : null);
  const mergedApiKeys = (() => {
    const engineKeys = baseData?.apiKeys;
    const hostUsage = serving?.apiKeyUsage ?? [];
    if (!engineKeys && !hostUsage.length) return null;
    const byName = new Map<string, NonNullable<MonitorState['apiKeys']>['entries'][number]>();
    for (const e of engineKeys?.entries ?? []) byName.set(e.name, { ...e });
    for (const u of hostUsage) {
      const prev = byName.get(u.name);
      if (prev) {
        prev.requests = prev.requests ?? u.requests;
        prev.tokensIn = prev.tokensIn ?? u.tokensIn;
        prev.tokensOut = prev.tokensOut ?? u.tokensOut;
        prev.lastUsedAt = prev.lastUsedAt ?? u.lastUsedAt;
      } else {
        byName.set(u.name, {
          name: u.name,
          active: u.active,
          requests: u.requests,
          tokensIn: u.tokensIn,
          tokensOut: u.tokensOut,
          lastUsedAt: u.lastUsedAt,
        });
      }
    }
    const entries = [...byName.values()];
    if (!entries.length && !engineKeys?.unlisted) return null;
    return {
      slots: engineKeys?.slots ?? null,
      reservedTotal: engineKeys?.reservedTotal ?? null,
      entries,
      unlisted: engineKeys?.unlisted ?? null,
    };
  })();
  const data = baseData ? { ...baseData, activeCaller: mergedActiveCaller, queueEntries: mergedQueue, apiKeys: mergedApiKeys } : baseData;
  const waitingForHost = !data || (!!current?.checking && !models.length);
  useEffect(() => {
    if (!waitingForHost) {
      setTimedOut(false);
      return;
    }
    const timer = setTimeout(() => setTimedOut(true), staleMs);
    return () => clearTimeout(timer);
  }, [waitingForHost]);
  if (!data || waitingForHost)
    return (
      <Screen title={tr('Monitor')}>
        {timeout || failed || offline ? (
          <section className="st-card mon-empty" role="status">
            <Icon name="warning" />
            <h2>{tr('Waiting for engine telemetry…')}</h2>
            <Btn onClick={retry} icon="refresh" disabled={pending}>
              {tr(pending ? 'Retrying…' : 'Retry connection')}
            </Btn>
          </section>
        ) : (
          <ListLoading label={tr('Waiting for engine telemetry…')} />
        )}
      </Screen>
    );
  // A display adapter that has no sensors and no memory of its own (an integrated one) cannot be measured; counting it would blank every total.
  const devices = (hardware?.gpus ?? []).filter((g) => g.backend !== 'vulkan' || g.vramGb > 0),
    defaultDevices = defaultGpuSet(devices),
    processors = hardware?.processors?.length ? hardware.processors : hardware ? [{ ...hardware.cpu, id: 'cpu', socket: '' }] : [];
  const assignedDevices = selectedInstance ? devices.filter((g) => selectedInstance.gpuIds.includes(gpuId(g))) : [];
  const gpuChoice =
    gpuSelection === 'assigned' && selectedInstance
      ? 'assigned'
      : devices.some((g) => gpuId(g) === gpuSelection)
        ? gpuSelection!
        : gpuSelection === 'all' || !assignedDevices.length ? 'all' : 'assigned';
  const cpuChoice = processors.some((p) => p.id === cpuSelection) ? cpuSelection : 'all';
  const selectedGpus =
    gpuChoice === 'assigned'
      ? devices.filter((g) => selectedInstance?.gpuIds.includes(gpuId(g)))
      : gpuChoice === 'all'
        ? defaultDevices
        : devices.filter((g) => gpuId(g) === gpuChoice);
  const selectedCpus = cpuChoice === 'all' ? processors : processors.filter((p) => p.id === cpuChoice);
  const multipleGpus = selectedGpus.length > 1,
    shared = selectedGpus.length > 0 && selectedGpus.every((g) => g.unified);
  const readings = data.hardware.gpus;
  // A card that cannot report a value (an integrated one with no temperature sensor) is left out of that value, and the card the figure is from is named.
  const report = (key: Parameters<typeof gpuMetric>[2], mode: Parameters<typeof gpuMetric>[3] = 'sum') =>
    gpuReported(selectedGpus, readings, key, mode);
  const gpuValue = (key: Parameters<typeof gpuMetric>[2], mode: Parameters<typeof gpuMetric>[3] = 'sum') => report(key, mode).value;
  const gpuLoad = gpuValue('utilizationPct', 'mean'),
    vram = gpuValue('memoryUsedGb'),
    temperature = gpuValue('temperatureC', 'max'),
    power = gpuValue('powerW'),
    powerLimit = gpuValue('powerLimitW'),
    pcieRx = gpuValue('pcieRxMbs');
  const vramTotal = gpuTotalShown(report('memoryUsedGb').partial ? report('memoryUsedGb').devices : selectedGpus, readings, vram);
  const singleReading = selectedGpus.length === 1 ? readings?.find((r) => r.id === gpuId(selectedGpus[0])) : undefined;
  const gen = singleReading?.pcieGen,
    width = singleReading?.pcieWidth;
  const cpu = cpuChoice === 'all' ? data.hardware.cpuLoad : data.hardware.cpus?.find((p) => p.id === cpuChoice)?.utilizationPct;
  const energyWh = data.hardware.energyWh,
    fan = gpuValue('fanPct', 'max'),
    clock = gpuValue('clockMhz', 'max');
  const readingsStrip = [
    hasReading(energyWh)
      ? { label: 'Energy since start', value: energyWh >= 1000 ? `${number(energyWh / 1000, 2)} kWh` : `${number(energyWh, 1)} Wh` }
      : null,
    hasReading(energyWh) && electricityPrice > 0 ? { label: 'Cost since start', value: money.format((energyWh / 1000) * electricityPrice) } : null,
    hasReading(fan) ? { label: 'GPU fan', value: `${number(fan)}%` } : null,
    hasReading(clock) ? { label: 'GPU clock', value: `${number(clock)} MHz` } : null,
    hasReading(data.hardware.cpuTempC) ? { label: 'CPU temperature', value: `${number(data.hardware.cpuTempC)}°C` } : null,
    hasReading(data.hardware.ssdTempC) ? { label: 'SSD temperature', value: `${number(data.hardware.ssdTempC)}°C` } : null,
  ].filter((line): line is { label: string; value: string } => line !== null);
  const whose = (key: Parameters<typeof gpuMetric>[2]) => {
    const r = report(key);
    return r.partial
      ? r.devices.map((d) => shortGpuName(d.name)).join(' + ') + ' · ' + number(r.devices.length) + ' / ' + number(selectedGpus.length)
      : null;
  };
  const historyGpu = (
    key: Parameters<typeof gpuMetric>[2],
    fallback: 'gpuLoad' | 'vramUsedGb' | 'gpuTempC' | 'powerW' | 'pcieRxMbs',
    mode: Parameters<typeof gpuMetric>[3] = 'sum',
  ) =>
    data.history.map((sample) =>
      sample.gpus
        ? gpuMetric(selectedGpus, sample.gpus, key, mode)
        : (
              sample.gpuIds
                ? selectedGpus.length === sample.gpuIds.length && selectedGpus.every((gpu) => sample.gpuIds!.includes(gpuId(gpu)))
                : gpuChoice === 'all'
            )
          ? sample[fallback]
          : null,
    );
  const historyCpu = data.history.map((sample) =>
    cpuChoice === 'all' ? sample.cpuLoad : sample.cpus?.find((p) => p.id === cpuChoice)?.utilizationPct,
  );
  const detailed = view === 'detailed';
  const timestamps = range ? times : noTimes;
  const count = models.length;
  const simulated = native
    ? native.instances.some((i) => i.metrics?.simulated === true)
    : runtime?.mode === 'simulated' || Object.values(data.telemetry ?? {}).includes('demo');
  const share = (diagnostics = false) =>
    setSnapshot(
      captureSnapshot({
        data: diagnostics ? { ...data, hardware: { ...data.hardware, cpuLoad: cpu, gpuLoad, vramUsedGb: vram, gpuTempC: temperature } } : data,
        model: selectedInstance,
        catalog: native?.catalog?.families,
        modelCount: count,
        simulated,
        gpuName: singleReading ? selectedGpus[0].name : undefined,
        stale,
        historyStale,
        diagnostics,
      }),
    );
  const chart = (label: string, values: (number | null | undefined)[], unit: string, maximum?: number, tone?: string) =>
    values.some(hasReading) ? (
      <MonitorSpark
        key={selection + gpuChoice + cpuChoice}
        label={tr(label)}
        data={values}
        unit={unit}
        timestamps={timestamps}
        maximum={maximum}
        tone={tone}
        stale={historyStale}
      />
    ) : null;
  const metricBar = (label: string, used: number | null | undefined, total: number | null | undefined) => {
    const level = percent(used, total);
    return hasReading(level) ? <Bar label={tr(label)} value={level} /> : null;
  };
  const ram = data.hardware.ramUsedGb,
    ramTotal = data.hardware.ramTotalGb;
  const available = (used: number | null | undefined, total: number | null | undefined) =>
    hasReading(used) && hasReading(total) && total >= used ? tr('{0} GB available', [number(total - used, 1)]) : tr('Total unavailable');
  const gpuName = multipleGpus ? tr('{0} GPUs · mean utilization', [number(selectedGpus.length)]) : selectedGpus[0]?.name;
  const cpuName =
    selectedCpus.length > 1
      ? tr('{0} processors', [number(selectedCpus.length)])
      : selectedCpus[0]
        ? [
            selectedCpus[0].model,
            hardware?.cpu.topologyKnown !== false && selectedCpus[0].cores ? tr('{0} cores', [number(selectedCpus[0].cores)]) : null,
          ]
            .filter(Boolean)
            .join(' · ')
        : tr('Processor information unavailable');
  const disk = data.hardware.diskReadGbs;
  const sensors: [IconName, string, string, ReactNode?][] = [];
  if (detailed) {
    if (hasReading(temperature))
      sensors.push([
        'thermometer',
        multipleGpus ? 'Hottest GPU' : 'GPU temperature',
        number(temperature) + ' °C' + (whose('temperatureC') ? ' · ' + whose('temperatureC') : ''),
        chart('GPU temperature', historyGpu('temperatureC', 'gpuTempC', 'max'), '°C', undefined, 'var(--st-warn)'),
      ]);
    if (hasReading(power))
      sensors.push([
        'bolt',
        'GPU power',
        number(power) +
          (powerLimit && !whose('powerW') && !whose('powerLimitW') ? ' / ' + number(powerLimit) : '') +
          ' W' +
          (whose('powerW') ? ' · ' + whose('powerW') : ''),
        chart('GPU power', historyGpu('powerW', 'powerW'), 'W', powerLimit ?? undefined),
      ]);
    if (hasReading(pcieRx) || gen || singleReading?.pcieGenMax)
      sensors.push([
        'link',
        'PCIe',
        [
          hasReading(pcieRx) && number(pcieRx) + ' MB/s',
          gen && 'Gen ' + gen + (width ? ' ×' + width : ''),
          singleReading?.pcieGenMax && singleReading.pcieGenMax !== gen && tr('Max Gen {0}', [singleReading.pcieGenMax]),
        ]
          .filter(Boolean)
          .join(' · '),
        chart('PCIe', historyGpu('pcieRxMbs', 'pcieRxMbs'), 'MB/s', undefined, 'var(--st-info)'),
      ]);
    if (hasReading(disk) || hasReading(data.hardware.diskWriteMbs))
      sensors.push([
        'disk',
        'Disk read / write',
        [hasReading(disk) ? number(disk * 1024, 1) : '—', number(data.hardware.diskWriteMbs, 1)].join(' / ') + ' MB/s',
        chart(
          'Disk read',
          data.history.map((s) => (hasReading(s.diskReadGbs) ? s.diskReadGbs * 1024 : null)),
          'MB/s',
          undefined,
          'var(--st-info)',
        ),
      ]);
  }
  const { idle, recent } = displayReading(data);
  const empty = !count && !data.variantId;
  const starting = selectedInstance?.status === 'unloading' || data.phase === 'loading';
  const error = data.phase === 'error';
  const first = idle && !recent;
  const showEmpty = empty || starting || error || (first && !stale);
  const emptyTitle = empty
    ? offline
      ? 'Engine offline'
      : 'Load a model to see reply speed'
    : starting
      ? selectedInstance?.status === 'unloading'
        ? 'Unloading model'
        : 'Loading model'
      : error
        ? 'Model stopped responding'
        : 'Ready for a message';
  const showRequests = () => {
    setView('detailed');
    requestAnimationFrame(() => {
      requestsRef.current?.focus({ preventScroll: true });
      requestsRef.current?.scrollIntoView({ block: 'start' });
    });
  };
  const titleDetail =
    count > 1 ? (
      <Select
        ariaLabel={tr('Monitor model')}
        value={selection}
        menuMinWidth={340}
        options={[
          { value: 'all', label: tr('All models ({0})', [number(count)]) },
          ...models.map((i) => ({
            value: i.id,
            label: instanceLabel(i) + ' · ' + (native && !i.gpuIds.length ? tr('Automatic GPU') : deviceLabel(i.gpuIds, hardware)),
          })),
        ]}
        onChange={chooseInstance}
      />
    ) : selectedInstance ? (
      <ModelIdentity model={selectedInstance} />
    ) : null;
  const readyNativeInstance = current?.instances.find((i) => i.id === selection && instanceReady(i))
    ?? current?.instances.find((i) => i.id === current?.defaultId && instanceReady(i))
    ?? current?.instances.find(instanceReady);
  const nativeBusyJob = current?.jobs.some((j) => j.state === 'running') ?? false;
  const benchInstanceBusy = !!readyNativeInstance && (
    ['reading', 'generating', 'thinking', 'loading'].includes(readyNativeInstance.phase) ||
    (serving?.requests ?? []).some((r) => r.instanceId === readyNativeInstance.id && ['queued', 'generating'].includes(r.state))
  );
  const benchmarkDisabledReason = !readyNativeInstance
    ? tr('Load a model before running a benchmark.')
    : nativeBusyJob
      ? tr('Finish the current operation before benchmarking.')
      : benchInstanceBusy
        ? tr('Wait for the model to finish before benchmarking.')
        : '';
  const openMonitorBenchmark = () => {
    if (!readyNativeInstance || benchmarkDisabledReason) return;
    const matchedFamily = current?.catalog?.families.find((f) => f.sizes.some((s) => s.id === readyNativeInstance.model));
    const matchedSize = matchedFamily?.sizes.find((s) => s.id === readyNativeInstance.model);
    setBenchmarkTarget({
      modelId: readyNativeInstance.model,
      title: matchedFamily?.title || readyNativeInstance.label || readyNativeInstance.model,
      quant: matchedSize && !matchedSize.custom ? matchedSize.model : undefined,
      family: matchedFamily?.family,
      instanceId: readyNativeInstance.id,
      context: readyNativeInstance.context,
    });
  };
  return (
    <Screen
      width={wide ? 'full' : 'wide'}
      plainHeader
      title={tr('Monitor')}
      titleDetail={titleDetail}
      actions={
        <div className="monitor-head-actions">
          <Seg
            ariaLabel={tr('Monitor view')}
            value={view}
            options={[
              { value: 'overview', label: 'Overview', icon: 'panel' },
              { value: 'detailed', label: 'Detailed', icon: 'layers' },
            ]}
            onChange={setView}
          />
          {!popout && (
            <Btn
              variant={wide ? 'primary' : undefined}
              aria-pressed={wide}
              title={tr('Expand Monitor across wide displays')}
              onClick={() => setWide(!wide)}
            >
              {tr('Wide layout')}
            </Btn>
          )}
          {!popout && (
            <Btn
              icon="expand"
              onClick={() => {
                void api.post<{ opened?: boolean }>('/api/shell/monitor-window', {})
                  .then((r) => { if (!r?.opened) window.open('/?monitorWindow=1', 'strata-monitor', 'width=560,height=680'); })
                  .catch(() => { window.open('/?monitorWindow=1', 'strata-monitor', 'width=560,height=680'); });
              }}
            >
              {tr('Pop out')}
            </Btn>
          )}
          <Btn
            icon="bench"
            aria-haspopup="dialog"
            disabled={!!benchmarkDisabledReason}
            title={benchmarkDisabledReason || undefined}
            onClick={openMonitorBenchmark}
          >
            {tr('Benchmark')}
          </Btn>
          <Btn variant="primary" icon="image" aria-haspopup="dialog" onClick={() => share()}>
            {tr('Share snapshot')}
          </Btn>
        </div>
      }
    >
      <div className="monitor-dashboard" data-view={view} data-wide={wide ? 'true' : undefined}>
        {multipleScope ? (
          <Comparison models={models} data={data} hardware={hardware} choose={chooseInstance} staleIds={staleIds} automatic={!!native} />
        ) : showEmpty ? (
          <section className="st-card mon-empty" role="status">
            <Icon name={error || offline ? 'warning' : starting ? 'engine' : empty ? 'models' : 'chat'} size={30} />
            <h2>{tr(emptyTitle)}</h2>
            {error && data.phaseLabel && (
              <details>
                <summary>{tr('Details')}</summary>
                <p>{tr(data.phaseLabel)}</p>
              </details>
            )}
            {(error || offline) && (
              <Btn icon="refresh" disabled={pending} onClick={retry}>
                {tr(pending ? 'Retrying…' : 'Retry connection')}
              </Btn>
            )}
          {!starting && !stale &&
              (empty || error ? (
                <Btn icon="models" onClick={() => go('models')}>
                  {tr('My models')}
                </Btn>
              ) : (
                <OpenChat instance={current?.instances.find((i) => i.id === selection)} current={selection === current?.defaultId} />
              ))}
          </section>
        ) : (
          <Performance
            key={selection + selectedInstance?.loadedAt}
            data={data}
            stale={stale}
            historyStale={historyStale}
            at={sourceTime}
            range={range?.label}
            timestamps={timestamps}
            detailed={detailed}
            onRequests={showRequests}
            native={!!native}
            pending={pending}
            onRetry={retry}
            simulated={simulated}
          />
        )}
        <section className="mon-system">
          <div className="mon-row mon-system-head">
            <h2>
              <Icon name="computer" />
              {tr('System resources')}
              {(simulated || data.telemetry?.memory === 'estimated') && (
                <span className="small muted">
                  {[simulated && tr('Illustrative'), data.telemetry?.memory === 'estimated' && tr('Estimated usage')].filter(Boolean).join(' · ')}
                </span>
              )}
            </h2>
            <div className="monitor-device-selectors">
              {devices.length > 1 && (
                <Select
                  ariaLabel={tr('Monitor GPU')}
                  value={gpuChoice}
                  options={[
                    ...(assignedDevices.length ? [{ value: 'assigned', label: tr('Assigned GPUs') }] : []),
                    { value: 'all', label: tr('All GPUs ({0})', [number(defaultDevices.length)]) },
                    ...devices.map((g, i) => ({ value: gpuId(g), label: 'GPU ' + (i + 1) + ' · ' + g.name })),
                  ]}
                  menuMinWidth={340}
                  onChange={setGpuSelection}
                />
              )}
              {processors.length > 1 && (
                <Select
                  ariaLabel={tr('Monitor processor')}
                  value={cpuChoice}
                  options={[
                    { value: 'all', label: tr('All processors ({0})', [number(processors.length)]) },
                    ...processors.map((p, i) => ({ value: p.id, label: 'CPU ' + (i + 1) + ' · ' + p.model })),
                  ]}
                  onChange={setCpuSelection}
                />
              )}
              <Btn size="sm" icon="download" onClick={() => share(true)}>
                {tr('Export diagnostics')}
              </Btn>
            </div>
          </div>
          {(failed || offline) && (
            <p className="mon-warning" role="status">
              <Icon name="warning" />
              {tr('Device updates may be delayed.')}
              <Btn size="sm" onClick={retry} icon="refresh" disabled={pending}>
                {tr(pending ? 'Retrying…' : 'Retry')}
              </Btn>
            </p>
          )}
          <div className="monitor-metrics">
            {selectedGpus.length > 0 && (
              <MonitorMetric label={tr("GPU load")} hint={tr("Share of the time the GPU had work to do. It does not say how much of its compute is in use.")}
                icon="gpu"
                value={gpuLoad}
                unit="%"
                sub={whose('utilizationPct') ?? gpuName}
                chart={chart('GPU load', historyGpu('utilizationPct', 'gpuLoad', 'mean'), '%', 100)}
              />
            )}
            {selectedGpus.length > 0 && !shared && (
              <MonitorMetric
                label={tr('GPU memory')}
                icon="memory"
                value={vram}
                unit={vramTotal ? ' / ' + number(vramTotal) + ' GB' : ' GB'}
                sub={whose('memoryUsedGb') ?? available(vram, vramTotal)}
                chart={
                  detailed
                    ? (chart('GPU memory', historyGpu('memoryUsedGb', 'vramUsedGb'), 'GB', vramTotal) ?? metricBar('GPU memory', vram, vramTotal))
                    : metricBar('GPU memory', vram, vramTotal)
                }
              />
            )}
            <MonitorMetric
              label={tr('CPU load')}
              icon="cpu"
              value={cpu}
              unit="%"
              sub={cpuName}
              chart={chart('CPU load', historyCpu, '%', 100, 'var(--st-info)')}
            />
            <MonitorMetric
              label={tr(shared ? 'Unified memory' : 'System RAM')}
              icon="memory"
              value={ram}
              unit={ramTotal ? ' / ' + number(ramTotal) + ' GB' : ' GB'}
              sub={shared ? tr('Shared by CPU and GPU') + (hasReading(vram) ? ' · ' + number(vram, 1) + ' GB GPU' : '') : available(ram, ramTotal)}
              chart={metricBar('System RAM', ram, ramTotal)}
            />
          </div>
          {detailed && multipleGpus && (
            <div className="st-card mon-gpus">
              {selectedGpus.map((g) => {
                const id = gpuId(g),
                  reading = readings?.find((r) => r.id === id);
                return (
                  <div key={id} className="mon-row small">
                    <strong>{g.name}</strong>
                    <span>
                      {tr('GPU load')} · {hasReading(reading?.utilizationPct) ? number(reading.utilizationPct) + '%' : '—'}
                    </span>
                    <span>
                      {tr(g.unified ? 'Shared GPU memory' : 'GPU memory')} ·{' '}
                      {hasReading(reading?.memoryUsedGb) ? number(reading.memoryUsedGb, 1) + ' GB' : '—'}
                    </span>
                    {hasReading(reading?.temperatureC) && <span>{number(reading.temperatureC)} °C</span>}
                    {hasReading(reading?.powerW) && <span>{number(reading.powerW)} W</span>}
                  </div>
                );
              })}
            </div>
          )}
          {detailed && sensors.length > 0 && (
            <div className="st-card mon-sensors">
              {sensors.map(([icon, label, value, plot]) => (
                <div key={label}>
                  <h3>
                    <Icon name={icon} size={17} />
                    {tr(label)}
                  </h3>
                  <strong className="num">{value}</strong>
                  {plot}
                </div>
              ))}
            </div>
          )}
          {detailed && readingsStrip.length ? <section className="st-card monitor-readings" aria-label={tr('Energy and temperature readings')}>
              <dl>
                {readingsStrip.map((item) => (
                  <div key={item.label}>
                    <dt>{tr(item.label)}</dt>
                    <dd className="num">{item.value}</dd>
                  </div>
                ))}
              </dl>
              {hasReading(energyWh) && <p className="xs muted">{tr('Energy and estimated cost cover all metered GPUs since Strata started.')}</p>}
            </section> : null}
        </section>
        {((data.queueEntries?.length ?? 0) > 0 || (data.queueOmitted ?? 0) > 0) && (
          <MonitorQueue entries={data.queueEntries ?? []} omitted={data.queueOmitted ?? 0} multiple={multipleScope} />
        )}
        {detailed && (
          <>
            {!empty && <MonitorCaches data={data} />}
            {data.apiKeys && <MonitorApiKeys apiKeys={data.apiKeys} />}
            {!empty && <MonitorRequests key={selection} data={data} multiple={multipleScope} sectionRef={requestsRef} />}
            {selectedInstance && (
              <div className="mon-tools">
                <Btn icon="sliders" size="sm" onClick={() => go('models', selectedInstance.variantId)}>
                  {tr('Model settings')}
                </Btn>
              </div>
            )}
          </>
        )}
      </div>
      {snapshot && (
        <Suspense fallback={<ListLoading label={tr('Preparing your screenshot…')} />}>
          <SnapshotDialog snapshot={snapshot} onClose={() => setSnapshot(null)} />
        </Suspense>
      )}
      {benchmarkTarget && (
        <Suspense fallback={<ListLoading label={tr('Opening benchmark…')} />}>
          <BenchmarkDialog target={benchmarkTarget} autoStart onClose={() => setBenchmarkTarget(null)} />
        </Suspense>
      )}
    </Screen>
  );
}
