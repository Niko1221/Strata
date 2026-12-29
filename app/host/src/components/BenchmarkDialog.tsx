import '../styles/benchmark-dialog.css';
import { useEffect, useMemo, useRef, useState } from 'react';
import { api } from '../lib/client';
import { localeTag, tr } from '../lib/i18n';
import { nativeAction, refreshNative, useNative, type NativeJob } from '../lib/native';
import { instanceReady } from '../lib/no-model';
import { asDataURL, saveSnapshot } from '../lib/snapshot-output';
import { shareImageToSocial } from '../lib/social-share';
import { useStore } from '../lib/store';
import type { LibraryEntry } from '../lib/model-library';
import { ModelLogo } from './ModelLogo';
import { Bar, Btn, Dialog, ErrorNotice, Icon, Seg } from './ui';

export interface BenchmarkTarget {
  modelId: string;
  title: string;
  quant?: string;
  family?: string;
  instanceId?: string;
  context?: number;
  replacing?: string[];
  entry?: LibraryEntry;
}

export interface BenchmarkRow {
  tps: number;
  est?: boolean;
  n?: number;
}

export interface BenchmarkReport {
  version?: number;
  seed?: number;
  at: number | string;
  model: string;
  quant?: string;
  gpu?: string;
  memory?: string;
  cpu?: string;
  ram?: string;
  build?: string;
  context?: number | null;
  legacy?: boolean;
  rows?: {
    conv?: BenchmarkRow;
    struct?: BenchmarkRow;
    prose?: BenchmarkRow;
    prefill?: BenchmarkRow;
  };
}

interface StageProgress {
  id: 'conv' | 'struct' | 'prose' | 'prefill';
  label: string;
  kind: 'write' | 'read';
  state: 'pending' | 'running' | 'done' | 'skipped';
  tps: number | null;
  est?: boolean;
  n?: number | null;
  pct: number;
  elapsedMs: number;
  remainingMs: number | null;
}

interface RenderResponse {
  ok?: boolean;
  fallback?: boolean;
  png?: string;
  filename?: string;
  error?: string;
  width?: number;
  height?: number;
}

type CardStyle = 'standard' | 'rank';
type ShareAction = 'save' | 'x' | 'reddit';

const DEFAULT_STAGES: StageProgress[] = [
  { id: 'conv', label: 'Conversation', kind: 'write', state: 'pending', tps: null, pct: 0, elapsedMs: 0, remainingMs: null },
  { id: 'struct', label: 'Structured JSON', kind: 'write', state: 'pending', tps: null, pct: 0, elapsedMs: 0, remainingMs: null },
  { id: 'prose', label: 'Prose', kind: 'write', state: 'pending', tps: null, pct: 0, elapsedMs: 0, remainingMs: null },
  { id: 'prefill', label: 'Prefill', kind: 'read', state: 'pending', tps: null, pct: 0, elapsedMs: 0, remainingMs: null },
];

const STAGE_SUB: Record<StageProgress['id'], string> = {
  conv: 'Technical answer',
  struct: 'JSON array output',
  prose: 'Essay writing',
  prefill: 'Long prompt reading',
};

const STAGE_META: Record<StageProgress['id'], { num: string; tag: string; detail: string }> = {
  conv: { num: '01', tag: 'Decode', detail: 'Technical Q&A · up to 1,200 tok' },
  struct: { num: '02', tag: 'Decode', detail: '200-object JSON · up to 2,048 tok' },
  prose: { num: '03', tag: 'Decode', detail: 'Long-form essay · up to 1,200 tok' },
  prefill: { num: '04', tag: 'Prefill', detail: '16K prompt read speed' },
};

const formatContext = (ctx: number | null | undefined) => {
  if (typeof ctx !== 'number' || !Number.isFinite(ctx) || ctx <= 0) return '';
  return ctx >= 1024 ? `${Math.round(ctx / 1024)}K context` : `${ctx} context`;
};

const fmtNum = (value: number | null | undefined, digits = 1) =>
  typeof value === 'number' && Number.isFinite(value)
    ? value.toLocaleString(localeTag(), { maximumFractionDigits: digits, minimumFractionDigits: digits })
    : '—';

const formatSeconds = (ms: number | null | undefined) => {
  if (typeof ms !== 'number' || !Number.isFinite(ms) || ms <= 0) return '';
  const sec = Math.max(1, Math.ceil(ms / 1000));
  return sec >= 60 ? `${Math.floor(sec / 60)}m ${sec % 60}s` : `${sec}s`;
};

function dataUrlToBlob(dataUrl: string): Blob {
  const comma = dataUrl.indexOf(',');
  const binary = atob(dataUrl.slice(comma + 1));
  const bytes = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i++) bytes[i] = binary.charCodeAt(i);
  return new Blob([bytes], { type: 'image/png' });
}

function topWritingSpeed(report: BenchmarkReport | null): { tps: number; label: string } | null {
  if (!report?.rows) return null;
  const entries: [string, number | undefined][] = [
    ['Conversation', report.rows.conv?.tps],
    ['Structured JSON', report.rows.struct?.tps],
    ['Prose', report.rows.prose?.tps],
  ];
  let best: { tps: number; label: string } | null = null;
  for (const [label, tps] of entries) {
    if (typeof tps === 'number' && Number.isFinite(tps) && tps > 0 && (!best || tps > best.tps)) {
      best = { tps, label };
    }
  }
  return best;
}

function hasUsableRows(report: BenchmarkReport | null): boolean {
  return !!topWritingSpeed(report);
}

export function BenchmarkDialog({
  target,
  autoStart = true,
  onClose,
  onLoadModel,
}: {
  target: BenchmarkTarget | null;
  autoStart?: boolean;
  onClose: () => void;
  onLoadModel?: (entry: LibraryEntry) => Promise<string | null>;
}) {
  return target ? (
    <BenchmarkSheet
      target={target}
      autoStart={autoStart}
      onClose={onClose}
      onLoadModel={onLoadModel}
    />
  ) : null;
}

function BenchmarkSheet({
  target,
  autoStart,
  onClose,
  onLoadModel,
}: {
  target: BenchmarkTarget;
  autoStart: boolean;
  onClose: () => void;
  onLoadModel?: (entry: LibraryEntry) => Promise<string | null>;
}) {
  const native = useNative();
  const hardware = useStore(s => s.hardware);
  const [closing, setClosing] = useState(false);
  const [phase, setPhase] = useState<'ready' | 'loading' | 'running' | 'result' | 'stopped'>('ready');
  const [loadJobId, setLoadJobId] = useState<string>('');
  const [benchJobId, setBenchJobId] = useState<string>('');
  const [error, setError] = useState('');
  const [report, setReport] = useState<BenchmarkReport | null>(null);
  const [previousReport, setPreviousReport] = useState<BenchmarkReport | null>(null);
  const [style, setStyle] = useState<CardStyle>('standard');
  const [showGpu, setShowGpu] = useState(true);
  const [showCpu, setShowCpu] = useState(true);
  const [showRam, setShowRam] = useState(true);
  const [rendering, setRendering] = useState(false);
  const [card, setCard] = useState<{ url: string; blob: Blob; filename: string } | null>(null);
  const [cardFallback, setCardFallback] = useState('');
  const [zoom, setZoom] = useState(false);
  const [busyAction, setBusyAction] = useState<ShareAction>();
  const [copiedAction, setCopiedAction] = useState<ShareAction>();
  const [notice, setNotice] = useState('');
  const [confirmed, setConfirmed] = useState(false);
  const [browserSave, setBrowserSave] = useState(false);

  const mounted = useRef(true);
  const startedOnce = useRef(false);
  const renderSeq = useRef(0);

  useEffect(() => {
    mounted.current = true;
    return () => { mounted.current = false; };
  }, []);

  useEffect(() => {
    if (!copiedAction) return;
    const t = setTimeout(() => setCopiedAction(undefined), 1800);
    return () => clearTimeout(t);
  }, [copiedAction]);

  // Load any previously saved benchmark report so Stop preserves it and users can inspect it.
  useEffect(() => {
    let alive = true;
    api.get<BenchmarkReport | null>('/api/native/benchmark')
      .then(saved => { if (alive && saved && hasUsableRows(saved)) setPreviousReport(saved); })
      .catch(() => undefined);
    return () => { alive = false; };
  }, []);

  // Resolve the currently loaded ready instance for this target.
  const liveInstance = useMemo(() => {
    if (!native?.instances) return undefined;
    if (target.instanceId) {
      const exact = native.instances.find(i => i.id === target.instanceId && instanceReady(i));
      if (exact) return exact;
    }
    return native.instances.find(i => i.model === target.modelId && instanceReady(i));
  }, [native?.instances, target.instanceId, target.modelId]);

  const activeBenchJob = useMemo(() => {
    if (!native?.jobs) return undefined;
    if (benchJobId) return native.jobs.find(j => j.id === benchJobId);
    return native.jobs.find(j => j.kind === 'benchmark' && j.state === 'running');
  }, [native?.jobs, benchJobId]);

  const activeLoadJob = useMemo(() => {
    if (!native?.jobs || !loadJobId) return undefined;
    return native.jobs.find(j => j.id === loadJobId);
  }, [native?.jobs, loadJobId]);

  async function startBenchmark(instanceId: string) {
    setError('');
    setNotice('');
    setConfirmed(false);
    setCardFallback('');
    setPhase('running');
    try {
      const started = await nativeAction<NativeJob>('operations', {
        kind: 'benchmark',
        args: { instanceId },
      });
      if (!mounted.current) return;
      setBenchJobId(started.id);
    } catch (e) {
      if (!mounted.current) return;
      setError(e instanceof Error ? e.message : String(e));
      setPhase(previousReport ? 'stopped' : 'ready');
    }
  }

  async function startLoadAndBenchmark() {
    if (!target.entry || !onLoadModel) return;
    setError('');
    setNotice('');
    setConfirmed(false);
    setPhase('loading');
    try {
      const id = await onLoadModel(target.entry);
      if (!mounted.current) return;
      if (id) {
        setLoadJobId(id);
      } else {
        setPhase('ready');
      }
    } catch (e) {
      if (!mounted.current) return;
      setError(e instanceof Error ? e.message : String(e));
      setPhase('ready');
    }
  }

  // On open: attach to an already-running benchmark job, or auto-start if loaded & idle.
  useEffect(() => {
    if (startedOnce.current) return;
    const runningBench = native?.jobs.find(j => j.kind === 'benchmark' && j.state === 'running');
    if (runningBench) {
      startedOnce.current = true;
      setBenchJobId(runningBench.id);
      setPhase('running');
      return;
    }
    if (autoStart && target.instanceId && liveInstance) {
      startedOnce.current = true;
      void startBenchmark(liveInstance.id);
    }
  }, [autoStart, target.instanceId, liveInstance?.id, native?.jobs]);

  // Chain Load -> Benchmark seamlessly once loading finishes!
  useEffect(() => {
    if (phase !== 'loading' || !loadJobId || !activeLoadJob) return;
    if (activeLoadJob.state === 'done') {
      const loadedInstanceId = typeof activeLoadJob.result?.instanceId === 'string'
        ? activeLoadJob.result.instanceId
        : liveInstance?.id;
      if (loadedInstanceId) {
        setLoadJobId('');
        void startBenchmark(loadedInstanceId);
      } else {
        void refreshNative(true);
      }
    } else if (activeLoadJob.state === 'error' || activeLoadJob.state === 'cancelled') {
      setLoadJobId('');
      if (activeLoadJob.state === 'error') {
        setError(activeLoadJob.error || activeLoadJob.summary || tr('Could not load the model.'));
      }
      setPhase('ready');
    }
  }, [phase, loadJobId, activeLoadJob?.state, activeLoadJob?.result?.instanceId, liveInstance?.id]);

  // Follow benchmark job completion / cancellation / error.
  useEffect(() => {
    if (phase !== 'running' || !activeBenchJob) return;
    if (activeBenchJob.state === 'done') {
      const res = activeBenchJob.result as BenchmarkReport | null;
      if (res && hasUsableRows(res)) {
        setReport(res);
        setPreviousReport(res);
        setPhase('result');
      } else {
        void api.get<BenchmarkReport | null>('/api/native/benchmark').then(saved => {
          if (!mounted.current) return;
          if (saved && hasUsableRows(saved)) {
            setReport(saved);
            setPreviousReport(saved);
            setPhase('result');
          } else {
            setError(tr('The benchmark finished without a measurable speed.'));
            setPhase('ready');
          }
        }).catch(() => {
          if (mounted.current) {
            setError(tr('Could not read the benchmark result.'));
            setPhase('ready');
          }
        });
      }
    } else if (activeBenchJob.state === 'cancelled') {
      setPhase('stopped');
    } else if (activeBenchJob.state === 'error') {
      setError(activeBenchJob.error || activeBenchJob.summary || tr('Benchmark failed.'));
      setPhase(previousReport ? 'stopped' : 'ready');
    }
  }, [phase, activeBenchJob?.state, activeBenchJob?.id]);

  // Render 2400x1260 PNG card whenever report, style, or hardware visibility toggles change.
  useEffect(() => {
    if (phase !== 'result' || !report || closing) return;
    const seq = ++renderSeq.current;
    setRendering(true);
    setCardFallback('');
    setNotice('');
    setConfirmed(false);
    setZoom(false);
    let objectUrl: string | undefined;

    api.post<RenderResponse>('/api/native/benchmark/render', {
      result: report,
      style,
      showGpu,
      showCpu,
      showRam,
      seed: report.seed,
    }).then(res => {
      if (!mounted.current || seq !== renderSeq.current) return;
      if (res?.ok && res.png) {
        const blob = dataUrlToBlob(res.png);
        objectUrl = URL.createObjectURL(blob);
        setCard({
          url: objectUrl,
          blob,
          filename: res.filename || 'Strata-Benchmark.png',
        });
        setCardFallback('');
      } else {
        setCard(null);
        setCardFallback(res?.error || tr('The share card image could not be drawn. Your measured speeds are shown below.'));
      }
    }).catch(e => {
      if (!mounted.current || seq !== renderSeq.current) return;
      setCard(null);
      setCardFallback(e instanceof Error ? e.message : tr('The share card image could not be drawn. Your measured speeds are shown below.'));
    }).finally(() => {
      if (mounted.current && seq === renderSeq.current) setRendering(false);
    });

    return () => {
      if (objectUrl) URL.revokeObjectURL(objectUrl);
    };
  }, [phase, report, style, showGpu, showCpu, showRam, closing]);

  async function stopActive() {
    const id = phase === 'loading' ? loadJobId : activeBenchJob?.id;
    if (!id) { setPhase('ready'); return; }
    try {
      await api.post(`/api/native/operations/${id}/cancel`, {});
    } catch { /* job may already be finishing */ }
  }

  const close = () => {
    setClosing(true);
  };

  const saveCardFile = async (blob: Blob, filename: string) => {
    const desktop = !browserSave && '__TAURI_INTERNALS__' in window;
    return saveSnapshot(blob, filename, () => mounted.current, desktop ? async file => {
      const data = await asDataURL(file);
      if (!mounted.current) return { cancelled: true };
      return api.post('/api/native/benchmark/save', { data, filename });
    } : undefined);
  };

  async function performShare(action: ShareAction) {
    if (busyAction || !card?.blob || !report) return;
    setBusyAction(action);
    setNotice('');
    setConfirmed(false);
    setCopiedAction(undefined);
    const desktop = !browserSave && '__TAURI_INTERNALS__' in window;
    try {
      if (action === 'save') {
        const saved = await saveCardFile(card.blob, card.filename);
        if (saved && mounted.current) {
          setNotice('saved' in saved ? tr('Saved {0}', [saved.name]) : tr('Download started'));
          setConfirmed(true);
        }
        return;
      }
      const top = topWritingSpeed(report);
      const speedText = top ? `${fmtNum(top.tps, top.tps >= 100 ? 0 : 1)} tok/s` : '';
      const hwPart = showGpu && report.gpu ? report.gpu : '';
      const shareText = [
        `${report.model}${report.quant ? ' ' + report.quant : ''}`,
        speedText && `${speedText} on Strata`,
        hwPart,
        'stratamoe.com',
      ].filter(Boolean).join(' · ');
      const redditTitle = [
        'Strata Benchmark:',
        report.model,
        speedText && `— ${speedText}`,
        hwPart && `(${hwPart})`,
      ].filter(Boolean).join(' ');

      const shared = await shareImageToSocial({
        target: action,
        blob: card.blob,
        text: shareText,
        title: redditTitle,
        saveFallback: async () => {
          const saved = await saveCardFile(card.blob, card.filename);
          return !!saved;
        },
      });
      if (mounted.current) {
        setNotice(shared.notice);
        setConfirmed(shared.copied || shared.saved);
        if (shared.copied) setCopiedAction(action);
      }
    } catch {
      if (!mounted.current) return;
      if (desktop) setBrowserSave(true);
      setNotice(desktop ? tr('Could not save the image. Try downloading it instead.') : tr('Download failed. Try again.'));
    } finally {
      if (mounted.current) setBusyAction(undefined);
    }
  }

  const progress = activeBenchJob?.progress as {
    stages?: StageProgress[];
    percent?: number;
    etaMs?: number;
    stageLabel?: string;
  } | undefined;
  const stages: StageProgress[] = Array.isArray(progress?.stages) && progress.stages.length === 4
    ? progress.stages
    : DEFAULT_STAGES;
  const overallPct = typeof progress?.percent === 'number' ? progress.percent : 0;
  const etaText = formatSeconds(progress?.etaMs);
  const top = topWritingSpeed(report);
  const canRerun = !!liveInstance && !native?.jobs.some(j => j.state === 'running');
  const hwSummary = useMemo(() => {
    const accel = hardware?.accelerator;
    const gpuLabel = accel?.label && !/^CPU\b/i.test(accel.label)
      ? `${accel.label}${accel.usableVramGb > 0 ? ` · ${Math.round(accel.usableVramGb)} GB` : ''}`
      : '';
    const ramLabel = hardware?.memory?.totalGb ? `${Math.round(hardware.memory.totalGb)} GB RAM` : '';
    return { gpuLabel, ramLabel };
  }, [hardware]);
  const ctxLabel = formatContext(liveInstance?.context ?? target.context);

  const headerActions = phase === 'result' ? (
    <Seg
      value={style}
      ariaLabel={tr('Card style')}
      onChange={value => setStyle(value)}
      options={[
        { value: 'standard', label: tr('Standard card'), disabled: rendering || !!busyAction },
        { value: 'rank', label: tr('Rank card'), disabled: rendering || !!busyAction },
      ]}
    />
  ) : null;

  const actions = phase === 'ready' ? (
    <>
      {previousReport && (
        <Btn className="bench-rerun" variant="ghost" onClick={() => { setReport(previousReport); setPhase('result'); }}>
          {tr('View last result')}
        </Btn>
      )}
      <Btn onClick={close}>{tr('Cancel')}</Btn>
      {liveInstance ? (
        <Btn variant="primary" icon="bench" onClick={() => void startBenchmark(liveInstance.id)}>
          {tr('Start benchmark')}
        </Btn>
      ) : (
        <Btn variant="primary" icon="bench" disabled={!target.entry || !onLoadModel} onClick={() => void startLoadAndBenchmark()}>
          {tr('Load & Benchmark')}
        </Btn>
      )}
    </>
  ) : phase === 'loading' ? (
    <Btn icon="stop" onClick={() => void stopActive()}>{tr('Cancel')}</Btn>
  ) : phase === 'running' ? (
    <Btn icon="stop" onClick={() => void stopActive()}>{tr('Stop')}</Btn>
  ) : phase === 'stopped' ? (
    <>
      <Btn onClick={close}>{tr('Close')}</Btn>
      {previousReport && (
        <Btn variant="secondary" onClick={() => { setReport(previousReport); setPhase('result'); }}>
          {tr('View previous result')}
        </Btn>
      )}
      {liveInstance && (
        <Btn variant="primary" icon="bench" onClick={() => void startBenchmark(liveInstance.id)}>
          {tr('Run again')}
        </Btn>
      )}
    </>
  ) : (
    <>
      <Btn className="bench-rerun" variant="ghost" icon="refresh" disabled={!canRerun || !!busyAction}
        onClick={() => liveInstance && void startBenchmark(liveInstance.id)}>
        {tr('Run again')}
      </Btn>
      <Btn icon="download" variant="primary" disabled={!card?.blob || rendering || !!busyAction}
        onClick={() => void performShare('save')}>
        {busyAction === 'save' ? tr('Saving…') : tr('Save Image')}
      </Btn>
      <Btn icon={copiedAction === 'x' ? 'check' : 'social-x'} disabled={!card?.blob || rendering || !!busyAction}
        onClick={() => void performShare('x')}>
        {tr('Share to X')}
      </Btn>
      <Btn icon={copiedAction === 'reddit' ? 'check' : 'reddit'} disabled={!card?.blob || rendering || !!busyAction}
        onClick={() => void performShare('reddit')}>
        {tr('Share to Reddit')}
      </Btn>
    </>
  );

  return (
    <Dialog
      open
      closing={closing}
      onClose={close}
      onClosed={onClose}
      title={tr('Benchmark')}
      className={phase === 'ready' || phase === 'loading' || phase === 'stopped' ? 'bench-dialog bench-dialog--compact' : 'bench-dialog'}
      headerActions={headerActions}
      actions={actions}
    >
      {phase === 'ready' && (
        <div className="bench-intro">
          <div className="bench-hero">
            <div className="bench-hero__head">
              <div className="bench-hero__logo">
                <ModelLogo family={target.family} title={target.title} size={42} />
              </div>
              <div className="bench-hero__copy">
                <div className="bench-hero__title-row">
                  <strong className="bench-hero__title">{target.title}</strong>
                  <span className={liveInstance ? 'bench-status-pill bench-status-pill--ready' : 'bench-status-pill bench-status-pill--idle'}>
                    <span className="bench-status-pill__dot" />
                    {liveInstance ? tr('Ready') : tr('Not loaded')}
                  </span>
                </div>
                <div className="bench-hero__chips">
                  {target.quant && <span className="bench-chip bench-chip--strong">{target.quant}</span>}
                  {ctxLabel && <span className="bench-chip">{ctxLabel}</span>}
                  {hwSummary.gpuLabel && (
                    <span className="bench-chip">
                      <Icon name="gpu" size={13} />
                      {hwSummary.gpuLabel}
                    </span>
                  )}
                  {hwSummary.ramLabel && (
                    <span className="bench-chip">
                      <Icon name="memory" size={13} />
                      {hwSummary.ramLabel}
                    </span>
                  )}
                </div>
              </div>
            </div>

            {!liveInstance && (
              <div className="bench-flow" aria-label={tr('Benchmark sequence')}>
                <div className="bench-flow__step bench-flow__step--next">
                  <span className="bench-flow__num">1</span>
                  <span>{tr('Load model')}</span>
                </div>
                <span className="bench-flow__arrow" aria-hidden="true">→</span>
                <div className="bench-flow__step">
                  <span className="bench-flow__num">2</span>
                  <span>{tr('Run 4-stage suite')}</span>
                </div>
                <span className="bench-flow__arrow" aria-hidden="true">→</span>
                <div className="bench-flow__step">
                  <span className="bench-flow__num">3</span>
                  <span>{tr('Build share card')}</span>
                </div>
              </div>
            )}
          </div>

          {!liveInstance && !!target.replacing?.length && (
            <div className="bench-callout" role="status">
              <Icon name="info" size={15} />
              <span>{tr('Loading will replace {0}.', [target.replacing.join(', ')])}</span>
            </div>
          )}

          <div className="bench-plan">
            <div className="bench-plan__head">
              <span className="bench-plan__eyebrow">{tr('Measured workloads')}</span>
              <span className="bench-plan__caption">{tr('4 sequential passes · thinking off')}</span>
            </div>
            <div className="bench-plan__grid">
              {DEFAULT_STAGES.map(stage => {
                const meta = STAGE_META[stage.id];
                return (
                  <div key={stage.id} className="bench-plan__item">
                    <div className="bench-plan__top">
                      <span className="bench-plan__num">{meta.num}</span>
                      <span className="bench-plan__name">{tr(stage.label)}</span>
                      <span className={stage.kind === 'read' ? 'bench-plan__tag bench-plan__tag--read' : 'bench-plan__tag'}>
                        {tr(meta.tag)}
                      </span>
                    </div>
                    <span className="bench-plan__detail">{tr(meta.detail)}</span>
                  </div>
                );
              })}
            </div>
          </div>

          {error && <ErrorNotice message={error} onDismiss={() => setError('')} />}
        </div>
      )}

      {phase === 'loading' && (
        <div className="bench-loading" role="status">
          <div className="bench-progress-head">
            <div className="bench-progress-head__left">
              <ModelLogo family={target.family} title={target.title} size={28} />
              <span className="bench-progress-head__title">{tr('Loading {0}…', [target.title])}</span>
            </div>
          </div>
          <Bar value={Number(activeLoadJob?.progress?.percent) || 0} indeterminate={!activeLoadJob?.progress?.percent} label={tr('Loading model…')} />
          <p className="small muted">
            {activeLoadJob?.summary || tr('Preparing the model. The 4-stage benchmark starts automatically once loaded.')}
          </p>
        </div>
      )}

      {phase === 'running' && (
        <div>
          <div className="bench-progress-head">
            <div className="bench-progress-head__left">
              <ModelLogo family={target.family} title={target.title} size={28} />
              <span className="bench-progress-head__title">
                {target.title}{target.quant ? ` · ${target.quant}` : ''}
              </span>
            </div>
            {etaText && <span className="bench-progress-head__eta">{tr('~{0} left', [etaText])}</span>}
          </div>
          <Bar value={overallPct} label={tr('Benchmark progress')} />
          <div className="bench-stages">
            {stages.map(stage => {
              const runningStage = stage.state === 'running';
              const doneStage = stage.state === 'done';
              const digits = stage.id === 'prefill' || (stage.tps != null && stage.tps >= 1000) ? 0 : 1;
              return (
                <div
                  key={stage.id}
                  className={
                    runningStage
                      ? 'bench-stage bench-stage--running'
                      : doneStage
                        ? 'bench-stage bench-stage--done'
                        : 'bench-stage'
                  }
                >
                  <div className="bench-stage__top">
                    <span className="bench-stage__label">
                      {doneStage ? (
                        <span className="bench-stage__check"><Icon name="check" size={15} /></span>
                      ) : (
                        <span className={runningStage ? 'bench-stage__dot bench-stage__dot--running' : 'bench-stage__dot'} />
                      )}
                      {tr(stage.label)}
                    </span>
                    <span className="bench-stage__sub">
                      {runningStage && stage.remainingMs ? tr('~{0} left', [formatSeconds(stage.remainingMs)]) : tr(STAGE_SUB[stage.id])}
                    </span>
                  </div>
                  <div className={stage.tps != null ? 'bench-stage__speed' : 'bench-stage__speed bench-stage__speed--muted'}>
                    <span>{stage.tps != null ? fmtNum(stage.tps, digits) : '—'}</span>
                    {stage.tps != null && <span className="bench-stage__unit">tok/s</span>}
                  </div>
                  {runningStage && <Bar value={stage.pct} size="sm" label={tr(stage.label)} />}
                </div>
              );
            })}
          </div>
        </div>
      )}

      {phase === 'stopped' && (
        <div className="stack">
          <div className="bench-stopped" role="status">
            <span>
              <strong>{tr('Benchmark stopped')}</strong>
              <p className="small muted">
                {previousReport
                  ? tr('Your previous completed benchmark result was kept.')
                  : tr('No partial result was saved.')}
              </p>
            </span>
          </div>
          {error && <ErrorNotice message={error} onDismiss={() => setError('')} />}
        </div>
      )}

      {phase === 'result' && report && (
        <div>
          {!cardFallback ? (
            <div className="bench-preview" aria-busy={rendering}>
              {card?.url ? (
                <button
                  type="button"
                  className="bench-preview-image"
                  aria-label={zoom ? tr('Fit image') : tr('View full size')}
                  aria-pressed={zoom}
                  onClick={() => setZoom(v => !v)}
                >
                  <img
                    alt={`${report.model} benchmark — ${top ? `${fmtNum(top.tps, 1)} tok/s` : ''}`}
                    src={card.url}
                  />
                  <span><Icon name="expand" size={18} /></span>
                </button>
              ) : (
                <p role="status" className="small muted">{tr('Rendering benchmark card…')}</p>
              )}
            </div>
          ) : (
            <div className="bench-fallback">
              <div className="bench-fallback__hero">
                <div>
                  <strong>{report.model}{report.quant ? ` · ${report.quant}` : ''}</strong>
                  <p className="small muted">
                    {[showGpu && report.gpu, showGpu && report.memory, showCpu && report.cpu, showRam && report.ram && `${report.ram} RAM`]
                      .filter(Boolean)
                      .join(' · ')}
                  </p>
                </div>
                {top && (
                  <div className="bench-fallback__top">
                    {fmtNum(top.tps, top.tps >= 100 ? 0 : 1)}
                    <small>tok/s</small>
                  </div>
                )}
              </div>
              <div className="bench-stages">
                {DEFAULT_STAGES.map(stage => {
                  const row = report.rows?.[stage.id];
                  const digits = stage.id === 'prefill' || (row && row.tps >= 1000) ? 0 : 1;
                  return (
                    <div key={stage.id} className="bench-stage bench-stage--done">
                      <div className="bench-stage__top">
                        <span className="bench-stage__label">{tr(stage.label)}</span>
                        {stage.id === 'prefill' && row?.n ? (
                          <span className="bench-stage__sub">{row.n >= 1000 ? `${Math.round(row.n / 1000)}K` : row.n}</span>
                        ) : null}
                      </div>
                      <div className={row ? 'bench-stage__speed' : 'bench-stage__speed bench-stage__speed--muted'}>
                        <span>{row ? fmtNum(row.tps, digits) : '—'}</span>
                        {row && <span className="bench-stage__unit">tok/s</span>}
                      </div>
                    </div>
                  );
                })}
              </div>
              <div className="bench-fallback__note" role="status">
                <Icon name="info" size={15} />
                <span>{cardFallback}</span>
              </div>
            </div>
          )}

          <div className="bench-options">
            {report.gpu && (
              <label>
                <input type="checkbox" checked={showGpu} disabled={rendering || !!busyAction}
                  onChange={e => setShowGpu(e.target.checked)} />
                {tr('GPU')}
              </label>
            )}
            {report.cpu && (
              <label>
                <input type="checkbox" checked={showCpu} disabled={rendering || !!busyAction}
                  onChange={e => setShowCpu(e.target.checked)} />
                {tr('CPU')}
              </label>
            )}
            {report.ram && (
              <label>
                <input type="checkbox" checked={showRam} disabled={rendering || !!busyAction}
                  onChange={e => setShowRam(e.target.checked)} />
                {tr('RAM')}
              </label>
            )}
            <span className="small muted bench-options__dim" dir="ltr">PNG · 2400 × 1260</span>
          </div>

          <div className="bench-feedback small">
            <span className={confirmed ? 'bench-feedback__notice bench-feedback__notice--confirmed' : 'muted'} role="status">
              {confirmed && <Icon name="check" size={15} />}
              {notice || tr('Only the hardware checked above appears on the card. Nothing is posted.')}
            </span>
          </div>
        </div>
      )}
    </Dialog>
  );
}
