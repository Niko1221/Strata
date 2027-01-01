import { useEffect, useRef, useState } from 'react';
import { api } from '../lib/client';
import { localeTag, tr } from '../lib/i18n';
import { refreshNative, type NativeJob, type NativeState } from '../lib/native';
import { displayModelTitle } from '../lib/native-catalog';
import { engineVendorKey, formatEngineMeta, type EngineList, type EngineOffer } from '../lib/engine-list';
import type { LibraryEntry } from '../lib/model-library';
import type { FirstRunInfo } from './EngineFirstRun';
import { ModelLogo } from './ModelLogo';
import { Bar, Btn, Dialog, ErrorNotice, Icon } from './ui';
import '../styles/engine-tab.css';

interface EngineCandidate {
  name: string;
  version: string;
  backend: string;
  variant?: string;
  bytes?: number;
  released_at?: string | null;
  family?: string;
  identity?: string;
  revision?: string;
  firstRun?: boolean;
}

export function targetEngineFamily(entry: LibraryEntry): string {
  const f = entry.version?.sourceFamily || entry.family?.family || entry.saved?.base_family || '';
  if (f === 'qwen4-35b-a3b') return 'shape:q4_lite';
  if (f === 'hy4-flash') return 'shape:hy4';
  if (f === 'inkling-2-mini') return 'shape:inkling2';
  if (f === 'ling-3.2-air') return 'shape:ling32';
  if (f === 'nemochonk') return 'shape:nemochonk';
  if (f === 'glimmer') return 'shape:glimmer';
  if (f === 'deepseek41') return 'shape:dsv41';
  return 'qwen';
}

export function EngineRequiredDialog({
  entry,
  native,
  onClose,
  onLoadedReady,
}: {
  entry: LibraryEntry | null;
  native: NativeState | null;
  onClose: () => void;
  onLoadedReady: (entry: LibraryEntry) => void;
}) {
  const [loadingInfo, setLoadingInfo] = useState(false);
  const [candidate, setCandidate] = useState<EngineCandidate | null>(null);
  const [downloading, setDownloading] = useState(false);
  const [downloadJobId, setDownloadJobId] = useState('');
  const [error, setError] = useState('');
  const finishingJobRef = useRef('');

  const modelName = entry
    ? displayModelTitle(entry.family?.family, entry.family?.title || entry.saved?.model_name || entry.id)
    : '';
  const trackedJob = downloadJobId
    ? native?.jobs.find(j => j.id === downloadJobId)
    : native?.jobs.slice().reverse().find(j => j.kind === 'update-engine' && j.state === 'running');
  const activeJob = trackedJob?.state === 'running' ? trackedJob : undefined;
  const finishedJob = trackedJob?.state === 'done' ? trackedJob : undefined;
  const failedJob = trackedJob?.state === 'error' ? trackedJob : undefined;

  useEffect(() => {
    if (!entry) {
      setCandidate(null);
      setDownloading(false);
      setDownloadJobId('');
      setError('');
      return;
    }
    let cancelled = false;
    setLoadingInfo(true);
    setError('');
    setDownloadJobId('');
    finishingJobRef.current = '';
    setCandidate(null);
    const wantedFamily = targetEngineFamily(entry);
    const defaultBackend = native?.hardware?.engine_vendor || native?.hardware?.gpus?.find(g => g.usable !== false)?.vendor || '';
    (async () => {
      try {
        const checked = await api.post<{ offers?: EngineOffer[] }>('/api/engines/check', { family: wantedFamily }).catch(() => null);
        const list = await api.get<EngineList>('/api/engines').catch(() => null);
        if (cancelled) return;
        const group = list?.families?.find(g => g.family === wantedFamily);
        const offersList = list?.offers?.length ? list.offers : (checked?.offers ?? []);
        // #12583 / #12641: never substitute the generic `qwen` engine offer when a model requires a `shape:*` engine.
        const offer: EngineOffer | undefined = wantedFamily === 'qwen'
          ? (offersList.find(o => o.family === 'qwen') ?? offersList[0])
          : offersList.find(o => o.family === wantedFamily);
        if (offer) {
          setCandidate({
            name: wantedFamily === 'qwen' ? tr('Strata engine') : tr('{0} engine', [modelName]),
            version: offer.version,
            backend: offer.backend || group?.engines[0]?.backend || defaultBackend,
            variant: offer.variant || group?.engines[0]?.variant,
            bytes: offer.bytes,
            released_at: offer.released_at,
            family: offer.family,
            identity: offer.identity,
            revision: group?.revision,
          });
          return;
        }
        if (wantedFamily === 'qwen') {
          const firstRun = await api.get<FirstRunInfo>('/api/engine/first-run').catch(() => null);
          if (cancelled) return;
          if (firstRun?.offer) {
            setCandidate({
              name: tr('Strata engine'),
              version: firstRun.offer.version,
              backend: firstRun.offer.backend || defaultBackend,
              variant: firstRun.offer.variant,
              bytes: firstRun.offer.bytes,
              identity: firstRun.offer.identity,
              family: 'qwen',
              firstRun: true,
            });
            return;
          }
        }
        setCandidate({
          name: wantedFamily === 'qwen' ? tr('Strata engine') : tr('{0} engine', [modelName]),
          version: '',
          backend: defaultBackend,
          family: wantedFamily,
          firstRun: true,
        });
      } catch (e) {
        if (!cancelled) setError(e instanceof Error ? e.message : String(e));
      } finally {
        if (!cancelled) setLoadingInfo(false);
      }
    })();
    return () => { cancelled = true; };
  }, [entry?.id]);

  // Once download finishes, refresh inventory and immediately trigger loading the model.
  useEffect(() => {
    if (!downloading || !entry || !downloadJobId) return;
    if (failedJob && !activeJob) {
      setDownloading(false);
      setDownloadJobId('');
      setError(failedJob.error || failedJob.summary || tr('Engine download failed.'));
      return;
    }
    if (finishedJob && !activeJob) {
      if (finishingJobRef.current === finishedJob.id) return;
      finishingJobRef.current = finishedJob.id;
      const target = entry;
      void refreshNative(true).finally(() => {
        setDownloading(false);
        setDownloadJobId('');
        onClose();
        onLoadedReady(target);
      });
    }
  }, [downloading, downloadJobId, activeJob?.id, finishedJob?.id, failedJob?.id]);

  async function startDownloadAndLoad() {
    if (!entry || !candidate || downloading) return;
    setError('');
    setDownloading(true);
    try {
      let started: NativeJob | undefined;
      if (candidate.identity && candidate.family && !candidate.firstRun) {
        const res = await api.post<{ job?: NativeJob }>('/api/engines/stage', {
          family: candidate.family,
          revision: candidate.revision,
          identity: candidate.identity,
        });
        started = res?.job;
      } else {
        started = await api.post<NativeJob>('/api/native/operations', {
          kind: 'update-engine',
          args: { firstRun: true, wantEngine: true, family: candidate.family || targetEngineFamily(entry) },
        });
      }
      if (started?.id) setDownloadJobId(started.id);
      void refreshNative(true);
    } catch (e) {
      setDownloading(false);
      setDownloadJobId('');
      setError(e instanceof Error ? e.message : String(e));
    }
  }

  const vendorKey = engineVendorKey(candidate?.backend);
  const meta = candidate ? formatEngineMeta(candidate, localeTag()) : '';
  const phase = typeof activeJob?.progress?.phase === 'string' ? activeJob.progress.phase : '';
  const postDownload = !!phase && phase !== 'download';
  const pct = typeof activeJob?.progress?.percent === 'number' ? activeJob.progress.percent : undefined;
  const doneMb = !postDownload && typeof activeJob?.progress?.done === 'number' && activeJob.progress.done > 0
    ? `${Math.max(1, Math.round(activeJob.progress.done / 1e6))} MB` : '';
  const statusLine = postDownload
    ? tr(activeJob?.summary || 'Installing engine files…')
    : [tr('Downloading engine…'), doneMb, pct != null ? `${Math.round(pct)}%` : ''].filter(Boolean).join(' · ');

  return <Dialog
    open={!!entry}
    compact
    title={tr('Engine required')}
    onClose={() => { if (!downloading) onClose(); }}
    actions={<>
      <Btn disabled={downloading} onClick={onClose}>{tr('Cancel')}</Btn>
      <Btn
        variant="primary"
        icon={downloading ? 'refresh' : 'download'}
        className={downloading ? 'engine-btn--spinning' : undefined}
        disabled={loadingInfo || downloading || !candidate}
        onClick={() => void startDownloadAndLoad()}>
        {downloading ? (postDownload ? tr('Installing…') : tr('Downloading…')) : tr('Download & Load')}
      </Btn>
    </>}>
    <div className="stack">
      <p>{tr('{0} needs a compatible engine before it can load.', [modelName])}</p>
      {loadingInfo ? (
        <div className="engine-required-card" role="status">
          <Icon name="refresh" size={18} className="engine-spin"/>
          <span className="small muted">{tr('Checking compatible engine…')}</span>
        </div>
      ) : candidate && (
        <div className="engine-required-card">
          {vendorKey ? <ModelLogo family={vendorKey} title={vendorKey} size={36}/> : <Icon name="engine" size={22}/>}
          <div className="engine-required-card__info">
            <strong>{[candidate.name, candidate.version].filter(Boolean).join(' · ')}</strong>
            {meta && <small>{meta}</small>}
          </div>
        </div>
      )}
      {downloading && <div className="stack">
        <Bar value={pct ?? 0} indeterminate={pct == null}/>
        <p className="small muted" role="status">{statusLine}</p>
      </div>}
      {error && <ErrorNotice message={error} onDismiss={() => setError('')}/>}
    </div>
  </Dialog>;
}
