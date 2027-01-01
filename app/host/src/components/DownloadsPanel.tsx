import { memo, useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react';
import { currentLanguage, tr } from '../lib/i18n';
import { navigate, useLocation } from '../lib/router';
import { copyText } from '../lib/clipboard';
import { api } from '../lib/client';
import { pushToast, useStore } from '../lib/store';
import { nativeAction, useNative, type NativeJob } from '../lib/native';
import { useDownloadEta, etaLabel, installProgress } from '../lib/download-eta';
import {
  bytesLabel, downloadDiagnostics, downloadIssue, downloadSource, downloadAction, downloadProgress, etaMinutes, GB, isActive, speedLabel, refreshDownloads, useDownloads,
  type DownloadAction, type DownloadCommand, type DownloadItem, type DownloadSnapshot,
} from '../lib/files';
import { DownloadSourceSetting } from './DownloadSourceSetting';
import { Btn, Dialog, Empty, ErrorNotice, Icon, Select } from './ui';
import { ModelLogo } from './ModelLogo';
import { ListLoading } from './ListTools';
import '../styles/downloads.css';

const labels = {
  queued: 'Queued', running: 'Downloading', verifying: 'Checking files', paused: 'Paused',
  done: 'Downloaded', failed: 'Failed', cancelled: 'Cancelled',
};
const pendingWords = { pause: 'Pausing…', resume: 'Resuming…', cancel: 'Cancelling…' };
const failureWords = {
  source: 'Couldn’t change the source for this download.',
  pause: 'Couldn’t pause this download.', resume: 'Couldn’t resume this download.', cancel: 'Couldn’t cancel this download.',
};

function transferBytes(done: number, total: number) {
  // A full GB of rounding can otherwise make a multi-GB transfer look finished.
  const amount = (bytes: number) => bytes >= 10 * GB ? (bytes / GB).toFixed(1) + ' GB' : bytesLabel(bytes);
  const size = amount(total);
  return size ? tr('{0} of {1}', [amount(done) || '0 MB', size]) : amount(done);
}

type FileReview = { key: string; source: string; destination: string; bytes: number; copy_bytes: number };

function LocateFile({ item, index, disabled }: { item: DownloadItem; index: number; disabled: boolean }) {
  const file = item.files[index];
  const [open, setOpen] = useState(false);
  const [path, setPath] = useState('');
  const [review, setReview] = useState<FileReview>();
  const [error, setError] = useState('');
  const [busy, setBusy] = useState(false);
  async function submit() {
    if (busy || disabled || !file.locate_key || !path.trim()) return;
    setBusy(true);
    setError('');
    try {
      const result = await api.post<{review?:FileReview; item?:DownloadItem}>(
        `/api/native/downloads/${encodeURIComponent(item.id)}/locate`,
        {index, path, key:file.locate_key, confirm:review?.key});
      if (!review && result.review?.key) setReview(result.review);
      else if (review && result.item?.id === item.id && result.item.files[index]?.state === 'done') {
        setOpen(false);
        await refreshDownloads(true);
      } else throw new Error(tr('Review the selected download file again.'));
    } catch (e) {
      setReview(undefined);
      setError(e instanceof Error ? e.message : String(e));
      void refreshDownloads(true);
    } finally { setBusy(false); }
  }
  return <>
    <Btn size="sm" icon="folder" disabled={disabled || busy} aria-label={tr('Locate file') + ' · ' + file.name}
      onClick={() => {setReview(undefined); setError(''); setPath(''); setOpen(true);}}>{tr('Locate file')}</Btn>
    {open && <Dialog compact open title={tr('Locate file')} onClose={() => setOpen(false)} actions={<>
      <Btn onClick={() => setOpen(false)}>{tr(busy ? 'Close' : 'Cancel')}</Btn>
      <Btn variant="primary" disabled={disabled || busy || !path.trim()} onClick={() => void submit()}>
        {tr(busy ? 'Checking files' : !review ? 'Review files' : review.copy_bytes ? 'Verify and copy' : 'Verify file')}
      </Btn>
    </>}>
      <strong dir="auto">{file.name}</strong>
      <label className="input-field">{tr('Full path')}
        <input data-initial-focus className="st-input" spellCheck={false} readOnly={busy} value={path}
          onChange={event => {setPath(event.target.value); setReview(undefined); setError('');}}/>
      </label>
      {review && <p>{tr('Source')} · <bdi className="model-confirm-folder">{review.source}</bdi></p>}
      <p>{tr('Destination')} · <bdi className="model-confirm-folder">{review?.destination ?? file.to}</bdi></p>
      {review && <p>{tr(review.copy_bytes ? 'Copy size' : 'Verify in place')} · {review.bytes.toLocaleString()} {tr('bytes')}</p>}
      <p>{tr('The original stays where it is. Strata checks the file size and SHA-256. Other files stay paused.')}</p>
      {busy && <p role="status">{tr('Checking files')}</p>}
      {error && <ErrorNotice message={error}/>}
    </Dialog>}
  </>;
}

function FileDetails({ item, speed, disabled, onLocate }: {
  item: DownloadItem; speed: string; disabled: boolean; onLocate?: () => void;
}) {
  const [expanded, setExpanded] = useState(false);
  const sources = [...new Set(item.sources?.filter(source => downloadSource(source)))];
  const retry = item.state === 'paused' || item.state === 'failed';
  const advice = downloadIssue(item.error);
  return <>
    <button className="dl-files" type="button" aria-expanded={expanded}
      aria-label={tr('File details for {0}', [item.title])} onClick={() => setExpanded(!expanded)}>
      {tr('File details')}<Icon name="chevron" size={13}/>
    </button>
    {expanded && <div className="dl-detail">
      {item.current && <code dir="auto">{item.current}</code>}
      <span>{[downloadSource(item.source), speed,
        item.total_bytes > item.done_bytes && tr('{0} left', [bytesLabel(item.total_bytes - item.done_bytes)])].filter(Boolean).join(' · ')}</span>
      {sources.length > 1 && (retry ? <div className="dl-source">
        <span>{tr('Change source')}</span>
        <Select ariaLabel={tr('Change source')} value={item.source ?? ''} disabled={disabled}
          options={sources.map(value => ({value, label:downloadSource(value)}))}
          onChange={source => void downloadAction('source', item.id, source)}/>
      </div> : isActive(item) && <p>{tr('Pause to change the source for this download.')}</p>)}
      {retry && advice && <p>{tr(advice)}</p>}
      {retry && <div className="dl-source">
        {onLocate && !item.files.some(f => f.locate_key) && <Btn size="sm" icon="folder" onClick={onLocate}>{tr('Import model')}</Btn>}
        <Btn size="sm" onClick={() => void copyText(downloadDiagnostics(item), tr('Download diagnostics'), {toast:pushToast})}>
          {tr('Copy diagnostics')}
        </Btn>
      </div>}
      {item.files.map((file, i) => <div key={i}>
        <code dir="auto">{file.to || file.name}</code>
        <span>{[tr(labels[file.state as keyof typeof labels] ?? file.state), downloadSource(file.source),
          transferBytes(file.done_bytes, file.total_bytes),
          file.total_bytes > file.done_bytes && tr('{0} left', [bytesLabel(file.total_bytes - file.done_bytes)]),
          !disabled && file.state === 'running' && file.speed_bps && speedLabel(file.speed_bps)].filter(Boolean).join(' · ')}</span>
        {retry && file.locate_key && <LocateFile key={file.locate_key} item={item} index={i} disabled={disabled}/>}
      </div>)}
    </div>}
  </>;
}

type RowProps = {
  item: DownloadItem;
  onAction: (action: DownloadAction, id: string) => void;
  command?: DownloadCommand;
  stale?: boolean;
  canPause?: boolean;
  initialFocus?: boolean;
  eta?: string;
  showPath?: boolean;
  onReviewStorage?: (id: string) => void;
  onLocate?: () => void;
};

/** The same controls and progress semantics in the queue and the model file picker. */
export function DownloadRow({ item, eta, onAction, command, stale, canPause = true, initialFocus, showPath, onReviewStorage, onLocate }: RowProps) {
  useStore(s => s.language);
  const row = useRef<HTMLLIElement>(null);
  const [confirm, setConfirm] = useState(false);
  const { phase, percent } = downloadProgress(item);
  const preparing = !canPause && phase === 'running';
  const checking = phase === 'verifying';
  const label = tr(item.locating ? 'Checking files' : preparing ? 'Preparing…' : labels[phase]);
  const active = isActive(item);
  const toggle = active ? 'pause' : 'resume';
  const canCancel = phase !== 'done' && phase !== 'cancelled';
  const pending = command && !command.error ? command.action : null;
  const problem = phase === 'failed' || phase === 'paused' ? item.error : null;
  const diskFull = problem && /\bENOSPC\b|(?:drive|disk) (?:is )?full|no space left|not enough (?:free |disk )?space|insufficient disk space/i.test(problem);
  const speed = phase === 'running' && !stale ? speedLabel(item.speed_bps) : '';
  const details = !!(item.current || speed || item.files.length || item.source || item.sources?.length || problem || phase === 'paused');
  const left = phase === 'running' && !stale ? eta ?? (etaLabel(etaMinutes(item.eta_s)) || tr('Estimating…')) : '';
  const received = bytesLabel(item.done_bytes) || bytesLabel(item.total_bytes);
  const size = phase === 'queued' || phase === 'done' ? bytesLabel(item.total_bytes)
    : checking && canPause ? received && tr('{0} downloaded', [received])
    : transferBytes(item.done_bytes, item.total_bytes);
  const progress = stale ? null : percent;
  const metrics = [progress !== null ? `${progress}%` : '', size, left].filter(Boolean).join(' · ');
  const path = showPath && (item.files[0]?.to || item.files[0]?.name || item.current);
  const accessibleName = path ? item.title + ' · ' + path : item.title;
  const act = (action: DownloadAction) => {
    if (pending || stale || item.locating) return;
    if (action === 'cancel') setConfirm(true);
    else onAction(action, item.id);
  };
  const cancel = canPause ? tr('Cancel download') : tr('Stop');
  return <li ref={row} tabIndex={-1} className="dl-row" data-state={phase} data-initial-focus={initialFocus || undefined} data-download-id={item.id} aria-busy={!!pending}>
    <ModelLogo title={item.title} family={/^Ministral\b/i.test(item.title) ? 'Mistral' : undefined} size={40}/>
    <div className="dl-main">
      <div className="dl-title"><strong dir="auto">{item.title}</strong><span>{label}</span></div>
      {path && <code className="dl-path" dir="auto" title={path}>{path}</code>}
      {problem && <p className="dl-cause">{diskFull ? tr('Free up space on this drive, then resume.') : problem}</p>}
      {progress !== null && (active || phase === 'paused') &&
        <div className="dl-bar" role="progressbar" aria-label={`${item.title} · ${label}`} aria-valuenow={progress}>
          <i style={{transform: `scaleX(${progress / 100})`}}/>
        </div>}
      {(metrics || details) && <div className="dl-metrics">
        {metrics && <span>{metrics}</span>}
        {details && <FileDetails item={item} speed={speed} disabled={!!pending || !!stale || !!item.locating} onLocate={onLocate}/>}
      </div>}
    </div>
    <div className="dl-actions">
      {diskFull && onReviewStorage && <Btn size="sm" variant="ghost" onClick={() => {
        // The shared dialog stack will return to Resume when Storage closes.
        const resume = row.current?.querySelector<HTMLButtonElement>('.dl-toggle');
        resume?.focus({ preventScroll: true });
        onReviewStorage(item.id);
      }}>{tr('Review storage')}</Btn>}
      {canPause && phase !== 'done' && <Btn className="dl-toggle" size="sm" icon={active ? 'pause' : 'play'}
        disabled={stale || item.locating} aria-disabled={!!pending || !!item.locating} aria-label={tr(active ? 'Pause {0}' : 'Resume {0}', [accessibleName])}
        onClick={() => act(toggle)}>
        {tr(pending === toggle ? pendingWords[toggle] : active ? 'Pause' : 'Resume')}
      </Btn>}
      {canCancel && <Btn size="sm" className={canPause ? 'dl-cancel' : undefined} disabled={stale || item.locating}
        aria-disabled={!!pending} title={cancel} aria-label={tr(canPause ? 'Cancel download of {0}' : 'Stop {0}', [accessibleName])}
        icon={pending === 'cancel' ? 'clock' : canPause ? 'x' : 'stop'} onClick={() => act('cancel')}>
        {canPause ? null : pending === 'cancel' ? tr('Stopping…') : cancel}
      </Btn>}
      {phase === 'done' && <Icon name="check" size={18}/>}
    </div>
    {command?.error && <ErrorNotice message={tr(canPause ? failureWords[command.action] : 'Couldn’t stop this download.')}
      detail={command.error} onRetry={stale ? undefined : () => {
        row.current?.querySelector<HTMLButtonElement>(command.action === 'cancel' ? '.dl-actions button:last-child' : '.dl-toggle')?.focus();
        if (command.action === 'source') void downloadAction('source', item.id, command.source);
        else act(command.action);
      }}/>}
    {confirm && canCancel && <Dialog compact open title={tr(canPause ? 'Cancel this download?' : 'Stop this download?')}
      onClose={() => setConfirm(false)} actions={<>
        <Btn data-initial-focus onClick={() => setConfirm(false)}>{tr('Keep download')}</Btn>
        <Btn variant="danger" disabled={stale || !!pending} onClick={() => { setConfirm(false); onAction('cancel', item.id); }}>{cancel}</Btn>
      </>}>
      <strong dir="auto">{item.title}</strong>
      <p>{tr(canPause ? 'You can resume this download from History.' : 'Files already received will be kept.')}</p>
    </Dialog>}
  </li>;
}

// Reused progress object references keep unrelated transfers out of hot updates.
const Transfer = memo(DownloadRow);

function preparingItem(job: NativeJob) {
  const progress = installProgress(job.result?.install);
  const checking = progress?.file === 'checking files';
  const item: DownloadItem = {
    id: `install:${job.id}`, title: job.kind === 'pictures' ? tr('Picture reader') : job.kind === 'drafter' ? tr('Drafting') : job.model ?? job.family ?? tr('Your model'), state: checking ? 'verifying' : 'running',
    percent: progress?.percent ?? null, verify_percent: checking ? progress?.percent : undefined,
    done_bytes: (progress?.done_gb ?? 0) * GB, total_bytes: (progress?.total_gb ?? 0) * GB,
    speed_bps: job.result?.install?.download?.speed_bps ?? 0, eta_s: null, phase: null,
    current: checking ? null : progress?.file ?? job.result?.install?.download?.file ?? null, error: null,
    source: job.result?.install?.download?.source,
    files: (job.result?.install?.parts ?? []).map((p: Record<string, any>) => ({
      name:p.name || p.kind, to:'', state:p.state, source:p.source, speed_bps:p.speed_bps,
      done_bytes:(p.done_gb ?? 0) * GB, total_bytes:(p.total_gb ?? 0) * GB,
    })),
  };
  return { item, progress };
}

/** Preparation is a native operation, independent of the file queue. It only supports Stop. */
function PreparingRow({ job, stale, initialFocus }: { job: NativeJob; stale: boolean; initialFocus: boolean }) {
  const { item, progress } = preparingItem(job);
  const eta = useDownloadEta(progress, job.id);
  const [command, setCommand] = useState<DownloadCommand>();
  async function stop(action: DownloadAction) {
    if (action !== 'cancel' || stale) return;
    setCommand({ action });
    try {
      await nativeAction(`operations/${encodeURIComponent(job.id)}/cancel`);
      setCommand(undefined);
    } catch (e) {
      setCommand({ action, error: String(e) });
    }
  }
  return <DownloadRow item={item} initialFocus={initialFocus} eta={eta} command={command} stale={stale} canPause={false} onAction={stop}/>;
}

function groupDownloads(items: DownloadItem[], jobs: NativeJob[]) {
  const transfers = jobs.filter(j => ['install', 'drafter', 'pictures'].includes(j.kind));
  const preparing = transfers.filter(j => j.state === 'running');
  // A later job for this exact build supersedes an old failure. Do not
  // match unregistered local builds to the official version by quant.
  // #12587: dismissed failed install cards stay out of "Needs attention".
  const interrupted = transfers.filter((j, i) => j.state === 'error' && !j.dismissed && !transfers.slice(i + 1).some(next =>
      next.kind === j.kind && j.catalogId && next.catalogId === j.catalogId));
  const queue: DownloadItem[] = [], issues: DownloadItem[] = [], history: DownloadItem[] = [];
  const titles = new Set<string>(), duplicates = new Set<string>();
  let running = 0, checking = 0, queued = 0, paused = 0, cancelled = 0;
  let active: DownloadItem | undefined;
  for (const item of items) {
    if (titles.has(item.title)) duplicates.add(item.title);
    titles.add(item.title);
    switch (downloadProgress(item).phase) {
      case 'done': history.push(item); break;
      case 'cancelled': history.push(item); cancelled++; break;
      case 'failed': issues.push(item); break;
      case 'paused': queue.push(item); paused++; break;
      case 'queued': queue.push(item); queued++; active = item; break;
      case 'verifying': queue.push(item); checking++; active = item; break;
      case 'running': queue.push(item); running++; active = item; break;
    }
  }
  const preparingChecks = preparing.filter(j => j.result?.install?.download?.file === 'checking files').length;
  const summary = [
    running && tr('{0} downloading', [running]),
    checking + preparingChecks && tr('{0} checking', [checking + preparingChecks]),
    preparing.length - preparingChecks && tr('{0} preparing', [preparing.length - preparingChecks]),
    queued && tr('{0} queued', [queued]),
    paused && tr('{0} paused', [paused]),
  ].filter(Boolean).join(' · ');
  const count = running + checking + queued + preparing.length;
  const single = count === 1 ? (active ?? preparingItem(preparing[0]).item) : null;
  return { queue, issues, interrupted, problems: issues.length + interrupted.length, history: history.reverse(), duplicates, cancelled, count, single, summary, preparing };
}

type Groups = ReturnType<typeof groupDownloads>;
type StorageLink = { onReviewStorage?: () => void };

function DownloadsList({ groups, downloads, nativeStale, onBrowse, onLocate, onReview, onReviewStorage }: StorageLink & {
  groups: Groups; downloads: DownloadSnapshot; nativeStale: boolean; onBrowse: () => void; onLocate: () => void; onReview: (job: NativeJob) => void;
}) {
  const { queue, issues, interrupted, problems, history, duplicates, cancelled, preparing } = groups;
  const list = useRef<HTMLDivElement>(null);
  const queueHeading = useRef<HTMLHeadingElement>(null);
  const focused = useRef<string | undefined>(undefined);
  const [target] = useState(() => typeof document !== 'undefined' && document.activeElement?.getAttribute('data-download-target'));
  const storageOpen = useLocation().query.get('settings') === '1';
  const review = useRef<string | null>(null);
  const reviewStorage = useMemo(() => onReviewStorage && ((id: string) => {
    review.current = id;
    focused.current = id;
    onReviewStorage();
  }), [onReviewStorage]);
  // Row DOM identity can change when a failed transfer moves to the queue
  // during a storage review. Wait for the top dialog to drop its focus trap.
  useEffect(() => {
    const id = review.current;
    if (storageOpen || !id) return;
    review.current = null;
    void refreshDownloads();
    const frame = requestAnimationFrame(() => {
      if (!list.current || list.current.closest('[inert]') || document.activeElement !== document.body) return;
      const row = Array.from(list.current.querySelectorAll<HTMLElement>('.dl-row')).find(el => el.dataset.downloadId === id);
      (row?.querySelector<HTMLElement>('.dl-toggle:enabled') ?? row ?? list.current).focus();
    });
    return () => cancelAnimationFrame(frame);
  }, [storageOpen]);
  const [expanded, setExpanded] = useState<boolean>();
  const [sourceOpen, setSourceOpen] = useState(false);
  const [retrying, setRetrying] = useState(false);
  const stale = downloads.status === 'error';
  const queued = queue.length + preparing.length;
  const showHistory = expanded ?? (!queued && !problems);
  const historySummary = [
    history.length - cancelled && tr('{0} downloaded', [history.length - cancelled]),
    cancelled && tr('{0} cancelled', [cancelled]),
  ].filter(Boolean).join(' · ');
  useEffect(() => { void refreshDownloads(); }, []);

  // A transfer can move to another group between polls. Restore focus only if the
  // focused element actually disappeared and the user hasn't moved elsewhere.
  useLayoutEffect(() => {
    const id = focused.current;
    if (!id || document.activeElement !== document.body || !list.current || list.current.closest('[inert]')) return;
    if (!showHistory && history.some(i => i.id === id)) { setExpanded(true); return; }
    const row = Array.from(list.current.querySelectorAll<HTMLElement>('.dl-row')).find(el => el.dataset.downloadId === id);
    (row?.querySelector<HTMLElement>('.dl-toggle:enabled') ?? row ?? list.current).focus();
  });
  const renderRow = (item: DownloadItem) => <Transfer key={item.id} item={item} initialFocus={target === item.id} stale={stale} onAction={downloadAction}
    command={downloads.commands.get(item.id)} onLocate={onLocate} onReviewStorage={reviewStorage} showPath={duplicates.has(item.title)}/>;
  return <div className="dl-list" tabIndex={-1} lang={currentLanguage()} ref={list} onFocusCapture={e => {
    focused.current = (e.target as HTMLElement).closest<HTMLElement>('.dl-row')?.dataset.downloadId;
  }}>
    <span className="sr-only" role="status" aria-atomic="true">{stale ? '' : [groups.summary, problems ? tr('Needs attention') + ' ' + problems : '', historySummary].filter(Boolean).join(' · ')}</span>
    {stale && <ErrorNotice message={tr('Couldn’t load downloads.')} next={downloads.items.length ? tr('Showing the last known list.') : undefined}
      action={tr(retrying ? 'Retrying…' : 'Reload list')} onRetry={() => {
        if (retrying) return;
        setRetrying(true);
        void refreshDownloads().finally(() => setRetrying(false));
      }}/>}
    {!preparing.length && downloads.status === 'loading' && <ListLoading label={tr('Loading…')}/>}
    {!preparing.length && !downloads.items.length && !problems && downloads.status === 'ready' &&
      <Empty mark={['model-file', 'download', 'layers']} title={tr('No downloads')}
        body={tr('Choose a model to download and track its progress here.')}
        action={<Btn icon="layers" variant="primary" onClick={onBrowse}>{tr('Browse models')}</Btn>}/>}
    {!!problems && <section className="dl-issues">
      <h3 className="dl-heading"><Icon name="warning" size={18}/>{tr('Needs attention')}<span>{problems}</span>
        {problems > 1 && !!queued && <Btn size="sm" variant="ghost" onClick={() => queueHeading.current?.focus()}>{tr('Go to queue')}</Btn>}
      </h3>
      <ul className="dl-rows">
        {interrupted.map(job => {
          const id = 'install:' + job.id;
          const name = [job.family, job.model].filter(Boolean).join(' · ') || tr('Model files');
          return <li key={id} className="dl-row" tabIndex={-1} data-state="failed" data-download-id={id}
                     data-initial-focus={target === id || undefined}>
            <ModelLogo title={name} size={40}/>
            <div className="dl-main">
              <div className="dl-title"><strong dir="auto">{name}</strong><span>{tr('Failed')}</span></div>
              <p className="dl-cause">{tr(job.error || job.summary || '')}</p>
              <div className="dl-metrics">
                <FileDetails item={{...preparingItem(job).item, state:'failed',error:job.error}} speed="" disabled={nativeStale}
                    onLocate={onLocate}/>
              </div>
            </div>
            <div className="dl-actions">
              <Btn size="sm" disabled={nativeStale} onClick={() => onReview(job)}>{tr('Review and retry')}</Btn>
              <Btn size="sm" variant="ghost" disabled={nativeStale} onClick={() => {
                void nativeAction(`operations/${encodeURIComponent(job.id)}/dismiss`).catch(() => undefined);
              }}>{tr('Dismiss')}</Btn>
            </div>
          </li>;
        })}
        {issues.map(renderRow)}
      </ul>
    </section>}
    {!!queued && <section>
      <h3 ref={queueHeading} tabIndex={-1} className="dl-heading">{tr('Queue')}<span>{queued}</span></h3>
      <ul className="dl-rows">
        {preparing.map(job => <PreparingRow key={`install:${job.id}`} job={job} initialFocus={target === `install:${job.id}`} stale={nativeStale}/>)}
        {queue.map(renderRow)}
      </ul>
    </section>}
    {(queued > 0 || problems > 0) && <details className="dl-default-source" onToggle={event => setSourceOpen(event.currentTarget.open)}>
      <summary>{tr('Source for future downloads')}</summary>
      {sourceOpen && <DownloadSourceSetting/>}
    </details>}
    {!!history.length && <section>
      <button type="button" className="dl-heading dl-history" aria-expanded={showHistory} onClick={() => setExpanded(!showHistory)}>
        <Icon name="chevron" size={16}/>{tr('History')}<span>{history.length}</span><small>{historySummary}</small>
      </button>
      {showHistory && <ul className="dl-rows">{history.map(renderRow)}</ul>}
    </section>}
  </div>;
}

export function DownloadsDock({ onReviewStorage }: StorageLink) {
  const downloads = useDownloads();
  const jobs = useNative(s => s?.jobs);
  const nativeStale = useNative(s => !!s?.error);
  const [open, setOpen] = useState(false);
  const [closing, setClosing] = useState(false);
  const [fromSettings, setFromSettings] = useState(false);
  const language = useStore(s => s.language);
  const groups = useMemo(() => groupDownloads(downloads.items, jobs ?? []), [jobs, downloads.items, language]);
  const { count, single, summary } = groups;
  const stale = downloads.status === 'error' || (nativeStale && !!groups.preparing.length);
  const progress = single && !stale ? downloadProgress(single) : null;
  const phase = progress && (progress.phase === 'verifying' ? tr('Checking files') : progress.phase === 'queued' ? tr('Queued')
    : groups.preparing.length && progress.percent === null ? tr('Preparing…') : '');
  const percent = progress?.percent != null ? `${progress.percent}%` : '';
  // Keep the full label readable in the sidebar. A single percentage already identifies one transfer.
  const meta = percent || phase;
  const details = stale ? tr('Couldn’t load downloads.') : [summary, phase, percent, groups.problems ? tr('Needs attention') : ''].filter(Boolean).join(' · ');
  const title = <><span className="dl-stamp"><Icon name="download" size={25}/></span>
    <span>{tr('Downloads')}{!!summary && !stale && <small aria-hidden="true">{summary}</small>}</span></>;
  return <>
    <button type="button" className="navitem" data-open-downloads aria-haspopup="dialog" aria-expanded={open}
      title={details || tr('Downloads')} aria-label={tr('Downloads')} aria-description={details || undefined}
      onClick={() => { setFromSettings(!!document.querySelector('.settings-dialog')); setOpen(true); }}>
      <Icon name="download"/><span className="navitem__text">{tr('Downloads')}</span>
      {stale || (!count && groups.problems) ? <span className="navcount navitem__badge" aria-hidden="true">!</span>
        : count > 0 && !meta && <span className="navcount navitem__badge" aria-hidden="true">{count}</span>}
      {meta && <span className="navitem__meta dl-dock-meta" aria-hidden="true">{meta}</span>}
    </button>
    <Dialog open={open} title={title} className="downloads-dialog" closing={closing}
      onClose={() => setClosing(true)} onClosed={() => { setOpen(false); setClosing(false); }}>
      <DownloadsList downloads={downloads} groups={groups} nativeStale={nativeStale}
        onReviewStorage={fromSettings ? undefined : onReviewStorage} onBrowse={() => { setOpen(false); navigate('models', undefined, {view:'discover'}); }}
        onReview={job => {
          setOpen(false);
          if (job.imported) navigate('models', 'local-import');
          else if (job.catalogId) navigate('models', job.catalogId);
          else if (job.kind !== 'install' && job.model) navigate('models', job.model);
          else navigate('models', undefined, {view:'discover'});
        }}
        onLocate={() => { setOpen(false); navigate('models', 'local-import'); }}/>
    </Dialog>
  </>;
}
