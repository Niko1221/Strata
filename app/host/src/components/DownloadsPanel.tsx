import { tr } from '../lib/i18n';
import { useState } from 'react';
import { Btn, Dialog, ErrorNotice, Icon } from './ui';
import { nativeAction, useNative, type NativeJob } from '../lib/native';
import { useDownloadEta, etaLabel, installProgress } from '../lib/download-eta';
import { bytesLabel, downloadAction, etaMinutes, isActive, speedLabel, useDownloads, type DownloadItem } from '../lib/files';

const STATE_WORDS: Record<DownloadItem['state'], string> = { queued: 'Queued', running: 'Downloading', verifying: 'Verifying', paused: 'Paused', done: 'Done', failed: 'Failed', cancelled: 'Cancelled' };

/** One download: its name, the file in flight, a bar, the numbers (percent, size, speed, time left) and the buttons its state allows. */
export function DownloadRow({ item, eta, onAction, busy, canPause = true, cancelWords = 'Cancel' }: { item: DownloadItem; eta?: string; onAction?: (action: 'pause' | 'resume' | 'cancel') => void; busy?: boolean; /** false: a download that cannot be paused (a model the Models page is preparing): Stop only. */ canPause?: boolean; cancelWords?: string }) {
    const verifying = item.phase === 'verifying' && item.state !== 'paused';
    const moving = item.state === 'running' || item.state === 'verifying';
    const left = eta ?? (moving && !verifying ? (etaMinutes(item.eta_s) !== null ? etaLabel(etaMinutes(item.eta_s)) : tr('Estimating…')) : '');
    const size = bytesLabel(item.total_bytes);
    /* One consistent line: while a file is being checked its bytes are all in ("0.9 GB downloaded") and only the check has a percent; a queued download has a size and no percent. */
    const numbers = verifying ? tr('{0} downloaded · verifying {1}%', [bytesLabel(item.done_bytes) || size, item.verify_percent ?? 0])
        : item.state === 'queued' ? (size ? tr('Queued · {0}', [size]) : tr('Queued'))
            : [`${item.percent}%`, item.total_bytes ? `${bytesLabel(item.done_bytes) || '0 MB'} / ${size}` : '', moving ? speedLabel(item.speed_bps) : '', left].filter(Boolean).join(' · ');
    const file = item.current ?? '';
    return <li className="dl-row" data-state={item.state}>
        <div className="dl-row__head"><strong>{item.title}</strong><span className="small muted">{tr(STATE_WORDS[item.state])}</span></div>
        {file ? <p className="small muted dl-row__file" title={file}>{file}</p> : null}
        <div className="native-progress__bar" role="progressbar" aria-label={item.title} aria-valuemin={0} aria-valuemax={100} aria-valuenow={verifying ? item.verify_percent ?? 0 : item.percent}><i style={{ transform: `scaleX(${(verifying ? item.verify_percent ?? 0 : item.percent) / 100})` }}/></div>
        <p className="small dl-row__numbers">{numbers}</p>
        {item.error && (item.state === 'failed' || item.state === 'paused') ? <p className="small muted">{item.error}</p> : null}
        {onAction ? <div className="dl-row__actions">
            {canPause && (moving || item.state === 'queued') ? <Btn size="sm" icon="pause" disabled={busy} onClick={() => onAction('pause')}>{tr("Pause")}</Btn> : null}
            {item.state === 'paused' || item.state === 'failed' || item.state === 'cancelled' ? <Btn size="sm" icon="play" disabled={busy} onClick={() => onAction('resume')}>{tr("Resume")}</Btn> : null}
            {item.state !== 'done' && item.state !== 'cancelled' ? <Btn size="sm" icon="x" disabled={busy} onClick={() => onAction('cancel')}>{tr(cancelWords)}</Btn> : null}
        </div> : null}
    </li>;
}

/** A model the Models page is preparing (the older install job) in the same list, so every download is in one place. It can be stopped, not paused: what came in is kept. */
function PreparingRow({ job }: { job: NativeJob }) {
    const progress = installProgress(job.result?.install);
    const eta = useDownloadEta(progress, job.id);
    const [stopping, setStopping] = useState(false);
    const item: DownloadItem = { id: `install:${job.id}`, title: job.model ?? job.family ?? tr('Your model'), state: 'running', percent: Math.round(progress?.percent ?? 0), done_bytes: (progress?.done_gb ?? 0) * 1e9,
        total_bytes: (progress?.total_gb ?? 0) * 1e9, speed_bps: 0, eta_s: null, phase: null, current: progress?.file ?? null, error: null, files: [] };
    return <DownloadRow item={item} eta={eta} busy={stopping} canPause={false} cancelWords="Stop" onAction={action => { if (action === 'cancel') { setStopping(true); void nativeAction(`operations/${job.id}/cancel`).finally(() => setStopping(false)); } }}/>;
}

/** The Downloads list: everything that is downloading, queued or paused, then what finished. Reachable from any screen (the sidebar's Downloads). */
export function DownloadsList() {
    const downloads = useDownloads();
    const jobs = useNative(s => s?.jobs) ?? [];
    const preparing = jobs.filter(j => j.kind === 'install' && j.state === 'running');
    const [error, setError] = useState(''), [busy, setBusy] = useState('');
    const act = async (id: string, action: 'pause' | 'resume' | 'cancel') => {
        setBusy(id); setError('');
        try { await downloadAction(action, id); }
        catch (e) { setError(e instanceof Error ? e.message : String(e)); }
        finally { setBusy(''); }
    };
    const open = downloads.items.filter(i => i.state !== 'done' && i.state !== 'cancelled' && i.state !== 'failed');
    const ended = downloads.items.filter(i => !open.includes(i)).slice().reverse();
    return <div className="dl-list">
        {!preparing.length && !downloads.items.length ? <p className="muted">{tr("No downloads.")}</p> : null}
        {preparing.length || open.length ? <ul className="dl-rows">{preparing.map(j => <PreparingRow key={j.id} job={j}/>)}{open.map(i => <DownloadRow key={i.id} item={i} busy={busy === i.id} onAction={a => void act(i.id, a)}/>)}</ul> : null}
        {ended.length ? <><h3 className="h4">{tr("Finished")}</h3><ul className="dl-rows">{ended.map(i => <DownloadRow key={i.id} item={i} busy={busy === i.id} onAction={i.state === 'done' ? undefined : a => void act(i.id, a)}/>)}</ul>
            <Btn size="sm" onClick={() => void downloadAction('clear').catch(e => setError(e instanceof Error ? e.message : String(e)))}>{tr("Clear finished")}</Btn></> : null}
        {error ? <ErrorNotice message={error}/> : null}
    </div>;
}

/** The sidebar's Downloads entry with the count of what is under way, and the panel it opens. */
export function DownloadsDock() {
    const downloads = useDownloads();
    const jobs = useNative(s => s?.jobs) ?? [];
    const [open, setOpen] = useState(false);
    const count = downloads.items.filter(isActive).length + jobs.filter(j => j.kind === 'install' && j.state === 'running').length;
    const first = downloads.items.find(isActive);
    const meta = first ? `${first.percent}%` : undefined;
    return <>
        <button type="button" className="navitem" title={count ? tr("{0} downloading", [count]) : tr("Downloads")} aria-label={tr("Downloads")} onClick={() => setOpen(true)}>
            <Icon name="download"/><span className="navitem__text">{tr("Downloads")}</span>
            {count ? <span className="navcount navitem__badge"><span className="sr-only">{tr("{0} downloading", [count])}</span><span aria-hidden="true">{count}</span></span> : null}
            {meta ? <span className="navitem__meta">{meta}</span> : null}
        </button>
        <Dialog open={open} title={tr("Downloads")} wide onClose={() => setOpen(false)} actions={<Btn onClick={() => setOpen(false)}>{tr("Close")}</Btn>}>
            <DownloadsList/>
        </Dialog>
    </>;
}
