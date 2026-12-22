import { tr } from '../lib/i18n';
import { useEffect, useRef, useState } from 'react';
import { Btn, ErrorNotice, Icon } from './ui';
import { api } from '../lib/client';
import { useImeKeys } from '../lib/ime-keys';
import { nativeAction, useNative, type NativeJob } from '../lib/native';
import { NativeProgress } from './NativeModels';
import { DownloadRow } from './DownloadsPanel';
import { bytesLabel, downloadAction, ROLE_LABEL, startDownload, useDownloads, VERIFIED_LABEL, type ScanBuild, type ScanResult } from '../lib/files';

interface VerifyStatus { id: string; state: 'running' | 'done' | 'error' | 'cancelled'; name: string | null; percent: number; result: ScanResult | null; error: string | null }
const QWEN4 = 'qwen4-35b-a3b';
const isQwen4Gguf = (b: ScanBuild) => b.family === QWEN4 && /^(UD|GSQ-RCO)-/.test(b.model);

/**
 * "Use model files I have": pick a folder or one file, see what Strata found in it (by content, not by name), what is missing and where it would go, then
 * Start (the files are used where they are: nothing is copied, renamed or changed) or Download the missing files. Control does the looking (`strata scan`).
 */
export function UseModelFiles({ onBack, onCustom, initialPath = '' }: { onBack: () => void; onCustom: (path: string) => void; initialPath?: string }) {
    const native = useNative(), ime = useImeKeys(), downloads = useDownloads();
    const [typed, setTyped] = useState(initialPath), [scan, setScan] = useState<ScanResult | null>(null), [pending, setPending] = useState(false), [error, setError] = useState('');
    const [verify, setVerify] = useState<VerifyStatus | null>(null), [itemId, setItemId] = useState(''), [jobId, setJobId] = useState(''), [beside, setBeside] = useState(false), [preparedTo, setPreparedTo] = useState('');
    const job: NativeJob | undefined = native?.jobs.find(j => j.id === jobId);
    const running = native?.jobs.find(j => j.state === 'running');
    const build = scan?.builds[0];
    /* A Qwen4 .strata tier whose model file is not the published one (a fine-tune of the same size, or the same file under another name): Strata's own install looks for the published file name, so Start would fail with 'is missing' (#8290). Such a file is a custom build: it is used by its own path, under the name the person chooses. */
    const ownTier = !!scan && !!build && build.family === QWEN4 && !isQwen4Gguf(build) && build.files.some(f => f.role === 'model' && (f.verified === 'mismatch' || (scan.files.find(x => x.path === f.path)?.pinned_name ?? f.name).toLowerCase() !== f.name.toLowerCase()));
    const ownPath = ownTier && scan ? (build?.files.find(f => f.role === 'model')?.path ?? scan.path) : scan?.path ?? '';
    const item = downloads.items.find(i => i.id === itemId);
    const downloading = !!item && (item.state === 'running' || item.state === 'queued' || item.state === 'verifying');
    const timer = useRef<ReturnType<typeof setTimeout> | null>(null);
    async function check(path: string) {
        setPending(true); setError(''); setVerify(null);
        try {
            const result = await api.post<{ cancelled?: boolean; path: string; scan: ScanResult }>('/api/native/files/scan', { path });
            if (!result.cancelled) { setScan(result.scan); setTyped(result.path); }
        }
        catch (e) { setError(e instanceof Error ? e.message : String(e)); }
        finally { setPending(false); }
    }
    useEffect(() => { if (initialPath) void check(initialPath); return () => { if (timer.current) clearTimeout(timer.current); }; }, []);
    /* The download of the missing files ended: look again, so Start is there. */
    const finished = useRef('');
    useEffect(() => { if (item?.state === 'done' && finished.current !== item.id && scan) { finished.current = item.id; void check(scan.path); } }, [item?.state, item?.id]);
    /* Where the prepared files would go: Control's own install plan says the data folder (the same answer Start uses), the rest is setup's fixed layout. */
    useEffect(() => {
        setPreparedTo('');
        const b = scan?.builds[0];
        if (!scan?.use || !b || !isQwen4Gguf(b) || !b.prepared.length)
            return;
        let live = true;
        void api.post<{ plan?: { data_folder?: string } }>('/api/native/plan', { family: scan.use.family, model: scan.use.model, gguf_dir: scan.use.gguf_dir, vision: 'no', kv: 'int8' })
            .then(r => { const d = r.plan?.data_folder; if (live && d) { const sep = d.includes(String.fromCharCode(92)) ? String.fromCharCode(92) : '/'; setPreparedTo([d, 'models', QWEN4, 'prepared', b.model].join(sep)); } })
            .catch(() => { /* the line then says Strata's own folder */ });
        return () => { live = false; };
    }, [scan]);
    async function startVerify() {
        if (!scan) return;
        setError('');
        try {
            const { id } = await api.post<{ id: string }>('/api/native/files/verify', { path: scan.path });
            const poll = async () => {
                try {
                    const status = await api.get<VerifyStatus>(`/api/native/files/verify/${encodeURIComponent(id)}`);
                    setVerify(status);
                    if (status.state === 'running') timer.current = setTimeout(poll, 800);
                    else if (status.state === 'done' && status.result) setScan(status.result);
                    else if (status.state === 'error') setError(status.error ?? '');
                }
                catch (e) { setError(e instanceof Error ? e.message : String(e)); }
            };
            void poll();
        }
        catch (e) { setError(e instanceof Error ? e.message : String(e)); }
    }
    async function download() {
        if (!scan || !build) return;
        setPending(true); setError('');
        try { const started = await startDownload({ path: scan.path, dest: scan.write_to }); setItemId(started.id); }
        catch (e) { setError(e instanceof Error ? e.message : String(e)); }
        finally { setPending(false); }
    }
    async function start() {
        if (!scan?.use || !build) return;
        setPending(true); setError('');
        try {
            const roles = scan.use.files, pictures = !!(roles.mmproj || roles.vision) && native?.visionReader === true;
            const files = isQwen4Gguf(build) ? Object.fromEntries(Object.entries(roles).filter(([r]) => ['shard1', 'shard2', 'mmproj', 'mtp'].includes(r))) : undefined;
            const isGlimmer = scan.use.family === 'glimmer';
            const isUniversal = scan.use.family === 'universal';
            const target = scan.kind === 'file' && !isQwen4Gguf(build) ? scan.path : scan.use.gguf_dir;
            const result = await nativeAction<NativeJob>('operations', { kind: 'install', args: { family: scan.use.family, model: scan.use.model, gguf_dir: target, ...(files ? { gguf_files: files } : {}),
                ...(beside && build.prepared.length ? { prepared_beside: true } : {}), context: scan.use.family === 'inkling-2-mini' ? 32768 : isGlimmer ? 131072 : isUniversal ? 8192 : (native?.catalog?.recommendation?.context ?? 32768), vision: pictures ? 'yes' : 'no', kv: (isGlimmer || isUniversal) ? 'auto' : 'int8', loadAfter: true } });
            setJobId(result.id);
        }
        catch (e) { setError(e instanceof Error ? e.message : String(e)); }
        finally { setPending(false); }
    }
    const verifying = verify?.state === 'running';
    const busy = pending || !!running || downloading;
    return <div className="use-files stack stack--lg">
        <section className="st-card native-choice">
            <h2 className="h3">{tr("Use model files I have")}</h2>
            <label className="input-field"><span>{tr("Folder or file")}</span><input className="st-input" value={typed} placeholder={tr("Full path")} spellCheck={false} onChange={e => setTyped(e.target.value)} {...ime.events}
                onKeyDown={e => { if (ime.owns(e)) return; if (e.key === 'Enter' && typed.trim()) void check(typed); }}/></label>
            <div className="native-settings-actions"><Btn icon="folder" disabled={busy} onClick={() => void check('')}>{tr("Choose folder")}</Btn><Btn disabled={busy || !typed.trim()} onClick={() => void check(typed)}>{tr(pending && !jobId ? 'Checking…' : 'Check')}</Btn><Btn onClick={onBack}>{tr("Back")}</Btn></div>
        </section>
        {scan && build ? <section className="st-card native-choice">
            <h2 className="h3">{build.title}</h2>
            <ul className="files-list">
                {build.files.map(f => <li key={f.path} data-verified={f.verified}><Icon name={f.verified === 'mismatch' ? 'warning' : 'check'} size={16}/><span className="files-list__role">{tr(ROLE_LABEL[f.role] ?? 'Other file')}</span><span className="files-list__size">{bytesLabel(f.bytes)}</span><span className="small muted files-list__name" title={f.path}>{f.name}</span><span className="small files-list__state">{tr(VERIFIED_LABEL[f.verified])}</span></li>)}
                {build.missing.map(m => <li key={m.name} data-verified="missing"><Icon name="x" size={16}/><span className="files-list__role">{tr(ROLE_LABEL[m.role] ?? 'Other file')}</span><span className="files-list__size">{bytesLabel(m.bytes)}</span><span className="small muted files-list__name">{m.name}</span><span className="small files-list__state">{tr("Missing")}</span></li>)}
            </ul>
            {build.missing.length ? <p className="small">{tr("Download goes to: {0}", [scan.write_to ?? ''])}</p> : null}
            {build.prepared.length ? <p className="small">{tr("Prepared files go to: {0}", [beside ? (scan.folder ?? '') : preparedTo || tr("Strata's own folder")])}</p> : null}
            {build.prepared.length ? <label className="check-row small"><input type="checkbox" checked={beside} disabled={busy} onChange={e => setBeside(e.target.checked)}/><span>{tr("Write prepared files next to my files")}</span></label> : null}
            {scan.writes_nothing ? <p className="small muted">{tr("Your files are not changed.")}</p> : null}
            {scan.problems.map(p => <p className="small muted" key={p}>{p}</p>)}
            {downloading && item ? <ul className="dl-rows"><DownloadRow item={item} onAction={a => void downloadAction(a, item.id)}/></ul> : null}
            {verifying ? <p className="small" role="status">{tr("Verifying {0} {1}%", [verify?.name ?? '', verify?.percent ?? 0])}</p> : null}
            <div className="native-model-actions">
                {build.can_start && scan.use && !ownTier ? <Btn variant="primary" icon="models" disabled={busy || verifying} onClick={() => void start()}>{tr("Start")}</Btn> : null}
                {build.missing.length && build.download_gb > 0 ? <Btn icon="download" disabled={busy || verifying} onClick={() => void download()}>{tr("Download the missing {0}", [bytesLabel(build.download_gb * 1e9)])}</Btn> : null}
                <Btn disabled={busy || verifying} onClick={() => void startVerify()}>{tr("Verify files")}</Btn>
                {build.custom || ownTier ? <Btn disabled={busy} onClick={() => onCustom(ownPath)}>{tr("Use as my own build…")}</Btn> : null}
            </div>
        </section> : null}
        {scan && !build ? <section className="st-card native-choice">
            <h2 className="h3">{tr("No model Strata knows")}</h2>
            <ul className="files-list">{scan.files.map(f => <li key={f.path}><Icon name="warning" size={16}/><span className="files-list__role">{tr(ROLE_LABEL[f.role] ?? 'Other file')}</span><span className="files-list__size">{bytesLabel(f.bytes)}</span><span className="small muted files-list__name" title={f.path}>{f.name}</span></li>)}</ul>
            {scan.choices.map(c => <div key={c}><Btn size="sm" icon="folder" onClick={() => void check(c)}>{c}</Btn></div>)}
            {scan.problems.map(p => <p className="small muted" key={p}>{p}</p>)}
            {scan.writes_nothing ? <p className="small muted">{tr("Your files are not changed.")}</p> : null}
            {scan.files.some(f => f.role === 'model') ? <div className="native-model-actions"><Btn disabled={busy} onClick={() => onCustom(scan.path)}>{tr("Use as my own build…")}</Btn></div> : null}
        </section> : null}
        {running ? <NativeProgress job={running}/> : job?.state === 'error' ? <ErrorNotice message={job.error ?? job.summary} detail={job.details}/> : job?.state === 'done' ? <p className="small" role="status"><Icon name="check" size={15}/> {tr(job.summary)}</p> : null}
        {error ? <ErrorNotice message={error}/> : null}
    </div>;
}
